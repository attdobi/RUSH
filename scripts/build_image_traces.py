"""Offline training image review for the two expanded KG studies.

Run python -m scripts.build_image_traces genai (or mnist). The output contains
private thumbnails and judge text. It can only be written under local-notes/.
No benchmark or gate image is loaded, and there are no provider calls.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from PIL import Image, ImageOps

from pipeline.experiment.split_plan import development_batches, load_split_plan, plan_summary, validate_split_plan
from pipeline.io_paths import GENAI_PORTABLE_MANIFEST, MNIST_SAMPLE_MANIFEST, REPO_ROOT, is_valid_run_id
from pipeline.labeling.image_prep import prepare_image_for_labeling
from pipeline.manifest import _coerce
from pipeline.providers import kg_label
from scripts import build_cold_start as genai, build_digit_start as mnist
from scripts.build_apo_comparison import check, lines, read
from scripts.build_brief_study import DATA, PANEL, verify_packet

HOME = REPO_ROOT / "local-notes" / "tree-20261221"
# Also freeze the label and file digest of every training record, even if
# the record was never shown to the writer. The plan pins membership alone.
GOLDEN = {
    "genai": "0176833057810c0a02fc15d944624897fbb69badb7f286a14a647b838385e48d",
    "mnist": "d6a6afc6a3f22d9dfd3ca8635677a79ec1892a5fedbfaee911bac588b408935a",
}
OUTPUTS = {"kg-images-genai.json", "kg-images-mnist.json", "tree-images-genai.json"}


def thumbnail(path: Path) -> str:
    """Keep the entire oriented frame. Drop EXIF, comments and other metadata."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((200, 200), Image.Resampling.LANCZOS)
    image.info.clear()
    data = BytesIO()
    image.save(data, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def save_private(home: Path, filename: str, doc: dict) -> None:
    """Atomic replacement in one ignored directory. No stdout or web export."""
    check(home.resolve() == HOME and filename in OUTPUTS, "Use the private study directory")
    tmp = None
    try:
        with NamedTemporaryFile("w", dir=HOME, encoding="utf-8", delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(doc, stream, allow_nan=False, separators=(",", ":"))
        os.replace(tmp, HOME / filename)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def training_inputs(plan, manifest, golden):
    """Check isolation against split and digest metadata before loading only fit files."""
    fit = set(plan["fit_ids"])
    selected = fit | set(plan["gate_ids"]) | set(plan["validation_ids"])
    records, metadata, sources = {}, [], set()
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            i = row["sample_id"]
            if i in selected:
                sources.add(row.get("source_sha256") or row["sha256"])
                metadata.append(SimpleNamespace(sample_id=i, split=row["split"], sha256=row["sha256"]))
            if i in fit:
                records[i] = _coerce(row)
    validate_split_plan(plan, metadata)
    check(len(metadata) == len(selected) == len(sources) and records.keys() == fit
          and all(len(s) == 64 for s in sources), "Wrong image membership or duplicate source")
    labels = sorted((i, r.sha256, r.sme_label_raw) for i, r in records.items())
    check(sha256(json.dumps(labels, separators=(",", ":")).encode()).hexdigest() == golden,
          "Golden training records changed")
    hashes = {}
    for i, record in records.items():
        path = record.absolute_path.resolve()
        check(record.split == "dev_golden" and path.is_relative_to(manifest.parents[1].resolve())
              and sha256(path.read_bytes()).hexdigest() == record.sha256, "Wrong training image")
        hashes[i] = prepare_image_for_labeling(path, digits_as_they_are=True).sha256
    check(len(set(hashes.values())) == len(fit), "Duplicate training input")
    return records, hashes


def index_votes(votes, rid, version, ids, hashes, classes):
    check(Counter((v["image_id"], v["model_id"]) for v in votes) ==
          Counter((i, m) for i in ids for m in PANEL), "Unexpected judge or training sample")
    by_key = {}
    for v in votes:
        i, model = v["image_id"], v["model_id"]
        score = v.get("confidence")
        reason = v.get("justification") or ""
        check(v["run_id"] == rid and v["labeler_id"] == model and v["label"] in classes
              and v["prompt_version"] == kg_label.BRIEF and v["policy_graph_version"] == version
              and v["prepared_image_sha256"] == hashes[i] and not v.get("label_cache")
              and type(score) in (float, int) and 0 <= score <= 1
              and isinstance(reason, str) and (reason or v.get("justification_too_long")),
              "Vote or image differs from training pass")
        by_key[i, model] = dict(model=model, label=v["label"], confidence=score, reason=reason)
    return {i: [by_key[i, m] for m in PANEL] for i in ids}


def training_pass(rid, version, area, ids, hashes, classes):
    check(is_valid_run_id(rid), "Invalid training pass")
    folder = DATA / "runs" / rid
    m = read(folder / "run_manifest.json")
    check(m["run_id"] == rid and m["status"] == "completed" and m["dry_run"] is False
          and m["split"] == "dev_golden" and m["area"] == area
          and m["prompt_version"] == kg_label.BRIEF and m["policy_graph_version"] == version,
          "Training pass mismatch")
    raw = lines(folder / "label_votes.jsonl")
    return raw, index_votes(raw, rid, version, ids, hashes, classes)


def build(demo):
    check(demo in ("genai", "mnist"), "Unknown dataset")
    digits = demo == "mnist"
    study, run = (mnist, 15) if digits else (genai, 21)
    area = mnist.AREA if digits else "Generative_AI"
    initial = f"{area}.v0.0" if digits else "v0.0"
    classes = mnist.DIGITS if digits else (genai.POS, genai.NEG)
    system = mnist.start_digits.SYSTEM if digits else genai.start_empty.SYSTEM
    folder = DATA / "experiments" / study.EXPANDED_RUN
    state = read(folder / "experiment.json")
    plan = load_split_plan(HOME / ("digits-plan.json" if digits else genai.EXPANDED_FILE))
    check(plan["fingerprint"] == study.EXPANDED_PLAN and state["split_plan"] == plan_summary(plan)
          and state["experiment_id"] == study.EXPANDED_RUN and state["run_number"] == run
          and state["area"] == area and state["status"] == "completed" and state["judge_models"] == list(PANEL)
          and len(state["cycles"]) == 6 and len(plan["fit_ids"]) == 200, "Unexpected study or split")
    records, hashes = training_inputs(plan, MNIST_SAMPLE_MANIFEST if digits else GENAI_PORTABLE_MANIFEST,
                                      GOLDEN[demo])
    truth = {i: r.sme_label for i, r in records.items()}
    check(set(truth.values()) == set(classes), "Unexpected golden classes")
    batches = development_batches(plan, batch_n=40, steps=5, seed=42)
    images = []
    for k, ids in enumerate(batches, start=1):
        c = state["cycles"][k]
        check(c["k"] == k and c["train_ids"] == ids and c["generator_before"] == initial
              and c["status"] == "skipped", "Unrecognized cycle or parent policy")
        raw, before = training_pass(c["train_run_id"], initial, area, ids, hashes, classes)
        _, _, packet = verify_packet(folder, c, set(ids), raw, truth, True, system=system)
        shown = {r["image_id"] for r in packet["misaligned_samples"] + packet["aligned_samples"]}
        screens = c["draft_screen"]["screens"]
        check([e["attempt"] for e in screens] == sorted(a for j, a in study.EXPANDED_REVIEWED if j == k),
              "Missing or unreviewed training attempt")
        attempts = []
        for entry in screens:
            n = entry["attempt"]
            rule = study.reviewed_rule(folder, study.BASE, k, n, expanded=True,
                                       **({"reserved": set(ids)} if digits else {}))
            tag = f"{area}.{study.EXPANDED_RUN}.k{k}.screen{n}"
            _, after = training_pass(entry["run_id"], tag, area, ids, hashes, classes)
            attempts.append((n, rule["text"], after))
        for i in ids:
            images.append(dict(id=len(images)+1, iteration=k, gold=truth[i], shown=i in shown,
                               thumb=thumbnail(records[i].absolute_path), before=before[i],
                               attempts=[dict(attempt=n, rule=text, after=after[i]) for n, text, after in attempts]))
    return dict(schema=1, demo=demo, run=run, experiment_id=study.EXPANDED_RUN, images=images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=("genai", "mnist"))
    demo = parser.parse_args().demo
    save_private(HOME, f"kg-images-{demo}.json", build(demo))
