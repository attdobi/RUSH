"""Reconstruct the GenAI development judge audit offline. JSON goes to stdout.

Run as python -m scripts.build_luna_audit <private-study-directory>. The directory
contains the initial design and responses, then repeat/, panel/ and explicit/.
Its sibling grouping-20261221 contains the frozen development gate manifest.
No provider, benchmark image, historical prediction or private example is needed
for scoring. Historical votes are used only to check prepared image hashes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from pipeline.io_paths import DEFAULT_POLICY_GRAPH_DIR, DEFAULT_RUNS_ROOT, REPO_ROOT, RUN_ID_PATTERN
from pipeline.labeling.image_prep import prepare_image_for_labeling
from pipeline.manifest import load_policy_markdown, load_records
from pipeline.runner import _mixed_order
from pipeline.web import study
from scripts.luna_prompts import ARMS, FOLLOW_UP
from scripts.summarize_image_batching import POS, NEG, counts, majority, paired, read_pass as read_bulk, require

AREA = "Generative_AI"
HISTORICAL = "20261221T182202-0dfb2b95"
ROUNDS = {
    ".": ARMS,
    "repeat": FOLLOW_UP,
    "panel": tuple(f"{provider}_{key}" for provider in ("gemini", "haiku")
                   for key in ("plain", "compact_kg", "standard", "evidence")),
    "explicit": ("apply", "gemini_apply", "haiku_apply"),
}
WITH_NODES = {"standard", "priors", "balanced", "warm", "cold", "evidence", "reminder"}


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def frozen_inputs(home):
    """Verify identity and label polarity before opening any study predictions."""
    require(study.archived_available(AREA), "The original development plan and manifest are required")
    plan = study.load_split_plan(study.PLAN)
    fit, gate, protected = (set(plan[k + "_ids"]) for k in ("fit", "gate", "validation"))
    require(plan["area"] == AREA and plan["leak_checks"]["sha256_disjoint"]
            and len(fit) == 80 and len(gate) == 200 and not fit & gate
            and not protected & (fit | gate), "Invalid development split")
    prior = home.parent / "grouping-20261221"
    selected = load_records(prior / "gate-only.jsonl")
    truth = {r.sample_id: r.sme_label for r in _mixed_order(selected)}
    require(len(selected) == len(truth) and truth.keys() == gate
            and Counter(truth.values()) == {POS: 100, NEG: 100}, "Wrong development gate")
    historical = DEFAULT_RUNS_ROOT / HISTORICAL
    run = json.loads((historical / "run_manifest.json").read_text())
    require(run["run_id"] == HISTORICAL and run["area"] == AREA and run["split"] == "dev_golden"
            and run["status"] == "completed" and run["policy_graph_version"] == "v0.1"
            and run["batch_size"] == 10 and run["batch_order"] == "mixed"
            and run["sample_ids"] == [r.sample_id for r in selected], "Wrong historical run")
    meta = {r["sample_id"]: r for r in records(study.GENAI_PORTABLE_MANIFEST)
            if r["sample_id"] in gate}
    hashes, originals = {}, set()
    for r in selected:
        m = meta[r.sample_id]
        positive = r.sme_label == POS
        expected = "ai_generated" if positive else "not_ai_generated"
        require(r.sme_label_raw == m["label"] == expected and m["label_int"] == int(positive)
                and m["source_label_dir"].startswith("1_" if positive else "0_")
                and r.split == m["split"] == "dev_golden" and r.repo_rel_path == m["repo_rel_path"],
                "Inconsistent reference label, split or image")
        path = (REPO_ROOT / r.repo_rel_path).resolve()
        require(path.is_relative_to(REPO_ROOT) and sha256(path.read_bytes()).hexdigest()
                == r.sha256 == m["sha256"] == m["portable_sha256"], "Portable image mismatch")
        originals.add(r.sha256)
        hashes[r.sample_id] = prepare_image_for_labeling(path).sha256
    require(len(originals) == len(set(hashes.values())) == len(gate), "Repeated gate images")
    seen = set()
    for v in records(historical / "label_votes.jsonl"):
        pair = v["model_id"], v["image_id"]
        require(pair not in seen and v["run_id"] == HISTORICAL and pair[1] in gate
                and v["prepared_image_sha256"] == hashes[pair[1]], "Historical image mismatch")
        seen.add(pair)
    require(seen == {(m, i) for m in (study.LUNA, study.GEMINI, study.HAIKU) for i in gate},
            "Incomplete historical votes")
    pins = dict(plan=study.FINGERPRINT, order=sha256("\n".join(truth).encode()).hexdigest(),
                policy=sha256(load_policy_markdown(DEFAULT_POLICY_GRAPH_DIR).encode()).hexdigest())
    design = json.loads((prior / "design.json").read_text())
    require(all(design[k] == value for k, value in pins.items()), "Changed initial design")
    nodes = {p.stem: p.read_text() for p in DEFAULT_POLICY_GRAPH_DIR.glob("*.md")}
    return truth, hashes, pins, nodes


def exact_quote(row, nodes):
    """At least one verbatim nonempty quote from the cited primary policy node."""
    node = row["l2"]
    return node in nodes and node in row["citations"] and any(
        quote.strip() and quote in nodes[node] for quote in row["quotes"])


def token_sum(rows, field):
    values = [r.get(field) for r in rows if r.get(field) is not None]
    require(all(type(v) is int and v >= 0 for v in values), "Invalid usage")
    return sum(values) if values else None


def read_pass(folder, key, run_id, truth, hashes, nodes):
    require(isinstance(run_id, str) and RUN_ID_PATTERN.fullmatch(run_id), "Invalid run ID")
    direct = key == "direct"
    size = 1 if direct else 10
    ordered = list(truth)
    batches = records(folder / (key + ".jsonl"))
    require(len(batches) * size == len(ordered), f"Incomplete pass for {key}")
    prefix = next((p for p in ("gemini_", "haiku_") if key.startswith(p)), "")
    normal = {"": "stop", "haiku_": "end_turn", "gemini_": "FinishReason.STOP"}[prefix]
    attempts = stops = 0
    inputs, outputs, all_rows = [], [], []
    for index, batch in enumerate(sorted(batches, key=lambda b: b["group"])):
        rows = batch["rows"]
        require(batch["arm"] == key and batch["run_id"] == run_id and batch["group"] == index
                and [r["image_id"] for r in rows] == ordered[index * size:(index + 1) * size],
                f"Invalid group, run or image order for {key}")
        require(all(r["hash"] == hashes[r["image_id"]] for r in rows), "Prepared image mismatch")
        n = rows[0]["attempts"]
        finish = rows[0].get("finish")
        require(type(n) is int and n > 0 and all(r["attempts"] == n and r.get("finish") == finish
                for r in rows), "Inconsistent request metadata")
        attempts += n
        stops += finish == normal
        # The provider adapter allocates usage across the returned images.
        # Reconstruct each whole call. Haiku reports cached usage separately.
        total = token_sum(rows, "inputs")
        if prefix == "haiku_" and total is not None:
            total += (token_sum(rows, "cached") or 0) + (token_sum(rows, "written") or 0)
        inputs.append(total)
        outputs.append(token_sum(rows, "outputs"))
        all_rows.extend(rows)
    predictions = {}
    for row in all_rows:
        require(math.isfinite(row["cost"]) and row["cost"] >= 0, "Invalid cost")
        label = row["label"]
        require(label in (POS, NEG, None, "", "abstain"), "Invalid binary reply")
        require(not row["error"] or label not in (POS, NEG), "Ambiguous error with label")
        if direct and row["yes"] is not None:
            score = row["yes"]
            require(0 <= score <= 1 and label == (POS if score >= .5 else NEG),
                    "Unexpected Decisions score or label")
        elif direct:
            require(label is None, "Missing Decisions score")
        predictions[row["image_id"]] = label
    detailed = key.removeprefix(prefix) in WITH_NODES
    missed = sum(truth[r["image_id"]] == POS and r["label"] == NEG
                 and r["l2"] == "GA.negative.authentic_photo" for r in all_rows) if detailed else None
    quotes = (sum(exact_quote(r, nodes) for r in all_rows)
              if detailed and key not in ARMS else None)
    return dict(
        key=key, run_id=run_id, **counts(truth, predictions), requests=len(batches),
        cost_usd=round(math.fsum(r["cost"] for r in all_rows), 9),
        cached_tokens=token_sum(all_rows, "cached"), write_tokens=token_sum(all_rows, "written"),
        inputs_max=max(inputs) if None not in inputs else None,
        outputs_max=max(outputs) if not direct and None not in outputs else None,
        normal_stops=None if direct else stops, attempts=attempts,
        missed_as_authentic=missed, exact_quotes=quotes,
    ), predictions, prefix + "standard"


def panel_results(truth, votes):
    """Join the first complete reading of each shared prompt by image ID."""
    panels = {}
    for key in ("plain", "standard", "apply", "compact_kg", "evidence"):
        readers = {prefix: votes[prefix + key] for prefix in ("", "gemini_", "haiku_")}
        require(all(reader.get(item) in (POS, NEG) for reader in readers.values() for item in truth),
                f"Missing vote in {key} panel")
        panels[key] = majority(truth, readers)
    results = []
    for key, panel in panels.items():
        delta = paired(truth, panels["standard"], panel)
        results.append(dict(key=key, **counts(truth, panel),
                            fixed=delta["fixed"], broken=delta["broken"]))
    return results


def release_check(folder, truth, hashes, pins, votes):
    """Independent repeat through the actual bulk worker, after the prompt change."""
    from pipeline.providers.kg_label import VERSION, prompt

    design = json.loads((folder / "design.json").read_text())
    meta = json.loads((folder / "pass-0.json").read_text())
    text = "\n".join(prompt(load_policy_markdown(DEFAULT_POLICY_GRAPH_DIR)))
    require(all(design[k] == v for k, v in pins.items()) and meta["size"] == 10
            and design["prefix"] == sha256(text.encode()).hexdigest(), "Unexpected replay setup")
    report, outcomes, settings = read_bulk(meta, truth, dict(hashes), DEFAULT_RUNS_ROOT)
    require(settings[1] == VERSION, "Unexpected release prompt")
    prompts = {study.LUNA: "apply", study.GEMINI: "gemini_apply", study.HAIKU: "haiku_apply"}
    for row in report["rows"]:
        model = row["model"]
        original = (majority(truth, {m: votes[k] for m, k in prompts.items()})
                    if model == "panel" else votes[prompts[model]])
        require(row["unanswered"] == 0 and (model == "panel" or row["requests"] == 20),
                "Incomplete release confirmation")
        row.update(paired(truth, original, outcomes[model]))
    return report


def build(home):
    truth, hashes, pins, nodes = frozen_inputs(home)
    passes, votes, seen = [], {}, set()
    for name, arms in ROUNDS.items():
        folder = home / name
        design = json.loads((folder / "design.json").read_text())
        ids = design["ids"]
        require(set(ids) == set(arms) == {p.stem for p in folder.glob("*.jsonl")}
                and all(design[k] == v for k, v in pins.items()), "Wrong arms or design")
        for key in arms:
            require(ids[key] not in seen and ids[key] != HISTORICAL, "Duplicate study run")
            seen.add(ids[key])
            row, votes[key], baseline = read_pass(folder, key, ids[key], truth, hashes, nodes)
            passes.append((row, baseline))
    for row, baseline in passes:
        delta = paired(truth, votes[baseline], votes[row["key"]])
        row.update(fixed=delta["fixed"], broken=delta["broken"])
    verification = {}
    if (home / "release").exists():
        verification["release"] = release_check(home / "release", truth, hashes, pins, votes)
    return dict(**verification, schema="rush.judge-audit/1", area=AREA, n=len(truth),
                cost_usd=round(math.fsum(row["cost_usd"] for row, _ in passes), 9),
                passes=[row for row, _ in passes], panel=panel_results(truth, votes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(build(parser.parse_args().directory), indent=2, allow_nan=False))
