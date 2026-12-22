"""Make the private training-image companion to the GenAI first-split study.

python -m scripts.build_split_traces local-notes/tree-20261221

Compare the direct answers to each selected split independently. A split's
confidence describes the answer to its branch question. Gemini chose no
split, so it contributes a direct vote and packet membership only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from pipeline.experiment.split_plan import load_split_plan
from pipeline.io_paths import REPO_ROOT
from pipeline.tree.model import question_id
from pipeline.web import study
from scripts.build_decisions_audit import APIS, GEN, NEG, POS, check, index, lines, read
from scripts.build_image_traces import save_private, thumbnail
from scripts.build_tree_study import FINGERPRINT, IDS, REVIEWED, response
from scripts.tree_examples import packets, question


def training_images(home):
    plan = load_split_plan(home / "genai80.json")
    check(plan["fingerprint"] == FINGERPRINT and plan["development_only"]
          and plan["area"] == GEN and plan["seed"] == 42, "Unexpected training plan")
    manifest = study.GENAI_PORTABLE_MANIFEST
    check(sha256(manifest.read_bytes()).hexdigest() == study.MANIFEST_HASH, "Changed manifest")
    ids = plan["fit_ids"]
    rows = {r["sample_id"]: r for r in lines(manifest) if r["sample_id"] in ids}
    check(len(rows) == len({r["source_sha256"] for r in rows.values()}) == 80
          and all(r["split"] == "dev_golden" for r in rows.values()), "Wrong image roles")
    classes = {"ai_generated": POS, "not_ai_generated": NEG}
    truth = {i: classes[rows[i]["label"]] for i in ids}
    check(Counter(truth.values()) == {POS: 40, NEG: 40}, "Wrong training balance")
    return truth, rows


def scan_votes(scan, model, truth, images):
    q = question().question_id
    calls = index(lines(scan / "calls.jsonl"), truth)
    scores = {}
    for i, r in calls.items():
        check(r["source"] == "live" and r["model_id"] == model and r["image_key"] == images[i]["sha256"]
              and not r["question_errors"] and not r["error"] and r["question_ids"] == [q],
              "Unexpected direct question or image")
        scores[i] = r["probabilities"][q]
        response(r["answers"][q], scores[i])
    selections = packets(truth, scores)
    for method, ids in selections.items():
        check(read(scan / f"{method}.json") == ids, "Changed example packet")
    return {i: dict(model=model, label=POS if p >= .5 else NEG, confidence=max(p, 1-p), reason="",
                    sampled=[m for m, ids in selections.items() if i in ids])
            for i, p in scores.items()}, selections


def selected_votes(folder, model, chosen, truth, images):
    """Use only the actual training calls for the question selected at the root."""
    q = chosen["question_id"]
    check(q == question_id(chosen["question"]) and chosen["valid"]
          and {chosen["yes_label"], chosen["no_label"]} == {POS, NEG}, "Invalid chosen question")
    calls = index([r for r in lines(folder / "calls.jsonl") if r.get("phase") == "candidates"], truth)
    answers = index([r for r in lines(folder / "answers.jsonl")
                     if r["phase"] == "candidates" and r["question_id"] == q], truth)
    votes = {}
    for i, a in answers.items():
        c = calls[i]
        check(c["role"] == "router" and q in c["question_ids"] and q not in c["question_errors"]
              and c["call_id"] == a["call_id"] and c["model_id"] == a["model_id"] == model
              and c["image_key"] == a["image_key"] == images[i]["sha256"]
              and c["source"] == a["source"] == "live" and not c["error"] and not a["error"],
              "Split answer does not match the training call")
        answer, p = a["answer"], a["probability"]
        response(answer, p)
        votes[i] = dict(model=model, label=chosen[answer + "_label"], confidence=max(p, 1-p),
                        reason=answer.capitalize() + " branch")
    for branch in ("yes", "no"):
        counts = Counter(truth[i] for i, r in answers.items() if r["answer"] == branch)
        check(counts == chosen["counts_" + branch] and counts[chosen[branch + "_label"]] == max(counts.values()),
              "Incorrect training branch counts or label")
    return votes


def trial(folder, model, packet, pin, truth, images):
    s = read(folder / "experiment.json")
    check(s["experiment_id"] == folder.name and s["status"] == "completed" and not s["dry_run"]
          and s["split_plan"]["fingerprint"] == FINGERPRINT and s["judge_models"] == [model]
          and s["config"]["drafter_context"] == "text_and_images" and not s["benchmark"]
          and len(s["cycles"]) == 2 and s["cycles"][1]["train_ids"] == list(truth), "Wrong training trial")
    split, = s["cycles"][1]["splits"]
    candidates = split["candidates"]
    questions = [q["question"] for q in candidates]
    check(split["example_ids"] == packet and split["leaf_id"] == "r"
          and sha256(json.dumps(questions).encode()).hexdigest()[:24] == pin, "Unverified split packet")
    valid = [q for q in candidates if q["valid"]]
    if not valid:
        check("chosen" not in split and split["status"] == "no_valid_split", "Unexpected selected split")
        return None, {}
    chosen, = valid
    check(split["chosen"]["question_id"] == chosen["question_id"], "Wrong selected split")
    return chosen["question"], selected_votes(folder, model, chosen, truth, images)


def build(home):
    truth, images = training_images(home)
    rows = {i: dict(id=n, gold=y, iteration=1, shown=False, before=[], attempts=[])
            for n, (i, y) in enumerate(truth.items(), 1)}
    runs = []
    for name, model in zip(IDS, APIS, strict=True):
        votes, selections = scan_votes(home / ("scores-" + name), model, truth, images)
        for i, row in rows.items():
            row["before"].append(votes[i])
            row["shown"] |= bool(votes[i]["sampled"])
        for j, (method, packet) in enumerate(selections.items(), 1):
            rid = IDS[name][j+2]
            rule, after = trial(REPO_ROOT / "data/tree-experiments" / rid, model, packet,
                                REVIEWED[name][j], truth, images)
            runs.append(dict(model=model, method=method, experiment_id=rid, rule=rule))
            if rule:
                for i, row in rows.items():
                    row["attempts"].append(dict(attempt=j, method=method, rule=rule, after=[after[i]]))
    for i, row in rows.items():
        for attempt in row["attempts"]:
            attempt["shown_by"] = [v["model"] for v in row["before"] if attempt["method"] in v["sampled"]]
        path = (REPO_ROOT / images[i]["repo_rel_path"]).resolve()
        check(path.is_relative_to(study.GENAI_PORTABLE_MANIFEST.parents[1].resolve())
              and sha256(path.read_bytes()).hexdigest() == images[i]["sha256"], "Training image changed")
        row["thumb"] = thumbnail(path)
    return dict(schema=1, demo="genai", run="tree", experiment_id="tree", runs=runs, images=list(rows.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    args = parser.parse_args()
    save_private(args.home, "tree-images-genai.json", build(args.home))
