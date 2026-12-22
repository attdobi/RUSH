"""Choose two equal-sized, class-balanced training packets for a first split.

Score only the frozen training pool. Compare low predicted-label confidence
to seeded random sampling. Neither probabilities nor selection labels are
shown to the writer. Keep this command's output private.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random

from pipeline import experiment
from pipeline.experiment.split_plan import load_split_plan
from pipeline.io_paths import REPO_ROOT
from pipeline.manifest import load_records
from pipeline.providers.decisions import zero_shot_question
from pipeline.providers.ontology import get_ontology
from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.tree.answers import DECISIONS_MODELS, ImageRef, Question, ask_stream, build_router
from pipeline.tree.model import question_id


def question():
    task = GENAI_BINARY
    text = zero_shot_question(task.classes, task.positive_class).instructions
    return Question(question_id(text), text)


def packets(truth, probabilities, *, seed=42, per_class=6):
    """Break confidence ties deterministically, without depending on file order."""
    if (truth.keys() != probabilities.keys() or set(truth.values()) != set(GENAI_BINARY.classes)
            or not 1 <= per_class <= 10 or any(type(p) not in (int, float) or not 0 <= p <= 1
                                               for p in probabilities.values())):
        raise ValueError("Need complete binary training scores")
    result = {"random": [], "uncertain": []}
    for label in GENAI_BINARY.classes:
        group = sorted(i for i in truth if truth[i] == label)
        if len(group) < per_class:
            raise ValueError("Not enough training examples in each class")
        random.Random(f"{seed}:control:{label}").shuffle(group)
        result["random"].extend(group[:per_class])
        random.Random(f"{seed}:ties:{label}").shuffle(group)
        group.sort(key=lambda i: abs(probabilities[i] - 0.5))
        result["uncertain"].extend(group[:per_class])
    # Hold class sequence fixed. Never show a ranked list to the drafter.
    for ids in result.values():
        for offset in (0, per_class):
            ids[offset:offset + per_class] = sorted(ids[offset:offset + per_class])
        random.Random(f"{seed}:order").shuffle(ids)
    return result


def score_training(router, images, output, cap):
    """Stop dispatch on incomplete probabilities or usage. Drain in-flight calls."""
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("A finite positive cost limit is required")
    q = question()
    spent = 0.0
    reserve = 0.002
    failed = False
    probs = {}
    def guard():
        if failed or spent + 4 * reserve > cap:
            raise RuntimeError("Incomplete score, missing usage or training budget reached")
    with output.open("x") as log:
        for idx, call in ask_stream([(router, im, [q]) for im in images],
                                    concurrency=4, before_submit=guard):
            log.write(json.dumps(asdict(call)) + "\n")
            log.flush()
            p = call.probabilities.get(q.question_id)
            cost = call.cost_usd
            if (call.error or call.question_errors or call.image_id != images[idx].image_id
                    or type(p) not in (int, float) or not 0 <= p <= 1
                    or call.answers != {q.question_id: "yes" if p >= .5 else "no"}
                    or not cost or not math.isfinite(cost) or cost < 0):
                failed = True
                continue
            spent += cost
            reserve = max(reserve, cost)
            probs[call.image_id] = p
    if failed or spent > cap or len(probs) != len(images):
        raise RuntimeError("Training scan did not finish cleanly")
    return probs, spent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-plan", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", required=True, choices=sorted(DECISIONS_MODELS))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-cost-usd", type=float, required=True)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--allow-spend", action="store_true")
    args = ap.parse_args()
    if not args.live or not args.allow_spend:
        ap.error("Requires explicit --live --allow-spend")
    records = load_records(args.manifest)
    plan = load_split_plan(args.split_plan, records)
    if (plan.get("development_only") is not True or plan["area"] != "Generative_AI"
            or not 0 < args.max_cost_usd < math.inf):
        ap.error("A GenAI development plan and finite positive budget are required")
    ids = set(plan["fit_ids"])
    truth = experiment.load_truth_labels(args.manifest, task=GENAI_BINARY, restrict_ids=sorted(ids))
    size = get_ontology(plan["area"]).max_image_size
    images = [ImageRef(r.sample_id, REPO_ROOT / r.repo_rel_path, r.sha256, size)
              for r in records if r.sample_id in ids]
    if (truth.keys() != ids or len(images) != len(ids) or any(not i.path.is_file() for i in images)):
        raise ValueError("Missing training data")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    probs, spent = score_training(build_router(args.model), images, args.output / "calls.jsonl",
                                  args.max_cost_usd)
    for arm, packet in packets(truth, probs, seed=plan["seed"]).items():
        (args.output / (arm + ".json")).write_text(json.dumps(packet))
    print(f"{args.model} scored {len(probs)} training images for ${spent:.6f}")


if __name__ == "__main__":
    main()
