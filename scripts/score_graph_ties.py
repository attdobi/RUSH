#!/usr/bin/env python3
"""Evaluate a third vote only on full-graph disagreements, with a frozen GenAI plan.

Offline by default. An invalid third vote leaves the item unflagged and
unresolved. A missing primary vote is separate and never triggers a call.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.providers.registry import build_client
from scripts import run_kg_subgraph as kg
from scripts.run_zero_shot_baseline import rates

AREA = "Generative_AI"
# The panel of the recorded runs this script scores, not the current default.
JUDGES = ("openai/gpt-6-luna-low", "google/gemini-3.1-flash-lite")
THIRD = "anthropic/claude-haiku-5-5-low"
TASK = kg.GENAI_BINARY
POS = TASK.positive_class
NEG = next(c for c in TASK.classes if c != POS)


def pairs_for(rows, truth):
    """Join by image and model so input order and reference labels cannot pick ties."""
    paired = {key: {} for key in truth}
    for row in rows:
        if row["arm"] != "full" or row["judge"] not in JUDGES:
            continue
        key, judge = row["image_id"], row["judge"]
        if (key not in paired or row["truth"] != truth[key] or judge in paired[key]):
            raise ValueError("wrong item, reference label or duplicate vote")
        label = row["label"]
        paired[key][judge] = label if not row.get("error") and label in TASK.classes else None
    if any(len(v) != 2 for v in paired.values()):
        raise ValueError("expected both full-graph rows for every item")
    return {key: tuple(v[j] for j in JUDGES) for key, v in paired.items()}


def summarize(pairs, truth, votes):
    ties = [i for i, (a, b) in pairs.items() if a and b and a != b]
    before = {i: POS if a == b == POS else NEG for i, (a, b) in pairs.items()}
    after = dict(before)
    for i in ties:
        if votes.get(i) in TASK.classes:
            after[i] = votes[i]
    def score(pred):
        return rates(list(truth.values()), [pred[i] for i in truth], TASK)
    return {"before": score(before), "after": score(after), "ties": len(ties),
            "invalid_primary": sum(None in x for x in pairs.values()),
            "unresolved_ties": sum(votes.get(i) not in TASK.classes for i in ties),
            "gained": sum(before[i] != truth[i] == after[i] for i in ties),
            "lost": sum(before[i] == truth[i] != after[i] for i in ties)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--allow-spend", action="store_true")
    ap.add_argument("--max-cost-usd", type=float)
    args = ap.parse_args()
    cap = args.max_cost_usd
    if args.live and not (args.allow_spend and cap and math.isfinite(cap) and cap > 0):
        ap.error("live runs require --allow-spend and a finite positive --max-cost-usd")
    src = args.source
    meta = json.loads((src / "summary.json").read_text())
    manifest = kg.genai_manifest_default()
    records = kg.load_records(manifest)
    filename = AREA + ".seed42.fit100.gate100.val200.json"
    plan = kg.load_split_plan(ROOT / "data/split-plans" / filename, records)
    if (meta["area"] != AREA or meta["split_plan_fingerprint"] != plan["fingerprint"]
            or meta["role"] != "validation" or meta["policy_version"] != "v0.1"
            or not meta["live"] or meta["split_plan"] != filename):
        ap.error("expected a live full-graph run on the frozen working benchmark")
    ids = plan["validation_ids"]
    truth = kg.exp.load_truth_labels(manifest, task=TASK, restrict_ids=ids)
    if set(truth) != set(ids) or set(truth.values()) != set(TASK.classes):
        ap.error("incomplete or invalid reference labels")
    pairs = pairs_for([json.loads(l) for l in (src / "labels.jsonl").read_text().splitlines()], truth)
    ties = [i for i, (a, b) in pairs.items() if a and b and a != b]
    if not args.live:
        print(json.dumps(summarize(pairs, truth, {}), indent=2))
        return 0
    policy = kg.load_policy(AREA, "v0.1", ROOT / "data/policy-routing/Generative_AI.v0.1.json")
    paths = {r.sample_id: ROOT / r.repo_rel_path for r in records}
    out = ROOT / "data/tie-breaks" / src.name
    out.mkdir(exist_ok=False, parents=True)
    judge = build_client(THIRD)
    spent, votes, errors, stop = 0.0, {}, Counter(), None
    with (out / "calls.jsonl").open("x") as log:
        for key in ties:
            if spent + .005 > cap:
                stop = "budget"
                break
            reply = judge.label(kg.LabelRequest(
                image_id=key, image_path=paths[key], model_id=THIRD, area=AREA,
                policy_markdown=policy.markdown, policy_graph_version=AREA+".v0.1+full",
                prompt_version=kg.PROMPT_VERSION))
            valid = not reply.error and reply.label in TASK.classes
            votes[key] = reply.label if valid else None
            if not valid:
                errors["invalid_or_missing"] += 1
            log.write(json.dumps(dict(image_id=key, label=votes[key], cost_usd=reply.cost_usd,
                                      latency_ms=reply.latency_ms, input_tokens=reply.input_tokens,
                                      output_tokens=reply.output_tokens,
                                      cached_input_tokens=reply.cached_input_tokens,
                                      cache_write_tokens=reply.cache_creation_input_tokens)) + "\n")
            log.flush()
            if reply.cost_usd is None or not (math.isfinite(reply.cost_usd) and reply.cost_usd > 0):
                stop = "unpriced"
            else:
                spent += reply.cost_usd
            if kg.is_billing_error(reply.error):
                stop = "billing"
            if stop:
                break
    result = dict(source=src.name, split_plan_fingerprint=plan["fingerprint"],
                  judges=JUDGES, tiebreaker=THIRD, calls=len(votes), errors=errors,
                  stop=stop, known_cost_usd=round(spent, 12), max_cost_usd=cap,
                  **summarize(pairs, truth, votes))
    report = json.dumps(result, indent=2)
    (out / "summary.json").write_text(report + "\n")
    print(report)
    return 3 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
