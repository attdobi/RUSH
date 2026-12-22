"""Prepare and verify the frozen two-pass GenAI cold-start comparison, offline.

Only a run with zero promotions uses a diagnostic bundle. The decision to
include a rule there depends on its training screen alone. Nothing here writes
to policy-graph, changes a gate decision or runs a provider.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from pipeline import experiment
from pipeline.experiment import start_empty
from pipeline.manifest import load_policy_markdown
from pipeline.providers import kg_label
from scripts.build_brief_study import PANEL, check, collect, compare, digest, read, score_pass
from scripts.build_luna_audit import frozen_inputs

SEQUENCE = ("question", "rules", "rules", "question")
SEED = Path(__file__).resolve().parents[1] / "policy-graph" / "Generative_AI" / "v0.0"


def selected(study):
    """Choose at most one training-passing rule per step, in learning order."""
    check(study["schema"] == "rush.cold-start/1" and len(study["steps"]) == 5, "Incomplete run")
    official = any(s["kept"] for s in study["steps"])
    picked = []
    for i, step in enumerate(study["steps"], 1):
        valid = [r for r in step["screens"] if r["passed"]]
        check(i == step["iteration"] and len(valid) <= 1 and (valid or not step["kept"]), "Invalid screen")
        if valid and (not official or step["kept"]):
            picked.append((i, valid[0]))
    return official, picked


def prepare(study, folder):
    """Reconstruct each tested single addition with a unique ID and root edge."""
    official, picks = selected(study)
    check(picks and not folder.exists(), "No training pass or replay folder already exists")
    folder.mkdir(parents=True)
    prior = SEED
    for iteration, screen in picks:
        raw = json.dumps(dict(title=screen["node"], rule=screen["text"],
                              summary=screen["rule"], polarity=screen["polarity"]))
        files, removed, _ = start_empty.parse(raw, base_dir=prior)
        prior = experiment.materialize_candidate(base_dir=prior, out_dir=folder / f"step-{iteration}",
                                                 files=files, removed=removed)
    check(len(read(prior / "edges.json")) == len(picks), "Missing rule link")
    return prior


def replay(home, study):
    """Verify batch composition, policy text, all labels and ledger totals."""
    folder = home / "cold" / "replay"
    truth, hashes, _pins, _ = frozen_inputs(home)
    groups = [list(truth)[i:i+10] for i in range(0, len(truth), 10)]
    official, picks = selected(study)
    instructions = kg_label.task_with_rules(study["prompts"]["user"], [r["text"] for _, r in picks])
    policy = load_policy_markdown(folder / f"step-{picks[-1][0]}")
    check(kg_label.brief_prompt(policy) == (study["prompts"]["system"], instructions),
          "The selected rules changed")
    design = read(folder / "design.json")
    check(design["sequence"] == list(SEQUENCE) and design["models"] == list(PANEL)
          and design["prompts"]["rules"] == digest("\n".join(kg_label.brief_prompt(policy)))
          and design["prompts"]["question"] == digest("\n".join(kg_label.brief_prompt(load_policy_markdown(SEED)))),
          "The replay instructions changed")
    passes, answers = [], {}
    for i, arm in enumerate(SEQUENCE):
        meta = read(folder / f"pass-{i}.json")
        repeat, rid = i // 2 + 1, meta["run_id"]
        check(meta["arm"] == arm and meta["repeat"] == repeat, "Changed repeat order")
        version = "v0.0" if arm == "question" else "Generative_AI.cold." + digest(instructions)[:16]
        votes, bill, info = collect(rid, set(truth), hashes, prompt=kg_label.BRIEF,
                                    version=version, groups=groups)
        rows, answers[arm, repeat] = score_pass(truth, votes, bill, PANEL, True)
        check(all(r["unanswered"] == 0 for r in rows), "Incomplete replay")
        passes.append(dict(run_id=rid, arm=arm, repeat=repeat, rows=rows,
                           cost_usd=rows[0]["cost_usd"], seconds=meta["seconds"]))
    check(len(set(p["run_id"] for p in passes)) == 4, "Reused replay ID")
    return dict(official=official, iterations=[i for i, _ in picks], user=instructions,
                cost_usd=round(math.fsum(p["cost_usd"] for p in passes), 9), passes=passes,
                comparisons=[compare(truth, "question", "rules", r, answers) for r in (1, 2)])


def gemini_check(home):
    """Two matched additional readers. Their votes never reach the writer or gate."""
    from pipeline.web import study
    models = (study.GEMINI, study.GEMINI_35)
    folder = home / "gemini"
    truth, hashes, pins, _ = frozen_inputs(home)
    groups = [list(truth)[i:i + 10] for i in range(0, len(truth), 10)]
    design = read(folder / "design.json")
    policy = load_policy_markdown(SEED)
    system, user = kg_label.brief_prompt(policy)
    check(design["prompts"] == {"question": digest("\n".join((system, user)))}
          and design["sequence"] == ["question", "question"] and design["models"] == list(models)
          and design["policy"] == digest(policy) and all(pins[k] == design[k] for k in ("plan", "order")),
          "Mismatched Gemini comparison")
    passes = []
    for i in range(2):
        receipt = read(folder / f"pass-{i}.json")
        rid = receipt["run_id"]
        check(receipt["repeat"] == i + 1 and receipt["arm"] == "question", "Wrong repeat")
        votes, bill, _ = collect(rid, set(truth), hashes, prompt=kg_label.BRIEF, version="v0.0",
                                 groups=groups, models=models)
        rows, _ = score_pass(truth, votes, bill, models, True)
        for row in rows:
            check(row["cues"] == 200 and row["unanswered"] == 0, "Unanswered Gemini vote")
            row["cached_tokens"] = sum(b.get("cached_input_tokens") or 0 for b in bill
                                       if b["model_id"] == row["model"])
        passes.append(dict(run_id=rid, repeat=i+1, seconds=receipt["seconds"], rows=rows))
    check(passes[0]["run_id"] != passes[1]["run_id"], "Repeated run")
    return dict(schema="rush.cold-gemini/1", area="Generative_AI", n=200, judge_prompt=kg_label.BRIEF,
                question=user, models=list(models), passes=passes, order=design["order"],
                cost_usd=round(math.fsum(r["cost_usd"] for p in passes for r in p["rows"]), 9))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(gemini_check(args.directory), allow_nan=False, indent=2))
