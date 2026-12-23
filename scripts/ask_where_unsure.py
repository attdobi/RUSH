#!/usr/bin/env python3
"""Let a better model decide only where the first reader is unsure. Arithmetic on stored answers.

A judge says how sure it is of every answer. Below one limit on how sure it is of the positive label
the image counts as negative, above a second limit as positive, and in between another model decides.
Both limits are learned on training images that the two have read. Then they stand, and a completed
final reading, in which both have read the same images, shows what the pair is worth. No model is called::

    python -m scripts.ask_where_unsure --plan PLANS/GenAI-pairs.validation.json \\
        --first genai-pairs/start --second genai-second-reader/second --reading final-...

``--first`` and ``--second`` name the training answers: a judges' step of an earlier study, or
``label_votes.jsonl`` files. With ``--policy graph`` the first reader answers with the graph's rules.
Its training answers have to be given with the same rules then. ``--limits`` applies limits that were
fixed before.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import accumulate
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from pipeline import experiment as exp
from pipeline.experiment import final_reading, judge_pass, verdict
from pipeline.io_paths import REPO_ROOT
from pipeline.scoring.tasks import ScoringTask, task_for_area
from scripts import run_study

Answers = Mapping[str, str]
Scores = Mapping[str, float]
SHARES = (0.1, 0.2, 0.3, 0.4, 0.5)
UNSURE = "the second model where the first is unsure"
ALONE = "the second model alone"


def learn_limits(readings: Sequence[Scores], second: Answers, truth: Answers, task: ScoringTask,
                 most_asked: float) -> dict[str, Any]:
    """The two limits with the most right answers that send at most this share of the images on.

    ``readings`` holds how sure the first reader was of the positive label, one entry per reading. Each
    limit lies halfway between two scores that occur. If several pairs are as good, the one that asks least counts.
    """
    seen: dict[float, list[tuple[bool, bool]]] = defaultdict(list)
    for scores in readings:
        for i, score in scores.items():
            seen[score].append((truth[i] == task.positive_class, second.get(i) == truth[i]))
    marks = sorted(seen)
    n = sum(map(len, seen.values()))
    cuts = [0.0, *((a + b) / 2 for a, b in zip(marks, marks[1:])), 1.0]
    negative = list(accumulate((sum(not yes for yes, _ in seen[m]) for m in marks), initial=0))
    positive = list(accumulate((sum(yes for yes, _ in seen[m]) for m in marks), initial=0))
    right = list(accumulate((sum(ok for _, ok in seen[m]) for m in marks), initial=0))
    best = max(((negative[a] + right[b] - right[a] + positive[-1] - positive[b], -asked, a, b)
                for a in range(len(cuts)) for b in range(a, len(cuts))
                if (asked := negative[b] + positive[b] - negative[a] - positive[a]) <= most_asked * n))
    return {"limits": (round(cuts[best[2]], 6), round(cuts[best[3]], 6)), "right": best[0] / len(readings),
            "asked": -best[1] / n, "learned_on": n / len(readings)}


def decide(scores: Scores, second: Answers, limits: tuple[float, float], task: ScoringTask) -> dict[str, str]:
    """The first reader's answer outside the limits, the second one's in between."""
    (negative,) = (c for c in task.classes if c != task.positive_class)
    low, high = limits
    return {i: negative if score < low else str(task.positive_class) if score > high else second[i]
            for i, score in scores.items() if score < low or score > high or i in second}


def votes_of(name: str) -> list[list[dict]]:
    """The training answers of a judges' step, or of one file, by reading."""
    if Path(name).is_file():
        return [exp.load_votes(Path(name).parent)]
    step = run_study.earlier_step(name, live=True)
    if step is None:
        raise SystemExit(f"{name} is no file and no step of a study")
    readings: dict[int, list[str]] = defaultdict(list)
    for record in step["records"]:
        if record["images"] == "training":
            readings[record["reading"]].append(record["id"])
    return [[vote for path in judge_pass.vote_files(run_study.ROOT, ids) for vote in exp.load_votes(path.parent)]
            for _, ids in sorted(readings.items())]


def evaluate(reading: dict, truth: Answers, limits: tuple[float, float], task: ScoringTask, *,
             policy: str, second_model: str, votes: Mapping[str, list[dict]],
             others: Mapping[str, Sequence[Answers]], against: Sequence[str] = ()) -> dict[str, Any]:
    """The pair on the final images, one entry per reading of the first model.

    It gets a verdict against the second model alone and against the policies named in ``against``.
    """
    first_model = reading["primary_reader"]
    policies = (final_reading.SIMPLE, final_reading.SIMPLE_AGAIN) if policy == final_reading.SIMPLE else (policy,)
    alone = next(final_reading.judge_answers(votes[run["ids"][0]], task)[second_model]
                 for run in reading["runs"] if run["readers"] == [second_model])
    scores = [final_reading.judge_scores([vote for key in run["ids"] for vote in votes[key]], task, first_model)
              for run in reading["runs"] if run["readers"] == [first_model] and run["policy"] in policies]
    rows: dict[str, Sequence[Answers]] = {UNSURE: [decide(one, alone, limits, task) for one in scores],
                                          ALONE: [alone], **others}

    def compare(name: str) -> dict[str, Any]:
        pair, other = rows[UNSURE], list(rows[name])
        if len(other) == 1:     # It was read once, and stands beside every reading of the pair.
            other *= len(pair)
        both = min(len(pair), len(other))
        return verdict.compare(truth, other[:both], pair[:both], positive=task.positive_class)

    return {"limits": limits,
            "asked": fmean(sum(limits[0] <= s <= limits[1] for s in one.values()) / len(truth) for one in scores),
            "results": {name: final_reading.average(answers, truth, task) for name, answers in rows.items()},
            "against": verdict.decide({name: compare(name) for name in (ALONE, *against)},
                                      max_loss=verdict.MAX_LOSS)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True, help="A plan with the training images that both have read.")
    parser.add_argument("--first", nargs="+", default=[], metavar="ANSWERS", help="Training answers of the first reader.")
    parser.add_argument("--second", metavar="ANSWERS", help="Training answers of the second model.")
    parser.add_argument("--limits", type=float, nargs=2, metavar=("LOW", "HIGH"), help="In place of learning them.")
    parser.add_argument("--reading", metavar="FINAL", help="A completed final reading with both models.")
    parser.add_argument("--policy", default=final_reading.SIMPLE, help="What the first reader answers with.")
    parser.add_argument("--second-model", default="anthropic/claude-opus-5-6-low")
    parser.add_argument("--against", action="append", default=[], metavar="POLICY",
                        help="Another policy of the final reading to test against. Repeatable.")
    args = parser.parse_args(argv)
    if bool(args.limits) == bool(args.first and args.second):
        parser.error("give --limits, or --first and --second to learn them")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    task = task_for_area(plan["area"])
    out: dict[str, Any] = {}
    if args.limits:
        pairs = [tuple(args.limits)]
    else:
        manifest = args.plan.with_name(plan["manifest"])
        truth = exp.load_truth_labels(manifest, task=task, restrict_ids=plan["fit_ids"])
        second = final_reading.judge_answers(votes_of(args.second)[0], task)[args.second_model]
        readings = []
        for name in args.first:
            for votes in votes_of(name):
                (model,) = final_reading.judge_answers(votes, task)
                scores = final_reading.judge_scores(votes, task, model)
                readings.append({i: s for i, s in scores.items() if i in truth})
        out["learned"] = {f"at most {share:.0%}": learn_limits(readings, second, truth, task, share)
                          for share in SHARES}
        pairs = list(dict.fromkeys(row["limits"] for row in out["learned"].values()))
    if args.reading:
        folder = REPO_ROOT / "data" / "final-readings" / args.reading
        reading = json.loads((folder / "final.json").read_text(encoding="utf-8"))
        answers = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
        truth = dict(zip(answers["images"], answers["truth"]))
        others: dict[str, list[Answers]] = defaultdict(list)
        for column in answers["columns"]:
            if column["reader"] == reading["primary_reader"]:
                others[column["policy"]].append(
                    {i: label for i, label in zip(answers["images"], column["answers"]) if label is not None})
        votes = {key: exp.load_votes(REPO_ROOT / "data" / "runs" / key)
                 for run in reading["runs"] if run["kind"] == "judges" for key in run["ids"]}
        out["reading"] = args.reading
        out["pairs"] = [evaluate(reading, truth, limits, task, policy=args.policy, second_model=args.second_model,
                                 votes=votes, others=others, against=args.against) for limits in pairs]
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
