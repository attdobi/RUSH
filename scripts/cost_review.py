#!/usr/bin/env python3
"""Where the money of the studies went, and how much of it was needed.

Reads the records in a data folder and calls no model::

    python -m scripts.cost_review --since 2026-12-22T17:00

It answers five questions:

* ``jobs``: what every study paid for first answers, writers, trying drafts out, checks on validation
  images and final readings, and how much of that was input, cache and output.
* ``drafts``: how many rules and questions were written, tried out and kept, and what a kept one cost.
* ``finals``: every final reading with one image per request, read again in a random order and in blocks.
  How many images were needed until each comparison was clear, and does one reading say the same as five?
* ``checks``: every check of a draft, in a random order as well. How early could a hopeless one have been
  stopped, and how often would that have stopped a draft that passed?
* ``cheap_first``: a cheap reader keeps the answers it is sure of, and a dearer one reads the rest. What does
  that cost in right answers? The limits are learned on one half of the images and tried on the other half.

The answers come from ``answers.json`` of a final reading and from the lists of images that a check records
as better and worse, so nothing here depends on how the images were sent.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment import final_reading  # noqa: E402
from pipeline.providers import pricing  # noqa: E402
from pipeline.scoring.tasks import task_for_area  # noqa: E402
from scripts import ask_where_unsure  # noqa: E402

FIRST, WRITERS, TRYING, CHECKS, FINAL = (
    "first answers", "writers", "trying drafts on training images", "checks on validation images", "final readings")
SHUFFLES = 1000
BLOCK = 250
# A comparison is clear at a look when its p value is below CLEAR. After the last image ALPHA counts.
CLEAR, ALPHA = 0.001, 0.05
# A check is hopeless at a look when the draft has not set more images right than wrong by then. It is looked at
# after every tenth of the images, from the first look on.
FIRST_LOOKS = (0.2, 0.3, 0.4, 0.5)
SHARES = tuple(share / 10 for share in range(1, 11))
HALVES = 100
# Claude Sonnet 5.6 answers the simple question, and Claude Opus 5.6 where Sonnet's belief in "AI" lies between
# these limits. They were learned on training photos (EXPERIMENTS.md, "Two readers in one tree").
MIDDLE, TOP, UNSURE = "anthropic/claude-sonnet-5-6-low", "anthropic/claude-opus-5-6-low", (0.145, 0.39)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def studies(data: Path, since: str) -> Iterator[dict[str, Any]]:
    for path in sorted((data / "studies").glob("study-*/study.json")):
        study = _read(path)
        if str(study.get("started_at") or "") >= since and study.get("live"):
            yield study


def job_of(kind: str, row: Mapping[str, Any]) -> str:
    """What a line of spending paid for. ``training`` readings after a kept draft count as first answers again."""
    if row["role"] == "drafter":
        return WRITERS
    if kind == "final" or row["stage"] in ("final", "benchmark"):
        return FINAL
    if kind in ("graph", "tree"):
        return {"draft_check": TRYING, "validation": CHECKS, "recheck": CHECKS}.get(row["stage"], FIRST)
    return FIRST


def _priced(model_id: str) -> str:
    """The same model at an effort that the price table lists. Effort does not change a price."""
    names = (model_id, *(f"{model_id.rsplit('-', 1)[0]}-{effort}" for effort in ("low", "medium", "high")))
    return next((name for name in names if pricing.price_for(name)), model_id)


def parts_of(row: Mapping[str, Any]) -> dict[str, float]:
    """Split a line's cost into output, input read from the cache, and all other input."""
    model = _priced(row["model_id"])
    price = pricing.price_for(model) or {}
    output = (row.get("output_tokens") or 0) * price.get("output_per_mtok", 0.0) / 1e6
    # A line holds many requests. Priced as one, their sum would get the higher rates of a very long request, so
    # the price comes from 1,000 tokens. Claude reports cached input apart from the rest, the others inside it.
    cached = (row.get("cached_input_tokens") or 0) / 1000 * (pricing.compute_call_cost(
        model, 0 if model.startswith("anthropic/") else 1000, 0, cached_input_tokens=1000) or 0.0)
    cost = float(row.get("cost_usd") or 0.0)
    return {"output": min(output, cost), "cache": min(cached, max(0.0, cost - output)),
            "input": max(0.0, cost - output - cached)}


def jobs(found: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    by_study: dict[str, dict[str, float]] = {}
    split: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for study in found:
        costs: Counter = Counter()
        for step in study["steps"]:
            for row in (step.get("spend") or {}).get("rows") or []:
                job, cost = job_of(step["kind"], row), float(row.get("cost_usd") or 0.0)
                costs[job] += cost
                split[job, row["model_id"]].update({"usd": cost, "calls": row.get("calls") or 0,
                                                    "output_tokens": row.get("output_tokens") or 0,
                                                    **parts_of(row)})
        total = float(study.get("cost_usd_total") or 0.0)
        costs["in no step"] = total - sum(costs.values())
        by_study[f"{study['study']} {study['study_id']}"] = {
            "total": round(total, 2), **{job: round(usd, 2) for job, usd in costs.items() if abs(usd) >= .005}}
    return {"by_study": by_study,
            "by_job_and_model": [{"job": job, "model": model, **{k: round(v, 2) for k, v in row.items()}}
                                 for (job, model), row in sorted(split.items(), key=lambda x: -x[1]["usd"])]}


def _origin(rule: Mapping[str, Any]) -> str:
    return "pictures" if rule.get("by_example") else "counted" if rule.get("by_count") else "words"


def drafts(data: Path, found: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One entry for each graph or tree run: what was written, tried, checked and kept, by kind of draft."""
    out = []
    for study in found:
        for step in study["steps"]:
            for record in step.get("records") or []:
                if record["kind"] not in ("graph", "tree"):
                    continue
                folder = "experiments" if record["kind"] == "graph" else "tree-experiments"
                state = _read(data / folder / record["id"] / "experiment.json")
                if state is None:
                    continue
                cycles = state.get("cycles") or []
                costs: Counter = Counter()
                for row in (step.get("spend") or {}).get("rows") or []:
                    costs[job_of(record["kind"], row)] += float(row.get("cost_usd") or 0.0)
                entry = {"study": study["study"], "kind": record["kind"], "id": record["id"], "steps": len(cycles) - 1,
                         "kept_steps": sum(c.get("status") == "accepted" for c in cycles),
                         "usd": {job: round(usd, 2) for job, usd in costs.items()}}
                pool = state.get("pool") or []
                if record["kind"] == "graph" and pool:
                    entry["drafts"] = {origin: dict(Counter(
                        r["status"] for r in pool if _origin(r) == origin)) for origin in ("words", "pictures", "counted")}
                    entry["tried_usd"] = {origin: round(sum((r.get("trial") or {}).get("cost_usd") or 0.0
                                                            for r in pool if _origin(r) == origin), 2)
                                          for origin in ("words", "pictures", "counted")}
                elif record["kind"] == "tree":
                    entry["questions"] = dict(Counter(str(q.get("status")) for q in _pool_of_tree(state)))
                out.append(entry)
    return out


def _pool_of_tree(state: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    pool = state.get("question_pool") or state.get("pool") or []
    return list(pool.values()) if isinstance(pool, Mapping) else [q for q in pool if isinstance(q, Mapping)]


@lru_cache(maxsize=None)
def sign_p(better: int, worse: int) -> float:
    """Two-sided exact p value of so many changes one way and the other."""
    n, k = better + worse, min(better, worse)
    if not n:
        return 1.0
    if n > 1000:    # The normal approximation with its correction is as good there, and quick.
        return math.erfc((abs(better - worse) - 1) / math.sqrt(2 * n)) if better != worse else 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def in_blocks(change: np.ndarray, *, block: int = BLOCK, shuffles: int = SHUFFLES, seed: int = 0) -> dict[str, Any]:
    """Read the images in a random order until the difference is clear, many times over.

    ``change`` holds 1 for an image that only the first policy gets right, -1 for one that only the second gets
    right, and 0 for the others.
    """
    rng, n = np.random.default_rng(seed), len(change)
    ends = [*range(block, n, block), n]
    said, used = Counter(), []
    for _ in range(shuffles):
        order = change[rng.permutation(n)]
        up, down = np.cumsum(order > 0), np.cumsum(order < 0)
        for end in ends:
            better, worse = int(up[end - 1]), int(down[end - 1])
            if sign_p(better, worse) < (ALPHA if end == n else CLEAR):
                said["better" if better > worse else "worse"] += 1
                break
        else:
            said["no difference"] += 1
        used.append(end)
    return {"images": round(float(np.mean(used))), "nine_in_ten_done_by": int(np.quantile(used, .9)),
            "said": {name: round(count / shuffles, 3) for name, count in said.most_common()}}


def enough(change: np.ndarray, *, wanted: float = .95, shuffles: int = 400, seed: int = 0) -> int | None:
    """The smallest number of images, in steps of a twentieth, that shows the difference (p < 0.05) in 95% of draws."""
    rng, n = np.random.default_rng(seed), len(change)
    sign = np.sign(change.sum())
    for size in range(n // 20, n + 1, max(1, n // 20)):
        hits = 0
        for _ in range(shuffles):
            drawn = change[rng.choice(n, size, replace=False)]
            better, worse = int((drawn > 0).sum()), int((drawn < 0).sum())
            hits += np.sign(better - worse) == sign and sign_p(better, worse) < ALPHA
        if hits >= wanted * shuffles:
            return size
    return None


def finals(data: Path, found: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for study in found:
        for step in study["steps"]:
            for record in step.get("records") or []:
                folder = data / "final-readings" / str(record["id"])
                reading, answers = _read(folder / "final.json"), _read(folder / "answers.json")
                if record["kind"] != "final" or not reading or not answers or reading.get("per_request") != 1:
                    continue
                out.append({"study": study["study"], "id": record["id"], "images": len(answers["images"]),
                            "usd": round(reading.get("cost_usd_total") or 0.0, 2),
                            "usd_by_policy": [[run["policy"], run["readers"], round(run.get("cost_usd") or 0.0, 2)]
                                              for run in reading["runs"]],
                            "comparisons": _comparisons(reading["primary_reader"], answers)})
    return out


def _comparisons(reader: str, answers: Mapping[str, Any]) -> dict[str, Any]:
    truth = np.array(answers["truth"], dtype=object)
    right: dict[str, list[np.ndarray]] = defaultdict(list)
    for column in answers["columns"]:
        if column["reader"] == reader:
            right[column["policy"]].append((np.array(column["answers"], dtype=object) == truth).astype(int))
    out = {}
    names = [name for name in ("graph", "tree", "simple question") if name in right]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs = list(zip(right[a], right[b]))
            changes = [x - y for x, y in pairs]
            whole = sum(right[a]) / len(right[a]) - sum(right[b]) / len(right[b])
            out[f"{a} against {b}"] = {
                "right_more": round(float(whole.sum()), 1),
                "one_reading": [{"better": int((c > 0).sum()), "worse": int((c < 0).sum()),
                                 "p": float(f"{sign_p(int((c > 0).sum()), int((c < 0).sum())):.2g}")} for c in changes],
                "in_blocks": in_blocks(changes[0]), "enough": enough(changes[0])}
    return out


def checks(data: Path, found: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each check of a graph's draft, stopped at the first look at which the draft is not ahead."""
    rng = np.random.default_rng(0)
    out = []
    for study in found:
        for step in study["steps"]:
            for record in step.get("records") or []:
                if record["kind"] != "graph":
                    continue
                state = _read(data / "experiments" / record["id"] / "experiment.json") or {}
                for cycle in state.get("cycles") or []:
                    for screen in (cycle.get("draft_screen") or {}).get("screens") or []:
                        out.append(_check(rng, study["study"], "training", cycle["k"], screen.get("n_common"),
                                          len(screen.get("good_ids") or []), len(screen.get("bad_ids") or []),
                                          bool(screen.get("pass")), screen.get("cost_usd")))
                    gate = cycle.get("gate") or {}
                    flips = gate.get("flips") or {}
                    if cycle.get("candidate_run_id") and flips:
                        out.append(_check(rng, study["study"], "validation", cycle["k"],
                                          (gate.get("comparison") or {}).get("n_common"), flips.get("good") or 0,
                                          flips.get("bad") or 0, gate.get("decision") == "accept", None))
    return [row for row in out if row]


def _check(rng: np.random.Generator, study: str, where: str, k: int, n: int | None, good: int, bad: int,
           passed: bool, usd: float | None) -> dict[str, Any] | None:
    if not n:
        return None
    change = np.zeros(n, dtype=int)
    change[:good], change[good:good + bad] = 1, -1
    ends = [int(tenth * n / 10) - 1 for tenth in range(1, 11)]
    ahead = np.stack([np.cumsum(change[rng.permutation(n)])[ends] for _ in range(200)])
    stops = {}
    for first in FIRST_LOOKS:
        looks = range(round(first * 10), 10)
        read = [next((look / 10 for look in looks if row[look - 1] <= 0), 1.0) for row in ahead]
        stops[f"from {first:.0%}"] = {"share_read": round(float(np.mean(read)), 3),
                                      "stopped": round(float(np.mean([share < 1 for share in read])), 3)}
    return {"study": study, "where": where, "step": k, "images": n, "better": good, "worse": bad, "passed": passed,
            "usd": None if usd is None else round(usd, 3), "stops": stops}


def by_outcome(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The checks of a study together, the ones that passed apart from the others."""
    groups: dict[tuple[str, str, bool], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["study"], row["where"], row["passed"]].append(row)
    return [{"study": study, "where": where, "passed": passed, "checks": len(group),
             "images": sum(row["images"] for row in group), "usd": round(sum(row["usd"] or 0.0 for row in group), 2),
             "stops": {first: {
                 "share_read": round(sum(row["stops"][first]["share_read"] * row["images"] for row in group)
                                     / sum(row["images"] for row in group), 3),
                 "stopped": round(sum(row["stops"][first]["stopped"] for row in group), 1)}
                 for first in group[0]["stops"]}}
            for (study, where, passed), group in sorted(groups.items())]


def cheap_first(data: Path, found: Iterable[Mapping[str, Any]], cheap: str) -> list[dict[str, Any]]:
    """The cheap reader with the simple question, and every other column of the same final images behind it."""
    sets: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for study in found:
        for step in study["steps"]:
            for record in step.get("records") or []:
                folder = data / "final-readings" / str(record["id"])
                reading, answers = _read(folder / "final.json"), _read(folder / "answers.json")
                if record["kind"] == "final" and reading and answers:
                    sets[reading["split_fingerprint"]].append((reading, answers))
    out = []
    for group in sets.values():
        task = task_for_area(group[0][0]["area"])
        if not task.positive_class:
            continue
        truth = dict(zip(group[0][1]["images"], group[0][1]["truth"]))

        def sure(reader: str) -> dict[str, float]:
            """How sure a reader was of the positive label, in its first reading of the simple question."""
            return next((final_reading.judge_scores(
                [vote for key in run["ids"] for vote in exp.load_votes(data / "runs" / key)], task, reader)
                for reading, _ in group for run in reading["runs"]
                if run["policy"] == final_reading.SIMPLE and run["readers"] == [reader]), {})

        scores, middle = sure(cheap), sure(MIDDLE)
        if not scores:
            continue
        behind = {}
        for _, answers in group:
            for column in answers["columns"]:
                if column["reader"] in (MIDDLE, TOP):
                    behind.setdefault((column["reader"], column["policy"]), {
                        i: label for i, label in zip(answers["images"], column["answers"]) if label is not None})
        unsure: set[str] = set()
        if middle and (top := behind.get((TOP, final_reading.SIMPLE))):
            unsure = {i for i, score in middle.items() if UNSURE[0] <= score <= UNSURE[1]}
            behind[f"{MIDDLE}, then {TOP} where it is unsure", final_reading.SIMPLE] = ask_where_unsure.decide(
                middle, top, UNSURE, task)
        out.append({"readings": [reading["reading_id"] for reading, _ in group], "images": len(truth),
                    "cheap_alone": final_reading.score(
                        {i: _label(score, task) for i, score in scores.items()}, truth, task),
                    "behind": [{"reader": reader, "policy": policy, "alone": final_reading.score(second, truth, task),
                                "with_cheap_first": _halves(scores, second, truth, task, unsure)}
                               for (reader, policy), second in sorted(behind.items())]})
    return out


def _label(score: float, task: Any) -> str:
    (negative,) = (c for c in task.classes if c != task.positive_class)
    return str(task.positive_class) if score >= .5 else negative


def _halves(scores: Mapping[str, float], second: Mapping[str, str], truth: Mapping[str, str], task: Any,
            unsure: Collection[str]) -> list[dict[str, Any]]:
    """For each share that may be sent on: the limits of one half on the other half, averaged over many cuts.

    ``unsure`` are the images that a middle reader would pass on once more."""
    rng, images = np.random.default_rng(0), sorted(truth)
    out = []
    for share in SHARES:
        sums: Counter = Counter()
        for _ in range(HALVES):
            order = [images[i] for i in rng.permutation(len(images))]
            learn, use = order[:len(order) // 2], order[len(order) // 2:]
            limits = ask_where_unsure.learn_limits(
                [{i: scores[i] for i in learn if i in scores}], second, truth, task, share)["limits"]
            mine = {i: scores[i] for i in use if i in scores}
            labels = ask_where_unsure.decide(mine, second, limits, task)
            row = final_reading.score(labels, {i: truth[i] for i in use}, task)
            sent = [i for i, score in mine.items() if limits[0] <= score <= limits[1]]
            sums.update({"right": row["right"] / len(use), "recall": row["recall"], "fpr": row["fpr"],
                         "sent_on": len(sent) / len(use), "sent_on_twice": sum(i in unsure for i in sent) / len(use)})
        out.append({"may_send_on": share, **{k: round(v / HALVES, 4) for k, v in sums.items()}})
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--since", required=True, metavar="TIME", help="Studies that began at or after this time, UTC.")
    parser.add_argument("--cheap", default="anthropic/claude-haiku-5-5-low", help="The reader that could go first.")
    args = parser.parse_args(argv)
    found = list(studies(args.data, args.since))
    money = jobs(found)
    for title, rows in (("study", [{"study": name, **row} for name, row in money["by_study"].items()]),
                        ("job and model", money["by_job_and_model"]), ("drafts", drafts(args.data, found)),
                        ("finals", finals(args.data, found)), ("checks", by_outcome(checks(args.data, found))),
                        ("cheap first", cheap_first(args.data, found, args.cheap))):
        print(f"## {title}")
        for row in rows:
            print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
