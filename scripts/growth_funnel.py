"""Where the drafts of a growth run ended, step by step, and what they would have added to each other.

A graph or a tree that stays small does not say why. Its stored record does: how many rules or questions
were written, how many were tried out, which score each one got, at which check the others fell and how
close they came, and how long and how expensive every step was. This script counts that. It reads
``data/experiments`` and ``data/tree-experiments``, asks no model and writes nothing.

    python -m scripts.growth_funnel --study study-20261223T094113-3a4e0b
    python -m scripts.growth_funnel exp-... texp-... --json

``together`` answers another question about a graph: which rules of one step were good at different mistakes,
so that they could have been kept side by side. It adds up what each did alone when it was tried out. That is
an upper limit. Rules read together disturb each other, and only a new run could show by how much.

With ``--both-ways`` the script also opens the stored answers of every trial (``data/runs``) and looks at what the
score left out. The score counts the answers that a rule turned to its own label. A rule can also turn answers
away from that label: right ones, which it then breaks, and wrong ones, which it sets right.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any


def minutes(cycle: Mapping[str, Any]) -> float | None:
    if not cycle.get("closed_at"):
        return None
    start, end = (datetime.fromisoformat(cycle[key].replace("Z", "+00:00")) for key in ("started_at", "closed_at"))
    return round((end - start).total_seconds() / 60, 1)


def sort_of(rule: Mapping[str, Any]) -> str:
    """In words, by example with one kind of mistake or with several, or by count."""
    if rule.get("by_count"):
        return "by count"
    if rule.get("by_example"):
        return "pictures, several kinds" if rule["label"] == "several" else "pictures, one kind"
    return "in words"


def fate(rule: Mapping[str, Any], min_net: int, checked: Collection[str] = ()) -> str:
    """At which point a rule of the pool ended. ``checked`` are the rules that failed the training check.

    Runs before 24 December 2026 did not write that down for the rules of their last step.
    """
    if rule["status"] in ("kept", "refused at validation", "refused in training"):
        return rule["status"]
    if rule["status"] == "invalid":
        return "wording refused"
    if rule.get("tried"):
        # With --clusters, a rule that validation refused together with others stays in the pool.
        return rule["tried"][-1]["outcome"]
    if rule["rule_id"] in checked:
        return "refused in training"
    if not rule.get("trial"):
        return "not tried out"
    return "good score, not checked" if rule["trial"]["net"] >= min_net else "score too low"


def calls_by_stage(state: Mapping[str, Any]) -> dict[int, dict[str, dict[str, float]]]:
    """Requests and dollars of every step, by what they were for."""
    out: dict[int, dict[str, dict[str, float]]] = {}
    for row in (state.get("spend") or {}).get("rows", []):
        name = row["stage"] if row["role"] == "judge" else row["role"]
        at = out.setdefault(int(row["step"]), {}).setdefault(name, {"calls": 0, "usd": 0.0})
        at["calls"] += row["calls"]
        at["usd"] = round(at["usd"] + row["cost_usd"], 2)
    return out


def flips_of(found: Mapping[str, Any]) -> dict[str, Any]:
    """Better, worse and the p value of a check, whatever its record calls them."""
    about = found.get("about") or {}
    return {"better": found.get("flips_good", found.get("good")), "worse": found.get("flips_bad", found.get("bad")),
            "p": found.get("chance_p", found.get("sign_p")), "limit": found.get("chance_level"),
            **({"own label": [about["label"], about["good"], about["bad"]]} if about else {})}


def together(rules: Iterable[Mapping[str, Any]], *, min_net: int, most: int) -> list[dict[str, Any]]:
    """Rules tried out in the same step, the best first, and what each adds that the ones before it do not.

    A mistake counts for the first rule that sets it right. Every right answer that a rule broke counts against it.
    """
    left = [r for r in rules if r.get("trial")]
    fixed: set[str] = set()
    out: list[dict[str, Any]] = []
    while left and len(out) < most:
        own = {id(r): len(set(r["trial"]["fixed_ids"]) - fixed) - r["trial"]["broke_in_all"] for r in left}
        best = max(left, key=lambda r: (own[id(r)], r["trial"]["net"]))
        if own[id(best)] < min_net:
            break
        new = set(best["trial"]["fixed_ids"]) - fixed
        out.append({"rule": best["rule_id"], "sort": sort_of(best), "kind": f"{best['true']} read as {best['label']}",
                    "fixed": best["trial"]["fixed"], "fixed_that_no_other_did": len(new),
                    "broke_in_all": best["trial"]["broke_in_all"], "adds": round(own[id(best)])})
        fixed |= new
        left.remove(best)
    return out


def answers_of(root: Path, run_id: str) -> dict[str, str]:
    """The label of every image in one stored reading: the most common one, if the judges are several."""
    votes: dict[str, list[str]] = {}
    for line in (root / "data/runs" / run_id / "label_votes.jsonl").read_text(encoding="utf-8").splitlines():
        vote = json.loads(line)
        votes.setdefault(str(vote["image_id"]), []).append(str(vote.get("label")))
    return {i: Counter(labels).most_common(1)[0][0] for i, labels in votes.items()}


def both_ways(state: Mapping[str, Any], root: Path) -> dict[str, dict[str, Any]]:
    """What each rule of a graph did to the answers that its score did not count, from the stored readings.

    The score of a trial counts the answers that the rule turned to its own label. ``away_broke`` are right
    answers with that label that the rule turned into something else, ``away_fixed`` lasting mistakes with
    that label that it set right. A trial reads only some of the images, so both are counted for all of them,
    as the score counts what a rule broke. A rule for mistakes of every kind has no label of its own, and its
    score counts everything already.
    """
    kept = [int(c["k"]) for c in state["cycles"] if c.get("status") == "accepted"]
    said = {r["run_id"]: r["label"] for r in state.get("judge_requests") or []}
    out: dict[str, dict[str, Any]] = {}
    # With --clusters, the score itself counts both ways.
    for rule in [] if state.get("clusters") else state.get("pool") or []:
        trial = rule.get("trial")
        label = rule["true"] if rule.get("favors") == "several" else rule.get("favors")
        if not trial or label == "several":
            continue
        k = trial["step"]
        since = max((n for n in kept if n < k), default=0)
        runs = [p["run_id"] for p in state.get("passes") or [] if since < p["step"] <= k and (
            p["stage"] == "training" or re.search("answers without a new rule$", said.get(p["run_id"], "")))]
        records = json.loads((root / "data/runs" / runs[0] / "scoring/misalignment.json").read_text(encoding="utf-8"))
        truth = {str(r["image_id"]): str(r["sme_truth"]) for r in records["records"]}
        before = [answers_of(root, name) for name in runs]
        look = set.intersection(*(set(one) for one in before)) - {e["image_id"] for e in rule.get("examples") or []}
        after = answers_of(root, trial["run_id"])
        right = {i for i in look if truth[i] == label and all(one[i] == label for one in before)}
        wrong = {i for i in look if truth[i] != label and all(one[i] == label for one in before)}
        broke = [i for i in right & after.keys() if after[i] != label]
        fixed = [i for i in wrong & after.keys() if after[i] == truth[i]]
        away_broke = len(broke) * len(right) / max(1, len(right & after.keys()))
        away_fixed = len(fixed) * len(wrong) / max(1, len(wrong & after.keys()))
        out[rule["rule_id"]] = {
            "label": label, "score": trial["net"], "away_fixed": round(away_fixed, 1), "away_broke": round(away_broke, 1),
            "both_ways": round(trial["fixed"] - trial["broke_in_all"] + away_fixed - away_broke)}
    return out


def graph(state: Mapping[str, Any], *, most: int, answers: Path | None = None) -> dict[str, Any]:
    pool, min_net = state.get("pool") or [], state.get("pool_min_net") or 0
    by_id = {r["rule_id"]: r for r in pool}
    stages = calls_by_stage(state)
    also = both_ways(state, answers) if answers else {}
    steps, refused = [], []
    for cycle in state["cycles"]:
        k = int(cycle.get("k") or 0)
        if not k:
            continue
        tried = [r for r in pool if (r.get("trial") or {}).get("step") == k]
        checks = []
        for screen in (cycle.get("draft_screen") or {}).get("screens", []):
            rule = by_id.get(screen.get("rule_id"), {})
            checks.append({"rule": screen.get("rule_id") or " + ".join(screen.get("rule_ids", [])),
                           "sort": sort_of(rule) if rule else "together",
                           "kind": f"{rule['true']} read as {rule['label']}" if rule else "several",
                           "score": (rule.get("trial") or {}).get("net"), "passed": screen["pass"], **flips_of(screen),
                           **{name: [screen.get(f"{name}_before"), screen.get(f"{name}_after")]
                              for name in ("recall", "fpr")}})
        gate = cycle.get("gate")
        found = {**flips_of(gate["flips"] or {}), "rule": checks[-1]["rule"] if checks else None,
                 "passed": gate["decision"] == "accept"} if gate else None
        refused += [{"step": k, "check": "training", **c} for c in checks if not c["passed"]]
        if found and not found["passed"]:
            refused.append({"step": k, "check": "validation", **found})
        steps.append({
            "step": k, "status": cycle["status"], "minutes": minutes(cycle), "usd": cycle.get("cost_usd"),
            "lasting_mistakes": (cycle.get("repeated_mistakes") or {}).get("to_look_at"),
            "new_drafts": sum(r["step"] == k for r in pool),
            "writers_failed": sum(row.get("error") is not None for row in (cycle.get("pool") or {}).get("sheets", [])),
            "last_tried_here": len(tried), "scores": sorted((r["trial"]["net"] for r in tried), reverse=True),
            "good_scores": sum(r["trial"]["net"] >= min_net for r in tried),
            "kinds_with_a_good_score": len({(r["label"], r["true"]) for r in tried if r["trial"]["net"] >= min_net
                                            and r["label"] != "several"}),
            "checks": checks, "validation": found, "requests": stages.get(k, {}),
            **({"both_ways": [{"rule": r["rule_id"], **also[r["rule_id"]]} for r in tried if r["rule_id"] in also]}
               if answers else {}),
            "together": together(tried, min_net=max(1, min_net), most=most)})
    failed = {c["rule"] for c in refused if c["check"] == "training"}
    ended = {sort: Counter(fate(r, min_net, failed) for r in pool if sort_of(r) == sort) for sort in
             dict.fromkeys(map(sort_of, pool))}
    return {
        "arm": "graph", "id": state["experiment_id"], "area": state["area"],
        "settings": {key: state.get(key) for key in (
            "clusters", "writers", "rules_by_example", "example_pictures", "trial_part", "pool_min_net", "idle_rounds",
            "draft_attempts", "screen_alpha", "gate_flip_alpha", "k_max", "batch_size", "concurrency")},
        "status": state["status"], "ended": state.get("growth_stopped") or state.get("stop_reason") or state.get("phase"),
        "drafts": len(pool), "fates": dict(sum(ended.values(), Counter())),
        "by_sort": {sort: dict(n) for sort, n in ended.items()},
        "steps": steps, "refused": sorted(refused, key=lambda c: (c["p"] is None, c["p"])),
        "usd": state.get("cost_usd_total")}


def end_of(split: Mapping[str, Any]) -> str:
    """What became of a question at one branch. A refusal keeps the reason the record gives, without its numbers."""
    if split["status"] == "accepted":
        return "kept"
    if split["status"] == "stacked":
        return "waits for a question below it"
    if split.get("gate"):
        return "refused at validation"
    reason = ((split.get("candidates") or [{}])[0]).get("reject_reason") or "not kept"
    return "in training: " + re.sub(r"\d[\d.,]*%?", "N", reason)


def tree(state: Mapping[str, Any], *, most: int) -> dict[str, Any]:
    pool = state.get("pool") or []
    steps, refused, ends = [], [], Counter()
    for cycle in state["cycles"]:
        k = int(cycle.get("k") or 0)
        if not k:
            continue
        checks = []
        for split in cycle.get("splits", []):
            one = (split.get("candidates") or [{}])[0]
            training = (one.get("extra") or {}).get("training_check") or {}
            gate = split.get("gate")
            row = {"branch": split["leaf_id"], "question": one.get("question"), "status": split["status"],
                   "score": (split.get("from_pool") or {}).get("net"),
                   "training": flips_of(training) if training else None,
                   "why": None if one.get("valid") else one.get("reject_reason"),
                   "validation": flips_of(gate["flips"] or {}) if gate else None}
            checks.append(row)
            ends[end_of(split)] += 1
            if split["status"] not in ("accepted", "stacked"):
                refused.append({"step": k, "check": "validation" if gate else "training", **row})
        steps.append({"step": k, "status": cycle["status"], "minutes": minutes(cycle), "usd": cycle.get("cost_usd"),
                      "writers": len((cycle.get("pool") or {}).get("sheets", [])),
                      "new_questions": (cycle.get("pool") or {}).get("n_questions", 0), "checks": checks})
    # What a question set right and broke on the training images nobody saw, best p first.
    def closeness(row: Mapping[str, Any]) -> float:
        found = row["validation"] or row["training"] or {}
        return 1.0 if found.get("p") is None else found["p"]
    return {"arm": "tree", "id": state["experiment_id"], "area": state["area"], "status": state["status"],
            "ended": state.get("growth_stopped"), "questions": len(pool), "fates": dict(Counter(q["status"] for q in pool)),
            "places_tried": sum(len(q["tried"]) for q in pool), "checks": dict(ends.most_common()), "steps": steps,
            "refused": sorted(refused, key=closeness)[:most], "requests": calls_by_stage(state),
            "usd": state.get("cost_usd_total")}


def records(root: Path, ids: Sequence[str], study: str | None) -> list[dict[str, Any]]:
    found = list(ids)
    if study:
        steps = json.loads((root / "data/studies" / study / "study.json").read_text(encoding="utf-8"))["steps"]
        found += [r["id"] for step in steps if step["kind"] in ("graph", "tree") for r in step.get("records", [])]
    return [json.loads((root / "data" / ("tree-experiments" if name.startswith("texp-") else "experiments") / name
                        / "experiment.json").read_text(encoding="utf-8")) for name in found]


def lines(run: Mapping[str, Any]) -> list[str]:
    out = [f"{run['id']}  {run['area']}  {run['arm']}  {run['status']}  ${run['usd']}", f"  ended: {run['ended']}",
           f"  drafts by where they ended: {run['fates']}"]
    if run["arm"] == "tree":
        kept = [s for s in run["steps"] if s["status"] == "accepted"]
        out.append(f"  {run['questions']} questions, {len(run['steps'])} steps, {len(kept)} kept, "
                   f"{sum(s['writers'] > 0 for s in run['steps'])} rounds of writers")
        out.append(f"  checks at a branch by how they ended: {run['checks']}")
        out += [f"  step {s['step']}: {s['status']}, {s['minutes']} min, ${s['usd']}, {s['writers']} writers, "
                f"{len(s['checks'])} branches" for s in run["steps"]]
        out += [f"  refused in {r['check']}, step {r['step']}, {r['branch']}: {r[r['check']] or r['why']}, {r['question']}"
                for r in run["refused"]]
        return out
    out += [f"    {sort}: {ended}" for sort, ended in run["by_sort"].items()]
    for s in run["steps"]:
        out.append(f"  step {s['step']}: {s['status']}, {s['minutes']} min, ${s['usd']}, {s['lasting_mistakes']} lasting "
                   f"mistakes, {s['new_drafts']} new drafts, {s['good_scores']} good scores for "
                   f"{s['kinds_with_a_good_score']} kinds of mistake, scores {s['scores']}")
        for c in s["checks"]:
            out.append(f"    check {c['rule']} ({c['sort']}, {c['kind']}): score {c['score']}, {c['better']} better, "
                       f"{c['worse']} worse, p {c['p']} (limit {c['limit']}), own label {c.get('own label')}, "
                       f"recall {c['recall']}, FPR {c['fpr']}, {'passed' if c['passed'] else 'refused'}")
        if v := s["validation"]:
            out.append(f"    validation {v['rule']}: {v['better']} better, {v['worse']} worse, p {v['p']}, "
                       f"{'kept' if v['passed'] else 'refused'}")
        out.append("    requests: " + ", ".join(f"{name} {n['calls']:,} (${n['usd']})" for name, n in s["requests"].items()))
        out += [f"    together {n}: {t['rule']} ({t['sort']}, {t['kind']}) fixed {t['fixed']}, "
                f"{t['fixed_that_no_other_did']} of them new, broke {t['broke_in_all']}, adds {t['adds']}"
                for n, t in enumerate(s["together"], start=1)]
        out += [f"    both ways {b['rule']}: score {b['score']}, away from {b['label']} {b['away_fixed']} set right and "
                f"{b['away_broke']} broken, in all {b['both_ways']}" for b in s.get("both_ways", [])]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="graph runs (exp-...) and tree runs (texp-...)")
    ap.add_argument("--study", help="all growth runs of this study")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="the checkout that holds data/")
    ap.add_argument("--most", type=int, default=12, help="how many rules side by side, or refused questions, to list")
    ap.add_argument("--both-ways", action="store_true",
                    help="graphs only: count from the stored answers what the score of a trial left out")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if not args.ids and not args.study:
        ap.error("name a run or a study")
    runs = [tree(state, most=args.most) if state["experiment_id"].startswith("texp-") else
            graph(state, most=args.most, answers=args.root if args.both_ways else None)
            for state in records(args.root, args.ids, args.study)]
    print(json.dumps(runs, ensure_ascii=False, indent=1) if args.json else "\n\n".join("\n".join(lines(r)) for r in runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
