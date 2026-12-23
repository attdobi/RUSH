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
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

FATES = ("kept", "refused at validation", "refused in training", "good score, not checked", "score too low",
         "wording refused", "not tried out")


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


def fate(rule: Mapping[str, Any], min_net: int) -> str:
    """At which point a rule of the pool ended."""
    if rule["status"] in ("kept", "refused at validation", "refused in training"):
        return rule["status"]
    if rule["status"] == "invalid":
        return "wording refused"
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


def graph(state: Mapping[str, Any], *, most: int) -> dict[str, Any]:
    pool, min_net = state.get("pool") or [], state.get("pool_min_net") or 0
    by_id = {r["rule_id"]: r for r in pool}
    stages = calls_by_stage(state)
    steps, refused = [], []
    for cycle in state["cycles"]:
        k = int(cycle.get("k") or 0)
        if not k:
            continue
        tried = [r for r in pool if (r.get("trial") or {}).get("step") == k]
        checks = []
        for screen in (cycle.get("draft_screen") or {}).get("screens", []):
            rule = by_id.get(screen.get("rule_id"), {})
            checks.append({"rule": screen.get("rule_id"), "sort": sort_of(rule) if rule else None,
                           "kind": f"{rule.get('true')} read as {rule.get('label')}",
                           "score": (rule.get("trial") or {}).get("net"), "passed": screen["pass"], **flips_of(screen)})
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
            "together": together(tried, min_net=max(1, min_net), most=most)})
    ended = {sort: Counter(fate(r, min_net) for r in pool if sort_of(r) == sort) for sort in
             dict.fromkeys(map(sort_of, pool))}
    return {
        "arm": "graph", "id": state["experiment_id"], "area": state["area"],
        "settings": {key: state.get(key) for key in (
            "writers", "rules_by_example", "example_pictures", "trial_part", "pool_min_net", "idle_rounds",
            "draft_attempts", "screen_alpha", "gate_flip_alpha", "k_max", "batch_size", "concurrency")},
        "status": state["status"], "ended": state.get("growth_stopped") or state.get("stop_reason") or state.get("phase"),
        "drafts": len(pool), "fates": dict(sum(ended.values(), Counter())),
        "by_sort": {sort: dict(n) for sort, n in ended.items()},
        "steps": steps, "refused": sorted(refused, key=lambda c: (c["p"] is None, c["p"])),
        "usd": state.get("cost_usd_total")}


def tree(state: Mapping[str, Any], *, most: int) -> dict[str, Any]:
    pool = state.get("pool") or []
    steps, refused = [], []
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
            if split["status"] != "accepted":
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
            "places_tried": sum(len(q["tried"]) for q in pool), "steps": steps,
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
        return out
    out += [f"    {sort}: {ended}" for sort, ended in run["by_sort"].items()]
    for s in run["steps"]:
        out.append(f"  step {s['step']}: {s['status']}, {s['minutes']} min, ${s['usd']}, {s['lasting_mistakes']} lasting "
                   f"mistakes, {s['new_drafts']} new drafts, {s['good_scores']} good scores for "
                   f"{s['kinds_with_a_good_score']} kinds of mistake, scores {s['scores']}")
        for c in s["checks"]:
            out.append(f"    check {c['rule']} ({c['sort']}, {c['kind']}): score {c['score']}, {c['better']} better, "
                       f"{c['worse']} worse, p {c['p']} (limit {c['limit']}), own label {c.get('own label')}, "
                       f"{'passed' if c['passed'] else 'refused'}")
        if v := s["validation"]:
            out.append(f"    validation {v['rule']}: {v['better']} better, {v['worse']} worse, p {v['p']}, "
                       f"{'kept' if v['passed'] else 'refused'}")
        out.append("    requests: " + ", ".join(f"{name} {n['calls']:,} (${n['usd']})" for name, n in s["requests"].items()))
        out += [f"    together {n}: {t['rule']} ({t['sort']}, {t['kind']}) fixed {t['fixed']}, "
                f"{t['fixed_that_no_other_did']} of them new, broke {t['broke_in_all']}, adds {t['adds']}"
                for n, t in enumerate(s["together"], start=1)]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="graph runs (exp-...) and tree runs (texp-...)")
    ap.add_argument("--study", help="all growth runs of this study")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="the checkout that holds data/")
    ap.add_argument("--most", type=int, default=12, help="how many rules side by side, or refused questions, to list")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if not args.ids and not args.study:
        ap.error("name a run or a study")
    runs = [(tree if state["experiment_id"].startswith("texp-") else graph)(state, most=args.most)
            for state in records(args.root, args.ids, args.study)]
    print(json.dumps(runs, ensure_ascii=False, indent=1) if args.json else "\n\n".join("\n".join(lines(r)) for r in runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
