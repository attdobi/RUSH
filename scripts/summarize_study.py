#!/usr/bin/env python3
"""Print one study as Markdown tables: spending, every growth step and the final reading.

It only reads records, so it is free and safe to run next to a live site. A study that is
still running shows what it has so far::

    python -m scripts.summarize_study study-20261222T184124-daeee0 --root PATH_WITH_DATA

``--plans`` names the private folder of the image sets. With it, a graph also shows what the
gate's test makes of two readings of the same question, and photos are counted by source.
``--points`` prints JSON instead: the right answers on validation over the time of growth, for a plot.

The numbers for ``EXPERIMENTS.md`` and the write-ups come from here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
import json
from pathlib import Path
from statistics import mean
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment import final_reading, judge_pass  # noqa: E402
from pipeline.experiment.split_plan import load_split_plan  # noqa: E402
from pipeline.scoring.tasks import task_for_area  # noqa: E402

FOLDERS = {"graph": "experiments", "tree": "tree-experiments", "final": "final-readings"}
FILES = {"graph": "experiment.json", "tree": "experiment.json", "final": "final.json"}
GROWTH = ["Step", "Draft", "Training images", "Validation: right more, less often", "p", "Recall", "FPR",
          "Result"]
COMPARED = ["Comparison", "Reader", "Images right more, less often", "Net images", "Recall, points (95%)",
            "FPR, points (95%)", "Right, points (95%)", "p", "p, corrected", "Verdict"]
POLICIES = (final_reading.SIMPLE, final_reading.GRAPH, final_reading.TREE)


def table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(cell).replace("|", "/") for cell in line) + " |" for line in lines)


def _pct(value: float | None, limits: Sequence[float] | None = None) -> str:
    if value is None:
        return ""
    return f"{100 * value:.1f}%" + (f" ({100 * limits[0]:.1f} to {100 * limits[1]:.1f})" if limits else "")


def _short(model: str) -> str:
    kind, _, name = model.rpartition("/")
    return f"{name} (Decisions)" if kind == "decisions" else name


def spending(spend: Mapping[str, Any]) -> str:
    """Cost by agent and model, largest first."""
    sums: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0, 0, 0.0])
    for row in spend.get("rows") or []:
        total = sums[row["role"], row["model_id"]]
        for i, key in enumerate(("calls", "input_tokens", "output_tokens", "cost_usd")):
            total[i] += row.get(key) or 0
    return table(["Agent", "Model", "Calls", "Input tokens", "Output tokens", "Cost"],
                 [(role, _short(model), f"{calls:,}", f"{read:,}", f"{written:,}", f"${cost:.2f}")
                  for (role, model), (calls, read, written, cost)
                  in sorted(sums.items(), key=lambda item: -item[1][3])])


# ---- growth ----------------------------------------------------------------


def _moved(good: int, bad: int, gain: int | None) -> str:
    return f"+{good} / -{bad}" + ("" if gain is None else f", {gain:+d} answers")


def _tested(check: Mapping[str, Any]) -> str:
    counts = _moved(check.get("flips_good", 0), check.get("flips_bad", 0), check.get("gain"))
    if check.get("chance_p") is not None:
        counts += f", p {check['chance_p']:.3f} of {check['chance_level']:.3f}"
    return f"{'passed' if check.get('pass') else 'failed'} ({counts})"


def _gated(gate: Mapping[str, Any]) -> list[str]:
    flips = gate.get("flips") or {}
    return [_moved(flips.get("good", 0), flips.get("bad", 0), flips.get("gain")), f"{flips.get('sign_p', 1):.3f}",
            *(f"{_pct(gate.get(f'{rate}_before'))} to {_pct(gate.get(f'{rate}_after'))}" for rate in ("recall", "fpr"))]


def _graph_drafts(cycle: Mapping[str, Any]) -> list[tuple]:
    """The text of each draft, its training check and, for the one that went there, the gate.

    That is the last one. With ``--clusters`` others can have passed before it: the rules of a group, each by
    itself, or those that wait in the pool.
    """
    *before, last = (cycle.get("draft_screen") or {}).get("screens") or [None]
    return [("; ".join(rule.get("rule") or rule.get("title") or rule["node_id"]
                       for rule in screen.get("learned") or []),
             _tested(screen), cycle.get("gate") if screen["pass"] and screen is last else None,
             "passed its own check" if screen["pass"] and screen is not last else "")
            for screen in (*before, last) if screen]


def _tree_drafts(cycle: Mapping[str, Any]) -> list[tuple]:
    rows = []
    for split in cycle.get("splits") or []:
        chosen = (split.get("chosen") or {}).get("question")
        for draft in split.get("candidates") or []:
            check = (draft.get("extra") or {}).get("training_check")
            mine = draft["question"] == chosen
            where = ", ".join([split["leaf_id"], *(other["leaf_id"] for other in draft.get("also") or [])])
            # Two questions that are checked as one change.
            first = (split.get("from_pool") or {}).get("after")
            text = f"{first['question']} If {first['answer']}: {draft['question']}" if first else draft["question"]
            rows.append((f"{text} (at {where})", _tested(check) if check else "",
                         (split.get("gate") or cycle.get("gate")) if mine else None,
                         "waits for a question below it" if mine and split["status"] == "stacked" else ""))
    return rows


def steps_of(kind: str, state: Mapping[str, Any]) -> list[list[Any]]:
    """One row per draft: what it said, how it did on training images and at the gate."""
    rows = []
    for cycle in state["cycles"]:
        if not cycle.get("k"):
            continue
        drafts = (_graph_drafts if kind == "graph" else _tree_drafts)(cycle)
        for text, tested, gate, instead in drafts:
            rows.append([cycle["k"], text, tested, *(_gated(gate) if gate else [""] * 4),
                         "kept" if gate and gate.get("decision") == "accept" else instead or "not kept"])
        if not drafts:
            rows.append([cycle["k"], f"no draft ({cycle['status'].replace('_', ' ')})", *[""] * 6])
    return rows


def grown(kind: str, state: Mapping[str, Any]) -> str:
    """How large the result is, and why growth ended."""
    accepted = [cycle for cycle in state["cycles"] if cycle["status"] == "accepted"]
    kept, done = len(accepted), f"{len(state['cycles']) - 1} of {state['k_max']} steps, "
    if kind == "graph":
        # With --clusters a step can keep several rules, and names them.
        return f"{done}{sum(len(cycle.get('rule_ids') or [cycle]) for cycle in accepted)} rules kept."
    size = lambda tree: f"{tree['max_depth']} levels and {tree['n_leaves']} predictions"  # noqa: E731
    largest = state.get("grown_tree")
    return (f"{done}{kept} checks passed. The kept tree has {size(state['current_tree'])}"
            + (f", the largest had {size(largest)}" if largest else "") + ". "
            + (f"Why it stopped: {state['growth_stopped'].rstrip('.')}." if state.get("growth_stopped") else ""))


def _right(gate: Mapping[str, Any], when: str) -> int:
    """Right answers on validation before or after a change, the mean over the gate's readings."""
    counted = gate["comparison"]
    recalled = gate[f"recall_{when}"] / counted["recall_unit"]
    if counted["rates_basis"] == "macro":
        return round(recalled)      # Every digit has the same number of images.
    return round(recalled + (1 - gate[f"fpr_{when}"]) / counted["fpr_unit"])


def growth_points(kind: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """Every kept change of a run with its minute and what it did on validation."""
    cycles = [cycle for cycle in state["cycles"] if cycle.get("k")]

    def minute(cycle: Mapping[str, Any]) -> float:
        began, ended = (datetime.fromisoformat(t) for t in (cycles[0]["started_at"], cycle["closed_at"]))
        return round((ended - began).total_seconds() / 60, 1)

    kept = []
    for cycle in cycles:
        for text, _, gate, _ in (_graph_drafts if kind == "graph" else _tree_drafts)(cycle):
            if gate and gate.get("decision") == "accept":
                kept.append({"step": cycle["k"], "minute": minute(cycle), "change": text, **{
                    f"{name}_{when}": value for when in ("before", "after") for name, value in (
                        ("right", _right(gate, when)), ("recall", gate[f"recall_{when}"]),
                        ("fpr", gate[f"fpr_{when}"]))}})
    return {"minutes": max((minute(cycle) for cycle in cycles if cycle.get("closed_at")), default=0),
            "steps": len(cycles), "stopped": state.get("growth_stopped"), "kept": kept}


def chance_check(area: str, truth: Mapping[str, str], first: list[dict], again: list[dict]) -> str:
    """The start's second reading on the validation images, scored as if it were a new policy.

    Nothing changed between the two, so whatever this finds is chance or a drift
    of the whole reading. It is shown both ways, with the gate's test.
    """
    truth, task = dict(truth), task_for_area(area)
    requests = judge_pass.requests_of(truth)
    out = []
    for before, after, name in ((first, again, "second against first"), (again, first, "first against second")):
        flips = exp.gate_comparison(before, after, truth, task=task, basis="all").get("flips") or {}
        found = exp.summed_comparison([before], [after], exp.flipped_ids({"flips": flips}), truth, task=task,
                                      requests=requests, basis="all")["flips"]
        out.append([name, _moved(found["good"], found["bad"], None), found["requests"], f"{found['sign_p']:.3f}"])
    return table(["Reading", "Right more, less often", "Requests that moved", "p, one-sided"], out)


# ---- the final reading -----------------------------------------------------


def _pairs(reading: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The primary reader's comparisons, each named after both of its sides."""
    simple, best = final_reading.SIMPLE, reading.get("best_start")
    against = {"against_best_start": f"{_short(best)} with the {simple}" if best else "",
               "against_tuned_cutoff": final_reading.TUNED, "against_asked_twice": final_reading.TWICE,
               "controls_against_simple": simple, "against_surest_pictures": final_reading.SUREST,
               "against_random_pictures": final_reading.BY_CHANCE}
    out = list((reading.get("verdicts") or {}).items())
    for block, other in against.items():
        out += [(f"{name} against {other}", c) for name, c in (reading.get(block) or {}).items()]
    return out + [(f"{arm} against {final_reading.CONTROL_OF[arm]}", c)
                  for arm, c in (reading.get("against_control") or {}).items()]


def _compared(found: Iterable[tuple[str, Mapping[str, Any]]], reader: str) -> list[list[Any]]:
    rows = []
    for name, c in found:
        if "fixed" not in c:        # An arm that did not grow has nothing to compare.
            rows.append([name, _short(reader), *[""] * 7, c["verdict"]])
            continue
        # Digits are judged on right answers alone. Older records lack the range of these.
        rates = (c.get(rate) for rate in ("recall", "fpr", "accuracy"))
        rows.append([
            name, _short(reader), _moved(c["fixed"], c["broken"], None), f"{c['gain']:+g}",
            *(f"{100 * r['change']:+.1f} ({100 * r['low']:+.1f} to {100 * r['high']:+.1f})" if r else ""
              for r in rates),
            f"{c['p']:.3g}", f"{c['p_adjusted']:.3g}" if "p_adjusted" in c else "", c.get("verdict", "not judged")])
    return rows


def final(reading: Mapping[str, Any]) -> list[str]:
    """Quality of each policy and reader, the comparisons and the verdicts."""
    primary = reading["primary_reader"]
    parts = [
        table(["Policy", "Reader", "Right", "Recall (95%)", "FPR (95%)", "Readings", "No answer"],
              [[r["policy"], _short(r["reader"]), f"{r['right']} of {r['n']}", _pct(r["recall"], r.get("recall_range")),
                _pct(r["fpr"], r.get("fpr_range")), r["readings"], r["missing"]] for r in reading["results"]]),
        table(COMPARED, _compared(_pairs(reading), primary))]
    others = [row for reader, found in reading["comparisons"].items() if reader != primary
              for row in _compared(found.items(), reader)]
    twice = [row for reader, c in (reading.get("same_question_twice") or {}).items()
             for row in _compared([("the simple question against itself", c)], reader)]
    return parts + [table(COMPARED, rows) for rows in (others, twice) if rows]


def questions(tree: Mapping[str, Any]) -> tuple[int, int]:
    """How many answers a tree's reading needed, and how many images its requests held.

    Both are zero for a tree that only splits by how sure the first answer was: it asks nobody.
    """
    asked = tree["ledger_total"].get("gate") or {"questions": 0, "calls": 0}
    return asked["questions"], asked["calls"] * (1 if tree["config"].get("question_shape") in ("single", "alone") else 10)


def use(reading: Mapping[str, Any], questions_of: Callable[[str], tuple[int, int]],
        cost_of: Callable[[Mapping[str, Any]], float] = lambda run: run["cost_usd"],
        second_of: Callable[[str], int] = lambda tree_id: 0) -> str:
    """What the primary reader does and costs per image with each policy.

    A tree starts from a reading of the simple question. Its further questions may go out with ten
    images per request, some of which only fill it up. Those are left out of the cost here.
    ``cost_of`` knows what a reading cost that was taken over from another record. ``second_of`` says how
    many images of a tree's reading needed the answer of a second reader, which then costs as much per
    image as its own reading here.
    """
    n = reading["results"][0]["n"]
    cost, answers = defaultdict(list), defaultdict(list)
    second = sum(cost_of(run) for run in reading["runs"] if run["readers"] == [reading.get("second_reader")])
    for run in reading["runs"]:
        if run["readers"] != [reading["primary_reader"]]:
            continue
        tree = run["kind"] == "tree"
        needed, asked = questions_of(run["ids"][0]) if tree else (n, n)
        others = second_of(run["ids"][0]) if tree else 0
        cost[run["policy"]].append(cost_of(run) * needed / (asked or 1) + second * others / n)
        answers[run["policy"]].append((needed + others) / n)
    rows = []
    for policy in (p for p in POLICIES if cost[p]):
        first = mean(cost[final_reading.SIMPLE_AGAIN]) if policy == final_reading.TREE else 0
        rows.append([policy, f"{mean(answers[policy]) + (policy == final_reading.TREE):.2f}",
                     f"${1000 / n * (mean(cost[policy]) + first):.3f}"])
    return table(["Policy", "Answers per image", "Cost per 1,000 images"], rows)


def where(reader: str, answers: Mapping[str, Any], groups: Sequence[str]) -> list[str]:
    """The primary reader's right answers by group of images, and its most common mistakes.

    All numbers are averages over its readings.
    """
    truth, got = answers["truth"], defaultdict(list)
    for column in answers["columns"]:
        if column["reader"] == reader and column["policy"] in POLICIES:
            got[column["policy"]].append(column["answers"])
    policies = [p for p in POLICIES if got[p]]

    def counted(what: Callable[[str, str, str | None], Any]) -> dict[str, Counter]:
        return {p: Counter(what(*image) for labels in got[p] for image in zip(groups, truth, labels, strict=True))
                for p in policies}

    def cells(sums: Mapping[str, Counter], key: Any) -> list[str]:
        return [f"{sums[p][key] / len(got[p]):.1f}" for p in policies]

    right = counted(lambda group, true, label: group if label == true else None)
    out = [table(["Images", "Number", *policies],
                 [[group, size, *cells(right, group)] for group, size in sorted(Counter(groups).items())])]
    if len(set(truth)) > 2:
        wrong = counted(lambda _, true, label: None if label in (true, None) else (true, label))
        common = sum(wrong.values(), Counter())
        del common[None]
        out.append(table(["Mistake", *policies], [[f"{true} read as {label}", *cells(wrong, (true, label))]
                                                  for (true, label), _ in common.most_common(12)]))
    return out


# ---- the study -------------------------------------------------------------


def _records(step: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The kind and the id of each record of a step, with the one that is being written."""
    running = [(step["kind"], step["run_id"])] if step["status"] == "running" and step.get("run_id") else []
    return [*((row["kind"], row["id"]) for row in step["records"]), *running]


def summarize(root: Path, study_id: str, plans: Path | None = None, points: bool = False) -> str:
    data = root / "data"

    def read(*path: str) -> Any:
        return json.loads(data.joinpath(*path).read_text(encoding="utf-8"))

    def votes(run_id: str) -> list[dict]:
        path = data / "runs" / run_id / "label_votes.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def questions_of(tree_id: str) -> tuple[int, int]:
        return questions(read(FOLDERS["tree"], tree_id, FILES["tree"]))

    def cost_of(run: Mapping[str, Any]) -> float:
        if not (earlier := run.get("taken_from")):
            return run["cost_usd"]
        found = (cost_of(one) for one in read(FOLDERS["final"], earlier, FILES["final"])["runs"]
                 if one["policy"] == run["policy"] and set(one["ids"]) & set(run["ids"]))
        return sum(found)

    def second_of(tree_id: str) -> int:
        rows = (json.loads(line) for line in (data / FOLDERS["tree"] / tree_id / "answers.jsonl").read_text(
            encoding="utf-8").splitlines() if '"second reader"' in line)
        return len({row["image_id"] for row in rows})

    def by_group(step: Mapping[str, Any], state: Mapping[str, Any], answers: Mapping[str, Any]) -> list[str]:
        groups = answers["truth"]
        if len(set(groups)) == 2 and plans:
            manifest = plans / load_split_plan(plans / step["plan"])["manifest"]
            rows = (json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip())
            source = {row["sample_id"]: row["dataset"] for row in rows}
            groups = [f"{source[i]}, {label}" for i, label in zip(answers["images"], groups, strict=True)]
        return where(state["primary_reader"], answers, groups)

    study = read("studies", study_id, "study.json")
    if points:
        return json.dumps({kind: growth_points(kind, read(FOLDERS[kind], name, FILES[kind]))
                           for step in study["steps"] for kind, name in _records(step)
                           if kind in ("graph", "tree") and (data / FOLDERS[kind] / name / FILES[kind]).is_file()},
                          ensure_ascii=False, indent=1) + "\n"
    parts = [f"# {study['title']}", (
        f"`{study_id}`, {study['status']}{' (' + study['stop_reason'] + ')' if study.get('stop_reason') else ''}, "
        f"{study['started_at']} to {study.get('finished_at') or 'now'}, code `{study['git_commit']}`, "
        f"**${study['cost_usd_total']:.2f}**"), "## Spending", spending(study.get("spend") or {})]
    # Further readings of the start, for the chance check of the graph they belong to.
    again = [(record["reading"], record["id"]) for step in study["steps"] if step["kind"] == "judges"
             for record in step["records"] if record.get("reading")]
    for step in study["steps"]:
        records = _records(step)
        parts.append(f"## {step['title']}\n\n{step['status']}, ${step.get('cost_usd') or 0:.2f}, records "
                     + (", ".join(f"`{name}`" for _, name in records) or "none yet"))
        for kind, name in records:
            if kind not in FOLDERS or not (data / FOLDERS[kind] / name / FILES[kind]).is_file():
                continue
            state = read(FOLDERS[kind], name, FILES[kind])
            if kind == "final":
                parts += final(state) if state.get("results") else []
                if state.get("results") and (data / FOLDERS[kind] / name / "answers.json").is_file():
                    parts += [use(state, questions_of, cost_of, second_of), *by_group(step, state, read(FOLDERS[kind], name, "answers.json"))]
                continue
            parts += [grown(kind, state), table(GROWTH, steps_of(kind, state))]
            if kind == "graph" and again and plans and len(state["judge_models"]) == 1:
                plan = load_split_plan(plans / step["plan"])
                labels = exp.load_truth_labels(plans / plan["manifest"], task=task_for_area(step["area"]),
                                               restrict_ids=plan["gate_ids"])
                second = [vote for n, run_id in again if n == min(again)[0] for vote in votes(run_id)
                          if vote["image_id"] in labels]
                parts += ["Two readings of the starting question against each other:", chance_check(
                    step["area"], labels, votes(state["cycles"][0]["test_run_id"]), second)]
    return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("study_id")
    ap.add_argument("--root", type=Path, default=ROOT, help="The folder that holds data/ (default: this checkout).")
    ap.add_argument("--plans", type=Path, help="The private folder of the image sets, for the check against chance.")
    ap.add_argument("--points", action="store_true", help="Print the course of growth as JSON, for a plot.")
    args = ap.parse_args(argv)
    print(summarize(args.root, args.study_id, args.plans, args.points), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
