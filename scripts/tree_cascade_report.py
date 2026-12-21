#!/usr/bin/env python3
"""Cost vs quality of a cheap tree router with escalation to a full prompt.

Reads a finished tree run (its ``traces/`` folder, written by every run of
``scripts/run_tree_experiment.py``) and a second source of labels for the
same items, typically the knowledge-graph arm's judges reading the full
policy prompt. For every threshold it computes what happens if items whose
tree confidence is below it are escalated to the second source: macro F1,
accuracy, share escalated and cost per 1,000 decisions. Nothing is called:
both sources' answers and costs were already paid for, so the whole curve
is free.

The threshold is picked on the validation (gate) items and read off the benchmark (test) curve
at that same threshold. When the second source has no gate answers, the
report leaves the threshold unset.

Typical use, after the small run (see docs/runbook-tree-vs-graph.md):

    # 1. score the grown tree with the Decisions API (one call per image)
    python scripts/run_tree_experiment.py --area Generative_AI \\
        --models decisions/gpt-6-luna --ask-scope tree --k-max 0 \\
        --init-tree data/tree-experiments/<tree-run>/tree.final.json \\
        --split-plan <plan> --validation-final --flip-repeats 2 \\
        --live --allow-spend --max-cost-usd 0.25

    # 2. the cascade against the graph arm's full-prompt judges
    python scripts/tree_cascade_report.py \\
        --tree-run data/tree-experiments/<decisions-run> \\
        --escalate graph:<graph-experiment-id>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.scoring._common import load_label_votes  # noqa: E402
from pipeline.tree import trace  # noqa: E402
from pipeline.tree.compare import load_state, resolve_state_path  # noqa: E402
from pipeline.tree.model import DecisionTree  # noqa: E402


def graph_run_ids(state: Mapping[str, Any]) -> dict[str, str | None]:
    """The graph arm's child runs that labeled the validation (gate) and benchmark (test) items
    under its FINAL policy version."""
    gate: str | None = None
    for cycle in state.get("cycles") or []:
        if cycle.get("test_run_id"):
            gate = cycle["test_run_id"]
        if cycle.get("status") == "accepted" and cycle.get("candidate_run_id"):
            gate = cycle["candidate_run_id"]
    final = ((state.get("benchmark") or {}).get("final") or {})
    return {"gate": gate, "validation": final.get("run_id")}


def resolve_escalation(spec: str, *, runs_root: Path) -> dict[str, Any]:
    """``graph:<id or dir>``, ``document:<tree run>`` or ``runs:<benchmark dir>[,<gate dir>]``."""
    kind, _, ref = spec.partition(":")
    if not ref:
        raise ValueError("--escalate needs kind:reference")
    if kind == "graph":
        path = resolve_state_path(ref, repo_root=ROOT, kind="graph")
        state = load_state(path)
        ids = graph_run_ids(state)
        return {
            "kind": "graph", "source": state.get("experiment_id") or ref,
            "policy_version": state.get("current_version"),
            "models": state.get("judge_models") or state.get("models"),
            "validation": runs_root / ids["validation"] if ids["validation"] else None,
            "gate": runs_root / ids["gate"] if ids["gate"] else None,
        }
    if kind == "document":
        path = resolve_state_path(ref, repo_root=ROOT, kind="tree")
        state = load_state(path)
        doc = ((state.get("benchmark") or {}).get("document") or {})
        if not doc.get("run_id"):
            raise ValueError(f"{ref} has no document readout")
        return {
            "kind": "document", "source": state.get("experiment_id") or ref,
            "policy_version": doc.get("version"), "models": doc.get("models"),
            "validation": path.parent / "document-runs" / doc["run_id"], "gate": None,
        }
    if kind == "runs":
        parts = [Path(p) for p in ref.split(",") if p]
        return {
            "kind": "runs", "source": ",".join(_repo_relative(p) for p in parts),
            "policy_version": None, "models": None,
            "validation": parts[0], "gate": parts[1] if len(parts) > 1 else None,
        }
    raise ValueError("--escalate kind must be graph, document or runs")


def _votes(run_dir: Path | None) -> list[dict[str, Any]] | None:
    if run_dir is None:
        return None
    path = Path(run_dir) / "label_votes.jsonl"
    return load_label_votes(path) if path.is_file() else None


def second_source_alone(
    traces: Sequence[Mapping[str, Any]], escalation: Mapping[str, Mapping[str, Any]],
    classes: Sequence[str],
) -> dict[str, Any]:
    """Quality and cost of the second source on the same items, with no tree.

    Accuracy and macro F1 cover the items it decided; ``accuracy_all_items``
    counts an undecided item (a panel tie) as wrong. Cost covers every item it
    was asked about, decided or not, since a tie is paid for too.
    """
    pairs, cost, missing = [], 0.0, 0
    for t in traces:
        row = escalation.get(t["image_id"])
        if row is None:
            missing += 1
            continue
        cost += float(row.get("cost_usd") or 0.0)
        if row.get("label") is None:
            missing += 1
            continue
        pairs.append((str(row["label"]), str(t["truth"])))
    metrics = trace.label_metrics(pairs, classes)
    n = len(traces)
    correct = sum(1 for label, truth in pairs if label == truth)
    return {**metrics, "no_decision": missing,
            "accuracy_all_items": round(correct / n, 4) if n else None,
            "cost_usd": round(cost, 6),
            "cost_per_1k_decisions_usd": round(cost / n * 1000, 4) if n else None}


def probability_cut_report(
    gate_traces: Sequence[Mapping[str, Any]], val_traces: Sequence[Mapping[str, Any]],
    classes: Sequence[str], *, positive: str | None, legacy_grid: bool = False,
) -> dict[str, Any] | None:
    """The tree alone, read through its soft P(positive) with a cut picked on
    gate items. None when the task is not binary or no trace has a complete
    soft distribution (path scope)."""
    if len(classes) != 2:
        return None
    positive = positive or ("gen_ai" if "gen_ai" in classes else None)
    if positive not in classes:
        return None
    gate_curve = trace.probability_cut_curve(gate_traces, classes, positive,
                                             legacy_grid=legacy_grid)
    picked = trace.pick_cut(gate_curve, legacy_grid=legacy_grid)
    # The benchmark never proposes a candidate, even if none can be fit.
    cuts = [row["cut"] for row in gate_curve]
    val_curve = trace.probability_cut_curve(val_traces, classes, positive, cuts,
                                            legacy_grid=legacy_grid)
    coverage = {"validation": trace.probability_coverage(gate_traces, positive),
                "benchmark": trace.probability_coverage(val_traces, positive)}
    if picked is None and not coverage["benchmark"]["n_usable"]:
        return None
    at_picked = (next(r for r in val_curve if r["cut"] == picked["cut"])
                 if picked is not None else None)
    at_half = trace.probability_cut_curve(val_traces, classes, positive, [0.5],
                                          legacy_grid=legacy_grid)[0]
    return {
        "positive": positive,
        "method": "legacy_grid" if legacy_grid else "validation_observed",
        "comparator": ">" if legacy_grid else ">=",
        "coverage": coverage,
        "picked_on": f"gate items ({len(gate_traces)})" if picked else None,
        "picked": picked,
        "auc": {"gate": trace.probability_auc(gate_traces, positive) if gate_traces else None,
                "validation": trace.probability_auc(val_traces, positive)},
        "validation_at_picked": at_picked,
        "validation_at_half": at_half,
        "gate_curve": gate_curve,
        "validation_curve": val_curve,
    }


def _rates_at_cut(traces: Sequence[Mapping[str, Any]], positive: str, cut: float, *,
                  legacy_grid: bool = False) -> dict[str, Any]:
    """Right of n, recall and false-positive rate. Unanswered items count as wrong."""
    right = tp = fp = pos = neg = 0
    for t in traces:
        if t.get("truth") is None:
            continue
        p = trace._positive_probability(t, positive)  # noqa: SLF001
        is_pos = t["truth"] == positive
        pos += is_pos
        neg += not is_pos
        if p is None:
            continue
        said_pos = p > cut if legacy_grid else p >= cut
        right += said_pos == is_pos
        tp += said_pos and is_pos
        fp += said_pos and not is_pos
    n = pos + neg
    return {"n": n, "right": right, "accuracy": round(right / n, 4) if n else None,
            "recall": round(tp / pos, 4) if pos else None,
            "fpr": round(fp / neg, 4) if neg else None}


def build_cut_report(*, tree_run: Path, model: str | None,
                     positive: str | None = None, legacy_grid: bool = False) -> dict[str, Any]:
    """The tree alone, read through its soft P(positive) with the cut picked on
    the validation (gate) items and applied unchanged to the benchmark items.
    Written into the run folder so the number is traceable from the record.

    Names: the tree run's own files call the gate items ``gate`` and the
    benchmark items ``validation`` (names from before 20 December); this
    report uses validation and benchmark."""
    tree = DecisionTree.load(tree_run / "tree.final.json")
    version = tree.version
    traces_dir = tree_run / "traces"
    bench_traces = trace.load_traces(traces_dir / f"validation-{version}.jsonl")
    gate_path = traces_dir / f"gate-{version}.jsonl"
    gate_traces = trace.load_traces(gate_path) if gate_path.is_file() else []
    models = sorted({t["model_id"] for t in bench_traces})
    chosen = model or (models[0] if len(models) == 1 else None)
    if chosen not in models:
        raise ValueError(f"pick --model from {models}")
    bench_traces = [t for t in bench_traces if t["model_id"] == chosen]
    gate_traces = [t for t in gate_traces if t["model_id"] == chosen]
    classes = list(tree.classes)
    cut_report = probability_cut_report(gate_traces, bench_traces, classes, positive=positive,
                                        legacy_grid=legacy_grid)
    if cut_report is None:
        raise ValueError("no probability cut: the task is not binary or the traces have no "
                         "complete soft distribution (ask scope tree is needed)")
    if cut_report["picked"] is None:
        raise ValueError("no validation (gate) traces to pick the cut on")
    pos = cut_report["positive"]
    cut = float(cut_report["picked"]["cut"])
    state = load_state(tree_run)
    selection = ("the original grid by accuracy, then macro F1 and the lower middle tie"
                 if legacy_grid else "observed scores by accuracy, taking the upper midpoint "
                 "of the first longest run of tied cuts")
    return {
        "schema": "rush.tree_probability_cut/1",
        "tree_run": state.get("experiment_id") or tree_run.name,
        "model": chosen,
        "tree_version": version,
        "positive": pos,
        "method": cut_report["method"],
        "comparator": cut_report["comparator"],
        "coverage": cut_report["coverage"],
        "rule": (f"Label {pos} when the tree's soft P({pos}) {cut_report['comparator']} cut. "
                 f"Select on validation (gate) from {selection}. "
                 "Apply the same cut to the benchmark"),
        "cut": cut,
        "picked_on": f"validation (gate) items ({len(gate_traces)})",
        "validation_at_cut": _rates_at_cut(gate_traces, pos, cut, legacy_grid=legacy_grid),
        "benchmark_at_cut": _rates_at_cut(bench_traces, pos, cut, legacy_grid=legacy_grid),
        "benchmark_at_half": _rates_at_cut(bench_traces, pos, 0.5, legacy_grid=legacy_grid),
        "auc": {"validation": cut_report["auc"]["gate"],
                "benchmark": cut_report["auc"]["validation"]},
        "validation_curve": cut_report["gate_curve"],
        "benchmark_curve": cut_report["validation_curve"],
        "note": "The 0.5 comparison uses the soft label probability. The run's original "
                "hard decision applies 0.5 at each step. Unanswered items count as wrong.",
    }


def _coverage_text(report: Mapping[str, Any]) -> str:
    coverage = report.get("coverage")
    if not coverage:
        return ""
    parts = [f"{name.capitalize()} {row['n_usable']}/{row['n']} scored with probabilities "
             f"({row['unanswered']} unanswered, including {row['defaulted']} defaulted)"
             for name, row in coverage.items()]
    return ". ".join(parts) + ". Unanswered items count as wrong. AUC uses answered items only."


def render_cut_markdown(report: Mapping[str, Any]) -> str:
    b, v, h = report["benchmark_at_cut"], report["validation_at_cut"], report["benchmark_at_half"]
    return "\n".join([
        f"# Probability cut: {report['model']} on tree {report['tree_version']} "
        f"({report['tree_run']})",
        "",
        report["rule"] + ".",
        "",
        "| Items | Rule | Right | Recall | FPR |",
        "| --- | --- | --- | --- | --- |",
        f"| Validation | cut {report['cut']} | {v['right']} of {v['n']} | {_num(v['recall'])} | "
        f"{_num(v['fpr'])} |",
        f"| Benchmark | cut {report['cut']} | {b['right']} of {b['n']} | {_num(b['recall'])} | "
        f"{_num(b['fpr'])} |",
        f"| Benchmark | Soft 0.5 | {h['right']} of {h['n']} | {_num(h['recall'])} | {_num(h['fpr'])} |",
        "",
        _coverage_text(report),
        "",
        f"AUC: validation {_num(report['auc']['validation'])}, benchmark "
        f"{_num(report['auc']['benchmark'])}.",
        "",
    ])


def _repo_relative(path: Path) -> str:
    """A path inside the checkout as ``<repo>``-relative text (the repo is
    public, so no absolute path is written)."""
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).name


def _money(value: Any) -> str:
    return "n/a" if value is None else f"${float(value):.4f}"


def _num(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    val = report["validation"]
    lines = [
        f"# Cascade: {report['model']} on tree {report['tree_version']}, "
        f"escalating to {report['escalation']['kind']} ({report['escalation']['source']})",
        "",
        f"Confidence: `{report['confidence_key']}`. " +
        (f"Threshold picked on {report['picked_on']}: **{report['picked']['rule']}**."
         if report["picked"] else "No threshold selected. Validation answers were unavailable."),
        "",
        "| Benchmark | Escalated | Macro F1 | Accuracy | Cost per 1,000 |",
        "| --- | --- | --- | --- | --- |",
        f"| Tree alone | 0% | {_num(val['tree_alone']['macro_f1'])} | "
        f"{_num(val['tree_alone']['accuracy'])} | "
        f"{_money(val['tree_alone']['cost_per_1k_decisions_usd'])} |",
        f"| Second source alone | 100% | {_num(val['second_alone']['macro_f1'])} | "
        f"{_num(val['second_alone']['accuracy'])} | "
        f"{_money(val['second_alone']['cost_per_1k_decisions_usd'])} |",
    ]
    at = val.get("at_picked")
    if at:
        lines.append(
            f"| Cascade at the picked threshold | {100 * (at['escalated_share'] or 0):.0f}% | "
            f"{_num(at['macro_f1'])} | {_num(at['accuracy'])} | "
            f"{_money(at['cost_per_1k_decisions_usd'])} |"
        )
    tree_summary = val.get("tree_aggregate", {})
    if tree_summary.get("items_with_default"):
        lines += ["", f"The tree followed a default branch on "
                  f"{tree_summary['items_with_default']} benchmark items. "
                  "They count as wrong unless the second source answers correctly."]
    undecided = val["second_alone"].get("no_decision") or 0
    if undecided:
        lines += ["", f"The second source left {undecided} item(s) undecided (a tie). Its macro F1 "
                  "and accuracy above cover only the items it decided; over all items its "
                  f"accuracy is {_num(val['second_alone'].get('accuracy_all_items'))}, and its "
                  "cost counts every item. In the cascade an undecided item keeps the tree's label."]
    cut = report.get("probability_cut")
    if cut and cut.get("picked"):
        at, half = cut["validation_at_picked"], cut["validation_at_half"]
        lines += [
            "", "## The tree's probabilities with a cut-off picked on the validation (gate) set",
            "",
            f"Label `{cut['positive']}` when the tree's soft P({cut['positive']}) "
            f"{cut.get('comparator', '>')} cut. Picked on {cut['picked_on']}: **{cut['picked']['cut']}** "
            f"(gate accuracy {_num(cut['picked']['accuracy'])}). Rank AUC: gate "
            f"{_num(cut['auc']['gate'])}, benchmark {_num(cut['auc']['validation'])}. "
            "Same answers and cost as the tree alone.", "",
            _coverage_text(cut), "",
            "| Benchmark | Macro F1 | Accuracy |", "| --- | --- | --- |",
            f"| Cut {cut['picked']['cut']} (picked on gate) | {_num(at['macro_f1'])} | "
            f"{_num(at['accuracy'])} |",
        ]
        if half:
            lines.append(f"| Cut 0.5 | {_num(half['macro_f1'])} | {_num(half['accuracy'])} |")
        lines += ["", "| Cut | Validation (gate) accuracy | Benchmark accuracy |",
                  "| --- | --- | --- |"]
        for g, v in zip(cut["gate_curve"], cut["validation_curve"]):
            lines.append(f"| {g['cut']} | {_num(g['accuracy'])} | {_num(v['accuracy'])} |")
    lines += ["", "## Benchmark curve", "",
              "| Rule | Escalated | Macro F1 | Accuracy | Cost per 1,000 |",
              "| --- | --- | --- | --- | --- |"]
    for row in val["curve"]:
        lines.append(
            f"| {row['rule']} | {row['escalated']} ({100 * (row['escalated_share'] or 0):.0f}%) | "
            f"{_num(row['macro_f1'])} | {_num(row['accuracy'])} | "
            f"{_money(row['cost_per_1k_decisions_usd'])} |"
        )
    lines += ["", "Costs are what both sources were measured to cost on these items. "
              "The cascade's cost counts the tree for every item and the second source "
              "only for escalated ones.", ""]
    return "\n".join(lines)


def build_report(
    *, tree_run: Path, model: str | None, escalation: Mapping[str, Any],
    escalate_model: str, key: str, thresholds: Sequence[float] = trace.DEFAULT_THRESHOLDS,
    positive: str | None = None, legacy_grid: bool = False,
) -> dict[str, Any]:
    state = load_state(tree_run)
    tree = DecisionTree.load(tree_run / "tree.final.json")
    version = tree.version
    traces_dir = tree_run / "traces"
    val_path = traces_dir / f"validation-{version}.jsonl"
    if not val_path.is_file():
        raise FileNotFoundError(f"{val_path} not found (run with --validation-final)")
    val_traces = trace.load_traces(val_path)
    gate_path = traces_dir / f"gate-{version}.jsonl"
    gate_traces = trace.load_traces(gate_path) if gate_path.is_file() else []
    models = sorted({t["model_id"] for t in val_traces})
    chosen = model or (models[0] if len(models) == 1 else None)
    if chosen not in models:
        raise ValueError(f"pick --model from {models}")
    val_traces = [t for t in val_traces if t["model_id"] == chosen]
    gate_traces = [t for t in gate_traces if t["model_id"] == chosen]
    classes = tree.classes

    val_votes = _votes(escalation.get("validation"))
    if val_votes is None:
        raise FileNotFoundError(f"no label_votes.jsonl in {escalation.get('validation')}")
    val_esc = trace.escalation_from_votes(val_votes, model=escalate_model)
    gate_votes = _votes(escalation.get("gate"))
    gate_esc = trace.escalation_from_votes(gate_votes, model=escalate_model) if gate_votes else None

    val_curve = trace.cascade_curve(val_traces, val_esc, classes, key=key, thresholds=thresholds)
    if gate_esc and any(gate_esc.get(t["image_id"], {}).get("label") in classes
                        for t in gate_traces):
        gate_curve = trace.cascade_curve(gate_traces, gate_esc, classes, key=key,
                                         thresholds=thresholds)
        picked = trace.pick_threshold(gate_curve)
        picked_on = f"gate items ({len(gate_traces)})"
    else:
        gate_curve = []
        picked = picked_on = None
    at_picked = None
    if picked is not None:
        at_picked = next(r for r in val_curve if r["threshold"] == picked["threshold"])
    return {
        "probability_cut": probability_cut_report(gate_traces, val_traces, classes,
                                                  positive=positive, legacy_grid=legacy_grid),
        "schema": "rush-tree-cascade/1",
        "tree_run": state.get("experiment_id"),
        "tree_version": version,
        "tree_fingerprint": tree.fingerprint(),
        "model": chosen,
        "confidence_key": key,
        "escalation": {**{k: (_repo_relative(v) if isinstance(v, Path) else v)
                          for k, v in escalation.items()},
                       "label_from": escalate_model},
        "picked_on": picked_on,
        "picked": picked,
        "gate": {"n": len(gate_traces), "curve": gate_curve},
        "validation": {
            "n": len(val_traces),
            "tree_alone": val_curve[0],
            "second_alone": second_source_alone(val_traces, val_esc, classes),
            "at_picked": at_picked,
            "curve": val_curve,
            "tree_aggregate": trace.aggregate(val_traces, classes, key=key)["models"][chosen],
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tree-run", type=Path, required=True,
                    help="A finished tree run folder, or its experiment id.")
    ap.add_argument("--model", default=None,
                    help="The router whose traces decide first (needed when the run "
                         "has several).")
    ap.add_argument("--escalate", default=None,
                    help="graph:<graph experiment id or folder> | document:<tree run "
                         "with --document-final> | runs:<benchmark (test) run dir>[,<validation (gate) run dir>]. "
                         "Without it, only the probability cut is written "
                         "(<tree-run>/probability_cut.json and .md; binary tasks, ask scope tree).")
    ap.add_argument("--escalate-model", default="system",
                    help="Take the second source's panel majority (system, default) or "
                         "one judge's label (its model id).")
    ap.add_argument("--confidence", choices=list(trace.CONFIDENCE_KEYS), default="soft")
    ap.add_argument("--legacy-grid", action="store_true",
                    help="Replay the old tree probability grid with strict > and macro F1 "
                         "as the first tie-break. Validation still selects the cut.")
    ap.add_argument("--positive", default=None,
                    help="Binary tasks: the class whose soft probability is cut "
                         "(default gen_ai when the task has it).")
    ap.add_argument("--runs-root", type=Path, default=ROOT / "data" / "runs")
    ap.add_argument("--out", type=Path, default=None,
                    help="Where to write the JSON (default <tree-run>/cascade.json); the "
                         "Markdown goes next to it.")
    args = ap.parse_args(argv)

    tree_run = args.tree_run
    if not tree_run.exists():
        tree_run = resolve_state_path(str(args.tree_run), repo_root=ROOT, kind="tree").parent
    if args.escalate is None:
        try:
            cut = build_cut_report(tree_run=tree_run, model=args.model, positive=args.positive,
                                   legacy_grid=args.legacy_grid)
        except (OSError, ValueError, KeyError) as exc:
            print(f"[cascade] {exc}", file=sys.stderr)
            return 2
        out = args.out or tree_run / "probability_cut.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cut, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        markdown = render_cut_markdown(cut)
        out.with_suffix(".md").write_text(markdown, encoding="utf-8")
        print(markdown)
        print(f"[cascade] wrote {_repo_relative(out)} and {_repo_relative(out.with_suffix('.md'))}")
        return 0
    try:
        escalation = resolve_escalation(args.escalate, runs_root=args.runs_root)
        report = build_report(tree_run=tree_run, model=args.model, escalation=escalation,
                              escalate_model=args.escalate_model, key=args.confidence,
                              positive=args.positive, legacy_grid=args.legacy_grid)
    except (OSError, ValueError, KeyError) as exc:
        print(f"[cascade] {exc}", file=sys.stderr)
        return 2
    out = args.out or tree_run / "cascade.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    markdown = render_markdown(report)
    out.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"[cascade] wrote {out} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
