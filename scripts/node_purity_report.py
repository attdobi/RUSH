#!/usr/bin/env python3
"""Purity per policy node from answers already paid for (no model call).

Graph runs: every decisive judge vote in the given run folders'
``label_votes.jsonl`` is evidence for each node it cites (``l2_label`` and
``policy_citations``). Votes of several runs on the same image are merged,
so two single-judge runs read as a two-judge panel.

    python scripts/node_purity_report.py graph data/runs/<run_a> data/runs/<run_b> \\
        --split-plan data/split-plans/<plan>.json --role gate

Tree runs: the purity of every node of a recorded tree on the run's own
answers, for the items of one role.

    python scripts/node_purity_report.py tree data/tree-experiments/<texp-id> \\
        --tree t2 --split-plan data/split-plans/<plan>.json --role gate

``--role`` picks the plan's items: ``fit`` (training), ``gate`` (validation)
or ``dev`` (both). The benchmark (test) items are refused unless
``--allow-benchmark`` is given: reading them to steer growth would leak.
Truth comes from the manifest (``--manifest``, default: the GenAI manifest
of this checkout). Output is a Markdown table, or JSON with ``--json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.experiment import purity  # noqa: E402
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS  # noqa: E402

ROLES = ("fit", "gate", "dev", "benchmark")


def _truth(manifest: Path | None, area: str) -> dict[str, str]:
    from pipeline import experiment as exp
    from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, genai_manifest_default

    task = MNIST_MULTICLASS if area == "MNIST_Digits" else GENAI_BINARY
    path = manifest or (MNIST_SAMPLE_MANIFEST if area == "MNIST_Digits"
                        else genai_manifest_default())
    return exp.load_truth_labels(path, task=task)


def _ids(plan: dict[str, Any] | None, role: str, allow_benchmark: bool) -> set[str] | None:
    if plan is None:
        return None
    if role == "benchmark" and not allow_benchmark:
        raise SystemExit("refusing to read benchmark (test) items without --allow-benchmark")
    return set({
        "fit": plan["fit_ids"], "gate": plan["gate_ids"],
        "dev": [*plan["fit_ids"], *plan["gate_ids"]], "benchmark": plan["validation_ids"],
    }[role])


def graph_report(run_dirs: list[Path], *, truth: dict[str, str], ids: set[str] | None,
                 task: Any, fp_cost: float) -> dict[str, Any]:
    votes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in run_dirs:
        with (run / "label_votes.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                vote = json.loads(line)
                image_id = str(vote.get("image_id"))
                if ids is not None and image_id not in ids:
                    continue
                votes[image_id].append(vote)
    records = [{"image_id": i, "sme_truth": truth[i], "votes": v}
               for i, v in sorted(votes.items()) if i in truth]
    table = purity.graph_node_purity(records, classes=task.classes,
                                     positive_class=task.positive_class, fp_cost=fp_cost,
                                     abstain=task.abstain)
    return {"kind": "graph", "runs": [r.name for r in run_dirs], "n_images": len(records),
            "rows": purity.compact_purity_table(table),
            "growth_target": purity.graph_growth_target(table)}


def tree_report(run_dir: Path, *, tree_version: str, truth: dict[str, str],
                ids: set[str] | None, task: Any, fp_cost: float) -> dict[str, Any]:
    from pipeline.tree import growth
    from pipeline.tree.answers import AnswerStore
    from pipeline.tree.model import DecisionTree

    state = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    models = list(state["judge_models"])
    tree = DecisionTree.load(run_dir / "trees" / f"{tree_version}.json")
    store = AnswerStore(run_dir / "answers.jsonl")
    by_image: dict[str, str] = {}
    for row in store.rows():
        by_image.setdefault(row.image_id, row.image_key)
    image_ids = sorted(i for i in by_image if (ids is None or i in ids) and i in truth)
    samples = growth.make_samples(image_ids, models, truth)
    answers = {(i, m): store.answers_for(by_image[i], m) for i in image_ids for m in models}
    decisions = growth.route(tree, samples, answers)
    rows = growth.node_report(tree, samples, decisions, positive_class=task.positive_class,
                              fp_cost=fp_cost)
    return {"kind": "tree", "run": run_dir.name, "tree": tree_version, "models": models,
            "n_images": len(image_ids), "rows": rows}


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def markdown(report: dict[str, Any]) -> str:
    lines = []
    if report["kind"] == "graph":
        lines.append(f"Graph node purity, {report['n_images']} images, runs "
                     + ", ".join(report["runs"]))
        lines.append("")
        lines.append("| node | votes | AI / real | gini | recall | FPR | F1 | acc | errors "
                     "| judges wrong | hint |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in report["rows"]:
            cc = r["class_counts"] or {}
            lines.append(
                f"| {r['node']} | {r['n_samples']} | {cc.get('gen_ai', 0)} / "
                f"{cc.get('not_gen_ai', 0)} | {_fmt(r['gini'])} | {_fmt(r['recall'])} | "
                f"{_fmt(r['fpr'])} | {_fmt(r['f1'])} | {_fmt(r['accuracy'])} | "
                f"{r['errors']} | {r['n_models_wrong']} | {r['hint']} |")
        t = report.get("growth_target")
        if t:
            lines.append("")
            lines.append(f"Growth target: {t['node']} ({t['hint']}), error mass "
                         f"{t['error_mass']}, runner-up {', '.join(t['runner_up']) or '-'}")
    else:
        lines.append(f"Tree node purity, {report['tree']} of {report['run']}, "
                     f"{report['n_images']} images x {len(report['models'])} routers")
        lines.append("")
        lines.append("| node | kind | samples | AI / real | gini | recall | FPR | acc | "
                     "errors | question or label |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in report["rows"]:
            cc = r["class_counts"] or {}
            d = r["decisions"]
            text = r["question"] if r["kind"] == "question" else f"-> {r['label']}"
            lines.append(
                f"| {r['node_id']} | {r['kind']} | {r['n_samples']} | {cc.get('gen_ai', 0)} / "
                f"{cc.get('not_gen_ai', 0)} | {_fmt(r['gini'])} | {_fmt(d.get('recall'))} | "
                f"{_fmt(d.get('fpr'))} | {_fmt(d.get('accuracy'))} | {r['errors']} | "
                f"{text} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind", choices=["graph", "tree"])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--tree", default=None, help="Tree version in the run's trees/ (tree kind).")
    ap.add_argument("--split-plan", type=Path, default=None)
    ap.add_argument("--role", choices=ROLES, default="dev")
    ap.add_argument("--allow-benchmark", action="store_true")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--area", default="Generative_AI")
    ap.add_argument("--fp-cost", type=float, default=1.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    task = MNIST_MULTICLASS if args.area == "MNIST_Digits" else GENAI_BINARY
    plan = json.loads(args.split_plan.read_text(encoding="utf-8")) if args.split_plan else None
    ids = _ids(plan, args.role, args.allow_benchmark)
    truth = _truth(args.manifest, args.area)
    if args.kind == "graph":
        report = graph_report(args.runs, truth=truth, ids=ids, task=task, fp_cost=args.fp_cost)
    else:
        if len(args.runs) != 1 or not args.tree:
            raise SystemExit("tree kind takes one run folder and --tree")
        report = tree_report(args.runs[0], tree_version=args.tree, truth=truth, ids=ids,
                             task=task, fp_cost=args.fp_cost)
    report["role"] = args.role
    print(json.dumps(report, indent=1) if args.json else markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
