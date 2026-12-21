#!/usr/bin/env python3
"""Compare a decision-tree run with a knowledge-graph run.

Reads the two ``experiment.json`` files and prints a Markdown report with
decision quality on the locked benchmark (test) items, cost (total, learning,
serving per 1,000 decisions), time (cycles, calls, wall time) and the
fairness checks (same split plan, same gate items, same models). No model is
called.

    python scripts/compare_policy_arms.py \
        --tree texp-20261220T010203-ab12cd \
        --graph exp-20261220T020304-ef34ab \
        --out data/tree-experiments/comparisons/genai-seed42.md

``--tree`` / ``--graph`` take an experiment id or a path. To add the graph
arm's flip rate, label the same benchmark (test) items two or more times under the
final policy version (no label cache) and pass the run ids:

        --graph-repeat-runs 20261220T030405-aaaa1111,20261220T030912-bbbb2222
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.tree import compare as cmp  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tree", required=True, help="Tree experiment id or path.")
    ap.add_argument("--graph", required=True, help="Knowledge-graph experiment id or path.")
    ap.add_argument("--runs-root", type=Path, default=None,
                    help="Labeling run folders (default: data/runs). Used to price the "
                         "graph arm's benchmark (test) leg from its run manifest.")
    ap.add_argument("--graph-repeat-runs", default=None,
                    help="Comma-separated labeling run ids (or paths) that re-label the "
                         "same benchmark (test) items under the graph's final policy; the "
                         "first is the reference.")
    ap.add_argument("--out", type=Path, default=None, help="Write the Markdown report here.")
    ap.add_argument("--json", type=Path, default=None, help="Write the comparison JSON here.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runs_root = args.runs_root or (ROOT / "data" / "runs")
    states = {}
    for kind, ref in ((cmp.TREE, args.tree), (cmp.GRAPH, args.graph)):
        path = cmp.resolve_state_path(ref, repo_root=ROOT, kind=kind)
        if not path.is_file():
            print(f"[compare] no experiment state at {path}", file=sys.stderr)
            return 2
        states[kind] = cmp.load_state(path)
        if cmp.arm_kind(states[kind]) != kind:
            print(f"[compare] {path} is a {cmp.arm_kind(states[kind])} run, "
                  f"but it was passed as --{kind}", file=sys.stderr)
            return 2

    tree = cmp.summarize_tree(states[cmp.TREE])
    graph = cmp.summarize_graph(states[cmp.GRAPH], runs_root=runs_root)
    if args.graph_repeat_runs:
        run_dirs = []
        for ref in (r.strip() for r in args.graph_repeat_runs.split(",") if r.strip()):
            run_dir = Path(ref) if Path(ref).is_dir() else runs_root / ref
            if not (run_dir / "label_votes.jsonl").is_file():
                print(f"[compare] no label_votes.jsonl in {run_dir}", file=sys.stderr)
                return 2
            run_dirs.append(run_dir)
        if len(run_dirs) < 2:
            print("[compare] --graph-repeat-runs needs at least two runs", file=sys.stderr)
            return 2
        graph["flip_rate"] = cmp.flip_rate_from_run_dirs(run_dirs)

    comparison = cmp.compare(tree, graph)
    report = cmp.render_markdown(comparison)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(comparison, indent=1, sort_keys=True) + "\n",
                             encoding="utf-8")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"[compare] wrote {args.out}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
