#!/usr/bin/env python3
"""Compare growth rules on a planted weak-cue world. A SIMULATION, not a measurement.

No model is called. Routers answer from :func:`pipeline.tree.simulate.
weak_signal_strategy`: every drafted question is a weak, noisy cue (yes-rate
``0.5 +- s/2`` by class with ``s`` below ``--max-strength``), so no single
question separates the classes. That is the regime the 2026-12-20 runs
pointed at (100 training images, leaves that starve, one wrong answer
sending an image down the wrong branch). The drafter writes fresh questions
each call. Every arm gets the same split plan, seed tree, drafter, routers
and gate; the benchmark (test) images are scored once at the end.

Arms: the single tree with the original leaf rule (most errors) and with
the impurity rule (best-first), and boosted question trees with the soft
and the hard gate (see docs/DESIGN-impurity-guided-growth.md).

    python scripts/simulate_growth_rules.py --seeds 5 --k-max 8
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.experiment.split_plan import build_split_plan  # noqa: E402
from pipeline.scoring.tasks import GENAI_BINARY  # noqa: E402
from pipeline.tree.answers import FakeRouter, ImageRef  # noqa: E402
from pipeline.tree.boost_crank import BoostConfig, BoostCrank  # noqa: E402
from pipeline.tree.crank import TreeConfig, TreeCrank  # noqa: E402
from pipeline.tree.model import DecisionTree  # noqa: E402
from pipeline.tree.simulate import weak_signal_strategy  # noqa: E402

POS, NEG = "gen_ai", "not_gen_ai"


@dataclass(frozen=True)
class _Rec:
    sample_id: str
    split: str
    sme_label: str
    sha256: str = ""


def _world(seed: int, *, fit_n: int, gate_n: int, bench_n: int):
    per_class = (fit_n + gate_n) // 2 + 20
    records = []
    for label in (POS, NEG):
        records += [_Rec(f"s{seed}_dev_{label}_{i:03d}", "dev_golden", label)
                    for i in range(per_class)]
        records += [_Rec(f"s{seed}_lock_{label}_{i:03d}", "holdout", label)
                    for i in range(bench_n // 2 + 5)]
    plan = build_split_plan(records, area="Generative_AI", seed=seed, gate_n=gate_n,
                            fit_n=fit_n, validation_n=bench_n)
    truth = {r.sample_id: r.sme_label for r in records}
    images = {r.sample_id: ImageRef(image_id=r.sample_id, sha256=f"sha-{r.sample_id}")
              for r in records}
    return plan, truth, images


def _drafter(n: int, tag: str):
    counter = itertools.count(1)

    def _chat(messages: list[dict[str, Any]], **_: Any) -> str:
        return json.dumps({"candidates": [
            {"question": f"Is simulated cue {tag}-{next(counter)} present?", "rationale": "sim"}
            for _ in range(n)]})

    return _chat


def _seed_tree() -> DecisionTree:
    t = DecisionTree.stump(area="Generative_AI", classes=(POS, NEG), label=NEG)
    return t.split_leaf("r", question="Is simulated seed cue present?", yes_label=POS,
                        no_label=NEG)


def _bench(state: dict[str, Any]) -> dict[str, Any]:
    final = state["benchmark"]["final"]["metrics"]["system"]
    pc = final["per_class"][POS]
    return {"accuracy": final["accuracy"], "recall": pc["recall"], "fpr": pc["fpr"],
            "accepted": state.get("n_accepted", 0)}


def run_arm(arm: str, seed: int, args: argparse.Namespace) -> dict[str, Any]:
    plan, truth, images = _world(seed, fit_n=args.fit_n, gate_n=args.gate_n,
                                 bench_n=args.bench_n)
    strategy = weak_signal_strategy(truth, POS, max_strength=args.max_strength,
                                    router_noise=args.router_noise, seed=seed)
    models = ["sim-router-1", "sim-router-2"]
    routers = [FakeRouter(m, strategy=strategy) for m in models]
    common = dict(area="Generative_AI", models=models, seed=seed, k_max=args.k_max,
                  batch_n=args.batch_n, candidates=args.candidates, min_leaf=3,
                  concurrency=1, permutations=args.permutations, validation_final=True)
    with tempfile.TemporaryDirectory() as tmp:
        kwargs = dict(plan=plan, truth=truth, images=images, task=GENAI_BINARY,
                      routers=routers, drafter_chat=_drafter(args.candidates, f"{arm}{seed}"),
                      out_dir=Path(tmp) / "run", init_tree=_seed_tree(), log=lambda _t: None)
        if arm.startswith("tree"):
            cfg = TreeConfig(**common, leaf_priority=arm.split("-")[1], max_depth=args.max_depth,
                             max_leaves=32)
            state = TreeCrank(config=cfg, **kwargs).run()
        else:
            cfg = BoostConfig(**common, boost_gate=arm.split("-")[1])
            state = BoostCrank(config=cfg, **kwargs).run()
    if state["status"] != "completed":
        raise RuntimeError(f"{arm} seed {seed}: {state['status']} {state.get('error')}")
    return _bench(state)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--k-max", type=int, default=10)
    ap.add_argument("--fit-n", type=int, default=100)
    ap.add_argument("--batch-n", type=int, default=20,
                    help="New training images per cycle (the real runs use 20).")
    ap.add_argument("--gate-n", type=int, default=100)
    ap.add_argument("--bench-n", type=int, default=200)
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--max-strength", type=float, default=0.6)
    ap.add_argument("--router-noise", type=float, default=0.05)
    ap.add_argument("--permutations", type=int, default=100)
    ap.add_argument("--arms", default="tree-errors,tree-impurity,boost-hard,boost-soft")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    results: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    for seed in range(1, args.seeds + 1):
        for arm in arms:
            results[arm].append(run_arm(arm, seed, args))
    summary = {}
    for arm, rows in results.items():
        summary[arm] = {key: round(statistics.mean(r[key] for r in rows), 4)
                        for key in ("accuracy", "recall", "fpr", "accepted")}
        summary[arm]["accuracy_min"] = round(min(r["accuracy"] for r in rows), 4)
        summary[arm]["accuracy_max"] = round(max(r["accuracy"] for r in rows), 4)
    if args.json:
        print(json.dumps({"kind": "simulation (no model called)", "settings": vars(args),
                          "summary": summary, "runs": results}, indent=1))
        return 0
    print("SIMULATION, not a measurement: weak planted cues, "
          f"{args.seeds} seeds, {args.fit_n} training / {args.gate_n} validation / "
          f"{args.bench_n} benchmark images, {args.k_max} cycles")
    print(f"{'arm':16} {'bench acc':>9} {'(min-max)':>13} {'recall':>7} {'FPR':>6} {'accepted':>8}")
    for arm, row in summary.items():
        print(f"{arm:16} {row['accuracy']:9.3f} {row['accuracy_min']:6.3f}-{row['accuracy_max']:.3f} "
              f"{row['recall']:7.3f} {row['fpr']:6.3f} {row['accepted']:8.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
