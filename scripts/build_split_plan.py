#!/usr/bin/env python3
"""Freeze the training / validation (gate) / benchmark (test) items for a tree-vs-graph comparison.

Both policy arms must see the same items in the same roles, so the split is
drawn ONCE and written to a small JSON file that both drivers read:

    scripts/run_tree_experiment.py --split-plan <file> ...
    scripts/run_experiment.py      --split-plan <file> ...

Roles
    fit         the training set: items the optimizer may learn from (the drafter sees them)
    gate        the validation set (the gate): items that accept or reject an edit
    validation  the benchmark (test) set: locked items, scored once after every policy is frozen

Training (fit) and validation (gate) items come from ``dev_golden``; the benchmark (test) items come from the manifest's
``validation`` split when it has one (MNIST) and from ``holdout`` otherwise
(the portable GenAI manifest). Nothing here calls a model.

Example (100 training, 100 validation (gate), 200 benchmark (test)):

    python scripts/build_split_plan.py --area Generative_AI --seed 42 \
        --fit-n 100 --gate-n 100 --validation-n 200
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Reader-facing names of the plan's roles (the plan keys stay fit_ids, gate_ids, validation_ids).
ROLE_NAMES = {"fit": "training", "gate": "validation (gate)", "validation": "benchmark (test)"}
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.experiment.split_plan import (  # noqa: E402
    LOCKED_SPLITS,
    build_split_plan,
    plan_summary,
    save_split_plan,
)
from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, genai_manifest_default  # noqa: E402
from pipeline.manifest import load_records  # noqa: E402
from pipeline.web.demo_area import MNIST_POLICY_AREA  # noqa: E402


def split_plans_root(repo_root: Path | str = ROOT) -> Path:
    return Path(repo_root) / "data" / "split-plans"


def default_plan_path(area: str, seed: int, counts: dict[str, int],
                      repo_root: Path | str = ROOT) -> Path:
    name = (f"{area}.seed{seed}.fit{counts['fit']}.gate{counts['gate']}"
            f".val{counts['validation']}.json")
    return split_plans_root(repo_root) / name


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--area", required=True, help="Generative_AI or MNIST_Digits.")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--fit-n", type=int, default=100,
                    help="Training pool size (0 = every non-gate dev_golden item).")
    ap.add_argument("--gate-n", type=int, default=100)
    ap.add_argument("--validation-n", type=int, default=200,
                    help="Benchmark (test) size (0 = the whole locked split).")
    ap.add_argument("--validation-split", choices=list(LOCKED_SPLITS), default=None,
                    help="Locked split the benchmark (test) is drawn from (default: validation if the "
                         "manifest has one, else holdout).")
    ap.add_argument("--near-duplicates", choices=["report", "drop", "off"], default="report",
                    help="Compare every locked item with the whole dev_golden pool by "
                         "difference hash. report = record the count on the plan; "
                         "drop = also keep flagged items out of the benchmark (test).")
    ap.add_argument("--near-dup-distance", type=int, default=0,
                    help="Hash bits that may differ (0 = identical at 9x8 grayscale).")
    ap.add_argument("--exclude-validation-of", type=Path, action="append", default=[],
                    metavar="PLAN",
                    help="Never draw benchmark (test) items that this frozen plan already uses as its "
                         "benchmark (repeatable). Builds a fresh benchmark (test) set next to an "
                         "already-read benchmark: same seed, training and validation (gate) items, new locked items.")
    ap.add_argument("--extend-gate-of", type=Path, default=None, metavar="PLAN",
                    help="Grow this frozen plan's validation (gate) set to --gate-n: keep its "
                         "training, gate and benchmark ids and add gate items from the "
                         "development images it does not use. --fit-n, --validation-n and "
                         "--exclude-validation-of are ignored.")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--force", action="store_true",
                    help="Overwrite an existing plan file (a frozen plan should not change).")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = args.manifest or (
        MNIST_SAMPLE_MANIFEST if args.area == MNIST_POLICY_AREA else genai_manifest_default()
    )
    records = load_records(manifest)
    available = {r.split for r in records}
    locked_split = args.validation_split or next(
        (s for s in LOCKED_SPLITS if s in available), None
    )
    if locked_split is None:
        print("[split-plan] the manifest has no locked split to draw the benchmark (test) from", file=sys.stderr)
        return 2

    leak_checks: dict[str, object] = {"sha256_disjoint": True}
    exclude: list[str] = []
    if args.near_duplicates != "off":
        from pipeline.experiment.near_duplicates import near_duplicate_report

        report = near_duplicate_report(
            records, root=ROOT, locked_split=locked_split,
            max_distance=args.near_dup_distance,
        )
        flagged = report.pop("flagged_locked_ids")
        report["n_flagged_locked"] = len(flagged)
        report["action"] = args.near_duplicates
        if args.near_duplicates == "drop":
            exclude = flagged
        leak_checks["near_duplicates"] = report
        if report["n_locked_missing_files"] or report["n_pool_missing_files"]:
            print("[split-plan] warning: some image files are not on disk, so the "
                  "near-duplicate check is partial "
                  f"({report['n_locked_missing_files']} locked, "
                  f"{report['n_pool_missing_files']} pool)", file=sys.stderr)

    excluded_by_plans: list[str] = []
    for other in args.exclude_validation_of:
        try:
            other_plan = json.loads(other.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[split-plan] bad --exclude-validation-of {other}: {exc}", file=sys.stderr)
            return 2
        excluded_by_plans += [str(i) for i in other_plan.get("validation_ids", [])]
        leak_checks.setdefault("excludes_validation_of", []).append(  # type: ignore[union-attr]
            {"plan": other.name, "fingerprint": other_plan.get("fingerprint"),
             "n_validation": len(other_plan.get("validation_ids", []))})
    exclude = sorted(set(exclude) | set(excluded_by_plans))

    try:
        manifest_label = str(Path(manifest).resolve().relative_to(ROOT))
    except ValueError:
        manifest_label = str(manifest)
    try:
        if args.extend_gate_of is not None:
            from pipeline.experiment.split_plan import extend_gate

            base = json.loads(args.extend_gate_of.read_text(encoding="utf-8"))
            if base.get("area") != args.area:
                raise ValueError(f"--extend-gate-of is a {base.get('area')} plan, "
                                 f"not {args.area}")
            plan = extend_gate(
                base, records, gate_n=args.gate_n, seed=args.seed, manifest=manifest_label,
                leak_checks=leak_checks, base_label=args.extend_gate_of.name,
            )
        else:
            plan = build_split_plan(
                records, area=args.area, seed=args.seed, gate_n=args.gate_n,
                fit_n=args.fit_n or None, validation_n=args.validation_n or None,
                validation_split=locked_split, manifest=manifest_label,
                exclude_validation_ids=exclude, leak_checks=leak_checks,
            )
    except (OSError, ValueError) as exc:
        print(f"[split-plan] {exc}", file=sys.stderr)
        return 2

    out = args.out or default_plan_path(args.area, args.seed, plan["counts"])
    if out.exists() and not args.force:
        existing = json.loads(out.read_text(encoding="utf-8"))
        if existing.get("fingerprint") == plan["fingerprint"]:
            print(f"[split-plan] unchanged: {out} (fingerprint {plan['fingerprint'][:12]})")
            return 0
        print(f"[split-plan] {out} exists with a different fingerprint; a frozen plan "
              "should not change. Pass --force to overwrite or --out for a new file.",
              file=sys.stderr)
        return 2
    save_split_plan(plan, out)

    label_of = {r.sample_id: r.sme_label for r in records}
    summary = plan_summary(plan)
    print(f"[split-plan] wrote {out}")
    print(f"[split-plan] area {plan['area']} | seed {plan['seed']} | "
          f"fingerprint {summary['fingerprint'][:12]}")
    for role in ("fit", "gate", "validation"):
        ids = plan[f"{role}_ids"]
        source = plan["validation_split"] if role == "validation" else plan["pool_split"]
        counts = dict(sorted(Counter(label_of[i] for i in ids).items()))
        print(f"[split-plan]   {ROLE_NAMES[role]:<17} {len(ids):>4} from {source}: {counts}")
    near = leak_checks.get("near_duplicates")
    if isinstance(near, dict):
        print(f"[split-plan]   near-duplicates of the development pool among the benchmark (test) candidates (locked split {locked_split}): "
              f"{near['n_flagged_locked']} item(s) at distance <= {near['max_distance']} "
              f"({near['action']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
