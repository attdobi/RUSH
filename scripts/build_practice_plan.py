#!/usr/bin/env python3
"""Take a practice set from the training images of a study, in two halves that learn from each other.

A way of asking can be tried out on it before anything grows. All of its images are training images. So the
practice uses up no validation and no final image, and nothing it finds is a check of what was learned. The plan
says so (``leak_checks``). Its two halves stand where training and validation images do::

    python -m scripts.build_practice_plan --base-plan DIR/MNIST-20000.validation.json --images 5000 \\
        --leave-out used.json --name MNIST-qwen4-look-again

Every label comes up equally often in both halves. The draw is fixed by the name of the plan. Nothing here calls a
model. The plan is written beside its base, because both use the same private manifest, and it is never replaced
by another one.
"""
from __future__ import annotations

import argparse
from collections.abc import Collection, Sequence
import json
from pathlib import Path
from typing import Any

from pipeline.experiment.split_plan import (
    load_split_plan, plan_fingerprint, save_split_plan, stratified_sample, validate_split_plan,
)
from pipeline.manifest import load_records


def practice(base: dict, records: Sequence[Any], name: str, *, images: int, leave_out: Collection[str] = ()) -> dict:
    """Two halves of ``images`` training images."""
    training = set(base["fit_ids"]) - set(leave_out)
    drawn = set(stratified_sample([r for r in records if r.sample_id in training], images, tag=f"practice:{name}"))
    half = stratified_sample([r for r in records if r.sample_id in drawn], images // 2, tag=f"practice:{name}:half")
    plan = {**base, "fit_ids": half, "gate_ids": sorted(drawn - set(half)),
            "leak_checks": {"part_of": base["fingerprint"], "practice_on_training_images": True,
                            "gate_never_used_before": False}}
    plan["counts"] = {role: len(plan[f"{role}_ids"]) for role in ("fit", "gate", "validation")}
    plan["fingerprint"] = plan_fingerprint(plan)
    validate_split_plan(plan, records)
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-plan", required=True, type=Path)
    parser.add_argument("--name", required=True, help="Name of the plan. Its role is added to it.")
    parser.add_argument("--images", type=int, required=True, metavar="N", help="In both halves together.")
    parser.add_argument("--leave-out", type=Path, action="append", default=[], metavar="FILE",
                        help="A JSON list of image ids, or a plan. Never draw these. Can be given several times.")
    args = parser.parse_args(argv)
    base = load_split_plan(args.base_plan)
    if not base.get("development_only") or base.get("gate_role") != "validation":
        parser.error(f"{args.base_plan.name} is not a private plan with validation images")
    leave_out: set[str] = set()
    for path in args.leave_out:
        listed = json.loads(path.read_text(encoding="utf-8"))
        leave_out.update(listed if isinstance(listed, list) else [
            i for role in ("fit", "gate") for i in listed[f"{role}_ids"]])
    try:
        plan = practice(base, load_records(args.base_plan.parent / base["manifest"]), args.name,
                        images=args.images, leave_out=leave_out)
    except ValueError as exc:
        parser.error(str(exc))
    out = args.base_plan.with_name(f"{args.name}.validation.json")
    if out.exists() and json.loads(out.read_text(encoding="utf-8")) != plan:
        parser.error(f"{out.name} belongs to other images. A plan is never replaced")
    save_split_plan(plan, out)
    print(f"{out.name}: two halves of {plan['counts']['fit']} and {plan['counts']['gate']} training images, "
          f"{len(set(base['fit_ids']) & leave_out)} of {len(base['fit_ids'])} left out, "
          f"fingerprint {plan['fingerprint'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
