#!/usr/bin/env python3
"""Take a practice set from the training images of a study, to compare ways of looking at an image again.

A model learns from one half of the hard images and looks again at the other half, together with some ordinary
ones. Hard are the images that another model has read wrong. Among a thousand of them are as many mistakes as
among many thousands of ordinary ones, and the ordinary ones show what a second look spoils.

All of them are training images. So the practice uses up no validation and no final image, and nothing it finds
is a check of what was learned. The plan says so (``leak_checks``)::

    python -m scripts.build_practice_plan --base-plan DIR/MNIST-20000.validation.json --hard hard.json \\
        --hard-images 1500 --others 500 --leave-out used.json --name MNIST-qwen4-look-again

``--hard`` and ``--leave-out`` name JSON lists of image ids. The draw is fixed by the name of the plan. Nothing here
calls a model. The plan is written beside its base, because both use the same private manifest, and it is never
replaced by another one.
"""
from __future__ import annotations

import argparse
from collections.abc import Collection, Sequence
import json
from pathlib import Path
import random
from typing import Any

from pipeline.experiment.split_plan import (
    load_split_plan, plan_fingerprint, save_split_plan, stratified_sample, validate_split_plan,
)
from pipeline.manifest import load_records


def practice(base: dict, records: Sequence[Any], name: str, *, hard: Collection[str], hard_images: int | None, others: int,
             leave_out: Collection[str] = ()) -> dict:
    """Half of the hard images to learn from, the other half and ``others`` ordinary ones to look at again."""
    by_id, hard = {r.sample_id: r for r in records}, frozenset(hard)
    training = [i for i in sorted(base["fit_ids"]) if i not in leave_out]
    drawn = [i for i in training if i in hard]
    random.Random(f"practice:{name}:hard").shuffle(drawn)
    if len(drawn) < (hard_images or 2):
        raise ValueError(f"{len(drawn)} hard training images are left, not {hard_images or 2}")
    drawn = drawn[:hard_images]
    half = len(drawn) // 2
    ordinary = stratified_sample([by_id[i] for i in training if i not in hard], others, tag=f"practice:{name}:others")
    plan = {**base, "fit_ids": sorted(drawn[:half]), "gate_ids": sorted([*drawn[half:], *ordinary]),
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
    parser.add_argument("--hard", required=True, type=Path, metavar="FILE")
    parser.add_argument("--hard-images", type=int, metavar="N", help="All of them, if not given.")
    parser.add_argument("--others", type=int, required=True, metavar="N")
    parser.add_argument("--leave-out", type=Path, metavar="FILE", help="Never draw these.")
    args = parser.parse_args(argv)
    base = load_split_plan(args.base_plan)
    if not base.get("development_only") or base.get("gate_role") != "validation":
        parser.error(f"{args.base_plan.name} is not a private plan with validation images")
    hard, leave_out = (json.loads(path.read_text(encoding="utf-8")) if path else [] for path in (args.hard, args.leave_out))
    try:
        plan = practice(base, load_records(args.base_plan.parent / base["manifest"]), args.name, hard=hard,
                        hard_images=args.hard_images, others=args.others, leave_out=frozenset(leave_out))
    except ValueError as exc:
        parser.error(str(exc))
    out = args.base_plan.with_name(f"{args.name}.validation.json")
    if out.exists() and json.loads(out.read_text(encoding="utf-8")) != plan:
        parser.error(f"{out.name} belongs to other images. A plan is never replaced")
    save_split_plan(plan, out)
    print(f"{out.name}: {plan['counts']['fit']} training images to learn from and {plan['counts']['gate']} to look at "
          f"again, fingerprint {plan['fingerprint'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
