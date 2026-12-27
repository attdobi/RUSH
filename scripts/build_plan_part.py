#!/usr/bin/env python3
"""Take a part of a study's images, for a model that is too slow to read all of them.

A model on a card of our own reads some thousands of digits in a night. A part keeps every
image in the role it had, so what was a training image never decides anything. Each class
gives the same share. The draw is fixed by the name of the part and looks at the labels
alone, never at an answer. Nothing here calls a model, and no new image is used.

The base is a private development plan, of a study or of another part::

    python -m scripts.build_plan_part --base-plan DIR/MNIST-20000.validation.json \\
        --training 1250 --validation 1250 --name MNIST-qwen4-first

A final plan is cut the same way. A final reading takes a policy only if it grew on that
plan's training images, so ``--grown-on`` names the part it grew on. Without it the training
images stay those of the base, for a policy that an earlier study has grown::

    python -m scripts.build_plan_part --base-plan DIR/MNIST-20000.fourth.final.json \\
        --final 1500 --leave-out read.json --grown-on DIR/MNIST-qwen4.validation.json --name MNIST-qwen4

``--leave-out`` names a JSON file with images that are not drawn, and ``--only`` one with the
only validation or final images that may be: a list of image ids, or a plan, whose validation
or final images count. The part is written beside its base, because both use the same private
manifest. A part that exists already is never replaced by another one.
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


def take_part(base: dict, records: Sequence[Any], name: str, *, training: int | None = None,
              deciding: int | None = None, only: Collection[str] | None = None,
              leave_out: Collection[str] = (), grown_on: dict | None = None) -> dict:
    """``base`` with fewer images. ``deciding`` counts those that decide: the validation or the final ones."""
    by_id = {r.sample_id: r for r in records}

    def draw(role: str, n: int | None, only: Collection[str] | None = None) -> list[str]:
        ids = [i for i in base[f"{role}_ids"] if i not in leave_out and (only is None or i in only)]
        return stratified_sample([by_id[i] for i in ids], len(ids) if n is None else n, tag=f"part:{name}:{role}")

    # Without a number of its own the training images stay as they are: a policy is known by all of them.
    trained = grown_on or (base if training is None else {"fit_ids": draw("fit", training)})
    part = {**base, "fit_ids": sorted(trained["fit_ids"]), "gate_ids": draw("gate", deciding, only)}
    part["leak_checks"] = {"part_of": base["fingerprint"], "gate_never_used_before": False}
    part["counts"] = {role: len(part[f"{role}_ids"]) for role in ("fit", "gate", "validation")}
    part["fingerprint"] = plan_fingerprint(part)
    validate_split_plan(part, records)
    return part


def named(path: Path | None) -> set[str] | None:
    """The images a file names: a list of ids, or the validation or final images of a plan."""
    if path is None:
        return None
    found = json.loads(path.read_text(encoding="utf-8"))
    return set(found["gate_ids"] if isinstance(found, dict) else found)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-plan", required=True, type=Path)
    parser.add_argument("--name", required=True, help="Name of the part. Its role is added to it.")
    parser.add_argument("--training", type=int, metavar="N", help="All of them, if not given.")
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--validation", type=int, metavar="N")
    size.add_argument("--final", type=int, metavar="N")
    parser.add_argument("--grown-on", type=Path, metavar="PLAN", help="Take the training images of this plan.")
    parser.add_argument("--only", type=Path, metavar="FILE", help="Draw the deciding images from these alone.")
    parser.add_argument("--leave-out", type=Path, metavar="FILE", help="Never draw these.")
    args = parser.parse_args(argv)
    base, use = load_split_plan(args.base_plan), "final" if args.final else "validation"
    if not base.get("development_only") or base.get("gate_role") != use:
        parser.error(f"{args.base_plan.name} is not a private plan with {use} images")
    if args.grown_on and (use != "final" or args.training):
        parser.error("--grown-on names the training images of a final plan, so --training cannot do it too")
    records = load_records(args.base_plan.parent / base["manifest"])
    part = take_part(base, records, args.name, training=args.training, deciding=args.final or args.validation,
                     only=named(args.only), leave_out=named(args.leave_out) or (),
                     grown_on=load_split_plan(args.grown_on, records) if args.grown_on else None)
    out = args.base_plan.with_name(f"{args.name}.{use}.json")
    if out.exists() and json.loads(out.read_text(encoding="utf-8")) != part:
        parser.error(f"{out.name} belongs to other images. A plan is never replaced")
    save_split_plan(part, out)
    print(f"{out.name}: {part['counts']['fit']} training and {part['counts']['gate']} {use} images, "
          f"fingerprint {part['fingerprint'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
