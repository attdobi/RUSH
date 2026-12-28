#!/usr/bin/env python3
"""Add digits to a plan that no model has read: some of the 50,000 that MNIST left out.

More digits give a growth run more mistakes to learn from, and more to decide by. MNIST itself has few left. The
test files of QMNIST (https://github.com/facebookresearch/qmnist) hold 50,000 more from the same source, after
MNIST's own 10,000 test digits. Those stay closed and are never drawn, and neither is a digit that ``--leave-out``
names, because an earlier test has read it or a later one needs it.

QMNIST also says who wrote each digit. All that is drawn from one person gets the same role. So a new validation
digit never comes from a hand that the new training digits show. The final digits do not have that: like all of
MNIST, they come from people who also wrote training digits. A plan that has such digits already gets more of them
from other people only.

The plans that it adds to stay as they are. The new ones hold the old images in their old roles, and the new images.
A final plan gets no new final images. It only has to know what trains now, or a final reading would refuse what has
grown on the new digits. Nothing here calls a model::

    python -m scripts.build_more_digits --base-plan DIR/MNIST-qwen4-growth.validation.json \\
        --final-plan DIR/MNIST-qwen4-growth.final.json --images qmnist-test-images-idx3-ubyte.gz \\
        --labels qmnist-test-labels-idx2-int.gz --leave-out TAKEN.json --training 7200 --validation 3300 \\
        --name MNIST-qwen4-growth-more
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from pipeline.experiment.split_plan import load_split_plan, save_split_plan, validate_split_plan
from pipeline.io_paths import REPO_ROOT
from pipeline.manifest import load_records
from scripts.build_large_validation import FOLDERS, MORE, image_row, numbered, rank, read_rows, widen_plan

MNIST_TEST = 10_000     # So many of MNIST's own test digits come first in QMNIST's test files.
LABEL, WRITER = 0, 2    # Columns of its label file.
ROLES = ("training", "validation")


def read_idx(path: Path) -> np.ndarray:
    """An array in the format of MNIST's files, packed or not."""
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    kind = {8: np.dtype(np.uint8), 12: np.dtype(">i4")}.get(data[2]) if data[:2] == b"\0\0" else None
    if kind is None:
        raise ValueError(f"{path.name} is no file in the format of MNIST's")
    shape = struct.unpack_from(f">{data[3]}I", data, 4)
    return np.frombuffer(data, kind, offset=4 + 4 * data[3]).reshape(shape)


def free_digits(images: np.ndarray, labels: np.ndarray, archive: Path, taken: Collection[int]
                ) -> tuple[dict[int, list[int]], int]:
    """The rows that may be drawn, by writer, and how many copies of other digits were left out."""
    with np.load(archive) as mnist:
        seen, theirs = {one.tobytes() for one in mnist["images"]}, mnist["labels"][-MNIST_TEST:]
    if len(images) != len(labels) or (np.bincount(labels[:MNIST_TEST, LABEL], minlength=10)
                                      != np.bincount(theirs, minlength=10)).any():
        raise ValueError(f"The files do not begin with MNIST's {MNIST_TEST:,} test digits")
    if unknown := [row for row in taken if not 0 <= row < len(labels)]:
        raise ValueError(f"There is no digit {unknown[0]} in these files")
    writers: dict[int, list[int]] = defaultdict(list)
    copies = 0
    for row in range(MNIST_TEST, len(images)):
        if (pixels := images[row].tobytes()) in seen:
            copies += 1
        elif row not in taken:
            writers[int(labels[row, WRITER])].append(row)
        seen.add(pixels)
    return writers, copies


def draw(writers: Mapping[int, list[int]], sizes: Mapping[str, int]) -> dict[str, list[int]]:
    """So many rows for each role, writer by writer. The last writer of a role gives only what is still missing."""
    order = iter(sorted(writers, key=lambda writer: rank(f"qmnist-writer/{writer}")))
    drawn: dict[str, list[int]] = {}
    for use, n in sizes.items():
        rows = drawn[use] = []
        while len(rows) < n:
            if (writer := next(order, None)) is None:
                raise ValueError(f"Too few free digits for {n:,} more {use} images")
            rows += writers[writer][:n - len(rows)]
    return drawn


def write_digits(drawn: Mapping[str, list[int]], images: np.ndarray, labels: np.ndarray, known: list[dict],
                 root: Path) -> list[dict]:
    """The drawn digits as files like those that are there, and their rows for a manifest."""
    chosen = [(use, str(labels[row, LABEL]), row, int(labels[row, WRITER]))
              for use, rows in drawn.items() for row in rows]
    folder, new = root / "data/images/mnist-classification", []
    for sample_id, (use, label, row, writer) in numbered(chosen, {use: MORE[use] for use in ROLES}, known):
        out = io.BytesIO()
        Image.fromarray(images[row], mode="L").save(out, format="PNG")
        new.append(image_row(use, sample_id, label, folder / FOLDERS[use] / f"{sample_id}.png", out.getvalue(), root,
                             dataset="qmnist", label_int=int(label), qmnist_row=row, writer=writer,
                             sampling_version="qmnist-1"))
    return new


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-plan", required=True, type=Path, help="A private plan with validation digits.")
    parser.add_argument("--final-plan", type=Path, help="The final plan for the same training digits.")
    parser.add_argument("--images", required=True, type=Path, help="qmnist-test-images-idx3-ubyte.gz")
    parser.add_argument("--labels", required=True, type=Path, help="qmnist-test-labels-idx2-int.gz")
    parser.add_argument("--leave-out", action="append", default=[], type=Path, metavar="FILE",
                        help="JSON list of digits that are never drawn, each by its row in these files, "
                             "from 0 to 59999. Repeatable.")
    parser.add_argument("--training", required=True, type=int, metavar="N", help="Add so many training digits.")
    parser.add_argument("--validation", required=True, type=int, metavar="N", help="Add so many validation digits.")
    parser.add_argument("--name", required=True, help="Name of the new plans. Their role is added to it.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Checkout that holds the images.")
    args = parser.parse_args(argv)
    root, sizes = args.root.resolve(), {use: getattr(args, use) for use in ROLES}
    plans = {"validation": load_split_plan(args.base_plan)}
    if args.final_plan:
        plans["final"] = load_split_plan(args.final_plan)
    if any(plan["area"] != "MNIST_Digits" or not plan.get("development_only") or plan.get("gate_role") != use
           for use, plan in plans.items()) or min(sizes.values()) < 1:
        parser.error("It adds training and validation digits to a private plan for digits")
    if len({frozenset(plan["fit_ids"]) for plan in plans.values()}) > 1:
        parser.error(f"{args.final_plan.name} belongs to other training digits")
    folder = args.base_plan.parent
    out = {use: (folder / f"{args.name}{manifest}.manifest.jsonl", folder / f"{args.name}.{use}.json")
           for use, manifest in (("validation", ""), ("final", ".final")) if use in plans}
    if any(path.exists() for pair in out.values() for path in pair):
        parser.error(f"{args.name} exists already. A plan is never replaced")
    old = {use: read_rows(folder / plan["manifest"]) for use, plan in plans.items()}
    images, labels = read_idx(args.images), read_idx(args.labels)
    taken = {row for path in args.leave_out for row in json.loads(path.read_text(encoding="utf-8"))}
    writers, copies = free_digits(images, labels, root / "data/images/mnist-classification/mnist_full.npz", taken)
    known = [row for rows in old.values() for row in rows]
    for writer in {row["writer"] for row in known if row.get("dataset") == "qmnist"}:
        writers.pop(writer, None)
    new = write_digits(draw(writers, sizes), images, labels, known, root)
    checks = {"added_from": "qmnist", "added_left_out": len(taken), "added_skipped_copies": copies,
              "added_writers": {use: len({row["writer"] for row in new if row["policy_use"] == f"{use}_only"})
                                for use in ROLES},
              "added_files_sha256": [hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in (args.images, args.labels)]}
    for use, plan in plans.items():
        manifest, path = out[use]
        manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in old[use] + new), encoding="utf-8")
        plan = widen_plan(plan, new, manifest=manifest.name, checks=checks)
        validate_split_plan(plan, load_records(manifest))
        save_split_plan(plan, path)
        print(f"{path.name}: {plan['counts']['fit']} training and {plan['counts']['gate']} {use} images, "
              f"fingerprint {plan['fingerprint'][:12]}")
    print(f"New digits from 0 to 9: {[n for _, n in sorted(Counter(row['label'] for row in new).items())]}, "
          f"by {len({row['writer'] for row in new})} people")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
