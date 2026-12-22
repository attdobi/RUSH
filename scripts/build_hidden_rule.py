#!/usr/bin/env python3
"""Freeze the images for the hidden-rule test: digits flagged by a rule no judge is told.

``simple``     Flag 3, 5 and 8.
``exception``  Flag 3, 5 and 8, except when drawn with thick strokes. Every
               image is clearly thin or clearly thick for its digit, and
               neither the digit nor the strokes alone give the answer.

Half of each set is flagged. A rule gets 400 training images, 500 validation
images, 500 final images read once after growth, and a small reserve that
nothing reads, because a split plan must seal a benchmark. No image is shared
between sets or rules, and every image in a known manifest is excluded. IDs and
file names say nothing about the label. Nothing here calls a model.

These are the second sets. With 250 images that must not be flagged, a method
that flags 3 of them by mistake has an FPR between 0.4% and 3.5%. The first
sets had 100 (``hidden-rule-v1``, 200 images per use, this script at 825978f).

Outputs are private::

    python -m scripts.build_hidden_rule --known-manifest USED_BEFORE ... --out-dir DIR
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.experiment.split_plan import (
    POOL_SPLIT, SCHEMA, plan_fingerprint, save_split_plan, validate_split_plan,
)
from pipeline.experiment.start_flag import AREA
from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, REPO_ROOT
from pipeline.manifest import load_records

VERSION = "hidden-rule-v2"
SEED = 42
SETS = {"training": 400, "validation": 500, "final": 500, "reserve": 20}
RESERVE_SPLIT = "holdout"
# The drafters see image IDs, so an ID must not hint at the rule.
PREFIXES = {"simple": "hr3", "exception": "hr4"}
FLAGGED = (3, 5, 8)
OTHERS = tuple(d for d in range(10) if d not in FLAGGED)
THIN, THICK = "thin", "thick"
# The thinnest and the thickest share of each digit. The middle is left out.
TAIL = .15
# (digit, strokes) cells for flagged and other images, with their share of a set.
RULES = {
    "simple": [
        ("flag", .5, [(d, None) for d in FLAGGED]),
        ("no_flag", .5, [(d, None) for d in OTHERS]),
    ],
    "exception": [
        ("flag", .5, [(d, THIN) for d in FLAGGED]),
        ("no_flag", .2, [(d, THICK) for d in FLAGGED]),
        ("no_flag", .3, [(d, strokes) for d in OTHERS for strokes in (THIN, THICK)]),
    ],
}


def _rank(key: str) -> str:
    return hashlib.sha256(f"{SEED}:{VERSION}:{key}".encode()).hexdigest()


def core_share(images: np.ndarray) -> np.ndarray:
    """Share of the ink left after peeling one pixel off every edge. Thick strokes keep more."""
    ink = np.pad(images > 127, ((0, 0), (1, 1), (1, 1)))
    core = (ink[:, 1:-1, 1:-1] & ink[:, :-2, 1:-1] & ink[:, 2:, 1:-1]
            & ink[:, 1:-1, :-2] & ink[:, 1:-1, 2:])
    return core.sum((1, 2)) / np.maximum(ink.sum((1, 2)), 1)


def draw(images: np.ndarray, labels: np.ndarray, used: set[int]) -> list[dict]:
    """``{rule, use, label, digit, strokes, index}`` for every image of every set."""
    share = core_share(images)
    seen = {images[i].tobytes() for i in used if i < len(images)}

    def unused(digit: int, strokes: str | None):
        members = np.flatnonzero(labels == digit)
        if strokes:
            low, high = np.quantile(share[members], [TAIL, 1 - TAIL])
            members = members[share[members] <= low if strokes == THIN else share[members] >= high]
        for index in sorted(map(int, members), key=lambda i: _rank(str(i))):
            pixels = images[index].tobytes()
            if index not in used and pixels not in seen:
                seen.add(pixels)
                yield index

    out = []
    for rule, groups in RULES.items():
        streams = {cell: unused(*cell) for _, _, cells in groups for cell in cells}
        for use, size in SETS.items():
            for label, part, cells in groups:
                base, extra = divmod(round(size * part), len(cells))
                for number, cell in enumerate(cells):
                    need = base + (number < extra)
                    picked = list(islice(streams[cell], need))
                    if len(picked) < need:
                        raise ValueError(f"Too few unused examples of {cell}")
                    out += [dict(rule=rule, use=use, label=label, digit=cell[0],
                                 strokes=cell[1], index=index) for index in picked]
    return out


def freeze(rule: str, chosen: list[dict], images: np.ndarray, *, root: Path, images_dir: Path,
           out_dir: Path) -> dict:
    """Write one rule's images, its manifest and its validation and final plans."""
    ids: dict[str, list[str]] = {}
    rows = []
    images_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for use in SETS:
        members = sorted((c for c in chosen if c["rule"] == rule and c["use"] == use),
                         key=lambda c: _rank(f"order:{c['index']}"))
        ids[use] = [f"{PREFIXES[rule]}_{use}_{number:03d}" for number in range(1, len(members) + 1)]
        for sample_id, item in zip(ids[use], members):
            payload = io.BytesIO()
            Image.fromarray(images[item["index"]], mode="L").save(payload, format="PNG")
            path = images_dir / f"{sample_id}.png"
            path.write_bytes(payload.getvalue())
            rows.append({
                "sample_id": sample_id, "label": item["label"], "dataset": "mnist",
                "split": RESERVE_SPLIT if use == "reserve" else POOL_SPLIT,
                "policy_use": f"{use}_only", "truth_tier": "gold_candidate",
                "sampling_version": VERSION, "seed": SEED, "file_ext": "png",
                "original_filename": path.name, "repo_rel_path": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(payload.getvalue()).hexdigest(),
                "source_index": item["index"], "source_split": "train",
                "digit": item["digit"], "strokes": item["strokes"],
            })
    manifest = out_dir / f"Flags-{rule}-500.manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                        encoding="utf-8")
    records = load_records(manifest)
    summary = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    for use in ("validation", "final"):
        plan = {
            "schema": SCHEMA, "area": AREA, "seed": SEED, "development_only": True,
            "manifest": manifest.name, "pool_split": POOL_SPLIT, "validation_split": RESERVE_SPLIT,
            "fit_ids": ids["training"], "gate_ids": ids[use], "validation_ids": ids["reserve"],
            "gate_role": use, "leak_checks": {"gate_never_used_before": True},
        }
        plan["counts"] = {role: len(plan[f"{role}_ids"]) for role in ("fit", "gate", "validation")}
        plan["fingerprint"] = plan_fingerprint(plan)
        validate_split_plan(plan, records)
        save_split_plan(plan, out_dir / f"Flags-{rule}-500.{use}.json")
        summary[use] = {"fingerprint": plan["fingerprint"], **plan["counts"]}
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--known-manifest", action="append", default=[], type=Path,
                        help="Also exclude every digit in this manifest. Repeatable.")
    parser.add_argument("--out-dir", required=True, type=Path,
                        help="Private folder for the plans and their manifests.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="Checkout that holds the images (default: this one).")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    data = root / "data/images/mnist-classification"
    folders = {rule: data / f"hidden-rule-{rule}-500" for rule in RULES}
    if any(path.exists() for path in folders.values()) or list(args.out_dir.glob("Flags-*-500.*")):
        raise SystemExit("This set already exists. A frozen set is never replaced.")
    used = {int(row["source_index"])
            for path in (MNIST_SAMPLE_MANIFEST, *args.known_manifest)
            for row in map(json.loads, filter(str.strip, path.read_text(encoding="utf-8").splitlines()))
            if row.get("source_index") is not None}
    with np.load(data / "mnist_full.npz") as archive:
        images, labels = archive["images"][:60_000], archive["labels"][:60_000]
    chosen = draw(images, labels, used)
    print(json.dumps({"known_digits": len(used), **{
        rule: freeze(rule, chosen, images, root=root, images_dir=folder, out_dir=args.out_dir)
        for rule, folder in folders.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
