#!/usr/bin/env python3
"""Write the official 10,000 MNIST test digits as a set a reader can be given (no model call).

Published MNIST records are counted on rows 60,000 to 69,999 of the committed
archive. This writes their pictures, a manifest and a split plan, so that a
reading of them goes through the same worker and the same scripts as any other
set. The plan has no training and no validation digits: all 10,000 sit in its
benchmark role, so a script asks for ``--allow-benchmark`` before it reads one.
The project's own 1,000 benchmark digits are among them, here under new ids.

Reading these digits needs the owner's word, and nothing is learned on them.

    python scripts/build_official_test_set.py --out <folder>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.experiment.split_plan import SCHEMA, plan_fingerprint  # noqa: E402

ARCHIVE = ROOT / "data" / "images" / "mnist-classification" / "mnist_full.npz"
IMAGES = ROOT / "data" / "images" / "mnist-classification" / "official-test"
NAME = "MNIST-official-test"
VERSION = "mnist-official-test-v1"
FIRST, ROWS = 60_000, 70_000


def build(archive: Path, images_dir: Path, *, root: Path = ROOT,
          limit: int | None = None) -> list[dict[str, Any]]:
    """Write the pictures and return one manifest row for each, in the archive's order."""
    import numpy as np
    from PIL import Image

    with np.load(archive) as data:
        images, labels = data["images"], data["labels"]
    if images.shape != (ROWS, 28, 28):
        raise SystemExit(f"not the archive of 70,000 digits: {images.shape}")
    try:
        inside = images_dir.resolve().relative_to(root.resolve())
    except ValueError:
        raise SystemExit("the pictures must lie inside the repository folder, where a reader "
                         "looks for them") from None
    images_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, index in enumerate(range(FIRST, ROWS)[:limit], start=1):
        sample_id = f"test10k_{number:05d}"
        out = io.BytesIO()
        Image.fromarray(images[index], mode="L").save(out, format="PNG")
        (images_dir / f"{sample_id}.png").write_bytes(out.getvalue())
        digit = int(labels[index])
        rows.append({
            "sample_id": sample_id, "label": str(digit), "label_int": digit, "dataset": "mnist",
            "split": "validation", "policy_use": "official_test_only",
            "truth_tier": "gold_candidate", "sampling_version": VERSION,
            "source_index": index, "source_split": "test",
            "original_filename": f"{sample_id}.png", "file_ext": "png",
            "repo_rel_path": (inside / f"{sample_id}.png").as_posix(),
            "sha256": hashlib.sha256(out.getvalue()).hexdigest(),
        })
    return rows


def plan_of(rows: Sequence[dict[str, Any]], manifest: str) -> dict[str, Any]:
    """A plan with every digit in the benchmark role and nothing to learn or to gate on."""
    plan: dict[str, Any] = {
        "schema": SCHEMA, "area": "MNIST_Digits", "seed": 0, "manifest": manifest,
        "fit_ids": [], "gate_ids": [], "validation_ids": [row["sample_id"] for row in rows],
        "counts": {"fit": 0, "gate": 0, "validation": len(rows)},
        "validation_split": "validation",
        "note": "The official MNIST test digits, archive rows 60,000 to 69,999. They are scored "
                "only, with the owner's word. Nothing is learned on them.",
    }
    plan["fingerprint"] = plan_fingerprint(plan)
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path, help="folder for manifest and plan")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--images-dir", type=Path, default=IMAGES)
    parser.add_argument("--limit", type=int, default=None, help="only the first N, for a trial")
    args = parser.parse_args(argv)
    rows = build(args.archive, args.images_dir, limit=args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / f"{NAME}.manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                        encoding="utf-8")
    plan = plan_of(rows, manifest.name)
    (args.out / f"{NAME}.plan.json").write_text(json.dumps(plan, indent=2) + "\n",
                                                encoding="utf-8")
    counts = [sum(1 for row in rows if row["label_int"] == digit) for digit in range(10)]
    print(f"{len(rows)} official test digits: pictures in {args.images_dir.name}, "
          f"{manifest.name} and {NAME}.plan.json in {args.out.name}")
    print(f"digits 0 to 9: {counts}. Fingerprint {plan['fingerprint'][:16]}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
