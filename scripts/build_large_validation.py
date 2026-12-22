#!/usr/bin/env python3
"""Freeze 1,000 validation images that no run or plan has used before.

Writes the images, a manifest that adds them to the current one and a
development plan with 400 training images. The sealed benchmark of the base
plan is carried over unchanged. Nothing here calls a model.

Generative_AI draws from the local source image tree, balanced over source and
class. Every image listed in a known manifest is excluded, by path, by file
hash and by near-duplicate hash. Images are re-encoded exactly like the
training images. MNIST_Digits draws from the 60,000 training digits.

Run it in the checkout that holds the source images. Outputs are private::

    python -m scripts.build_large_validation --area Generative_AI \\
        --base-plan PLAN --known-manifest FULL_MANIFEST --out-dir DIR
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from pipeline.experiment.near_duplicates import dhash, hamming
from pipeline.experiment.split_plan import (
    POOL_SPLIT, load_split_plan, plan_fingerprint, save_split_plan, stratified_sample,
    validate_split_plan,
)
from pipeline.io_paths import GENAI_PORTABLE_MANIFEST, MNIST_SAMPLE_MANIFEST, REPO_ROOT
from pipeline.manifest import load_records
from scripts.build_portable_fixture import DEFAULT_JPEG_MAX_EDGE, DEFAULT_JPEG_QUALITY, jpeg_payload

VERSION = "validation-1000-v1"
SEED = 42
FIT_N = 400
GATE_N = 1000
# Of 64 bits. Re-encodes and small crops of one picture stay within this.
MAX_DISTANCE = 4
SOURCES = ("midjourney", "sdv1_4", "wfir")
LABELS = ("ai_generated", "not_ai_generated")
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _rank(key: str) -> str:
    return hashlib.sha256(f"{SEED}:{VERSION}:{key}".encode()).hexdigest()


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _row(sample_id: str, label: str, path: Path, payload: bytes, root: Path, **extra) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "sample_id": sample_id, "label": label, "split": POOL_SPLIT, "policy_use": "validation_only",
        "truth_tier": "gold_candidate", "sampling_version": VERSION, "seed": SEED,
        "original_filename": path.name, "file_ext": path.suffix[1:],
        "repo_rel_path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(payload).hexdigest(), **extra,
    }


def draw_photos(source_root: Path, known: list[dict], *, root: Path, images_dir: Path,
                n: int = GATE_N, workers: int = 8) -> tuple[list[dict], dict]:
    """Balanced over source and class. IDs and file names do not reveal either."""
    paths = {row.get("source_repo_rel_path") or row["repo_rel_path"] for row in known}
    hashes = {row[key] for row in known for key in ("sha256", "source_sha256") if row.get(key)}
    on_disk = [root / path for path in sorted(paths) if (root / path).is_file()]
    if len(on_disk) != len(paths):
        raise ValueError(f"{len(paths) - len(on_disk)} known image(s) missing. "
                         "Near-duplicates could not be ruled out.")
    with ThreadPoolExecutor(workers) as pool:
        seen = list(pool.map(dhash, on_disk))
    base, extra = divmod(n, len(SOURCES) * len(LABELS))
    skipped = {"known": 0, "near_duplicate": 0}
    chosen: list[tuple[str, str, Path]] = []
    cells = [(source, label) for source in SOURCES for label in LABELS]
    for index, (source, label) in enumerate(cells):
        need = base + (index < extra)
        files = sorted((p for p in (source_root / source / label).iterdir()
                        if p.suffix.lower() in SUFFIXES),
                       key=lambda p: _rank(f"{source}/{label}/{p.name}"))
        for path in files:
            if not need:
                break
            if (path.relative_to(root).as_posix() in paths
                    or hashlib.sha256(path.read_bytes()).hexdigest() in hashes):
                skipped["known"] += 1
                continue
            value = dhash(path)
            if any(hamming(value, other) <= MAX_DISTANCE for other in seen):
                skipped["near_duplicate"] += 1
                continue
            seen.append(value)
            chosen.append((source, label, path))
            need -= 1
        if need:
            raise ValueError(f"Only {base + (index < extra) - need} unused images for {source}/{label}")
    chosen.sort(key=lambda item: _rank("order:" + item[2].as_posix().removeprefix(root.as_posix())))

    def encode(numbered):
        number, (source, label, path) = numbered
        payload, width, height = jpeg_payload(
            path, max_edge=DEFAULT_JPEG_MAX_EDGE, quality=DEFAULT_JPEG_QUALITY)
        sample_id = f"val1k_{number:04d}"
        return _row(sample_id, label, images_dir / f"{sample_id}.jpg", payload, root,
                    dataset=source, label_int=int(label == "ai_generated"),
                    source_repo_rel_path=path.relative_to(root).as_posix(),
                    source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    portable_width=width, portable_height=height, portable_encoding="jpeg")

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(encode, enumerate(chosen, 1)))
    return rows, skipped


def draw_digits(archive: Path, known: list[dict], *, root: Path, images_dir: Path,
                n: int = GATE_N) -> tuple[list[dict], dict]:
    """Equal numbers of each digit from the training rows of the MNIST archive."""
    import numpy as np

    with np.load(archive) as data:
        images, labels = data["images"][:60_000], data["labels"][:60_000]
    used = {int(row["source_index"]) for row in known if row.get("source_index") is not None}
    pixels = {images[i].tobytes() for i in used if i < len(images)}
    skipped = {"known": 0, "near_duplicate": 0}
    chosen = []
    for digit in range(10):
        need = n // 10
        candidates = sorted((int(i) for i in np.flatnonzero(labels == digit)),
                            key=lambda i: _rank(f"mnist/{i}"))
        for index in candidates:
            if not need:
                break
            if index in used:
                skipped["known"] += 1
            elif images[index].tobytes() in pixels:
                skipped["near_duplicate"] += 1
            else:
                pixels.add(images[index].tobytes())
                chosen.append((digit, index))
                need -= 1
        if need:
            raise ValueError(f"Too few unused examples of {digit}")
    chosen.sort(key=lambda item: _rank(f"order:{item[1]}"))
    rows = []
    for number, (digit, index) in enumerate(chosen, 1):
        out = io.BytesIO()
        Image.fromarray(images[index], mode="L").save(out, format="PNG")
        sample_id = f"val1k_{number:04d}"
        rows.append(_row(sample_id, str(digit), images_dir / f"{sample_id}.png", out.getvalue(),
                         root, dataset="mnist", label_int=digit, source_index=index,
                         source_split="train"))
    return rows, skipped


def freeze_plan(base: dict, current: list, new: list[dict], *, manifest: str, checks: dict,
                fit_n: int = FIT_N) -> dict:
    """Any earlier development image may train here, because every validation
    image is new. The benchmark stays the one the base plan sealed."""
    pool = [r for r in current if r.split == POOL_SPLIT]
    plan = {
        "schema": base["schema"], "area": base["area"], "seed": SEED, "development_only": True,
        "manifest": manifest, "pool_split": POOL_SPLIT, "validation_split": base["validation_split"],
        "fit_ids": stratified_sample(pool, fit_n, tag=f"{SEED}:{VERSION}:fit"),
        "gate_ids": sorted(row["sample_id"] for row in new),
        "validation_ids": sorted(base["validation_ids"]),
    }
    plan["counts"] = {role: len(plan[f"{role}_ids"]) for role in ("fit", "gate", "validation")}
    plan["leak_checks"] = {"base": base["fingerprint"], "gate_never_used_before": True, **checks}
    plan["fingerprint"] = plan_fingerprint(plan)
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--area", required=True, choices=("Generative_AI", "MNIST_Digits"))
    parser.add_argument("--base-plan", required=True, type=Path)
    parser.add_argument("--known-manifest", action="append", default=[], type=Path,
                        help="Also exclude every image in this manifest. Repeatable.")
    parser.add_argument("--out-dir", required=True, type=Path,
                        help="Private folder for the plan and its manifest.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="Checkout that holds the images (default: this one).")
    args = parser.parse_args(argv)
    photos = args.area == "Generative_AI"
    current_path = GENAI_PORTABLE_MANIFEST if photos else MNIST_SAMPLE_MANIFEST
    base = load_split_plan(args.base_plan, load_records(current_path))
    if base["area"] != args.area or base.get("development_only") is not True:
        raise SystemExit("The base plan must be a development-only plan for this area.")
    known = [row for path in (current_path, *args.known_manifest) for row in _rows(path)]
    root = args.root.resolve()
    data = root / "data/images" / ("genai-classification" if photos else "mnist-classification")
    images_dir = data / "validation-1000"
    name = "GenAI" if photos else "MNIST"
    plan_path = args.out_dir / f"{name}-{FIT_N}-{GATE_N}.json"
    manifest_path = args.out_dir / f"{name}-{FIT_N}-{GATE_N}.manifest.jsonl"
    if images_dir.exists() or plan_path.exists() or manifest_path.exists():
        raise SystemExit("This set already exists. A frozen set is never replaced.")
    if photos:
        new, skipped = draw_photos(data / "source-datasets", known, root=root, images_dir=images_dir)
    else:
        new, skipped = draw_digits(data / "mnist_full.npz", known, root=root, images_dir=images_dir)
    rows = _rows(current_path) + new
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                             encoding="utf-8")
    records = load_records(manifest_path)
    plan = freeze_plan(base, load_records(current_path), new, manifest=manifest_path.name, checks={
        "near_duplicate_distance": MAX_DISTANCE if photos else 0, "known_images": len(known), **{
            f"skipped_{key}": value for key, value in skipped.items()}})
    validate_split_plan(plan, records)
    save_split_plan(plan, plan_path)
    print(json.dumps({"plan": plan_path.name, "fingerprint": plan["fingerprint"],
                      "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                      "counts": plan["counts"], "leak_checks": plan["leak_checks"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
