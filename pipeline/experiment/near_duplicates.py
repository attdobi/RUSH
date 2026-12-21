"""Near-duplicate check between the locked items and the learning pool.

A split plan's roles are disjoint by sample id and by sha256, but two files
can differ in bytes and still be the same picture (a re-encode, a resize, a
crop of a few pixels). If such a pair straddles the benchmark (test) and training (fit), the
benchmark (test) score is no longer a clean read. This module finds those pairs
with a difference hash (dHash): the image is reduced to a 9x8 grayscale grid
and each bit records whether a pixel is brighter than its right neighbour.
Two images whose 64-bit hashes differ in at most ``max_distance`` bits are
reported as near-duplicates.

Distance 0 means "visually identical at 9x8". Small handwritten digits of
the same class often collide at low distances without being the same sample,
so the default policy is to REPORT and let the operator decide whether to
drop; ``scripts/build_split_plan.py --near-duplicates drop`` removes the
flagged items from the benchmark (test) candidates before the draw.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

HASH_SIZE = 8


def dhash(path: Path | str, *, size: int = HASH_SIZE) -> int:
    """Difference hash of one image file as a ``size*size``-bit integer."""
    from PIL import Image  # local import: Pillow is only needed for this check

    with Image.open(path) as img:
        gray = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        pixels = gray.tobytes()  # mode L: one byte per pixel, row-major
    bits = 0
    for row in range(size):
        offset = row * (size + 1)
        for col in range(size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def hash_records(records: Iterable[Any], *, root: Path | str) -> dict[str, int]:
    """``{sample_id: dhash}`` for records whose image file is on disk."""
    base = Path(root)
    out: dict[str, int] = {}
    for rec in records:
        path = base / rec.repo_rel_path
        if path.is_file():
            out[rec.sample_id] = dhash(path)
    return out


def cross_pairs(
    locked: Mapping[str, int],
    pool: Mapping[str, int],
    *,
    max_distance: int = 0,
) -> list[dict[str, Any]]:
    """Every (locked item, pool item) pair within ``max_distance`` bits."""
    by_hash: dict[int, list[str]] = {}
    for sample_id, value in pool.items():
        by_hash.setdefault(value, []).append(sample_id)
    pairs: list[dict[str, Any]] = []
    for locked_id in sorted(locked):
        value = locked[locked_id]
        if max_distance <= 0:
            for pool_id in sorted(by_hash.get(value, [])):
                pairs.append({"locked_id": locked_id, "pool_id": pool_id, "distance": 0})
            continue
        for other, ids in by_hash.items():
            distance = hamming(value, other)
            if distance <= max_distance:
                for pool_id in sorted(ids):
                    pairs.append(
                        {"locked_id": locked_id, "pool_id": pool_id, "distance": distance}
                    )
    return sorted(pairs, key=lambda p: (p["distance"], p["locked_id"], p["pool_id"]))


def near_duplicate_report(
    records: Sequence[Any],
    *,
    root: Path | str,
    locked_split: str,
    pool_split: str = "dev_golden",
    max_distance: int = 0,
) -> dict[str, Any]:
    """Compare every ``locked_split`` item with every ``pool_split`` item.

    The whole learning pool is checked (not only the ids a plan picked), so
    the answer holds for any fit/gate draw from that pool.
    """
    locked_records = [r for r in records if r.split == locked_split]
    pool_records = [r for r in records if r.split == pool_split]
    locked = hash_records(locked_records, root=root)
    pool = hash_records(pool_records, root=root)
    pairs = cross_pairs(locked, pool, max_distance=max_distance)
    return {
        "method": "dhash-8x8",
        "max_distance": max_distance,
        "locked_split": locked_split,
        "pool_split": pool_split,
        "n_locked_hashed": len(locked),
        "n_pool_hashed": len(pool),
        "n_locked_missing_files": len(locked_records) - len(locked),
        "n_pool_missing_files": len(pool_records) - len(pool),
        "n_pairs": len(pairs),
        "flagged_locked_ids": sorted({p["locked_id"] for p in pairs}),
        "pairs": pairs[:200],
    }


__all__ = ["cross_pairs", "dhash", "hamming", "hash_records", "near_duplicate_report"]
