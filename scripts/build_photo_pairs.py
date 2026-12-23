#!/usr/bin/env python3
"""Draw training, validation and final photos from pairs of a real and an AI picture.

A policy only grows from mistakes, and on photos of older generators the judges make few.
Collections of newer generators come in pairs: each AI picture was made after a real one, so
both show the same kind of scene. The scene then says nothing about the label, and nothing
else may give it away either:

- **Shape.** Only pairs whose two pictures have the same shape take part. Nothing is cropped.
- **Size and file.** Both pictures are scaled as a whole to the longest edge of the smaller
  one and encoded like all our photos, under a name that says nothing.
- **Sets.** Both pictures of a pair go to the same set. A real picture that came with several
  generators is used once.
- **Copies.** A pair is left out if one of its pictures looks like a known image, or like one
  of a pair before it.

``--pairs`` names a folder with one folder per generator, and in each ``0_real`` and
``1_fake`` with the same file names. Every set gets each generator in the same share. If a
generator runs short, the others fill up. Generators named with ``--unseen`` form a final set
of their own, which shows whether what was learned holds for a generator that no training
photo came from. Pairs in the file ``--only-training`` were looked at before, so they may
only train.

Writes the images, one manifest that adds them to the base plan's images, and the plans
NAME.validation.json, NAME.final.json and, if asked for, NAME.unseen.final.json. All of them
train on the same new photos and keep the benchmark that the base plan sealed. Nothing here
calls a model. Outputs are private::

    python -m scripts.build_photo_pairs --pairs PAIRS --base-plan DIR/GenAI-5760.validation.json \\
        --name GenAI-2026 --training 4600 --validation 4900 --final 3500 --out-dir DIR

A final set can be read by the policies that were ready before it. A later one needs photos that
nothing has read. ``--second-final N`` makes one more final plan with N of them for the same training
photos, NAME.second.final.json, and leaves the other plans as they are::

    python -m scripts.build_photo_pairs --pairs PAIRS --base-plan DIR/GenAI-2026.validation.json \\
        --name GenAI-2026 --second-final 2500 --out-dir DIR
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from pipeline.experiment.near_duplicates import dhash
from pipeline.experiment.split_plan import load_split_plan, save_split_plan, validate_split_plan
from pipeline.io_paths import REPO_ROOT
from pipeline.manifest import load_records
from scripts.build_large_validation import (
    FOLDERS, MAX_DISTANCE, MORE, SUFFIXES, image_row, known_images, new_plan, numbered, rank, read_rows,
)
from scripts.build_portable_fixture import DEFAULT_JPEG_MAX_EDGE, DEFAULT_JPEG_QUALITY, jpeg_payload

AREA = "Generative_AI"
SIDES = {"0_real": "not_ai_generated", "1_fake": "ai_generated"}
# How far the two shapes of a pair may differ, as a share of the side.
SHAPE_TOLERANCE = 0.01
UNSEEN = "unseen"
_BITS = np.array([value.bit_count() for value in range(1 << 16)], dtype=np.uint8)


class _Looks:
    """Near-duplicate hashes of every picture so far, compared all at once."""

    def __init__(self, hashes: list[int], room: int) -> None:
        self._all = np.zeros(len(hashes) + room, dtype=np.uint64)
        self._all[:len(hashes)] = np.array(hashes, dtype=np.uint64)
        self._n = len(hashes)

    def has(self, look: int) -> bool:
        differ = (self._all[:self._n] ^ np.uint64(look)).view(np.uint16).reshape(-1, 4)
        return bool((_BITS[differ].sum(axis=1) <= MAX_DISTANCE).any())

    def add(self, look: int) -> None:
        self._all[self._n] = look
        self._n += 1


def find_pairs(folder: Path) -> list[tuple[str, Path, Path]]:
    """Name, real and AI file of every pair of one generator, in an order that chance sets."""
    files = {side: {path.relative_to(folder / side).with_suffix("").as_posix(): path
                    for path in (folder / side).rglob("*") if path.suffix.lower() in SUFFIXES}
             for side in SIDES}
    real, fake = files.values()
    if not real or real.keys() != fake.keys():
        raise ValueError(f"{folder.name}: {len(real.keys() ^ fake.keys())} file(s) without a partner, "
                         f"{len(real.keys() & fake.keys())} pairs")
    return [(name, real[name], fake[name])
            for name in sorted(real, key=lambda name: rank(f"{folder.name}/{name}"))]


def _look(path: Path) -> tuple[tuple[int, int], int, str]:
    with Image.open(path) as image:
        size = ImageOps.exif_transpose(image).size
    return size, dhash(path), hashlib.sha256(path.read_bytes()).hexdigest()


def usable_pairs(source: Path, generators: list[str], known: list[dict], *, root: Path,
                 workers: int = 8) -> tuple[dict[str, list[dict]], Counter]:
    """The pairs of each generator that may be drawn, and why the others may not."""
    _, digests, looks = known_images(known, root=root, workers=workers)
    pairs = {generator: find_pairs(source / generator) for generator in generators}
    seen = _Looks(looks, 2 * sum(map(len, pairs.values())))
    skipped: Counter[str] = Counter()
    usable: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(workers) as pool:
        for generator, found in pairs.items():
            usable[generator] = []
            sides = pool.map(_look, [path for _, *both in found for path in both])
            for (name, *both), real, fake in zip(found, sides, sides):
                (width, height), (wide, high) = real[0], fake[0]
                if abs(width * high - wide * height) > SHAPE_TOLERANCE * max(width * high, wide * height):
                    skipped["other_shape"] += 1
                elif digests & {real[2], fake[2]}:
                    skipped["used_before"] += 1
                elif seen.has(real[1]) or seen.has(fake[1]):
                    skipped["near_duplicate"] += 1
                else:
                    digests |= {real[2], fake[2]}
                    for _, look, _ in (real, fake):
                        seen.add(look)
                    usable[generator].append({
                        "pair": f"{generator}/{name}", "generator": generator, "paths": both,
                        "digests": (real[2], fake[2]),
                        "max_edge": min(DEFAULT_JPEG_MAX_EDGE, max(width, height), max(wide, high))})
    return usable, skipped


def share_out(usable: dict[str, list[dict]], sizes: dict[str, int], first: frozenset[str] = frozenset()
              ) -> list[tuple[str, dict]]:
    """The set of each drawn pair. Every set gets each generator in the same share, and the
    pairs in ``first`` go to the first set."""
    left = sum(sizes.values())
    drawn: list[tuple[bool, float, str, dict]] = []
    for place, (generator, pairs) in enumerate(sorted(usable.items(), key=lambda item: (len(item[1]), item[0]))):
        n = min(len(pairs), -(-left // (len(usable) - place)))
        left -= n
        pairs = sorted(pairs, key=lambda pair: pair["pair"] not in first)[:n]
        rest = sum(pair["pair"] not in first for pair in pairs)
        # Each generator is spread evenly over one order, so any run of it holds the same mix.
        drawn += [(pair["pair"] not in first, (number - (n - rest) + 0.5) / max(rest, 1), generator, pair)
                  for number, pair in enumerate(pairs)]
    if left:
        raise ValueError(f"{left} pairs too few")
    drawn.sort(key=lambda item: item[:3])
    if sum(not later for later, *_ in drawn) > next(iter(sizes.values())):
        raise ValueError("More pairs may only train than there are places")
    pairs = iter(drawn)
    return [(use, next(pairs)[3]) for use, n in sizes.items() for _ in range(n)]


def write_images(chosen: list[tuple[str, dict]], known: list[dict], *, root: Path, folders: dict[str, Path],
                 workers: int = 8) -> list[dict]:
    """Encode both pictures of every pair alike. The numbers go on after the known ones."""
    pictures = [(use, pair, label, path, path.relative_to(root).as_posix(), digest)
                for use, pair in chosen for label, path, digest in zip(SIDES.values(), pair["paths"], pair["digests"])]
    named = numbered(pictures, MORE, known)
    named += numbered(pictures, {UNSEEN: MORE["final"]}, [*known, *({"sample_id": name} for name, _ in named)])

    def encode(item):
        sample_id, (use, pair, label, path, name, digest) = item
        payload, width, height = jpeg_payload(path, max_edge=pair["max_edge"], quality=DEFAULT_JPEG_QUALITY)
        return image_row(use, sample_id, label, folders[use] / f"{sample_id}.jpg", payload, root,
                         dataset=pair["generator"], label_int=int(label == "ai_generated"), pair=pair["pair"],
                         source_repo_rel_path=name, source_sha256=digest,
                         portable_width=width, portable_height=height, portable_encoding="jpeg")

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(encode, named))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", required=True, type=Path, help="Folder with one folder per generator.")
    parser.add_argument("--base-plan", required=True, type=Path,
                        help="Its benchmark stays sealed, and its images count as known.")
    parser.add_argument("--known-manifest", action="append", default=[], type=Path,
                        help="Also exclude every image in this manifest. Repeatable.")
    parser.add_argument("--name", required=True, help="Name of the new plans, such as GenAI-2026.")
    for use in MORE:
        parser.add_argument(f"--{use}", type=int, metavar="N", help=f"Number of {use} photos.")
    parser.add_argument("--second-final", type=int, metavar="N",
                        help="In place of these three: only one more final plan with N new photos.")
    parser.add_argument("--unseen", action="append", default=[], metavar="GENERATOR",
                        help="All pairs of this generator form a second final set. Repeatable.")
    parser.add_argument("--only-training", type=Path, metavar="FILE",
                        help="Pairs that were looked at before, one GENERATOR/NAME per line.")
    parser.add_argument("--out-dir", required=True, type=Path,
                        help="Private folder for the plans and their manifest.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="Checkout that holds the images (default: this one).")
    args = parser.parse_args(argv)
    second = args.second_final is not None
    sizes = {use: getattr(args, use) for use in MORE}
    if (None in sizes.values()) != second or second and (any(sizes.values()) or args.unseen or args.only_training):
        raise SystemExit("--training, --validation and --final go together. --second-final comes alone.")
    if second:
        sizes = {"final": args.second_final}
    if any(n < 2 or n % 2 for n in sizes.values()):
        raise SystemExit("Every set holds whole pairs, so its size is an even number.")
    root, source = args.root.resolve(), args.pairs.resolve()
    generators = sorted(path.name for path in source.iterdir() if path.is_dir())
    if set(args.unseen) - set(generators) or not set(generators) - set(args.unseen):
        raise SystemExit(f"--unseen names some of these generators: {', '.join(generators)}")
    earlier = args.base_plan.with_name(json.loads(args.base_plan.read_text(encoding="utf-8"))["manifest"])
    base = load_split_plan(args.base_plan, load_records(earlier))
    if base["area"] != AREA or base.get("development_only") is not True:
        raise SystemExit(f"The base plan must be a development-only plan for {AREA}.")
    name = f"{args.name}.second" if second else args.name
    manifest = args.out_dir / f"{name}.manifest.jsonl"
    plans = {use: f"{name}.{use}.json" for use in sizes if use != "training"}
    if args.unseen:
        plans[UNSEEN] = f"{args.name}.{UNSEEN}.final.json"
    if any(path.exists() for path in (manifest, *(args.out_dir / name for name in plans.values()))):
        raise SystemExit("This set already exists. A frozen set is never replaced.")
    known = [*read_rows(earlier), *(row for path in args.known_manifest for row in read_rows(path))]
    # The generators for the test on unseen ones come first, so that no other pair takes their real pictures.
    order = [*(g for g in generators if g in args.unseen), *(g for g in generators if g not in args.unseen)]
    usable, skipped = usable_pairs(source, order, known, root=root)
    unseen = [(UNSEEN, pair) for generator in args.unseen for pair in usable.pop(generator)]
    first = frozenset(args.only_training.read_text(encoding="utf-8").splitlines() if args.only_training else ())
    chosen = share_out(usable, {use: n // 2 for use, n in sizes.items()}, first) + unseen
    images = root / "data/images/genai-classification"
    folders = {use: images / FOLDERS.get(use, FOLDERS["final"]) for use in (*MORE, UNSEEN)}
    new = write_images(chosen, known, root=root, folders=folders)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in [*read_rows(earlier), *new]),
                        encoding="utf-8")
    records = load_records(manifest)
    ids = {use: [row["sample_id"] for row in new if row["policy_use"] == f"{use}_only"] for use in (*MORE, UNSEEN)}
    checks = {"near_duplicate_distance": MAX_DISTANCE, "known_images": len(known), "pairs_stay_together": True,
              "shape_tolerance": SHAPE_TOLERANCE, **{f"skipped_{key}": n for key, n in sorted(skipped.items())}}
    summary = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), **checks}
    for use, name in plans.items():
        plan = new_plan(base, base["fit_ids"] if second else sorted(ids["training"]), ids[use],
                        "final" if use == UNSEEN else use,
                        manifest=manifest.name, checks=checks)
        validate_split_plan(plan, records)
        save_split_plan(plan, args.out_dir / name)
        summary[use] = {"fingerprint": plan["fingerprint"], **plan["counts"],
                        "generators": dict(Counter(pair["generator"] for one, pair in chosen if one == use))}
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
