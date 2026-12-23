#!/usr/bin/env python3
"""Freeze 1,000 validation and 1,000 final images that nothing has used before.

Validation images decide which rules are kept, so a score on them flatters the
result. Final images are read once, after growth, to compare the starting
question with what was learned. The sealed benchmark is neither: it is carried
over from the base plan unchanged.

Writes the images, a manifest that adds them to the current one and two
development plans with the same 400 training images. In the final plan the
final images take the validation role, so the usual scripts can score them.
Nothing here calls a model.

Generative_AI draws from the local source image tree, balanced over source and
class. Every image listed in a known manifest is excluded, by path, by file
hash and by near-duplicate hash. Images are re-encoded exactly like the
training images. MNIST_Digits draws from the 60,000 training digits.

Run it in the checkout that holds the source images. Outputs are private::

    python -m scripts.build_large_validation --area Generative_AI \\
        --base-plan PLAN --known-manifest FULL_MANIFEST --out-dir DIR

A tree needs enough mistakes in every branch to grow deep, and a small gain can
only be proven on many images. ``--more-training N``, ``--more-validation N`` and
``--more-final N`` take a pair of plans made as above and add new images to it.
The images that were there keep their roles. Final images may only be added while
nothing has read them. The new pair is named after its number of training images::

    python -m scripts.build_large_validation --area Generative_AI --more-training 1520 \\
        --base-plan DIR/GenAI-1000.validation.json --known-manifest FULL_MANIFEST --out-dir DIR

``--second-final N`` makes one more final plan for the same training images, with N
images that nothing has read. It is for a policy that grows after the first final
images were read. ``--final-name third`` makes another one after that. No two of them
share an image::

    python -m scripts.build_large_validation --area MNIST_Digits --second-final 5000 \\
        --base-plan DIR/MNIST-20000.validation.json --out-dir DIR

``--move-to-final N`` draws nothing. When no unused photos are left, it moves N validation
images to the final ones, evenly over source and class. The new pair serves runs that start
from an empty policy: nothing they learn has seen these images. The plan says how many were
validation images of earlier runs::

    python -m scripts.build_large_validation --area Generative_AI --move-to-final 2500 \\
        --base-plan DIR/GenAI-5760.validation.json --out-dir DIR

``--again SOURCE`` also draws that source's photos on which earlier runs were only
developed. A run that starts from an empty policy has learned nothing from them.
The plans say how many there are.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from itertools import accumulate, islice, zip_longest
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
SET_N = 1000
# Set name to the prefix of its image IDs.
SETS = {"validation": "val1k", "final": "fin1k"}
MORE = {"training": "trn2k", **SETS}
FOLDERS = {"training": "study-training", "validation": "study-1000", "final": "study-1000"}
# Of 64 bits. Re-encodes and small crops of one picture stay within this.
MAX_DISTANCE = 4
SOURCES = ("midjourney", "sdv1_4", "wfir")
LABELS = ("ai_generated", "not_ai_generated")
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def rank(key: str) -> str:
    return hashlib.sha256(f"{SEED}:{VERSION}:{key}".encode()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def image_row(use: str, sample_id: str, label: str, path: Path, payload: bytes, root: Path,
              **extra) -> dict:
    if path.exists() and path.read_bytes() != payload:
        raise SystemExit(f"{path.name} belongs to another set. A frozen set is never replaced.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "sample_id": sample_id, "label": label, "split": POOL_SPLIT, "policy_use": f"{use}_only",
        "truth_tier": "gold_candidate", "sampling_version": VERSION, "seed": SEED,
        "original_filename": path.name, "file_ext": path.suffix[1:],
        "repo_rel_path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(payload).hexdigest(), **extra,
    }


def numbered(chosen: list[tuple], sets: dict[str, str], known: list[dict]
             ) -> list[tuple[str, tuple]]:
    """One shuffled ID sequence per set, so an ID says nothing about its image.

    The numbers go on after the ones that are taken.
    """
    out = []
    for use, prefix in sets.items():
        taken = [int(row["sample_id"].rpartition("_")[2]) for row in known
                 if str(row.get("sample_id")).rpartition("_")[0] == prefix]
        members = sorted((item for item in chosen if item[0] == use),
                         key=lambda item: rank(f"order:{item[-2]}"))
        out += [(f"{prefix}_{number:04d}", item)
                for number, item in enumerate(members, max(taken, default=0) + 1)]
    return out


def known_images(known: list[dict], *, root: Path, workers: int = 8) -> tuple[set[str], set[str], list[int]]:
    """Paths, file hashes and near-duplicate hashes of every known image."""
    paths = {row.get("source_repo_rel_path") or row["repo_rel_path"] for row in known}
    hashes = {row[key] for row in known for key in ("sha256", "source_sha256") if row.get(key)}
    on_disk = [root / path for path in sorted(paths) if (root / path).is_file()]
    if len(on_disk) != len(paths):
        raise ValueError(f"{len(paths) - len(on_disk)} known image(s) missing. "
                         "Near-duplicates could not be ruled out.")
    with ThreadPoolExecutor(workers) as pool:
        return paths, hashes, list(pool.map(dhash, on_disk))


def draw_photos(source_root: Path, known: list[dict], *, root: Path, images_dir: Path | dict[str, Path],
                n: int | dict[str, int] = SET_N, workers: int = 8, sets: dict[str, str] = SETS
                ) -> tuple[list[dict], dict]:
    """Each set is balanced over source and class. IDs and file names reveal neither.

    Images that are added to a plan (``MORE``) may fall short of a source. Then each
    set gets its share of what is left, and the other sources fill up the class. The
    first validation and final sets must be balanced.
    """
    sizes = n if isinstance(n, dict) else dict.fromkeys(sets, n)
    folder = images_dir if isinstance(images_dir, dict) else dict.fromkeys(sets, images_dir)
    paths, hashes, seen = known_images(known, root=root, workers=workers)
    skipped = {"known": 0, "near_duplicate": 0}

    def unused(source: str, label: str):
        for path in sorted((p for p in (source_root / source / label).iterdir()
                            if p.suffix.lower() in SUFFIXES),
                           key=lambda p: rank(f"{source}/{label}/{p.name}")):
            name = path.relative_to(root).as_posix()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if name in paths or digest in hashes:
                skipped["known"] += 1
                continue
            value = dhash(path)
            if any(hamming(value, other) <= MAX_DISTANCE for other in seen):
                skipped["near_duplicate"] += 1
                continue
            seen.append(value)
            yield source, label, path, name, digest

    cells = [(source, label) for source in SOURCES for label in LABELS]
    streams = [unused(*cell) for cell in cells]
    chosen: list[tuple] = []
    short: Counter[tuple[str, str]] = Counter()
    for index, (cell, stream) in enumerate(zip(cells, streams)):
        need = {use: sizes[use] // len(cells) + (index < sizes[use] % len(cells)) for use in sets}
        total = sum(need.values())
        found = list(islice(stream, total))
        if len(found) < total and "training" not in sets:
            raise ValueError(f"Only {len(found)} of {total} unused images for {'/'.join(cell)}")
        ends = [len(found) * so_far // total for so_far in accumulate(need.values())]
        for use, begin, end in zip(sets, [0, *ends], ends):
            chosen += [(use, *item) for item in found[begin:end]]
            short[use, cell[1]] += need[use] - (end - begin)
    in_turn = {label: (item for turn in zip_longest(*(
        stream for cell, stream in zip(cells, streams) if cell[1] == label)) for item in turn if item is not None)
        for label in LABELS}
    for (use, label), need in short.items():
        picked = [(use, *item) for item in islice(in_turn[label], need)]
        if len(picked) < need:
            raise ValueError(f"{need - len(picked)} unused {label} images too few")
        chosen += picked

    def encode(item):
        sample_id, (use, source, label, path, name, digest) = item
        payload, width, height = jpeg_payload(
            path, max_edge=DEFAULT_JPEG_MAX_EDGE, quality=DEFAULT_JPEG_QUALITY)
        return image_row(use, sample_id, label, folder[use] / f"{sample_id}.jpg", payload, root,
                         dataset=source, label_int=int(label == "ai_generated"),
                         source_repo_rel_path=name, source_sha256=digest,
                         portable_width=width, portable_height=height, portable_encoding="jpeg")

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(encode, numbered(chosen, sets, known)))
    return rows, skipped


def draw_digits(archive: Path, known: list[dict], *, root: Path, images_dir: Path,
                n: int = SET_N, sets: dict[str, str] = SETS) -> tuple[list[dict], dict]:
    """Each set has equal numbers of each digit, from the archive's training rows."""
    import numpy as np

    with np.load(archive) as data:
        images, labels = data["images"][:60_000], data["labels"][:60_000]
    used = {int(row["source_index"]) for row in known if row.get("source_index") is not None}
    pixels = {images[i].tobytes() for i in used if i < len(images)}
    skipped = {"known": 0, "near_duplicate": 0}

    def unused(digit: int):
        for index in sorted((int(i) for i in np.flatnonzero(labels == digit)),
                            key=lambda i: rank(f"mnist/{i}")):
            if index in used:
                skipped["known"] += 1
            elif images[index].tobytes() in pixels:
                skipped["near_duplicate"] += 1
            else:
                pixels.add(images[index].tobytes())
                yield digit, index, None

    streams = [unused(digit) for digit in range(10)]
    chosen: list[tuple] = []
    for use in sets:
        for digit, stream in enumerate(streams):
            picked = [(use, *item) for item in islice(stream, n // 10)]
            if len(picked) < n // 10:
                raise ValueError(f"Too few unused examples of {digit}")
            chosen += picked
    rows = []
    for sample_id, (use, digit, index, _) in numbered(chosen, sets, known):
        out = io.BytesIO()
        Image.fromarray(images[index], mode="L").save(out, format="PNG")
        rows.append(image_row(use, sample_id, str(digit), images_dir / f"{sample_id}.png",
                              out.getvalue(), root, dataset="mnist", label_int=digit,
                              source_index=index, source_split="train"))
    return rows, skipped


def new_plan(base: dict, fit_ids: list[str], gate_ids: list[str], use: str, *, manifest: str,
             checks: dict) -> dict:
    """A plan of images that nothing has used. The benchmark stays the one the base plan sealed."""
    plan = {
        "schema": base["schema"], "area": base["area"], "seed": SEED, "development_only": True,
        "manifest": manifest, "pool_split": POOL_SPLIT, "validation_split": base["validation_split"],
        "fit_ids": fit_ids, "gate_ids": sorted(gate_ids), "validation_ids": sorted(base["validation_ids"]),
    }
    plan["counts"] = {role: len(plan[f"{role}_ids"]) for role in ("fit", "gate", "validation")}
    plan["gate_role"] = use
    plan["leak_checks"] = {"base": base["fingerprint"], "gate_never_used_before": True, **checks}
    plan["fingerprint"] = plan_fingerprint(plan)
    return plan


def freeze_plan(base: dict, current: list, new: list[dict], use: str, *, manifest: str,
                checks: dict, fit_n: int = FIT_N) -> dict:
    """Any earlier development image may train here, because every image in the
    validation role is new."""
    pool = [r for r in current if r.split == POOL_SPLIT]
    return new_plan(base, stratified_sample(pool, fit_n, tag=f"{SEED}:{VERSION}:fit"),
                    [row["sample_id"] for row in new if row["policy_use"] == f"{use}_only"],
                    use, manifest=manifest, checks=checks)


def widen_plan(base: dict, new: list[dict], *, manifest: str, checks: dict) -> dict:
    """The same plan with more training images, and more of the images in its validation role."""
    def added(use: str) -> list[str]:
        return [row["sample_id"] for row in new if row["policy_use"] == f"{use}_only"]

    plan = {**base, "manifest": manifest,
            "fit_ids": sorted([*base["fit_ids"], *added("training")]),
            "gate_ids": sorted([*base["gate_ids"], *added(base["gate_role"])]),
            "leak_checks": {**base["leak_checks"], "widened": base["fingerprint"], **checks}}
    plan["counts"] = {**base["counts"], "fit": len(plan["fit_ids"]), "gate": len(plan["gate_ids"])}
    plan["fingerprint"] = plan_fingerprint(plan)
    return plan


def move_to_final(plans: dict[str, dict], rows: list[dict], n: int) -> dict[str, dict]:
    """The same images with ``n`` of the validation ones among the final ones. Every source and class gives its share."""
    gate = set(plans["validation"]["gate_ids"])
    cells: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        if row["sample_id"] in gate:
            cells.setdefault((str(row.get("dataset")), row["label"]), []).append(row["sample_id"])
    if not 0 < n < len(gate):
        raise ValueError("Some validation images have to stay")
    # One order over all cells, in which each cell is spread evenly. So its share is right to within one.
    order = sorted((place / len(ids), cell, i) for cell, ids in sorted(cells.items())
                   for place, i in enumerate(sorted(ids, key=lambda i: rank(f"final:{i}")), 1))
    moved = [i for _, _, i in order[:n]]
    out = {}
    for use, gate_ids in (("validation", gate - set(moved)), ("final", {*plans["final"]["gate_ids"], *moved})):
        plan = {**plans[use], "gate_ids": sorted(gate_ids), "leak_checks": {
            **plans[use]["leak_checks"], "shared": plans[use]["fingerprint"], "moved_from_validation_to_final": n}}
        if use == "final":
            plan["leak_checks"]["gate_never_used_before"] = False
        plan["counts"] = {**plan["counts"], "gate": len(gate_ids)}
        plan["fingerprint"] = plan_fingerprint(plan)
        out[use] = plan
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--area", required=True, choices=("Generative_AI", "MNIST_Digits"))
    parser.add_argument("--base-plan", required=True, type=Path)
    parser.add_argument("--known-manifest", action="append", default=[], type=Path,
                        help="Also exclude every image in this manifest. Repeatable.")
    parser.add_argument("--out-dir", required=True, type=Path,
                        help="Private folder for the plans and their manifest.")
    parser.add_argument("--more-training", type=int, default=0, metavar="N",
                        help="Add N new training images to the plans next to --base-plan.")
    parser.add_argument("--more-validation", type=int, default=0, metavar="N",
                        help="With --more-training: add N new validation images as well.")
    parser.add_argument("--more-final", type=int, default=0, metavar="N",
                        help="With --more-training: add N new final images as well.")
    parser.add_argument("--second-final", type=int, default=0, metavar="N",
                        help="Only a second final plan with N new images, for the training images of the "
                             "plans next to --base-plan.")
    parser.add_argument("--final-name", default="second", metavar="NAME",
                        help="With --second-final: the name of the new plan (default: second).")
    parser.add_argument("--move-to-final", type=int, default=0, metavar="N",
                        help="Only a new pair of plans, in which N validation images are final ones.")
    parser.add_argument("--again", choices=SOURCES,
                        help="Photos of this source that a known manifest lists only as "
                             "development images may be drawn again.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="Checkout that holds the images (default: this one).")
    args = parser.parse_args(argv)
    photos, second = args.area == "Generative_AI", args.second_final
    more = args.more_training or second
    adding = {"training": args.more_training, "validation": args.more_validation,
              "final": args.more_final or second}
    if second and (args.more_training or args.more_validation or args.more_final):
        raise SystemExit("--second-final comes alone. The other plans stay as they are.")
    if min(adding.values()) < 0 or (any(adding.values()) and not more) or (
            not photos and any(n % 10 for n in adding.values())):
        raise SystemExit("--more-training must be positive, and for digits a multiple of ten. "
                         "The same goes for --more-validation and --more-final, which need it.")
    if args.again and not (photos and args.more_training):
        raise SystemExit("--again adds photos to a pair of plans")
    if args.move_to_final:
        if more or args.again:
            raise SystemExit("--move-to-final comes alone. It draws no images.")
        stem = args.base_plan.name.removesuffix(".validation.json")
        plans = {use: load_split_plan(args.base_plan.with_name(f"{stem}.{use}.json")) for use in SETS}
        manifest = args.base_plan.with_name(plans["validation"]["manifest"])
        paths = {use: args.out_dir / f"{stem}.shared.{use}.json" for use in SETS}
        if any(path.exists() for path in paths.values()):
            raise SystemExit("This set already exists. A frozen set is never replaced.")
        for use, plan in move_to_final(plans, read_rows(manifest), args.move_to_final).items():
            validate_split_plan(plan, load_records(manifest))
            save_split_plan(plan, paths[use])
            print(json.dumps({use: {"fingerprint": plan["fingerprint"], **plan["counts"]}}))
        return 0
    current_path = GENAI_PORTABLE_MANIFEST if photos else MNIST_SAMPLE_MANIFEST
    name = "GenAI" if photos else "MNIST"
    if more:
        # The images to add to, with every image drawn so far.
        stem = args.base_plan.name.removesuffix(".validation.json")
        earlier = {use: load_split_plan(args.base_plan.with_name(f"{stem}.{use}.json"))
                   for use in SETS}
        current_path = args.base_plan.with_name(earlier["validation"]["manifest"])
        base = earlier["validation"]
    else:
        base = load_split_plan(args.base_plan, load_records(current_path))
    if base["area"] != args.area or base.get("development_only") is not True:
        raise SystemExit("The base plan must be a development-only plan for this area.")
    listed = [row for path in args.known_manifest for row in read_rows(path)]
    again = {row["sha256"] for row in listed
             if args.again and row.get("dataset") == args.again and row.get("split") == POOL_SPLIT}
    known = [*read_rows(current_path), *(row for row in listed if row["sha256"] not in again)]
    root = args.root.resolve()
    data = root / "data/images" / ("genai-classification" if photos else "mnist-classification")
    size = len(base["fit_ids"]) + args.more_training if more else SET_N
    named = f"{name}-{size}.{args.final_name}" if second else f"{name}-{size}"
    manifest_path = args.out_dir / f"{named}.manifest.jsonl"
    plan_paths = {use: args.out_dir / f"{named}.{use}.json" for use in (("final",) if second else SETS)}
    if second:
        earlier["final"]["gate_ids"] = []
        # The images of the other final plans for the same training images.
        here = {row["sample_id"] for row in known}
        known += [row for path in sorted(args.base_plan.parent.glob(f"{stem}.*.manifest.jsonl"))
                  for row in read_rows(path) if row["sample_id"] not in here]
    if any(path.exists() for path in (manifest_path, *plan_paths.values())):
        raise SystemExit("This set already exists. A frozen set is never replaced.")
    if photos:
        new, skipped = draw_photos(
            data / "source-datasets", known, root=root, sets=MORE if more else SETS,
            n=adding if more else SET_N,
            images_dir={use: data / folder for use, folder in FOLDERS.items()})
    else:
        new, skipped = [], Counter()
        for sets, n in ([({use: MORE[use]}, n) for use, n in adding.items()] if more else [(SETS, SET_N)]):
            if n:
                drawn, left_out = draw_digits(data / "mnist_full.npz", [*known, *new], root=root, n=n,
                                              sets=sets, images_dir=data / FOLDERS[next(iter(sets))])
                new += drawn
                skipped.update(left_out)
    rows = read_rows(current_path) + new
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                             encoding="utf-8")
    records = load_records(manifest_path)
    checks = {"near_duplicate_distance": MAX_DISTANCE if photos else 0, "known_images": len(known),
              **{f"skipped_{key}": value for key, value in skipped.items()}}
    if again:
        # Earlier runs grew rules on these. It matters only to a run that starts from such rules.
        repeated = [row for row in new if row.get("source_sha256") in again]
        checks["development_images_drawn_again"] = dict(Counter(row["policy_use"] for row in repeated))
        checks["gate_never_used_before"] = not any(row["policy_use"] == "validation_only" for row in repeated)
    summary = {"manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), **checks}
    for use, path in plan_paths.items():
        plan = (widen_plan(earlier[use], new, manifest=manifest_path.name, checks=checks) if more
                else freeze_plan(base, load_records(current_path), new, use,
                                 manifest=manifest_path.name, checks=checks))
        validate_split_plan(plan, records)
        save_split_plan(plan, path)
        summary[use] = {"fingerprint": plan["fingerprint"], **plan["counts"]}
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
