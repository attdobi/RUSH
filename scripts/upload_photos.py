#!/usr/bin/env python3
"""Upload the photos of a plan to Anthropic once, so that a study can send them by file id.

The index says which file holds which photo, by the hash of the original image. A photo that is in
the index and stays valid long enough is not uploaded again. After a change in how photos are made
ready, those that come out the same keep their upload. An upload lasts two days and costs nothing.
Benchmark images are never touched: a development plan names none.

The example pictures of a graph have an index of their own (``examples``). A growth run uploads them
before the first request that needs them, and the final reading does the same.

    python scripts/upload_photos.py --split-plan P --manifest M --index data/uploads/anthropic.json
    ... --live          # without it, only count what would be uploaded
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.experiment.split_plan import load_split_plan  # noqa: E402
from pipeline.labeling.image_prep import JPEG_QUALITY, prepare_image_bytes  # noqa: E402
from pipeline.providers import anthropic_files  # noqa: E402
from pipeline.providers.ontology import get_ontology  # noqa: E402
from pipeline.providers.registry import build_client  # noqa: E402
from pipeline.providers.retries import retry_call  # noqa: E402

READER = "anthropic/claude-haiku-5-5-low"
# A study can take a night. An upload that ends sooner is replaced before it starts.
MUST_LAST_S = 18 * 3600
SAVE_EVERY = 200


def photos(plan: Path, manifest: Path) -> dict[str, Path]:
    """The training and validation images that the plan names."""
    doc = load_split_plan(plan)
    if not doc.get("development_only"):
        raise ValueError(f"{plan.name} is not a development plan")
    wanted = {*doc["fit_ids"], *doc["gate_ids"]}
    rows = map(json.loads, manifest.read_text(encoding="utf-8").splitlines())
    return {row["sample_id"]: ROOT / row["repo_rel_path"] for row in rows if row["sample_id"] in wanted}


def unchanged(paths: Iterable[Path], uploads: anthropic_files.Uploads, shape: dict[str, Any], *,
              at_once: int) -> dict[str, dict[str, Any]]:
    """The uploads whose photo is the same, byte for byte, when it is made ready in this shape."""
    def one(path: Path) -> tuple[str, dict[str, Any]] | None:
        raw = path.read_bytes()
        key = anthropic_files.fingerprint(raw)
        same = uploads.valid(key) and prepare_image_bytes(raw, **shape).sha256 == uploads.files[key]["sha256"]
        return (key, uploads.files[key]) if same else None

    with ThreadPoolExecutor(max_workers=at_once) as pool:
        return dict(filter(None, pool.map(one, paths)))


def upload(paths: dict[str, Path], index: Path, *, area: str, live: bool, at_once: int = 16) -> dict[str, int]:
    """Bring the index up to date. ``known`` photos were there already.

    The area decides the size. A request finds an upload only if it asks for the same one.
    """
    client = build_client(READER)
    shape = dict(max_size=get_ontology(area).max_image_size, jpeg_quality=JPEG_QUALITY)
    uploads = anthropic_files.Uploads(index)
    if uploads.prepared_as != anthropic_files.settings(**shape):
        uploads.files = unchanged(paths.values(), uploads, shape, at_once=at_once)
        uploads.prepared_as = anthropic_files.settings(**shape)
        if live:
            uploads.save()
    lock, done = threading.Lock(), {"known": 0, "uploaded": 0, "to_upload": 0}

    def one(path: Path) -> None:
        raw = path.read_bytes()
        key = anthropic_files.fingerprint(raw)
        with lock:
            if uploads.valid(key, left_s=MUST_LAST_S):
                done["known"] += 1
                return
            done["to_upload"] += 1
        if not live:
            return
        image = prepare_image_bytes(raw, **shape)
        got = retry_call(
            lambda: client._ensure_client().files.upload(  # noqa: SLF001 - the judge's own client
                # The name says nothing about the photo. Its own can hold the label.
                file=(f"{image.sha256[:16]}.jpg", image.bytes_, image.mime_type),
                expires_in_seconds=anthropic_files.LIFETIME_S),
            is_retryable=client._is_retryable, extract_retry_after=client._retry_after,  # noqa: SLF001
            label="anthropic.files.upload")
        with lock:
            uploads.files[key] = {
                "file_id": got.id, "expires_at": int(time.time()) + anthropic_files.LIFETIME_S,
                "sha256": image.sha256, "width": image.width, "height": image.height,
                "byte_size": image.byte_size}
            done["uploaded"] += 1
            if done["uploaded"] % SAVE_EVERY == 0:
                uploads.save()
                print(f"[upload] {done['uploaded']} photos", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=at_once) as pool:
            list(pool.map(one, paths.values()))
    finally:
        if done["uploaded"]:
            uploads.save()
    return done


def examples(paths: Iterable[Path], area: str) -> None:
    """Upload these example pictures, if this study sends them by file id. They go out with every request."""
    index, wanted = os.environ.get(anthropic_files.EXAMPLES_VAR), {str(path): path for path in paths}
    if index and wanted:
        upload(wanted, Path(index), area=area, live=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-plan", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    try:
        done = upload(photos(args.split_plan, args.manifest), args.index,
                      area=load_split_plan(args.split_plan)["area"], live=args.live)
    except (OSError, ValueError) as exc:
        print(f"[upload] {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"kind": "uploads", **done}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
