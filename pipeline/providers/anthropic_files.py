"""Photos that are uploaded to Anthropic once and then sent by their file id.

Ten photos are 1.5 MB, and a growth run asks about the same ten hundreds of times. An uploaded photo
adds a few bytes to a request, and Claude keeps the photos of a request in its cache as long as all
that comes before them stays the same. So with uploads on, the part that changes from run to run
comes after the photos: the rules of a graph, or the question of a tree. The simple question stays
in front of the photos, where every judge has it.

``RUSH_ANTHROPIC_FILES`` names the index of the uploads and turns this on, for a whole study and
never for a part of it: with another order Haiku gives some other answers. A photo without a valid
upload is sent in full, in the same place. ``scripts/upload_photos.py`` writes the index.

``RUSH_ANTHROPIC_EXAMPLES`` names an index of its own for the example pictures of a graph. Digits are
small enough to be sent in full, but 48 examples in front of each one filled the upload line. Nothing
else about a request changes with it.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from pipeline.labeling.image_prep import OUTPUT_MIME_TYPE, PreparedImage

FILES_VAR = "RUSH_ANTHROPIC_FILES"
EXAMPLES_VAR = "RUSH_ANTHROPIC_EXAMPLES"
# Set to 1 for a reading that nobody repeats. Its photos then get no place in the cache.
ONCE_VAR = "RUSH_ANTHROPIC_ONCE"
# A time, for requests that are answered later (``anthropic_batches``). An upload that ends before it is not used.
UNTIL_VAR = "RUSH_ANTHROPIC_FILES_UNTIL"
SCHEMA = "rush.uploads/1"
BY_FILE_ID = "by file id, with a graph's rules or a tree's question after the photos"
EXAMPLES_BY_FILE_ID = "by file id, the images to label in full"
# How long an upload lasts, and how much of that must be left for it to be used.
LIFETIME_S = 172_800
MARGIN_S = 900
# Two readings of the same photos can be more than five minutes apart. An hour in the cache costs
# twice the input price once, and every reading after that a tenth.
CACHE = {"type": "ephemeral", "ttl": "1h"}
CACHE_WRITE_FACTOR = 2.0


def read_again() -> bool:
    """Whether these photos will be read more than once, so that storing them in the cache pays off."""
    return os.environ.get(ONCE_VAR) != "1"


def fingerprint(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class Uploads:
    """The uploaded photos, by the hash of the original file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if doc and doc.get("schema") != SCHEMA:
            raise ValueError(f"{path.name} is not an index of uploaded photos")
        self.prepared_as: dict[str, Any] = doc.get("prepared_as", {})
        self.files: dict[str, dict[str, Any]] = doc.get("files", {})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        draft = self.path.with_suffix(".tmp")
        draft.write_text(json.dumps({"schema": SCHEMA, "prepared_as": self.prepared_as,
                                     "files": self.files}) + "\n", encoding="utf-8")
        draft.replace(self.path)

    def valid(self, key: str, *, left_s: float = MARGIN_S) -> bool:
        until = float(os.environ.get(UNTIL_VAR) or time.time() + left_s)
        return self.files.get(key, {}).get("expires_at", 0) > until

    def find(self, image_path: str | Path, prepared_as: Mapping[str, Any]) -> tuple[str, PreparedImage] | None:
        """The file id of a photo, and what was uploaded. The photo itself is not decoded again."""
        if self.prepared_as != prepared_as:
            return None
        key = fingerprint(Path(image_path).read_bytes())
        if not self.valid(key):
            return None
        row = self.files[key]
        return row["file_id"], PreparedImage(
            bytes_=b"", sha256=row["sha256"], width=row["width"], height=row["height"],
            byte_size=row["byte_size"], mime_type=OUTPUT_MIME_TYPE, source_path=str(image_path))


@lru_cache(maxsize=4)
def _read(path: str) -> Uploads:
    return Uploads(Path(path))


def in_use() -> Uploads | None:
    """The index this process works with, or None when photos are sent in full."""
    path = os.environ.get(FILES_VAR)
    return _read(path) if path else None


def for_examples() -> Uploads | None:
    """The index that has a graph's example pictures: their own, or the one of all photos."""
    path = os.environ.get(EXAMPLES_VAR)
    return _read(path) if path else in_use()


def on_record() -> dict[str, str]:
    """What the record of a run says about this. Nothing when photos are sent in full."""
    return {**({"claude_photos": BY_FILE_ID} if os.environ.get(FILES_VAR) else {}),
            **({"claude_examples": EXAMPLES_BY_FILE_ID} if os.environ.get(EXAMPLES_VAR) else {})}


def settings(*, max_size: tuple[int, int], jpeg_quality: int) -> dict[str, Any]:
    """How a photo was made ready. An upload made another way is another picture."""
    return {"max_size": list(max_size), "jpeg_quality": jpeg_quality}
