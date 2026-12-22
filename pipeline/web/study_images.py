"""Which images of the agreed studies the site shows.

Their folders also hold the final images. A study reads those once, at its end, and nobody can look
at one before that. Only plain names are served. Refusing the names that look final would not be
enough, because the file system of the host may treat two spellings as one name.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

from pipeline.thumbnails import GENAI_STUDY_ROOTS_REL, HIDDEN_RULE_ROOTS_REL, MNIST_STUDY_ROOTS_REL

from .demo_area import DEFAULT_POLICY_AREA, FLAG_POLICY_AREA, MNIST_POLICY_AREA

FOLDERS = {root.as_posix(): area for area, roots in (
    (DEFAULT_POLICY_AREA, GENAI_STUDY_ROOTS_REL),
    (MNIST_POLICY_AREA, MNIST_STUDY_ROOTS_REL),
    (FLAG_POLICY_AREA, HIDDEN_RULE_ROOTS_REL),
) for root in roots}
# Names from scripts/build_large_validation.py and scripts/build_hidden_rule.py.
_OPEN = re.compile(r"(?:(?:trn2k|val1k)_[0-9]{4}|hr[1-4]_(?:training|validation)_[0-9]{3})\.(?:jpg|png)")
_FINAL = re.compile(r"(fin1k_[0-9]{4}|hr[1-4]_final_[0-9]{3})\.(?:jpg|png)")


def is_open(repo_root: Path, folder: str, name: str) -> bool:
    """A final image opens once a completed paid reading has used it."""
    final = _FINAL.fullmatch(name)
    return bool(final[1] in _read(repo_root, FOLDERS[folder]) if final else _OPEN.fullmatch(name))


def picture(repo_root: Path | str, area: str | None, image_id: str) -> str | None:
    """Where the site serves a study image, or None when it does not show it."""
    root = Path(repo_root)
    for folder, owner in FOLDERS.items():
        for name in (f"{image_id}.jpg", f"{image_id}.png"):
            if owner == area and is_open(root, folder, name) and (root / folder / name).is_file():
                return f"{folder}/{name}"
    return None


def _read(repo_root: Path, area: str) -> set[str]:
    out: set[str] = set()
    for path in (Path(repo_root) / "data/final-readings").glob("final-*/answers.json"):
        out |= _images_of(path, path.with_name("final.json").stat().st_mtime_ns).get(area, frozenset())
    return out


@lru_cache(maxsize=32)
def _images_of(answers: Path, _changed_ns: int) -> dict[str, frozenset[str]]:
    record = json.loads(answers.with_name("final.json").read_text(encoding="utf-8"))
    if not record["live"] or record["status"] != "completed":
        return {}
    return {record["area"]: frozenset(json.loads(answers.read_text(encoding="utf-8"))["images"])}
