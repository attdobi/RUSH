"""Which images of the agreed studies the site shows, and which passes over them.

Their folders also hold the final images. A study reads those once, at its end, and nobody can look
at one before that. Only plain names are served. Refusing the names that look final would not be
enough, because the file system of the host may treat two spellings as one name.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

from pipeline.thumbnails import GENAI_STUDY_ROOTS_REL, HIDDEN_RULE_ROOTS_REL, MNIST_STUDY_ROOTS_REL, thumbnail_rel_path_for_source

from .demo_area import DEFAULT_POLICY_AREA, FLAG_POLICY_AREA, MNIST_POLICY_AREA

FOLDERS = {root.as_posix(): area for area, roots in (
    (DEFAULT_POLICY_AREA, GENAI_STUDY_ROOTS_REL),
    (MNIST_POLICY_AREA, MNIST_STUDY_ROOTS_REL),
    (FLAG_POLICY_AREA, HIDDEN_RULE_ROOTS_REL),
) for root in roots}
# Names from scripts/build_large_validation.py and scripts/build_hidden_rule.py.
# A number has four digits, or five from 10,000 on.
_OPEN = re.compile(r"(?:(?:trn2k|val1k)_[0-9]{4,5}|hr[1-4]_(?:training|validation)_[0-9]{3})\.(?:jpg|png)")
_FINAL_ID = r"fin1k_[0-9]{4,}|hr[1-4]_final_[0-9]{3}"
_FINAL = re.compile(rf"({_FINAL_ID})\.(?:jpg|png)")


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


def with_sources(repo_root: Path | str, area: str | None, examples: list[dict[str, str]]) -> list[dict[str, str | None]]:
    """The labeled pictures of a rule, each with the place where the site serves it."""
    older = published(Path(repo_root), area)
    return [{"label": one["label"], "src": picture(repo_root, area, one["image_id"]) or older.get(one["image_id"])}
            for one in examples]


# A training set also holds development images of the published sets, under the names they have there.
_PUBLISHED = {area: f"data/images/{name}" for area, name in (
    (DEFAULT_POLICY_AREA, "genai-classification/manifests/combined_labels.portable.jsonl"),
    (MNIST_POLICY_AREA, "mnist-classification/manifests/combined_labels.jsonl"))}


def published(repo_root: Path, area: str) -> dict[str, str]:
    """Where the development images of the published set of a dataset are, by id."""
    return _published(Path(repo_root) / _PUBLISHED[area]) if area in _PUBLISHED else {}


def is_published(repo_root: Path, address: str) -> bool:
    """Whether a published set names this source file or the photo it is a thumbnail of. Both folders hold
    every photo a study was drawn from as well, so without this a final photo could be opened there
    under its old name."""
    folder = Path(repo_root) / "/".join(address.split("/")[:3]) / "manifests"
    return any(address in _named(path, path.stat().st_mtime_ns) for path in sorted(folder.glob("combined_labels*.jsonl")))


@lru_cache(maxsize=8)
def _named(manifest: Path, _changed_ns: int) -> frozenset[str]:
    with manifest.open(encoding="utf-8") as lines:
        files = {json.loads(line).get("repo_rel_path") for line in lines if line.strip()} - {None}
    return frozenset(files | {thumbnail_rel_path_for_source(file).as_posix() for file in files if "/source-datasets/" in file})


@lru_cache(maxsize=2)
def _published(manifest: Path) -> dict[str, str]:
    """Where the development images of a published set are. Its benchmark is left out."""
    if not manifest.is_file():
        return {}
    with manifest.open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines if line.strip()]
    return {row["sample_id"]: row["repo_rel_path"] for row in rows if row.get("split") == "dev_golden"}


def is_closed_pass(repo_root: Path, manifest: dict[str, Any]) -> bool:
    """A judge pass over final images. Its files name the label of every image, so they open together
    with the images. A reading that stopped halfway leaves them closed."""
    finals = {image for image in manifest.get("sample_ids") or [] if re.fullmatch(_FINAL_ID, str(image))}
    return not finals <= _read(repo_root, manifest.get("area")) if finals else False


def is_closed_run(repo_root: Path, run_dir: Path) -> bool:
    path = run_dir / "run_manifest.json"
    return path.is_file() and is_closed_pass(repo_root, _final_images(path, path.stat().st_mtime_ns))


@lru_cache(maxsize=4096)
def _final_images(manifest: Path, _changed_ns: int) -> dict[str, Any]:
    run = json.loads(manifest.read_text(encoding="utf-8"))
    return {"area": run.get("area"),
            "sample_ids": [image for image in run.get("sample_ids") or [] if re.fullmatch(_FINAL_ID, str(image))]}


def _read(repo_root: Path, area: str | None) -> set[str]:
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
