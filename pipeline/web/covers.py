"""Photos that the site shows only blurred, such as nudity in a training set.

The judges read them as they are, and their answers stay on record. Which photos these are is private:
``data/covered-images.json`` on the host names the photos by id, and Git ignores that file. A photo whose id
is not enough to find it stands under ``files``, by its path. The cover is put on where a file leaves the
server, so it holds for every page and for the address of the file itself.
"""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path

from pipeline.thumbnails import thumbnail_rel_path_for_source

from . import study_images
from .demo_area import DEFAULT_POLICY_AREA

LIST = "data/covered-images.json"


def is_covered(repo_root: Path, path: Path) -> bool:
    """Whether this file, or the photo it is a thumbnail of, is on the list."""
    listed = repo_root / LIST
    return listed.is_file() and _spelled(path) in _files(repo_root, listed.stat().st_mtime_ns)


def _spelled(path: Path) -> str:
    """One spelling for all that the file system of the host may take as the same name."""
    return str(path.resolve()).casefold()


@lru_cache(maxsize=2)
def _files(repo_root: Path, _changed_ns: int) -> frozenset[str]:
    listed = json.loads((repo_root / LIST).read_text(encoding="utf-8"))
    ids = listed["covered"]
    older = study_images.published(repo_root, DEFAULT_POLICY_AREA)
    sources = [Path(at) for at in (*(older[image] for image in ids if image in older), *listed.get("files", []))]
    named = [f"{folder}/{image}.{kind}" for folder, area in study_images.FOLDERS.items() if area == DEFAULT_POLICY_AREA
             for image in ids for kind in ("jpg", "png")]
    return frozenset(_spelled(repo_root / at) for at in (*named, *sources, *map(thumbnail_rel_path_for_source, sources)))


@lru_cache(maxsize=256)
def blurred(path: Path, _changed_ns: int) -> bytes:
    """A JPEG of the same shape that keeps a few patches of color, under a crossed eye."""
    from PIL import Image, ImageDraw

    with Image.open(path) as photo:
        width, height = photo.size
        patches = photo.convert("RGB").resize((6, 6), Image.Resampling.BOX)
    scale = 320 / max(width, height)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    out = Image.blend(patches.resize(size, Image.Resampling.BICUBIC), Image.new("RGB", size, (24, 22, 40)), 0.35)
    draw, (x, y), eye, line = ImageDraw.Draw(out), (size[0] / 2, size[1] / 2), min(size) * 0.26, max(2, round(min(size) * 0.045))
    white = (245, 243, 255)
    # Two arcs that meet at the corners of the eye.
    for lift, start, end in ((0.75, 217, 323), (-0.75, 37, 143)):
        draw.arc((x - eye * 1.25, y + eye * lift - eye * 1.25, x + eye * 1.25, y + eye * lift + eye * 1.25), start, end, white, line)
    draw.ellipse((x - eye * 0.3, y - eye * 0.3, x + eye * 0.3, y + eye * 0.3), outline=white, width=line)
    draw.line((x - eye * 0.8, y + eye * 0.8, x + eye * 0.8, y - eye * 0.8), white, line)
    raw = BytesIO()
    out.save(raw, "JPEG", quality=85)
    return raw.getvalue()
