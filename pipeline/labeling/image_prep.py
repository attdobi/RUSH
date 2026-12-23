"""Shared image downsampler for every LLM provider client.

Every provider client (OpenAI, Anthropic, Gemini) MUST route image bytes
through :func:`prepare_image` before building a request payload. This is the
single chokepoint for:

* deterministic resizing (longest edge ≤ 1024 px, LANCZOS, aspect-preserved);
* enlarging MNIST digits, which are too small for some models as they are (``DIGIT_SENT_PX``);
* deterministic re-encoding to JPEG (quality ~85, RGB, no EXIF);
* a content-addressable sha256 of the bytes that actually go on the wire;
* persistable metadata that X2 can drop into every label record so we can
  prove which exact pixels each model saw.

Token-cost guidance (informational, do not gate on these):

* OpenAI vision (``detail: "high"``) at 1024² ≈ 765 tokens per image.
* Anthropic Claude vision at 768² ≈ 600 tokens per image.
* Google Gemini multimodal at 768² ≈ 1032 tokens per image.

We standardize on a longest-edge cap of 1024 px to keep the same bytes/hash
across providers; per-provider sub-resizing is intentionally NOT done here.
If a provider needs a tighter cap later, add a parameter — do not introduce a
second helper. One downsampler, one hash, one truth.
"""

from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Final

from PIL import Image
from PIL.Image import Resampling

# Public constants. Tuned per the bulk-labeling-v1 plan; bump deliberately and
# bump prompt_version + label-vote records together if these change.
MAX_LONGEST_EDGE_PX: Final[int] = 1024
JPEG_QUALITY: Final[int] = 85
OUTPUT_MIME_TYPE: Final[str] = "image/jpeg"
OUTPUT_FORMAT: Final[str] = "JPEG"
# An MNIST digit is 28 x 28 pixels, and some models see that as one single block. Every model gets
# digits ten times as wide and high. The project owner set this once for all our MNIST work, after
# the checks in docs/image-size.md. No other picture is enlarged.
DIGIT_PX: Final[int] = 28
DIGIT_SENT_PX: Final[int] = 280


@dataclass(frozen=True)
class PreparedImage:
    """A downsampled image ready to ship to an LLM provider.

    Attributes:
        bytes_: The downsampled JPEG payload that providers must send. This
            is also the byte string that ``sha256`` is computed over.
        sha256: Hex sha256 of ``bytes_``. This is the canonical image
            identifier used in label records (X2 persists it per vote).
        width: Pixel width of the downsampled image.
        height: Pixel height of the downsampled image.
        byte_size: ``len(bytes_)`` — convenience for callers/loggers.
        mime_type: Always ``image/jpeg`` (we standardize on JPEG).
        source_path: Original on-disk path if the input came from a file;
            ``None`` when prepared from an in-memory blob.
    """

    bytes_: bytes
    sha256: str
    width: int
    height: int
    byte_size: int
    mime_type: str
    source_path: str | None

    # Convenience helpers --------------------------------------------------

    def to_base64(self) -> str:
        """Base64-encode the downsampled bytes (no data: URL prefix)."""
        return base64.b64encode(self.bytes_).decode("ascii")

    def to_data_url(self) -> str:
        """``data:image/jpeg;base64,...`` URL form for OpenAI image_url blocks."""
        return f"data:{self.mime_type};base64,{self.to_base64()}"

    def metadata(self) -> dict[str, object]:
        """Persistable metadata block (no image bytes)."""
        meta = asdict(self)
        meta.pop("bytes_", None)
        return meta


def prepare_image(image_path: str | Path) -> PreparedImage:
    """Load ``image_path`` and return a :class:`PreparedImage`.

    Reads the file, downsamples with LANCZOS so the longest edge is
    ≤ ``MAX_LONGEST_EDGE_PX``, re-encodes as JPEG (quality
    ``JPEG_QUALITY``), hashes the result, and returns metadata + bytes.

    Args:
        image_path: Absolute or workspace-relative path to a readable image.

    Returns:
        A :class:`PreparedImage` carrying the downsampled bytes and metadata.

    Raises:
        FileNotFoundError: If ``image_path`` does not exist.
        OSError: If PIL cannot decode the file.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    with path.open("rb") as fh:
        raw = fh.read()
    return prepare_image_bytes(raw, source_path=str(path))


def prepare_image_bytes(
    raw_bytes: bytes,
    *,
    source_path: str | None = None,
    max_size: tuple[int, int] = (MAX_LONGEST_EDGE_PX, MAX_LONGEST_EDGE_PX),
    jpeg_quality: int = JPEG_QUALITY,
    digits_as_they_are: bool = False,
) -> PreparedImage:
    """Same as :func:`prepare_image` but takes an in-memory blob.

    Useful for tests and for any future code path that already has bytes in
    hand (e.g. fetched from object storage). ``source_path`` is metadata
    only — never read from. ``digits_as_they_are`` is for checking the records
    of runs from before 23 December 2026, which sent digits at 28 pixels.
    """
    if not raw_bytes:
        raise ValueError("raw_bytes is empty")

    with Image.open(io.BytesIO(raw_bytes)) as img:
        # Convert to RGB so JPEG encoding is well-defined for PNG/RGBA inputs.
        # PIL's ``thumbnail`` mutates in-place and preserves aspect ratio.
        img = img.convert("RGB")
        if img.size == (DIGIT_PX, DIGIT_PX) and not digits_as_they_are:
            img = img.resize((DIGIT_SENT_PX, DIGIT_SENT_PX), Resampling.LANCZOS)
        img.thumbnail(max_size, resample=Resampling.LANCZOS)
        out = io.BytesIO()
        img.save(out, format=OUTPUT_FORMAT, quality=jpeg_quality, optimize=True)
        downsampled = out.getvalue()
        width, height = img.size

    sha = hashlib.sha256(downsampled).hexdigest()
    return PreparedImage(
        bytes_=downsampled,
        sha256=sha,
        width=width,
        height=height,
        byte_size=len(downsampled),
        mime_type=OUTPUT_MIME_TYPE,
        source_path=source_path,
    )


def prepare_image_for_labeling(
    image_path: str | Path,
    *,
    max_size: tuple[int, int] = (MAX_LONGEST_EDGE_PX, MAX_LONGEST_EDGE_PX),
    jpeg_quality: int = JPEG_QUALITY,
    digits_as_they_are: bool = False,
) -> PreparedImage:
    """Canonical entry point for provider clients.

    Thin wrapper that exposes the size and ``jpeg_quality`` knobs for
    parity with the spec in ``docs/EXECUTION-PLAN-bulk-labeling-v1.md``
    (Pista correction). Provider clients (OpenAI, Anthropic, Gemini) MUST
    call this function — never read or encode original image bytes
    themselves.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    with path.open("rb") as fh:
        raw = fh.read()
    return prepare_image_bytes(
        raw,
        source_path=str(path),
        max_size=max_size,
        jpeg_quality=jpeg_quality,
        digits_as_they_are=digits_as_they_are,
    )


# An example picture goes out with thousands of requests, so it is made ready only once.
prepare_example = lru_cache(maxsize=512)(prepare_image_for_labeling)


__all__ = [
    "DIGIT_PX",
    "DIGIT_SENT_PX",
    "MAX_LONGEST_EDGE_PX",
    "JPEG_QUALITY",
    "OUTPUT_MIME_TYPE",
    "OUTPUT_FORMAT",
    "PreparedImage",
    "prepare_example",
    "prepare_image",
    "prepare_image_bytes",
    "prepare_image_for_labeling",
]
