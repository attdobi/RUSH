"""Validate the graph writer's final request before any paid transport."""
from __future__ import annotations

import base64
import io
import json
from collections.abc import Iterable
from typing import Any

from PIL import Image


def _verify_image(part: dict[str, Any]) -> None:
    """Check the complete prepared image, without saving any of its bytes."""
    try:
        if part.get("type") == "image_url":
            prefix, data = part["image_url"]["url"].split(",", 1)
            if not prefix.startswith("data:image/") or not prefix.endswith(";base64"):
                raise ValueError
            mime = prefix[5:-7]
        elif part.get("type") == "image" and part["source"]["type"] == "base64":
            data = part["source"]["data"]
            mime = part["source"]["media_type"]
        else:
            raise ValueError
        with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as image:
            if Image.MIME.get(image.format) != mime:
                raise ValueError
            image.load()
    except Exception:
        raise ValueError("Invalid or unreadable drafter image attachment") from None


def validate_packet(messages: list[dict[str, Any]], *, require_images: bool,
                    train_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """Validate original user content, including on a later retry of that request.

    Return only counts. A valid request is evidence of assembly, not proof
    that a remote model paid attention to every example.
    """
    content = next((m.get("content") for m in messages if m.get("role") == "user"), None)
    parts = content if isinstance(content, list) else []
    try:
        if isinstance(content, str):
            packet = json.loads(content)
        else:
            if parts[0]["type"] != "text" or parts[1]["type"] != "text":
                raise ValueError
            stable = json.loads(parts[0]["text"])
            if not isinstance(stable, dict) or not stable.get("policy_markdown"):
                raise ValueError
            packet = json.loads(parts[1]["text"])
        groups = [(key, packet[key + "_samples"]) for key in ("misaligned", "aligned")]
        if any(not isinstance(rows, list) for _, rows in groups) or not groups[0][1]:
            raise ValueError
    except (TypeError, ValueError, KeyError, IndexError):
        raise ValueError("Missing drafter training example text") from None
    allowed = None if train_ids is None else set(train_ids)
    seen: set[str] = set()
    out = {"mode": "text_and_images" if require_images else "text_only",
           "split_votes": 0, "all_wrong": 0, "all_correct": 0, "no_vote": 0}
    pos = 2
    if bool(parts) != require_images:
        raise ValueError("Drafter image attachments do not match the requested input mode")
    for key, rows in groups:
        out[key] = len(rows)
        out[key + "_images"] = 0
        if require_images and rows:
            if (pos >= len(parts) or parts[pos].get("type") != "text"
                    or not parts[pos].get("text", "").startswith(f"The {key.upper()} anchor images follow")):
                raise ValueError("Missing or misplaced drafter image group")
            pos += 1
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Malformed training example")
            item, truth = row.get("image_id"), row.get("sme_truth")
            if not item or not truth or item in seen or (allowed is not None and item not in allowed):
                raise ValueError("Duplicate, unlabelled or non-training drafter example")
            seen.add(item)
            labels = [v["label"] for v in row.get("votes") or []
                      if v.get("label") not in (None, "", "abstain")]
            right = labels.count(truth)
            kind = ("no_vote" if not labels else "all_wrong" if not right else
                    "all_correct" if right == len(labels) else "split_votes")
            if kind != "no_vote" and (kind == "all_correct") != (key == "aligned"):
                raise ValueError("Drafter votes in wrong example group")
            out[kind] += 1
            if not require_images:
                continue
            expected = f"anchor {item} — SME truth: {truth}"
            if (pos + 1 >= len(parts) or parts[pos].get("type") != "text"
                    or parts[pos].get("text") != expected):
                raise ValueError("Drafter image order or label does not match training text")
            _verify_image(parts[pos + 1])
            out[key + "_images"] += 1
            pos += 2
    if parts and pos != len(parts):
        raise ValueError("Unexpected extra drafter attachment")
    return out
