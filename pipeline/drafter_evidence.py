"""Validate the graph writer's final request before any paid transport."""
from __future__ import annotations

import base64
import io
import json
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class FocusedSelection:
    """Written training order and the zero-based rows that require attachments."""
    misaligned_ids: tuple[str, ...]
    aligned_ids: tuple[str, ...]
    misaligned_image_positions: tuple[int, ...]
    aligned_image_positions: tuple[int, ...]
    majority_error_images: int
    selection: str
    train_count: int


def _image_cap(selection: str, train_count: int) -> int:
    """Count each complete group of five additional training images once."""
    if selection == "focused":
        return 4
    if selection == "scaled":
        return 4 + min(4, max(0, train_count - 20) // 5)
    raise ValueError("Expected focused or scaled drafter images")


def select_focused_images(anchors: list[dict], aligned: list[dict], *,
                          train_ids: Iterable[str], train_votes: list[dict],
                          selection: str = "focused") -> FocusedSelection:
    """Reserve two slots for correct contrasts. Scale only the difficult examples."""
    from pipeline import experiment as exp
    from pipeline.scoring.tasks import GENAI_BINARY

    allowed = set(train_ids)
    difficult_limit = _image_cap(selection, len(allowed)) - 2
    hard_ids = tuple(r["image_id"] for r in anchors)
    control_ids = tuple(r["image_id"] for r in aligned)
    truth = {r["image_id"]: r["sme_truth"] for r in anchors + aligned}
    decided = [v for v in train_votes if v.get("label") in GENAI_BINARY.classes]
    if (not hard_ids or len(truth) != len(hard_ids) + len(control_ids)
            or not truth.keys() <= allowed or not set(truth.values()) <= set(GENAI_BINARY.classes)
            or not truth.keys() <= {v.get("image_id") for v in decided}
            or any(v.get("image_id") not in allowed for v in train_votes)):
        raise ValueError("Invalid or non-training GenAI evidence for focused images")
    # Rank using unfiltered training votes, even if a judge was deweighted
    # for drafting. Ties and abstentions do not count as majority errors.
    panel = exp.system_decisions(decided, truth, task=GENAI_BINARY)
    wrong = {item for item, prediction in panel.items() if truth[item] != prediction}
    ranked = sorted(range(len(hard_ids)), key=lambda i: hard_ids[i] not in wrong)
    hard = tuple(sorted(ranked[:difficult_limit]))  # preserve text order in the final request

    # First correct contrast of each class, falling back to the second
    # correct contrast of the same class if only one is represented.
    correct = [i for i, item in enumerate(control_ids) if panel.get(item) == truth[item]]
    first: dict[str, int] = {}
    for i in correct:
        first.setdefault(truth[control_ids[i]], i)
    controls = tuple(first.values()) if len(first) == 2 else tuple(correct[:2])
    return FocusedSelection(hard_ids, control_ids, hard, controls,
                            sum(hard_ids[i] in wrong for i in hard), selection, len(allowed))


def guard_drafter_retries(chat: Callable, messages: list[dict],
                          *, train_ids: Iterable[str] = ()) -> Callable:
    """Keep the validated request intact on every attempt.

    Later turns may add text, and the training images that a draft broke.
    """
    original, allowed = deepcopy(messages), set(train_ids)

    def checked(messages, **kwargs):
        if messages[:len(original)] != original:
            raise ValueError("Drafter evidence changed after packet validation")
        for message in messages[len(original):]:
            if not isinstance(message.get("content"), str):
                _verify_broken(message.get("content"), allowed)
        return chat(messages, **kwargs)

    return checked


def _verify_broken(parts: Any, allowed: set[str]) -> None:
    """A redraft request with pictures: each one matches a listed training image."""
    try:
        rows = json.loads(parts[0]["text"])["broken_samples"]
        pairs = list(zip(parts[2::2], parts[3::2], strict=True))
        if parts[1]["type"] != "text" or not rows or len(pairs) != len(rows):
            raise ValueError
        for row, (text, image) in zip(rows, pairs):
            if (row["image_id"] not in allowed
                    or text != {"type": "text",
                                "text": f"anchor {row['image_id']} — SME truth: {row['sme_truth']}"}):
                raise ValueError
            _verify_image(image)
    except (TypeError, ValueError, KeyError, IndexError):
        raise ValueError("Drafter evidence changed after packet validation") from None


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
                    train_ids: Iterable[str] | None = None,
                    focus: FocusedSelection | None = None) -> dict[str, Any]:
    """Validate original user content, including on a later retry of that request.

    Return counts and selection positions only. Assembly does not prove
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
    out: dict[str, Any] = {
        "mode": "text_and_images" if require_images else "text_only",
        "split_votes": 0, "all_wrong": 0, "all_correct": 0, "no_vote": 0,
    }
    pos = 2
    if bool(parts) != require_images or (focus is not None and not require_images):
        raise ValueError("Drafter image attachments do not match the requested input mode")
    if focus is not None:
        cap = _image_cap(focus.selection, focus.train_count)
        out.update(selection=focus.selection, majority_error_images=focus.majority_error_images)
        if focus.selection == "scaled":
            if allowed is not None and len(allowed) != focus.train_count:
                raise ValueError("Training batch size changed after scaled image selection")
            out.update(train_count=focus.train_count, image_cap=cap)
    for key, rows in groups:
        out[key] = len(rows)
        out[key + "_images"] = 0
        positions = range(len(rows))
        if focus is not None:
            expected_ids = getattr(focus, key + "_ids")
            positions = getattr(focus, key + "_image_positions")
            limit = cap - 2 if key == "misaligned" else 2
            if (tuple(r.get("image_id") for r in rows if isinstance(r, dict)) != expected_ids
                    or len(positions) > limit or (key == "misaligned" and not positions)
                    or tuple(sorted(set(positions))) != positions
                    or any(i not in range(len(rows)) for i in positions)):
                raise ValueError("Drafter text or positions do not match the focused selection")
            out[key + "_image_positions"] = list(positions)
        if require_images and positions:
            if (pos >= len(parts) or parts[pos].get("type") != "text"
                    or not parts[pos].get("text", "").startswith(f"The {key.upper()} anchor images follow")):
                raise ValueError("Missing or misplaced drafter image group")
            pos += 1
        for i, row in enumerate(rows):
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
            if focus is not None and kind == "no_vote":
                raise ValueError("Missing votes for a focused drafter example")
            if kind != "no_vote" and (kind == "all_correct") != (key == "aligned"):
                raise ValueError("Drafter votes in wrong example group")
            out[kind] += 1
            if not require_images or i not in positions:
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
