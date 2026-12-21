"""Construct matched writer inputs from a local KG run. No calls or writes."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from pipeline.drafter_evidence import validate_packet
from scripts.run_experiment import _load_anchor_images


def paired_inputs(messages, cycle, *, root: Path, fit_ids: set[str], protected_ids: set[str]):
    """Keep all training text, including vote explanations and historical feedback.

    Recreate the standard text-only single JSON object and the visual variant
    with its two JSON blocks plus labelled full-frame images. Only use the
    saved messages from before any draft or retry appended to the conversation.
    """
    if [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Expected the original two-message drafter exchange")
    training = set(cycle["train_ids"])
    if not training <= fit_ids or training & protected_ids:
        raise ValueError("Unexpected training role")
    visual = deepcopy(messages)
    parts = visual[1]["content"]
    if not isinstance(parts, list) or len(parts) < 3:
        raise ValueError("Expected archived visual inputs")
    stable, changing = (json.loads(part["text"]) for part in parts[:2])
    if stable.keys() & changing.keys():
        raise ValueError("Duplicate prompt keys")
    text = [deepcopy(messages[0]), {"role": "user", "content": json.dumps({**stable, **changing}, indent=2)}]
    serialized = json.dumps(messages)
    if any(item in serialized for item in protected_ids):
        raise ValueError("Found a validation or protected example in writer inputs")
    validate_packet(text, require_images=False, train_ids=training)
    selected = cycle["anchors"] + cycle["aligned_anchors"]
    positions = [i for i, part in enumerate(parts) if part["type"] == "image_url"]
    if len(positions) != len(selected):
        raise ValueError("Attachment count differs from selected anchors")
    for i, a in zip(positions, selected, strict=True):
        if (parts[i]["image_url"]["url"] != "<image-bytes-omitted>"
                or parts[i-1].get("text") != f"anchor {a['image_id']} — SME truth: {a['sme_truth']}"):
            raise ValueError("Missing or mismatched attachment marker")
    images = _load_anchor_images(selected, train_ids=cycle["train_ids"], root=root)
    for i, image in zip(positions, images, strict=True):
        parts[i]["image_url"]["url"] = f"data:{image['mime_type']};base64,{image['b64']}"
    validate_packet(visual, require_images=True, train_ids=training)
    return {"text": text, "visual": visual}
