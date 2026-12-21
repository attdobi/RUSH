"""Offline graph drafter checks with synthetic votes and in-memory JPEGs."""
from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from pipeline import experiment as exp
from pipeline.drafter_evidence import validate_packet
from pipeline.providers import auth
from pipeline.providers.registry import get_chat_callable


def _sample(key, truth, labels, category):
    return {
        "image_id": key, "sme_truth": truth, "misalignment_type": category,
        "votes": [{"model_id": f"judge-{i}", "label": label}
                  for i, label in enumerate(labels)],
    }


def _attachment(row):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (int(row["sme_truth"]) * 20, 0, 0)).save(buffer, "JPEG")
    return {
        "image_id": row["image_id"], "sme_truth": row["sme_truth"],
        "mime_type": "image/jpeg", "b64": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


TRAIN_IDS = {"fit-wrong", "fit-split", "fit-right"}


def _packet(provider="openai", *, images=True, legacy=False, aligned=True):
    errors = [_sample("fit-wrong", "2", ["3", "3"], "consensus_wrong"),
              _sample("fit-split", "5", ["5", "5", "6"], "model_vs_sme")]
    if legacy:
        errors.append(_sample("fit-abstain", "4", ["abstain"], "model_vs_sme"))
    correct = [_sample("fit-right", "7", ["7", "7"], "all_agree")] if aligned else []
    if not legacy:
        errors = exp.drafting_records(errors, train_ids=TRAIN_IDS)
        correct = exp.drafting_records(correct, train_ids=TRAIN_IDS)
    messages = exp.build_drafter_messages(
        policy_markdown="Synthetic policy", base_version="v0.1", area="MNIST_Digits",
        anchors=errors, aligned_anchors=correct, max_changes=1, k=1, provider=provider,
        anchor_images=[_attachment(row) for row in errors] if images else None,
        aligned_images=[_attachment(row) for row in correct] if images else None,
    )
    if legacy and images:
        messages[1]["content"][2]["text"] = (
            "The MISALIGNED anchor images follow, in order — the panel got these WRONG."
        )
    return messages


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_graph_evidence_matches_provider_request(monkeypatch, provider):
    """Capture the real chat wrapper's request without creating a network client."""
    messages = _packet(provider)
    counts = validate_packet(messages, require_images=True, train_ids=TRAIN_IDS)
    assert counts == {
        "mode": "text_and_images", "misaligned": 2, "aligned": 1,
        "misaligned_images": 2, "aligned_images": 1,
        "all_wrong": 1, "split_votes": 1, "all_correct": 1, "no_vote": 0,
    }
    captured = []

    def create(**kwargs):
        captured.append(kwargs)
        if provider == "openai":
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="{}"), finish_reason="stop")], usage=None)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="{}")], usage=None)

    monkeypatch.setattr(auth, "get_secret", lambda *_: "fake")
    endpoint = SimpleNamespace(create=create)
    if provider == "openai":
        model = exp.DEFAULT_DRAFTER_MODEL
        client = SimpleNamespace(chat=SimpleNamespace(completions=endpoint))
        monkeypatch.setattr("openai.OpenAI", lambda **_: client)
    else:
        model = "anthropic/claude-opus-4-7"
        client = SimpleNamespace(messages=endpoint)
        monkeypatch.setattr("anthropic.Anthropic", lambda **_: client)
    assert get_chat_callable(model)(messages, model_id=model) == "{}"
    assert len(captured) == 1
    user = next(m for m in captured[0]["messages"] if m["role"] == "user")
    assert user == messages[1]
    image_type = "image_url" if provider == "openai" else "image"
    assert sum(p["type"] == image_type for p in user["content"]) == 3


def test_legacy_no_vote_and_retry_text_do_not_inflate_evidence():
    messages = _packet(legacy=True)
    messages.extend([{"role": "assistant", "content": "{}"},
                     {"role": "user", "content": "Try again."}])
    result = validate_packet(messages, require_images=True)
    assert result["misaligned"] == result["misaligned_images"] == 3
    assert result["no_vote"] == result["all_wrong"] == result["split_votes"] == 1


def test_explicit_text_only_and_zero_aligned():
    messages = _packet(images=False, aligned=False)
    result = validate_packet(messages, require_images=False, train_ids=TRAIN_IDS)
    assert result["mode"] == "text_only" and result["misaligned"] == 2
    assert result["aligned"] == result["aligned_images"] == result["misaligned_images"] == 0
    with pytest.raises(ValueError):
        validate_packet(messages, require_images=True)
    with pytest.raises(ValueError):
        validate_packet(_packet(), require_images=False)
    result = validate_packet(_packet(aligned=False), require_images=True)
    assert result["misaligned_images"] == 2 and result["aligned_images"] == 0


@pytest.mark.parametrize("images", [True, False])
def test_training_membership_required_when_supplied(images):
    with pytest.raises(ValueError) as exc:
        validate_packet(_packet(images=images), require_images=images,
                        train_ids=TRAIN_IDS - {"fit-right"})
    assert "fit-right" not in str(exc.value)


def test_abstentions_and_removed_judges_never_become_new_examples():
    records = [
        _sample("fit-wrong", "2", ["abstain"], "model_vs_sme"),
        _sample("fit-split", "5", [], "consensus_wrong"),
        _sample("fit-right", "7", ["7", "abstain"], "model_vs_sme"),
        _sample("outside", "4", ["2"], "consensus_wrong"),
    ]
    selected = exp.drafting_records(records, train_ids=TRAIN_IDS)
    assert [row["image_id"] for row in selected] == ["fit-right"]
    assert selected[0]["misalignment_type"] == "all_agree"
    assert selected[0]["decision_counts"] == {"right": 1, "wrong": 0}


@pytest.mark.parametrize("defect", [
    "missing", "extra", "group", "reordered", "caption_truth", "missing_id",
    "duplicate_id", "wrong_votes", "bad_json", "empty", "wrong_order",
])
def test_reject_inconsistent_packet_before_dispatch(defect):
    messages = _packet()
    parts = messages[1]["content"]
    # Stable text, volatile text, two caption/image pairs and one aligned pair.
    if defect == "missing":
        parts.pop()
    elif defect == "extra":
        parts.append(parts[-1])
    elif defect == "group":
        parts[2] = parts[-3]
    elif defect == "reordered":
        parts[3:7] = parts[5:7] + parts[3:5]
    elif defect == "caption_truth":
        parts[-2]["text"] = parts[-2]["text"].replace("truth: 7", "truth: 8")
    elif defect == "bad_json":
        parts[1]["text"] = "secret-malformed-json"
    elif defect == "empty":
        messages = []
    elif defect == "wrong_order":
        parts[0], parts[1] = parts[1], parts[0]
    else:
        packet = json.loads(parts[1]["text"])
        sample = packet["aligned_samples"][0]
        if defect == "missing_id":
            del sample["image_id"]
        elif defect == "duplicate_id":
            sample["image_id"] = "fit-wrong"
        else:
            sample["votes"][0]["label"] = "2"
        parts[1]["text"] = json.dumps(packet)
    with pytest.raises(ValueError) as exc:
        validate_packet(messages, require_images=True)
    assert all(token not in str(exc.value) for token in (*TRAIN_IDS, "secret-malformed-json"))


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("payload", ["", "secret-invalid-data!", "bm90YW5pbWFnZQ=="])
def test_invalid_attachment_never_appears_in_error(provider, payload):
    messages = _packet(provider)
    image = messages[1]["content"][-1]
    if provider == "openai":
        image["image_url"]["url"] = "data:image/jpeg;base64," + payload
    else:
        image["source"]["data"] = payload
    with pytest.raises(ValueError) as exc:
        validate_packet(messages, require_images=True)
    assert not payload or payload not in str(exc.value)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_reject_declared_mime_mismatch(provider):
    messages = _packet(provider)
    image = messages[1]["content"][-1]
    if provider == "openai":
        ref = image["image_url"]
        ref["url"] = ref["url"].replace("image/jpeg", "image/png")
    else:
        image["source"]["media_type"] = "image/png"
    with pytest.raises(ValueError):
        validate_packet(messages, require_images=True)
