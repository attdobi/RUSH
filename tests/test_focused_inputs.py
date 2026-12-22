"""Offline checks for fixed and scaled GenAI drafter images."""
import base64
from copy import deepcopy
import io
import json
from unittest.mock import Mock

import pytest
from PIL import Image

from pipeline import experiment as exp
from pipeline.drafter_evidence import guard_drafter_retries, select_focused_images, validate_packet
from pipeline.policy_diff import call_and_parse_with_reask
from scripts import run_experiment as worker

YES, NO = "gen_ai", "not_gen_ai"


def _row(item, truth, labels):
    return {
        "image_id": item, "sme_truth": truth,
        "votes": [{"model_id": f"judge-{i}", "label": label, "image_id": item,
                   "justification": f"explanation {item}-{i}"} for i, label in enumerate(labels)],
    }


HARD = [_row("a", YES, [YES, YES, NO]), _row("b", NO, [NO, YES, YES]),
        _row("c", YES, [YES, NO, "abstain"]), _row("d", YES, [NO, NO, NO])]
ALIGNED = [_row("e", NO, [NO] * 3), _row("f", NO, [NO] * 3), _row("g", YES, [YES] * 3)]
TRAIN = {r["image_id"] for r in HARD + ALIGNED}


def _select(hard=HARD, controls=ALIGNED, extra=(), *, train_ids=TRAIN, selection="focused"):
    votes = [v for r in hard + controls for v in r["votes"]]
    return select_focused_images(hard, controls, train_ids=train_ids, train_votes=votes + list(extra),
                                 selection=selection)


def _image(row):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (ord(row["image_id"][-1]), 0, 0)).save(buffer, "PNG")
    return dict(image_id=row["image_id"], sme_truth=row["sme_truth"], mime_type="image/png",
                b64=base64.b64encode(buffer.getvalue()).decode("ascii"))


def _messages(provider="openai", hard=HARD, controls=ALIGNED, **options):
    focus = _select(hard, controls, **options)
    messages = exp.build_drafter_messages(
        policy_markdown="Synthetic policy", area="Generative_AI", base_version="v0.1", k=1,
        max_changes=1, provider=provider, anchors=hard, aligned_anchors=controls,
        anchor_images=[_image(hard[i]) for i in focus.misaligned_image_positions],
        aligned_images=[_image(controls[i]) for i in focus.aligned_image_positions],
    )
    return messages, focus


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_focused_packet_keeps_every_written_vote_and_selects_in_text_order(provider):
    messages, focus = _messages(provider)
    counts = validate_packet(messages, require_images=True, train_ids=TRAIN, focus=focus)
    assert counts == {
        "mode": "text_and_images", "selection": "focused", "majority_error_images": 2,
        "misaligned": 4, "misaligned_images": 2, "misaligned_image_positions": [1, 3],
        "aligned": 3, "aligned_images": 2, "aligned_image_positions": [0, 2],
        "split_votes": 3, "all_wrong": 1, "all_correct": 3, "no_vote": 0,
    }
    packet = json.loads(messages[1]["content"][1]["text"])
    rows = packet["misaligned_samples"] + packet["aligned_samples"]
    assert [[v["justification"] for v in r["votes"]] for r in rows] == [
        [v["justification"] for v in r["votes"]] for r in HARD + ALIGNED]
    with pytest.raises(ValueError):  # historical all-images check remains strict
        validate_packet(messages, require_images=True, train_ids=TRAIN)


def test_full_panel_mistakes_before_splits_and_small_batches():
    # The written votes may omit a deweighted judge. Restore that judge for
    # ranking only, making c's tied vote a majority error ahead of a.
    extra = [{"model_id": "judge-3", "image_id": "c", "label": NO}]
    focus = _select(HARD[:3], ALIGNED[:2], extra)
    assert focus.misaligned_image_positions == (1, 2)
    assert focus.majority_error_images == 2
    assert focus.aligned_image_positions == (0, 1)
    focus = _select(HARD[:3], ALIGNED[:1])
    assert focus.misaligned_image_positions == (0, 1)
    assert focus.majority_error_images == 1
    assert focus.aligned_image_positions == (0,)
    messages, focus = _messages(hard=HARD[:1], controls=[])
    counts = validate_packet(messages, require_images=True, train_ids=TRAIN, focus=focus)
    assert counts["misaligned_images"] == 1 and counts["aligned_images"] == 0


@pytest.mark.parametrize("size,cap", [
    (12, 4), (20, 4), (24, 4), (25, 5), (29, 5), (30, 6), (34, 6),
    (35, 7), (39, 7), (40, 8), (200, 8),
])
def test_scaled_uses_actual_unique_training_ids_and_reserves_both_contrasts(size, cap):
    hard = HARD + [_row(f"extra-{i}", YES, [YES, YES, NO]) for i in range(3)]
    # Put a third majority error last. It should outrank every disagreement
    # once the batch is large enough for a third difficult attachment.
    hard.append(_row("late", YES, [NO, NO, NO]))
    ids = [r["image_id"] for r in hard + ALIGNED]
    ids += [f"unused-{i}" for i in range(size - len(ids))]
    ids += ids[:10]
    messages, focus = _messages(hard=hard, train_ids=ids, selection="scaled")
    counts = validate_packet(messages, require_images=True, train_ids=ids, focus=focus)
    assert counts["selection"] == "scaled"
    assert counts["train_count"] == size and counts["image_cap"] == cap
    assert counts["misaligned"] == len(hard) and counts["aligned"] == len(ALIGNED)
    assert counts["misaligned_images"] == cap - 2
    assert counts["majority_error_images"] == min(cap - 2, 3)
    assert counts["aligned_image_positions"] == [0, 2]
    expected = sorted([1, 3, 7, 0, 2, 4][:cap - 2])
    assert counts["misaligned_image_positions"] == expected
    fixed = _select(hard=hard, train_ids=ids)
    assert fixed.misaligned_image_positions == (1, 3)
    with pytest.raises(ValueError, match="Training batch size changed"):
        validate_packet(messages, require_images=True, train_ids=ids + ["new"], focus=focus)


def test_scaled_keeps_unavailable_slots_empty():
    ids = list(TRAIN) + [f"unused-{i}" for i in range(33)]
    messages, focus = _messages(hard=HARD[:1], controls=ALIGNED[:1], train_ids=ids, selection="scaled")
    counts = validate_packet(messages, require_images=True, train_ids=ids, focus=focus)
    assert counts["image_cap"] == 8 and counts["aligned_images"] == counts["misaligned_images"] == 1


def test_refuse_nontraining_votes_or_rows_and_duplicates():
    with pytest.raises(ValueError):
        _select(extra=[{"image_id": "held-out"}])
    with pytest.raises(ValueError):
        _select(hard=HARD + [_row("held-out", YES, [NO])])
    with pytest.raises(ValueError):
        _select(controls=ALIGNED + HARD[:1])
    with pytest.raises(ValueError):
        _select(hard=[_row("a", YES, ["abstain"])])


@pytest.mark.parametrize("damage", ["reorder", "extra", "missing", "missing_text", "missing_votes"])
def test_reject_bad_focused_packet(damage):
    messages, focus = _messages()
    parts = messages[1]["content"]
    if damage == "reorder":
        parts[3:7] = parts[5:7] + parts[3:5]
    elif damage == "extra":
        parts.extend(parts[-2:])
    elif damage == "missing":
        del parts[-2:]
    else:
        written = json.loads(parts[1]["text"])
        if damage == "missing_text":
            del written["misaligned_samples"][0]
        else:
            del written["misaligned_samples"][0]["votes"]
        parts[1]["text"] = json.dumps(written)
    with pytest.raises(ValueError):
        validate_packet(messages, require_images=True, train_ids=TRAIN, focus=focus)


def test_reasks_allow_feedback_but_reject_swapped_pixels_and_new_attachments():
    messages, focus = _messages()
    validate_packet(messages, require_images=True, train_ids=TRAIN, focus=focus)
    seen = []

    def fake(turns, **kwargs):
        seen.append(deepcopy(turns))
        return "bad" if len(seen) == 1 else "{}"

    checked = guard_drafter_retries(fake, messages)
    call_and_parse_with_reask(checked, messages, model_id="fake", reasoning_effort="low",
                              parse=json.loads, retries=0)
    assert len(seen) == 2 and seen[1][:2] == seen[0] == messages
    with pytest.raises(ValueError):
        checked(messages + [messages[1]])
    parts = messages[1]["content"]
    parts[4], parts[6] = parts[6], parts[4]
    with pytest.raises(ValueError):
        checked(messages)
    assert len(seen) == 2


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_redraft_may_add_pictures_of_training_images_only(provider):
    messages, _ = _messages(provider)
    calls = []

    def ask(rows, images=None, **written):
        told = {"broken_samples": rows, **written}
        parts = [{"type": "text", "text": json.dumps(told)}]
        exp.append_image_parts(parts, [_image(r) for r in (rows if images is None else images)],
                               provider=provider, lead=exp.BROKEN_LEAD)
        checked = guard_drafter_retries(lambda turns, **_: calls.append(turns), messages, train_ids=TRAIN)
        checked(messages + [{"role": "user", "content": parts}])

    broken = ALIGNED[:2]
    ask(broken)
    assert len(calls) == 1
    outside = _row("h", YES, [NO])
    for rows, images in (([outside], None), (broken, broken[:1]), (broken, broken[::-1]), ([], [outside])):
        with pytest.raises(ValueError, match="changed after packet validation"):
            ask(rows, images)
    assert len(calls) == 1


@pytest.mark.parametrize("selection", ["focused", "scaled"])
def test_cli_preserves_historical_default_and_rejects_incompatible_modes(capsys, monkeypatch, selection):
    monkeypatch.setattr(worker, "signal", Mock())
    for key in ("_COMPRESSED_MODELS_ARG", "_BATCH_SIZE_FOR_ARG", "_ANTHROPIC_PROMPT_CACHE", "_LABEL_CACHE_ARG"):
        monkeypatch.setattr(worker, key, getattr(worker, key))
    args = ["--models", "first,second", "--policy-version", "v0.1"]
    assert worker.parse_args(args).drafter_images == "all"
    for area, context in [("Generative_AI", "text_only"), ("MNIST_Digits", "text_and_images")]:
        assert worker.main(args + ["--drafter-images", selection, "--area", area,
                                   "--drafter-context", context]) == 2
        assert f"--drafter-images {selection} requires" in capsys.readouterr().err
