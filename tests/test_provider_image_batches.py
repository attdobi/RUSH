"""Offline wire-format and billing checks for multi-image policy judges.

The registry and provider adapters are real. Every SDK endpoint is an
injected mock. Synthetic source IDs deliberately contain class hints.
"""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from pipeline.labeling.image_prep import prepare_image
from pipeline.providers.base import LabelRequest
from pipeline.providers.ontology import GENAI_ONTOLOGY, MNIST_ONTOLOGY
from pipeline.providers.pricing import compute_call_cost
from pipeline.providers.registry import build_client

LUNA = "openai/gpt-6-luna-low"
FLASH = "google/gemini-3.1-flash-lite"
HAIKU = "anthropic/claude-haiku-5-5-low"

# Odd totals expose lost remainders when cost/usage is allocated to images.
INPUTS, OUTPUTS, READS, WRITES, THOUGHTS = 19_937, 2_013, 4_097, 703, 307


@pytest.fixture(params=[LUNA, FLASH, HAIKU], ids=["luna", "flash", "haiku"])
def model(request):
    return request.param


def _requests(tmp_path, model, count, ontology=GENAI_ONTOLOGY):
    requests = []
    for i in range(count):
        path = tmp_path / f"private-source-{i}.png"
        # The first frame needs downsampling. All are rectangular, with unique pixels.
        size = (1280, 640) if i == 0 else (28, 42)
        Image.new("RGB", size, color=(i * 11, 60, 100)).save(path)
        hint = ontology.l1_classes[i % len(ontology.l1_classes)]
        requests.append(LabelRequest(
            image_path=path, image_id=f"sample-{hint}-source-{i:03d}", area=ontology.area,
            policy_markdown="# Synthetic shared policy\nUse visible evidence.",
            policy_graph_version="v0.1", prompt_version="synthetic-1", model_id=model,
        ))
    return requests


def _item(request, i):
    digit = request.area == MNIST_ONTOLOGY.area
    label = str(i % 10) if digit else ("gen_ai" if i % 2 else "not_gen_ai")
    node = f"MD.digit.{label}" if digit else ("GA.visual_artifacts" if i % 2 else "GA.real")
    return {
        "image_id": f"img{i + 1:03d}", "label": label, "l2_label": node,
        "confidence": 0.75 + i / 100, "difficulty": "medium",
        "justification": f"Visible evidence for {node}.",
        "is_boundary": digit and label == "1",
        "is_boundary_between": ["1", "7"] if digit and label == "1" else [],
        "policy_citations": [node], "policy_quotes": ["Use visible evidence."],
    }


def _mock_client(model, body, *, echo="", structured=False):
    """Simulate real usage conventions, including Gemini's separately billed thoughts."""
    text = body if isinstance(body, str) else json.dumps(body)
    send = Mock()
    if model == LUNA:
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send)))
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
            usage=SimpleNamespace(
                prompt_tokens=INPUTS, completion_tokens=OUTPUTS,
                prompt_tokens_details=SimpleNamespace(cached_tokens=READS, cache_write_tokens=WRITES),
            ),
        )
    elif model == HAIKU:
        sdk = SimpleNamespace(messages=SimpleNamespace(create=send))
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=INPUTS, output_tokens=OUTPUTS,
                cache_read_input_tokens=READS, cache_creation_input_tokens=WRITES,
            ),
        )
    else:
        sdk = SimpleNamespace(models=SimpleNamespace(generate_content=send))
        response = SimpleNamespace(
            text="" if structured else text, parsed=body if structured else None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=INPUTS, cached_content_token_count=READS,
                candidates_token_count=OUTPUTS - THOUGHTS, thoughts_token_count=THOUGHTS,
            ),
        )
    # Even if an SDK echoes a data URL or an inline image, persistence must scrub both.
    response.model_dump = lambda: {
        "text": text, "parts": [
            {"inline_data": {"data": echo}}, {"image_url": {"url": "data:image/jpeg;base64," + echo}},
        ],
    }
    send.return_value = response
    return build_client(model, client=sdk), send


def _assert_accounting(model, results):
    written = WRITES if model != FLASH else None
    assert sum(r.input_tokens for r in results) == INPUTS
    assert sum(r.output_tokens for r in results) == OUTPUTS
    assert sum(r.cached_input_tokens for r in results) == READS
    assert sum(r.cache_creation_input_tokens or 0 for r in results) == (written or 0)
    price = compute_call_cost(
        model, INPUTS, OUTPUTS, image_count=len(results),
        cached_input_tokens=READS, cache_creation_input_tokens=written,
    )
    assert price and sum(r.cost_usd for r in results) == pytest.approx(price)
    for r in results:
        assert r.request_input_tokens == INPUTS and r.attempts == 1
        assert r.raw_provider_payload["request_image_count"] == len(results)
        assert r.cost_usd == pytest.approx(price / len(results))


def _blocks(model, params):
    return params["contents"][0]["parts"] if model == FLASH else params["messages"][-1]["content"]


@pytest.mark.parametrize("size", [10, 20])
@pytest.mark.parametrize("ontology", [GENAI_ONTOLOGY, MNIST_ONTOLOGY], ids=["genai", "mnist"])
def test_one_sdk_call_joins_reordered_items_to_the_right_images(
    model, tmp_path, monkeypatch, size, ontology,
):
    monkeypatch.setenv("RUSH_ANTHROPIC_PROMPT_CACHE", "on")
    requests = _requests(tmp_path, model, size, ontology)
    prepared = [prepare_image(r.image_path) for r in requests]
    items = [_item(r, i) for i, r in enumerate(requests)]
    client, send = _mock_client(
        model, {"items": items[::-1]}, echo=prepared[0].to_base64(),
        structured=model == FLASH and size == 20,
    )
    results = client.batch_label(requests)
    send.assert_called_once()
    params = send.call_args.kwargs
    blocks = _blocks(model, params)
    assert len(blocks) == 1 + 2 * size
    assert blocks[0]["text"].count(requests[0].policy_markdown) == 1
    wire = json.dumps(params)
    assert "private-source-" not in wire
    assert all(r.image_id not in wire for r in requests)
    prefix = blocks[0]["text"]
    if model == LUNA:
        prefix = params["messages"][0]["content"] + "\n" + prefix
    elif model == HAIKU:
        prefix = params["system"] + "\n" + prefix
    assert "classify each image independently" in prefix
    assert '"items"' in prefix and "Echo every image_id exactly once" in prefix
    assert "Never use the other images as examples or infer a class balance" in prefix
    assert "one string per image, chosen from " + ", ".join(ontology.l1_classes) in prefix
    assert "classify a single image" not in prefix and "violative" not in prefix
    assert "ALWAYS return exactly one" not in prefix
    assert "policy_citations" in prefix and "policy_quotes" in prefix
    if model == LUNA:
        assert params["extra_body"]["prompt_cache_key"] == f"rush:{ontology.area}:v0.1"
        assert params["extra_body"]["prompt_cache_options"] == {"mode": "explicit"}
        assert blocks[0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
        assert all("prompt_cache_breakpoint" not in block for block in blocks[1:])
        assert params["max_completion_tokens"] == min(32_000, size * 2_000)
    elif model == HAIKU:
        assert params["thinking"] == {"type": "adaptive"}
        assert params["output_config"]["effort"] == "low"
        fmt = params["output_config"]["format"]
        assert fmt["type"] == "json_schema"
        schema = fmt["schema"]
        assert schema["additionalProperties"] is False and schema["required"] == ["items"]
        row = schema["properties"]["items"]["items"]
        assert row["additionalProperties"] is False
        assert row["required"] == ["image_id", *ontology.schema_copy()["required"]]
        assert row["properties"]["label"]["enum"] == list(ontology.l1_classes)
        assert ("is_boundary_between" in row["properties"]) == (ontology == MNIST_ONTOLOGY)
        assert all(k not in json.dumps(schema) for k in [
            "max_length", "maxItems", "max_items", "min_length", "minimum", "maximum",
            "property_ordering", "violative",
        ])
        assert blocks[0]["cache_control"] == {"type": "ephemeral"}
        assert all("cache_control" not in block for block in blocks[1:])
        assert params["max_tokens"] == min(32_000, size * 2_000)
    else:
        schema = params["config"]["response_schema"]
        assert schema["required"] == ["items"]
        row = schema["properties"]["items"]["items"]
        assert {"image_id", "label"} <= set(row["required"])
        assert row["properties"]["label"]["enum"] == list(ontology.l1_classes)
        if "property_ordering" in row:
            assert row["property_ordering"][0] == "image_id"
        assert "image_id" not in ontology.schema_copy()["properties"]

    for i, (request, frame, item, r) in enumerate(zip(requests, prepared, items, results, strict=True)):
        caption, image = blocks[1 + 2 * i:3 + 2 * i]
        assert caption["text"] == f"IMAGE {i + 1} image_id=img{i + 1:03d}"
        if model == LUNA:
            assert image["image_url"]["url"] == frame.to_data_url()
        elif model == HAIKU:
            assert image["source"] == {
                "type": "base64", "media_type": frame.mime_type, "data": frame.to_base64(),
            }
        else:
            assert image["inline_data"] == {"mime_type": frame.mime_type, "data": frame.to_base64()}
        assert r.error is None and r.model_id == model
        for key, value in {**item, "image_id": request.image_id}.items():
            assert getattr(r, key) == value
        assert (r.prepared_image_width, r.prepared_image_height) == (frame.width, frame.height)
        assert r.prepared_image_sha256 == frame.sha256
        persisted = json.dumps(r.to_dict())
        assert frame.to_base64() not in persisted and prepared[0].to_base64() not in persisted
        assert "private-source-" not in persisted and request.policy_markdown.splitlines()[0] not in persisted
    _assert_accounting(model, results)


def test_partial_duplicate_foreign_and_invalid_items_never_shift_answers(model, tmp_path):
    requests = _requests(tmp_path, model, 10)
    items = [_item(r, i) for i, r in enumerate(requests)]
    # Only 0, 4 and 8 have a unique matching ID and a supported label. The
    # duplicate has conflicting labels, so neither first nor last wins.
    reply = [
        items[8], items[1], {**items[1], "label": "not_gen_ai"},
        {**items[2], "image_id": "img999"}, {**items[3], "label": "7"},
        items[4], {"image_id": "img006"}, {**items[6], "image_id": 6},
        # A genuine source ID is still invalid on the wire. Never fall back to it.
        {**items[7], "image_id": requests[7].image_id},
        None, items[0], {**items[9], "label": None}, {"label": "gen_ai"},
    ]
    client, send = _mock_client(model, {"items": reply})
    results = client.batch_label(requests)
    send.assert_called_once()
    assert [r.image_id for r in results] == [r.image_id for r in requests]
    for i, r in enumerate(results):
        if i in (0, 4, 8):
            assert r.label == items[i]["label"] and r.confidence == items[i]["confidence"]
            assert r.error is None
        else:
            assert r.label == "abstain" and r.confidence is None
            assert r.error == ("invalid_batch_label" if i in (3, 5, 9) else "batch_id_mismatch")
        assert r.prepared_image_sha256 == prepare_image(requests[i].image_path).sha256
    _assert_accounting(model, results)


@pytest.mark.parametrize("body", ["", "{bad json", {"items": {"label": "gen_ai"}}, {"label": "gen_ai"}])
def test_unusable_reply_keeps_all_billed_tokens(model, tmp_path, body):
    requests = _requests(tmp_path, model, 10)
    client, send = _mock_client(model, body)
    results = client.batch_label(requests)
    send.assert_called_once()
    assert [r.image_id for r in results] == [r.image_id for r in requests]
    assert all(r.error == "parse_failed" and r.label == "abstain" for r in results)
    _assert_accounting(model, results)


@pytest.mark.parametrize("changes", [
    {"image_id": "sample-000"}, {"model_id": "different-reader"},
    {"policy_graph_version": "v2.3"}, {"policy_markdown": "different policy"},
    {"prompt_version": "synthetic-2"}, {"area": "MNIST_Digits"},
])
def test_mixed_or_duplicate_requests_fail_before_image_io_or_dispatch(model, tmp_path, changes):
    first = LabelRequest(
        image_path=tmp_path / "does-not-exist.png", image_id="sample-000",
        policy_markdown="Synthetic policy", policy_graph_version="v0.1",
        prompt_version="synthetic-1", model_id=model,
    )
    second = replace(first, **{"image_id": "sample-001", **changes})
    client, send = _mock_client(model, {})
    assert client.batch_label([]) == []
    with pytest.raises(ValueError):
        client.batch_label([first, second])
    send.assert_not_called()


def test_shared_prefix_is_independent_of_image_order(model, tmp_path, monkeypatch):
    monkeypatch.setenv("RUSH_ANTHROPIC_PROMPT_CACHE", "off")
    requests = _requests(tmp_path, model, 10)
    client, send = _mock_client(model, {"items": [_item(r, i) for i, r in enumerate(requests)]})
    forward = client.batch_label(requests)
    reverse = client.batch_label(requests[::-1])
    first, second = [_blocks(model, call.kwargs) for call in send.call_args_list]
    # Reusing aliases makes unrelated calls unlinkable by source ID. Reversing
    # the requests changes images, while captions and shared instructions stay fixed.
    assert first[0] == second[0] and first[1::2] == second[1::2]
    assert first[2::2] == second[2::2][::-1]
    assert [r.image_id for r in forward] == [r.image_id for r in requests]
    assert [r.image_id for r in reverse] == [r.image_id for r in requests[::-1]]
    assert all(r.image_id not in first[0]["text"] for r in requests)
    if model == HAIKU:
        assert all("cache_control" not in part for part in first + second)


def test_provider_failure_does_not_persist_the_request_or_exception_text(model, tmp_path):
    requests = _requests(tmp_path, model, 10)
    client, send = _mock_client(model, {})
    send.side_effect = ValueError("synthetic-private-message")
    results = client.batch_label(requests)
    send.assert_called_once()
    assert [r.image_id for r in results] == [r.image_id for r in requests]
    for r in results:
        assert r.label == "abstain" and r.error and r.attempts == 1
        assert r.cost_usd is None
        assert r.raw_provider_payload["request_image_count"] == len(requests)
        payload = json.dumps(r.raw_provider_payload)
        assert "synthetic-private-message" not in json.dumps(r.to_dict())
        assert "Synthetic shared policy" not in payload and "sample-" not in payload
        assert "private-source-" not in payload and "base64," not in payload


@pytest.mark.parametrize("name,url", [("gpt-5.5", None), ("gpt-6-luna", "http://localhost")])
def test_luna_cache_breakpoint_excludes_other_models_and_custom_endpoints(tmp_path, name, url):
    requests = _requests(tmp_path, LUNA, 2)
    client, send = _mock_client(LUNA, {"items": [_item(r, i) for i, r in enumerate(requests)]})
    client.config = replace(client.config, model_name=name, base_url=url)
    client.batch_label(requests)
    wire = json.dumps(send.call_args.kwargs)
    assert "prompt_cache_options" not in wire
    assert "prompt_cache_breakpoint" not in wire


@pytest.mark.parametrize("stop,text,reason", [
    ("refusal", None, "refusal"), ("max_tokens", None, "max_tokens"),
    ("model_context_window_exceeded", None, "model_context_window_exceeded"),
    ("private-text", None, "unexpected_stop"), ("end_turn", " ", "empty_text"),
    ("end_turn", '{"items":[{}', "invalid_json"),
    ("end_turn", '{"items":{}}', "wrong_envelope"),
    ("end_turn", '[{"image_id":"img001","label":"gen_ai"}]', "wrong_envelope"),
])
def test_haiku_interrupted_or_malformed_batch_never_salvages_a_vote(tmp_path, stop, text, reason):
    requests = _requests(tmp_path, HAIKU, 10)
    # A superficially complete object cannot override a refusal or truncation.
    body = text if text is not None else {"items": [_item(r, i) for i, r in enumerate(requests)]}
    client, send = _mock_client(HAIKU, body)
    send.return_value.stop_reason = stop
    results = client.batch_label(requests)
    send.assert_called_once()
    assert all(r.label == "abstain" and r.error == "parse_failed" for r in results)
    assert all(r.raw_provider_payload["batch_parse_failure"] == reason for r in results)
    _assert_accounting(HAIKU, results)


def test_grouped_haiku_format_does_not_change_other_claude_models(tmp_path):
    requests = _requests(tmp_path, HAIKU, 2)
    client, send = _mock_client(HAIKU, {"items": [_item(r, i) for i, r in enumerate(requests)]})
    client.config = replace(client.config, model_name="claude-sonnet-5-5", thinking_effort="medium")
    assert all(not r.error for r in client.batch_label(requests))
    assert send.call_args.kwargs["output_config"] == {"effort": "medium"}
