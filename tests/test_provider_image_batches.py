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

from pipeline.labeling.image_prep import prepare_image_for_labeling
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


def _sent(request):
    """The picture as every provider gets it."""
    return prepare_image_for_labeling(request.image_path)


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
    if model.startswith("openai/"):
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send)))
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
            usage=SimpleNamespace(
                prompt_tokens=INPUTS, completion_tokens=OUTPUTS,
                prompt_tokens_details=SimpleNamespace(cached_tokens=READS, cache_write_tokens=WRITES),
            ),
        )
    elif model.startswith("anthropic/"):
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
    return params["contents"][0]["parts"] if model.startswith("google/") else params["messages"][-1]["content"]


@pytest.mark.parametrize("size", [10, 20])
@pytest.mark.parametrize("ontology", [GENAI_ONTOLOGY, MNIST_ONTOLOGY], ids=["genai", "mnist"])
def test_one_sdk_call_joins_reordered_items_to_the_right_images(
    model, tmp_path, monkeypatch, size, ontology,
):
    monkeypatch.setenv("RUSH_ANTHROPIC_PROMPT_CACHE", "on")
    requests = _requests(tmp_path, model, size, ontology)
    prepared = [_sent(r) for r in requests]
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
        assert r.prepared_image_sha256 == _sent(requests[i]).sha256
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


@pytest.mark.parametrize("name", ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"])
def test_every_hosted_gpt_6_model_marks_the_end_of_what_requests_share(tmp_path, name):
    requests = _requests(tmp_path, LUNA, 2)
    client, send = _mock_client(LUNA, {"items": [_item(r, i) for i, r in enumerate(requests)]})
    client.config = replace(client.config, model_name=name)
    client.batch_label(requests)
    params = send.call_args.kwargs
    assert params["extra_body"]["prompt_cache_options"] == {"mode": "explicit"}
    assert [n for n, block in enumerate(_blocks(LUNA, params)) if "prompt_cache_breakpoint" in block] == [0]


@pytest.mark.parametrize("name,url", [("gpt-5.5", None), ("gpt-6-luna", "http://localhost")])
def test_cache_breakpoint_excludes_older_models_and_custom_endpoints(tmp_path, name, url):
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


@pytest.mark.parametrize("size", [1, 10])
def test_compact_kg_matches_audited_request_for_all_groups(tmp_path, model, size):
    from pipeline.providers import kg_label
    from scripts.luna_prompts import prompts

    requests = [replace(r, prompt_version=kg_label.VERSION)
                for r in _requests(tmp_path, model, size)]
    items = [{"image_id": f"img{i + 1:03d}", "label": "gen_ai" if i % 2 else "not_gen_ai"}
             for i in range(size)]
    client, send = _mock_client(model, {"items": items[::-1]}, structured=model == FLASH and size == 1)
    votes = [client.label(requests[0])] if size == 1 else client.batch_label(requests)
    _assert_accounting(model, votes)
    send.assert_called_once()
    params = send.call_args.kwargs
    blocks = _blocks(model, params)
    assert len(blocks) == 1 + 2 * size
    system, user = prompts("apply", requests[0].policy_markdown)
    if model == FLASH:
        assert blocks[0]["text"] == system + "\n\n" + user
        schema = params["config"]["response_schema"]
    else:
        assert blocks[0]["text"] == user
        if model == LUNA:
            assert params["messages"][0]["content"] == system
            assert params["response_format"] == {"type": "json_object"}
            assert params["extra_body"]["prompt_cache_key"] == "rush:Generative_AI:v0.1:kg-label-v1"
        else:
            assert params["system"] == system
            schema = params["output_config"]["format"]["schema"]
    if model != LUNA:
        row = schema["properties"]["items"]["items"]
        assert row["required"] == list(row["properties"]) == ["image_id", "label"]
        assert row.get("property_ordering", row["required"]) == row["required"]
        assert row["properties"]["label"]["enum"] == list(GENAI_ONTOLOGY.l1_classes)
    for i, vote in enumerate(votes):
        assert blocks[2 * i + 1]["text"] == f"IMAGE {i + 1} image_id=img{i + 1:03d}"
        assert vote.image_id == requests[i].image_id and vote.label == items[i]["label"]
        assert vote.error is None and vote.confidence is None
        assert vote.difficulty is None and vote.is_boundary is None
        assert not vote.justification and not vote.policy_citations and not vote.l2_label


def test_compact_kg_handles_bad_labels_as_missing(tmp_path, model):
    requests = [replace(r, prompt_version="kg-label-v1") for r in _requests(tmp_path, model, 5)]
    client, _ = _mock_client(model, {"items": [
        {"image_id": "img001", "label": "gen_ai"}, {"image_id": "img002", "label": "unknown"},
        {"image_id": "img003", "label": "not_gen_ai"}, {"image_id": "img003", "label": "gen_ai"},
        {"image_id": "img004", "label": "not_gen_ai", "reason": "extra"},
    ]})
    votes = client.batch_label(requests)
    assert [v.label for v in votes] == ["gen_ai", *(["abstain"] * 4)]
    assert [v.error for v in votes] == [None, "invalid_batch_label", "batch_id_mismatch",
                                        "invalid_batch_label", "batch_id_mismatch"]
    _assert_accounting(model, votes)


def test_compact_kg_requires_genai_and_complete_json(tmp_path, model):
    client, send = _mock_client(model, '{"items":[{"image_id":"img001","label":"not_gen_ai"}]')
    req = replace(_requests(tmp_path, model, 1)[0], prompt_version="kg-label-v1")
    with pytest.raises(ValueError, match="requires Generative_AI"):
        client.label(replace(req, area="MNIST_Digits"))
    send.assert_not_called()
    vote = client.batch_label([req])[0]
    assert vote.label == "abstain" and vote.error == "parse_failed"


def test_compact_incomplete_finish_is_not_a_prediction(tmp_path, model):
    client, send = _mock_client(model, {"items": [{"image_id": "img001", "label": "not_gen_ai"}]})
    req = replace(_requests(tmp_path, model, 1)[0], prompt_version="kg-label-v1")
    if model == HAIKU:
        send.return_value.stop_reason = "max_tokens"
    elif model == LUNA:
        send.return_value.choices[0].finish_reason = "length"
    else:
        send.return_value.candidates = [SimpleNamespace(finish_reason="MAX_TOKENS")]
    vote = client.label(req)
    assert vote.label == "abstain" and vote.error == "parse_failed"
    _assert_accounting(model, [vote])


def test_runner_charges_failed_compact_vote_without_inventing_a_real_label(tmp_path, model):
    from pipeline.manifest import SampleRecord
    from pipeline.runner import run_labeling

    requests = _requests(tmp_path, model, 3)
    samples = [SampleRecord(r.image_id, str(r.image_path), "dev_golden", "ai_generated",
                            "gen_ai", "test", f"{i:064x}", "test") for i, r in enumerate(requests)]
    # The first request omits its second prediction, also when it is asked again.
    # The singleton tail still needs the same item envelope and request-local
    # img001 alias.
    client, send = _mock_client(model, {"items": [{"image_id": "img001", "label": "gen_ai"}]})
    result = run_labeling(models=[model], samples=samples, runs_root=tmp_path, batch_size=2,
                          prompt_version="kg-label-v1", client_factory=lambda _: client, dry_run=False)
    assert send.call_count == 3
    assert result.completed_calls == 2 and result.errored_calls == 1
    votes = [json.loads(line) for line in result.paths.label_votes.read_text().splitlines()]
    assert len(votes) == 2 and all(v["label"] == "gen_ai" and v["confidence"] is None for v in votes)
    assert "batch_id_mismatch" in result.paths.errors.read_text()
    ledger = [json.loads(line) for line in (result.paths.root / "costs.jsonl").read_text().splitlines()]
    assert len(ledger) == 5 and sum(row["input_tokens"] for row in ledger) == INPUTS * 3


@pytest.mark.parametrize("reader", [LUNA, FLASH, "google/gemini-3.5-flash-lite", HAIKU])
@pytest.mark.parametrize("size", [1, 10])
@pytest.mark.parametrize("ontology", [GENAI_ONTOLOGY, MNIST_ONTOLOGY], ids=["genai", "mnist"])
def test_brief_kg_wire_and_vote_contract(tmp_path, reader, size, monkeypatch, ontology):
    from pathlib import Path
    from pipeline.manifest import load_policy_markdown
    from pipeline.providers import kg_label
    from pipeline.runner import _build_label_vote, _build_llm_output
    from pipeline import persistence

    # Synthetic token counts. No tokenizer installation or network needed.
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    digits = ontology == MNIST_ONTOLOGY
    requests = [replace(r, prompt_version=kg_label.BRIEF) for r in _requests(tmp_path, reader, size, ontology)]
    if digits:
        policy = load_policy_markdown(Path(__file__).resolve().parents[1] / "policy-graph/MNIST_Digits/v0.0")
        requests = [replace(r, policy_markdown=policy, policy_graph_version="MNIST_Digits.v0.0") for r in requests]
    rows = [{"image_id": f"img{i + 1:03d}", "label": str(i) if digits else ("gen_ai" if i % 2 else "not_gen_ai"),
             "conf_score": i / 10, "reasoning": "The stroke has a loop." if digits else "The shadows align."}
            for i in range(size)]
    client, send = _mock_client(reader, {"items": rows[::-1]})
    votes = client.batch_label(requests) if size > 1 else [client.label(requests[0])]
    send.assert_called_once()
    params = send.call_args.kwargs
    system, user = kg_label.brief_prompt(requests[0].policy_markdown)
    if digits:
        assert user == "Review the image and return the digit in the image (0–9)."
        assert "digit string" in system
        assert not any(s in json.dumps(params) for s in ("gen_ai", "Generative_AI", "MD.digit", "private-source"))
    else:
        assert user == kg_label.prompt(requests[0].policy_markdown)[1]
    assert "25 tokens" in system and "chosen label" in system
    if reader == LUNA:
        assert params["messages"][0]["content"] == system
        assert params["messages"][1]["content"][0]["text"] == user
        assert params["extra_body"]["prompt_cache_key"].endswith(":kg-brief-v1")
    elif reader == HAIKU:
        assert params["system"] == system
        assert params["messages"][0]["content"][0]["text"] == user
        schema = params["output_config"]["format"]["schema"]
    else:
        assert params["contents"][0]["parts"][0]["text"] == system + "\n\n" + user
        schema = params["config"]["response_schema"]
    if reader != LUNA:
        item = schema["properties"]["items"]["items"]
        assert item["required"] == list(item["properties"]) == list(rows[0])
        assert item["properties"]["label"]["enum"] == list(ontology.l1_classes)
        assert item["properties"]["conf_score"] == {"type": "number"}
        assert item["properties"]["reasoning"] == {"type": "string"}
    for row, vote in zip(rows, votes, strict=True):
        assert vote.label == row["label"] and vote.confidence == row["conf_score"]
        assert vote.justification == row["reasoning"] and not vote.justification_too_long
        assert not vote.l2_label and not vote.policy_citations and not vote.policy_quotes
        out = _build_llm_output(vote, prompt_version=kg_label.BRIEF, area=ontology.area)
        record = _build_label_vote(vote, run_id="mock", policy_graph_version=requests[0].policy_graph_version,
                                   prompt_version=kg_label.BRIEF)
        assert not persistence.validate_record(out, persistence.LLM_OUTPUT_SCHEMA)
        assert not persistence.validate_record(record, persistence.LABEL_VOTE_SCHEMA)
        for data in (record, out):
            assert data["confidence"] == row["conf_score"] and data["justification"] == row["reasoning"]
            assert not {"difficulty", "l2_label", "is_boundary", "policy_citations"} & data.keys()


@pytest.mark.parametrize("ontology", [GENAI_ONTOLOGY, MNIST_ONTOLOGY], ids=["genai", "mnist"])
@pytest.mark.parametrize("reader", [LUNA, "google/gemini-3.5-flash-lite", HAIKU])
def test_the_label_alone_is_asked_and_stored_without_a_made_up_score(tmp_path, reader, ontology):
    """Readings that only rank drafts. The same pictures and question, a quarter of the answer."""
    from pathlib import Path
    from pipeline.manifest import SampleRecord, load_policy_markdown
    from pipeline.providers import kg_label
    from pipeline.runner import run_labeling

    policy = Path(__file__).resolve().parents[1] / "policy-graph" / ontology.area / "v0.0"
    samples = [SampleRecord(req.image_id, str(req.image_path), "dev_golden", "a", ontology.l1_classes[i % 2],
                            "test", f"{i:064x}", "test")
               for i, req in enumerate(_requests(tmp_path, reader, 10, ontology))]
    rows = [{"image_id": f"img{i + 1:03d}", "label": ontology.l1_classes[i % 2]} for i in range(10)]

    def read(items, version):
        client, send = _mock_client(reader, {"items": items})
        done = run_labeling(models=[reader], samples=samples, runs_root=tmp_path / "runs", area=ontology.area,
                            policy_graph_dir=policy, policy_graph_version=f"{ontology.area}.v0.0", batch_size=10,
                            prompt_version=version, client_factory=lambda _: client, dry_run=False)
        return done, send

    done, send = read(rows[::-1], kg_label.LABEL_ONLY)
    send.assert_called_once()
    system, user = kg_label.brief_prompt(load_policy_markdown(policy), area=ontology.area, label_only=True)
    long, same = kg_label.brief_prompt(load_policy_markdown(policy), area=ontology.area)
    assert user == same and system.partition("Each item has")[0] == long.partition("Each item has")[0]
    sent = json.dumps(send.call_args.kwargs, ensure_ascii=False)
    assert json.dumps(user, ensure_ascii=False)[1:-1] in sent and "two fields" in sent
    assert "conf_score" not in sent and "reasoning" not in system
    votes, outputs = ([json.loads(line) for line in path.read_text().splitlines()]
                      for path in (done.paths.label_votes, done.paths.llm_outputs))
    assert done.completed_calls == len(votes) == len(outputs) == 10 and done.errored_calls == 0
    for vote in [*votes, *(o["output"] for o in outputs)]:
        assert vote["confidence"] is None and not vote.get("justification")
        assert vote["prompt_version"] == kg_label.LABEL_ONLY
    assert sorted(v["label"] for v in votes) == sorted(r["label"] for r in rows)
    # An answer in the other form is no answer.
    done, _ = read([{**r, "conf_score": .9, "reasoning": "A cue."} for r in rows], kg_label.LABEL_ONLY)
    assert done.errored_calls == 10


def test_brief_length_and_confidence_are_persisted_with_no_verdict_cache(tmp_path, monkeypatch):
    from pipeline.manifest import SampleRecord
    from pipeline.providers import kg_label
    from pipeline.runner import run_labeling
    from pipeline.scoring.misalignment import _vote_block

    tokenizer = SimpleNamespace(encode_ordinary=str.split, decode=lambda words, **kw: " ".join(words))
    monkeypatch.setattr(kg_label, "encoding", lambda: tokenizer)
    monkeypatch.setattr("pipeline.runner.LabelCache", lambda: pytest.fail("unexpected cache access"))
    req = _requests(tmp_path, LUNA, 1)[0]
    sample = SampleRecord(req.image_id, str(req.image_path), "dev_golden", "ai_generated",
                          "gen_ai", "test", "0" * 64, "test")
    reason = " ".join(["shadow"] * 26)
    client, send = _mock_client(LUNA, {"items": [{"image_id": "img001", "label": "not_gen_ai",
                                                "conf_score": 0.89, "reasoning": reason}]})
    summary = run_labeling(models=[LUNA], samples=[sample], runs_root=tmp_path, batch_size=1,
                           prompt_version=kg_label.BRIEF, client_factory=lambda _: client,
                           dry_run=False, label_cache=True)
    send.assert_called_once()
    assert summary.completed_calls == 1 and summary.errored_calls == 0
    vote = json.loads(summary.paths.label_votes.read_text())
    output = json.loads(summary.paths.llm_outputs.read_text())["output"]
    for row in [vote, output, _vote_block(vote)]:
        assert row["label"] == "not_gen_ai" and row["confidence"] == 0.89
        assert row["justification"] == " ".join(["shadow"] * 25)
        assert row["justification_too_long"] is True


def test_brief_tokenizer_failure_blocks_provider_before_sending(tmp_path, model, monkeypatch):
    from pipeline.providers import kg_label

    def unavailable():
        raise RuntimeError("no tokenizer")

    monkeypatch.setattr(kg_label, "encoding", unavailable)
    req = replace(_requests(tmp_path, model, 1)[0], prompt_version=kg_label.BRIEF)
    client, send = _mock_client(model, {"items": []})
    with pytest.raises(RuntimeError, match="no tokenizer"):
        client.label(req)
    send.assert_not_called()


def test_mnist_brief_runner_dispatches_one_ten_digit_call_per_reader(tmp_path, monkeypatch):
    from pathlib import Path
    from pipeline.manifest import SampleRecord
    from pipeline.providers import kg_label
    from pipeline.runner import run_labeling

    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    panel = (LUNA, "google/gemini-3.5-flash-lite", HAIKU)
    requests = _requests(tmp_path, LUNA, 10, MNIST_ONTOLOGY)
    samples = [SampleRecord(req.image_id, str(req.image_path), "dev_golden", str(i), str(i),
                            "test", f"{i:064x}", "test") for i, req in enumerate(requests)]
    rows = [{"image_id": f"img{i + 1:03d}", "label": str(i), "conf_score": .7,
             "reasoning": "The main stroke curves back into the loop."} for i in range(10)]
    mocks = {model: _mock_client(model, {"items": rows[::-1]}) for model in panel}
    result = run_labeling(models=panel, samples=samples, runs_root=tmp_path,
                          policy_graph_dir=Path(__file__).resolve().parents[1] / "policy-graph/MNIST_Digits/v0.0",
                          policy_graph_version="MNIST_Digits.v0.0", prompt_version=kg_label.BRIEF,
                          client_factory=lambda spec: mocks[spec.model_id][0], dry_run=False)
    assert result.completed_calls == 30 and result.errored_calls == 0
    for _, send in mocks.values():
        send.assert_called_once()
    votes = [json.loads(line) for line in result.paths.label_votes.read_text().splitlines()]
    outputs = [json.loads(line)["output"] for line in result.paths.llm_outputs.read_text().splitlines()]
    assert len(outputs) == len(votes) == 30
    assert all(o["area"] == "MNIST_Digits" for o in outputs)
    assert all(x["confidence"] == .7 and x["justification"] == rows[0]["reasoning"] for x in votes + outputs)
    for model in panel:
        assert sorted(v["label"] for v in votes if v["model_id"] == model) == list("0123456789")


@pytest.mark.parametrize("ontology,wrong", [
    (MNIST_ONTOLOGY, "gen_ai"), (MNIST_ONTOLOGY, "not_gen_ai"), (MNIST_ONTOLOGY, 3),
    (MNIST_ONTOLOGY, "10"), (GENAI_ONTOLOGY, "0"), (GENAI_ONTOLOGY, "9"),
])
def test_wrong_task_or_type_never_becomes_a_brief_vote(ontology, wrong, tmp_path, monkeypatch):
    from pathlib import Path
    from pipeline.manifest import load_policy_markdown
    from pipeline.providers import kg_label

    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    seed = Path(__file__).resolve().parents[1] / "policy-graph" / ontology.area / "v0.0"
    req = replace(_requests(tmp_path, LUNA, 1, ontology)[0], policy_markdown=load_policy_markdown(seed),
                  prompt_version=kg_label.BRIEF)
    client, _ = _mock_client(LUNA, {"items": [dict(image_id="img001", label=wrong, conf_score=.8,
                                                   reasoning="The stroke forms a loop.")]})
    vote = client.label(req)
    assert vote.error == "invalid_batch_label" and vote.label == "abstain"


def _gemini_code(name):
    """The SDK hands out enum members."""
    return SimpleNamespace(value=name)


@pytest.mark.parametrize("parts,failure,reason", [
    (dict(prompt_feedback=SimpleNamespace(block_reason=_gemini_code("PROHIBITED_CONTENT")),
          candidates=None, text=None), "blocked", "PROHIBITED_CONTENT"),
    (dict(candidates=[SimpleNamespace(finish_reason=_gemini_code("SAFETY"))], text=None),
     "blocked", "SAFETY"),
    (dict(candidates=[], text=None), "blocked", "NOT_GIVEN"),
    (dict(candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")], text='{"items": ['),
     "max_tokens", None),
    (dict(candidates=[SimpleNamespace(finish_reason="STOP")], text="no json"), "invalid_json", None),
    (dict(candidates=[SimpleNamespace(finish_reason="STOP")], text=""), "empty_text", None)])
def test_gemini_says_why_a_reply_has_no_answers(tmp_path, parts, failure, reason):
    client, send = _mock_client(FLASH, {"items": []})
    vars(send.return_value).update(parts)
    requests = [replace(r, prompt_version="kg-label-v1") for r in _requests(tmp_path, FLASH, 2)]
    for vote in (*client.batch_label(requests), client.label(requests[0])):
        assert vote.label == "abstain" and vote.error == "parse_failed"
        assert vote.raw_provider_payload["batch_parse_failure"] == failure
        assert vote.raw_provider_payload.get("block_reason") == reason
