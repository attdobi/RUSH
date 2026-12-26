from __future__ import annotations

import pytest

from pipeline.providers._config import LABELING_TEMPERATURE, resolve_temperature
from pipeline.providers.anthropic_client import AnthropicClient, AnthropicClientConfig
from pipeline.providers.gemini_client import GeminiClient, GeminiClientConfig
from pipeline.providers.openai_client import OpenAIClient, OpenAIClientConfig
from pipeline.providers.registry import build_client
from pipeline.persistence import RUN_MANIFEST_SCHEMA, validate_record
from pipeline.runner import ModelSpec, _initial_manifest


def test_resolve_temperature_defaults_to_labeling_temperature() -> None:
    assert resolve_temperature("claude-opus-4-6") == pytest.approx(LABELING_TEMPERATURE)


@pytest.mark.parametrize("model_id", ["gpt-5.5-vision", "gpt-5.5"])
def test_resolve_temperature_omits_gpt_5_5_reasoning_models(model_id: str) -> None:
    assert resolve_temperature(model_id) is None


def test_resolve_temperature_returns_override() -> None:
    assert resolve_temperature("gemini-3.1-pro-preview", override=0.33) == pytest.approx(0.33)


def test_openai_api_params_never_send_temperature() -> None:
    client = OpenAIClient(
        config=OpenAIClientConfig(
            model_name="gpt-5.5",
            reasoning_effort="high",
            extra_params={"temperature": 0.9, "seed": 123},
        ),
        client=object(),
    )

    params = client._build_api_params(messages=[])

    assert params["model"] == "gpt-5.5"
    assert params["reasoning_effort"] == "high"
    assert "reasoning" not in params
    assert params["seed"] == 123
    assert "temperature" not in params


def test_a_server_of_our_own_is_sent_the_temperature_that_the_record_names() -> None:
    for model_id in ("local/qwen4-35b-a3b", "local/qwen4-35b-a3b-low"):
        params = build_client(model_id, client=object())._build_api_params(messages=[])
        assert params["temperature"] == resolve_temperature(model_id) == LABELING_TEMPERATURE


def test_anthropic_api_params_send_resolved_temperature() -> None:
    client = AnthropicClient(
        config=AnthropicClientConfig(model_name="claude-opus-4-6"),
        client=object(),
    )

    params = client._build_api_params(messages=[])

    assert params["temperature"] == pytest.approx(LABELING_TEMPERATURE)


def test_anthropic_api_params_omit_temperature_when_resolution_is_none() -> None:
    client = AnthropicClient(
        config=AnthropicClientConfig(model_name="gpt-5.5"),
        client=object(),
    )

    params = client._build_api_params(messages=[])

    assert "temperature" not in params


def test_gemini_api_params_send_resolved_temperature() -> None:
    client = GeminiClient(
        config=GeminiClientConfig(model_name="gemini-3.1-pro-preview"),
        client=object(),
    )

    params = client._build_api_params(contents=[])

    assert params["config"]["temperature"] == pytest.approx(LABELING_TEMPERATURE)


def test_gemini_api_params_omit_temperature_when_resolution_is_none() -> None:
    client = GeminiClient(
        config=GeminiClientConfig(model_name="gpt-5.5-vision"),
        client=object(),
    )

    params = client._build_api_params(contents=[])

    assert "temperature" not in params["config"]


@pytest.mark.parametrize("name", [
    "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash",
    "gemini-3.8-flash", "gemini-helium", "gemini-4-neon", "gemini-4-carbon",
])
def test_gemini_omits_deprecated_sampling_overrides(name: str) -> None:
    assert resolve_temperature("google/" + name, override=0.33) is None
    client = GeminiClient(
        config=GeminiClientConfig(
            model_name=name,
            extra_params={"temperature": 0.33, "top_p": 0.9, "top_k": 8},
        ),
        client=object(),
    )
    config = client._build_api_params(contents=[])["config"]
    assert {"temperature", "top_p", "top_k"}.isdisjoint(config)


def test_run_manifest_records_resolved_temperature_per_model() -> None:
    manifest = _initial_manifest(
        run_id="20260510T210000-abcdef12",
        started_at="2026-05-10T21:00:00Z",
        sample_manifest_rel="data/images/genai-classification/manifests/combined_labels.jsonl",
        sample_ids=["dev_golden_0001"],
        models=[
            ModelSpec(model_id="openai/gpt-5.5"),
            ModelSpec(model_id="anthropic/claude-opus-4-6"),
            ModelSpec(model_id="google/gemini-3.6-flash"),
        ],
        policy_graph_version="v0.1",
        prompt_version="v0.1",
        sampling_version="genai-gold-sampling-v1",
        split="dev_golden",
        limit=1,
        concurrency=1,
        expected_calls=3,
        dry_run=True,
        reasoning_effort="xhigh",
    )

    by_model = {m["model_id"]: m for m in manifest["models"]}
    assert by_model["openai/gpt-5.5"]["resolved_temperature"] is None
    assert by_model["google/gemini-3.6-flash"]["resolved_temperature"] is None
    assert by_model["anthropic/claude-opus-4-6"]["resolved_temperature"] == pytest.approx(
        LABELING_TEMPERATURE
    )
    assert manifest["model_runtime_config"] == {
        "openai/gpt-5.5": {"reasoning_effort": "xhigh"}
    }
    assert validate_record(manifest, RUN_MANIFEST_SCHEMA) == []


@pytest.mark.parametrize("name", [
    "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra", "claude-fable-5-2",
])
def test_december_reasoning_models_record_no_temperature(name: str) -> None:
    assert resolve_temperature(name) is None

