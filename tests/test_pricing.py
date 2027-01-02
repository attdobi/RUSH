from __future__ import annotations

import re
from pathlib import Path

import pytest

from pipeline.providers.pricing import (
    PRICING, PRICING_VERSION, compute_call_cost, price_for, pricing_snapshot,
)
from pipeline.providers.registry import MODEL_REGISTRY
from scripts.sync_model_prices import updated_picker

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_price_for_known_and_unknown_model() -> None:
    assert price_for("openai/gpt-5.5") == PRICING["openai/gpt-5.5"]
    assert price_for("unknown/model") is None


def test_compute_call_cost_known_model() -> None:
    cost = compute_call_cost("openai/gpt-5.5", 1_000_000, 500_000)
    assert cost == 10.0 + 0.5 * 45.0


def test_compute_call_cost_unknown_model_returns_none() -> None:
    assert compute_call_cost("unknown/model", 1_000, 1_000) is None


def test_compute_call_cost_both_tokens_null_without_image_price_returns_none() -> None:
    assert compute_call_cost("openai/gpt-5.5", None, None) is None


def test_compute_call_cost_only_output_null_treats_as_zero() -> None:
    assert compute_call_cost("openai/gpt-5.5", 1_000_000, None) == 10.0


def test_compute_call_cost_image_price_path(monkeypatch) -> None:
    monkeypatch.setitem(
        PRICING,
        "test/image-priced",
        {"input_per_mtok": 0.0, "output_per_mtok": 0.0, "image_per_image": 0.02},
    )
    assert compute_call_cost("test/image-priced", None, None, image_count=3) == 0.06


def test_reasoning_variant_prices_match_base_models() -> None:
    for variant in ("openai/gpt-5.5-xhigh", "openai/gpt-5.5-high"):
        assert price_for(variant) == price_for("openai/gpt-5.5")
        assert compute_call_cost(variant, 1_000_000, 500_000) == compute_call_cost(
            "openai/gpt-5.5", 1_000_000, 500_000
        )

    # gpt-5.5-low mirrors gpt-5.5 base pricing too.
    assert price_for("openai/gpt-5.5-low") == price_for("openai/gpt-5.5")

    for variant in ("openai/gpt-5.4-mini-xhigh", "openai/gpt-5.4-mini-high", "openai/gpt-5.4-mini-low"):
        assert price_for(variant) == price_for("openai/gpt-5.4-mini")
        assert compute_call_cost(variant, 1_000_000, 500_000) == compute_call_cost(
            "openai/gpt-5.4-mini", 1_000_000, 500_000
        )


def test_openai_medium_variant_prices_match_base_models() -> None:
    assert price_for("openai/gpt-5.5-medium") == price_for("openai/gpt-5.5")
    assert price_for("openai/gpt-5.4-mini-medium") == price_for("openai/gpt-5.4-mini")


def test_opus_pricing_corrected_2026() -> None:
    # Verified 2026 rates: Opus 4.6 (dated but kept) and 4.7 both list at 5 / 25.
    for model_id in ("anthropic/claude-opus-4-6", "anthropic/claude-opus-4-7"):
        assert price_for(model_id) == {
            "input_per_mtok": 5.0,
            "output_per_mtok": 25.0,
            "image_per_image": 0.0,
        }


def test_local_models_have_zero_api_cost() -> None:
    for model_id in ("local/qwen3.6-27b", "local/gemma-4-26b-a4b-qat"):
        pricing = price_for(model_id)
        assert pricing == {"input_per_mtok": 0.0, "output_per_mtok": 0.0, "image_per_image": 0.0}
        # Local hardware costs are outside the API ledger.
        assert compute_call_cost(model_id, 1_000_000, 1_000_000) == 0.0


def test_new_hosted_models_priced() -> None:
    assert price_for("anthropic/claude-sonnet-4-6") == {
        "input_per_mtok": 3.0,
        "output_per_mtok": 15.0,
        "image_per_image": 0.0,
    }
    assert price_for("google/gemini-3.5-flash") is not None
    assert price_for("google/gemini-3-flash-preview") is not None
    assert price_for("google/gemini-3.1-flash-lite") == {
        "input_per_mtok": 0.25,
        "output_per_mtok": 1.50,
        "image_per_image": 0.0,
    }


def test_new_models_priced() -> None:
    # Sonnet 5 standard pricing (2.0/10.0) and Haiku 4.5 (1.0/5.0).
    for model_id in ("anthropic/claude-sonnet-5-low", "anthropic/claude-sonnet-5-medium"):
        assert price_for(model_id) == {
            "input_per_mtok": 2.0,
            "output_per_mtok": 10.0,
            "image_per_image": 0.0,
        }
    for model_id in ("anthropic/claude-haiku-4-5-low", "anthropic/claude-haiku-4-5-medium"):
        assert price_for(model_id) == {
            "input_per_mtok": 1.0,
            "output_per_mtok": 5.0,
            "image_per_image": 0.0,
        }


def test_py_js_pricing_in_exact_sync() -> None:
    text = (_REPO_ROOT / "web" / "run-trigger.js").read_text(encoding="utf-8")
    assert updated_picker(text) == text, "Run python -m scripts.sync_model_prices"
    entries = re.findall(r"\{ id: '([^']+)', checked: (true|false) \}", text)
    ids = [key for key, checked in entries]
    assert len(ids) == len(set(ids))
    assert set(ids) <= PRICING.keys() == MODEL_REGISTRY.keys()
    assert {key for key, checked in entries if checked == "true"} == {
        "anthropic/claude-haiku-5-5-low",
        "openai/gpt-6-luna-low", "google/gemini-3.5-flash-lite",
    }


@pytest.mark.parametrize("model,limit,short,long", [
    ("openai/gpt-5.5-high", 272000, (5, 30), (10, 45)),
    ("openai/gpt-6.1-terra-low", 272000, (1.0, 5.0), (2.0, 7.50)),
    ("openai/gpt-6.2-sol-medium", 272000, (2.0, 10.0), (4.0, 15.0)),
    ("openai/gpt-6.3-astra-medium", 272000, (8.0, 40.0), (16.0, 60.0)),
    ("openai/gpt-6-luna-low", 272000, (0.1, 0.5), (0.2, 0.75)),
    ("google/gemini-3.1-pro-preview", 200000, (2, 12), (4, 18)),
    ("anthropic/claude-haiku-5-5-low", 100000, (0.1, 0.5), (0.5, 2.5)),
])
def test_context_tier_applies_to_entire_call(model, limit, short, long):
    for tokens, rates in [(limit, short), (limit + 1, long)]:
        unit_cost = rates[0] * tokens + rates[1] * 1000
        assert compute_call_cost(model, tokens, 1000) == pytest.approx(unit_cost / 1e6)


def test_flash_rate_change_and_auto_routed_alias():
    december, old = pricing_snapshot("2026-12-31")
    january, new = pricing_snapshot("2027-01-01")
    assert december == "2026-12-18"
    assert january == "2027-01-01"
    for sheet, pair in ((old, (0.75, 3.75)), (new, (1.5, 7.5))):
        row = sheet["google/gemini-3.6-flash"]
        assert row == sheet["google/gemini-3.5-flash"] == sheet["google/gemini-3.8-flash-low"]
        assert (row["input_per_mtok"], row["output_per_mtok"]) == pair
    assert old["google/gemini-3.5-flash-lite"] == new["google/gemini-3.5-flash-lite"]
    # Only the two stable Flash models and the routed alias move on 1 January.
    moved = {key for key in old if old[key] != new[key]}
    assert moved == {
        "google/gemini-3.5-flash", "google/gemini-3.6-flash", "google/gemini-3.8-flash-low",
    }


@pytest.mark.parametrize("model,rates", [
    ("openai/gpt-6.1-terra-low", (1.0, 5.0)),
    ("openai/gpt-6.2-sol-medium", (2.0, 10.0)),
    ("openai/gpt-6.3-astra-medium", (8.0, 40.0)),
    ("anthropic/claude-fable-5-2-high", (8.0, 40.0)),
    ("google/gemini-3.8-flash-low", (0.75, 3.75) if PRICING_VERSION == "2026-12-18" else (1.5, 7.5)),
    ("google/gemini-helium-low", (1.5, 7.5)),
    ("google/gemini-4-neon-medium", (3.0, 15.0)),
    ("google/gemini-4-carbon-medium", (4.0, 20.0)),
])
def test_december_2026_additions_priced(model, rates):
    # Standard list rates checked against the provider pages on 18 December 2026.
    row = price_for(model)
    assert (row["input_per_mtok"], row["output_per_mtok"]) == rates


def test_cache_billing_for_new_options() -> None:
    # Luna includes writes AND reads within the prompt total. Chat Completions
    # charges a 25% premium for the default 30-minute write.
    assert compute_call_cost(
        "openai/gpt-6-luna-low", 7500, 450,
        cached_input_tokens=5000, cache_creation_input_tokens=2000,
    ) == pytest.approx((500 * .10 + 5000 * .01 + 2000 * .125 + 450 * .50) / 1e6)

    # Haiku 5.5 counts both kinds of cache traffic towards the full prompt tier.
    for ordinary, factor in [(1000, 1), (1001, 5)]:
        assert compute_call_cost(
            "anthropic/claude-haiku-5-5-low", ordinary, 500,
            cached_input_tokens=98000, cache_creation_input_tokens=1000,
        ) == pytest.approx((ordinary * .10 + 98000 * .01 + 1000 * .125 + 500 * .50) * factor / 1e6)

    # Unlike Sonnet 5, these two API models charge 5% on cache reads.
    for model, rate in (("claude-sonnet-5-5-medium", .10), ("claude-opus-5-5-medium", .20),
                        ("claude-sonnet-5-6-low", .10), ("claude-opus-5-6-low", .20)):
        assert compute_call_cost("anthropic/" + model, 0, 0, cached_input_tokens=1000) == pytest.approx(rate / 1000)

    # Cache reads per million tokens for the December additions: Fable 5.2 at
    # 2.5% of input, the GPT-6 tiers above Luna, Gemini 4 and Helium at 5%.
    # OpenAI and Google report reads inside the prompt total. Claude reports
    # them separately.
    for model, rate in (
        ("openai/gpt-6.1-terra-low", .05),
        ("openai/gpt-6.2-sol-medium", .10),
        ("openai/gpt-6.3-astra-medium", .40),
        ("google/gemini-helium-low", .075),
        ("google/gemini-4-neon-medium", .15),
        ("google/gemini-4-carbon-medium", .20),
        ("openai/gpt-6.3-astra-low", .40),
        ("google/gemini-4-carbon-low", .20),
    ):
        assert compute_call_cost(model, 1000, 0, cached_input_tokens=1000) == pytest.approx(rate / 1000)
    for model in ("anthropic/claude-fable-5-2-high", "anthropic/claude-fable-5-2-low"):
        assert compute_call_cost(model, 0, 0, cached_input_tokens=1000) == pytest.approx(.20 / 1000)

    # Every GPT-6 tier bills the default 30-minute cache write at 1.25x input.
    assert compute_call_cost(
        "openai/gpt-6.2-sol-medium", 7500, 0, cache_creation_input_tokens=2000,
    ) == pytest.approx((5500 * 2.0 + 2000 * 2.5) / 1e6)
    # GPT-5.5 has no write charge, so reported writes stay ordinary input.
    assert compute_call_cost(
        "openai/gpt-5.5-low", 7500, 0, cache_creation_input_tokens=2000,
    ) == pytest.approx(7500 * 5.0 / 1e6)
