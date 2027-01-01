"""Test standard API spend estimates derived from July token profiles."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from pipeline.providers import pricing as P

_REPO_ROOT = Path(__file__).resolve().parents[1]
_JS = (_REPO_ROOT / "web" / "run-trigger.js").read_text(encoding="utf-8")


# --- Tier parsing + monotonicity ----------------------------------------------

def test_reasoning_tier_parsing() -> None:
    assert P.reasoning_tier_for("openai/gpt-5.5-xhigh") == "xhigh"
    assert P.reasoning_tier_for("openai/gpt-5.5-high") == "high"
    assert P.reasoning_tier_for("openai/gpt-5.5-medium") == "medium"
    assert P.reasoning_tier_for("openai/gpt-5.5-low") == "low"
    # No recognized suffix -> baseline "none".
    assert P.reasoning_tier_for("anthropic/claude-opus-4-6") == "none"
    assert P.reasoning_tier_for("google/gemini-3.5-flash") == "none"


def test_output_tokens_monotonic_by_tier() -> None:
    t = P.OUTPUT_TOKENS_BY_TIER
    assert t["none"] < t["low"] < t["medium"] < t["high"] < t["xhigh"]


def test_same_base_model_tiers_are_distinct_and_monotonic() -> None:
    base = "openai/gpt-5.5"
    xhigh = P.estimate_per_thousand_labels(f"{base}-xhigh")
    high = P.estimate_per_thousand_labels(f"{base}-high")
    medium = P.estimate_per_thousand_labels(f"{base}-medium")
    low = P.estimate_per_thousand_labels(f"{base}-low")
    assert low < medium < high < xhigh
    assert len({round(v, 6) for v in (xhigh, high, medium, low)}) == 4


def test_input_is_measured_not_2200() -> None:
    # The old fantasy used 2200; real median is ~7,500 and prompt-driven.
    assert P.INPUT_TOKENS_PER_LABEL >= 6000
    assert P.estimate_input_tokens_for("openai/gpt-5.5-high") == P.INPUT_TOKENS_PER_LABEL


def test_cost_is_input_dominated() -> None:
    # For a big-input model the input term should dominate the output term.
    mid = "anthropic/claude-opus-4-6"
    pr = P.price_for(mid)
    input_term = pr["input_per_mtok"] * P.estimate_input_tokens_for(mid)
    output_term = pr["output_per_mtok"] * P.estimate_output_tokens_for(mid)
    assert input_term > output_term


def test_appetite_model_is_gone() -> None:
    assert not hasattr(P, "REASONING_TOKEN_APPETITE")
    assert not hasattr(P, "reasoning_tokens_for")
    assert "REASONING_TOKEN_APPETITE" not in _JS


# Uncached short-prompt planning estimates, USD per 1,000 calls.
_TARGETS = {
    "openai/gpt-5.4-mini-low": 7.65,
    "openai/gpt-5.4-mini-high": 10.845,
    "openai/gpt-5.4-mini-xhigh": 13.14,
    "openai/gpt-6-luna-low": 0.975,
    "google/gemini-3.1-flash-lite": 2.325,
    "google/gemini-3.5-flash-lite": 3.0,
    "google/gemini-3.6-flash": 6.75 if P.PRICING_VERSION == "2026-12-18" else 13.50,
    "anthropic/claude-haiku-4-5-low": 9.75,
    "anthropic/claude-haiku-4-5-medium": 12.25,
    "anthropic/claude-haiku-5-5-low": 0.975,
    "anthropic/claude-opus-5-5-medium": 49.0,
    "anthropic/claude-sonnet-5-5-medium": 24.5,
    "openai/gpt-5.5-low": 51.0,
    "anthropic/claude-sonnet-5-low": 19.50,
    "openai/gpt-5.5-high": 72.30,
    "openai/gpt-5.5-xhigh": 87.6,
    "anthropic/claude-opus-4-7": 45.00,
    # December 2026 additions
    "openai/gpt-6.1-terra-low": 9.75,
    "openai/gpt-6.2-sol-medium": 24.5,
    "openai/gpt-6.3-astra-medium": 98.0,
    "anthropic/claude-fable-5-2-high": 106.4,
    "google/gemini-helium-low": 14.625,
    "google/gemini-3.8-flash-low": 7.3125 if P.PRICING_VERSION == "2026-12-18" else 14.625,
    "google/gemini-4-neon-medium": 36.75,
    "google/gemini-4-carbon-medium": 49.0,
    "openai/gpt-6.3-astra-low": 78.0,
    "anthropic/claude-fable-5-2-low": 78.0,
    "google/gemini-4-carbon-low": 39.0,
    "anthropic/claude-haiku-5-5-none": 0.9,
}


@pytest.mark.parametrize("model_id,target", sorted(_TARGETS.items()))
def test_standard_price_estimate(model_id: str, target: float) -> None:
    assert P.estimate_per_thousand_labels(model_id) == pytest.approx(target)


def test_short_list_estimates_use_actual_rates() -> None:
    for model in P.PRICING:
        expected = P.compute_call_cost(model, 7500, P.estimate_output_tokens_for(model))
        assert P.estimate_per_thousand_labels(model) == pytest.approx(expected * 1000)


def test_local_models_estimate_zero() -> None:
    for model_id in ("local/qwen3.6-27b", "local/gemma-4-26b-a4b-qat"):
        assert P.estimate_per_thousand_labels(model_id) == 0.0


def test_unknown_model_estimate_none() -> None:
    assert P.estimate_per_thousand_labels("unknown/model") is None


def test_measured_output_override_used_when_present(monkeypatch) -> None:
    monkeypatch.setitem(P.MEASURED_OUTPUT_TOKENS, "openai/gpt-5.5-high", 786)
    assert P.estimate_output_tokens_for("openai/gpt-5.5-high") == 786


# --- Tier buckets on the new scale --------------------------------------------

def test_cost_tier_matches_thresholds() -> None:
    assert P.cost_tier_for("local/qwen3.6-27b") == "LOCAL"
    assert P.cost_tier_for("local/gemma-4-26b-a4b-qat") == "LOCAL"
    # Premium land HIGH.
    assert P.cost_tier_for("anthropic/claude-opus-4-6") == "HIGH"
    assert P.cost_tier_for("openai/gpt-5.5-xhigh") == "HIGH"
    assert P.cost_tier_for("openai/gpt-5.5-high") == "HIGH"
    # Selected light models land LOW.
    assert P.cost_tier_for("google/gemini-3.1-flash-lite") == "LOW"
    assert P.cost_tier_for("openai/gpt-6-luna-low") == "LOW"
    assert P.cost_tier_for("anthropic/claude-haiku-5-5-low") == "LOW"
    # Mid land MEDIUM.
    assert P.cost_tier_for("anthropic/claude-haiku-4-5-low") == "MEDIUM"
    assert P.cost_tier_for("openai/gpt-5.4-mini-low") == "MEDIUM"
    assert P.cost_tier_for("openai/gpt-5.4-mini-xhigh") == "MEDIUM"
    assert P.cost_tier_for("openai/gpt-5.5-low") == "HIGH"


def test_bucket_always_consistent_with_price() -> None:
    for model_id in P.PRICING:
        tier = P.cost_tier_for(model_id)
        if tier == "LOCAL":
            continue
        est = P.estimate_per_thousand_labels(model_id)
        if tier == "HIGH":
            assert est >= P.COST_TIER_THRESHOLDS["high"]
        elif tier == "MEDIUM":
            assert P.COST_TIER_THRESHOLDS["medium"] <= est < P.COST_TIER_THRESHOLDS["high"]
        else:
            assert est < P.COST_TIER_THRESHOLDS["medium"]


# --- Python <-> JS constant sync ----------------------------------------------

def _js_number(name: str) -> float:
    m = re.search(rf"const {name} = ([0-9.]+);", _JS)
    assert m, f"{name} not found in run-trigger.js"
    return float(m.group(1))


def _js_object(name: str) -> dict[str, float]:
    m = re.search(rf"const {name} = \{{([^}}]*)\}};", _JS)
    assert m, f"{name} not found in run-trigger.js"
    return {
        k: float(v)
        for k, v in re.findall(r"(\w+):\s*([0-9.]+)", m.group(1))
    }


def test_js_input_tokens_match_python() -> None:
    assert _js_number("INPUT_TOKENS_PER_LABEL") == P.INPUT_TOKENS_PER_LABEL


def test_js_output_tokens_by_tier_match_python() -> None:
    js = _js_object("OUTPUT_TOKENS_BY_TIER")
    assert js == {k: float(v) for k, v in P.OUTPUT_TOKENS_BY_TIER.items()}


def test_js_thresholds_match_python() -> None:
    assert _js_object("COST_TIER_THRESHOLDS") == P.COST_TIER_THRESHOLDS
