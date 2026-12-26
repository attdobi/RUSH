"""Standard API token costs in USD per million, plus the panel's planning estimate.

Sources checked 18 December 2026. Excludes discounts, tools, regional premiums,
explicit storage and local hardware. ``BATCH_FACTOR`` is for answers that may
take a day (``anthropic_batches``). Run
`python -m scripts.sync_model_prices` after changing these tables.
"""
from __future__ import annotations

from datetime import datetime, timezone

from pipeline.providers.decisions import is_decision_model, spec_of
from pipeline.providers.registry import MODEL_REGISTRY

# Rate snapshots are pinned when a process starts. Never rewrite saved ledgers.
REVIEW_DATE = "2026-12-18"
FLASH_CHANGE_DATE = "2027-01-01"

# Keys are API names so all effort variants inherit the same rate.
# https://developers.openai.com/api/docs/pricing.md
# https://platform.claude.com/docs/en/about-claude/pricing
# https://aistudio.google.com/docs/pricing
_BASE_RATES = {
    "gpt-5.5": (5.0, 30.0),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6.3-astra": (8.0, 40.0),
    "claude-fable-5-2": (8.0, 40.0),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-helium": (1.50, 7.50),
    "gemini-4-neon": (3.0, 15.0),
    "gemini-4-carbon": (4.0, 20.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "gemini-3.1-pro-preview": (2.0, 12.0),
    "gemini-3-flash-preview": (0.50, 3.0),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (0.75, 3.75),
}
# Google automatically routes 3.5 Flash requests to 3.6 Flash.
# https://aistudio.google.com/docs/deprecations
_BILLING_ALIAS = {"gemini-3.5-flash": "gemini-3.6-flash"}
# Above the inclusive short limit, replace the rates for the entire request.
_LONG_RATES = {
    "gpt-5.5": (272_000, 10.0, 45.0),
    "gpt-6-luna": (272_000, 0.20, 0.75),
    "gpt-6.1-terra": (272_000, 2.0, 7.50),
    "gpt-6.2-sol": (272_000, 4.0, 15.0),
    "gpt-6.3-astra": (272_000, 16.0, 60.0),
    "gemini-3.1-pro-preview": (200_000, 4.0, 18.0),
    "claude-haiku-5-5": (100_000, 0.50, 2.50),
}
_BILLING_NAMES = {
    key: _BILLING_ALIAS.get(spec.provider_model_name, spec.provider_model_name)
    for key, spec in MODEL_REGISTRY.items()
}
LONG_RATES = {
    key: _LONG_RATES[name] for key, name in _BILLING_NAMES.items() if name in _LONG_RATES
}


def _rate(input_rate: float, output_rate: float) -> dict[str, float]:
    return {"input_per_mtok": input_rate, "output_per_mtok": output_rate, "image_per_image": 0.0}


def pricing_snapshot(day: str) -> tuple[str, dict[str, dict[str, float]]]:
    """Return a reviewed or scheduled rate sheet for an ISO date (UTC)."""
    rates = _BASE_RATES.copy()
    version = REVIEW_DATE
    if day >= FLASH_CHANGE_DATE:
        rates["gemini-3.6-flash"] = (1.50, 7.50)
        rates["gemini-3.8-flash"] = (1.50, 7.50)
        version = FLASH_CHANGE_DATE
    return version, {
        key: _rate(0.0, 0.0) if key.startswith("local/") else _rate(*rates[name])
        for key, name in _BILLING_NAMES.items()
    }


PRICING_VERSION, PRICING = pricing_snapshot(datetime.now(timezone.utc).date().isoformat())

# The planning estimate uses the July panel's typical input size and effort
# profile. It is not a measurement on the newly added models.
INPUT_TOKENS_PER_LABEL = 7500

# OUTPUT tokens by effort tier, calibrated to the real gpt-5.5 reasoning family
# (base/none ~300, and rising with effort). Within-family monotonic:
# none < low < medium < high < xhigh. Non-reasoning models use "none".
# Where we have sufficient per-model measured data we prefer the measured
# median (see MEASURED_OUTPUT_TOKENS); otherwise we fall back to this table.
OUTPUT_TOKENS_BY_TIER: dict[str, int] = {
    "none": 300,
    "low": 450,
    "medium": 950,
    "high": 1160,
    "xhigh": 1670,
}

MEASURED_OUTPUT_TOKENS: dict[str, int] = {}
COST_TIER_THRESHOLDS: dict[str, float] = {"high": 20.0, "medium": 5.0}

_REASONING_SUFFIXES = ("xhigh", "high", "medium", "low")


def price_for(
    model_id: str,
    input_tokens: int | None = None,
    cached_input_tokens: int | None = None,
    cache_creation_input_tokens: int | None = None,
) -> dict[str, float] | None:
    """Return the rate for a whole request. Omit usage for the short rate.

    A Decisions model charges for its input alone. Its client knows what cached input costs
    (``decisions.DecisionsClient.cost_for``) and puts the exact cost on each answer.
    """
    if is_decision_model(model_id):
        return _rate(spec_of(model_id)["input_per_mtok"], 0.0)
    tier = LONG_RATES.get(model_id)
    if tier is not None:
        count = max(0, int(input_tokens or 0))
        if model_id.startswith("anthropic/"):
            # Claude reports three disjoint input counts.
            count += max(0, int(cached_input_tokens or 0))
            count += max(0, int(cache_creation_input_tokens or 0))
        limit, input_rate, output_rate = tier
        if count > limit:
            return _rate(input_rate, output_rate)
    return PRICING.get(model_id)


def reasoning_tier_for(model_id: str) -> str:
    """Return the reasoning tier for ``model_id`` (``none`` when no suffix)."""
    tail = str(model_id or "").rsplit("-", 1)[-1]
    return tail if tail in _REASONING_SUFFIXES else "none"


def estimate_output_tokens_for(model_id: str) -> int:
    """Estimated OUTPUT tokens for ``model_id``.

    Prefers a per-model measured median (``MEASURED_OUTPUT_TOKENS``) when
    present; otherwise falls back to the effort-tier table
    (``OUTPUT_TOKENS_BY_TIER``). Non-reasoning models resolve to ``none``.
    """
    measured = MEASURED_OUTPUT_TOKENS.get(model_id)
    if measured is not None:
        return int(measured)
    return OUTPUT_TOKENS_BY_TIER[reasoning_tier_for(model_id)]


def estimate_input_tokens_for(model_id: str) -> int:
    """Estimated INPUT tokens for ``model_id``.

    Input is prompt-driven and ~model-independent, so all models share
    ``INPUT_TOKENS_PER_LABEL`` (the measured corpus median).
    """
    return INPUT_TOKENS_PER_LABEL


def estimate_per_thousand_labels(model_id: str) -> float | None:
    """Estimate uncached standard API spend per 1,000 individual calls.

    Cost is input-dominated: input tokens are ~constant (prompt-driven) and
    output tokens grow modestly by effort tier. Returns ``None`` for unknown
    models; local models return ``0.0``.
    """
    pricing = price_for(model_id, estimate_input_tokens_for(model_id))
    if pricing is None:
        return None
    per_label = (
        pricing["input_per_mtok"] * estimate_input_tokens_for(model_id)
        + pricing["output_per_mtok"] * estimate_output_tokens_for(model_id)
    ) / 1_000_000
    return per_label * 1000


def is_local_model(model_id: str) -> bool:
    """Return True for on-device local models."""
    return str(model_id or "").startswith("local/")


def cost_tier_for(model_id: str) -> str:
    """Derive the panel bucket from the computed estimate.

    One of ``LOCAL``, ``HIGH``, ``MEDIUM``, ``LOW``. Locals always sort into
    their own dedicated tier; everything else is bucketed by computed cost so
    the shown bucket always matches the shown price.
    """
    if is_local_model(model_id):
        return "LOCAL"
    estimate = estimate_per_thousand_labels(model_id)
    if estimate is None:
        return "LOW"
    if estimate >= COST_TIER_THRESHOLDS["high"]:
        return "HIGH"
    if estimate >= COST_TIER_THRESHOLDS["medium"]:
        return "MEDIUM"
    return "LOW"


# Standard cache pricing. The Claude API uses a five-minute ephemeral
# breakpoint. OpenAI Chat Completions uses the default 30-minute write.
# https://developers.openai.com/api/docs/guides/prompt-caching
CACHED_INPUT_MULTIPLIER = {"anthropic": 0.10, "openai": 0.10, "google": 0.10}
CACHE_WRITE_FACTOR = 1.25
# Every token of a request in a batch, cached ones included. OpenAI and Google ask the same share.
# https://platform.claude.com/docs/en/build-with-claude/batch-processing
BATCH_FACTOR = 0.5
_READ_OVERRIDES = {
    "claude-opus-5-5": 0.05, "claude-sonnet-5-5": 0.05, "claude-fable-5-2": 0.025,
    "claude-opus-5-6": 0.05, "claude-sonnet-5-6": 0.05,
    "gpt-6.1-terra": 0.05, "gpt-6.2-sol": 0.05, "gpt-6.3-astra": 0.05,
    "gemini-helium": 0.05, "gemini-4-neon": 0.05, "gemini-4-carbon": 0.05,
}


def compute_call_cost(
    model_id: str,
    input_tokens: int | None,
    output_tokens: int | None,
    image_count: int = 1,
    cached_input_tokens: int | None = None,
    cache_creation_input_tokens: int | None = None,
    *,
    request_input_tokens: int | None = None,
    write_factor: float = CACHE_WRITE_FACTOR,
) -> float | None:
    """Cost of the supplied usage, priced at the whole request's rate.

    For an allocated share of a multi-image OpenAI request, pass the original
    prompt size as request_input_tokens to select the correct context tier.
    ``write_factor`` is the price of input written to the cache, as a multiple
    of the input price. Anthropic charges more for an hour in the cache.
    """
    pricing = price_for(
        model_id, input_tokens if request_input_tokens is None else request_input_tokens,
        cached_input_tokens, cache_creation_input_tokens,
    )
    if pricing is None:
        return None

    image_cost = pricing["image_per_image"] * max(0, int(image_count or 0))
    if input_tokens is None and output_tokens is None and image_cost <= 0:
        return None

    provider = model_id.split("/", 1)[0]
    name = _BILLING_NAMES.get(model_id)
    ordinary = max(0, int(input_tokens or 0))
    output = max(0, int(output_tokens or 0))
    reads = max(0, int(cached_input_tokens or 0))
    writes = max(0, int(cache_creation_input_tokens or 0))
    read_factor = _READ_OVERRIDES.get(name, CACHED_INPUT_MULTIPLIER.get(provider, 1.0))
    if provider != "anthropic":
        # OpenAI and Gemini include cache hits in the prompt token total.
        # GPT-6 write counts are also a subset of the input total.
        # Gemini 4 requests disable new paid cache writes in the transport.
        reads = min(reads, ordinary)
        writes = min(writes, ordinary - reads) if (name or "").startswith("gpt-6") else 0
        ordinary -= reads + writes
    weighted_input = ordinary + reads * read_factor + writes * write_factor
    return (
        pricing["input_per_mtok"] * weighted_input + pricing["output_per_mtok"] * output
    ) / 1_000_000 + image_cost


__all__ = [
    "PRICING",
    "PRICING_VERSION",
    "price_for",
    "compute_call_cost",
    "INPUT_TOKENS_PER_LABEL",
    "OUTPUT_TOKENS_BY_TIER",
    "MEASURED_OUTPUT_TOKENS",
    "COST_TIER_THRESHOLDS",
    "reasoning_tier_for",
    "estimate_output_tokens_for",
    "estimate_input_tokens_for",
    "estimate_per_thousand_labels",
    "is_local_model",
    "cost_tier_for",
]
