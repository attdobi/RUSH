"""Model registry: ``model_id -> (provider, params, phase)``.

This is the single place new models get wired into the bulk-labeling
pipeline. Adding a new model means:

1. Append a :class:`ModelSpec` to :data:`MODEL_REGISTRY`.
2. (If it requires a new provider) add a ``LabelClient`` subclass and
   wire it into :func:`build_client`.

3. Add rates in pricing.py, run python -m scripts.sync_model_prices and
   expose the candidate in web/run-trigger.js with checked: false.

We keep the model_id string intentionally shaped as ``<provider>/<model>``
so it doubles as the persistence key and the registry key.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Final

from pipeline.providers._config import LABELING_VISIBLE_OUTPUT_TOKENS
from pipeline.providers.base import LabelClient

# Local OpenAI-compatible endpoint (LM Studio). Overridable via env so the
# same code runs against a remote box if Attila moves the server.
DEFAULT_LOCAL_BASE_URL: Final[str] = "http://127.0.0.1:1234/v1"


def local_base_url() -> str:
    """Resolve the local OpenAI-compatible base URL (env-overridable)."""
    return os.environ.get("RUSH_LOCAL_BASE_URL", DEFAULT_LOCAL_BASE_URL)


# Hosted calls keep the 120 s default. A local model on one consumer GPU can
# need minutes per image (a reasoning model with an 8k-token policy prompt
# measured 3.5 to 4.6 minutes on 2026-12-19), so local calls get a longer
# limit, and a timed-out local call is not retried (see OpenAIClient).
DEFAULT_LOCAL_TIMEOUT_S: Final[float] = 600.0


def local_request_timeout_s() -> float:
    """Seconds one local request may take (``RUSH_LOCAL_TIMEOUT_S``)."""
    raw = os.environ.get("RUSH_LOCAL_TIMEOUT_S", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_LOCAL_TIMEOUT_S
    except ValueError:
        return DEFAULT_LOCAL_TIMEOUT_S
    return value if value > 0 else DEFAULT_LOCAL_TIMEOUT_S


LOCAL_AT_ONCE_VAR: Final[str] = "RUSH_LOCAL_AT_ONCE"


def local_at_once() -> int:
    """Requests that a model on a card of our own reads side by side (``RUSH_LOCAL_AT_ONCE``).

    One, unless its server was started with more slots. LM Studio calls them parallel requests.
    A study sets it with its ``at_once``.
    """
    raw = os.environ.get(LOCAL_AT_ONCE_VAR, "").strip()
    return max(1, int(raw)) if raw.isdecimal() else 1


LOCAL_MAX_TOKENS_VAR: Final[str] = "RUSH_LOCAL_MAX_TOKENS"


def local_max_tokens(usual: int) -> int:
    """The most tokens of one answer from a model on a card of our own, its thinking included.

    ``usual`` is the limit in the registry. ``RUSH_LOCAL_MAX_TOKENS`` replaces it, and a study
    sets that with its ``max_tokens``.
    """
    raw = os.environ.get(LOCAL_MAX_TOKENS_VAR, "").strip()
    return int(raw) if raw.isdecimal() and int(raw) else usual


def limit_on_record(models: Iterable[str]) -> dict[str, int]:
    """What the record of a run says about that limit. Nothing if nobody set it, or if it holds for none of these."""
    limit = local_max_tokens(0)
    return {"max_tokens": limit} if limit and any(model.startswith("local/") for model in models) else {}


def on_our_own_card(model_id: str) -> bool:
    """Whether a chat model or a Decisions model answers from a server of our own, for free."""
    return model_id.startswith(("local/", "decisions/local/"))


@dataclass(frozen=True)
class ModelSpec:
    """Static metadata for a registered model.

    Attributes:
        model_id: Canonical ``provider/model`` slug used everywhere.
        provider: Short provider tag (``openai``/``anthropic``/``gemini``).
        provider_model_name: Vendor-side model name passed to the SDK.
        phase: ``1`` for the canonical labeling pass, ``2`` for cheaper
            fanout / consensus expansion runs.
        params: Provider-specific knobs (``reasoning_effort``,
            ``max_tokens``, etc.) forwarded into the client config.
    """

    model_id: str
    provider: str
    provider_model_name: str
    phase: int
    params: dict[str, Any] = field(default_factory=dict)


# Combined thinking and visible output cap for Gemini 4 and Helium.
GEMINI_4_OUTPUT_TOKENS: Final[int] = 32768

MODEL_REGISTRY: Final[dict[str, ModelSpec]] = {
    # --- Phase 1: canonical labeling pass --------------------------------
    "openai/gpt-5.5": ModelSpec(
        model_id="openai/gpt-5.5",
        provider="openai",
        provider_model_name="gpt-5.5",
        phase=1,
        params={
            "reasoning_effort": "xhigh",
            # Chat Completions exposes only max_completion_tokens, which is a
            # COMBINED budget (hidden reasoning + visible JSON). Do NOT cap it
            # at the visible-only budget or reasoning gets truncated. Bound it
            # at reasoning headroom + visible output: ~4000 for high/xhigh.
            "max_completion_tokens": 4000,
        },
    ),
    "openai/gpt-5.5-xhigh": ModelSpec(
        model_id="openai/gpt-5.5-xhigh",
        provider="openai",
        provider_model_name="gpt-5.5",
        phase=1,
        params={
            "reasoning_effort": "xhigh",
            "max_completion_tokens": 4000,
        },
    ),
    "openai/gpt-5.5-high": ModelSpec(
        model_id="openai/gpt-5.5-high",
        provider="openai",
        provider_model_name="gpt-5.5",
        phase=1,
        params={
            "reasoning_effort": "high",
            "max_completion_tokens": 4000,
        },
    ),
    # Medium reasoning; combined budget = medium headroom + visible.
    "openai/gpt-5.5-medium": ModelSpec(
        model_id="openai/gpt-5.5-medium",
        provider="openai",
        provider_model_name="gpt-5.5",
        phase=1,
        params={
            "reasoning_effort": "medium",
            "max_completion_tokens": 2000,
        },
    ),
    # Low-reasoning gpt-5.5 variant: cheapest reasoning tier of the 5.5 family.
    # Combined budget = low-reasoning headroom + visible ~= 2000.
    "openai/gpt-5.5-low": ModelSpec(
        model_id="openai/gpt-5.5-low",
        provider="openai",
        provider_model_name="gpt-5.5",
        phase=1,
        params={
            "reasoning_effort": "low",
            "max_completion_tokens": 2000,
        },
    ),
    "google/gemini-3.1-pro-preview": ModelSpec(
        model_id="google/gemini-3.1-pro-preview",
        provider="gemini",
        provider_model_name="gemini-3.1-pro-preview",
        phase=1,
        params={
            # Gemini SEPARATES thinking from visible output: thinking_budget is
            # its own pool, and max_output_tokens caps only the visible JSON.
            # Keep the thinking pool generous; cap visible output at 1000.
            "thinking_budget_tokens": 8000,
            "max_output_tokens": LABELING_VISIBLE_OUTPUT_TOKENS,
        },
    ),
    "anthropic/claude-opus-4-6": ModelSpec(
        model_id="anthropic/claude-opus-4-6",
        provider="anthropic",
        provider_model_name="claude-opus-4-6",
        phase=1,
        params={
            "max_tokens": LABELING_VISIBLE_OUTPUT_TOKENS,
        },
    ),
    "anthropic/claude-opus-4-7": ModelSpec(
        model_id="anthropic/claude-opus-4-7",
        provider="anthropic",
        provider_model_name="claude-opus-4-7",
        phase=1,
        params={
            "max_tokens": LABELING_VISIBLE_OUTPUT_TOKENS,
            "thinking_effort": "high",
            "thinking_budget_tokens": 32000,
        },
    ),
    # --- Phase 2: cheaper sweep / consensus fanout -----------------------
    "openai/gpt-5.4-mini": ModelSpec(
        model_id="openai/gpt-5.4-mini",
        provider="openai",
        provider_model_name="gpt-5.4-mini",
        phase=2,
        params={
            "max_completion_tokens": 2000,
        },
    ),
    "openai/gpt-5.4-mini-xhigh": ModelSpec(
        model_id="openai/gpt-5.4-mini-xhigh",
        provider="openai",
        provider_model_name="gpt-5.4-mini",
        phase=2,
        params={
            "reasoning_effort": "xhigh",
            # Combined budget: reasoning headroom + visible output.
            "max_completion_tokens": 4000,
        },
    ),
    "openai/gpt-5.4-mini-high": ModelSpec(
        model_id="openai/gpt-5.4-mini-high",
        provider="openai",
        provider_model_name="gpt-5.4-mini",
        phase=2,
        params={
            "reasoning_effort": "high",
            "max_completion_tokens": 4000,
        },
    ),
    # Medium reasoning; combined budget = medium headroom + visible.
    "openai/gpt-5.4-mini-medium": ModelSpec(
        model_id="openai/gpt-5.4-mini-medium",
        provider="openai",
        provider_model_name="gpt-5.4-mini",
        phase=2,
        params={
            "reasoning_effort": "medium",
            "max_completion_tokens": 2000,
        },
    ),
    # Historical selection for July replay.
    "openai/gpt-5.4-mini-low": ModelSpec(
        model_id="openai/gpt-5.4-mini-low",
        provider="openai",
        provider_model_name="gpt-5.4-mini",
        phase=2,
        params={
            "reasoning_effort": "low",
            "max_completion_tokens": 2000,
        },
    ),
    "openai/gpt-6-luna-low": ModelSpec(
        model_id="openai/gpt-6-luna-low",
        provider="openai",
        provider_model_name="gpt-6-luna",
        phase=2,
        params={"reasoning_effort": "low", "max_completion_tokens": 2000},
    ),
    # Luna with reasoning off (Attila, 21 December 2026: "for image
    # classification turn off the reasoning or set to minimum"). The model
    # page lists none, low, medium (default), high, xhigh and max; there is
    # no "minimal". At low, Luna wrote about 730 output tokens per tree call,
    # mostly reasoning, at 5.3 s median. Compare answers against -low before
    # swapping it into a panel: call shape already moved Luna's answers once.
    "openai/gpt-6-luna-none": ModelSpec(
        model_id="openai/gpt-6-luna-none",
        provider="openai",
        provider_model_name="gpt-6-luna",
        phase=2,
        params={"reasoning_effort": "none", "max_completion_tokens": 2000},
    ),
    # RUSH appends the configured effort to the persistence ID only.
    "openai/gpt-6.1-terra-low": ModelSpec(
        model_id="openai/gpt-6.1-terra-low",
        provider="openai",
        provider_model_name="gpt-6.1-terra",
        phase=2,
        params={
            "reasoning_effort": "low",
            "max_completion_tokens": 4000,
        },
    ),
    "openai/gpt-6.2-sol-medium": ModelSpec(
        model_id="openai/gpt-6.2-sol-medium",
        provider="openai",
        provider_model_name="gpt-6.2-sol",
        phase=1,
        params={
            "reasoning_effort": "medium",
            "max_completion_tokens": 6000,
        },
    ),
    "openai/gpt-6.3-astra-medium": ModelSpec(
        model_id="openai/gpt-6.3-astra-medium",
        provider="openai",
        provider_model_name="gpt-6.3-astra",
        phase=1,
        params={
            "reasoning_effort": "medium",
            "max_completion_tokens": 8000,
        },
    ),
    "anthropic/claude-fable-5-2-high": ModelSpec(
        model_id="anthropic/claude-fable-5-2-high",
        provider="anthropic",
        provider_model_name="claude-fable-5-2",
        phase=1,
        params={
            "max_tokens": 8000,
            "thinking_effort": "high",
        },
    ),
    "google/gemini-3.8-flash-low": ModelSpec(
        model_id="google/gemini-3.8-flash-low",
        provider="gemini",
        provider_model_name="gemini-3.8-flash",
        phase=2,
        params={
            "max_output_tokens": 4000,
            "thinking_config": {"thinking_level": "LOW"},
        },
    ),
    # Use the generateContent REST cacheControl field through HttpOptions
    # on this SDK. Opt out of new Gemini 4 writes before January 12, 2027.
    # On Gemini 4 and Helium max_output_tokens caps thinking and visible
    # output together, and a thinking level guides effort without bounding
    # it. Google asks for at least 32,768, which is also the most one
    # non-streaming response returns. A lower cap can end a call with
    # MAX_TOKENS and no label.
    "google/gemini-helium-low": ModelSpec(
        model_id="google/gemini-helium-low",
        provider="gemini",
        provider_model_name="gemini-helium",
        phase=2,
        params={
            "max_output_tokens": GEMINI_4_OUTPUT_TOKENS,
            "thinking_config": {"thinking_level": "LOW"},
            "http_options": {"extra_body": {"cacheControl": {"mode": "OFF"}}},
        },
    ),
    "google/gemini-4-neon-medium": ModelSpec(
        model_id="google/gemini-4-neon-medium",
        provider="gemini",
        provider_model_name="gemini-4-neon",
        phase=1,
        params={
            "max_output_tokens": GEMINI_4_OUTPUT_TOKENS,
            "thinking_config": {"thinking_level": "MEDIUM"},
            "http_options": {"extra_body": {"cacheControl": {"mode": "OFF"}}},
        },
    ),
    "google/gemini-4-carbon-medium": ModelSpec(
        model_id="google/gemini-4-carbon-medium",
        provider="gemini",
        provider_model_name="gemini-4-carbon",
        phase=1,
        params={
            "max_output_tokens": GEMINI_4_OUTPUT_TOKENS,
            "thinking_config": {"thinking_level": "MEDIUM"},
            "http_options": {"extra_body": {"cacheControl": {"mode": "OFF"}}},
        },
    ),
    # Cheap Sonnet 4.6 — low/standard reasoning (NO extended thinking budget).
    "anthropic/claude-sonnet-4-6": ModelSpec(
        model_id="anthropic/claude-sonnet-4-6",
        provider="anthropic",
        provider_model_name="claude-sonnet-4-6",
        phase=2,
        params={
            "max_tokens": LABELING_VISIBLE_OUTPUT_TOKENS,
            # No thinking_budget_tokens: standard (non-extended) reasoning.
        },
    ),
    # Low effort keeps the same visible cap. An adaptive budget is combined
    # with the visible cap by build_client and never sent as a legacy budget.
    "anthropic/claude-sonnet-5-low": ModelSpec(
        model_id="anthropic/claude-sonnet-5-low",
        provider="anthropic",
        provider_model_name="claude-sonnet-5",
        phase=2,
        params={"max_tokens": LABELING_VISIBLE_OUTPUT_TOKENS, "thinking_effort": "low"},
    ),
    # Cheap Sonnet 5 — MEDIUM reasoning. Claude 5 generation uses ADAPTIVE
    # thinking (thinking.type=adaptive + output_config.effort); the legacy
    # enabled+budget_tokens config 400s on this model. thinking_budget_tokens
    # here only sizes max_tokens headroom (composed in build_client).
    "anthropic/claude-sonnet-5-medium": ModelSpec(
        model_id="anthropic/claude-sonnet-5-medium",
        provider="anthropic",
        provider_model_name="claude-sonnet-5",
        phase=2,
        params={
            "max_tokens": LABELING_VISIBLE_OUTPUT_TOKENS,
            "thinking_effort": "medium",
            "thinking_budget_tokens": 4000,
        },
    ),
    # Anthropic's cheap/fast VISION model (200K ctx, vision-capable) — Haiku
    # 4.5 cheap/fast vision, LOW (no extended thinking). Pricing 1.0/5.0.
    "anthropic/claude-haiku-4-5-low": ModelSpec(
        model_id="anthropic/claude-haiku-4-5-low",
        provider="anthropic",
        provider_model_name="claude-haiku-4-5",
        phase=2,
        params={
            "max_tokens": LABELING_VISIBLE_OUTPUT_TOKENS,
        },
    ),
    # Haiku 4.5 MEDIUM (extended thinking budget).
    "anthropic/claude-haiku-4-5-medium": ModelSpec(
        model_id="anthropic/claude-haiku-4-5-medium",
        provider="anthropic",
        provider_model_name="claude-haiku-4-5",
        phase=2,
        params={
            "max_tokens": LABELING_VISIBLE_OUTPUT_TOKENS,
            "thinking_budget_tokens": 4000,
        },
    ),
    # No sampling parameters or legacy thinking budgets on Claude 5.5.
    "anthropic/claude-haiku-5-5-low": ModelSpec(
        model_id="anthropic/claude-haiku-5-5-low",
        provider="anthropic",
        provider_model_name="claude-haiku-5-5",
        phase=2,
        # Ten images take it 2 to 18 seconds. A request that hangs holds up a whole pass.
        params={"max_tokens": 2000, "thinking_effort": "low", "request_timeout_s": 45.0},
    ),
    "anthropic/claude-sonnet-5-5-medium": ModelSpec(
        model_id="anthropic/claude-sonnet-5-5-medium",
        provider="anthropic",
        provider_model_name="claude-sonnet-5-5",
        phase=1,
        params={"max_tokens": 5000, "thinking_effort": "medium"},
    ),
    "anthropic/claude-opus-5-5-medium": ModelSpec(
        model_id="anthropic/claude-opus-5-5-medium",
        provider="anthropic",
        provider_model_name="claude-opus-5-5",
        phase=1,
        params={"max_tokens": 5000, "thinking_effort": "medium"},
    ),
    # Judges for images that Haiku cannot read well. Thinking stays on, so the cap has room for it.
    "anthropic/claude-sonnet-5-6-low": ModelSpec(
        model_id="anthropic/claude-sonnet-5-6-low",
        provider="anthropic",
        provider_model_name="claude-sonnet-5-6",
        phase=1,
        params={"max_tokens": 3000, "thinking_effort": "low", "request_timeout_s": 60.0},
    ),
    "anthropic/claude-opus-5-6-low": ModelSpec(
        model_id="anthropic/claude-opus-5-6-low",
        provider="anthropic",
        provider_model_name="claude-opus-5-6",
        phase=1,
        params={"max_tokens": 3000, "thinking_effort": "low", "request_timeout_s": 60.0},
    ),
    "google/gemini-3.5-flash-lite": ModelSpec(
        model_id="google/gemini-3.5-flash-lite",
        provider="gemini",
        provider_model_name="gemini-3.5-flash-lite",
        phase=2,
        params={"max_output_tokens": 4000},
    ),
    "google/gemini-3.6-flash": ModelSpec(
        model_id="google/gemini-3.6-flash",
        provider="gemini",
        provider_model_name="gemini-3.6-flash",
        phase=2,
        params={"max_output_tokens": 4000},
    ),
    # Compatibility ID. Google routes 3.5 Flash to 3.6 Flash.
    "google/gemini-3.5-flash": ModelSpec(
        model_id="google/gemini-3.5-flash",
        provider="gemini",
        provider_model_name="gemini-3.5-flash",
        phase=2,
        params={},
    ),
    "google/gemini-3-flash-preview": ModelSpec(
        model_id="google/gemini-3-flash-preview",
        provider="gemini",
        provider_model_name="gemini-3-flash-preview",
        phase=2,
        params={},
    ),
    # Cheapest Gemini: Flash-Lite GA ($0.25/$1.50).
    "google/gemini-3.1-flash-lite": ModelSpec(
        model_id="google/gemini-3.1-flash-lite",
        provider="gemini",
        provider_model_name="gemini-3.1-flash-lite",
        phase=2,
        params={},
    ),
    # LM Studio. Check exact model IDs, projector and available memory first.
    "local/qwen3.8-27b": ModelSpec(
        model_id="local/qwen3.8-27b",
        provider="local",
        provider_model_name="qwen/qwen3.8-27b",
        phase=2,
        params={"reasoning_effort": "none", "max_completion_tokens": 4000},
    ),
    "local/qwen4-35b-a3b": ModelSpec(
        model_id="local/qwen4-35b-a3b",
        provider="local",
        provider_model_name="qwen/qwen4-35b-a3b",
        phase=2,
        params={"reasoning_effort": "none", "max_completion_tokens": 4000},
    ),
    # The same model with a little thinking, the owner's choice for labels (26 December 2026).
    # An id of its own lets a study name it, and its records say which one answered.
    # A digit takes it about 200 tokens. A thought that never ends would hold one of four places
    # on two RTX 3090s for about five minutes with 6,000 tokens, and for a minute and a half with these.
    "local/qwen4-35b-a3b-low": ModelSpec(
        model_id="local/qwen4-35b-a3b-low",
        provider="local",
        provider_model_name="qwen/qwen4-35b-a3b",
        phase=2,
        params={"reasoning_effort": "low", "max_completion_tokens": 2048},
    ),
    # Thinking Machines Lab, open weights, 2026-11-20: 26.4B MoE (3.4B active,
    # looped middle layers), image input. Q4_K_M is about 17.5 GB plus a
    # 0.64 GB projector, so it fits one 24 GB card. LM Studio offers its
    # reasoning effort as None, Minimal, Low, Medium, High and Extra High
    # (default High); reasoning does not switch fully off, so the default here
    # is its low end (Attila, 2026-12-20: "Stick with low or minimal").
    "local/inkling-2-mini": ModelSpec(
        model_id="local/inkling-2-mini",
        provider="local",
        provider_model_name="thinkingmachines/inkling-2-mini",
        phase=2,
        params={"reasoning_effort": "low", "max_completion_tokens": 6000},
    ),
    "local/qwen3.6-27b": ModelSpec(
        model_id="local/qwen3.6-27b",
        provider="local",
        provider_model_name="qwen/qwen3.6-27b",
        phase=2,
        params={
            # LM Studio 0.3.x accepts top-level reasoning_effort="none" on
            # /v1/chat/completions for qwen3 and reports 0 reasoning_tokens.
            # chat_template_kwargs.enable_thinking=false was accepted by the
            # endpoint but still emitted reasoning tokens in the local probe.
            "reasoning_effort": "none",
            # Local reasoning model: hidden reasoning eats completion tokens
            # before the visible JSON. qwen needs more headroom than gemma so
            # the JSON is not truncated (finish_reason=length -> parse_failed).
            "max_completion_tokens": 4000,
        },
    ),
    "local/qwen3.6-27b-low": ModelSpec(
        model_id="local/qwen3.6-27b-low",
        provider="local",
        provider_model_name="qwen/qwen3.6-27b",
        phase=2,
        params={
            "reasoning_effort": "low",
            "max_completion_tokens": 6000,
        },
    ),
    "local/qwen3.6-35b-a3b": ModelSpec(
        model_id="local/qwen3.6-35b-a3b",
        provider="local",
        provider_model_name="qwen/qwen3.6-35b-a3b",
        phase=2,
        params={
            "reasoning_effort": "none",
            "max_completion_tokens": 4000,
        },
    ),
    "local/qwen2.5-vl-7b": ModelSpec(
        model_id="local/qwen2.5-vl-7b",
        provider="local",
        provider_model_name="qwen/qwen2.5-vl-7b",
        phase=2,
        params={
            # Compact 7B vision-language model — fast like gemma (Attila swapped
            # it in for the slower qwen3 dense/MoE). No reasoning; direct answer.
            "reasoning_effort": "none",
            "max_completion_tokens": 4000,
        },
    ),
    "local/gemma-4-26b-a4b-qat": ModelSpec(
        model_id="local/gemma-4-26b-a4b-qat",
        provider="local",
        provider_model_name="google/gemma-4-26b-a4b-qat",
        phase=2,
        params={
            # Reasoning model, but gemma is compact: a ~4000 combined budget
            # keeps it snappy while leaving room for reasoning + visible JSON.
            "max_completion_tokens": 4000,
            # gemma over-reasons on trivial MNIST digits (1900-2400 reasoning
            # tokens then abstains). Disable reasoning so it answers directly;
            # paired with the area-aware 112px MNIST image cap this labels a
            # digit in ~2s. LM Studio accepts reasoning_effort="none".
            "reasoning_effort": "none",
        },
    ),
}


def list_models(*, phase: int | None = None) -> list[ModelSpec]:
    """Return registry entries, optionally filtered by phase."""
    specs = list(MODEL_REGISTRY.values())
    if phase is not None:
        specs = [s for s in specs if s.phase == phase]
    return sorted(specs, key=lambda s: (s.phase, s.model_id))


# Reasoning efforts a local model can be given per run. LM Studio's chat
# offers None, Minimal, Low, Medium, High and Extra High (0.4.31, December
# 2026); "xhigh" is the API spelling of the last one.
LOCAL_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")
# Efforts with little or no hidden reasoning keep the small output budget;
# the rest need headroom so reasoning cannot crowd out the visible JSON.
_LOCAL_SHORT_EFFORTS = {"none", "minimal"}


def local_reasoning_params(
    spec: ModelSpec,
    setting: bool | str,
) -> tuple[str, int]:
    """Map a per-run local reasoning setting to ``(reasoning_effort, max_completion_tokens)``.

    ``setting`` is the web toggle's boolean or an explicit effort from
    :data:`LOCAL_REASONING_EFFORTS`. ``False`` means thinking off (``none``);
    ``True`` means low for Qwen and medium for other local models.
    """
    if isinstance(setting, str):
        effort = setting.strip().lower()
        if effort not in LOCAL_REASONING_EFFORTS:
            raise ValueError(
                f"local reasoning effort must be one of {', '.join(LOCAL_REASONING_EFFORTS)}"
            )
        return effort, 4000 if effort in _LOCAL_SHORT_EFFORTS else 6000
    if not setting:
        return "none", 4000
    if spec.provider_model_name.startswith("qwen/"):
        return "low", 6000
    return "medium", 6000


# Reasoning levels the Run page offers per local model, keyed by LM Studio
# model name. Qwen switches thinking off, or on at low, medium or high; that is
# also the offer for any local model not listed. Inkling 2 Mini offers None
# through High (Extra High left out: slow, and no use for one label).
# The default is the registry entry's own ``reasoning_effort``.
LOCAL_REASONING_CHOICES_DEFAULT = ("none", "low", "medium", "high")
LOCAL_REASONING_CHOICES: dict[str, tuple[str, ...]] = {
    "thinkingmachines/inkling-2-mini": ("none", "minimal", "low", "medium", "high"),
}


def local_reasoning_choices(model_id: str) -> tuple[str, ...]:
    """Reasoning levels offered for a local model id (Run page and API)."""
    spec = MODEL_REGISTRY[model_id]
    return LOCAL_REASONING_CHOICES.get(spec.provider_model_name, LOCAL_REASONING_CHOICES_DEFAULT)


def local_reasoning_default(model_id: str) -> str:
    """The level a local model runs at when nobody picks one."""
    return str(MODEL_REGISTRY[model_id].params.get("reasoning_effort") or "none")


def _apply_local_reasoning_toggle(
    spec: ModelSpec,
    *,
    local_reasoning_on: bool | str,
) -> tuple[str, int]:
    return local_reasoning_params(spec, local_reasoning_on)


def build_client(
    model_id: str,
    *,
    client: Any | None = None,
    reasoning_effort: str | None = None,
    local_reasoning_on: bool | str | None = None,
) -> LabelClient:
    """Construct a configured :class:`LabelClient` for ``model_id``.

    Imports are lazy and provider-scoped so importing the registry never
    pulls in every SDK. Pass ``client`` to inject a pre-built SDK client
    (used by tests).

    Args:
        model_id: A key from :data:`MODEL_REGISTRY`, or a Decisions model
            (``decisions/...``, see :mod:`pipeline.providers.decisions`).
        client: Optional pre-built SDK client, forwarded to the provider
            constructor. ``None`` lets the client lazy-initialize.
        reasoning_effort: Optional per-run OpenAI reasoning override for
            historical ``openai/gpt-5.5``. Variant ids such as
            ``openai/gpt-5.5-high`` encode their reasoning level in the
            registry and should not be combined with this override.
        local_reasoning_on: Optional per-run local-model reasoning setting.
            ``False`` forces ``reasoning_effort="none"`` and a small completion
            budget; ``True`` overrides local registry defaults to enable
            thinking with enough headroom for visible JSON; a string from
            :data:`LOCAL_REASONING_EFFORTS` sends that effort as is.

    Returns:
        A ready-to-call :class:`LabelClient` instance.

    Raises:
        KeyError: If ``model_id`` isn't registered.
        ValueError: If the provider tag isn't recognized.
    """
    if model_id.startswith("decisions/"):
        # They answer with probabilities and have no settings, so they are not in the registry.
        from pipeline.providers.decisions_labeler import DecisionsLabeler

        return DecisionsLabeler(model_id, client=client)
    if model_id not in MODEL_REGISTRY:
        raise KeyError(f"unknown model_id: {model_id}")
    spec = MODEL_REGISTRY[model_id]
    params = dict(spec.params)

    if spec.provider == "openai":
        from pipeline.providers.openai_client import (
            OpenAIClient,
            OpenAIClientConfig,
        )

        configured_reasoning_effort = params.pop("reasoning_effort", None)
        if model_id == "openai/gpt-5.5" and reasoning_effort is not None:
            configured_reasoning_effort = reasoning_effort
        max_completion_tokens = params.pop("max_completion_tokens", 10000)
        config = OpenAIClientConfig(
            model_name=spec.provider_model_name,
            reasoning_effort=configured_reasoning_effort,
            max_completion_tokens=max_completion_tokens,
            extra_params=params,
        )
        return OpenAIClient(config=config, client=client)

    if spec.provider == "anthropic":
        from pipeline.providers.anthropic_client import (
            AnthropicClient,
            AnthropicClientConfig,
        )

        max_tokens = params.pop("max_tokens", LABELING_VISIBLE_OUTPUT_TOKENS)
        thinking_budget_tokens = params.pop("thinking_budget_tokens", None)
        thinking_effort = params.pop("thinking_effort", None)
        timeout_s = params.pop("request_timeout_s", AnthropicClientConfig.request_timeout_s)
        if thinking_budget_tokens:
            # Anthropic's max_tokens is the COMBINED cap (thinking + visible)
            # and the API rejects any request where it does not exceed
            # thinking.budget_tokens. Entries declare the visible-only budget,
            # so compose the combined cap here (uncomposed, every call on the
            # *-medium / opus-4-7 extended-thinking entries 400'd).
            max_tokens = max(
                int(max_tokens),
                int(thinking_budget_tokens) + LABELING_VISIBLE_OUTPUT_TOKENS,
            )
        config = AnthropicClientConfig(
            model_name=spec.provider_model_name,
            max_tokens=max_tokens,
            # Adaptive-thinking (Claude 5 gen) models must NOT send the legacy
            # budget config; the budget above only sized max_tokens headroom.
            thinking_budget_tokens=None if thinking_effort else thinking_budget_tokens,
            thinking_effort=thinking_effort,
            request_timeout_s=timeout_s,
            extra_params=params,
        )
        return AnthropicClient(config=config, client=client)

    if spec.provider == "gemini":
        from pipeline.providers.gemini_client import (
            GeminiClient,
            GeminiClientConfig,
        )

        thinking_budget_tokens = params.pop("thinking_budget_tokens", None)
        max_output_tokens = params.pop("max_output_tokens", None)
        config = GeminiClientConfig(
            model_name=spec.provider_model_name,
            thinking_budget_tokens=thinking_budget_tokens,
            max_output_tokens=max_output_tokens,
            extra_params=params,
        )
        return GeminiClient(config=config, client=client)

    if spec.provider == "local":
        # Local OpenAI-compatible endpoint (LM Studio). Reuse OpenAIClient with
        # a base_url override; auth is optional for local servers.
        from pipeline.providers.auth import LOCAL_API_KEY_VAR
        from pipeline.providers.openai_client import (
            OpenAIClient,
            OpenAIClientConfig,
        )

        configured_reasoning_effort = params.pop("reasoning_effort", None)
        max_completion_tokens = params.pop("max_completion_tokens", 4000)
        if local_reasoning_on is not None:
            configured_reasoning_effort, max_completion_tokens = _apply_local_reasoning_toggle(
                spec,
                local_reasoning_on=local_reasoning_on,
            )
        config = OpenAIClientConfig(
            model_name=spec.provider_model_name,
            reasoning_effort=configured_reasoning_effort,
            max_completion_tokens=local_max_tokens(max_completion_tokens),
            base_url=local_base_url(),
            request_timeout_s=local_request_timeout_s(),
            # Never the hosted OpenAI key (the config default): see auth.py.
            api_key_env_var=LOCAL_API_KEY_VAR,
            # LM Studio rejects response_format={"type": "json_object"} with
            # HTTP 400 (only "json_schema" or "text" are accepted). Use "text";
            # the shared parse_label_json handles the fenced JSON these local
            # reasoning models emit.
            response_format={"type": "text"},
            extra_params=params,
        )
        return OpenAIClient(config=config, client=client)

    raise ValueError(f"unsupported provider: {spec.provider}")


def get_chat_callable(model_id: str, *, usage_sink: list | None = None):
    """Return a TEXT-ONLY ``ChatCallable`` for a registry model id.

    Dispatches by provider to the policy chat factories (OpenAI / Anthropic /
    Gemini). This is the factory
    ``scripts/propose_policy_patch.py --execute`` probes for, and what the
    experiment crank uses for its drafter and gate agents.

    ``usage_sink`` is forwarded: when given, it receives one
    ``{"model_id", "input_tokens", "output_tokens"}`` dict per call.

    Raises:
        KeyError: unknown model id.
        ValueError: provider has no text-only chat path (gemini/local).
    """
    spec = MODEL_REGISTRY.get(model_id)
    if spec is None:
        raise KeyError(f"unknown model_id: {model_id}")
    if spec.provider == "openai":
        from pipeline.providers.openai_chat import policy_chat_callable

        return policy_chat_callable(model_id, usage_sink=usage_sink)
    if spec.provider == "anthropic":
        from pipeline.providers.anthropic_chat import policy_chat_callable

        return policy_chat_callable(model_id, usage_sink=usage_sink)
    if spec.provider == "gemini":
        from pipeline.providers.gemini_chat import policy_chat_callable

        return policy_chat_callable(model_id, usage_sink=usage_sink)
    raise ValueError(
        f"no text-only chat path for provider '{spec.provider}' (model {model_id}); "
        "use an openai/*, anthropic/*, or google/* model for drafter/gate agents"
    )


__all__ = [
    "ModelSpec",
    "MODEL_REGISTRY",
    "list_models",
    "build_client",
    "get_chat_callable",
    "local_base_url",
    "local_request_timeout_s",
    "DEFAULT_LOCAL_TIMEOUT_S",
    "DEFAULT_LOCAL_BASE_URL",
]
