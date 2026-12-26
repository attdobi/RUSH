"""Shared provider request configuration.

This module is the single source of truth for default labeling generation
temperature across provider clients and runner manifests.
"""

from __future__ import annotations

LABELING_TEMPERATURE: float = 0.1

# Target VISIBLE-output ceiling for provider APIs that expose a clean output cap
# separate from hidden reasoning (Anthropic max_tokens, Gemini max_output_tokens).
# The justification prompt caps at <=300 words (~400 tokens), so 1000 visible
# tokens comfortably fits the JSON + justification without truncation. Anthropic
# max_tokens / Gemini max_output_tokens visible backstops are raised to 1000
# (Attila's call, reasoning-safe).
#
# NOTE: OpenAI Chat Completions only exposes max_completion_tokens, which is a
# COMBINED budget (hidden reasoning + visible JSON). Those registry entries set
# their own higher max_completion_tokens and do NOT use this visible-only cap,
# so lowering this value never truncates OpenAI reasoning.
LABELING_VISIBLE_OUTPUT_TOKENS: int = 1000


def resolve_temperature(model_id: str, override: float | None = None) -> float | None:
    """Return the temperature to use for a labeling request.

    Omit deprecated Gemini sampling controls even with an explicit override.
    A Decisions model has no temperature at all.
    Other models keep their explicit override or model-specific default.
    """
    if model_id.startswith("decisions/"):  # These take no such setting.
        return None
    bare_model_id = model_id.split("/", 1)[-1]
    # This includes the older Flash alias that routes to Gemini 3.6.
    # https://aistudio.google.com/docs/whats-new-gemini-3.6#sampling-parameter-deprecation
    if bare_model_id.startswith((
        "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.8-flash",
        "gemini-4-", "gemini-helium", "claude-fable-5",
    )):
        return None
    if override is not None:
        return override

    if bare_model_id.startswith((
        "gpt-5.", "gpt-6", "claude-opus-4-7", "claude-opus-5",
        "claude-haiku-5", "claude-sonnet-5",
    )):
        return None
    return LABELING_TEMPERATURE


__all__ = ["LABELING_TEMPERATURE", "LABELING_VISIBLE_OUTPUT_TOKENS", "resolve_temperature"]
