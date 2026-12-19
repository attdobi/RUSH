from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Default init = the cheapest judge per provider (Attila's 2026-07-06 rule,
# reapplied to the December 2026 catalog): gpt-6-luna-low,
# claude-haiku-5-5-low and gemini-3.1-flash-lite.
# The Gemini slot moved twice in two days. The build that went live on
# 18 December checked gemini-helium-low, which Attila called far too pricey
# for a default. He first picked gemini-3.5-flash-lite, then on 2026-12-19
# asked for gemini-3.1-flash-lite, "the bare minimum to start testing". It is
# also the July Gemini default. Google shuts it down on 2027-05-07 and names
# 3.5 Flash-Lite as the successor, so both stay in the picker, with Helium.
# Attila 2026-07-07 dropped Haiku 4.5 for cost. Haiku 5.5 lists at a tenth of
# that rate, so the Anthropic slot is back. The local pair is opt-in because
# it needs LM Studio. The other July picks stay selectable for replays.
EXPECTED_DEFAULT_CHECKED = {
    "openai/gpt-6-luna-low",
    "anthropic/claude-haiku-5-5-low",
    "google/gemini-3.1-flash-lite",
}

# July defaults that are no longer checked. Gemini 3.1 Flash-Lite was the
# fourth and is checked again.
JULY_DEFAULTS = {
    "openai/gpt-5.4-mini-low",
    "local/qwen2.5-vl-7b",
    "local/gemma-4-26b-a4b-qat",
}

GEMINI_ALTERNATIVES = {
    "google/gemini-3.5-flash-lite",
    "google/gemini-helium-low",
}

UNCHECKED_REASONING_VARIANTS = {
    "openai/gpt-5.5-xhigh",
    "openai/gpt-5.5-high",
    "openai/gpt-5.5-medium",
    "openai/gpt-5.4-mini-xhigh",
    "openai/gpt-5.4-mini-high",
    "openai/gpt-5.4-mini-medium",
    "anthropic/claude-sonnet-5-medium",
    "anthropic/claude-haiku-4-5-medium",
    "openai/gpt-6.2-sol-medium",
    "openai/gpt-6.3-astra-medium",
    "anthropic/claude-fable-5-2-high",
    "google/gemini-4-neon-medium",
    "google/gemini-4-carbon-medium",
}

NEW_PANEL_IDS = {
    "openai/gpt-6.1-terra-low",
    "google/gemini-helium-low",
    "google/gemini-3.8-flash-low",
    "openai/gpt-5.5-medium",
    "openai/gpt-5.4-mini-medium",
    "anthropic/claude-sonnet-5-low",
    "anthropic/claude-sonnet-5-medium",
    "anthropic/claude-haiku-4-5-low",
    "anthropic/claude-haiku-4-5-medium",
}


def _extract_model_groups() -> str:
    text = (_REPO_ROOT / "web" / "run-trigger.js").read_text(encoding="utf-8")
    start = text.index("const MODEL_LIST = [")
    body = text[start:]
    depth = 0
    for i, ch in enumerate(body):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return body[body.index("[") : i + 1]
    raise AssertionError("Could not parse MODEL_LIST")


def _panel_entries() -> dict[str, bool]:
    body = _extract_model_groups()
    entry_re = re.compile(
        r"\{\s*id:\s*'([^']+)'\s*,\s*checked:\s*(true|false)\b[^}]*\}"
    )
    return {model_id: checked == "true" for model_id, checked in entry_re.findall(body)}


def test_run_trigger_default_panel_is_diverse_low_reasoning() -> None:
    entries = _panel_entries()

    assert {model_id for model_id, checked in entries.items() if checked} == EXPECTED_DEFAULT_CHECKED
    assert NEW_PANEL_IDS <= set(entries)
    assert JULY_DEFAULTS | GEMINI_ALTERNATIVES <= set(entries)
    assert not any(entries[model_id] for model_id in JULY_DEFAULTS | GEMINI_ALTERNATIVES)
    assert "anthropic/claude-sonnet-5" not in entries
    assert "anthropic/claude-haiku-4-5" not in entries

    missing_variants = UNCHECKED_REASONING_VARIANTS - set(entries)
    assert not missing_variants
    assert {model_id for model_id in UNCHECKED_REASONING_VARIANTS if entries[model_id]} == set()
