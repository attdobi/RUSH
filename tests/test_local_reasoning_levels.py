"""Reasoning levels for local models: registry, Run page and API agree.

Attila (2026-12-20): thinking off by default, with a level picker. Qwen offers
off, low, medium and high; Inkling 2 Mini cannot switch reasoning fully off
and offers none through high, starting at its low end.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from pipeline.providers.registry import (
    LOCAL_REASONING_CHOICES_DEFAULT,
    MODEL_REGISTRY,
    local_reasoning_choices,
    local_reasoning_default,
)
from pipeline.web._safety import APIError, _validate_local_reasoning

ROOT = Path(__file__).resolve().parents[1]


def _js_levels() -> dict:
    text = (ROOT / "web" / "run-trigger.js").read_text(encoding="utf-8")
    match = re.search(
        r"/\* local-reasoning-levels:start \*/(.*?)/\* local-reasoning-levels:end \*/",
        text,
        re.S,
    )
    assert match, "LOCAL_REASONING_LEVELS markers missing from web/run-trigger.js"
    return json.loads(match.group(1))


def _registry_levels() -> dict:
    out = {}
    for model_id, spec in sorted(MODEL_REGISTRY.items()):
        if spec.provider != "local":
            continue
        default = local_reasoning_default(model_id)
        choices = local_reasoning_choices(model_id)
        assert default in choices, model_id
        if default == "none" and choices == LOCAL_REASONING_CHOICES_DEFAULT:
            continue
        out[model_id] = {"default": default, "choices": list(choices)}
    return out


def test_run_page_levels_match_the_registry() -> None:
    assert _js_levels() == _registry_levels()


def test_defaults_thinking_off_for_qwen_and_low_end_for_inkling() -> None:
    assert local_reasoning_default("local/qwen3.8-27b") == "none"
    assert local_reasoning_choices("local/qwen3.8-27b") == ("none", "low", "medium", "high")
    inkling = local_reasoning_choices("local/inkling-2-mini")
    assert inkling == ("none", "minimal", "low", "medium", "high")
    assert local_reasoning_default("local/inkling-2-mini") in {"minimal", "low"}


def test_api_accepts_a_level_the_model_offers_and_the_old_booleans() -> None:
    out = _validate_local_reasoning({
        "local_reasoning": {
            "local/inkling-2-mini": "minimal",
            "local/qwen3.8-27b": "none",
            "local/gemma-4-26b-a4b-qat": True,
        }
    })
    assert out == {
        "local/inkling-2-mini": "minimal",
        "local/qwen3.8-27b": "none",
        "local/gemma-4-26b-a4b-qat": True,
    }


@pytest.mark.parametrize("value", ["minimal", "xhigh", "on", "", 3])
def test_api_rejects_a_level_qwen_does_not_offer(value) -> None:
    with pytest.raises(APIError) as excinfo:
        _validate_local_reasoning({"local_reasoning": {"local/qwen3.8-27b": value}})
    assert excinfo.value.status == 400
    assert excinfo.value.details["field"] == "local_reasoning"
