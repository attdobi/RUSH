"""Chat-callable factory for policy proposal drafting with OpenAI.

The OpenAI SDK is imported and instantiated lazily by the returned callable, so
importing this module never performs authentication or network setup.
"""
from __future__ import annotations

import logging
from typing import Any

from pipeline.policy_iterator import ChatCallable
from pipeline.providers import auth
from pipeline.providers.registry import MODEL_REGISTRY
from pipeline.providers.openai_client import OpenAIClient


# Policy DRAFTING is a different workload than image LABELING: proposals can be
# long, so this path keeps a generous combined budget and intentionally does NOT
# inherit the (much lower) per-model labeling max_completion_tokens caps. Hidden
# reasoning counts against it. OpenAI advises to leave 25,000 for a reasoning
# model, or a reply can end before its first visible word.
_DEFAULT_MAX_COMPLETION_TOKENS = 25_000
logger = logging.getLogger(__name__)


def _spec_for(model_id: str) -> tuple[str, int]:
    spec = MODEL_REGISTRY.get(model_id)
    if spec is None:
        raise KeyError(f"unknown model_id: {model_id}")
    if spec.provider != "openai":
        raise ValueError(f"model_id is not OpenAI-backed: {model_id}")
    # Floor the labeling cap up to the policy-drafting budget so shrinking the
    # labeling caps never truncates policy generation.
    labeling_cap = int(spec.params.get("max_completion_tokens", _DEFAULT_MAX_COMPLETION_TOKENS))
    return spec.provider_model_name, max(labeling_cap, _DEFAULT_MAX_COMPLETION_TOKENS)


_EFFORT_SUFFIXES = ("low", "medium", "high", "xhigh")


def _effective_effort(model_id: str, requested: str) -> str:
    """Honor the effort encoded in an effort-suffixed model id.

    ``openai/gpt-5.5-low`` MEANS low reasoning effort — callers that pass a
    generic default (e.g. policy drafting's ``reasoning_effort="high"``)
    must not silently promote it. Non-suffixed ids keep the caller's choice.
    """
    tail = model_id.rsplit("-", 1)[-1]
    if tail in _EFFORT_SUFFIXES:
        spec = MODEL_REGISTRY.get(model_id)
        if spec is not None and spec.params.get("reasoning_effort"):
            return str(spec.params["reasoning_effort"])
        return tail
    return requested


def _extract_reasoning_tokens(response: Any) -> int | None:
    """``usage.completion_tokens_details.reasoning_tokens`` (part of the output
    total), or None when the API does not report it."""
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return None
    details = getattr(usage, "completion_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
    if details is None:
        return None
    value = getattr(details, "reasoning_tokens", None)
    if value is None and isinstance(details, dict):
        value = details.get("reasoning_tokens")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _extract_finish_reason(response: Any) -> str | None:
    try:
        reason = response.choices[0].finish_reason
    except (AttributeError, IndexError, TypeError):
        try:
            reason = response["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            return None
    return None if reason is None else str(reason)


def _extract_text(response: Any) -> str:
    try:
        content = response.choices[0].message.content
    except AttributeError:
        content = response["choices"][0].get("message", {}).get("content", "")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return "" if content is None else str(content)


def policy_chat_callable(
    model_id: str,
    *,
    usage_sink: list[dict[str, Any]] | None = None,
) -> ChatCallable:
    """Return ``chat(messages, *, model_id, reasoning_effort='high', **_) -> str``.

    Messages are forwarded directly to OpenAI's chat-completions endpoint with
    ``response_format={"type": "json_object"}`` to keep policy proposal parsing
    deterministic.

    ``usage_sink``, when given, receives one ``{"model_id", "input_tokens",
    "output_tokens"}`` dict per call — the hook cost-accounted callers (the
    experiment crank's drafter/gate agents) use to ledger text-only spend,
    which is otherwise only logged.
    """
    default_model_name, default_max_completion_tokens = _spec_for(model_id)
    client_holder: dict[str, Any] = {}

    def _ensure_client() -> Any:
        if "client" not in client_holder:
            from openai import OpenAI  # type: ignore[import-not-found]

            client_holder["client"] = OpenAI(api_key=auth.get_secret(auth.OPENAI_API_KEY_VAR))
        return client_holder["client"]

    def chat(
        messages: list[dict[str, Any]],
        *,
        model_id: str = model_id,
        reasoning_effort: str = "high",
        prompt_cache_key: str | None = None,
        reasoning_effort_override: str | None = None,
        **_: Any,
    ) -> str:
        provider_model_name = default_model_name
        max_completion_tokens = default_max_completion_tokens
        if model_id != policy_chat_callable_model_id:
            provider_model_name, max_completion_tokens = _spec_for(model_id)

        params: dict[str, Any] = {
            "model": provider_model_name,
            "messages": messages,
            "response_format": {"type": "json_object"},
            # An explicit override (the experiment's --drafter-effort) wins over
            # the effort an id's suffix pins; persistence ids stay unchanged.
            "reasoning_effort": (reasoning_effort_override
                                 or _effective_effort(model_id, reasoning_effort)),
            "max_completion_tokens": max_completion_tokens,
        }
        if prompt_cache_key:
            # Routing hint for OpenAI's automatic prefix caching: same key ->
            # same cache shard, so repeat drafter/gate calls sharing a prefix
            # (system prompt, policy bundle) actually hit. Via extra_body so
            # older SDKs without the typed kwarg still forward it.
            params["extra_body"] = {"prompt_cache_key": prompt_cache_key}
        response = _ensure_client().chat.completions.create(**params)
        input_tokens, output_tokens = OpenAIClient._extract_usage_tokens(response)
        if usage_sink is not None:
            usage = {
                "model_id": model_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_input_tokens": OpenAIClient._extract_cached_tokens(response),
                # Drafter review 2026-12-20 (fix F): whether the drafter
                # reasons at all was unverified, so record what was asked for
                # and what the API reports.
                "reasoning_effort": params["reasoning_effort"],
                "reasoning_tokens": _extract_reasoning_tokens(response),
                "finish_reason": _extract_finish_reason(response),
            }
            writes = OpenAIClient._extract_cached_tokens(response, "cache_write_tokens")
            if writes is not None:
                usage["cache_creation_input_tokens"] = writes
            usage_sink.append(usage)
        if input_tokens is None and output_tokens is None:
            logger.info("usage_unknown for %s", model_id)
        else:
            logger.info(
                "openai_policy_usage model_id=%s input_tokens=%s output_tokens=%s",
                model_id,
                input_tokens,
                output_tokens,
            )
        return _extract_text(response)

    policy_chat_callable_model_id = model_id
    return chat


__all__ = ["policy_chat_callable"]
