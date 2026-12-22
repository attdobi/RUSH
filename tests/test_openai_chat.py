from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import openai

from pipeline.providers import auth
from pipeline.providers.openai_chat import policy_chat_callable


class _FakeCompletions:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"files": []}'))],
            usage=SimpleNamespace(
                prompt_tokens=123,
                completion_tokens=45,
                prompt_tokens_details=SimpleNamespace(cached_tokens=100),
            ),
        )


class _FakeChat:
    def __init__(self) -> None:
        self.completions = _FakeCompletions()


class _FakeOpenAI:
    instances: list["_FakeOpenAI"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.chat = _FakeChat()
        self.__class__.instances.append(self)


def test_openai_policy_chat_callable_maps_json_request_without_live_call(monkeypatch: Any) -> None:
    _FakeOpenAI.instances.clear()
    auth.reset_for_tests()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    chat = policy_chat_callable("openai/gpt-5.5")
    assert _FakeOpenAI.instances == []  # factory is lazy

    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "draft a policy"},
    ]
    out = chat(messages, model_id="openai/gpt-5.5", reasoning_effort="high")

    assert out == '{"files": []}'
    assert len(_FakeOpenAI.instances) == 1
    assert _FakeOpenAI.instances[0].kwargs["api_key"] == "test-key"
    call = _FakeOpenAI.instances[0].chat.completions.calls[0]
    assert call["model"] == "gpt-5.5"
    assert call["messages"] == messages
    assert call["response_format"] == {"type": "json_object"}
    assert call["reasoning_effort"] == "high"
    assert call["max_completion_tokens"] == 25_000


def test_openai_usage_sink_carries_cached_tokens(monkeypatch: Any) -> None:
    """The drafter/gate cost ledger needs the cached share to discount it."""
    _FakeOpenAI.instances.clear()
    auth.reset_for_tests()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    sink: list[dict[str, Any]] = []
    chat = policy_chat_callable("openai/gpt-5.5", usage_sink=sink)
    chat([{"role": "user", "content": "draft"}], model_id="openai/gpt-5.5")

    assert sink == [
        {
            "model_id": "openai/gpt-5.5",
            "input_tokens": 123,
            "output_tokens": 45,
            "cached_input_tokens": 100,
            "reasoning_effort": "high",
            "reasoning_tokens": None,
            "finish_reason": None,
        }
    ]


class _ReasoningCompletions(_FakeCompletions):
    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"),
                                     finish_reason="stop")],
            usage=SimpleNamespace(
                prompt_tokens=900, completion_tokens=700,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=512),
            ),
        )


def test_openai_usage_records_reasoning_tokens_and_effort_override(monkeypatch: Any) -> None:
    """Drafter review fix F: the ledger shows whether the drafter reasoned,
    and --drafter-effort can override the effort an id's suffix pins."""
    _FakeOpenAI.instances.clear()
    auth.reset_for_tests()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    monkeypatch.setattr(_FakeChat, "__init__",
                        lambda self: setattr(self, "completions", _ReasoningCompletions()))

    sink: list[dict[str, Any]] = []
    model = "openai/gpt-6.3-astra-medium"
    chat = policy_chat_callable(model, usage_sink=sink)
    chat([{"role": "user", "content": "draft"}], model_id=model, reasoning_effort="high")
    chat([{"role": "user", "content": "draft"}], model_id=model, reasoning_effort="high",
         reasoning_effort_override="xhigh")

    calls = _FakeOpenAI.instances[0].chat.completions.calls
    assert [c["reasoning_effort"] for c in calls] == ["medium", "xhigh"]
    assert [row["reasoning_effort"] for row in sink] == ["medium", "xhigh"]
    assert sink[0]["reasoning_tokens"] == 512 and sink[0]["finish_reason"] == "stop"
