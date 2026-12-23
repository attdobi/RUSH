"""Provider clients: one SDK client under concurrent first calls, no SDK retries under
RUSH's own loop, a Gemini request timeout and transport retries. No live calls."""
from __future__ import annotations

import threading
import time

import httpx
import pytest

from pipeline.providers import connections
from pipeline.providers.gemini_client import GeminiClient, GeminiClientConfig


def _client(monkeypatch: pytest.MonkeyPatch, built: list[dict]) -> GeminiClient:
    from google import genai

    class _FakeSdkClient:
        def __init__(self, **kwargs):
            time.sleep(0.02)  # widen the window in which a second thread could build
            built.append(kwargs)

    monkeypatch.setattr(genai, "Client", _FakeSdkClient)
    monkeypatch.setattr("pipeline.providers.auth.get_secret", lambda _name: "test-key")
    return GeminiClient(config=GeminiClientConfig(model_name="gemini-3.1-flash-lite"))


def test_concurrent_first_calls_build_one_sdk_client(monkeypatch):
    built: list[dict] = []
    client = _client(monkeypatch, built)
    barrier = threading.Barrier(16)
    seen: list[object] = []

    def _first_call() -> None:
        barrier.wait()
        seen.append(client._ensure_client())  # noqa: SLF001

    threads = [threading.Thread(target=_first_call) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1
    assert len({id(c) for c in seen}) == 1


def test_sdk_client_gets_the_request_timeout_in_milliseconds(monkeypatch):
    built: list[dict] = []
    client = _client(monkeypatch, built)
    client._ensure_client()  # noqa: SLF001
    assert built[0]["http_options"].timeout == int(client.config.request_timeout_s * 1000)
    assert built[0]["http_options"].client_args["limits"].max_keepalive_connections == connections.KEPT_OPEN


@pytest.mark.parametrize("exc", [
    httpx.ConnectError("refused"),
    httpx.ReadError("reset"),
    httpx.WriteError("broken pipe"),
    httpx.RemoteProtocolError("server disconnected"),
    httpx.ReadTimeout("slow"),
])
def test_transport_errors_are_retried(exc):
    assert GeminiClient._is_retryable(exc)  # noqa: SLF001


def test_other_errors_are_not_retried():
    assert not GeminiClient._is_retryable(ValueError("bad json"))  # noqa: SLF001


@pytest.mark.parametrize("module_name,sdk_attr,cls_name,config_name,model", [
    ("pipeline.providers.openai_client", "openai.OpenAI", "OpenAIClient", "OpenAIClientConfig",
     "gpt-6-luna"),
    ("pipeline.providers.anthropic_client", "anthropic.Anthropic", "AnthropicClient",
     "AnthropicClientConfig", "claude-haiku-5-5"),
])
def test_hosted_clients_build_once_without_sdk_retries(monkeypatch, module_name, sdk_attr,
                                                      cls_name, config_name, model):
    import importlib

    module = importlib.import_module(module_name)
    built: list[dict] = []

    class _FakeSdk:
        def __init__(self, **kwargs):
            time.sleep(0.02)
            built.append(kwargs)

    sdk_module, sdk_name = sdk_attr.split(".")
    monkeypatch.setattr(importlib.import_module(sdk_module), sdk_name, _FakeSdk)
    monkeypatch.setattr("pipeline.providers.auth.get_secret", lambda *_a, **_k: "test-key")
    client = getattr(module, cls_name)(config=getattr(module, config_name)(model_name=model))
    barrier = threading.Barrier(8)

    def _first_call() -> None:
        barrier.wait()
        client._ensure_client()  # noqa: SLF001

    threads = [threading.Thread(target=_first_call) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1
    assert built[0]["max_retries"] == 0
    assert built[0]["http_client"]._transport._pool._max_keepalive_connections == connections.KEPT_OPEN  # noqa: SLF001
