"""Gemini client: one SDK client under concurrent first calls, a request
timeout, and retries on httpx transport errors. No live calls."""
from __future__ import annotations

import threading
import time

import httpx
import pytest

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
