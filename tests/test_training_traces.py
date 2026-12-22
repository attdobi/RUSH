"""Offline checks for the read-only, authenticated training gallery."""
from __future__ import annotations

import base64
from io import BytesIO

import pytest

from pipeline.web import training_traces


def _basic(user="test-reader", password="test:pass"):
    token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    return f"Basic {token}"


class _Handler:
    def __init__(self, query, auth):
        self.path = "/api/training-traces?" + query
        self.headers = {"Authorization": auth} if auth is not None else {}
        self.wfile = BytesIO()
        self.response_headers = {}

    def send_response(self, status):
        self.status = status

    def send_header(self, name, value):
        self.response_headers[name] = value

    def end_headers(self):
        pass


@pytest.fixture(autouse=True)
def gallery(monkeypatch, tmp_path):
    monkeypatch.setenv("RUSH_DOWNLOAD_USER", "test-reader")
    monkeypatch.setenv("RUSH_DOWNLOAD_PASS", "test:pass")
    monkeypatch.setattr(training_traces, "TRACE_HOME", tmp_path)
    for study, filename in training_traces.FILES.items():
        (tmp_path / filename).write_bytes(f'{{"study":"{study}"}}'.encode())


def _get(query="study=genai", auth=_basic()):
    handler = _Handler(query, auth)
    training_traces.serve(handler)
    headers = handler.response_headers
    body = handler.wfile.getvalue()
    assert headers["Cache-Control"] == "private, no-store"
    assert headers["Vary"] == "Authorization"
    assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Content-Type"].startswith("application/json")
    assert int(headers["Content-Length"]) == len(body)
    return handler.status, body


@pytest.mark.parametrize("study", ["genai", "mnist", "tree"])
def test_serves_only_requested_training_gallery(study):
    assert _get(f"study={study}") == (200, f'{{"study":"{study}"}}'.encode())


@pytest.mark.parametrize("auth", [
    None, "Bearer invalid", "Basic %%%", "Basic Zm9v", _basic(user="wrong"), _basic(password="wrong"),
])
def test_rejects_invalid_login_before_examining_query(auth):
    assert _get(auth=auth) == (401, b"{}")
    assert _get("study=unknown", auth=auth) == (401, b"{}")


@pytest.mark.parametrize("key", ["RUSH_DOWNLOAD_USER", "RUSH_DOWNLOAD_PASS"])
def test_disabled_without_complete_configuration(monkeypatch, key):
    monkeypatch.delenv(key)
    assert _get() == (401, b"{}")
    monkeypatch.setenv(key, "")
    assert _get() == (401, b"{}")


@pytest.mark.parametrize("query", [
    "", "study=", "study=benchmark", "study=..%2Fother", "study=genai&study=tree",
    "study=mnist&study=mnist", "study=genai&path=other",
])
def test_rejects_unlisted_or_ambiguous_query(query):
    assert _get(query) == (400, b"{}")


def test_missing_file_and_symlink_return_no_data(tmp_path):
    path = tmp_path / training_traces.FILES["genai"]
    path.unlink()
    assert _get() == (404, b"{}")
    path.symlink_to(tmp_path / training_traces.FILES["mnist"])
    assert _get() == (404, b"{}")
