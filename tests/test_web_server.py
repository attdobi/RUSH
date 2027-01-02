from __future__ import annotations

import gzip
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from pipeline.web._safety import (
    APIError,
    LAUNCH_CODE_ENV,
    safe_static_path,
    validate_cascade_payload,
    validate_start_payload,
)
from pipeline.web import server as web_server_module
from pipeline.web.handlers_runs import send_json
from pipeline.web.server import RushHTTPServer, RushWebRequestHandler, create_server


_VALID = {
    "models": ["openai/gpt-5.5"],
    "split": "dev_golden",
    "limit": 1,
    "policy_version": "v0.1",
    "mode": "cold_start",
    "allow_spend": True,
    "concurrency": 1,
}

_VALID_CASCADE = {
    "models": ["openai/gpt-5.4-mini-low", "anthropic/claude-haiku-4-5-low"],
    "escalate_models": ["anthropic/claude-sonnet-5-medium"],
    "split": "dev_golden",
    "limit": 20,
    "policy_version": "v0.1",
    "mode": "cold_start",
    "allow_spend": True,
    "concurrency": 2,
}


def test_validate_cascade_payload_accepts_two_tier_request() -> None:
    normalized = validate_cascade_payload(dict(_VALID_CASCADE))

    assert normalized["models"] == [
        "openai/gpt-5.4-mini-low",
        "anthropic/claude-haiku-4-5-low",
    ]
    assert normalized["escalate_models"] == ["anthropic/claude-sonnet-5-medium"]
    assert normalized["limit"] == 20


def test_validate_cascade_payload_requires_escalate_models() -> None:
    payload = dict(_VALID_CASCADE)
    payload.pop("escalate_models")

    with pytest.raises(APIError) as excinfo:
        validate_cascade_payload(payload)
    assert excinfo.value.status == 400


def test_validate_cascade_payload_rejects_unknown_escalate_model() -> None:
    payload = dict(_VALID_CASCADE)
    payload["escalate_models"] = ["nope/not-a-model"]

    with pytest.raises(APIError) as excinfo:
        validate_cascade_payload(payload)
    assert excinfo.value.code == "unknown_model_id"


def test_validate_cascade_payload_rejects_single_cheap_model() -> None:
    payload = dict(_VALID_CASCADE)
    payload["models"] = ["openai/gpt-5.4-mini-low"]

    with pytest.raises(APIError) as excinfo:
        validate_cascade_payload(payload)
    assert excinfo.value.status == 400
    assert "consensus" in excinfo.value.message


def test_validate_cascade_payload_rejects_sample_ids() -> None:
    payload = dict(_VALID_CASCADE)
    payload["limit"] = None
    payload["sample_ids"] = "train_00001,train_00002"

    with pytest.raises(APIError) as excinfo:
        validate_cascade_payload(payload)
    assert excinfo.value.status == 400
    assert "sample_ids" in excinfo.value.message


@pytest.fixture
def web_server(tmp_path: Path):
    (tmp_path / "data" / "runs").mkdir(parents=True)
    server = create_server(host="127.0.0.1", port=0, repo_root=tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def _post_json(server, path: str, payload: dict) -> tuple[int, dict]:
    host, port = server.server_address
    conn = http.client.HTTPConnection(host, port, timeout=2)
    body = json.dumps(payload).encode("utf-8")
    conn.request(
        "POST",
        path,
        body=body,
        headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
    )
    response = conn.getresponse()
    raw = response.read()
    conn.close()
    return response.status, json.loads(raw.decode("utf-8"))


def test_long_text_goes_out_packed_to_those_who_can_read_it(web_server, tmp_path: Path) -> None:
    web = tmp_path / "web"
    web.mkdir()
    page = '<meta charset="utf-8" />' + "<p>Hello</p>" * 500
    (web / "index.html").write_text(page, encoding="utf-8")
    (web / "lab.js").write_text("const a = 1;\n" * 500, encoding="utf-8")
    (web / "tiny.js").write_text("const a = 1;", encoding="utf-8")
    for n in range(20):
        run = tmp_path / f"data/studies/study-20261223T0000{n:02d}-abcdef/study.json"
        run.parent.mkdir(parents=True)
        run.write_text(json.dumps({"live": True, "study": "digits", "status": "completed", "steps": []}), encoding="utf-8")
    answers = tmp_path / "data/runs/r1/scoring/misalignment.json"
    answers.parent.mkdir(parents=True)
    answers.write_text(json.dumps([{"image": str(tmp_path / "a.png")}] * 500), encoding="utf-8")

    def ask(path: str, method: str = "GET", **headers: str):
        conn = http.client.HTTPConnection(*web_server.server_address, timeout=5)
        conn.request(method, path, headers={name.replace("_", "-"): value for name, value in headers.items()})
        response = conn.getresponse()
        body = response.read()
        conn.close()
        return response, body

    for path in ("/api/studies", "/web/", "/web/lab.js", "/data/runs/r1/scoring/misalignment.json"):
        plain, whole = ask(path)
        assert plain.status == 200 and plain.getheader("Content-Encoding") is None
        assert str(tmp_path).encode() not in whole  # Also packed, no folder of this host goes out.
        assert ask(path, Accept_Encoding="gzip;q=0")[0].getheader("Content-Encoding") is None
        packed, body = ask(path, Accept_Encoding="br, gzip")
        assert (packed.status, packed.getheader("Content-Encoding"), packed.getheader("Vary")) == (200, "gzip", "Accept-Encoding")
        assert int(packed.getheader("Content-Length")) == len(body) < len(whole) / 2
        assert packed.getheader("Content-Type") == plain.getheader("Content-Type")
        assert packed.getheader("Cache-Control") == plain.getheader("Cache-Control")
        assert gzip.decompress(body) == whole
    head, body = ask("/web/lab.js", "HEAD", Accept_Encoding="gzip")
    assert head.getheader("Content-Encoding") == "gzip" and body == b""
    since = head.getheader("Last-Modified")
    assert ask("/web/lab.js", Accept_Encoding="gzip", If_Modified_Since=since)[0].status == 304
    assert ask("/web/tiny.js", Accept_Encoding="gzip")[0].getheader("Content-Encoding") is None


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda p: p.update({"models": ["unknown/model"]}), "unknown_model_id"),
        (lambda p: p.pop("allow_spend"), "validation_error"),
        (lambda p: p.update({"split": "holdout"}), "validation_error"),
        (lambda p: p.update({"policy_version": "version-1"}), "validation_error"),
        (lambda p: p.update({"concurrency": 5}), "validation_error"),
        (lambda p: p.pop("limit"), "validation_error"),
    ],
)
def test_post_start_rejects_invalid_payloads(web_server, mutate, code: str) -> None:
    payload = dict(_VALID)
    mutate(payload)
    payload["launch_pin"] = os.environ[LAUNCH_CODE_ENV]
    status, data = _post_json(web_server, "/api/runs/start", payload)
    assert status == 400
    assert data["error"]["code"] == code


# Every route that writes or spends. The check sits ahead of the routes, so the
# unknown address at the end is refused the same way.
_POST_PATHS = [
    "/api/runs/start",
    "/api/runs/start-cascade",
    "/api/runs/run-1/cancel",
    "/api/runs/run-1/score",
    "/api/runs/run-1/compute-now",
    "/api/experiments/start",
    "/api/experiments/exp-1/review",
    "/api/genai/splits/mint",
    "/api/adjudication/review",
    "/api/policy/propose-diff",
    "/api/policy/propose-diff?async=1",
    "/api/policy/cold-start",
    "/api/policy/grow-batch",
    "/api/policy/build-pdf",
    "/api/policy/proposals/p-1/accept",
    "/api/policy/proposals/p-1/reject",
    "/api/not-a-route",
]


@pytest.mark.parametrize("path", _POST_PATHS)
def test_every_post_needs_the_launch_code(web_server, monkeypatch, path: str) -> None:
    for payload, code in (
        ({}, "launch_pin_required"),
        ({"launch_pin": " "}, "launch_pin_required"),
        ({"launch_pin": 123456789012}, "launch_pin_required"),
        ({"launch_pin": "not-the-launch-code"}, "launch_pin_invalid"),
    ):
        status, data = _post_json(web_server, path, payload)
        assert (status, data["error"]["code"]) == (403, code)

    # No code set, or one short enough to guess: nobody can start or save.
    for configured in (None, "", "123456"):
        if configured is None:
            monkeypatch.delenv(LAUNCH_CODE_ENV)
        else:
            monkeypatch.setenv(LAUNCH_CODE_ENV, configured)
        status, data = _post_json(web_server, path, {"launch_pin": configured or ""})
        assert (status, data["error"]["code"]) == (503, "launch_code_not_set")


def test_the_launch_code_never_reaches_a_handler(web_server, monkeypatch) -> None:
    from pipeline.web import handlers_policy

    seen: list[dict] = []
    monkeypatch.setattr(handlers_policy, "handle_cold_start",
                        lambda _root, body: (seen.append(body), (200, {"ok": True}))[1])
    status, _data = _post_json(web_server, "/api/policy/cold-start",
                               {"task_description": "x", "launch_pin": os.environ[LAUNCH_CODE_ENV]})
    assert status == 200
    assert seen == [{"task_description": "x"}]


def test_validate_start_payload_allows_missing_reasoning_effort_with_variants() -> None:
    payload = dict(_VALID)
    payload["models"] = ["openai/gpt-5.5-xhigh", "openai/gpt-5.4-mini-high"]

    normalized = validate_start_payload(payload)

    assert normalized["models"] == ["openai/gpt-5.5-xhigh", "openai/gpt-5.4-mini-high"]
    assert normalized["reasoning_effort"] is None


def test_validate_start_payload_accepts_high_reasoning_effort() -> None:
    payload = dict(_VALID)
    payload["reasoning_effort"] = "high"

    normalized = validate_start_payload(payload)

    assert normalized["reasoning_effort"] == "high"


def test_validate_start_payload_accepts_local_reasoning_map() -> None:
    payload = dict(_VALID)
    payload["local_reasoning"] = {
        "local/qwen3.6-27b": True,
        "local/gemma-4-26b-a4b-qat": False,
    }

    normalized = validate_start_payload(payload)

    assert normalized["local_reasoning"] == {
        "local/qwen3.6-27b": True,
        "local/gemma-4-26b-a4b-qat": False,
    }


@pytest.mark.parametrize(
    "local_reasoning",
    [
        ["local/qwen3.6-27b=on"],
        {"openai/gpt-5.5": True},
        {"local/nope": True},
        {"local/qwen3.6-27b": "on"},
    ],
)
def test_validate_start_payload_rejects_invalid_local_reasoning(local_reasoning) -> None:
    payload = dict(_VALID)
    payload["local_reasoning"] = local_reasoning

    with pytest.raises(APIError) as excinfo:
        validate_start_payload(payload)

    assert excinfo.value.status == 400
    assert excinfo.value.details["field"] == "local_reasoning"


def test_validate_start_payload_accepts_mnist_demo_area() -> None:
    payload = dict(_VALID)
    payload.update({"demo": "mnist", "area": "MNIST_Digits"})

    normalized = validate_start_payload(payload)

    assert normalized["demo"] == "mnist"
    assert normalized["area"] == "MNIST_Digits"


def test_validate_start_payload_rejects_unknown_area() -> None:
    payload = dict(_VALID)
    payload["area"] = "Other_Area"

    with pytest.raises(APIError) as excinfo:
        validate_start_payload(payload)

    assert excinfo.value.status == 400
    assert excinfo.value.code == "validation_error"
    assert excinfo.value.details == {"field": "area"}


def test_validate_start_payload_rejects_invalid_reasoning_effort() -> None:
    payload = dict(_VALID)
    payload["reasoning_effort"] = "medium"

    with pytest.raises(APIError) as excinfo:
        validate_start_payload(payload)

    assert excinfo.value.status == 400
    assert excinfo.value.code == "validation_error"
    assert excinfo.value.details == {"field": "reasoning_effort"}


def test_static_path_validation_rejects_dotdot(tmp_path: Path) -> None:
    with pytest.raises(APIError):
        safe_static_path(tmp_path, "/web/%2e%2e/secret.txt")


def test_a_server_that_starts_with_room_for_few_files_makes_more(tmp_path: Path) -> None:
    resource = pytest.importorskip("resource")
    before = resource.getrlimit(resource.RLIMIT_NOFILE)
    room = 4096 if before[1] == resource.RLIM_INFINITY else min(4096, before[1])
    try:
        for start, after in ((256, room), (room, room)):  # What was enough stays as it is.
            resource.setrlimit(resource.RLIMIT_NOFILE, (start, before[1]))
            create_server(port=0, repo_root=tmp_path).server_close()
            assert resource.getrlimit(resource.RLIMIT_NOFILE) == (after, before[1])
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, before)


# Forty visitors come from another process, one every two milliseconds. How many have no connection 0.9 seconds later?
_CROWD = """
import select, socket, sys, time
crowd = [socket.socket() for _ in range(40)]
for visitor in crowd:
    visitor.setblocking(False)
    visitor.connect_ex(("127.0.0.1", int(sys.argv[1])))
    time.sleep(0.002)
waiting, end = set(crowd), time.monotonic() + 0.9
while waiting and time.monotonic() < end:
    waiting -= {one for one in select.select([], [*waiting], [], 0.05)[1] if not one.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)}
print(len(waiting))
"""


def test_a_crowd_gets_its_connections_while_python_is_busy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(RushHTTPServer, "request_queue_size", 1)  # The system lets hardly anyone wait.
    monkeypatch.setattr(RushHTTPServer, "threads", 60)
    server, over, pace = create_server(port=0, repo_root=tmp_path), threading.Event(), sys.getswitchinterval()

    def busy() -> None:
        while not over.is_set():
            pass

    threads = [threading.Thread(target=target, daemon=True) for target in (server.serve_forever, busy)]
    threads[0].start()
    threading.Event().wait(0.2)
    try:
        sys.setswitchinterval(0.05)  # A thread that wants to go on has to wait for so long.
        threads[1].start()
        crowd = subprocess.run([sys.executable, "-c", _CROWD, str(server.server_address[1])], capture_output=True, text=True, timeout=20)
    finally:
        over.set()
        sys.setswitchinterval(pace)
        server.shutdown()
        server.server_close()
    assert (crowd.stdout.strip(), crowd.stderr) == ("0", "")


@pytest.fixture
def two_threads(monkeypatch) -> None:
    monkeypatch.setattr(RushHTTPServer, "threads", 2)


def test_more_visitors_than_threads_are_all_answered(two_threads, web_server) -> None:
    visitors = [http.client.HTTPConnection(*web_server.server_address, timeout=10) for _ in range(40)]
    for visitor in visitors:
        visitor.request("GET", "/api/health")
    assert {visitor.getresponse().status for visitor in visitors} == {200}
    for visitor in visitors:
        visitor.close()


def test_a_handler_that_ends_itself_takes_no_thread_along(two_threads, web_server, monkeypatch) -> None:
    def end(*_args, **_named) -> None:
        raise SystemExit

    with monkeypatch.context() as patched:
        patched.setattr(web_server_module, "handle_api", end)
        assert _ask(web_server, *(f"/api/end?{turn}" for turn in range(5))) == [None] * 5
    visitor = http.client.HTTPConnection(*web_server.server_address, timeout=5)
    visitor.request("GET", "/api/health")
    assert visitor.getresponse().status == 200
    visitor.close()


@pytest.mark.parametrize("words", [
    b"",
    b"GET /api/health HTTP/1.1\r\n",
    b"POST /api/runs/start HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 50\r\n\r\n{",
])
def test_a_visitor_who_says_no_more_is_let_go(web_server, monkeypatch, words: bytes) -> None:
    assert 5 <= RushWebRequestHandler.timeout <= 60
    monkeypatch.setattr(RushWebRequestHandler, "timeout", 0.2)
    with socket.create_connection(web_server.server_address, timeout=5) as visitor:
        visitor.sendall(words)
        assert b" 200 " not in visitor.makefile("rb").read()  # It ends when the server hangs up.


def test_a_visitor_on_a_slow_line_gets_the_whole_answer(web_server, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(RushWebRequestHandler, "timeout", 0.2)
    picture = tmp_path / "web/picture.png"
    picture.parent.mkdir()
    picture.write_bytes(os.urandom(24_000_000))  # More than waits on the way.
    with socket.create_connection(web_server.server_address, timeout=5) as visitor:
        visitor.sendall(b"GET /web/picture.png HTTP/1.0\r\n\r\n")
        threading.Event().wait(0.8)
        assert visitor.makefile("rb").read().endswith(picture.read_bytes())


def test_the_threads_end_with_the_server(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(RushHTTPServer, "threads", 30)
    before, server = set(threading.enumerate()), create_server(port=0, repo_root=tmp_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Event().wait(0.2)
    own = set(threading.enumerate()) - before
    assert len(own) == 31
    server.shutdown()
    server.server_close()
    for thread in own:
        thread.join(timeout=5)
    assert not any(thread.is_alive() for thread in own)


def test_a_changed_part_of_the_page_goes_out_changed(web_server, tmp_path: Path) -> None:
    part = tmp_path / "web/lab.js"
    part.parent.mkdir()
    for words in ("first", "second", "first"):
        part.write_text(f"// {words}\n" * 500, encoding="utf-8")
        visitor = http.client.HTTPConnection(*web_server.server_address, timeout=5)
        visitor.request("GET", "/web/lab.js", headers={"Accept-Encoding": "gzip"})
        assert gzip.decompress(visitor.getresponse().read()) == part.read_bytes()
        visitor.close()


@pytest.fixture
def worked(monkeypatch):
    """Every time the server works an answer out, this list gets longer, and the answer says how long it is."""
    turns: list[str] = []

    def slowly(handler, _registry, *, method: str) -> None:
        turns.append(method)
        turn = len(turns)
        threading.Event().wait(0.2)
        if handler.path == "/api/broken":
            raise RuntimeError("no answer")
        send_json(handler, 200, {"turn": turn})
        if method == "POST":  # The reply is out before the server is done with the request.
            threading.Event().wait(0.3)

    monkeypatch.setattr(web_server_module, "handle_api", slowly)
    return turns


def _ask(server, *paths: str, method: str = "GET", **headers: str) -> list[int | None]:
    """The turns that the answers name, for requests that all come at the same moment."""
    visitors = [http.client.HTTPConnection(*server.server_address, timeout=10) for _ in paths]
    for visitor, path in zip(visitors, paths):
        visitor.request(method, path, headers=headers)
    turns = []
    for visitor in visitors:
        try:
            turns.append(json.loads(visitor.getresponse().read())["turn"])
        except http.client.RemoteDisconnected:
            turns.append(None)
        visitor.close()
    return turns


def test_visitors_who_ask_the_same_at_once_share_the_work(worked, web_server) -> None:
    assert _ask(web_server, *["/api/studies"] * 40) == [1] * 40
    assert sorted(_ask(web_server, "/api/studies", "/api/studies?a=1")) == [1, 2]


def test_an_answer_is_worked_out_again_after_a_moment(worked, web_server, monkeypatch) -> None:
    monkeypatch.setattr(web_server.answers, "seconds", 0.05)
    assert _ask(web_server, "/api/studies") == [1]
    threading.Event().wait(0.1)
    assert _ask(web_server, "/api/studies") == [2]


def test_what_a_visitor_changes_shows_at_once(worked, web_server) -> None:
    assert _ask(web_server, "/api/adjudication") == [1]
    assert _ask(web_server, "/api/adjudication/review", method="POST") == [2]
    assert _ask(web_server, "/api/adjudication") == [3]


def test_a_change_also_drops_the_answer_that_is_still_being_worked_out() -> None:
    answers, begun, go, old = web_server_module.SharedAnswers(), threading.Event(), threading.Event(), []

    def slowly() -> bytes:
        begun.set()
        go.wait(5)
        return b"old"

    early = threading.Thread(target=lambda: old.append(answers.get("jobs", slowly)))
    early.start()
    begun.wait(5)
    answers.forget()
    assert answers.get("jobs", lambda: b"new") == (b"new", False)
    go.set()
    early.join(5)
    assert old == [(b"old", False)]
    assert answers.get("jobs", lambda: b"newer") == (b"new", True)


def test_an_answer_behind_a_password_is_never_shared(worked, web_server) -> None:
    assert sorted(_ask(web_server, *["/api/training-traces"] * 2, Authorization="Basic eDp5")) == [1, 2]
    assert _ask(web_server, "/api/training-traces") == [3]


def test_a_broken_answer_reaches_all_who_wait_and_nobody_after(worked, web_server) -> None:
    web_server.handle_error = lambda *_: None  # Its report of the error.
    assert _ask(web_server, *["/api/broken"] * 3) == [None] * 3
    assert len(worked) < 3
    before = len(worked)
    assert _ask(web_server, "/api/broken") == [None] and len(worked) == before + 1


def test_server_refuses_non_localhost_bind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="127.0.0.1"):
        create_server(host="0.0.0.0", port=0, repo_root=tmp_path)


# ---- experiment crank payload validation ----------------------------------


def _experiment_payload(**overrides):
    payload = {
        "area": "MNIST_Digits",
        "models": ["openai/gpt-5.4-mini-low", "google/gemini-3.1-flash-lite"],
        "allow_spend": True,
        "live": False,
    }
    payload.update(overrides)
    return payload


def test_validate_experiment_payload_defaults() -> None:
    from pipeline.web._safety import validate_experiment_payload

    request = validate_experiment_payload(_experiment_payload())
    assert request["k_max"] == 5
    assert request["batch_n"] == 20
    assert request["test_n"] == 100
    # Run-form defaults (Attila 2026-12-20): 10 misaligned + 5 aligned
    # anchors shown with their images, max 3 changes per edit.
    assert request["max_changes"] == 3
    assert request["max_anchors"] == 10
    assert request["max_aligned_anchors"] == 5
    assert request["gate_model"] == "openai/gpt-5.5"
    assert request["gate_mode"] == "agent"
    assert request["drafter_context"] == "text_and_images"
    assert request["seed"] is None
    assert request["epsilon"] == 0.0
    assert "launch_pin" not in request


def test_validate_experiment_payload_gemini_drafter_text_only() -> None:
    from pipeline.web._safety import APIError, validate_experiment_payload

    # Gemini drafters are legitimate optimizers (r60) — text_only input.
    for model in ("google/gemini-3.5-flash", "google/gemini-3.1-flash-lite"):
        request = validate_experiment_payload(
            _experiment_payload(drafter_model=model, drafter_context="text_only")
        )
        assert request["drafter_model"] == model
    # ...but images+text would silently drop the anchor pixels in the gemini
    # transport — refused loudly.
    with pytest.raises(APIError) as excinfo:
        validate_experiment_payload(_experiment_payload(
            drafter_model="google/gemini-3.5-flash",
            drafter_context="text_and_images",
        ))
    assert excinfo.value.status == 400
    assert "text only" in excinfo.value.message


@pytest.mark.parametrize("model", [
    "openai/gpt-6-luna-low",
    "anthropic/claude-haiku-5-5-low",
    "anthropic/claude-sonnet-5-5-medium",
    "anthropic/claude-opus-5-5-medium",
    "google/gemini-3.5-flash-lite",
    "google/gemini-3.6-flash",
])
def test_new_hosted_drafter_and_gate_attribution(model: str) -> None:
    from pipeline.web._safety import APIError, validate_experiment_payload

    payload = _experiment_payload(drafter_model=model, gate_model=model, drafter_context="text_only")
    request = validate_experiment_payload(payload)
    assert request["drafter_model"] == request["gate_model"] == model
    payload["drafter_context"] = "text_and_images"
    if model.startswith("google/"):
        with pytest.raises(APIError, match="text only"):
            validate_experiment_payload(payload)
    else:
        assert validate_experiment_payload(payload)["drafter_model"] == model


def test_validate_experiment_payload_compressed_models() -> None:
    from pipeline.web._safety import APIError, validate_experiment_payload

    # Default: nobody compressed.
    assert validate_experiment_payload(_experiment_payload())["compressed_models"] == []
    payload = _experiment_payload()
    picked = validate_experiment_payload(
        {**payload, "compressed_models": [payload["models"][0]]}
    )
    assert picked["compressed_models"] == [payload["models"][0]]
    # Must be a subset of the panel.
    with pytest.raises(APIError) as excinfo:
        validate_experiment_payload(
            {**payload, "compressed_models": ["local/not-on-panel"]}
        )
    assert excinfo.value.status == 400


def test_validate_experiment_payload_aligned_anchor_split() -> None:
    from pipeline.web._safety import validate_experiment_payload

    # 0 disables the aligned side; explicit values pass through and clamp.
    off = validate_experiment_payload(_experiment_payload(max_aligned_anchors=0))
    assert off["max_aligned_anchors"] == 0
    explicit = validate_experiment_payload(
        _experiment_payload(max_anchors=6, max_aligned_anchors=4)
    )
    assert explicit["max_anchors"] == 6 and explicit["max_aligned_anchors"] == 4


def test_validate_experiment_payload_panel_bounds() -> None:
    from pipeline.web._safety import APIError, validate_experiment_payload

    with pytest.raises(APIError):
        validate_experiment_payload(_experiment_payload(models=["openai/gpt-5.4-mini-low"]))
    six = [
        "openai/gpt-5.4-mini-low", "google/gemini-3.1-flash-lite",
        "anthropic/claude-haiku-4-5-low", "openai/gpt-5.5-low",
        "google/gemini-3.5-flash", "anthropic/claude-sonnet-4-6",
    ]
    with pytest.raises(APIError):
        validate_experiment_payload(_experiment_payload(models=six))


def test_validate_experiment_payload_rejects_bad_fields() -> None:
    from pipeline.web._safety import APIError, validate_experiment_payload

    with pytest.raises(APIError):
        validate_experiment_payload(_experiment_payload(max_changes=6))
    with pytest.raises(APIError):
        validate_experiment_payload(_experiment_payload(gate_model="local/qwen2.5-vl-7b"))
    with pytest.raises(APIError):
        validate_experiment_payload(_experiment_payload(gate_mode="vibes"))
    with pytest.raises(APIError):
        # Gate off on a dry run would mint real versions from fake no-op edits.
        validate_experiment_payload(
            _experiment_payload(gate_mode="off", live=False, allow_spend=False)
        )
    with pytest.raises(APIError):
        validate_experiment_payload(_experiment_payload(policy_version="../etc"))
    with pytest.raises(APIError):
        # Live without allow_spend refuses (402).
        validate_experiment_payload(_experiment_payload(live=True, allow_spend=False))


@pytest.mark.parametrize("changes", [{}, {"gate_mode": "off"}, {"policy_version": "v0.1"},
                                      {"policy_version": "v5.3"}, {"study_custom": True}])
def test_live_growth_never_uses_an_unverified_start(changes):
    from pipeline.web._safety import APIError, validate_experiment_payload

    with pytest.raises(APIError, match="verified"):
        validate_experiment_payload(_experiment_payload(live=True, **changes))


def test_validate_experiment_payload_gate_agent_only() -> None:
    from pipeline.web._safety import validate_experiment_payload

    request = validate_experiment_payload(
        _experiment_payload(gate_mode="agent_only", gate_model="openai/gpt-5.5-low")
    )
    assert request["gate_mode"] == "agent_only"
    assert request["gate_model"] == "openai/gpt-5.5-low"
    # Unlike gate-off, the critic gate still gates — dry runs are allowed
    # (the fake gate defers to the metric rule offline).
    request = validate_experiment_payload(
        _experiment_payload(gate_mode="agent_only", live=False, allow_spend=False)
    )
    assert request["gate_mode"] == "agent_only"


def test_experiment_endpoints_list_detail_and_review(tmp_path: Path, monkeypatch) -> None:
    from pipeline import experiment as exp
    from pipeline.experiment import store as exp_store
    from pipeline.web import handlers_experiment
    from pipeline.web._safety import APIError

    monkeypatch.setattr(exp_store, "try_sync_gate_review", lambda **_: False)
    exp_id = exp.mint_experiment_id()
    exp.write_state(tmp_path, {
        "experiment_id": exp_id,
        "area": "MNIST_Digits",
        "seed": 7,
        "status": "completed",
        "started_at": exp.utcnow_iso(),
        "cycles": [{"k": 0}, {"k": 1, "status": "skipped", "gate": {"decision": "skip"}}],
    })

    status, body = handlers_experiment.handle_list_experiments(tmp_path)
    assert status == 200 and body["experiments"][0]["experiment_id"] == exp_id

    status, body = handlers_experiment.handle_get_experiment(tmp_path, exp_id)
    assert status == 200 and body["seed"] == 7

    with pytest.raises(APIError) as excinfo:
        handlers_experiment.handle_get_experiment(tmp_path, "exp-19990101T000000-abc123")
    assert excinfo.value.status == 404
    with pytest.raises(APIError):
        handlers_experiment.handle_get_experiment(tmp_path, "../sneaky")

    status, body = handlers_experiment.handle_gate_review(
        tmp_path, exp_id, {"k": 1, "verdict": "incorrect", "comment": "bad skip"}
    )
    assert status == 200 and body["review"]["verdict"] == "incorrect"
    with pytest.raises(APIError):
        handlers_experiment.handle_gate_review(tmp_path, exp_id, {"k": 0, "verdict": "correct"})
    with pytest.raises(APIError):
        handlers_experiment.handle_gate_review(tmp_path, exp_id, {"k": 1, "verdict": "nope"})


def test_handle_adjudication_queue_aggregates(tmp_path) -> None:
    from pipeline import experiment as exp
    from pipeline.web.handlers_experiment import handle_adjudication_queue

    state = {
        "experiment_id": exp.mint_experiment_id(),
        "run_number": 7,
        "area": "MNIST_Digits",
        "seed": 7,
        "dry_run": False,
        "status": "completed",
        "started_at": exp.utcnow_iso(),
        "cycles": [],
        "readjudication": {"items": [{
            "image_id": "img_q", "sha256": "sha-q", "repo_rel_path": "p.png",
            "split": "dev_golden", "sme_truth": "7",
            "misalignment_type": "consensus_wrong", "severity": "high",
            "source": {"kind": "test", "k": 1, "run_id": "r7",
                       "policy": "MNIST_Digits.v0.2"},
            "n_judges": 2, "majority_label": "1",
            "consensus": {"decisive": 2, "majority_count": 2,
                          "fraction": 1.0, "tie": False},
            "avg_confidence": 0.9, "difficulty_score": 1.0,
            "gradient": {"n": 2, "avg_magnitude": 0.9, "max_magnitude": 0.9,
                         "avg_hessian": 0.09, "avg_loss": 2.3},
            "any_boundary": True, "boundary_pairs": ["1↔7"], "votes": [],
        }]},
    }
    exp.write_state(tmp_path, state)

    status, body = handle_adjudication_queue(tmp_path, {"area": ["MNIST_Digits"]})
    assert status == 200
    assert body["n_items"] == 1
    assert body["items"][0]["run_numbers"] == [7]

    status, body = handle_adjudication_queue(tmp_path, {"area": ["Generative_AI"]})
    assert status == 200 and body["n_items"] == 0

    # no query -> all areas
    status, body = handle_adjudication_queue(tmp_path, None)
    assert status == 200 and body["n_items"] == 1


def test_validate_experiment_payload_strategy_and_drafter() -> None:
    from pipeline.web._safety import APIError, validate_experiment_payload

    request = validate_experiment_payload(_experiment_payload())
    assert request["strategy"] == "random_misalignment"
    assert request["max_anchors"] == 10

    request = validate_experiment_payload(
        _experiment_payload(strategy="top_gradient",
                            drafter_model="openai/gpt-5.4-mini-low")
    )
    assert request["strategy"] == "top_gradient"
    assert request["drafter_model"] == "openai/gpt-5.4-mini-low"


def test_handle_area_stats_reports_split_sizes() -> None:
    """The run form sizes itself from these counts (and enables the benchmark
    readout only when a validation split exists)."""
    from pipeline.web.handlers_experiment import handle_area_stats

    status, mnist = handle_area_stats({"demo": ["mnist"]})
    assert status == 200 and mnist["area"] == "MNIST_Digits"
    assert mnist["splits"]["dev_golden"] > 0
    assert mnist["splits"]["validation"] > 0  # the fixed 1k benchmark split
    assert mnist["total"] == sum(mnist["splits"].values())

    status, genai = handle_area_stats({"demo": ["genai"]})
    assert status == 200 and genai["area"] == "Generative_AI"
    assert genai["splits"]["dev_golden"] > 0
    assert genai["total"] == sum(genai["splits"].values())

    from pipeline.web._safety import APIError
    with pytest.raises(APIError):
        handle_area_stats({"area": ["Cats_vs_Dogs"]})


def test_handle_mint_splits_guards_and_spawn(monkeypatch, tmp_path) -> None:
    """POST /api/genai/splits/mint — the seed is the cross-machine contract,
    so the endpoint validates hard and refuses under any in-flight work."""
    import os

    from pipeline import io_paths
    from pipeline.web import handlers_experiment as he
    from pipeline.web._safety import APIError

    # Keep the marker/log out of the real repo manifests dir.
    monkeypatch.setattr(he, "_genai_manifests_dir", lambda: tmp_path)

    class FakeRegistry:
        def __init__(self, running):
            self._running = running

        def list_jobs(self, running_only=False):
            return self._running

    # Bad params reject before any guard work.
    with pytest.raises(APIError) as excinfo:
        he.handle_mint_splits(tmp_path, {"seed": "thirteen"}, FakeRegistry([]))
    assert excinfo.value.status == 400

    # No source tree -> nothing to sample.
    monkeypatch.setattr(io_paths, "_genai_source_tree_has_images", lambda: False)
    with pytest.raises(APIError) as excinfo:
        he.handle_mint_splits(tmp_path, {}, FakeRegistry([]))
    assert excinfo.value.code == "source_tree_missing"

    monkeypatch.setattr(io_paths, "_genai_source_tree_has_images", lambda: True)

    # A live labeling/experiment job blocks the re-deal.
    with pytest.raises(APIError) as excinfo:
        he.handle_mint_splits(tmp_path, {}, FakeRegistry([{"job_id": "x"}]))
    assert excinfo.value.code == "run_in_flight"

    # One mint at a time: a marker with a live pid refuses.
    (tmp_path / ".mint_in_progress.json").write_text(
        json.dumps({"pid": os.getpid()}), encoding="utf-8")
    with pytest.raises(APIError) as excinfo:
        he.handle_mint_splits(tmp_path, {}, FakeRegistry([]))
    assert excinfo.value.code == "mint_in_progress"
    (tmp_path / ".mint_in_progress.json").unlink()

    # Success: spawns the sampler detached and writes the pid marker.
    import subprocess as subprocess_module

    spawned: list[list[str]] = []

    class FakePopen:
        def __init__(self, argv, **kwargs):
            spawned.append(list(argv))
            self.pid = os.getpid()  # a live pid so the marker reads as running

    monkeypatch.setattr(subprocess_module, "Popen", FakePopen)
    status, body = he.handle_mint_splits(
        tmp_path,
        {"seed": 13, "n_dev": 2000, "n_holdout": 1000, "n_validation": 200},
        FakeRegistry([]),
    )
    assert status == 202 and body["status"] == "minting" and body["seed"] == 13
    argv = spawned[0]
    assert "scripts/sample_genai_gold_sets.py" in argv
    assert argv[argv.index("--seed") + 1] == "13"
    assert argv[argv.index("--n-validation") + 1] == "200"
    assert "--force" in argv
    marker = json.loads(
        (tmp_path / ".mint_in_progress.json").read_text(encoding="utf-8"))
    assert marker["seed"] == 13 and marker["pid"] == os.getpid()
    assert he._mint_status() is not None  # the poll surface sees it running


def test_handle_area_stats_reports_sampling_seed_and_mint_state() -> None:
    from pipeline.web.handlers_experiment import handle_area_stats

    _status, genai = handle_area_stats({"demo": ["genai"]})
    assert "sampling_seed" in genai and "mint_running" in genai
    _status, mnist = handle_area_stats({"demo": ["mnist"]})
    assert mnist["sampling_seed"] is None  # MNIST splits are committed, not minted
    assert mnist["mint_running"] is False


def test_validate_experiment_payload_gate_persona() -> None:
    from pipeline.web._safety import APIError, validate_experiment_payload

    assert validate_experiment_payload(
        _experiment_payload())["gate_persona"] == "lenient"
    assert validate_experiment_payload(
        _experiment_payload(gate_persona="strict"))["gate_persona"] == "strict"
    with pytest.raises(APIError):
        validate_experiment_payload(_experiment_payload(gate_persona="ruthless"))


def test_validate_experiment_payload_test_n_bounded_by_dev_golden_pool() -> None:
    """A test_n at/above the area's dev_golden pool used to kill the driver at
    startup with no experiment record — the UI launch looked like nothing
    happened. Reject it at payload time instead. The pool size is read live
    (the GenAI fixture has grown before and will again), so the bound is
    computed, not hardcoded."""
    from pipeline.web._safety import (
        APIError, _dev_golden_pool_n, validate_experiment_payload,
    )

    pool = _dev_golden_pool_n("Generative_AI")
    assert pool is not None and pool >= 11  # need a valid passing test_n too
    if pool > 1000:
        pytest.skip("pool exceeds the validator's test_n ceiling; bound unreachable")
    with pytest.raises(APIError) as excinfo:
        validate_experiment_payload(
            _experiment_payload(area="Generative_AI", test_n=pool))
    assert excinfo.value.status == 400
    assert "dev_golden" in str(excinfo.value)
    ok = validate_experiment_payload(
        _experiment_payload(area="Generative_AI", test_n=min(pool - 1, 20), batch_n=10))
    assert ok["area"] == "Generative_AI" and ok["test_n"] < pool


def test_validate_experiment_payload_drafter_context() -> None:
    from pipeline.web._safety import APIError, validate_experiment_payload

    # Omitted / null / empty -> text_and_images (Attila 2026-12-20: "By
    # default the drafter agent should also see the images"); a Gemini
    # drafter, whose transport carries no images, defaults to text_only.
    assert validate_experiment_payload(
        _experiment_payload())["drafter_context"] == "text_and_images"
    assert validate_experiment_payload(
        _experiment_payload(drafter_context=None))["drafter_context"] == "text_and_images"
    assert validate_experiment_payload(
        _experiment_payload(drafter_model="google/gemini-3.1-flash-lite")
    )["drafter_context"] == "text_only"
    # The image-attaching mode passes through; anything else is rejected.
    assert validate_experiment_payload(
        _experiment_payload(drafter_context="text_and_images")
    )["drafter_context"] == "text_and_images"
    with pytest.raises(APIError):
        validate_experiment_payload(_experiment_payload(drafter_context="pixels_only"))

    # Every strategy the backend/UI offers must validate here — the web layer
    # can't be stricter than the CLI (top_importance regression).
    from pipeline.experiment import STRATEGIES
    for strategy in STRATEGIES:
        assert validate_experiment_payload(
            _experiment_payload(strategy=strategy))["strategy"] == strategy

    with pytest.raises(APIError):
        validate_experiment_payload(_experiment_payload(strategy="s9_hunches"))


def test_handle_adjudication_review_records_and_returns_queue(tmp_path) -> None:
    from pipeline import experiment as exp
    from pipeline.web.handlers_experiment import (
        handle_adjudication_review, handle_adjudication_queue,
    )
    from pipeline.web._safety import APIError

    # Seed one queued item.
    exp_dir = tmp_path / "data" / "experiments" / "exp-20260101T000000-bbbbbb"
    exp_dir.mkdir(parents=True)
    votes = [{"model": f"m{i}", "label": "1", "confidence": 0.9, "difficulty": "high",
              "is_boundary": False} for i in range(3)]
    sig = exp.panel_signal({"sme_truth": "7", "votes": votes})
    item = {"image_id": "img1", "sha256": "sha-9", "repo_rel_path": "p.png",
            "split": "dev_golden", "sme_truth": "7", "misalignment_type": "consensus_wrong",
            "severity": "high", "source": {"kind": "test", "k": 0, "run_id": "r0"},
            **sig, "votes": votes}
    state = {"experiment_id": "exp-20260101T000000-bbbbbb", "run_number": 1,
             "area": "MNIST_Digits", "seed": 1, "status": "completed",
             "started_at": "2026-01-01T00:00:00Z", "dry_run": False,
             "cycles": [], "readjudication": {"items": [item]}}
    exp.write_state(tmp_path, state)

    status, body = handle_adjudication_review(tmp_path, {
        "area": "MNIST_Digits", "key": "sha-9", "image_id": "img1",
        "verdict": "confirm", "prior_truth": "7"})
    assert status == 200
    assert body["recorded"]["verdict"] == "confirm"
    assert body["queue"]["items"][0]["review"]["resolution"] == "confirmed"

    for bad in ({"area": "MNIST_Digits", "key": "", "verdict": "confirm"},
                {"area": "MNIST_Digits", "key": "sha-9", "verdict": "nope"},
                {"area": "MNIST_Digits", "key": "sha-9", "verdict": "overturn"}):
        try:
            handle_adjudication_review(tmp_path, bad)
            assert False, f"expected APIError for {bad}"
        except APIError:
            pass


def test_a_run_that_stopped_without_finishing_reads_as_stalled(tmp_path: Path) -> None:
    """Attila, 2026-12-20: MNIST run #10 from July still said "running"."""
    from datetime import datetime, timezone

    from pipeline import experiment as exp
    from pipeline.web import handlers_experiment as he

    old = exp.mint_experiment_id()
    exp.write_state(tmp_path, {
        "experiment_id": old, "area": "MNIST_Digits", "status": "running",
        "started_at": "2026-07-07T15:16:14+00:00",
        "cycles": [{"k": 0, "started_at": "2026-07-07T15:16:14+00:00"},
                   {"k": 1, "status": "open", "started_at": "2026-07-07T15:22:26+00:00"}],
    })
    state = exp.load_state(tmp_path, old)
    state["updated_at"] = "2026-07-07T15:34:19+00:00"
    exp.state_path(tmp_path, old).write_text(json.dumps(state), encoding="utf-8")
    now = datetime(2026, 12, 20, 20, 0, tzinfo=timezone.utc)

    entry = {"experiment_id": old, "status": "running"}
    he.annotate_liveness(entry, state, [], now=now)
    assert entry == {"experiment_id": old, "status": "running",
                     "last_activity_at": "2026-07-07T15:34:19+00:00", "stalled": True}

    # A recent command-line run with no job is still running.
    fresh = {"experiment_id": old, "status": "running"}
    he.annotate_liveness(fresh, {**state, "updated_at": "2026-12-20T19:30:00Z"}, [], now=now)
    assert fresh["stalled"] is False

    # The server's own job decides when it knows the run.
    alive = {"experiment_id": old, "status": "open"}
    he.annotate_liveness(alive, state, [{"experiment_id": old, "running": True}], now=now)
    assert alive["stalled"] is False
    dead = {"experiment_id": old, "status": "running"}
    he.annotate_liveness(dead, {**state, "updated_at": "2026-12-20T19:59:00Z"},
                         [{"experiment_id": old, "running": False}], now=now)
    assert dead["stalled"] is True

    # Finished runs are left alone; the endpoints carry the flag.
    done = {"experiment_id": old, "status": "completed"}
    he.annotate_liveness(done, state, [], now=now)
    assert "stalled" not in done
    _, body = he.handle_list_experiments(tmp_path, jobs_fn=lambda: [])
    assert body["experiments"][0]["stalled"] is True
    # Its open cycle never tried an edit, so it does not count as done.
    assert body["experiments"][0]["cycles_done"] == 0
    _, detail = he.handle_get_experiment(tmp_path, old, jobs_fn=lambda: [])
    assert detail["stalled"] is True and detail["last_activity_at"]
