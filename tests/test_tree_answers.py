"""Routers and the answer log, using fakes and a loopback SDK test."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from pipeline.labeling.image_prep import prepare_image_for_labeling
from pipeline.providers.decisions import DecisionsClient, zero_shot_question
from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.tree import answers as ans
from pipeline.tree.model import NO, UNKNOWN, YES, question_id

Q1 = ans.Question(question_id("Is any visible text garbled?"), "Is any visible text garbled?")
Q2 = ans.Question(question_id("Does a hand show six fingers?"), "Does a hand show six fingers?")


@pytest.fixture()
def image(tmp_path: Path) -> ans.ImageRef:
    path = tmp_path / "img.png"
    Image.new("RGB", (64, 48), color=(120, 30, 30)).save(path, format="PNG")
    return ans.ImageRef(image_id="img_1", path=path, sha256="a" * 64)


def _reply(*pairs: tuple[ans.Question, str, float]) -> str:
    return json.dumps({"answers": [
        {"name": q.question_id, "answer": a, "probability": p} for q, a, p in pairs
    ]})


# ---------------------------------------------------------------------------
# Parsing


def test_parse_router_answers_accepts_the_contract_and_its_cousins() -> None:
    contract = json.loads(_reply((Q1, "yes", 0.9), (Q2, "no", 0.2)))
    answers, probs = ans.parse_router_answers(contract, [Q1, Q2])
    assert answers == {Q1.question_id: YES, Q2.question_id: NO}
    assert probs == {Q1.question_id: 0.9, Q2.question_id: 0.2}

    as_map, _ = ans.parse_router_answers({Q1.question_id: "No", Q2.question_id: True}, [Q1, Q2])
    assert as_map == {Q1.question_id: NO, Q2.question_id: YES}

    lone, lone_p = ans.parse_router_answers({"answer": "yes", "probability": 7}, [Q1])
    assert lone == {Q1.question_id: YES} and lone_p == {Q1.question_id: 1.0}

    unnamed, _ = ans.parse_router_answers([{"answer": "no"}], [Q1])
    assert unnamed == {Q1.question_id: NO}


def test_parse_router_answers_never_guesses() -> None:
    partial, _ = ans.parse_router_answers(json.loads(_reply((Q1, "yes", 0.9))), [Q1, Q2])
    assert partial == {Q1.question_id: YES, Q2.question_id: UNKNOWN}
    junk, _ = ans.parse_router_answers("not json at all", [Q1])
    assert junk == {Q1.question_id: UNKNOWN}
    hedged, _ = ans.parse_router_answers(
        {"answers": [{"name": Q1.question_id, "answer": "maybe"}]}, [Q1])
    assert hedged == {Q1.question_id: UNKNOWN}
    # Two unnamed entries for two questions cannot be matched safely.
    blind, _ = ans.parse_router_answers([{"answer": "yes"}, {"answer": "no"}], [Q1, Q2])
    assert set(blind.values()) == {UNKNOWN}


def test_router_prompt_carries_the_questions_and_schema() -> None:
    block = ans.render_questions_block([Q1, Q2])
    assert Q1.question_id in block and Q2.text in block
    ontology = ans.router_ontology((112, 112))
    assert ontology.response_keys == ("answers",) and ontology.max_image_size == (112, 112)
    assert ontology.system_prompt == ans.ROUTER_SYSTEM_PROMPT
    item = ans.ROUTER_RESPONSE_SCHEMA["properties"]["answers"]["items"]
    assert item["properties"]["answer"]["enum"] == [YES, NO]


# ---------------------------------------------------------------------------
# The answer log


def test_answer_store_caches_persists_and_splits_usage(tmp_path: Path, image: ans.ImageRef) -> None:
    path = tmp_path / "answers.jsonl"
    store = ans.AnswerStore(path)
    call = ans.RouterCall(
        model_id="m1", image_id=image.image_id, image_key=image.key,
        question_ids=[Q1.question_id, Q2.question_id],
        answers={Q1.question_id: YES, Q2.question_id: NO},
        probabilities={Q1.question_id: 0.8, Q2.question_id: None},
        input_tokens=1000, output_tokens=40, cost_usd=0.002, call_id="c1",
    )
    rows = store.put_call(call, phase="fit", k=2)
    assert [r.cost_usd for r in rows] == [0.001, 0.001] and rows[0].input_tokens == 500
    assert store.has(image.key, Q1.question_id, "m1") and not store.has(image.key, Q1.question_id, "m2")
    assert store.answers_for(image.key, "m1") == {Q1.question_id: YES, Q2.question_id: NO}
    assert store.get(image.key, Q2.question_id, "m1").phase == "fit"

    reloaded = ans.AnswerStore(path)
    assert len(reloaded) == 2 and reloaded.get(image.key, Q1.question_id, "m1").probability == 0.8
    assert len(path.read_text().splitlines()) == 2
    # The cache key is the file's sha256, not the sample id.
    assert reloaded.has("a" * 64, Q1.question_id, "m1")
    assert ans.ImageRef(image_id="x").key == "x"


def test_fake_router_is_deterministic_and_counts_calls(image: ans.ImageRef) -> None:
    router = ans.FakeRouter("m1")
    first, second = router.ask(image, [Q1, Q2]), router.ask(image, [Q1, Q2])
    assert first.answers == second.answers and first.source == "dryrun" and first.cost_usd == 0.0
    assert (router.n_calls, router.n_questions) == (2, 4)
    planted = ans.FakeRouter("m1", strategy=lambda model, img, q: q.question_id == Q1.question_id)
    assert planted.ask(image, [Q1, Q2]).answers == {Q1.question_id: YES, Q2.question_id: NO}


def test_ask_many_keeps_job_order_and_stamps_call_ids(image: ans.ImageRef) -> None:
    routers = [ans.FakeRouter(f"m{i}") for i in range(6)]
    calls = ans.ask_many([(r, image, [Q1]) for r in routers], concurrency=3)
    assert [c.model_id for c in calls] == [f"m{i}" for i in range(6)]
    assert len({c.call_id for c in calls}) == 6 and all(c.call_id for c in calls)
    assert ans.ask_many([]) == []


def test_ask_many_gives_each_local_model_its_own_single_worker(image: ans.ImageRef) -> None:
    """A local model answers one request at a time on its card, while hosted
    routers and the other local model keep running beside it."""
    lock = threading.Lock()
    inflight: dict[str, int] = {}
    peak: dict[str, int] = {}
    overlap = {"hosted_with_local": False, "local_with_local": False}

    class _Tracked(ans.FakeRouter):
        def ask(self, image: ans.ImageRef, questions: Any) -> ans.RouterCall:
            with lock:
                inflight[self.model_id] = inflight.get(self.model_id, 0) + 1
                peak[self.model_id] = max(peak.get(self.model_id, 0), inflight[self.model_id])
                busy = {m for m, n in inflight.items() if n > 0}
                local_busy = {m for m in busy if m.startswith("local/")}
                if local_busy and busy - local_busy:
                    overlap["hosted_with_local"] = True
                if len(local_busy) > 1:
                    overlap["local_with_local"] = True
            time.sleep(0.02)
            try:
                return super().ask(image, questions)
            finally:
                with lock:
                    inflight[self.model_id] -= 1

    routers = [_Tracked("openai/hosted-a"), _Tracked("local/card-one"),
               _Tracked("google/hosted-b"), _Tracked("local/card-two")]
    jobs = [(router, image, [Q1]) for _ in range(6) for router in routers]
    calls = ans.ask_many(jobs, concurrency=4)

    assert [c.model_id for c in calls] == [router.model_id for router, _, _ in jobs]
    assert len({c.call_id for c in calls}) == len(jobs)
    assert peak["local/card-one"] == 1 and peak["local/card-two"] == 1
    assert overlap == {"hosted_with_local": True, "local_with_local": True}
    assert ans.router_lane(routers[0]) is None
    assert ans.router_lane(routers[1]) == "local/card-one"


# ---------------------------------------------------------------------------
# Registry routers (the three provider request shapes, faked)


class _OpenAI:
    def __init__(self, text: str, fail: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Completions:
            def create(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                if fail is not None:
                    raise fail
                return SimpleNamespace(
                    id="r", model="m", choices=[SimpleNamespace(
                        finish_reason="stop", message=SimpleNamespace(content=text))],
                    usage=SimpleNamespace(prompt_tokens=900, completion_tokens=30,
                                          total_tokens=930),
                )

        self.chat = SimpleNamespace(completions=_Completions())


class _Anthropic:
    def __init__(self, text: str) -> None:
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Messages:
            def create(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                return SimpleNamespace(
                    id="m", model="m", stop_reason="end_turn",
                    content=[SimpleNamespace(type="text", text=text)],
                    usage=SimpleNamespace(input_tokens=800, output_tokens=25),
                )

        self.messages = _Messages()


class _Gemini:
    def __init__(self, text: str) -> None:
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Models:
            def generate_content(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                part = SimpleNamespace(text=text)
                return SimpleNamespace(
                    text=text,
                    candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]),
                                                finish_reason="STOP")],
                    usage_metadata=SimpleNamespace(prompt_token_count=700,
                                                   candidates_token_count=20,
                                                   total_token_count=720),
                )

        self.models = _Models()


@pytest.mark.parametrize(
    ("model_id", "fake"),
    [("openai/gpt-6-luna-low", _OpenAI), ("anthropic/claude-haiku-5-5-low", _Anthropic),
     ("google/gemini-3.5-flash-lite", _Gemini)],
)
def test_registry_router_asks_with_the_router_prompt(model_id, fake, image: ans.ImageRef) -> None:
    client = fake(_reply((Q1, "yes", 0.91), (Q2, "no", 0.07)))
    router = ans.RegistryRouter(model_id, client=client)
    call = router.ask(image, [Q1, Q2])

    assert call.error is None and call.model_id == model_id and call.image_key == "a" * 64
    assert call.answers == {Q1.question_id: YES, Q2.question_id: NO}
    assert call.probabilities[Q1.question_id] == pytest.approx(0.91)
    assert call.input_tokens and call.output_tokens and call.cost_usd and call.cost_usd > 0
    assert len(client.calls) == 1
    sent = json.dumps(client.calls[0], default=str)
    # The questions and the router instructions are in the request; the
    # knowledge-graph labeling prompt is not.
    assert Q1.question_id in sent and Q2.text in sent
    assert "decision-tree router" in sent
    assert "policy_node" not in sent
    assert prepare_image_for_labeling(image.path).to_base64() in sent


def test_registry_router_turns_failures_into_unknown(image: ans.ImageRef) -> None:
    broken = ans.RegistryRouter("openai/gpt-6-luna-low", client=_OpenAI("", fail=ValueError("boom")))
    failed = broken.ask(image, [Q1])
    assert failed.answers == {Q1.question_id: UNKNOWN} and failed.error.startswith("provider_error")

    prose = ans.RegistryRouter("openai/gpt-6-luna-low", client=_OpenAI("I cannot tell."))
    assert prose.ask(image, [Q1]).error in {"parse_failed", "no_usable_answers"}

    no_file = ans.RegistryRouter("openai/gpt-6-luna-low", client=_OpenAI("{}"))
    assert no_file.ask(ans.ImageRef(image_id="x"), [Q1]).error == "no_image_path"
    with pytest.raises(ValueError):
        no_file.ask(image, [])
    with pytest.raises(KeyError):
        ans.RegistryRouter("openai/not-a-model")


# ---------------------------------------------------------------------------
# OpenAI Decisions router (shape from the public guide; never called live)


class _Decisions:
    def __init__(self, response: Any) -> None:
        self.payloads: list[dict[str, Any]] = []
        outer = self

        class _Resource:
            def create(self, **payload: Any) -> Any:
                outer.payloads.append(payload)
                return response

        self.decisions = _Resource()


def test_decisions_router_builds_predicates_and_thresholds(
        image: ans.ImageRef, tmp_path: Path) -> None:
    response = {
        "answers": [
            {"type": "predicate", "name": Q1.question_id, "probability": 0.83},
            {"type": "refusal", "name": Q2.question_id},
        ],
        "usage": {"input_tokens": 1200, "input_tokens_details": {"cached_tokens": 200}},
    }
    client = _Decisions(response)
    router = ans.DecisionsRouter(client=client)
    call = router.ask(image, [Q1, Q2])

    payload = client.payloads[0]
    assert payload["model"] == "gpt-6-luna"
    assert payload["questions"] == [
        {"type": "predicate", "name": Q1.question_id, "instructions": Q1.text},
        {"type": "predicate", "name": Q2.question_id, "instructions": Q2.text},
    ]
    parts = payload["input"][0]["content"]
    assert parts[0]["type"] == "input_text"
    assert parts[1]["type"] == "input_image" and parts[1]["image_url"].startswith("data:image/")
    assert call.answers == {Q1.question_id: YES, Q2.question_id: UNKNOWN}  # refusal stays unknown
    assert call.error is None and call.question_errors == {Q2.question_id: "refusal"}
    assert call.probabilities == {Q1.question_id: 0.83, Q2.question_id: None}
    assert len(client.payloads) == 1
    assert call.output_tokens == 0 and call.cached_input_tokens == 200
    # $0.10 per 1M uncached input tokens, cached at a tenth, output free.
    assert call.cost_usd == pytest.approx((1000 + 200 * 0.1) * 0.10 / 1_000_000)
    path = tmp_path / "answers.jsonl"
    rows = ans.AnswerStore(path).put_call(call)
    assert sum(row.cost_usd for row in rows) == pytest.approx(call.cost_usd)
    stored = ans.AnswerStore(path)
    assert stored.get(image.key, Q1.question_id, call.model_id).error is None
    assert stored.get(image.key, Q2.question_id, call.model_id).error == "refusal"
    assert stored.answers_for(image.key, call.model_id) == call.answers


def test_decisions_router_edges(image: ans.ImageRef) -> None:
    low = ans.DecisionsRouter(client=_Decisions(SimpleNamespace(
        answers=[SimpleNamespace(type="predicate", name=Q1.question_id, probability=0.49)],
        usage=SimpleNamespace(input_tokens=10, input_tokens_details=None),
    )))
    assert low.ask(image, [Q1]).answers == {Q1.question_id: NO}

    class _Raw:  # an SDK without a typed decisions resource
        def __init__(self) -> None:
            self.seen: list[tuple[str, dict]] = []

        def post(self, path: str, *, body: dict, cast_to: Any) -> dict:
            self.seen.append((path, body))
            return {"answers": [], "usage": {}}

    raw = _Raw()
    empty = ans.DecisionsRouter(client=raw).ask(image, [Q1])
    assert raw.seen[0][0] == "/decisions" and empty.error == "no_usable_answers"
    assert empty.question_errors == {Q1.question_id: "missing_answer"}

    with pytest.raises(KeyError):
        ans.DecisionsRouter("decisions/unknown")
    with pytest.raises(KeyError):
        ans.DecisionsRouter("decisions/gemini-decision-2")
    with pytest.raises(ValueError, match="at most"):
        ans.DecisionsRouter(client=_Decisions({})).ask(
            image, [ans.Question(f"q{i}", "?") for i in range(401)])


def test_decisions_rejects_duplicate_reply_names_and_preserves_siblings(image: ans.ImageRef) -> None:
    client = _Decisions({"answers": [
        {"type": "predicate", "name": Q2.question_id, "probability": 0},
        {"type": "predicate", "name": Q1.question_id, "probability": 1},
        {"type": "predicate", "name": Q2.question_id, "probability": 1},
        {"type": "predicate", "name": ["bad"], "probability": 0.9},
    ]})
    call = ans.DecisionsRouter(client=client).ask(image, [Q1, Q2])
    assert call.error is None and call.question_errors == {Q2.question_id: "invalid_answer"}
    assert call.answers == {Q1.question_id: YES, Q2.question_id: UNKNOWN}
    assert call.probabilities == {Q1.question_id: 1, Q2.question_id: None}


def test_decisions_router_prices_cache_writes(image: ans.ImageRef) -> None:
    # Since general availability the shared input is cached by default and
    # cache writes are billed; they are reported inside input_tokens.
    response = {
        "answers": [{"type": "predicate", "name": Q1.question_id, "probability": 0.2}],
        "usage": {"input_tokens": 1500, "input_tokens_details": {
            "cached_tokens": 0, "cache_write_tokens": 1100}},
    }
    call = ans.DecisionsRouter(client=_Decisions(response)).ask(image, [Q1])
    assert call.cache_creation_input_tokens == 1100
    assert call.probabilities == {Q1.question_id: 0.2} and call.answers[Q1.question_id] == NO
    assert call.cost_usd == pytest.approx((400 + 1100 * 1.25) * 0.10 / 1_000_000)


def test_fake_router_takes_a_probability_from_its_strategy(image: ans.ImageRef) -> None:
    router = ans.FakeRouter("m1", strategy=lambda model, img, q: 0.8 if q is Q1 else 0.1)
    call = router.ask(image, [Q1, Q2])
    assert call.answers == {Q1.question_id: YES, Q2.question_id: NO}
    assert call.probabilities == {Q1.question_id: 0.8, Q2.question_id: 0.1}


def test_build_router_dispatches_by_id() -> None:
    assert isinstance(ans.build_router("decisions/gpt-6-luna", client=object()), ans.DecisionsRouter)
    assert isinstance(
        ans.build_router("openai/gpt-6-luna-low", client=_OpenAI("{}")), ans.RegistryRouter)
    known = ans.known_router_ids()
    assert "decisions/gpt-6-luna" in known and "anthropic/claude-haiku-5-5-low" in known


def test_decisions_router_through_the_real_sdk_on_loopback(image: ans.ImageRef) -> None:
    """The installed openai SDK, pointed at a local fake server: the generic
    POST path must hand back the parsed reply (a bare ``dict`` cast made the
    SDK raise after the billed request had gone out)."""
    import http.server

    openai = pytest.importorskip("openai")
    seen: list[dict[str, Any]] = []
    reply = {
        "answers": [{"type": "predicate", "name": Q1.question_id, "probability": 0.91}],
        "usage": {"input_tokens": 1400,
                  "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 1200}},
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append({"path": self.path, "body": json.loads(body)})
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: Any) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = openai.OpenAI(api_key="test-key", max_retries=0,
                               base_url=f"http://127.0.0.1:{server.server_port}/v1")
        call = ans.DecisionsRouter(client=client).ask(image, [Q1])
    finally:
        server.shutdown()
    assert len(seen) == 1 and seen[0]["path"] == "/v1/decisions"
    assert seen[0]["body"]["questions"][0]["name"] == Q1.question_id
    assert call.error is None and call.answers == {Q1.question_id: YES}
    assert call.probabilities == {Q1.question_id: 0.91}
    assert call.input_tokens == 1400 and call.cache_creation_input_tokens == 1200
    assert call.cost_usd == pytest.approx((200 + 1200 * 1.25) * 0.10 / 1_000_000)


def test_each_hosted_judge_has_its_own_lane_and_the_pool_rolls(image: ans.ImageRef) -> None:
    """A slow judge does not hold back a fast one, and a lane submits its next
    job as soon as one of its calls returns, not after a whole block."""
    lock = threading.Lock()
    inflight: dict[str, int] = {}
    peak: dict[str, int] = {}
    done_at: dict[str, list[float]] = {}

    class _Timed(ans.FakeRouter):
        def __init__(self, model_id: str, delay: float) -> None:
            super().__init__(model_id)
            self.delay = delay

        def ask(self, image: ans.ImageRef, questions: Any) -> ans.RouterCall:
            with lock:
                inflight[self.model_id] = inflight.get(self.model_id, 0) + 1
                peak[self.model_id] = max(peak.get(self.model_id, 0), inflight[self.model_id])
            time.sleep(self.delay)
            try:
                return super().ask(image, questions)
            finally:
                with lock:
                    inflight[self.model_id] -= 1
                    done_at.setdefault(self.model_id, []).append(time.monotonic())

    slow, fast = _Timed("openai/slow", 0.05), _Timed("google/fast", 0.005)
    jobs = [(router, image, [Q1]) for _ in range(12) for router in (slow, fast)]
    start = time.monotonic()
    calls = ans.ask_many(jobs, concurrency=3)
    assert [c.model_id for c in calls] == [r.model_id for r, _, _ in jobs]
    assert peak == {"openai/slow": 3, "google/fast": 3}
    # The fast judge finished its 12 calls long before the slow one's 4 rounds.
    assert max(done_at["google/fast"]) - start < 0.6 * (max(done_at["openai/slow"]) - start)


def test_ask_stream_stops_submitting_when_the_check_raises(image: ans.ImageRef) -> None:
    class Stop(Exception):
        pass

    routers = [ans.FakeRouter("openai/a"), ans.FakeRouter("google/b")]
    jobs = [(router, image, [Q1]) for _ in range(10) for router in routers]
    seen: list[int] = []
    budget = {"left": 5}

    def before() -> None:
        if budget["left"] <= 0:
            raise Stop
        budget["left"] -= 1

    with pytest.raises(Stop):
        for index, call in ans.ask_stream(jobs, concurrency=2, before_submit=before):
            seen.append(index)
    # Every submitted call was still handed back before the stop was raised.
    assert len(seen) == 5 and len(set(seen)) == 5


def test_ask_stream_keeps_a_lane_busy_while_one_call_is_slow(image: ans.ImageRef) -> None:
    order: list[int] = []

    class _Slow(ans.FakeRouter):
        def ask(self, image: ans.ImageRef, questions: Any) -> ans.RouterCall:
            time.sleep(0.2 if questions[0] is Q2 else 0.005)
            return super().ask(image, questions)

    router = _Slow("openai/a")
    jobs = [(router, image, [Q2])] + [(router, image, [Q1]) for _ in range(9)]
    for index, _call in ans.ask_stream(jobs, concurrency=2):
        order.append(index)
    assert order[-1] == 0 and sorted(order) == list(range(10))


def test_ask_stream_can_keep_the_judges_in_step(image: ans.ImageRef) -> None:
    """With max_lead a cap that binds part way leaves both judges with about
    the same number of answers; without it the fast judge runs ahead."""

    class _Delay(ans.FakeRouter):
        def __init__(self, model_id: str, delay: float) -> None:
            super().__init__(model_id)
            self.delay = delay

        def ask(self, image: ans.ImageRef, questions: Any) -> ans.RouterCall:
            time.sleep(self.delay)
            return super().ask(image, questions)

    class Stop(Exception):
        pass

    def run(max_lead: int | None) -> dict[str, int]:
        slow, fast = _Delay("openai/slow", 0.03), _Delay("google/fast", 0.001)
        jobs = [(router, image, [Q1]) for _ in range(40) for router in (slow, fast)]
        got = {"openai/slow": 0, "google/fast": 0}
        t0 = time.monotonic()

        def before() -> None:
            if time.monotonic() - t0 > 0.15:
                raise Stop

        with pytest.raises(Stop):
            for _index, call in ans.ask_stream(jobs, concurrency=2, before_submit=before,
                                               max_lead=max_lead):
                got[call.model_id] += 1
        return got

    free, step = run(None), run(2)
    assert free["google/fast"] - free["openai/slow"] > 10
    assert abs(step["google/fast"] - step["openai/slow"]) <= 2


def test_a_provider_error_keeps_what_tells_billing_from_a_rate_limit() -> None:
    class OpenAIError(Exception):
        code = "insufficient_quota"
        type = "insufficient_quota"

    long_429 = ("Error code: 429 - {'error': {'message': 'You exceeded your current quota, "
                "please check your plan and billing details. For more information on this "
                "error, read the docs: https://platform.openai.com/docs/guides/error-codes/"
                "api-errors.', 'type': 'insufficient_quota', 'param': None, "
                "'code': 'insufficient_quota'}}")
    text = ans.provider_error_text(OpenAIError(long_429))
    assert ans.is_billing_error(text) and not ans.is_rate_limited(text)
    # The same text without the attributes is still caught from the full text.
    plain = ans.provider_error_text(RuntimeError(long_429))
    assert "billing_refusal" in plain and ans.is_billing_error(plain)

    class GeminiError(Exception):
        code = 429
        status = "RESOURCE_EXHAUSTED"

    gemini = ans.provider_error_text(GeminiError(
        "429 RESOURCE_EXHAUSTED. You exceeded your current quota, please check your plan "
        "and billing details."))
    assert ans.is_rate_limited(gemini) and not ans.is_billing_error(gemini)


def test_the_decisions_client_is_built_once_with_a_bounded_timeout(monkeypatch) -> None:
    import sys
    import types

    built: list[dict] = []

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            time.sleep(0.01)
            built.append(kwargs)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    from pipeline.providers import auth

    monkeypatch.setattr(auth, "get_secret", lambda name: "test-key")
    router = ans.DecisionsRouter(next(iter(ans.DECISIONS_MODELS)))
    threads = [threading.Thread(target=router._ensure_client) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(built) == 1
    assert built[0]["timeout"] == ans.DECISIONS_TIMEOUT_S
    assert built[0]["max_retries"] == ans.DECISIONS_SDK_RETRIES


# ---------------------------------------------------------------------------
# Google's Decisions API (gemini-decision-2), through a fake httpx transport


class _GResponse:
    def __init__(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = json.dumps(body) if body is not None else "<html>bad gateway</html>"

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


class _GTransport:
    """Stands in for httpx.Client: replays a list of replies, records posts."""

    def __init__(self, *replies: _GResponse | BaseException) -> None:
        self.replies = list(replies)
        self.posts: list[dict[str, Any]] = []

    def post(self, url: str, *, json: dict, headers: dict) -> _GResponse:  # noqa: A002
        self.posts.append({"url": url, "json": json, "headers": headers})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _gemini(*replies: _GResponse | BaseException) -> tuple[ans.GeminiDecisionsRouter, _GTransport]:
    transport = _GTransport(*replies)
    return ans.GeminiDecisionsRouter(client=transport, api_key="test-key"), transport


def _g_ok(**answers: float) -> _GResponse:
    return _GResponse(200, {
        "answers": {k: {"type": "noul", "noul": v, "confidence": 0.9} for k, v in answers.items()},
        "usage": {"total_input_tokens": 1500,
                  "input_tokens_by_modality": [{"modality": "text", "tokens": 240},
                                               {"modality": "image", "tokens": 1260}],
                  "total_output_tokens": 0, "total_tokens": 1500},
    })


@pytest.fixture()
def no_sleep(monkeypatch) -> None:
    from pipeline.providers import retries

    monkeypatch.setattr(retries.time, "sleep", lambda s: None)


def test_gemini_decisions_router_builds_noul_questions_and_reads_p_yes(image: ans.ImageRef) -> None:
    router, transport = _gemini(_g_ok(**{Q1.question_id: 0.83, Q2.question_id: 0.12}))
    call = router.ask(image, [Q1, Q2])

    post = transport.posts[0]
    assert post["url"] == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert post["headers"]["x-goog-api-key"] == "test-key"
    body = post["json"]
    assert body["model"] == "gemini-decision-2"
    assert body["questions"] == {
        Q1.question_id: {"type": "noul", "instructions": Q1.text},
        Q2.question_id: {"type": "noul", "instructions": Q2.text},
    }
    text, img = body["input"]
    assert text == {"type": "text", "text": ans.DECISIONS_INPUT_TEXT}
    assert img["type"] == "image" and img["mime_type"].startswith("image/") and img["data"]
    assert "resolution" not in img  # the API's default unless the spec names one
    assert call.error is None and call.attempts == 1
    assert call.answers == {Q1.question_id: YES, Q2.question_id: NO}
    assert call.probabilities == {Q1.question_id: 0.83, Q2.question_id: 0.12}
    assert call.input_tokens == 1500 and call.output_tokens == 0 and call.cached_input_tokens == 0
    # $0.10 per 1M input tokens, no cache discount, output free.
    assert call.cost_usd == pytest.approx(1500 * 0.10 / 1_000_000)
    spec = ans.DECISIONS_MODELS["decisions/gemini-decision-2"]
    assert spec["probability"] == ans.DECISIONS_MODELS["decisions/gpt-6-luna"]["probability"] == "P(yes)"


def test_gemini_decisions_router_edges(image: ans.ImageRef) -> None:
    # Missing or odd entries stay unknown; nothing usable is an error.
    router, _ = _gemini(_GResponse(200, {"answers": {
        Q1.question_id: {"type": "choice", "choice": "a"},
        "not_asked": {"type": "noul", "noul": 0.9},
    }, "usage": {}}))
    call = router.ask(image, [Q1])
    assert call.answers == {Q1.question_id: UNKNOWN} and call.error == "no_usable_answers"
    assert call.question_errors == {Q1.question_id: "invalid_answer"}
    assert call.cost_usd is None

    # Exactly the threshold routes yes, as in the OpenAI router.
    edge, _ = _gemini(_g_ok(**{Q1.question_id: 0.5}))
    assert edge.ask(image, [Q1]).answers == {Q1.question_id: YES}

    with pytest.raises(KeyError):
        ans.GeminiDecisionsRouter("decisions/gpt-6-luna")
    with pytest.raises(ValueError, match="at most"):
        _gemini(_g_ok())[0].ask(image, [ans.Question(f"q{i}", "?") for i in range(1001)])
    assert isinstance(ans.build_router("decisions/gemini-decision-2", client=object()),
                      ans.GeminiDecisionsRouter)
    assert isinstance(ans.build_router("decisions/gpt-6-luna", client=object()), ans.DecisionsRouter)
    assert "decisions/gemini-decision-2" in ans.known_router_ids()
    assert ans.router_lane(ans.GeminiDecisionsRouter(client=object(), api_key="k")) is None


@pytest.mark.parametrize("p, answer", [(0.5, YES), (0.49, NO)])
def test_a_photo_tree_starts_with_the_request_of_the_simple_question(image: ans.ImageRef, p: float, answer: str) -> None:
    simple = zero_shot_question(GENAI_BINARY.classes, GENAI_BINARY.positive_class)
    first = ans.Question(question_id(simple.instructions), simple.instructions)
    openai = _Decisions({"answers": [{"type": "predicate", "name": simple.name, "probability": p}]})
    gemini, transport = _gemini(_g_ok(**{simple.name: p}))
    prepared = prepare_image_for_labeling(image.path, max_size=image.max_image_size)
    for router in (ans.DecisionsRouter(client=openai), gemini):
        call = router.ask(image, [first])
        sent = openai.payloads[-1] if router is not gemini else transport.posts[-1]["json"]
        assert sent == DecisionsClient(router.model_id).build_payload(prepared.bytes_, prepared.mime_type, simple)
        # The answer belongs to the tree's own question.
        assert call.error is None and not call.question_errors
        assert call.answers == {first.question_id: answer} and call.probabilities == {first.question_id: p}
        # Next to another question it is one of the tree's questions, under its own id.
        assert router.ask(image, [first, Q1]).question_errors == {
            first.question_id: "missing_answer", Q1.question_id: "missing_answer"}
        sent = openai.payloads[-1] if router is not gemini else transport.posts[-1]["json"]
        assert ans.DECISIONS_INPUT_TEXT in json.dumps(sent) and simple.name not in json.dumps(sent)


@pytest.mark.parametrize("bad", [True, "0.6", None, -0.01, 1.01, float("nan"), float("inf")])
def test_decisions_bad_probability_never_becomes_a_vote(image: ans.ImageRef, bad: Any) -> None:
    openai = ans.DecisionsRouter(client=_Decisions({"answers": [
        {"type": "predicate", "name": Q1.question_id, "probability": bad},
        {"type": "predicate", "name": Q2.question_id, "probability": 0},
    ]}))
    gemini, _ = _gemini(_g_ok(**{Q1.question_id: bad, Q2.question_id: 0}))
    for router in (openai, gemini):
        call = router.ask(image, [Q1, Q2])
        assert call.error is None and call.question_errors == {Q1.question_id: "invalid_answer"}
        assert call.answers == {Q1.question_id: UNKNOWN, Q2.question_id: NO}
        assert call.probabilities == {Q1.question_id: None, Q2.question_id: 0}
        with pytest.raises(ValueError, match="threshold"):
            type(router)(threshold=bad)


def test_decisions_refusal_and_omission_keep_distinct_reasons(image: ans.ImageRef) -> None:
    refusal = {"type": "refusal", "name": Q1.question_id}
    client = _Decisions({"answers": [refusal], "usage": {"input_tokens": 240}})
    gemini, transport = _gemini(_GResponse(200, {
        "answers": {Q1.question_id: {"type": "refusal"}}, "usage": {"total_input_tokens": 240},
    }))
    for router in (ans.DecisionsRouter(client=client), gemini):
        with pytest.raises(ValueError, match="unique"):
            router.ask(image, [Q1, Q1])
        call = router.ask(image, [Q1, Q2])
        assert call.error == "no_usable_answers"
        assert call.question_errors == {Q1.question_id: "refusal", Q2.question_id: "missing_answer"}
        rows = ans.AnswerStore().put_call(call)
        assert [r.error for r in rows] == ["refusal", "missing_answer"]
        assert all(r.answer == UNKNOWN and r.probability is None for r in rows)
        assert sum(r.cost_usd for r in rows) == pytest.approx(240 * 0.10 / 1_000_000)
    assert len(client.payloads) == len(transport.posts) == 1


def test_gemini_decisions_rate_limit_is_retried_then_read_as_a_rate_limit(
        image: ans.ImageRef, no_sleep: None) -> None:
    limited = _GResponse(429, {"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED",
        "message": "You exceeded your current quota, please check your plan and billing details.",
        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3s"}],
    }})
    # Retried by the router, then answered.
    router, transport = _gemini(limited, _g_ok(**{Q1.question_id: 0.7}))
    call = router.ask(image, [Q1])
    assert call.error is None and call.attempts == 2 and len(transport.posts) == 2

    # Still limited after the router's own retries: the guard reads a rate
    # limit (pause and re-ask), never a billing refusal.
    router, transport = _gemini(limited)
    call = router.ask(image, [Q1])
    assert call.answers == {Q1.question_id: UNKNOWN}
    assert len(transport.posts) == 1 + ans.DECISIONS_SDK_RETRIES
    assert ans.is_rate_limited(call.error) and not ans.is_billing_error(call.error)
    assert "429" in call.error and "RESOURCE_EXHAUSTED" in call.error
    guard = ans.ProviderGuard(sleep=lambda s: None)
    assert guard.note(call, guard.stamp()) == "rate_limited"


def test_gemini_decisions_outage_reads_as_unavailable(image: ans.ImageRef, no_sleep: None) -> None:
    import httpx

    down = _GResponse(503, {"error": {"code": 503, "status": "UNAVAILABLE",
                                      "message": "The model is overloaded."}})
    call = _gemini(down)[0].ask(image, [Q1])
    assert ans.is_unavailable(call.error) and not ans.is_billing_error(call.error)

    # A gateway's HTML page (no JSON) and a lost connection also count as outages.
    assert ans.is_unavailable(_gemini(_GResponse(502, None))[0].ask(image, [Q1]).error)
    router, transport = _gemini(httpx.ConnectError("connection refused"))
    call = router.ask(image, [Q1])
    assert ans.is_unavailable(call.error) and len(transport.posts) == 1 + ans.DECISIONS_SDK_RETRIES
    guard = ans.ProviderGuard(sleep=lambda s: None)
    assert guard.note(call, guard.stamp()) == "unavailable"


@pytest.mark.parametrize("status,body", [
    (403, {"error": {"code": 403, "status": "PERMISSION_DENIED",
                     "message": "This API method requires billing to be enabled."}}),
    (400, {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                     "message": "API key not valid. Please pass a valid API key."}}),
    (429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                     "message": "Your prepayment credits are depleted. Please go to AI Studio."}}),
])
def test_gemini_decisions_billing_refusal_stops_at_once(
        image: ans.ImageRef, no_sleep: None, status: int, body: dict) -> None:
    router, transport = _gemini(_GResponse(status, body))
    call = router.ask(image, [Q1])
    assert len(transport.posts) == 1  # never retried
    assert ans.is_billing_error(call.error) and "billing_refusal" in call.error
    guard = ans.ProviderGuard(sleep=lambda s: None)
    assert guard.note(call, guard.stamp()) == "billing"
    with pytest.raises(ans.RouterBilling):
        guard.check()


@pytest.mark.parametrize("status", [400, 429, 503])
def test_gemini_decisions_safety_block_is_its_own_error(
        image: ans.ImageRef, no_sleep: None, status: int) -> None:
    router, transport = _gemini(_GResponse(status, {"error": {
        "code": "image_safety", "message": "Request blocked due to safety violations."}}))
    call = router.ask(image, [Q1])
    assert len(transport.posts) == 1 and call.error == "safety_block:image_safety"
    assert call.answers == {Q1.question_id: UNKNOWN}
    guard = ans.ProviderGuard(sleep=lambda s: None)
    assert guard.note(call, guard.stamp()) == "error"


@pytest.mark.parametrize("tokens", [None, True, -1, 0, 1.5, "NaN"])
def test_decisions_bad_usage_keeps_answers_unpriced(image: ans.ImageRef, tokens: Any) -> None:
    openai = ans.DecisionsRouter(client=_Decisions({
        "answers": [{"name": Q1.question_id, "type": "predicate", "probability": 1}],
        "usage": {"input_tokens": tokens},
    }))
    gemini, _ = _gemini(_GResponse(200, {
        "answers": {Q1.question_id: {"type": "noul", "noul": 1}},
        "usage": {"total_input_tokens": tokens},
    }))
    for router in (openai, gemini):
        call = router.ask(image, [Q1])
        assert call.input_tokens is None and call.cost_usd is None
        assert call.answers == {Q1.question_id: YES}


def test_decisions_inconsistent_usage_and_unreadable_success_are_unpriced(
        image: ans.ImageRef) -> None:
    openai = ans.DecisionsRouter(client=_Decisions({
        "answers": [], "usage": {"input_tokens": 100, "input_tokens_details": {
            "cached_tokens": 60, "cache_write_tokens": 50}},
    }))
    gemini, transport = _gemini(_GResponse(200, None))
    for router in (openai, gemini):
        call = router.ask(image, [Q1])
        assert call.cost_usd is None and call.question_errors == {Q1.question_id: "missing_answer"}
    assert len(transport.posts) == 1


def test_the_gemini_decisions_client_is_built_once_with_a_bounded_timeout(monkeypatch) -> None:
    import httpx

    built: list[dict] = []

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            time.sleep(0.01)
            built.append(kwargs)

    monkeypatch.setattr(httpx, "Client", FakeClient)
    from pipeline.providers import auth

    monkeypatch.setattr(auth, "get_secret", lambda name: f"key-for-{name}")
    router = ans.GeminiDecisionsRouter()
    threads = [threading.Thread(target=router._ensure_client) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(built) == 1 and built[0]["timeout"] == ans.DECISIONS_TIMEOUT_S
    assert router._api_key == f"key-for-{auth.GEMINI_API_KEY_VAR}"
