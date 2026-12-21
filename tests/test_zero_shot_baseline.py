"""Zero-shot Decisions baseline: request shapes, reading the answers, billing
and retries, scores, and an offline rehearsal. No test opens a network
connection; every client is a local fake."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from pipeline.providers import decisions as dec
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS

ROOT = Path(__file__).resolve().parents[1]
YES_NO = dec.zero_shot_question(GENAI_BINARY.classes, GENAI_BINARY.positive_class)
DIGIT = dec.zero_shot_question(MNIST_MULTICLASS.classes, None)


@pytest.fixture()
def image(tmp_path: Path) -> Path:
    path = tmp_path / "img.png"
    Image.new("RGB", (28, 28), color=(10, 10, 10)).save(path, format="PNG")
    return path


class _OpenAI:
    """openai SDK stand-in with a typed decisions resource."""

    def __init__(self, response: Any) -> None:
        self.payloads: list[dict] = []
        outer = self

        class _Resource:
            def create(self, **payload: Any) -> Any:
                outer.payloads.append(payload)
                return response

        self.decisions = _Resource()


class _Resp:
    def __init__(self, status: int, body: Any) -> None:
        self.status_code, self._body, self.headers = status, body, {}
        self.text = json.dumps(body)

    def json(self) -> Any:
        return self._body


class _Http:
    """httpx.Client stand-in: replays replies, records posts."""

    def __init__(self, *replies: _Resp) -> None:
        self.replies, self.posts = list(replies), []

    def post(self, url: str, *, json: dict, headers: dict) -> _Resp:  # noqa: A002
        self.posts.append({"url": url, "json": json, "headers": headers})
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def _gemini(*replies: _Resp) -> tuple[dec.DecisionsClient, _Http]:
    http = _Http(*replies)
    return dec.DecisionsClient("decisions/gemini-decision-2", client=http, api_key="k",
                               sleep=lambda s: None), http


def test_zero_shot_questions() -> None:
    assert YES_NO.kind == "yes_no" and YES_NO.options == ("yes", "no")
    assert DIGIT.kind == "choice" and DIGIT.options == tuple("0123456789")
    with pytest.raises(ValueError):
        dec.DecisionQuestion("x", "choice", "?", choices=(("a", ""),))


def test_openai_predicate_and_choice_payloads_and_answers(image: Path) -> None:
    client = _OpenAI({"answers": [{"type": "predicate", "name": "is_ai_generated",
                                   "probability": 0.8}],
                      "usage": {"input_tokens": 300,
                                "input_tokens_details": {"cached_tokens": 100}}})
    res = dec.DecisionsClient("decisions/gpt-6-luna", client=client).ask(image, YES_NO)
    body = client.payloads[0]
    assert body["model"] == "gpt-6-luna"
    assert body["questions"] == [{"type": "predicate", "name": "is_ai_generated",
                                  "instructions": YES_NO.instructions}]
    parts = body["input"][0]["content"]
    assert parts[1]["type"] == "input_image" and parts[1]["image_url"].startswith("data:image/")
    assert res.error is None and res.top == "yes"
    assert res.probabilities == {"yes": 0.8, "no": pytest.approx(0.2)}
    assert res.confidence == 0.8 and res.confidence_source == "derived"
    assert res.cost_usd == pytest.approx((200 + 100 * 0.1) * 0.10 / 1e6)

    scores = dict.fromkeys(DIGIT.options, 0.0)
    scores.update({"7": 0.6, "1": 0.3, "3": 0.1})
    client = _OpenAI(SimpleNamespace(
        answers=[SimpleNamespace(type="choice", name="digit", choice="7", confidence=0.6,
                                 probabilities=[SimpleNamespace(value=k, probability=v)
                                                for k, v in scores.items()])],
        usage=SimpleNamespace(input_tokens=500, input_tokens_details=None)))
    res = dec.DecisionsClient("decisions/gpt-6-luna", client=client).ask(image, DIGIT)
    q = client.payloads[0]["questions"][0]
    assert q["type"] == "choice" and [c["value"] for c in q["choices"]] == list("0123456789")
    assert q["choices"][3]["description"] == "The digit 3 (three)"
    assert res.top == res.provider_choice == "7" and res.probabilities == scores
    assert res.confidence_source == "provider"
    assert res.confidence == 0.6 and res.cost_usd == pytest.approx(500 * 0.10 / 1e6)


def test_openai_refusal_is_explicit(image: Path) -> None:
    client = _OpenAI({"answers": [{"type": "refusal", "name": "is_ai_generated"}], "usage": {}})
    res = dec.DecisionsClient("decisions/gpt-6-luna", client=client).ask(image, YES_NO)
    assert res.error == "refusal" and res.probabilities == {} and res.top is None


def test_gemini_noul_and_choice_payloads_and_answers(image: Path) -> None:
    client, http = _gemini(_Resp(200, {
        "answers": {"is_ai_generated": {"type": "noul", "noul": 0.03, "confidence": 0.97}},
        "usage": {"total_input_tokens": 1400, "total_output_tokens": 0}}))
    res = client.ask(image, YES_NO)
    post = http.posts[0]
    assert post["url"].endswith("/v1beta/decisions") and post["headers"]["x-goog-api-key"] == "k"
    body = post["json"]
    assert body["questions"] == {"is_ai_generated": {"type": "noul",
                                                     "instructions": YES_NO.instructions}}
    img = body["input"][1]
    assert img["type"] == "image" and base64.b64decode(img["data"]) and img["mime_type"]
    assert res.top == "no" and res.probabilities["yes"] == 0.03 and res.confidence == 0.97
    assert res.confidence_source == "provider"
    assert res.cost_usd == pytest.approx(1400 * 0.10 / 1e6) and res.cached_tokens == 0

    client, http = _gemini(_Resp(200, {
        "answers": {"digit": {"type": "choice", "choice": "4", "confidence": 0.9,
                              "probabilities": {**dict.fromkeys(DIGIT.options, 0.0),
                                                "4": 0.9, "9": 0.1}}},
        "usage": {"total_input_tokens": 400}}))
    res = client.ask(image, DIGIT)
    q = http.posts[0]["json"]["questions"]["digit"]
    assert q["type"] == "choice" and q["criteria"]["0"] == "The digit 0 (zero)"
    assert res.top == res.provider_choice == "4" and res.confidence == 0.9


def test_gemini_rate_limit_is_retried_and_billing_stops(image: Path) -> None:
    limited = _Resp(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                    "message": "Resource has been exhausted (e.g. check quota)."}})
    ok = _Resp(200, {"answers": {"is_ai_generated": {"type": "noul", "noul": 0.9}},
                     "usage": {"total_input_tokens": 10}})
    client, http = _gemini(limited, ok)
    res = client.ask(image, YES_NO)
    assert res.error is None and res.attempts == 2 and not res.billing

    client, http = _gemini(limited)
    res = client.ask(image, YES_NO)
    assert len(http.posts) == 1 + dec.RETRIES and not res.billing and "429" in res.error

    for body in ({"error": {"code": 403, "status": "PERMISSION_DENIED",
                            "message": "This API method requires billing to be enabled."}},
                 {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                            "message": "Your prepayment credits are depleted."}}):
        client, http = _gemini(_Resp(body["error"]["code"], body))
        res = client.ask(image, YES_NO)
        assert res.billing and "billing_refusal" in res.error and len(http.posts) == 1

    client, http = _gemini(_Resp(400, {"error": {"code": "image_safety", "message": "blocked"}}))
    res = client.ask(image, YES_NO)
    assert res.error == "safety_block:image_safety" and not res.billing and len(http.posts) == 1


def test_openai_insufficient_quota_is_billing(image: Path) -> None:
    class QuotaError(Exception):
        status_code = 429
        body = {"error": {"code": "insufficient_quota", "type": "insufficient_quota"}}

    class _Raises:
        class decisions:  # noqa: N801
            @staticmethod
            def create(**_: Any) -> Any:
                raise QuotaError("You exceeded your current quota")

    res = dec.DecisionsClient("decisions/gpt-6-luna", client=_Raises()).ask(image, YES_NO)
    assert res.billing and "billing_refusal" in res.error


# ---------------------------------------------------------------------------
# Scores and the runner


@pytest.fixture()
def zs():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_zero_shot_baseline",
                                                  ROOT / "scripts" / "run_zero_shot_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_scores_binary_cut_from_validation_and_auc(zs) -> None:
    def row(s: str, t: str, p: float | None) -> dict:
        return {"set": s, "truth": t, "probabilities": {} if p is None else {"yes": p, "no": 1 - p},
                "confidence": None if p is None else max(p, 1 - p), "cost_usd": 0.0001,
                "input_tokens": 1000, "latency_ms": 500, "error": None if p is not None else "x"}

    rows = [row("validation", "gen_ai", p) for p in (0.04, 0.06, 0.3)] + \
           [row("validation", "not_gen_ai", p) for p in (0.0, 0.01, 0.02)] + \
           [row("benchmark", "gen_ai", p) for p in (0.05, 0.6, None)] + \
           [row("benchmark", "not_gen_ai", p) for p in (0.01, 0.07)]
    scores = zs.score_run(rows, GENAI_BINARY)
    val, bench = scores["validation"], scores["benchmark"]
    assert val["plain_rule"]["right"] == 3  # only the three real images at 0.5
    assert val["cut_from_validation"]["cut"] == 0.04 and val["cut_from_validation"]["right"] == 6
    assert val["auc"] == 1.0
    b = bench["cut_from_validation"]
    assert b["cut"] == 0.04 and b["right"] == 3 and b["unanswered"] == 1  # unanswered is wrong
    assert b["recall"] == pytest.approx(2 / 3) and b["fpr"] == 0.5
    assert bench["plain_rule"]["right"] == 3 and bench["errors"] == 1
    assert bench["usd_per_1000_images"] == pytest.approx(0.1)


def test_scores_multiclass_macro_rates(zs) -> None:
    def row(t: str, top: str, conf: float) -> dict:
        return {"set": "benchmark", "truth": t, "probabilities": {top: conf}, "confidence": conf,
                "cost_usd": 0.0, "input_tokens": 1, "latency_ms": 1, "error": None}

    rows = [row("1", "1", 0.95), row("1", "7", 0.8), row("7", "7", 0.5), row("3", "3", 0.99)]
    b = zs.score_run(rows, MNIST_MULTICLASS)["benchmark"]
    pr = b["plain_rule"]
    assert pr["right"] == 3 and pr["recall"] == pytest.approx((0.5 + 1 + 1) / 3)
    # FPR per class: "1" 0/2, "3" 0/3, "7" 1/3 (a "1" called "7").
    assert pr["fpr"] == pytest.approx((0 + 0 + 1 / 3) / 3)
    bands = {x["confidence"]: (x["n"], x["right"]) for x in b["by_confidence"]}
    assert bands["0.9 to 1.0"] == (2, 2) and bands["0.0 to 0.7"] == (1, 1)


def test_rehearsal_writes_a_record_per_api(zs, tmp_path: Path) -> None:
    plan = ROOT / "data" / "split-plans" / "MNIST_Digits.seed42.fit100.gate100.val200.json"
    code = zs.main(["--area", "MNIST_Digits", "--split-plan", str(plan), "--limit", "5",
                    "--apis", "decisions/gemini-decision-2,decisions/gpt-6-luna",
                    "--dry-run", "--out-dir", str(tmp_path)])
    assert code == 0
    runs = sorted(tmp_path.glob("zs-*/run.json"))
    assert len(runs) == 2
    rec = json.loads(runs[0].read_text())
    assert rec["status"] == "finished" and rec["calls"] == 10 and rec["sets"] == {
        "validation": 5, "benchmark": 5}
    assert rec["question"]["kind"] == "choice" and rec["calls_per_image"] == 1
    assert rec["split_plan"].startswith("data/split-plans/") and "kind" in rec
    lines = (runs[0].parent / "calls.jsonl").read_text().splitlines()
    assert len(lines) == 10 and json.loads(lines[0])["truth"] in tuple("0123456789")


def test_live_needs_a_cap_and_the_budget_stops_sending(zs, tmp_path: Path, image: Path) -> None:
    plan = ROOT / "data" / "split-plans" / "MNIST_Digits.seed42.fit100.gate100.val200.json"
    assert zs.main(["--area", "MNIST_Digits", "--split-plan", str(plan),
                    "--apis", "decisions/gpt-6-luna", "--live"]) == 2

    class _Costly:
        def ask(self, path: Path, q: Any, *, max_image_size: Any) -> dec.DecisionResult:
            return dec.DecisionResult(api="x", probabilities={"1": 1.0}, top="1",
                                      confidence=1.0, cost_usd=0.01)

    items = [{"image_id": f"i{n}", "set": "benchmark", "truth": "1", "path": image}
             for n in range(20)]
    out = zs.run_one("x", _Costly(), items, DIGIT, MNIST_MULTICLASS, concurrency=1,
                     max_cost_usd=0.035, max_image_size=(28, 28), calls_path=tmp_path / "c.jsonl")
    assert out["status"] == "stopped_budget" and len(out["rows"]) == 3
    assert out["spent_usd"] == pytest.approx(0.03)

    class _Refused:
        def ask(self, path: Path, q: Any, *, max_image_size: Any) -> dec.DecisionResult:
            return dec.DecisionResult(api="x", error="provider_error:X:billing_refusal:",
                                      billing=True)

    out = zs.run_one("x", _Refused(), items, DIGIT, MNIST_MULTICLASS, concurrency=2,
                     max_cost_usd=1.0, max_image_size=(28, 28), calls_path=tmp_path / "d.jsonl")
    assert out["status"] == "stopped_billing" and len(out["rows"]) <= 2
