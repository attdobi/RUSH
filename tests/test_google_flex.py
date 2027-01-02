"""Google's answers at half price: the same run as always, on the flex tier. The SDK is real, the server is not."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from pipeline.io_paths import mint_run_id
from pipeline.providers import gemini_client, kg_label, retries
from scripts import run_bulk_labeling
from tests.test_runner_batch import _read_jsonl

CARBON = "google/gemini-4-carbon-low"
IDS = [f"d{n}" for n in range(6)]


class Server:
    """Answers with a digit that depends on the picture alone, on the tier that was asked for."""

    def __init__(self) -> None:
        self.asked: list[dict] = []
        self.waits_s: set[float] = set()
        # The tiers it really answers on, one per request, where it names them, and how often it has no room first.
        self.tiers: list[str | None] = []
        self.in_header = True
        self.full = 0

    def __call__(self, _transport, request: httpx.Request) -> httpx.Response:
        if self.full:
            self.full -= 1
            return httpx.Response(503, json=dict(error=dict(code=503, status="UNAVAILABLE", message="high demand")))
        body = json.loads(request.content)
        self.asked.append(body)
        self.waits_s.add(request.extensions["timeout"]["read"])
        picture = next(part for part in body["contents"][0]["parts"] if "inlineData" in part)
        digit = hashlib.sha256(picture["inlineData"]["data"].encode()).digest()[0] % 10
        item = dict(image_id="img001", label=str(digit), conf_score=.9, reasoning="one closed loop")
        tier = self.tiers.pop() if self.tiers else body.get("serviceTier", "standard")
        header = {"x-gemini-service-tier": tier} if tier and self.in_header else {}
        beside_the_tokens = {} if header or not tier else dict(serviceTier=tier)
        return httpx.Response(200, headers=header, json=dict(
            candidates=[dict(content=dict(role="model", parts=[dict(text=json.dumps(dict(items=[item])))]),
                             finishReason="STOP")],
            usageMetadata=dict(promptTokenCount=1600, candidatesTokenCount=60, thoughtsTokenCount=200,
                               **beside_the_tokens)))


@pytest.fixture
def world(tmp_path, monkeypatch):
    for n, name in enumerate(IDS):
        Image.effect_noise((28, 28), 30 + n).convert("L").save(tmp_path / f"{name}.png")
    (tmp_path / "m.jsonl").write_text("".join(json.dumps(dict(
        sample_id=name, repo_rel_path=str(tmp_path / f"{name}.png"), label="1", split="dev_golden",
        truth_tier="gold_candidate")) + "\n" for name in IDS))
    server, pauses = Server(), []
    monkeypatch.setenv("GEMINI_API_KEY", "none")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *request: server(*request))
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    monkeypatch.setattr(retries.random, "uniform", lambda *_: 0)
    monkeypatch.setattr(retries.retry_call, "__kwdefaults__",
                        {**retries.retry_call.__kwdefaults__, "sleep": pauses.append})

    def label(*options, models=CARBON):
        run_id = mint_run_id()
        code = run_bulk_labeling.main([
            "--area", "MNIST_Digits", "--models", models, "--policy-version", "v0.0", "--batch-size", "1",
            "--manifest", str(tmp_path / "m.jsonl"), "--sample-ids", ",".join(IDS), "--prompt-version", kg_label.BRIEF,
            "--runs-root", str(tmp_path / "data/runs"), "--run-id", run_id, "--no-score",
            "--live", "--allow-spend", *options])
        folder = tmp_path / "data/runs" / run_id
        rows = {name: _read_jsonl(folder / name) if (folder / name).is_file() else []
                for name in ("label_votes.jsonl", "costs.jsonl", "errors.jsonl")}
        return SimpleNamespace(code=code, votes={v["image_id"]: v["label"] for v in rows["label_votes.jsonl"]},
                               usd=sum(row["cost_usd"] for row in rows["costs.jsonl"]), errors=rows["errors.jsonl"],
                               manifest=json.loads((folder / "run_manifest.json").read_text())
                               if folder.is_dir() else {})

    return SimpleNamespace(server=server, label=label, pauses=pauses)


def test_a_run_on_the_flex_tier_is_the_same_run_at_half_the_price(world):
    usual = world.label()
    asked, world.server.asked = world.server.asked, []
    assert world.server.waits_s == {120} and usual.usd == pytest.approx(6 * (1600 * 4 + 260 * 20) / 1e6)
    cheap = world.label("--half-price")
    assert world.server.waits_s == {120, 900}
    assert world.server.asked == [{**body, "serviceTier": "flex"} for body in asked]
    assert usual.code == cheap.code == 0 and cheap.votes == usual.votes and len(cheap.votes) == len(IDS)
    assert cheap.usd == pytest.approx(usual.usd / 2)
    assert cheap.manifest["cost"]["total_cost_usd"] == pytest.approx(cheap.usd)
    assert cheap.manifest["half_price"] == dict(tier="flex", answered_on=dict(flex=6))
    assert "half_price" not in usual.manifest


@pytest.mark.parametrize("in_header", [True, False])
def test_an_answer_from_another_tier_costs_the_usual_price(world, in_header):
    """Google names the tier in a header or beside the token counts. The installed SDK knows only the header."""
    world.server.in_header = in_header
    world.server.tiers = ["standard", None]
    run = world.label("--half-price", "--concurrency", "4")
    assert len(run.votes) == 6 and run.usd == pytest.approx((4 / 2 + 2) * (1600 * 4 + 260 * 20) / 1e6)
    assert run.manifest["half_price"]["answered_on"] == {"flex": 4, "standard": 1, "not named": 1}


def test_a_model_that_is_not_on_the_tier_is_not_asked_for_long(world, monkeypatch):
    monkeypatch.setattr(gemini_client, "FEW", 2)
    world.server.tiers = ["standard"] * 6
    run = world.label("--half-price")
    assert len(world.server.asked) == len(run.votes) == 3
    assert Counter(error["reason"] for error in run.errors) == {"provider_error:NotAtHalfPrice": 3}


def test_a_tier_without_room_is_asked_again_for_minutes(world):
    world.server.full = 6
    run = world.label("--half-price")
    assert len(run.votes) == 6 and world.pauses == [10, 20, 40, 80, 120, 120]


@pytest.mark.parametrize("models", [f"{CARBON},anthropic/claude-haiku-5-5-low", "openai/gpt-6-luna-none"])
def test_only_a_run_of_one_provider_that_offers_it(world, capsys, models):
    assert world.label("--half-price", models=models).code == 2 and not world.server.asked
    assert "--half-price needs" in capsys.readouterr().err
