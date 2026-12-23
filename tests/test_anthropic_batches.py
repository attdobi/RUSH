"""Claude's answers at half price: the same run as always, sent in batches. The SDK is real, the server is not."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import httpx
import pytest
from anthropic import Anthropic
from PIL import Image

from pipeline.experiment.judge_pass import REFUSED_FOR_MONEY
from pipeline.io_paths import mint_run_id
from pipeline.providers import anthropic_batches, anthropic_files, kg_label, retries
from pipeline.providers.anthropic_client import FIVE_MINUTES, AnthropicClient
from pipeline.providers.ontology import MNIST_ONTOLOGY
from scripts import run_bulk_labeling
from tests.test_runner_batch import _read_jsonl

HAIKU = "anthropic/claude-haiku-5-5-low"
IDS = [f"d{n}" for n in range(5)]


class BreaksOff(httpx.SyncByteStream):
    """A connection that is lost while a file comes in."""

    def __init__(self, chunks) -> None:
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks
        raise httpx.ReadError("the line is down")


class Server:
    """Answers with a digit that depends on the picture alone."""

    def __init__(self) -> None:
        self.direct: list[dict] = []
        self.batches: dict[str, list[dict]] = {}
        self.canceled: list[str] = []
        self.looks = 0
        # What happens to the request with this number in a batch, and how often a look fails or finds no end.
        self.fate: dict[int, dict] = {}
        self.busy = 0
        self.unreadable: set[int] = set()
        # How many of the next result files break off in the middle.
        self.breaks = 0

    def message(self, params: dict, tier: str, *, readable: bool = True) -> dict:
        blocks = params["messages"][0]["content"]
        picture = next(b for b in blocks if b["type"] == "image")["source"]
        digit = hashlib.sha256(json.dumps(picture, sort_keys=True).encode()).digest()[0] % 10
        item = dict(image_id="img001", label=str(digit), conf_score=.9, reasoning="one closed loop")
        return dict(id="msg_1", type="message", role="assistant", model=params["model"], stop_reason="end_turn",
                    stop_sequence=None,
                    content=[dict(type="text", text=json.dumps(dict(items=[item])) if readable else "a digit")],
                    usage=dict(input_tokens=700, output_tokens=60, cache_read_input_tokens=600,
                               cache_creation_input_tokens=0, service_tier=tier))

    def _batch(self, key: str) -> dict:
        ended = self.busy <= 0
        n = len(self.batches[key])
        return dict(id=key, type="message_batch", processing_status="ended" if ended else "in_progress",
                    request_counts=dict(processing=0 if ended else n, succeeded=n if ended else 0, errored=0,
                                        canceled=0, expired=0),
                    created_at="2026-12-23T16:00:00Z", expires_at="2026-12-24T16:00:00Z", ended_at=None,
                    archived_at=None, cancel_initiated_at=None, results_url=f"https://api.anthropic.com/r/{key}")

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/messages":
            self.direct.append(json.loads(request.content))
            return httpx.Response(200, json=self.message(self.direct[-1], "standard"))
        if path == "/v1/messages/batches":
            key = f"msgbatch_{len(self.batches)}"
            self.batches[key] = json.loads(request.content)["requests"]
            return httpx.Response(200, json=self._batch(key))
        key = path.split("/")[-2 if path.endswith(("/cancel", "/results")) else -1]
        if path.endswith("/cancel"):
            self.canceled.append(key)
        elif path.endswith("/results") or path.startswith("/r/"):
            lines = [dict(custom_id=one["custom_id"], result=self.fate.get(n) or dict(
                type="succeeded", message=self.message(one["params"], "batch", readable=n not in self.unreadable)))
                for n, one in enumerate(self.batches[key])]
            # In any order, says the documentation.
            sent = [(json.dumps(line) + "\n").encode() for line in reversed(lines)]
            if self.breaks:
                self.breaks -= 1
                return httpx.Response(200, stream=BreaksOff(sent[:2]))
            return httpx.Response(200, content=b"".join(sent))
        else:
            self.looks += 1
            self.busy -= 1
            if self.busy == 1:
                return httpx.Response(529, json=dict(type="error", error=dict(type="overloaded_error", message="")))
        return httpx.Response(200, json=self._batch(key))


@pytest.fixture
def world(tmp_path, monkeypatch):
    for n, name in enumerate(IDS):
        Image.effect_noise((28, 28), 30 + n).convert("L").save(tmp_path / f"{name}.png")
    (tmp_path / "m.jsonl").write_text("".join(json.dumps(dict(
        sample_id=name, repo_rel_path=str(tmp_path / f"{name}.png"), label="1", split="dev_golden",
        truth_tier="gold_candidate")) + "\n" for name in IDS))
    server = Server()
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    monkeypatch.setattr(anthropic_batches, "LOOK_EVERY_S", 0)
    monkeypatch.setattr(retries.time, "sleep", lambda _: None)
    monkeypatch.setattr(run_bulk_labeling.signal, "signal", lambda *_: None)
    # The option sets these for its process, so the test has to put them back.
    for name in (anthropic_files.ONCE_VAR, anthropic_files.UNTIL_VAR):
        monkeypatch.setenv(name, "")

    def sdk(self):
        self._client = Anthropic(api_key="none", max_retries=0,
                                 http_client=httpx.Client(transport=httpx.MockTransport(server)))
        return self._client

    monkeypatch.setattr(AnthropicClient, "_build_client", sdk)

    def label(*options):
        run_id = mint_run_id()
        code = run_bulk_labeling.main([
            "--area", "MNIST_Digits", "--models", HAIKU, "--policy-version", "v0.0", "--batch-size", "1",
            "--manifest", str(tmp_path / "m.jsonl"), "--sample-ids", ",".join(IDS), "--prompt-version", kg_label.BRIEF,
            "--runs-root", str(tmp_path / "data/runs"), "--run-id", run_id, "--no-score", "--concurrency", "4",
            "--live", "--allow-spend", *options])
        folder = tmp_path / "data/runs" / run_id
        rows = {name: _read_jsonl(folder / name) if (folder / name).is_file() else []
                for name in ("label_votes.jsonl", "costs.jsonl", "errors.jsonl")}
        return SimpleNamespace(code=code, votes={v["image_id"]: v["label"] for v in rows["label_votes.jsonl"]},
                               costs=rows["costs.jsonl"], errors=rows["errors.jsonl"],
                               manifest=json.loads((folder / "run_manifest.json").read_text())
                               if folder.is_dir() else {})

    return SimpleNamespace(server=server, label=label, waiting=tmp_path / "data/half-price")


def _usd(run):
    return sum(row["cost_usd"] for row in run.costs)


def _in_order(requests):
    return sorted(json.dumps(params, sort_keys=True) for params in requests)


def test_a_run_in_batches_is_the_same_run_at_half_the_price(world):
    usual = world.label()
    asked, world.server.direct = world.server.direct, []
    world.server.busy = 3    # In progress, then overloaded, then done. The SDK looks once more, for the address.
    cheap = world.label("--half-price")
    ((batch, sent),) = world.server.batches.items()
    assert world.server.direct == [] and world.server.looks == 4
    assert _in_order(one["params"] for one in sent) == _in_order(asked)
    assert usual.code == cheap.code == 0 and cheap.votes == usual.votes and len(cheap.votes) == len(IDS)
    assert _usd(cheap) == pytest.approx(_usd(usual) / 2) and _usd(usual) > 0
    assert cheap.manifest["cost"]["total_cost_usd"] == pytest.approx(_usd(cheap))
    assert cheap.manifest["half_price"] == dict(batches=[batch], requests=5, answered=5, waited_s=0)
    assert "half_price" not in usual.manifest and list(world.waiting.iterdir()) == []


def test_many_requests_go_out_in_several_batches(world, monkeypatch):
    monkeypatch.setattr(anthropic_batches, "PART_REQUESTS", 2)
    assert len(world.label("--half-price").votes) == 5
    assert [len(sent) for sent in world.server.batches.values()] == [2, 2, 1]
    monkeypatch.setattr(anthropic_batches, "PART_BYTES", 1)
    assert len(world.label("--half-price").votes) == 5
    assert [len(sent) for sent in list(world.server.batches.values())[3:]] == [1] * 5


def test_a_request_without_an_answer_costs_nothing_and_is_missing(world):
    world.server.fate = {1: dict(type="expired")}
    run = world.label("--half-price")
    assert len(run.votes) == len(run.costs) == 4 and world.server.direct == []
    assert [error["reason"] for error in run.errors] == ["provider_error:NotAnswered"]
    assert run.manifest["half_price"]["requests"] == 5 and run.manifest["half_price"]["answered"] == 4


def test_an_empty_account_ends_the_run_and_the_next_one_pays_only_for_the_rest(world, monkeypatch, capsys):
    credit = "Your credit balance is too low to access the Anthropic API."
    world.server.fate = {3: dict(type="errored", error=dict(
        type="error", error=dict(type="invalid_request_error", message=credit)))}
    refused = world.label("--half-price")
    assert refused.code == REFUSED_FOR_MONEY and refused.votes == {} and world.server.direct == []
    assert "1 requests were refused for money" in capsys.readouterr().err
    assert len(list(world.waiting.iterdir())) == 1
    # The account has credit again. Four answers are there, and only the fifth request goes out.
    monkeypatch.setattr(anthropic_batches, "_is_running", lambda process: False)
    run = world.label("--half-price")
    assert run.code == 0 and len(run.votes) == 5 and world.server.direct == []
    assert [len(sent) for sent in world.server.batches.values()] == [5, 1]
    assert run.manifest["half_price"]["batches"] == ["msgbatch_0", "msgbatch_1"]
    assert run.manifest["half_price"]["requests"] == run.manifest["half_price"]["answered"] == 5
    assert list(world.waiting.iterdir()) == []


def test_answers_that_break_off_on_the_way_are_fetched_again(world):
    world.server.breaks = 2
    run = world.label("--half-price")
    assert len(run.votes) == 5 and len(world.server.batches) == 1 and world.server.breaks == 0


def test_an_unreadable_answer_is_asked_for_once_more_at_the_usual_price(world, monkeypatch):
    world.server.unreadable = {2}
    run = world.label("--half-price")
    assert len(run.votes) == 5 and len(world.server.direct) == 1
    assert Counter(round(row["cost_usd"] * 1e9) for row in run.costs).most_common() == [(53000, 5), (106000, 1)]
    # That is for a few. If many requests are not the ones that were sent, the run must not pay for them twice.
    monkeypatch.setattr(anthropic_batches, "FEW", 0)
    run = world.label("--half-price")
    assert len(run.votes) == 4 and len(world.server.direct) == 1


def test_what_a_run_that_died_had_sent_is_used_and_not_sent_again(world, monkeypatch):
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    with monkeypatch.context() as patch:
        patch.setattr(anthropic_batches.HalfPrice, "wait", lambda self: (_ for _ in ()).throw(SystemExit("killed")))
        patch.setattr(anthropic_batches.HalfPrice, "_cancel", lambda self, part: None)
        for process in (os.getpid(), gone.pid):
            patch.setattr(anthropic_batches.os, "getpid", lambda process=process: process)
            with pytest.raises(SystemExit):
                world.label("--half-price")
    assert len(world.server.batches) == 2 and len(list(world.waiting.iterdir())) == 2
    # The batch of a run that is alive stays with that run. The other one is taken over, once.
    assert world.label("--half-price").manifest["half_price"]["batches"] == ["msgbatch_1"]
    assert world.label("--half-price").manifest["half_price"]["batches"] == ["msgbatch_2"]
    (left,) = world.waiting.iterdir()
    assert json.loads(left.read_text())["batch_id"] == "msgbatch_0"
    # Its answers are gone after a month.
    left.write_text(json.dumps(dict(batch_id="msgbatch_0", requests=5, sent_at=time.time() - 29 * 86_400)))
    left.rename(left.with_name(left.name.replace(str(os.getpid()), str(gone.pid))))
    assert world.label("--half-price").manifest["half_price"]["batches"] == ["msgbatch_3"]
    assert list(world.waiting.iterdir()) == []


def test_a_run_that_is_stopped_cancels_what_is_open_and_can_be_taken_up_again(world, monkeypatch):
    def stop(_):
        raise SystemExit("stopped")

    world.server.busy = 9
    with monkeypatch.context() as patch:
        patch.setattr(anthropic_batches.time, "sleep", stop)
        with pytest.raises(SystemExit):
            world.label("--half-price")
    assert world.server.canceled == ["msgbatch_0"] and len(list(world.waiting.iterdir())) == 1
    monkeypatch.setattr(anthropic_batches, "_is_running", lambda process: False)
    world.server.busy, world.server.fate = 0, {4: dict(type="canceled")}
    again = world.label("--half-price")
    # The one that was canceled goes out alone.
    assert [len(sent) for sent in world.server.batches.values()] == [5, 1]
    assert len(again.votes) == 5 and list(world.waiting.iterdir()) == []


@pytest.mark.parametrize("options", [("--models", "openai/gpt-6-luna-low"), ("--prompt-version", "rubric-v2")])
def test_only_claude_with_a_brief_prompt_answers_in_batches(world, capsys, options):
    assert world.label("--half-price", *options).code == 2 and not world.server.batches
    assert "--half-price needs" in capsys.readouterr().err


def test_no_photo_is_kept_and_what_all_requests_share_is_kept_for_five_minutes(world, tmp_path, monkeypatch):
    """An hour in the cache costs double. That is for photos that will be read again."""
    index = tmp_path / "uploads.json"
    uploads = anthropic_files.Uploads(index)
    uploads.prepared_as = anthropic_files.settings(max_size=MNIST_ONTOLOGY.max_image_size, jpeg_quality=85)
    uploads.files = {anthropic_files.fingerprint((tmp_path / f"{name}.png").read_bytes()): dict(
        file_id=f"file_{name}", expires_at=time.time() + 99_999, sha256="0" * 64, width=280, height=280,
        byte_size=9) for name in IDS}
    uploads.save()
    anthropic_files._read.cache_clear()
    monkeypatch.setenv(anthropic_files.FILES_VAR, str(index))
    run = world.label("--half-price")
    (sent,) = world.server.batches.values()
    blocks = [block for one in sent for block in one["params"]["messages"][0]["content"]]
    assert {b["source"]["type"] for b in blocks if b["type"] == "image"} == {"file"} and len(run.votes) == 5
    marks = [b for b in blocks if "cache_control" in b]
    assert len(marks) == 5 and all(b["type"] == "text" and b["cache_control"] == FIVE_MINUTES for b in marks)
    # An upload may end before the batch is answered. Such a photo is sent in full, in both passes.
    soon = anthropic_files.Uploads(index)
    next(iter(soon.files.values()))["expires_at"] = time.time() + 20 * 3600
    soon.save()
    anthropic_files._read.cache_clear()
    run = world.label("--half-price")
    sent = list(world.server.batches.values())[-1]
    kinds = Counter(b["source"]["type"] for one in sent for b in one["params"]["messages"][0]["content"]
                    if b["type"] == "image")
    assert kinds == {"file": 4, "base64": 1} and len(run.votes) == 5 and world.server.direct == []
