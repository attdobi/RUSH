"""Exercise reporting and spend boundaries without contacting any provider."""
import json
from pathlib import Path

import pytest

from pipeline.providers.decisions import DecisionResult
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS
from scripts import run_zero_shot_baseline as zs


def test_provider_choice_survives_tie_in_log_and_confidence_band(tmp_path):
    class Stub:
        def ask(self, *args, **kwargs):
            return DecisionResult("stub", probabilities={"1": .5, "7": .5}, top="7",
                                  confidence=.93, confidence_source="provider",
                                  provider_choice="7", cost_usd=.00001)

    path = tmp_path / "calls.jsonl"
    items = [dict(path=Path("example"), image_id="a", truth="7", set="benchmark")]
    zs.run_one("stub", Stub(), items, zs.zero_shot_question(list("0123456789"), None),
               MNIST_MULTICLASS, concurrency=1, max_cost_usd=1,
               max_image_size=(28, 28), calls_path=path)
    row = json.loads(path.read_text())
    assert row["provider_choice"] == row["pred_plain_rule"] == "7"
    assert row["confidence_source"] == "provider"
    scores = zs.score_run([row], MNIST_MULTICLASS)["benchmark"]
    assert scores["plain_rule"]["right"] == scores["by_confidence"][0]["right"] == 1
    assert zs.predict(row["probabilities"], MNIST_MULTICLASS) is None
    del row["provider_choice"]  # older records stored the original prediction
    assert zs.score_run([row], MNIST_MULTICLASS)["benchmark"]["plain_rule"]["right"] == 1


def test_error_never_supplies_a_cut_or_credit():
    row = dict(probabilities={"yes": .97}, truth="gen_ai", confidence=.99, error="refusal")
    scores = zs.score_run([dict(row, set=s) for s in zs.SETS], GENAI_BINARY)["benchmark"]
    assert "cut_from_validation" not in scores
    assert scores["plain_rule"]["right"] == scores["coverage"] == 0
    assert scores["refusals"] == scores["plain_rule"]["unanswered"] == 1
    assert scores["cost_usd"] is None and scores["usd_per_1000_images"] is None
    assert zs.predict({"no": 1}, GENAI_BINARY) is None


ARGS = ["--area", "MNIST_Digits", "--split-plan",
        str(zs.ROOT / "data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json"),
        "--apis", "decisions/gpt-6-luna", "--dry-run"]


@pytest.mark.parametrize("args", [["--max-cost-usd", "nan"], ["--limit", "0"],
                                   ["--concurrency", "-1"], ["--sets", "benchmark,benchmark"],
                                   ["--apis", "decisions/gpt-6-luna,decisions/gpt-6-luna"]])
def test_invalid_preflight(args):
    assert zs.main(ARGS + args) == 2


def test_missing_truth_does_not_shrink_sample(monkeypatch):
    monkeypatch.setattr(zs.exp, "load_truth_labels", lambda *a, **kw: {})
    assert zs.main(ARGS) == 2


@pytest.mark.parametrize("cost,code,status,count", [
    (None, 5, "stopped_unpriced", 1), (.00001, 6, "incomplete", 4)])
def test_unpriced_or_refused_questions_are_never_a_finished_run(
        tmp_path, monkeypatch, cost, code, status, count):
    def refuse(*args, **kwargs):
        return DecisionResult("stub", error="refusal", cost_usd=cost)
    monkeypatch.setattr(zs.FakeDecisions, "ask", refuse)
    assert zs.main(ARGS + ["--limit", "2", "--concurrency", "1",
                           "--out-dir", str(tmp_path)]) == code
    run = json.loads(next(tmp_path.glob("*/run.json")).read_text())
    assert run["status"] == status and run["calls"] == count
    assert run["scores"]["benchmark"]["coverage"] == 0
    assert run["scores"]["benchmark"]["unsubmitted"] == (2 if cost is None else 0)
    if cost is None:
        assert run["cost_usd"] is None and run["usd_per_1000_images"] is None
        assert run["unpriced_calls"] == 1
