"""Offline checks for example selection and first-split evidence."""
import json
import math
from pathlib import Path

import pytest

from pipeline.tree.answers import ImageRef, RouterCall
from scripts import build_tree_study as report
from scripts.tree_examples import packets, question, score_training

YES, NO = "gen_ai", "not_gen_ai"
TRUTH = {str(i): (YES if i < 10 else NO) for i in range(20)}
SCORES = dict(zip(TRUTH, [0, .99, .9, .1, .48, .49, .51, .42, .57, .54] * 2))


def test_uncertainty_means_near_half_and_balanced():
    rows = packets(TRUTH, SCORES)
    assert rows == packets(dict(reversed(list(TRUTH.items()))), SCORES)
    assert set(rows["uncertain"]) == {str(i) for i in (*range(4,10), *range(14,20))}
    assert rows["uncertain"] != rows["random"]
    assert [TRUTH[i] for i in rows["uncertain"]] == [TRUTH[i] for i in rows["random"]]
    for ids in rows.values():
        assert len(set(ids)) == 12 and sum(TRUTH[i] == YES for i in ids) == 6


@pytest.mark.parametrize("bad", [None, True, -1, 2, math.nan, math.inf])
def test_invalid_probabilities(bad):
    with pytest.raises(ValueError):
        packets(TRUTH, {**SCORES, "1": bad})


def test_never_pad_or_include_another_role():
    with pytest.raises(ValueError):
        packets(TRUTH, {**SCORES, "other": .5})
    with pytest.raises(ValueError):
        packets({k: YES for k in TRUTH}, SCORES)
    with pytest.raises(ValueError):
        packets(TRUTH, SCORES, per_class=11)


class Router:
    model_id = "test"
    def __init__(self, price=.0001):
        self.price = price
        self.seen = []

    def ask(self, image, questions):
        assert questions == [question()]
        self.seen.append(image.image_id)
        q = question().question_id
        return RouterCall("test", image.image_id, image.key, [q], {q:"no"}, {q:.4}, cost_usd=self.price)


def test_logged_training_only(tmp_path):
    router = Router()
    log = tmp_path / "calls"
    scores, cost = score_training(router, [ImageRef("a"), ImageRef("b")], log, .1)
    assert scores == {"a": .4, "b": .4} and cost == .0002
    assert {json.loads(x)["image_id"] for x in log.read_text().splitlines()} == {"a", "b"}
    with pytest.raises(FileExistsError):
        score_training(router, [], log, .1)


@pytest.mark.parametrize("cap,price", [(.00001, .01), (.1, None)])
def test_stop_before_budget_or_when_usage_missing(cap, price, tmp_path):
    router = Router(price)
    with pytest.raises(RuntimeError):
        score_training(router, [ImageRef(str(i)) for i in range(20)], tmp_path / "calls", cap)
    assert len(router.seen) <= 4


def test_public_scores_use_positive_label_and_count_every_image():
    assert report.rates(TRUTH, {k:NO for k in TRUTH})["recall"] == 0
    assert report.rates(TRUTH, {k:YES for k in TRUTH})["fpr"] == 1
    with pytest.raises(ValueError):
        report.rates(TRUTH, {**TRUTH, "0": None})
    with pytest.raises(ValueError):
        report.response("no", .5)
    with pytest.raises(ValueError):
        report.price([dict(cost_usd=None)])


def test_release_counts_and_interpretation():
    path = Path(__file__).resolve().parents[1] / "web" / "tree-study.json"
    data = json.loads(path.read_text())["studies"][0]
    assert data["fingerprint"] == report.FINGERPRINT
    spent = 0
    for r in data["runs"]:
        assert r["direct"]["correct"] + r["fixed"] - r["lost"] == r["final"]["correct"]
        assert r["direct"]["unanswered"] == r["final"]["unanswered"] == 0
        assert sum(s["status"] == "accepted" for s in r["steps"]) == sum(bool(n["question"]) for n in r["nodes"])
        spent += r["cost_usd"] + r["direct"]["cost_usd"] + r["final"]["cost_usd"]
        spent += r["sampling"]["scan_cost_usd"]
        for arm in r["sampling"]["arms"]:
            spent += arm["cost_usd"] + arm.get("final", {}).get("cost_usd",0)
            assert arm["step"]["examples"] == arm["n"] == 12
            if "final" in arm:
                assert arm["final"]["correct"] == arm["step"]["after"]["correct"]
    assert math.isclose(spent, data["cost_usd"])
    assert not any(s in path.read_text() for s in ("image_id", "sample_id", "dev_golden_", "data:image"))
