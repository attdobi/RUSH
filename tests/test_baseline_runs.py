"""web/baseline-runs.json: every model out of the box. The prompt on the Run page is the one the code sends, each rate
and each cost follows from the counts beside it, and nothing in the file names an image."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.labeling.image_prep import prepare_image_bytes
from pipeline.policy_iterator import load_policy_markdown
from pipeline.providers.batch_results import batch_caption
from pipeline.providers.decisions import INPUT_TEXT
from pipeline.providers.kg_label import MAX_REASON_TOKENS, brief_prompt

REPO = Path(__file__).resolve().parents[1]
DATA = json.loads((REPO / "web/baseline-runs.json").read_text(encoding="utf-8"))
AREAS = pytest.mark.parametrize("area", ["MNIST_Digits", "Generative_AI"])
SAMPLE = REPO / "data/images"


@AREAS
def test_the_prompt_on_the_page_is_the_one_the_code_sends(area):
    shown = DATA["areas"][area]
    seed = load_policy_markdown(REPO / "policy-graph" / area / "v0.0")
    assert (shown["instruction"], shown["question"]) == brief_prompt(seed, area=area)
    assert DATA["request"] == {
        "image_line": batch_caption(1), "choice_line": INPUT_TEXT, "reason_tokens": MAX_REASON_TOKENS}


def _rates(count):
    if "right" in count:  # Digits: 50 of each, so the mean over the ten digits follows from the sum.
        images = count.get("images", 500)
        return count["right"] / images, (images - count["right"]) / (9 * images)
    return count["found"] / count["ai"], count["flagged"] / count["real"]


@AREAS
def test_every_rate_follows_from_its_counts(area):
    shown = DATA["areas"][area]
    assert {run["model"] for run in shown["runs"]} == set(DATA["models"])
    for run in shown["runs"]:
        first = run.get("first_answers")
        for count in filter(None, (run, run.get("whole"), first)):
            assert (count["recall"], count["fpr"]) == pytest.approx(_rates(count), abs=1e-6), run["model"]
        # A missing answer counts as wrong, a refusal too, so every model is scored on the same images.
        refused = run.get("no_answer", {}).get("refused", 0)
        if area == "MNIST_Digits":
            assert run["images"] == shown["images"]["count"] and sum(run["by_class"]) == run["right"]
            assert run["right"] + sum(run.get("no_answer", {}).values()) <= run["images"]
        else:
            assert run["ai"] + run["real"] == shown["images"]["count"]
            assert not first or first["ai"] + first["real"] + refused == shown["images"]["count"]


@AREAS
def test_every_model_belongs_to_one_set_and_each_bill_is_split_by_model(area):
    shown = DATA["areas"][area]
    cards, *paid = shown["sets"]
    assert (cards["where"], cards["cost_usd"]) == ("cards", 0)
    assert sorted(model for one in shown["sets"] for model in one["models"]) == sorted(DATA["models"])
    for bill in paid:
        runs = [run for run in shown["runs"] if run["model"] in bill["models"]]
        assert {DATA["models"][run["model"]]["where"] for run in runs} == {bill["where"]} == {"api"}
        spend = bill["spend"]
        assert bill["cost_usd"] == spend["total_usd"] == pytest.approx(sum(row["cost_usd"] for row in spend["rows"]))
        assert sorted(row["cost_usd"] for row in spend["rows"]) == sorted(run["cost_usd"] for run in runs)
        assert {row["calls"] for row in spend["rows"]} == {shown["images"]["count"]}
        for run in runs:  # A picture that the provider refused has no bill.
            read = shown["images"]["count"] - run.get("no_answer", {}).get("refused", 0)
            assert run["per_1000_usd"] == pytest.approx(run["cost_usd"] / read * 1000, abs=2e-6)


@pytest.mark.parametrize("area, shown, public", [
    ("MNIST_Digits", "baseline-digit.jpg", "mnist-classification/source-datasets/mnist/6/f20704.png"),
    ("Generative_AI", "baseline-photo.jpg",
     "genai-classification/sample/midjourney/ai_generated/dev_golden_0053_image_2785.jpg"),
])
def test_the_picture_is_in_the_public_sample_and_looks_as_the_models_get_it(area, shown, public):
    picture = DATA["areas"][area]["picture"]
    ready = prepare_image_bytes((SAMPLE / public).read_bytes(), max_size=(512, 512))
    assert (picture["src"], picture["px"], ready.width) == (shown, ready.width, ready.height)
    assert (REPO / "web" / shown).read_bytes() == ready.bytes_


def test_a_run_holds_counts_and_one_answer_to_the_public_digit_and_names_no_image():
    fields = {"model", "thinking", "day", "closed", "loaded", "at_once", "per_second", "seconds", "tokens", "cost_usd",
              "per_1000_usd", "held_usd", "example", "images", "right", "by_class", "found", "ai", "flagged", "real",
              "recall", "fpr", "whole", "no_answer", "asked_again", "first_answers", "note", "beside"}
    for shown in DATA["areas"].values():
        for run in shown["runs"]:
            assert set(run) <= fields, run["model"]
            assert set(run.get("example", {})) <= {"label", "conf_score", "reasoning"}
    assert not any("example" in run for run in DATA["areas"]["Generative_AI"]["runs"])
