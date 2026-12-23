"""Where the money of the studies went, counted from made-up records. No model is called."""
from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import cost_review as review

HAIKU, GRAPH_RUN, READING = "anthropic/claude-haiku-5-5-low", "exp-1", "final-1"


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _line(role, stage, usd, **tokens):
    return {"role": role, "stage": stage, "model_id": HAIKU, "cost_usd": usd, "calls": 10, **tokens}


@pytest.fixture
def data(tmp_path):
    images = [f"i{n}" for n in range(600)]
    _write(tmp_path / "studies" / "study-1" / "study.json", {
        "study": "digits", "study_id": "study-1", "started_at": "2026-12-22T18:00", "live": True, "cost_usd_total": 10.0,
        "steps": [
            {"kind": "judges", "spend": {"rows": [_line("judge", "training", 1.0)]}},
            {"kind": "graph", "records": [{"kind": "graph", "id": GRAPH_RUN}], "spend": {"rows": [
                _line("drafter", "draft", 2.0), _line("judge", "draft_check", 3.0), _line("judge", "validation", 1.5)]}},
            {"kind": "final", "records": [{"kind": "final", "id": READING}],
             "spend": {"rows": [_line("judge", "final", 2.0)]}}]})
    _write(tmp_path / "studies" / "study-0" / "study.json", {
        "study": "a rehearsal", "study_id": "study-0", "started_at": "2026-12-22T18:00", "live": False, "steps": []})
    _write(tmp_path / "experiments" / GRAPH_RUN / "experiment.json", {
        "cycles": [{"k": 0}, {"k": 1, "status": "accepted", "draft_screen": {"screens": [
            {"n_common": 400, "good_ids": images[:60], "bad_ids": images[60:70], "pass": True, "cost_usd": 0.5},
            {"n_common": 400, "good_ids": images[:10], "bad_ids": images[10:70], "pass": False, "cost_usd": 0.5}]}}],
        "pool": [{"status": "kept", "by_example": True, "trial": {"cost_usd": 0.25}}, {"status": "failed"}]})
    folder = tmp_path / "final-readings" / READING
    _write(folder / "final.json", {"per_request": 1, "primary_reader": HAIKU, "cost_usd_total": 2.0, "runs": [
        {"policy": "graph", "readers": [HAIKU], "cost_usd": 1.0}]})
    # The graph gets 300 of 600 right that the simple question gets wrong, and nothing the other way.
    _write(folder / "answers.json", {"images": images, "truth": ["8"] * 600, "columns": [
        {"reader": HAIKU, "policy": "graph", "answers": ["8"] * 600},
        {"reader": HAIKU, "policy": "simple question", "answers": ["8", "3"] * 300},
        {"reader": "another", "policy": "graph", "answers": ["3"] * 600}]})
    return tmp_path


def test_every_dollar_of_a_study_has_a_job(data):
    found = list(review.studies(data, "2026-12-22"))
    assert [study["study_id"] for study in found] == ["study-1"]        # Rehearsals cost nothing.
    assert review.jobs(found)["by_study"]["digits study-1"] == {
        "total": 10.0, "first answers": 1.0, "writers": 2.0, "trying drafts on training images": 3.0,
        "checks on validation images": 1.5, "final readings": 2.0, "in no step": 0.5}
    assert list(review.studies(data, "2026-12-23")) == []


def test_a_line_is_split_by_the_prices_of_its_model():
    # Haiku 5.5: $0.10 for a million tokens in, a tenth of that from the cache, $0.50 out.
    parts = review.parts_of({"model_id": HAIKU, "cost_usd": 0.7, "output_tokens": 1e6, "cached_input_tokens": 1e7})
    assert parts == pytest.approx({"output": 0.5, "cache": 0.1, "input": 0.1})


def test_drafts_are_counted_by_kind(data):
    (run,) = review.drafts(data, review.studies(data, "2026"))
    assert run["drafts"] == {"words": {"failed": 1}, "pictures": {"kept": 1}, "counted": {}}
    assert (run["steps"], run["kept_steps"], run["tried_usd"]["pictures"]) == (1, 1, 0.25)


def test_a_clear_result_needs_few_images_and_no_difference_needs_all(data):
    (reading,) = review.finals(data, review.studies(data, "2026"))
    (names,) = reading["comparisons"]
    found = reading["comparisons"][names]
    assert names == "graph against simple question" and found["right_more"] == 300
    assert found["in_blocks"] == {"images": 250, "nine_in_ten_done_by": 250, "said": {"better": 1.0}}
    assert found["enough"] == 30
    even = np.tile([1, -1, 0, 0], 150)
    assert review.in_blocks(even, shuffles=50)["said"].get("no difference", 0) > .9
    assert review.enough(even) is None


def test_the_paired_test_is_two_sided_and_exact():
    assert review.sign_p(0, 0) == review.sign_p(5, 5) == 1.0
    assert review.sign_p(0, 5) == review.sign_p(5, 0) == pytest.approx(0.0625)
    # Above 1,000 changes an approximation takes over. It agrees with the exact value next to it.
    assert review.sign_p(540, 461) == pytest.approx(review.sign_p(540, 460), rel=.15)


def test_a_hopeless_check_stops_early_and_a_good_one_is_read_to_the_end(data):
    rows = review.by_outcome(review.checks(data, review.studies(data, "2026")))
    good, bad = (next(row for row in rows if row["passed"] is passed) for passed in (True, False))
    assert good["stops"]["from 50%"] == {"share_read": 1.0, "stopped": 0.0}
    assert bad["stops"]["from 50%"] == {"share_read": 0.5, "stopped": 1.0}
    assert (good["checks"], good["images"], good["usd"]) == (1, 400, 0.5)
