"""Where the drafts of a growth run ended, counted from its record and its stored readings."""
from __future__ import annotations

import json

import pytest

from scripts import growth_funnel
from tests.test_equal_arms import grow  # noqa: F401 - fixture
from tests.test_hidden_rule import sets  # noqa: F401 - fixture
from tests.test_rule_pool import wide  # noqa: F401 - fixture


def _reading(root, run_id, labels, truth):
    folder = root / "data/runs" / run_id
    (folder / "scoring").mkdir(parents=True)
    (folder / "label_votes.jsonl").write_text("".join(
        json.dumps(dict(image_id=i, model_id="a", label=label)) + "\n" for i, label in labels.items()))
    (folder / "scoring/misalignment.json").write_text(json.dumps(
        {"records": [dict(image_id=i, sme_truth=truth[i], votes=[]) for i in labels]}))


def test_the_score_of_a_trial_leaves_out_what_a_rule_turns_away_from_its_label(tmp_path):
    # Two AI photos (a, b) were taken for real ones, and a real one (k) for AI. The rule speaks for "ai".
    truth = dict.fromkeys("abcdef", "ai") | dict.fromkeys("klmn", "real")
    first = {**truth, "a": "real", "b": "real", "k": "ai"}
    _reading(tmp_path, "first", first, truth)
    _reading(tmp_path, "again", first, truth)
    # Trial: it finds a, takes l for AI, no longer sees c, and lets k go. d, e, f and m, n were not read.
    after = dict(a="ai", b="real", c="real", d="ai", k="real", l="ai")
    _reading(tmp_path, "trial", after, truth)
    rule = {"rule_id": "k1-w1", "label": "real", "true": "ai", "favors": "ai", "status": "ranked", "step": 1,
            "trial": {"step": 1, "run_id": "trial", "fixed": 1, "broke": 1, "broke_in_all": 3.0, "net": -2}}
    state = {"cycles": [{"k": 1, "status": "skipped"}], "pool": [
        rule, {**rule, "rule_id": "k1-e2", "favors": "several", "true": "several", "label": "several"},
        {**rule, "rule_id": "k1-w3", "trial": None}],
        "passes": [{"run_id": name, "step": 1, "stage": "training"} for name in ("first", "again")] + [
            {"run_id": "trial", "step": 1, "stage": "draft_check"}]}
    # One of the two right AI photos in the trial is lost, so two of the four in all. k is the only false alarm.
    assert growth_funnel.both_ways(state, tmp_path) == {"k1-w1": {
        "label": "ai", "score": -2, "away_fixed": 1.0, "away_broke": 2.0, "both_ways": round(1 - 3 + 1 - 2)}}


@pytest.mark.parametrize("options", ([], ["--example-pictures", "2", "--rules-by-example", "4"]))
def test_every_draft_of_a_run_ends_somewhere(wide, tmp_path, options):  # noqa: F811
    state, steps, _ = wide["go"]("Half one", "Nothing", "Too wide", options=["--k-max", "4", *options])
    run = growth_funnel.graph(state, most=5, answers=tmp_path)
    assert sum(run["fates"].values()) == run["drafts"] == len(state["pool"])
    assert run["fates"]["kept"] == sum(c["status"] == "accepted" for c in steps)
    checks = [c for s in run["steps"] for c in s["checks"]]
    assert sum(c["passed"] for c in checks) == sum(bool(s["validation"]) for s in run["steps"])
    assert run["fates"].get("refused in training", 0) == sum(not c["passed"] for c in checks)
    # "Too wide" also flags images that are right. Nobody was flagged before, so it turned no answer away from its label.
    named = {r["rule_id"]: r["title"] for r in state["pool"]}
    rows = [b for s in run["steps"] for b in s["both_ways"] if named[b["rule"]] == "Too wide"]
    assert rows and all((b["away_fixed"], b["away_broke"]) == (0, 0) and b["both_ways"] == b["score"] for b in rows)
    text = "\n".join(growth_funnel.lines(run))
    assert "both ways k1-w" in text and "recall [" in text and "together 1: " in text


def test_a_tree_says_why_each_question_was_not_kept():
    def split(status, reason=None, gate=None):
        return {"status": status, "gate": gate, "candidates": [{"valid": reason is None, "reject_reason": reason}]}

    ends = [growth_funnel.end_of(s) for s in (
        split("accepted"), split("stacked"), split("skipped", gate={"flips": {}}),
        split("skipped", "a child would hold 3 (0.4%) of the images"),
        split("skipped", "a child would hold 17 (2.1%) of the images"), split("skipped"))]
    assert ends == ["kept", "waits for a question below it", "refused at validation",
                    *["in training: a child would hold N (N) of the images"] * 2, "in training: not kept"]
