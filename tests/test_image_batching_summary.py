"""Offline unit checks for the aggregate development-only comparison."""
import pytest

from scripts.summarize_image_batching import NEG, POS, counts, majority, paired, sensitivity, uncertainty


def test_disagreement_with_one_missing_judge_is_unanswered():
    truth = {"a": POS, "b": POS, "c": NEG, "d": NEG, "e": NEG}
    votes = {"one": {"a": POS, "b": NEG, "c": POS, "d": NEG},
             "two": {"a": POS, "b": POS, "c": NEG, "d": NEG},
             "three": {"c": POS, "e": NEG}}
    guesses = majority(truth, votes)
    assert guesses == {"a": POS, "c": POS, "d": NEG}
    assert counts(truth, guesses) == dict(correct=2, caught=1, false_alarms=1, unanswered=2)
    assert paired(truth, votes["one"], guesses) == dict(both_answered=3, fixed=0, broken=0)
    assert paired(truth, votes["two"], guesses) == dict(both_answered=3, fixed=0, broken=1)
    assert paired(truth, guesses, votes["two"]) == dict(both_answered=3, fixed=1, broken=0)


def test_uncertainty_uses_paired_clusters_and_percentage_points():
    truth = {k: POS if k % 2 else NEG for k in range(200)}
    before = {k: NEG for k in truth}
    after = {k: POS if k % 20 < 2 else NEG for k in truth}
    ranges = uncertainty(truth, [(before, after), (before, after)], draws=50)
    assert ranges == {"recall_points": [10, 10], "fpr_points": [10, 10]}
    assert uncertainty(truth, [(after, before)], draws=50)["fpr_points"] == [-10, -10]
    with pytest.raises(ValueError):
        uncertainty(dict(list(truth.items())[:199]), [(before, after)], draws=50)


def test_incomplete_read_uses_only_paired_items_in_sensitivity():
    truth = {1: POS, 2: POS, 3: NEG, 4: NEG}
    result = sensitivity(truth, {1: POS, 3: NEG, 4: POS}, {1: NEG, 2: POS, 3: POS})
    assert result["positives"] == result["negatives"] == 1
    assert result["at_10"]["caught"] == 1
    assert result["at_10"]["false_alarms"] == 0
    assert result["at_20"]["caught"] == 0
    assert result["at_20"]["false_alarms"] == 1
