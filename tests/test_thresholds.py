"""Offline cross-checks for validation-only binary calibration."""
from itertools import product

import pytest

from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS
from pipeline.scoring.thresholds import best_cut, pick_binary_cut, pick_cut
from pipeline.tree import trace


def test_ties_use_the_first_longest_run_and_its_upper_middle() -> None:
    assert best_cut([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [5, 3, 5, 5, 5, 5]) == 0.5
    assert best_cut([0.1, 0.2, 0.3, 0.4, 0.5], [5, 5, 1, 5, 5]) == 0.2
    assert pick_binary_cut([0.1, 0.1, 0.2, 0.2], [True, False, True, False]) == 0.2


def test_tree_and_direct_cuts_match_on_all_small_labelings() -> None:
    # Repeated and off-grid scores, including exact zero and one.
    scores = [0.137, 1.0, 0.137, 0.65, 0.0, 0.65]
    classes = GENAI_BINARY.classes
    positive = GENAI_BINARY.positive_class
    for truths in product(classes, repeat=len(scores)):
        expected = pick_cut(scores, truths, GENAI_BINARY)
        traces = [{"truth": t, "soft": {"label_probs": {positive: p}}}
                  for t, p in zip(truths, scores)]
        curve = trace.probability_cut_curve(traces, classes, positive)
        assert [row["cut"] for row in curve] == sorted(set(scores))
        chosen = trace.pick_cut(curve)
        assert chosen["cut"] == expected
        assert chosen["right"] == max(sum((p >= cut) == (t == positive)
                                          for p, t in zip(scores, truths))
                                      for cut in scores)


def test_no_binary_cut_for_empty_or_multiclass_inputs() -> None:
    assert pick_binary_cut([], []) is None
    assert pick_cut([0.7], ["7"], MNIST_MULTICLASS) is None
    with pytest.raises(ValueError):
        pick_binary_cut([0.1], [])
    for invalid in (True, "0.2", float("nan"), float("inf"), -0.1, 1.01):
        with pytest.raises(ValueError):
            pick_binary_cut([invalid], [True])
        invalid_trace = {"truth": "gen_ai", "soft": {"label_probs": {"gen_ai": invalid}}}
        assert trace.probability_coverage([invalid_trace], "gen_ai")["unanswered"] == 1
