"""Validation-only binary calibration shared by direct and tree readouts."""
from __future__ import annotations

from typing import Sequence

from .tasks import ScoringTask


def is_probability(value: object) -> bool:
    """Only finite JSON numbers in [0, 1] are valid scores."""
    return type(value) in (int, float) and 0 <= value <= 1


def best_cut(cuts: Sequence[float], correct: Sequence[float]) -> float | None:
    """Choose the upper middle of the first longest contiguous run of maxima.

    The candidates must be in increasing order. Use exact counts so rounding
    a displayed accuracy cannot turn a worse cut into a tie.
    """
    if len(cuts) != len(correct):
        raise ValueError("cuts and correct counts differ in length")
    if not cuts:
        return None
    best = max(correct)
    start = length = streak = 0
    for index, count in enumerate(correct):
        streak = streak + 1 if count == best else 0
        if streak > length:
            start, length = index + 1 - streak, streak
    return cuts[start + length // 2]


def pick_binary_cut(scores: Sequence[float], positives: Sequence[bool]) -> float | None:
    """Maximize validation accuracy for score >= cut over observed scores.

    Pass only usable, labeled validation rows. Unanswered items are wrong at
    every cut and do not contribute candidate thresholds.
    """
    if len(scores) != len(positives):
        raise ValueError("scores and labels differ in length")
    # At the smallest score every prediction is positive. Crossing each
    # group of equal scores flips the whole group to negative at once.
    delta: dict[float, int] = {}
    for score, positive in zip(scores, positives):
        if not is_probability(score):
            raise ValueError("validation score must be a finite probability")
        delta[score] = delta.get(score, 0) + (-1 if positive else 1)
    cuts = sorted(delta)
    right = sum(positives)
    correct = []
    for cut in cuts:
        correct.append(right)
        right += delta[cut]
    return best_cut(cuts, correct)


def pick_cut(scores: Sequence[float], truths: Sequence[str], task: ScoringTask) -> float | None:
    """Apply the same rule to a task with a named positive class."""
    if task.positive_class is None:
        return None
    if any(t not in task.classes for t in truths):
        raise ValueError("validation truth is outside the task's label vocabulary")
    return pick_binary_cut(scores, [t == task.positive_class for t in truths])
