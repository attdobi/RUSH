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


def pick_recall_fpr_cut(scores: Sequence[float], positives: Sequence[bool], *,
                        max_extra_fpr: float | None = None) -> float:
    """The cut with the largest recall minus false positive rate for score >= cut.

    Of several equally good cuts, take the one closest to the plain 0.5.
    Compares exact counts, as ``best_cut`` does. With ``max_extra_fpr``, only
    cuts whose false positive rate is at most that much above the plain 0.5's.
    """
    if len(scores) != len(positives):
        raise ValueError("scores and labels differ in length")
    if not all(map(is_probability, scores)):
        raise ValueError("score must be a finite probability")
    n_positive = sum(positives)
    n_negative = len(positives) - n_positive
    if not n_positive or not n_negative:
        raise ValueError("both classes are needed to tune a cutoff")

    def alarms(cut: float) -> int:
        return sum(not p for s, p in zip(scores, positives) if s >= cut)

    def gain(cut: float) -> int:
        caught = sum(p for s, p in zip(scores, positives) if s >= cut)
        return caught * n_negative - alarms(cut) * n_positive

    cuts = {0.5, *scores}
    if max_extra_fpr is not None:
        most = alarms(0.5) + max_extra_fpr * n_negative + 1e-9
        cuts = {cut for cut in cuts if alarms(cut) <= most}
    return min(cuts, key=lambda cut: (-gain(cut), abs(cut - 0.5), cut))


def pick_cut(scores: Sequence[float], truths: Sequence[str], task: ScoringTask) -> float | None:
    """Apply the same rule to a task with a named positive class."""
    if task.positive_class is None:
        return None
    if any(t not in task.classes for t in truths):
        raise ValueError("validation truth is outside the task's label vocabulary")
    return pick_binary_cut(scores, [t == task.positive_class for t in truths])
