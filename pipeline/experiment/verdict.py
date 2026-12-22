"""Decide which of two policies won, by a rule written down before the runs.

The rule and its reasons are in ``docs/graph-vs-tree-rule.md``. One reader
answers the same final images under two policies. ``compare`` counts the images
one policy got right and the other wrong, and puts a 95% interval on the change
in recall and in false alarms. ``decide`` corrects a family of comparisons for
multiple testing (Holm) and gives each one a verdict.

A missing answer counts as wrong for the policy that lost it: a miss on a
positive image, a false alarm on a negative one. Dropping it would let a policy
gain by failing on hard images.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

ALPHA = 0.05
MAX_LOSS = 0.03
_Z95 = 1.959963984540054

BETTER, WORSE, NO_ANSWER = "better", "worse", "no answer"


def exact_p(better: int, worse: int) -> float:
    """Two-sided exact sign test on the images where the two policies differ."""
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_interval(up: int, down: int, n: int) -> tuple[float, float, float]:
    """The change in a paired rate with its 95% interval: ``(change, low, high)``.

    ``up`` and ``down`` count the images whose rate moved each way out of ``n``.
    Half an image is added to each cell of the paired table (Agresti and Min,
    2005), so that zero changes on few images don't give an interval of width 0.
    """
    if n <= 0:
        raise ValueError("a rate needs at least one image")
    total, b, c = n + 2, up + 0.5, down + 0.5
    middle = (b - c) / total
    half = _Z95 * math.sqrt(max(0.0, (b + c) - (b - c) ** 2 / total)) / total
    return (up - down) / n, max(-1.0, middle - half), min(1.0, middle + half)


def compare(truth: Mapping[str, str], before: Mapping[str, str | None],
            after: Mapping[str, str | None], *, positive: str) -> dict[str, Any]:
    """Policy ``after`` against policy ``before`` on every image in ``truth``."""
    if not truth:
        raise ValueError("no images to compare")
    for answers in (before, after):
        if extra := set(answers) - set(truth):
            raise ValueError(f"{len(extra)} answer(s) are for images outside this set")
    counts = {side: {"fixed": 0, "broken": 0, "n": 0} for side in ("positive", "negative")}
    right = {"before": 0, "after": 0}
    missing = {"before": 0, "after": 0}
    for image_id, label in truth.items():
        side = counts["positive" if label == positive else "negative"]
        side["n"] += 1
        ok_before, ok_after = before.get(image_id) == label, after.get(image_id) == label
        right["before"] += ok_before
        right["after"] += ok_after
        missing["before"] += before.get(image_id) is None
        missing["after"] += after.get(image_id) is None
        side["fixed"] += ok_after and not ok_before
        side["broken"] += ok_before and not ok_after
    pos, neg = counts["positive"], counts["negative"]
    if not pos["n"] or not neg["n"]:
        raise ValueError("recall and false alarms need images of both kinds")
    fixed, broken = pos["fixed"] + neg["fixed"], pos["broken"] + neg["broken"]
    recall = paired_interval(pos["fixed"], pos["broken"], pos["n"])
    # A negative image that goes wrong is a new false alarm.
    fpr = paired_interval(neg["broken"], neg["fixed"], neg["n"])
    keys = ("change", "low", "high")
    return {
        "n": len(truth), "right_before": right["before"], "right_after": right["after"],
        "missing_before": missing["before"], "missing_after": missing["after"],
        "fixed": fixed, "broken": broken, "p": exact_p(fixed, broken),
        "recall": {k: round(v, 6) for k, v in zip(keys, recall)},
        "fpr": {k: round(v, 6) for k, v in zip(keys, fpr)},
    }


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's adjusted p values, in the order given."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    out, highest = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        highest = max(highest, min(1.0, p_values[i] * (len(p_values) - rank)))
        out[i] = highest
    return out


def decide(comparisons: Mapping[str, Mapping[str, Any]], *, alpha: float = ALPHA,
           max_loss: float = MAX_LOSS) -> dict[str, dict[str, Any]]:
    """Give every comparison of one family its verdict, for the ``after`` policy.

    ``better``: more images fixed than broken, adjusted p at or under ``alpha``,
    and the 95% interval rules out losing ``max_loss`` or more on either rate.
    ``worse``: the same test with the two policies swapped. Everything else is
    ``no answer``, with the reason.
    """
    names = list(comparisons)
    adjusted = holm([float(comparisons[name]["p"]) for name in names])
    out: dict[str, dict[str, Any]] = {}
    for name, p in zip(names, adjusted):
        row = comparisons[name]
        recall, fpr = row["recall"], row["fpr"]
        gains = row["fixed"] > row["broken"]
        if row["fixed"] == row["broken"] or p > alpha:
            verdict, why = NO_ANSWER, "the difference could be chance"
        elif gains and recall["low"] > -max_loss and fpr["high"] < max_loss:
            verdict, why = BETTER, "more images right, and neither rate can have slipped too far"
        elif not gains and recall["high"] < max_loss and fpr["low"] > -max_loss:
            verdict, why = WORSE, "fewer images right, and no rate gained enough to make up for it"
        else:
            verdict, why = NO_ANSWER, "one rate improved while the other may have slipped too far"
        out[name] = {**row, "p_adjusted": p, "verdict": verdict, "why": why}
    return out


__all__ = ["ALPHA", "MAX_LOSS", "BETTER", "WORSE", "NO_ANSWER", "compare", "decide",
           "exact_p", "holm", "paired_interval"]
