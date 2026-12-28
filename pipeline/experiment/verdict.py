"""Decide which of two policies won, by a rule written down before the runs.

The rule and its reasons are in ``docs/graph-vs-tree-rule.md``. One reader
answers the same final images under two policies, once or several times.
``compare`` looks at how often each image was right under each policy, and puts
a 95% interval on the change in recall and in false alarms. ``decide`` corrects
a family of comparisons for multiple testing (Holm) and gives each one a
verdict. Between a win and no answer there is one more result: one rate is
better for sure, and the other slipped, but by less than the tolerance as far
as measured. The images are the sample. Reading them again makes each image's
result more exact and never adds to the count.

A judge answers ten images in one request, and in the baseline its answers to
those ten often changed together. So chance is judged by request: the images of
one request count as one draw.

A missing answer counts as wrong for the policy that lost it: a miss on a
positive image, a false alarm on a negative one. Dropping it would let a policy
gain by failing on hard images.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
import math
from statistics import fmean
from typing import Any

ALPHA = 0.05
MAX_LOSS = 0.03
_Z95 = 1.959963984540054

BETTER, WORSE, NO_ANSWER = "better", "worse", "no answer"
MAYBE_BETTER, MAYBE_WORSE = "better, not proven", "worse, not proven"
RATES = ("recall", "fpr")
_NAMES = {"recall": "recall", "fpr": "FPR"}
_CHANCE = "the difference could be chance"

Answers = Mapping[str, str | None]


def flip_p(changes: Iterable[int]) -> float:
    """Two-sided exact p value for changes that lean one way.

    If two policies are equally good, each change is as likely to be up as down.
    The p value is the share of all ways to set the signs whose sum is at least
    as far from zero as the one seen. For changes of 1 and -1 this is the sign
    test.
    """
    changes = [c for c in changes if c]
    chance = {0: 1.0}
    for size, n in Counter(map(abs, changes)).items():
        grown: defaultdict[int, float] = defaultdict(float)
        for up in range(n + 1):
            share = math.comb(n, up) / 2**n
            for total, p in chance.items():
                grown[total + size * (2 * up - n)] += p * share
        chance = grown
    seen = abs(sum(changes))
    return min(1.0, math.fsum(p for total, p in chance.items() if abs(total) >= seen))


def paired_interval(groups: Iterable[Sequence[float]]) -> tuple[float, float, float]:
    """The mean change per image with its 95% interval: ``(change, low, high)``.

    Each group holds the changes of images that share a request. Two images are
    added, half of one moved each way, so that no change on few images doesn't
    give an interval of width 0. For changes of 1 and -1 on images that stand
    alone this is Agresti and Min's interval for paired rates (2005).
    """
    groups = [group for group in groups if group]
    n, moved = sum(map(len, groups)), math.fsum(c for group in groups for c in group)
    if not n:
        raise ValueError("a rate needs at least one image")
    total = n + 2
    middle = moved / total
    spread = math.fsum((math.fsum(group) - len(group) * middle) ** 2 for group in groups)
    half = _Z95 * math.sqrt(spread + 1 + 2 * middle**2) / total
    return moved / n, max(-1.0, middle - half), min(1.0, middle + half)


def rate_range(rate: float, n: int) -> list[float]:
    """Wilson's 95% range for a rate measured on ``n`` images, as ``[low, high]``.

    For the average of several readings ``n`` stays the number of images. Reading
    the same images again says nothing about other images.
    """
    middle = rate + _Z95**2 / (2 * n)
    half = _Z95 * math.sqrt(rate * (1 - rate) / n + _Z95**2 / (4 * n**2))
    scale = 1 + _Z95**2 / n
    return [round(max(0.0, (middle - half) / scale), 6), round(min(1.0, (middle + half) / scale), 6)]


def compare(truth: Mapping[str, str], before: Sequence[Answers], after: Sequence[Answers], *,
            positive: str | None, requests: Iterable[Sequence[str]] | None = None) -> dict[str, Any]:
    """Policy ``after`` against policy ``before`` on every image in ``truth``.

    Each policy brings the same number of readings. ``requests`` lists the images
    that were asked together. Without it every image stands alone. ``fixed`` and
    ``broken`` count the images that were right more often and less often. The
    ``right`` and ``missing`` counts are averages per reading, in whole images.
    ``accuracy`` is the change in the share of right answers with its 95% interval.
    Recall and false alarms need a yes/no task: with ``positive=None`` they are
    left out.
    """
    if not truth:
        raise ValueError("no images to compare")
    if not before or len(before) != len(after):
        raise ValueError("compare the same number of readings of each policy")
    if any(set(answers) - set(truth) for answers in (*before, *after)):
        raise ValueError("some answers are for images outside this set")
    groups = [[i] for i in truth] if requests is None else [list(group) for group in requests]
    if sorted(i for group in groups for i in group) != sorted(truth):
        raise ValueError("every image must be in exactly one request")
    readings = len(before)

    def right(answers: Sequence[Answers], image_id: str) -> int:
        return sum(reading.get(image_id) == truth[image_id] for reading in answers)

    def per_reading(answers: Sequence[Answers], ok: bool) -> int:
        return round(fmean(sum((reading.get(i) == truth[i]) if ok else reading.get(i) is None
                               for i in truth) for reading in answers))

    def with_interval(moved: Iterable[Sequence[int]]) -> dict[str, float]:
        found = paired_interval([[c / readings for c in group] for group in moved])
        return {name: round(value, 6) for name, value in zip(("change", "low", "high"), found)}

    changes = {i: right(after, i) - right(before, i) for i in truth}
    out = {
        "n": len(truth), "readings": readings,
        "right_before": per_reading(before, True), "right_after": per_reading(after, True),
        "missing_before": per_reading(before, False), "missing_after": per_reading(after, False),
        "fixed": sum(c > 0 for c in changes.values()),
        "broken": sum(c < 0 for c in changes.values()),
        "gain": round(sum(changes.values()) / readings, 3), "requests": len(groups),
        "p": flip_p(sum(changes[i] for i in group) for group in groups),
        "accuracy": with_interval([[changes[i] for i in group] for group in groups]),
    }
    if positive is None:
        return out
    if len({truth[i] == positive for i in truth}) != 2:
        raise ValueError("recall and false alarms need images of both kinds")
    # A negative image that goes wrong is a new false alarm.
    for rate, kind, sign in zip(RATES, (True, False), (1, -1)):
        moved = [[sign * changes[i] for i in group if (truth[i] == positive) is kind]
                 for group in groups]
        out[rate] = {**with_interval(moved), "p": flip_p(map(sum, moved))}
    return out


def unchanged(row: Mapping[str, Any]) -> dict[str, Any]:
    """What ``compare`` says of a policy that answers like the first one in ``row``, on the same digits.

    A policy that learned nothing is not read again, but its comparison was planned and counts in its family.
    """
    change, low, high = paired_interval([[0]] * row["n"])
    return {**{key: row[key] for key in ("n", "readings", "right_before", "missing_before", "requests")},
            "right_after": row["right_before"], "missing_after": row["missing_before"], "fixed": 0, "broken": 0,
            "gain": 0.0, "p": 1.0, "accuracy": {"change": change, "low": round(low, 6), "high": round(high, 6)}}


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's adjusted p values, in the order given."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    out, highest = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        highest = max(highest, min(1.0, p_values[i] * (len(p_values) - rank)))
        out[i] = highest
    return out


def _sure_gain(row: Mapping[str, Any], sign: int, alpha: float, max_loss: float
               ) -> tuple[str, str] | None:
    """One policy surely improved a rate, and the other rate slipped by less than ``max_loss``.

    Returns both rates, the better one first. ``sign`` is 1 for the ``after``
    policy and -1 for the ``before`` policy.
    """
    up = {"recall": sign * row["recall"]["change"], "fpr": -sign * row["fpr"]["change"]}
    for rate, other in (RATES, RATES[::-1]):
        if up[rate] > 0 and row[rate]["p_adjusted"] <= alpha and up[other] > -max_loss:
            return rate, other
    return None


def _by_right_answers(gain: float, p: float, alpha: float) -> dict[str, str]:
    if gain == 0 or p > alpha:
        return {"verdict": NO_ANSWER, "why": _CHANCE}
    return ({"verdict": BETTER, "why": "more images right"} if gain > 0
            else {"verdict": WORSE, "why": "fewer images right"})


def decide(comparisons: Mapping[str, Mapping[str, Any]], *, alpha: float = ALPHA,
           max_loss: float = MAX_LOSS) -> dict[str, dict[str, Any]]:
    """Give every comparison of one family its verdict, for the ``after`` policy.

    ``better``: more images right, adjusted p at or under ``alpha``, and the 95%
    interval rules out losing ``max_loss`` or more on either rate.
    ``better, not proven``: not that, but one rate is better by its own test,
    and the other got worse by less than ``max_loss`` in the average reading.
    These tests are a family of their own: both rates of every comparison.
    ``worse`` and ``worse, not proven``: the same with the two policies swapped.
    Everything else is ``no answer``, with the reason. That includes a trade, in
    which each policy has such a gain over the other. With a ``max_loss`` of 1
    only the p value counts, and there is nothing between a win and no answer.

    Digits are decided on right answers alone, with the same p value. A wrong
    digit is a miss for one digit and a false alarm for another, so the one
    count stands for both rates.
    """
    names = list(comparisons)
    adjusted = holm([comparisons[name]["p"] for name in names])
    if not all(rate in comparisons[name] for name in names for rate in RATES):
        return {name: {**comparisons[name], "p_adjusted": p, **_by_right_answers(
            comparisons[name]["gain"], p, alpha)} for name, p in zip(names, adjusted)}
    by_rate = holm([comparisons[name][rate]["p"] for name in names for rate in RATES])
    out: dict[str, dict[str, Any]] = {}
    for at, name in enumerate(names):
        row = {**comparisons[name], "p_adjusted": adjusted[at]}
        for rate, p in zip(RATES, by_rate[2 * at:]):
            row[rate] = {**row[rate], "p_adjusted": p}
        recall, fpr = row["recall"], row["fpr"]
        sure, gains = row["gain"] != 0 and adjusted[at] <= alpha, row["gain"] > 0
        ours, theirs = (_sure_gain(row, sign, alpha, max_loss) if max_loss < 1 else None
                        for sign in (1, -1))
        if sure and gains and recall["low"] > -max_loss and fpr["high"] < max_loss:
            verdict, why = BETTER, "more images right, and neither rate can have slipped too far"
        elif sure and not gains and recall["high"] < max_loss and fpr["low"] > -max_loss:
            verdict, why = WORSE, "fewer images right, and no rate gained enough to make up for it"
        elif ours and theirs:
            verdict, why = NO_ANSWER, "a trade: each policy is better on one rate, inside the tolerance"
        elif ours:
            verdict = MAYBE_BETTER
            why = "{} is better, and {} stayed inside the tolerance on average".format(
                *(_NAMES[rate] for rate in ours))
        elif theirs:
            verdict = MAYBE_WORSE
            why = "the other policy has the better {}, and its {} stayed inside the tolerance on average".format(
                *(_NAMES[rate] for rate in theirs))
        elif not sure:
            verdict, why = NO_ANSWER, _CHANCE
        else:
            verdict, why = NO_ANSWER, "one rate improved while the other may have slipped too far"
        out[name] = {**row, "verdict": verdict, "why": why}
    return out


__all__ = ["ALPHA", "MAX_LOSS", "BETTER", "MAYBE_BETTER", "MAYBE_WORSE", "WORSE", "NO_ANSWER",
           "compare", "decide", "flip_p", "holm", "paired_interval", "rate_range", "unchanged"]
