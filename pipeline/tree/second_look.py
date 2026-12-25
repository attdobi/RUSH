"""Learn where a cheap reader can be trusted, and who looks again where it cannot.

A cheap reader gets most images right, and its right answers have something in
common: it scored them high, and a second cheap reader gave the same answer. So
the right answers can teach where the reader may be trusted, and only the rest
needs a stronger reader. That is the cascade this repository starts from
(``scripts/run_cascade.py``), with one change: the rule for "the cheap tier
could not resolve this" is learned from labelled training images.

The rule is a tree of :mod:`pipeline.tree.model`. Its questions are answered
from stored readings, not by a new call: whether the first reader scored its own
answer above a level, whether the second reader gave the same answer and, when
asked for, which answer the first reader gave (a reader can be sure of one
answer and often wrong with another). It is
compiled by :func:`pipeline.tree.pool.compile_pool` on the two labels "the first
reader was right" and "it was wrong", so every training image counts, the many
right ones as much as the few mistakes. A leaf then goes to the stronger reader
if that reader gets more of the leaf's training images right than the first
reader did. The leaves of the finished tree say ``trust`` or ``look again``.

Nothing here calls a model, and nothing here knows the area: the readings, the
labels and the true labels are all it is given.
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from pipeline.experiment.verdict import flip_p
from pipeline.scoring._common import ABSTAIN, labeler_id_for, optional_confidence
from pipeline.tree import growth, pool
from pipeline.tree.growth import Sample
from pipeline.tree.model import NO, UNKNOWN, YES, DecisionTree, question_id

SCHEMA = "rush-second-look/1"
TRUST, LOOK = "trust", "look again"
CLASSES = (TRUST, LOOK)
STORED = "stored readings"
AGREEMENT = "Does the second reader give the same answer as the first reader?"
LEVELS = tuple(round(0.5 + 0.05 * k, 2) for k in range(10))


@dataclass(frozen=True)
class Reading:
    """One reader's answer for one image."""

    label: str
    confidence: float | None = None


Readings = Mapping[str, Reading]


def readings_from_votes(votes: Iterable[Mapping[str, Any]], model_id: str | None = None
                        ) -> dict[str, Reading]:
    """One reader's stored votes by image. The first vote of an image counts."""
    out: dict[str, Reading] = {}
    for vote in votes:
        if model_id is not None and labeler_id_for(dict(vote)) != model_id:
            continue
        image_id, label = str(vote.get("image_id") or ""), vote.get("label")
        if image_id and label is not None and image_id not in out:
            out[image_id] = Reading(str(label), optional_confidence(vote.get("confidence")))
    return out


def panel(*readers: Readings) -> dict[str, Reading]:
    """The majority answer of several readers, for the images that all of them
    read. A tie goes to the reader named first among those tied."""
    out: dict[str, Reading] = {}
    for image_id in sorted(set.intersection(*(set(reader) for reader in readers))):
        labels = [reader[image_id].label for reader in readers]
        counts = Counter(labels)
        top = max(counts.values())
        out[image_id] = Reading(next(label for label in labels if counts[label] == top))
    return out


DIFFER = "(the readers differ)"


def answered(reader: Readings | None) -> dict[str, Reading] | None:
    """A reader's real answers. The worker writes ``abstain`` for a request that
    failed or came back without a label: that image has not been read."""
    if reader is None:
        return None
    return {image_id: found for image_id, found in reader.items() if found.label != ABSTAIN}


def agreed(*readers: Readings) -> dict[str, Reading]:
    """Several readers as one that answers only where all of them give the same answer.

    For the images that all of them read. Where they differ the label is
    :data:`DIFFER`, which is no reader's answer, so it agrees with nobody. The
    score is the lowest of theirs, and none if one of them gave none. As the
    second reader it makes "the second reader gives the same answer" mean that
    every one of them does.
    """
    out: dict[str, Reading] = {}
    for image_id in sorted(set.intersection(*(set(reader) for reader in readers))):
        given = [reader[image_id] for reader in readers]
        scores = [reading.confidence for reading in given]
        same = len({reading.label for reading in given}) == 1
        out[image_id] = Reading(given[0].label if same else DIFFER,
                                None if None in scores else min(scores))
    return out


def score_question(who: str, level: float) -> str:
    return f"Did the {who} score its own answer above {level:.2f}?"


def answer_question(label: str) -> str:
    return f"Did the first reader answer {label}?"


def stored_answers(first: Readings, second: Readings | None = None, *,
                   levels: Sequence[float] = LEVELS, second_levels: Sequence[float] = (),
                   answer_labels: Sequence[str] = (),
                   ) -> tuple[list[str], dict[tuple[str, str], dict[str, str]]]:
    """The pool's questions and each image's answers to them, from stored readings.

    A missing reading or score gives ``unknown``, which takes a split's default
    branch like any other answer that is not there. ``answer_labels`` adds one
    question for each of these labels: whether it is the first reader's answer.
    """
    def above(reading: Reading | None, level: float) -> str:
        if reading is None or reading.confidence is None:
            return UNKNOWN
        return YES if reading.confidence > level else NO

    texts = [score_question("first reader", level) for level in levels]
    texts += [answer_question(str(label)) for label in answer_labels]
    if second is not None:
        texts += [AGREEMENT, *(score_question("second reader", level) for level in second_levels)]
    answers: dict[tuple[str, str], dict[str, str]] = {}
    for image_id, reading in first.items():
        row = {question_id(score_question("first reader", level)): above(reading, level)
               for level in levels}
        for label in answer_labels:
            row[question_id(answer_question(str(label)))] = (
                YES if reading.label == str(label) else NO)
        if second is not None:
            other = second.get(image_id)
            row[question_id(AGREEMENT)] = (
                UNKNOWN if other is None else YES if other.label == reading.label else NO)
            for level in second_levels:
                row[question_id(score_question("second reader", level))] = above(other, level)
        answers[(image_id, STORED)] = row
    return texts, answers


def doubtful(first: Readings, second: Readings | None = None, *, level: float = 0.86,
             controls: int = 100, seed: int | str = 0) -> dict[str, Any]:
    """The images that stronger readers have to read before a policy can be learned.

    Doubtful is every image whose first reader scored its answer at ``level``
    or lower, or gave no score, and every image whose second reader gave
    another answer or none. ``controls`` more are drawn from the rest by
    ``seed``: they show whether a stronger reader spoils answers that stood.
    No true label is used, so the same rule picks the images in any area.
    Levels of a later :func:`learn` above ``level`` would ask about images
    that only the controls cover.
    """
    def unsure(image_id: str) -> bool:
        reading = first[image_id]
        if reading.confidence is None or reading.confidence <= level:
            return True
        return second is not None and (image_id not in second
                                       or second[image_id].label != reading.label)

    doubted = sorted(i for i in first if unsure(i))
    rest = sorted(i for i in first if i not in set(doubted))
    drawn = sorted(random.Random(f"{seed}:controls").sample(rest, min(controls, len(rest))))
    return {"level": level, "n": len(first), "doubtful": doubted, "controls": drawn}


@dataclass
class Policy:
    """A trust tree and the reader that looks again at its ``look again`` leaves."""

    tree: DecisionTree
    looker: str | None
    leaves: list[dict[str, Any]] = field(default_factory=list)
    levels: tuple[float, ...] = LEVELS
    second_levels: tuple[float, ...] = ()
    training: dict[str, Any] = field(default_factory=dict)
    answer_labels: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "looker": self.looker, "levels": list(self.levels),
                "second_levels": list(self.second_levels),
                "answer_labels": list(self.answer_labels), "training": self.training,
                "leaves": self.leaves, "tree": self.tree.to_dict()}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Policy":
        if payload.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} document")
        return cls(tree=DecisionTree.from_dict(payload["tree"]), looker=payload.get("looker"),
                   leaves=list(payload.get("leaves") or []),
                   levels=tuple(payload.get("levels") or ()),
                   second_levels=tuple(payload.get("second_levels") or ()),
                   training=dict(payload.get("training") or {}),
                   answer_labels=tuple(str(x) for x in payload.get("answer_labels") or ()))


def _samples(truth: Mapping[str, str], first: Readings) -> list[Sample]:
    return [Sample(image_id, STORED,
                   TRUST if first[image_id].label == str(truth[image_id]) else LOOK)
            for image_id in sorted(truth) if image_id in first]


def _leaf_of(policy: "Policy", first: Readings, second: Readings | None) -> dict[str, str]:
    _, answers = stored_answers(first, second, levels=policy.levels,
                                second_levels=policy.second_levels,
                                answer_labels=policy.answer_labels)
    return {image_id: policy.tree.decide(answers[(image_id, STORED)]).leaf_id
            for image_id in first}


def learn(
    truth: Mapping[str, str],
    first: Readings,
    second: Readings | None,
    lookers: Mapping[str, Readings],
    *,
    levels: Sequence[float] = LEVELS,
    second_levels: Sequence[float] = (),
    answer_labels: Sequence[str] = (),
    min_leaf: int = 20,
    max_depth: int = 3,
    min_coverage: float = 0.98,
    min_gain: int = 1,
    within: int = 0,
    area: str = "",
) -> Policy:
    """The trust tree for ``first``, and the best of ``lookers`` for its unsure leaves.

    ``lookers`` maps a name to that reader's answers. They need not cover every
    training image: a leaf can go to a looker only if the looker read at least
    ``min_coverage`` of the leaf's training images, and gets ``min_gain`` more
    of them right than the first reader. Where a looker has no answer, or only
    the worker's ``abstain``, the first reader's answer stands. The looker that
    leaves the fewest training mistakes wins. One named earlier wins in its
    place if it leaves at most ``within`` more, and a tie goes to the one named
    first, so name the cheaper ones first.
    """
    samples = _samples(truth, first)
    lookers = {name: answered(reader) for name, reader in lookers.items()}
    texts, answers = stored_answers(first, second, levels=levels, second_levels=second_levels,
                                    answer_labels=answer_labels)
    start = DecisionTree.stump(area=area, classes=CLASSES, label=TRUST)
    compiled = pool.compile_pool(start, samples, answers, texts, min_leaf=min_leaf,
                                 max_depth=max_depth)
    tree = compiled.grown()
    by_leaf: dict[str, list[str]] = {}
    for sample in samples:
        by_leaf.setdefault(tree.decide(answers[sample.pair]).leaf_id, []).append(sample.image_id)

    def right(reader: Readings, image_id: str) -> bool:
        return reader[image_id].label == str(truth[image_id])

    first_right = {leaf: sum(right(first, i) for i in ids) for leaf, ids in by_leaf.items()}
    plans: dict[str, dict[str, dict[str, Any]]] = {}
    for name, reader in lookers.items():
        plan = {}
        for leaf, ids in by_leaf.items():
            read = [i for i in ids if i in reader]
            with_looker = sum(right(reader, i) if i in reader else right(first, i) for i in ids)
            gain = with_looker - first_right[leaf]
            plan[leaf] = {"read": len(read), "right_of_read": sum(right(reader, i) for i in read),
                          "gain": gain,
                          "look": len(read) >= min_coverage * len(ids) and gain >= min_gain}
        plans[name] = plan
    totals = {name: sum(row["gain"] for row in plan.values() if row["look"])
              for name, plan in plans.items()}
    best = max(totals.values(), default=0)
    looker = next((name for name, gain in totals.items()
                   if gain > 0 and gain >= best - within), None)

    chosen = plans.get(looker, {}) if looker else {}
    labelled = tree.copy()
    rows = []
    for leaf in labelled.leaves():
        ids = by_leaf.get(leaf.node_id, [])
        look = bool(chosen.get(leaf.node_id, {}).get("look"))
        leaf.label = LOOK if look else TRUST
        rows.append({"leaf_id": leaf.node_id, "action": leaf.label, "n": len(ids),
                     "first_right": first_right.get(leaf.node_id, 0),
                     "lookers": {name: {k: v for k, v in plan[leaf.node_id].items() if k != "look"}
                                 for name, plan in plans.items() if leaf.node_id in plan}})
    labelled = growth.without_idle(labelled, start)
    kept = {leaf.node_id for leaf in labelled.leaves()}
    merged = _merge_rows(rows, kept)
    n, was = len(samples), sum(first_right.values())
    return Policy(
        tree=labelled, looker=looker, leaves=merged, levels=tuple(levels),
        second_levels=tuple(second_levels), answer_labels=tuple(str(x) for x in answer_labels),
        training={"n": n, "first_right": was, "right": was + (totals[looker] if looker else 0),
                  "looked": sum(row["n"] for row in merged if row["action"] == LOOK),
                  "gain_by_looker": totals, "min_leaf": min_leaf, "max_depth": max_depth,
                  "min_coverage": min_coverage, "min_gain": min_gain, "within": within})


def _merge_rows(rows: Sequence[Mapping[str, Any]], kept: set[str]) -> list[dict[str, Any]]:
    """The leaf rows after leaves with one action under one question were joined."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        leaf_id = str(row["leaf_id"])
        while leaf_id not in kept:
            leaf_id = leaf_id.rsplit(".", 1)[0]
        into = out.setdefault(leaf_id, {"leaf_id": leaf_id, "action": row["action"], "n": 0,
                                        "first_right": 0, "lookers": {}})
        into["n"] += row["n"]
        into["first_right"] += row["first_right"]
        for name, counts in row["lookers"].items():
            total = into["lookers"].setdefault(name, dict.fromkeys(counts, 0))
            for key, value in counts.items():
                total[key] += value
    return [out[leaf_id] for leaf_id in sorted(out)]


def decide(policy: Policy, first: Readings, second: Readings | None = None,
           looker: Readings | None = None) -> dict[str, dict[str, Any]]:
    """Each image's label under the policy, and where it came from.

    ``source`` is ``trust`` (the first reader's answer stands), ``look again``
    (the looker's answer) or ``not read`` (the policy wanted a second look and
    the looker has no answer or only an ``abstain``, so the first reader's
    answer stands).
    """
    looker = answered(looker)
    leaves = _leaf_of(policy, first, second)
    out: dict[str, dict[str, Any]] = {}
    for image_id, reading in first.items():
        leaf_id = leaves[image_id]
        if policy.tree.node(leaf_id).label != LOOK:
            out[image_id] = {"label": reading.label, "source": TRUST, "leaf_id": leaf_id}
        elif looker is not None and image_id in looker:
            out[image_id] = {"label": looker[image_id].label, "source": LOOK, "leaf_id": leaf_id}
        else:
            out[image_id] = {"label": reading.label, "source": "not read", "leaf_id": leaf_id}
    return out


def rates(truth: Mapping[str, str], labels: Mapping[str, str], positive: str) -> dict[str, Any]:
    """Recall and false positive rate of ``labels`` for a yes or no area."""
    yes = [i for i in labels if str(truth[i]) == positive]
    no = [i for i in labels if str(truth[i]) != positive]
    caught = sum(1 for i in yes if labels[i] == positive)
    flagged = sum(1 for i in no if labels[i] == positive)
    return {"recall": round(caught / len(yes), 6) if yes else None,
            "fpr": round(flagged / len(no), 6) if no else None,
            "positives": len(yes), "negatives": len(no)}


def score(policy: Policy, truth: Mapping[str, str], first: Readings,
          second: Readings | None = None, looker: Readings | None = None, *,
          requests: Sequence[Sequence[str]] | None = None,
          positive: str | None = None) -> dict[str, Any]:
    """The policy against the first reader alone, on images with a true label.

    ``p`` is the chance of a gain this large if the second look helped nothing,
    with each of ``requests`` counted as one draw (each image, without them).
    For a yes or no area, ``positive`` adds recall and false positive rate of
    both, because one count of right answers can hide a rate that slipped.
    """
    ids, decided, was, now = _compare(policy, truth, first, second, looker)
    wanted = [i for i in ids if decided[i]["source"] != TRUST]
    gains = {i: int(now[i]) - int(was[i]) for i in ids}
    both = {} if positive is None else {
        "first_rates": rates(truth, {i: first[i].label for i in ids}, positive),
        "rates": rates(truth, {i: decided[i]["label"] for i in ids}, positive)}
    return {
        **both,
        "n": len(ids), "first_right": sum(was.values()), "right": sum(now.values()),
        "looked": len(wanted), "not_read": sum(1 for i in wanted if decided[i]["source"] != LOOK),
        "first_right_of_looked": sum(was[i] for i in wanted),
        "right_of_looked": sum(now[i] for i in wanted),
        "wrong_of_trusted": sum(1 for i in ids if decided[i]["source"] == TRUST and not now[i]),
        **_test(gains, requests)}


def score_summed(policy: Policy, truth: Mapping[str, str],
                 readings: Sequence[tuple[Readings, Readings | None, Readings | None]], *,
                 requests: Sequence[Sequence[str]] | None = None) -> dict[str, Any]:
    """Several readings of the same images as one test.

    Each of ``readings`` is a first reader, its second reader and the looker.
    An image scores its gains summed over the readings, and each of ``requests``
    is one draw, as in :func:`pipeline.experiment.summed_comparison`. One
    reading alone can pass or fail by the luck of that reading.
    """
    gains: dict[str, int] = {}
    total: Counter[str] = Counter()
    for first, second, looker in readings:
        ids, _, was, now = _compare(policy, truth, first, second, looker)
        total.update(n=len(ids), first_right=sum(was.values()), right=sum(now.values()))
        for i in ids:
            gains[i] = gains.get(i, 0) + int(now[i]) - int(was[i])
    return {"readings": len(readings), "n": total["n"], "first_right": total["first_right"],
            "right": total["right"], **_test(gains, requests)}


def _compare(policy: Policy, truth: Mapping[str, str], first: Readings,
             second: Readings | None, looker: Readings | None):
    ids = [i for i in sorted(truth) if i in first]
    decided = decide(policy, {i: first[i] for i in ids}, second, looker)
    was = {i: first[i].label == str(truth[i]) for i in ids}
    now = {i: decided[i]["label"] == str(truth[i]) for i in ids}
    return ids, decided, was, now


def _test(gains: Mapping[str, int], requests: Sequence[Sequence[str]] | None
          ) -> dict[str, Any]:
    sums = [sum(gains[i] for i in group) for group in pool.draws_of(gains, requests)]
    return {"better": sum(1 for g in gains.values() if g > 0),
            "worse": sum(1 for g in gains.values() if g < 0),
            "p": round(flip_p(sums) / 2, 6) if sum(sums) > 0 else 1.0}


def cross_validate(
    truth: Mapping[str, str],
    first: Readings,
    second: Readings | None,
    lookers: Mapping[str, Readings],
    *,
    requests: Sequence[Sequence[str]] | None = None,
    folds: int = 5,
    seed: int | str = 0,
    **options: Any,
) -> dict[str, Any]:
    """What the learned policy does on training images it was not learned from.

    The images are dealt into ``folds`` parts, images of one request together.
    Each part in turn is left out, the policy and its looker are learned on the
    others (``options`` are those of :func:`learn`), and the part left out is
    scored. The sums over the parts are the honest training estimate.
    """
    if folds < 2:
        raise ValueError("cross-validation needs at least two folds")
    ids = [i for i in sorted(truth) if i in first]
    draws = sorted(pool.draws_of(ids, requests))
    random.Random(f"{seed}:folds").shuffle(draws)
    total: Counter[str] = Counter()
    chosen: list[str | None] = []
    for k in range(folds):
        held = {i for group in draws[k::folds] for i in group}
        policy = learn({i: truth[i] for i in ids if i not in held},
                       {i: first[i] for i in ids if i not in held}, second, lookers, **options)
        part = score(policy, {i: truth[i] for i in held}, first, second,
                     lookers.get(policy.looker) if policy.looker else None)
        chosen.append(policy.looker)
        total.update({key: part[key] for key in (
            "n", "first_right", "right", "looked", "not_read", "right_of_looked",
            "first_right_of_looked", "wrong_of_trusted")})
    return {"folds": folds, "lookers": chosen, **dict(total)}


__all__ = [
    "AGREEMENT",
    "CLASSES",
    "DIFFER",
    "LEVELS",
    "LOOK",
    "Policy",
    "Reading",
    "SCHEMA",
    "STORED",
    "TRUST",
    "agreed",
    "answered",
    "cross_validate",
    "decide",
    "doubtful",
    "learn",
    "panel",
    "rates",
    "readings_from_votes",
    "answer_question",
    "score",
    "score_question",
    "score_summed",
    "stored_answers",
]
