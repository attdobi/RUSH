"""Questions from many writers at once, and the branch each of them suits.

One writer sees one kind of mistake: training images with one true label that one branch of the
tree labels as another. Next to them it sees right answers from that branch, and right answers for
the true label from the branches that know it. So it learns from what the reader gets right, too.

Half of the training images, in whole requests of ten, are there to look at: the writers see only
these, and every question is asked about these first, to rank the questions. The other half checks
whether a question works. Picking the best of many questions on the images that also judge them
would flatter the pick.

A question that is not chosen stays in the pool. When the tree has grown, its stored answers say
what it would do at the new branches, without a new call.
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

from pipeline.experiment import judge_pass
from pipeline.tree.growth import Sample, errors_under, impurity, majority_label
from pipeline.tree.model import YES, depth_of

# Images of each sort on a writer's sheet.
SHOWN = 8
# How many of the questions that change no label yet are tried with a second one below them.
LOOK_AHEAD = 12
# A stored question counts at a branch when it has answers for this share of its images.
ANSWERED = 0.9


@dataclass(frozen=True)
class Kind:
    """One kind of mistake: the branch, what it says, what the images are."""

    leaf_id: str
    label: str
    true: str
    mistakes: tuple[str, ...]


@dataclass(frozen=True)
class Sheet:
    """What one writer sees."""

    kind: Kind
    wrong: tuple[str, ...]
    right_here: tuple[str, ...]
    right_elsewhere: tuple[str, ...]

    @property
    def shown(self) -> tuple[str, ...]:
        return *self.wrong, *self.right_here, *self.right_elsewhere


@dataclass(frozen=True)
class Drafted:
    question: str
    question_id: str
    rationale: str
    kind: Kind
    step: int


@dataclass(frozen=True)
class Place:
    """A question at a branch, and what it did there on the images to look at.

    ``net`` is how many more images are right. With ``then``, the question changes
    nothing alone, and ``net`` is what it does together with that question below it.
    That is more than any question does alone at this branch.
    """

    leaf_id: str
    drafted: Drafted
    net: float
    gain: float
    then: Drafted | None = None


def half_to_look_at(ids: Iterable[str]) -> frozenset[str]:
    """Every other request of ten. An image never shares a request with the other half."""
    return frozenset(i for group in judge_pass.requests_of(ids)[::2] for i in group)


def kinds_of_mistakes(wrong: Mapping[str, Iterable[str]], labels: Mapping[str, str],
                      truth: Mapping[str, str]) -> list[Kind]:
    """The kinds with at least two mistakes, the largest first. ``wrong`` lists them by branch."""
    found: dict[tuple[str, str], list[str]] = {}
    for leaf_id, ids in wrong.items():
        for image_id in sorted(ids):
            found.setdefault((leaf_id, truth[image_id]), []).append(image_id)
    kinds = [Kind(leaf_id, labels[leaf_id], true, tuple(ids))
             for (leaf_id, true), ids in found.items() if len(ids) > 1]
    return sorted(kinds, key=lambda kind: (-len(kind.mistakes), kind.leaf_id, kind.true))


def share_out(kinds: Sequence[Kind], n: int, had: Counter[tuple[str, str]]) -> list[Kind]:
    """``n`` sheets. A kind gets them in proportion to its mistakes.

    ``had`` counts the sheets that each pair of labels has had so far, over all rounds,
    so that the smaller kinds get their turn.
    """
    out: list[Kind] = []
    for _ in range(n if kinds else 0):
        kind = max(kinds, key=lambda one: len(one.mistakes) / (1 + had[one.label, one.true]))
        had[kind.label, kind.true] += 1
        out.append(kind)
    return out


def sheet(kind: Kind, right: Mapping[str, Sequence[str]], labels: Mapping[str, str], *,
          seed: str) -> Sheet:
    """Three samples: mistakes, right answers of the branch, right answers for the true label."""
    rng = random.Random(seed)

    def some(ids: Iterable[str]) -> tuple[str, ...]:
        pool = sorted(ids)
        return tuple(rng.sample(pool, min(SHOWN, len(pool))))

    return Sheet(kind, some(kind.mistakes), some(right.get(kind.leaf_id, ())),
                 some(i for leaf_id, ids in right.items() if labels[leaf_id] == kind.true
                      for i in ids))


def _known(members: Sequence[Sample], says: Mapping[tuple[str, str], str]) -> bool:
    return bool(says) and sum(s.pair in says for s in members) >= ANSWERED * len(members)


def _split(members: Sequence[Sample], says: Mapping[tuple[str, str], str], *, label: str,
           classes: Sequence[str], min_leaf: int):
    """``(net, gain, both labels, the two sides)`` for one question, or ``None``.

    An image without an answer goes with the side that most images take.
    """
    if not _known(members, says):
        return None
    known = [says.get(s.pair) for s in members]
    n_yes = sum(a == YES for a in known)
    usual = n_yes > sum(a is not None for a in known) - n_yes
    sides: tuple[list[Sample], list[Sample]] = [], []
    for sample, answer in zip(members, known):
        sides[not (usual if answer is None else answer == YES)].append(sample)
    if min(map(len, sides)) < min_leaf:
        return None
    counts = [Counter(s.truth for s in side) for side in sides]
    both = counts[0] + counts[1]
    labels = tuple(majority_label(c, classes=classes, prefer=label) for c in counts)
    net = errors_under(both, label) - sum(errors_under(c, one) for c, one in zip(counts, labels))
    gain = len(members) * impurity(both) - sum(len(s) * impurity(c) for s, c in zip(sides, counts))
    return net, gain, labels, sides


def at_branch(one: Drafted, members: Sequence[Sample],
              answers: Mapping[str, Mapping[tuple[str, str], str]], *, label: str,
              classes: Sequence[str]) -> dict[str, object]:
    """What a question does at one branch, for the record and for the next writers."""
    split = _split(members, answers.get(one.question_id, {}), label=label, classes=classes, min_leaf=0)
    if split is None:
        return {"net": None, "gain": None, "yes_class_counts": {}, "no_class_counts": {}}
    net, gain, _, sides = split
    yes, no = (dict(sorted(Counter(s.truth for s in side).items())) for side in sides)
    return {"net": net, "gain": round(gain, 4), "yes_class_counts": yes, "no_class_counts": no}


def ranked(questions: Iterable[Drafted], branches: Mapping[str, tuple[str, Sequence[Sample]]],
           answers: Mapping[str, Mapping[tuple[str, str], str]], *, classes: Sequence[str],
           min_leaf: int, max_depth: int, skip: Collection[tuple[str, str]] = (),
           on_path: Mapping[str, Collection[str]] | None = None) -> list[Place]:
    """Every place where a question of the pool would help, the best first.

    ``branches`` holds the label and the images to look at for each branch, and
    ``answers`` what the reader said to each question. Places in ``skip`` were tried.
    The first key is the number of images a question sets right. The drop in the mix of true
    labels, which counts every image of the branch, breaks the ties.
    """
    questions = list(questions)
    out: list[Place] = []
    for leaf_id, (label, members) in branches.items():
        if not members or depth_of(leaf_id) >= max_depth:
            continue
        above = set((on_path or {}).get(leaf_id, ()))
        fit = dict(label=label, classes=classes, min_leaf=min_leaf)
        waiting, alone = [], 0.0
        asked_here = [one for one in questions if one.question_id not in above
                      and _known(members, answers.get(one.question_id, {}))]
        for one in asked_here:
            if (leaf_id, one.question_id) in skip:
                continue
            split = _split(members, answers[one.question_id], **fit)
            if split is None:
                continue
            net, gain, labels, sides = split
            if labels[0] != labels[1]:
                if net > 0:
                    out.append(Place(leaf_id, one, net, gain))
                    alone = max(alone, net)
            elif labels[0] == label and gain > 0:
                waiting.append((gain, one, sides))
        if depth_of(leaf_id) + 1 >= max_depth:
            continue
        for gain, one, sides in sorted(waiting, key=lambda w: (-w[0], w[1].question_id))[:LOOK_AHEAD]:
            below = [(split[0], split[1], other) for side in sides for other in asked_here
                     if other is not one and (split := _split(side, answers[other.question_id], **fit))
                     and split[0] > alone]
            if below:
                net, more, other = max(below, key=lambda b: (b[0], b[1], b[2].question_id))
                out.append(Place(leaf_id, one, net, gain + more, then=other))
    # A question that waits needs a second step, so at the same net it comes later.
    return sorted(out, key=lambda p: (-p.net, p.then is not None, -p.gain, p.leaf_id,
                                      p.drafted.question_id))
