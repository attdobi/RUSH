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

One question is often not enough: most of the mistakes give the same answer, but so do many right
images. So half of the later writers get the images on that side of an earlier question, and ask what
tells them apart (``to_build_on``).
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

from pipeline.experiment import judge_pass
from pipeline.tree.growth import Sample, majority_label
from pipeline.tree.model import NO, YES, depth_of, parent_id

# Images of each sort on a writer's sheet.
SHOWN = 8
# A stored question counts at a branch when it has answers for this share of its images.
ANSWERED = 0.9
# Growth ends after this many rounds of writers in a row that led to nothing kept. A good one may
# need several rounds, because later writers build on what earlier ones wrote.
MAX_IDLE_ROUNDS = 5
# So many questions may wait on the way to one branch. Each takes a level that a later one could use.
MAX_WAITING = 2


@dataclass(frozen=True)
class Kind:
    """One kind of mistake: the branch, what it says, what the images are."""

    leaf_id: str
    label: str
    true: str
    mistakes: tuple[str, ...]

    @property
    def pair(self) -> tuple[str, ...]:
        """What its sheets are counted under."""
        return self.label, self.true


@dataclass(frozen=True)
class Drafted:
    question: str
    question_id: str
    rationale: str
    kind: Kind
    step: int


@dataclass(frozen=True)
class Sheet:
    """What one writer sees. ``below`` names the earlier question and answer that its images share."""

    kind: Kind
    wrong: tuple[str, ...]
    right_here: tuple[str, ...]
    right_elsewhere: tuple[str, ...]
    below: tuple[Drafted, str] | None = None

    @property
    def shown(self) -> tuple[str, ...]:
        return *self.wrong, *self.right_here, *self.right_elsewhere


@dataclass(frozen=True)
class Place:
    """A question at a branch, and what it did there on the images to look at.

    ``net`` is how many more images are right. With ``then``, the question changes
    nothing alone, and ``net`` is what it does together with that question below it, on the
    images that answered ``side``. That is more than any question does alone at this branch.
    ``gives`` holds what yes and no predict, for the question that changes answers.
    """

    leaf_id: str
    drafted: Drafted
    net: float
    gain: float
    then: Drafted | None = None
    side: str | None = None
    gives: tuple[str, str] | None = None


def half_to_look_at(ids: Iterable[str], partner: Mapping[str, str] | None = None,
                    per_request: int = judge_pass.PER_REQUEST) -> frozenset[str]:
    """Every other request. An image never shares a request with the other half.

    With one image per request, two images that belong together can go to the same half: ``partner``
    names the other one of each.
    """
    ids, partner = list(ids), partner or {}
    look = {i for group in judge_pass.requests_of(ids, per_request)[::2] for i in group}
    return frozenset(i for i in ids if min(i, partner.get(i, i)) in look)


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


def share_out(kinds: Sequence[Kind], n: int, had: Counter[tuple[str, ...]], *, each: bool = False
              ) -> list[tuple[Kind, int | None]]:
    """``n`` sheets. A kind gets them in proportion to its mistakes. With ``each``, all get one first, if they can.

    ``had`` counts the sheets that each pair of labels has had so far, over all rounds,
    so that the smaller kinds get their turn. Every other sheet of a pair is there to build on what
    earlier writers found. It comes with its place among those of this round: 0 for the best find.
    """
    out: list[tuple[Kind, int | None]] = []
    building: Counter[tuple[str, ...]] = Counter()
    for done in range(n if kinds else 0):
        kind = kinds[done] if each and done < len(kinds) <= n else max(
            kinds, key=lambda one: len(one.mistakes) / (1 + had[one.pair]))
        pair = kind.pair
        out.append((kind, building[pair] if had[pair] % 2 else None))
        building[pair] += had[pair] % 2
        had[pair] += 1
    return out


def worth_building_on(mistakes: int, right: int) -> float:
    """High if a rule or an answer covers many mistakes, and few images that are right without it."""
    return mistakes ** 2 / (mistakes + right) if mistakes else 0.0


def sheet(kind: Kind, right: Mapping[str, Sequence[str]], labels: Mapping[str, str], *, seed: str,
          wrong: Iterable[str] | None = None, right_here: Iterable[str] | None = None,
          below: tuple[Drafted, str] | None = None) -> Sheet:
    """Three samples: mistakes, right answers of the branch, right answers for the true label.

    A writer that builds on an earlier find gets the first two from the images named here.
    """
    rng = random.Random(seed)

    def some(ids: Iterable[str]) -> tuple[str, ...]:
        pool = sorted(ids)
        return tuple(rng.sample(pool, min(SHOWN, len(pool))))

    return Sheet(kind, some(kind.mistakes if wrong is None else wrong),
                 some(right.get(kind.leaf_id, ()) if right_here is None else right_here),
                 some(i for leaf_id, ids in right.items() if labels[leaf_id] == kind.true
                      for i in ids), below)


class Branch:
    """The images of one branch as the bits of a number, so that every pair of questions can be tried."""

    def __init__(self, members: Sequence[Sample], *, label: str, classes: Sequence[str]):
        self.members, self.label, self.classes = members, label, classes
        self.bit = {s.pair: 1 << n for n, s in enumerate(members)}
        self.all = (1 << len(members)) - 1
        self.truths = [self.among(s.pair for s in members if s.truth == one) for one in classes]

    def among(self, pairs: Iterable[tuple[str, str]]) -> int:
        out = 0
        for pair in pairs:
            out |= self.bit[pair]
        return out

    def counts(self, side: int) -> list[int]:
        return [(side & truth).bit_count() for truth in self.truths]

    def right(self, side: int) -> int:
        """How many images of this side are right under the branch's own label."""
        return self.counts(side)[self.classes.index(self.label)] if self.label in self.classes else 0

    def label_of(self, counts: Sequence[int]) -> str:
        return majority_label(dict(zip(self.classes, counts)), classes=self.classes, prefer=self.label)

    def sides(self, says: Mapping[tuple[str, str], str]) -> tuple[int, int] | None:
        """The images with yes and with no. ``None``, if too few have an answer.

        An image without an answer goes with the side that most images take.
        """
        yes = self.among(pair for pair in self.bit if says.get(pair) == YES)
        known = self.among(pair for pair in self.bit if pair in says)
        if not says or known.bit_count() < ANSWERED * len(self.members):
            return None
        rest = self.all & ~known
        return (yes | rest, known & ~yes) if 2 * yes.bit_count() > known.bit_count() else (yes, self.all & ~yes)


def _purity(counts: Sequence[int]) -> float:
    """The Gini impurity of a side times its images is their number minus this."""
    return sum(c * c for c in counts) / n if (n := sum(counts)) else 0.0


def _gain(yes: Sequence[int], no: Sequence[int]) -> float:
    return _purity(yes) + _purity(no) - _purity([a + b for a, b in zip(yes, no)])


def at_branch(one: Drafted, members: Sequence[Sample],
              answers: Mapping[str, Mapping[tuple[str, str], str]], *, label: str,
              classes: Sequence[str]) -> dict[str, object]:
    """What a question does at one branch, for the record and for the next writers."""
    branch = Branch(members, label=label, classes=classes)
    sides = branch.sides(answers.get(one.question_id, {}))
    if sides is None:
        return {"net": None, "gain": None, "yes_class_counts": {}, "no_class_counts": {}}
    yes, no = map(branch.counts, sides)
    return {"net": float(max(yes) + max(no) - branch.right(branch.all)), "gain": round(_gain(yes, no), 4),
            **{f"{name}_class_counts": {c: n for c, n in sorted(zip(classes, counts)) if n}
               for name, counts in (("yes", yes), ("no", no))}}


def to_build_on(questions: Iterable[Drafted], kind: Kind, right: Iterable[str], members: Sequence[Sample],
                answers: Mapping[str, Mapping[tuple[str, str], str]], *, classes: Sequence[str], turn: int
                ) -> tuple[Drafted, str, list[str], list[str]] | None:
    """An earlier question, and the answer that many mistakes of this kind share with few right images.

    Returns these mistakes and right images, too. ``turn`` 0 asks for the best such question. The
    answer must do better than taking the whole branch.
    """
    wrong, right = set(kind.mistakes), set(right)
    branch = Branch(members, label=kind.label, classes=classes)
    images = [(bit, pair[0]) for pair, bit in branch.bit.items()]
    whole = worth_building_on(len(wrong), len(right))
    found = []
    for one in questions:
        if (sides := branch.sides(answers.get(one.question_id, {}))) is None:
            continue
        for answer, side in zip((YES, NO), sides):
            here = {image_id for bit, image_id in images if side & bit}
            worth = worth_building_on(len(wrong & here), len(right & here))
            if len(wrong & here) > 1 and right & here and worth > whole:
                found.append((worth, one, answer, sorted(wrong & here), sorted(right & here)))
    if not found:
        return None
    found.sort(key=lambda f: (-f[0], f[1].question_id, f[2]))
    return found[turn % len(found)][1:]


def ranked(questions: Iterable[Drafted], branches: Mapping[str, tuple[str, Sequence[Sample]]],
           answers: Mapping[str, Mapping[tuple[str, str], str]], *, classes: Sequence[str],
           min_leaf: int, max_depth: int, skip: Collection[tuple[str, str]] = (),
           on_path: Mapping[str, Collection[str]] | None = None,
           refused: Mapping[tuple[str, frozenset[str]], float] | None = None, min_more: float = 1
           ) -> list[Place]:
    """Every place where a question of the pool would help, the best first.

    ``branches`` holds the label and the images to look at for each branch, and
    ``answers`` what the reader said to each question. Places in ``skip`` were tried.
    The first key is the number of images a question sets right. The drop in the mix of true
    labels, which counts every image of the branch, breaks the ties.

    ``refused`` has the net of every question that failed its check, by branch, alone or below
    another one. There and further down it comes back only if it sets ``min_more`` more images
    right than it did. A pair, too, has to do so much better than its second question does alone.
    Otherwise a refused question would return below every question that changes nothing. The
    refused pairs are in there as well, since a pair in reverse order is the same change.
    """
    questions = list(questions)
    refused = refused or {}
    out: list[Place] = []
    for leaf_id, (label, members) in branches.items():
        if not members or depth_of(leaf_id) >= max_depth:
            continue
        above = set((on_path or {}).get(leaf_id, ()))
        branch = Branch(members, label=label, classes=classes)
        asked_here = [(one, sides) for one in questions if one.question_id not in above
                      and (sides := branch.sides(answers.get(one.question_id, {}))) is not None]
        path = [leaf_id]
        while (up := parent_id(path[-1])) is not None:
            path.append(up)
        failed: dict[frozenset[str], float] = {}
        for (at, ids), net in refused.items():
            if at in path:
                failed[ids] = max(net, failed.get(ids, net))
        waiting, alone = [], 0.0
        # What each question does here without another one, or did when it was refused.
        own: dict[str, float] = {}
        for one, sides in asked_here:
            yes, no = map(branch.counts, sides)
            net, gain = float(max(yes) + max(no) - branch.right(branch.all)), _gain(yes, no)
            before = failed.get(frozenset((one.question_id,)))
            own[one.question_id] = max(net, before or 0.0)
            if (leaf_id, one.question_id) in skip or min(s.bit_count() for s in sides) < min_leaf:
                continue
            labels = branch.label_of(yes), branch.label_of(no)
            if labels[0] != labels[1]:
                if net > 0 and (before is None or net >= before + min_more):
                    out.append(Place(leaf_id, one, net, gain, gives=labels))
                    alone = max(alone, net)
            elif labels[0] == label and gain > 0:
                waiting.append((one, gain, sides))
        if depth_of(leaf_id) + 1 >= max_depth:
            continue
        for one, gain, sides in waiting:
            below = []
            for answer, side in zip((YES, NO), sides):
                counts, right = branch.counts(side), branch.right(side)
                for other, (says_yes, _) in asked_here:
                    yes = branch.counts(side & says_yes)
                    no = [a - b for a, b in zip(counts, yes)]
                    net = float(max(yes) + max(no) - right)
                    if net > alone and net >= own[other.question_id] + min_more and other is not one and (
                            min(sum(yes), sum(no)) >= min_leaf) and net >= min_more + failed.get(
                            frozenset((one.question_id, other.question_id)), -min_more):
                        below.append((net, _gain(yes, no), other, answer,
                                      (branch.label_of(yes), branch.label_of(no))))
            if below:
                net, more, other, answer, labels = max(
                    below, key=lambda b: (b[0], b[1], b[2].question_id, b[3]))
                out.append(Place(leaf_id, one, net, gain + more, then=other, side=answer, gives=labels))
    # A question that waits needs a second step, so at the same net it comes later.
    return sorted(out, key=lambda p: (-p.net, p.then is not None, -p.gain, p.leaf_id,
                                      p.drafted.question_id))
