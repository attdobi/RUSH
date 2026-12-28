"""How a graph and a tree learn on top of a second look, for all pairs of labels at once.

A judge has answered the simple question and has looked twice at the images in doubt between two labels
(``pipeline/experiment/look_again.py``). What is learned here goes along with the pictures of that second look, never
in their place. A graph learns lines for a pair of labels, and every image in doubt between the two gets all of them.
A tree learns yes/no questions, each for one branch: the pair, what the second look said, and the answers so far.

Everything else is the same for both. In a round each place with enough mistakes gets three texts, written from one
half of the training images. The other half picks the best of them, or none. The validation images then decide once,
on all places together. The next round starts from the new answers, and the halves change their parts. A round that is
refused does not end the growth: the next one writes other texts from the other half.

Nothing here asks a model or opens a file. ``write``, ``ask`` and ``decide`` do that.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
import random
from typing import Any, NamedTuple

from pipeline.tree.model import BRANCHES, NO, ROOT_ID, YES, DecisionTree, child_id

ROUNDS = 3
# Texts for a place in one round.
TEXTS = 3
# A place gets texts if the half that they are written from holds so many mistakes in reach, and the other half one.
ENOUGH = 3
# What the writer sees of a place: so many mistakes, and so many right answers of each of the two labels.
WRONG, RIGHT = 8, 4
# The stages of a round, by the names that the spending has (``pipeline/experiment/spend.py``).
CHECK, VALIDATION, TRAINING = "draft_check", "validation", "training"

_IN_DOUBT = "Is it in doubt between {} and {}?"


@dataclass(frozen=True)
class Case:
    """An image in doubt between two labels, and what the judge says about it by now."""

    image: str
    truth: str
    pair: str               # The two labels, for example ``2|7``.
    said: str | None        # None without a usable answer, which counts as wrong.
    place: str | None       # Where a text can help next. None: the tree has lost this image.
    why: str = ""           # The judge's own short reason.
    sure: float | None = None

    @property
    def right(self) -> bool:
        return self.said == self.truth

    @property
    def in_reach(self) -> bool:
        """A mistake that a text about the two labels can repair, because one of them is right."""
        return not self.right and self.truth in self.pair.split("|")


class Said(NamedTuple):
    """What the judge answers: a label, or yes or no. None if it was no usable answer."""

    answer: str | None
    why: str = ""
    sure: float | None = None


Answers = Mapping[str, Said]
# ``ask(stage, round, [(case, texts), ...])`` asks about each image with the texts that go along.
Ask = Callable[[str, int, Sequence[tuple[Case, tuple[str, ...]]]], Answers]


@dataclass
class Draft:
    """One text for one place, and what it did on the half that checks it."""

    text: str
    gives: tuple[str, str] | None = None    # The labels that yes and no stand for, if it is a question.
    fixed: int = 0
    broken: int = 0
    after: list[Case] = field(default_factory=list, repr=False)

    @property
    def net(self) -> int:
        return self.fixed - self.broken


class Sheet(NamedTuple):
    """What the writer gets for one place."""

    place: str
    pair: str
    mistakes: int           # All of them in this half that are in reach. ``wrong`` shows some.
    wrong: list[Case]
    right: list[Case]
    tried: list[Draft]      # Texts of earlier rounds that were not kept here.


@dataclass
class Round:
    k: int
    writing: list[Case]             # The half that the texts were written from, as it stood.
    sheets: list[Sheet]
    drafts: dict[str, list[Draft]]
    chosen: dict[str, Draft]
    rule: dict[str, Any] | None     # What the validation images decided. None if no text helped the checking half.
    checks: list[Case]              # The validation images after this round.
    tried: list[Case]               # The same with the chosen texts, also if they were refused.

    @property
    def kept(self) -> bool:
        return bool(self.rule and self.rule["pass"])


class Graph:
    """Lines for each pair of labels. The judge gives a label and sees all lines of the pair."""

    kind, text = "graph", "line"

    def __init__(self, learned: Mapping[str, Sequence[str]] | None = None) -> None:
        self.learned: dict[str, list[str]] = {pair: list(lines) for pair, lines in (learned or {}).items()}

    @staticmethod
    def place(pair: str, said: str | None) -> str:
        return pair

    def told(self, place: str) -> list[str]:
        """What the judge is told there already."""
        return self.learned.get(place, [])

    def with_text(self, place: str, text: str) -> tuple[str, ...]:
        return (*self.told(place), text)

    def answered(self, cases: Iterable[Case], answers: Answers, gives: None = None) -> tuple[list[Case], None]:
        return [replace(case, said=said, why=why, sure=sure)
                for case in cases for said, why, sure in [answers[case.image]]], None

    def keep(self, place: str, draft: Draft) -> None:
        self.learned.setdefault(place, []).append(draft.text)

    def read(self, cases: Iterable[Case], ask: Ask, stage: str, k: int = 0) -> list[Case]:
        """What the graph says about these images. For a pair without a line the second look stands."""
        cases = list(cases)
        answers = ask(stage, k, [(case, tuple(lines)) for case in cases if (lines := self.told(case.place))])
        return [self.answered([case], answers)[0][0] if case.image in answers else case for case in cases]


class Tree:
    """Yes/no questions. Each has the two labels that its answers stand for at its branch."""

    kind, text = "tree", "question"

    def __init__(self, learned: Mapping[str, Sequence[str]] | None = None) -> None:
        # By place: the question, the label for yes, the label for no.
        self.learned: dict[str, tuple[str, str, str]] = {place: tuple(one) for place, one in (learned or {}).items()}

    @staticmethod
    def place(pair: str, said: str | None) -> str | None:
        """The branch, for example ``2|7 2 yn``: in doubt between 2 and 7, the judge said 2, then yes and no."""
        return None if said is None else f"{pair} {said} "

    def told(self, place: str) -> list[tuple[str, str]]:
        """The questions on the way there, each with its answer."""
        start, path = place.rsplit(" ", 1)
        return [(self.learned[f"{start} {path[:n]}"][0], YES if step == "y" else NO) for n, step in enumerate(path)]

    def with_text(self, place: str, text: str) -> tuple[str, ...]:
        return (text,)

    def answered(self, cases: Iterable[Case], answers: Answers, gives: tuple[str, str] | None = None
                 ) -> tuple[list[Case], tuple[str, str]]:
        """Yes and no stand for one label of the pair each, so the answer always matters.

        Without ``gives`` it is the way around that gives more right answers here. If both give as many, no keeps the
        label that the branch had.
        """
        cases = list(cases)
        if gives is None:
            first, second = cases[0].pair.split("|")

            def right(gives: tuple[str, str]) -> int:
                labels = dict(zip(BRANCHES, gives))
                return sum(labels.get(answers[case.image].answer) == case.truth for case in cases)

            gives = max(((first, second), (second, first)), key=lambda gives: (right(gives), gives[1] == cases[0].said))
        labels, after = dict(zip(BRANCHES, gives)), []
        for case in cases:
            answer, why, sure = answers[case.image]
            after.append(replace(case, said=labels.get(answer), why=why, sure=sure,
                                 place=f"{case.place}{answer[0]}" if answer in labels else None))
        return after, gives

    def keep(self, place: str, draft: Draft) -> None:
        self.learned[place] = (draft.text, *draft.gives)

    def read(self, cases: Iterable[Case], ask: Ask, stage: str, k: int = 0) -> list[Case]:
        """What the tree says about these images, one question after the other."""
        cases = {case.image: case for case in cases}
        while asked := [case for case in cases.values() if case.place in self.learned]:
            answers = ask(stage, k, [(case, (self.learned[case.place][0],)) for case in asked])
            for case in asked:
                cases[case.image] = self.answered([case], answers, self.learned[case.place][1:])[0][0]
        return list(cases.values())

    def policy(self, *, area: str, classes: Sequence[str], question: str, version: str = "t0") -> DecisionTree:
        """The same as a decision tree over a question with ten answers.

        Its root holds what the judge said after the second look. Below it each pair with a learned question has a
        question of its own, whether the image is in doubt between these two. The first answer and the most similar
        labeled image settle that one, so nobody is asked.
        """
        tree, starts, free = DecisionTree.digit_root(area=area, classes=classes, question=question), {}, {}
        for place, (text, *gives) in self.learned.items():
            start, path = place.rsplit(" ", 1)
            pair, said = start.split(" ")
            if start not in starts:
                at = free.get(said, child_id(ROOT_ID, said))
                tree = tree.split_leaf(at, question=in_doubt_question(pair), yes_label=said, no_label=said,
                                       provenance={"settled_by": "look-alike"})
                starts[start], free[said] = child_id(at, YES), child_id(at, NO)
            tree = tree.split_leaf(".".join((starts[start], *path)), question=text, yes_label=gives[0],
                                   no_label=gives[1], provenance={"place": place})
        tree.version = version
        return tree


Form = Graph | Tree


def in_doubt_question(pair: str) -> str:
    return _IN_DOUBT.format(*pair.split("|"))


def mostly_wrong(cases: Iterable[Case]) -> dict[str, str]:
    """The branches of a tree without questions where the judge is wrong more often than right, and the label to give
    there instead.

    It takes no words. So it shows how much of what a tree gains comes from these counts alone.
    """
    counts = defaultdict(Counter)
    for case in cases:
        if case.said is not None:
            counts[case.pair, case.said][case.truth] += 1
    other = {}
    for (pair, said), some in counts.items():
        label = max(pair.split("|"), key=some.__getitem__)
        if some[label] >= ENOUGH and some[label] > some[said]:
            other[Tree.place(pair, said)] = label
    return other


def _at(cases: Iterable[Case]) -> dict[str, list[Case]]:
    places = defaultdict(list)
    for case in cases:
        if case.place is not None:
            places[case.place].append(case)
    return places


def _sheets(writing: Sequence[Case], checking: Sequence[Case], tried: Mapping[str, list[Draft]], seed: str
            ) -> list[Sheet]:
    """A sheet for every place that has enough mistakes in reach, the one with the most first.

    The right answers come from all images of the pair, so that the writer sees both labels.
    """
    known, there, sheets = defaultdict(list), _at(checking), []
    for case in sorted(writing, key=lambda case: case.image):
        if case.right:
            known[case.pair, case.truth].append(case)
    for place, cases in _at(writing).items():
        wrong = sorted((case for case in cases if case.in_reach), key=lambda case: case.image)
        if len(wrong) < ENOUGH or not any(case.in_reach for case in there.get(place, ())):
            continue
        draw, pair = random.Random(f"{seed}:{place}"), cases[0].pair
        sheets.append(Sheet(
            place, pair, len(wrong), draw.sample(wrong, min(WRONG, len(wrong))),
            [case for label in pair.split("|") for case in draw.sample(
                known[pair, label], min(RIGHT, len(known[pair, label])))], list(tried.get(place, ()))))
    return sorted(sheets, key=lambda sheet: (-sheet.mistakes, sheet.place))


def _best(drafts: Iterable[Draft]) -> Draft | None:
    """The text that repairs most, less what it spoils. Of two equal ones the one that spoils less, then the first."""
    return max((one for one in drafts if one.net > 0), key=lambda one: (one.net, -one.broken), default=None)


def _with(form: Form, cases: Sequence[Case], chosen: Mapping[str, Draft], answers: Answers) -> list[Case]:
    """These images after the chosen texts. Where none was chosen nothing changes."""
    after = {case.image: case for place, some in _at(cases).items() if place in chosen
             for case in form.answered(some, answers, chosen[place].gives)[0]}
    return [after.get(case.image, case) for case in cases]


def grow(form: Form, halves: tuple[Sequence[Case], Sequence[Case]], checks: Sequence[Case], *,
         write: Callable[[int, list[Sheet]], Mapping[str, Sequence[str]]], ask: Ask,
         decide: Callable[[Sequence[Case], Sequence[Case]], dict[str, Any]], seed: str, rounds: int = ROUNDS
         ) -> Iterator[Round]:
    """One round after the other, and ``form`` holds what they have kept.

    ``halves`` are the training images in doubt and ``checks`` the validation images in doubt. ``write`` returns the
    texts for each place. ``decide`` compares the answers to all validation images before and after the round. Growth
    ends early if no place has enough mistakes left.
    """
    halves, checks = [list(half) for half in halves], list(checks)
    refused: dict[str, list[Draft]] = defaultdict(list)

    def asked(cases: Iterable[Case], texts: Mapping[str, str]) -> list[tuple[Case, tuple[str, ...]]]:
        return [(case, form.with_text(case.place, texts[case.place])) for case in cases if case.place in texts]

    for k in range(1, rounds + 1):
        writing, checking = (k + 1) % 2, k % 2
        sheets = _sheets(halves[writing], halves[checking], refused, f"{seed}:{k}")
        if not sheets:
            return
        drafts = {place: [Draft(text) for text in texts] for place, texts in write(k, sheets).items()}
        there = _at(halves[checking])
        for n in range(max(map(len, drafts.values()), default=0)):
            now = {place: some[n] for place, some in drafts.items() if n < len(some)}
            answers = ask(CHECK, k, asked(halves[checking], {place: one.text for place, one in now.items()}))
            for place, one in now.items():
                one.after, one.gives = form.answered(there[place], answers)
                changed = [(old.right, new.right) for old, new in zip(there[place], one.after)]
                one.fixed, one.broken = changed.count((False, True)), changed.count((True, False))
        chosen = {place: best for place, some in drafts.items() if (best := _best(some))}
        one = Round(k, halves[writing], sheets, drafts, chosen, None, checks, checks)
        if chosen:
            texts = {place: best.text for place, best in chosen.items()}
            one.tried = _with(form, checks, chosen, ask(VALIDATION, k, asked(checks, texts)))
            one.rule = decide(checks, one.tried)
        if one.kept:
            answers = ask(TRAINING, k, asked(halves[writing], texts))
            halves[writing] = _with(form, halves[writing], chosen, answers)
            known = {case.image: case for best in chosen.values() for case in best.after}
            halves[checking] = [known.get(case.image, case) for case in halves[checking]]
            for place, best in chosen.items():
                form.keep(place, best)
            one.checks = checks = one.tried
        for place, some in drafts.items():
            refused[place] += [draft for draft in some if not (one.kept and draft is chosen.get(place))]
        yield one
