"""Rules from many writers at once, and which of them is worth a full check.

The graph's writers get the same sheets as the tree's (``pipeline.tree.question_pool``): mistakes of
one kind, right answers with the label the judges gave, right answers with the true label. They see
only the half of the training images that is there to look at.

The judges then read each rule on a third of that half (``--trial-part``): every request that holds a
mistake the rule should fix, and others to see what it breaks. That only ranks the rules. The best ones go through
the training check on the other half and through validation, one at a time. A rule that is not used
stays in the pool, and is tried out again once the policy has changed.

A rule that fixes much often breaks much, too. So half of the later writers get such a rule to
improve: mistakes that it set right, next to right answers that it turned wrong (``to_improve``).

With ``--example-pictures``, a rule comes with labeled pictures from its writer's sheet, which the
judges see in front of the images. Some rules then need no writer. They show pictures and say
nothing: either the two labels of one kind of mistake (``by_example``), or mistakes of several kinds
(``a_set``). They cost no writer, so after each kept rule new ones are drawn from what is still wrong.
A graph can also grow from these alone, with ``--writers 0``. Some images come in pairs, such as a
photo and the AI picture made after it. A mistake is then shown next to the other one of its pair.
With ``--surest-mistakes`` one of the sets is the simplest one there is: for each label, the mistakes
that the judge was surest of (``the_surest``), as the judge says itself or as its thinking was short
(``--sure-by``, ``sureness``). ``--max-pictures`` limits what a whole graph shows, because
every picture is paid for with each request, and a small model takes only a few (``that_fit``).

A judge may see enough and still draw the line between two labels in the wrong place. Then its mistakes
are the answers it is least sure of, and no writer has to find that out. With ``--rules-by-count`` the
program counts on the training images how sure a judge should be, and says so in a rule (``by_count``).

With ``--clusters`` several rules are checked at the same time and can join in one step
(``for_different_mistakes``, ``pipeline.experiment.rule_clusters``).
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice
from math import ceil
from typing import Any

from pipeline.experiment import UNDECIDED
from pipeline.experiment.rule_clusters import Cluster
from pipeline.experiment.rule_writer import SEVERAL
from pipeline.providers.kg_label import BY_EXAMPLE
from pipeline.tree.question_pool import SHOWN, Kind, Sheet, worth_building_on

# A rule is tried out on one in this many of the images that writers look at.
TRIAL_PART = 3
# A set of examples has mistakes of up to this many kinds.
KINDS_IN_A_SET = 6
# How sure a judge has to be, in percent. A rule by count names one of these.
SURE = (60, 70, 80, 90)
# What tells how sure a judge was: what it says itself, or how short it thought.
CONFIDENCE, THINKING = "confidence", "thinking"
HOW_TO_IMPROVE = (
    "An earlier writer wrote this rule. It is not part of the policy. It set the misaligned_samples right, "
    "but it also turned the right answers listed under turned_wrong wrong. Compare the two groups and find "
    "what tells them apart. Then write one rule that still sets the first group right and leaves the second "
    "alone. Keep the cue of the earlier rule and say when it does not count, or use a better cue.")
HOW_RULES_ARE_CHOSEN = (
    "Your rule is first tried out on training images like these. The best rules are then checked on "
    "training images that no writer has seen. Only the answers that change to or from the label your "
    "rule speaks for count there: it must fix more of them than it breaks, by more than chance "
    "explains, and set more answers right than wrong in all. Recall and FPR are limited at validation "
    "only.")
SHOWN_WITH_A_RULE = (
    " The judges see your rule together with {n} labeled pictures from your examples, half of them "
    "mistakes and half right answers. Write what these pictures have in common and what tells them apart.")


@dataclass
class Rule:
    """One written rule. ``trial`` says what it did under the policy ``under``."""

    doc: dict[str, str]
    kind: Kind
    step: int
    writer: int
    sheet: dict[str, list[str]]
    improves: str | None = None
    under: str | None = None
    trial: dict[str, Any] | None = None
    status: str = "ranked"
    tried: list[dict[str, Any]] = field(default_factory=list)
    # The labeled pictures that the judges see with the rule: the label and the image.
    examples: tuple[tuple[str, str], ...] = ()
    # No writer. ``writer`` is then its number among the rules by example, or by count, of its step.
    by_example: bool = False
    by_count: bool = False

    @property
    def name(self) -> str:
        return f"k{self.step}-{'e' if self.by_example else 'c' if self.by_count else 'w'}{self.writer}"

    @property
    def label(self) -> str | None:
        """The label the rule speaks for. If it names several, the true label of its writer's mistakes.

        None for a set of examples. It is there for mistakes of every kind, so every answer counts.
        """
        favors = self.doc["favors"]
        label = self.kind.true if favors == SEVERAL else favors
        return None if label == SEVERAL else label

    @property
    def net(self) -> int:
        return self.trial["net"] if self.trial else 0

    def outcome(self, step: int, status: str) -> None:
        self.status = status
        self.tried.append({"step": step, "outcome": status})

    def record(self) -> dict[str, Any]:
        return {"rule_id": self.name, **self.doc, "label": self.kind.label, "true": self.kind.true,
                "step": self.step, "writer": self.writer, "improves": self.improves, "trial": self.trial,
                "status": self.status, "tried": self.tried,
                **({"examples": [{"label": label, "image_id": i} for label, i in self.examples]}
                   if self.examples else {}),
                **({"by_example": True} if self.by_example else {}),
                **({"by_count": True} if self.by_count else {}),
                **({"cluster": self.kind.title} if isinstance(self.kind, Cluster) else {})}


def pictures(sheet: Sheet, a_side: int, truth: Mapping[str, str], *, seed: str,
             beside: Mapping[str, str] | None = None) -> tuple[tuple[str, str], ...]:
    """``a_side`` mistakes of a sheet and as many right answers beside them, all with their true label.

    The right answers have the label that the judges gave the mistakes. For a writer that improves a
    rule they are the ones its rule turned wrong, and those can have any label. ``beside`` names, for
    images that come in pairs, the other one if the judges got it right. It then goes first.
    """
    rng = random.Random(seed)
    wrong = rng.sample(sheet.wrong, min(a_side, len(sheet.wrong)))
    right = [beside[i] for i in wrong if i in beside] if beside else []
    others = [i for i in sheet.right_here if i not in right]
    right += rng.sample(others, min(a_side - len(right), len(others)))
    out = [(truth[i], i) for i in (*wrong, *right)]
    rng.shuffle(out)
    return tuple(out)


def by_example(sheet: Sheet, step: int, n: int, a_side: int, truth: Mapping[str, str], *, seed: str,
               beside: Mapping[str, str] | None = None) -> Rule:
    """A rule without a writer. It names the two labels, and its pictures show them."""
    true, label = sheet.kind.true, sheet.kind.label
    shown = pictures(sheet, a_side, truth, seed=seed, beside=beside)
    doc = {"summary": f"Shows labeled images of {true} and {label}, which are easily confused",
           "title": f"{true} or {label} by example", "rule": BY_EXAMPLE, "favors": true}
    return Rule(doc, sheet.kind, step, n, {"wrong_ids": [i for name, i in shown if name == true],
                                          "right_ids": [i for name, i in shown if name == label]},
                examples=shown, by_example=True)


def a_set(kinds: Sequence[Kind], step: int, n: int, of_each: int, *, seed: str) -> Rule:
    """A rule without a writer that shows mistakes of several kinds, each with its true label.

    A kind with more mistakes is drawn more often, so that sets differ and the common mistakes are in most.
    With fewer kinds than a set has room for, as with two labels, each one shows more of its mistakes.
    """
    rng = random.Random(seed)
    left, drawn = list(kinds), []
    while left and len(drawn) < KINDS_IN_A_SET:
        drawn.append(rng.choices(left, [len(kind.mistakes) for kind in left])[0])
        left.remove(drawn[-1])
    of_each = of_each * KINDS_IN_A_SET // max(1, len(drawn))
    shown = [(kind.true, i) for kind in drawn for i in rng.sample(kind.mistakes, min(of_each, len(kind.mistakes)))]
    rng.shuffle(shown)
    doc = {"summary": "Shows labeled images of several kinds that were misread",
           "title": "Misread: " + ", ".join(f"{kind.true} as {kind.label}" for kind in drawn),
           "rule": BY_EXAMPLE, "favors": SEVERAL}
    wrong = [i for _, i in shown]
    return Rule(doc, Kind(SEVERAL, SEVERAL, SEVERAL, tuple(wrong)), step, n, {"wrong_ids": wrong, "right_ids": []},
                examples=tuple(shown), by_example=True)


def sureness(vote: Mapping[str, Any], by: str = CONFIDENCE) -> float | None:
    """How sure the judge was of this answer. By ``THINKING`` that is 1 without a thought, and less for a long one."""
    if by == CONFIDENCE:
        return vote.get("confidence")
    if vote.get("reasoning_tokens") is None:
        raise ValueError(f"the answers of {vote['model_id']} do not say how long it thought")
    return 1 / (1 + vote["reasoning_tokens"])


def surest_mistakes(said: Mapping[str, tuple[str, float | None]], truth: Mapping[str, str], n: int
                    ) -> tuple[tuple[str, str], ...]:
    """The images that a judge got wrong while it was surest, each with its true label.

    One for every label, then a second one for every label, and so on, up to ``n`` in all. A label
    without another mistake is passed over. ``said`` holds the judge's label for each image and how sure
    it was (``sureness``).

    This is the simplest way to choose labeled pictures, called "Confidence" in the test of 26 December
    2026 (``HANDOFF.md``). A graph has to do better with as many pictures.
    """
    wrong: dict[str, list[tuple[float, str]]] = {}
    for i, (label, sure) in said.items():
        if label != truth[i]:
            wrong.setdefault(truth[i], []).append((-(sure or 0.0), i))
    in_turn = sorted((turn, *mistake) for mistakes in wrong.values() for turn, mistake in enumerate(sorted(mistakes)))
    return tuple((truth[i], i) for _, _, i in in_turn[:n])


def the_surest(said: Mapping[str, tuple[str, float | None]], truth: Mapping[str, str], step: int, n: int,
               of_each: int) -> Rule:
    """A rule without a writer that shows ``surest_mistakes``, as many as ``a_set`` shows."""
    shown = surest_mistakes(said, truth, of_each * KINDS_IN_A_SET)
    doc = {"summary": "Shows labeled images that were misread while the judge was surest",
           "title": "Misread: the surest mistakes", "rule": BY_EXAMPLE, "favors": SEVERAL}
    wrong = [i for _, i in shown]
    return Rule(doc, Kind(SEVERAL, SEVERAL, SEVERAL, tuple(wrong)), step, n, {"wrong_ids": wrong, "right_ids": []},
                examples=shown, by_example=True)


def drawn_like(examples: Sequence[tuple[str, str]], truth: Mapping[str, str], *, seed: str
               ) -> tuple[tuple[str, str], ...]:
    """As many labeled images as ``examples``, with the same labels in the same order, drawn by chance."""
    rng = random.Random(seed)
    by_label: dict[str, list[str]] = {}
    for i in sorted(truth):
        by_label.setdefault(truth[i], []).append(i)
    drawn = {label: rng.sample(by_label.get(label, []), many)
             for label, many in Counter(label for label, _ in examples).items()}
    return tuple((label, drawn[label].pop()) for label, _ in examples)


def that_fit(rules: Iterable[Rule], room: int) -> list[Rule]:
    """These rules, each with no more pictures than there is ``room`` for.

    One that has no words is left out if none of its pictures fits.
    """
    rules = list(rules)
    for rule in rules:
        rule.examples = rule.examples[:room]
    return [rule for rule in rules if rule.examples or not rule.by_example]


def by_count(kinds: Sequence[Kind], answers: Mapping[str, tuple[str, float | None]], step: int,
             truth: Mapping[str, str], known: Collection[str] = ()) -> list[Rule]:
    """Rules without a writer that say how sure a judge must be before it gives a label.

    ``answers`` holds the label of every image to look at, and how sure the judge was. For each kind of
    mistake, a rule goes to every number under which more answers would become right than wrong.
    None that says the same as a rule in ``known``.
    """
    out: list[Rule] = []
    for kind in kinds:
        for sure in SURE:
            doubtful = [i for i, (label, conf) in answers.items()
                        if label == kind.label and conf is not None and round(100 * conf) < sure]
            wrong = sorted(i for i in doubtful if truth[i] == kind.true)
            right = sorted(i for i in doubtful if truth[i] == kind.label)
            text = f"Choose {kind.true} unless you are at least {sure}% sure that the image is {kind.label}."
            if len(wrong) > len(right) and text not in known:
                out.append(Rule({"summary": f"Says how sure a judge must be before it answers {kind.label}",
                                 "title": f"{kind.true} unless at least {sure}% sure", "rule": text,
                                 "favors": kind.true}, kind, step, len(out) + 1,
                                {"wrong_ids": wrong[:SHOWN], "right_ids": right[:SHOWN]}, by_count=True))
    return out


def sorted_answers(images: Iterable[str], first: Mapping[str, str], lasting: Iterable[str],
                   truth: Mapping[str, str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """``(wrong, right)`` by the label that the judges gave. A mistake that does not last is neither."""
    lasting = set(lasting)
    wrong: dict[str, list[str]] = {}
    right: dict[str, list[str]] = {}
    for i in sorted(images):
        if i in lasting:
            wrong.setdefault(first[i], []).append(i)
        elif first.get(i) == truth[i]:
            right.setdefault(first[i], []).append(i)
    return wrong, right


def trial_images(rule: Rule, requests: Sequence[Sequence[str]], lasting: Iterable[str],
                 truth: Mapping[str, str], *, part: int = TRIAL_PART, said: Mapping[str, str] | None = None
                 ) -> list[str]:
    """Every request with a lasting mistake the rule should fix, then others up to one in ``part``.

    With ``said``, the judges' answers, also every one with a lasting mistake that has the rule's label.
    """
    wanted = {i for i in lasting if rule.label in (None, truth[i], (said or {}).get(i))}
    chosen = [group for group in requests if wanted.intersection(group)]
    if not chosen:
        return []
    others = (group for group in requests if not wanted.intersection(group))
    chosen += islice(others, max(0, ceil(len(requests) / part) - len(chosen)))
    return [i for group in chosen for i in group]


def tried_out(rule: Rule, before: Sequence[Mapping[str, str]], after: Mapping[str, str],
              truth: Mapping[str, str], *, both_ways: bool = False) -> dict[str, Any]:
    """How many lasting mistakes the rule set right, and how many safe answers it turned to its label.

    ``both_ways`` also counts the answers that it turned away from its label, right ones and wrong ones,
    as the training check does. An answer that was given up (``UNDECIDED``) counts against every rule.

    ``before`` holds every reading without the rule, for all images that writers look at. An image
    that was right only sometimes says nothing about the rule, and neither does one of its own
    example pictures. The trial holds all mistakes the rule should fix but only some of the safe
    answers, so ``net`` counts what it broke for all of them.
    """
    safe = {i for i in truth if all(answers.get(i) == truth[i] for answers in before)}
    own = {i for _, i in rule.examples}
    fixed, broke = [], []
    for i, label in after.items():
        if i in own or rule.label not in (None, label) and label != UNDECIDED and not (
                both_ways and before[0].get(i) == rule.label):
            continue
        if label == truth[i]:
            if all(answers.get(i) != truth[i] for answers in before):
                fixed.append(i)
        elif i in safe:
            broke.append(i)
    in_all = len(broke) * len(safe) / max(1, len(safe & after.keys()))
    return {"fixed": len(fixed), "broke": len(broke), "broke_in_all": round(in_all, 1),
            "net": round(len(fixed) - in_all), "fixed_ids": sorted(fixed), "broke_ids": sorted(broke),
            "n_images": len(after)}


def worth_a_check(rules: Iterable[Rule], *, under: str, min_net: int) -> list[Rule]:
    """The rules that help under this policy, the best first."""
    return sorted((r for r in rules if r.status == "ranked" and r.under == under and r.net >= min_net),
                  key=lambda r: (-r.net, -r.trial["fixed"], r.step, r.writer))


def for_different_mistakes(rules: Iterable[Rule], *, under: str, min_net: int, most: int) -> list[Rule]:
    """Up to ``most`` rules to check at the same time, the best first.

    A mistake counts for the first of them that sets it right, and each must still come to ``min_net``.
    """
    left, fixed = worth_a_check(rules, under=under, min_net=min_net), set()
    out: list[Rule] = []

    def adds(rule: Rule) -> int:
        return rule.net - len(fixed.intersection(rule.trial["fixed_ids"]))

    while left and len(out) < most and adds(best := max(left, key=adds)) >= min_net:
        out.append(best)
        left.remove(best)
        fixed.update(best.trial["fixed_ids"])
    return out


def to_read_again(rules: Iterable[Rule], *, under: str, most: int) -> list[Rule]:
    """The best rules that were last tried out under an earlier policy.

    None by example. New ones cost nothing, and they show what this policy still gets wrong.
    """
    return sorted((r for r in rules if r.status == "ranked" and r.under != under and r.net > 0
                   and not r.by_example), key=lambda r: (-r.net, r.step, r.writer))[:most]


def to_improve(rules: Iterable[Rule], kind: Kind, right: Collection[str], turn: int
               ) -> tuple[Rule, list[str], list[str]] | None:
    """A rule for this kind of mistake that fixes much but also breaks much, and the images of both.

    Only mistakes that are left and answers that are right today count. The rule that fixes most for
    what it breaks gets the first ``turn``, the next one the second, and so on.
    """
    left, right = set(kind.mistakes), set(right)
    found = []
    for rule in rules:
        if rule.status == "kept" or not rule.trial or rule.label != kind.true:
            continue
        fixed = sorted(left.intersection(rule.trial["fixed_ids"]))
        broke = sorted(right.intersection(rule.trial["broke_ids"]))
        if len(fixed) > 1 and broke:
            found.append((worth_building_on(len(fixed), len(broke)), rule, fixed, broke))
    if not found:
        return None
    found.sort(key=lambda one: (-one[0], one[1].step, one[1].writer))
    return found[turn % len(found)][1:]


def improvement(found: tuple[Rule, Sequence[str], Sequence[str]], turned_wrong: Sequence[str]) -> dict[str, Any]:
    """What the writer is told about the rule that ``to_improve`` found."""
    rule, fixed, broke = found
    return {"rule": rule.doc["rule"], "mistakes_it_set_right": len(fixed),
            "right_answers_it_turned_wrong": len(broke), "turned_wrong": list(turned_wrong),
            "how": HOW_TO_IMPROVE}


def earlier(rules: Iterable[Rule], kind: Kind, most: int = 8) -> list[dict[str, Any]]:
    """What became of the rules written for the same kind of mistake, for the next writer."""
    same = [r for r in rules if (r.kind.label, r.kind.true) == (kind.label, kind.true)]

    def outcome(rule: Rule) -> str:
        if rule.status != "ranked":
            return rule.status
        return "refused at validation, together with others" if rule.tried else "not checked yet"

    return [{"rule": r.doc["rule"], "favors": r.doc["favors"],
             **({"set_right": r.trial["fixed"], "set_wrong": r.trial["broke"]} if r.trial else {}),
             "outcome": outcome(r)}
            for r in sorted(same, key=lambda r: (-r.net, r.step, r.writer))[:most]]
