"""Rules from many writers at once, and which of them is worth a full check.

The graph's writers get the same sheets as the tree's (``pipeline.tree.question_pool``): mistakes of
one kind, right answers with the label the judges gave, right answers with the true label. They see
only the half of the training images that is there to look at.

The judges then read each rule on a third of that half: every request that holds a mistake the rule
should fix, and others to see what it breaks. That only ranks the rules. The best ones go through
the training check on the other half and through validation, one at a time. A rule that is not used
stays in the pool, and is tried out again once the policy has changed.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice
from math import ceil
from typing import Any

from pipeline.experiment.rule_writer import SEVERAL
from pipeline.tree.question_pool import Kind

# Growth ends after this many rounds of writers in a row without a kept rule.
MAX_IDLE_ROUNDS = 3
# A rule is tried out on one in this many of the images that writers look at.
TRIAL_PART = 3
HOW_RULES_ARE_CHOSEN = (
    "Your rule is first tried out on training images like these. The best rules are then checked on "
    "training images that no writer has seen. Only the answers that change to or from the label your "
    "rule speaks for count there: it must fix more of them than it breaks, by more than chance "
    "explains, and set more answers right than wrong in all. Recall and FPR are limited at validation "
    "only.")


@dataclass
class Rule:
    """One written rule. ``trial`` says what it did under the policy ``under``."""

    doc: dict[str, str]
    kind: Kind
    step: int
    writer: int
    sheet: dict[str, list[str]]
    under: str | None = None
    trial: dict[str, Any] | None = None
    status: str = "ranked"
    tried: list[dict[str, Any]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"k{self.step}-w{self.writer}"

    @property
    def label(self) -> str | None:
        """The label the rule speaks for, if it is one."""
        return None if self.doc["favors"] == SEVERAL else self.doc["favors"]

    @property
    def net(self) -> int:
        return self.trial["net"] if self.trial else 0

    def outcome(self, step: int, status: str) -> None:
        self.status = status
        self.tried.append({"step": step, "outcome": status})

    def record(self) -> dict[str, Any]:
        return {"rule_id": self.name, **self.doc, "label": self.kind.label, "true": self.kind.true,
                "step": self.step, "writer": self.writer, "trial": self.trial, "status": self.status,
                "tried": self.tried}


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
                 truth: Mapping[str, str]) -> list[str]:
    """Every request with a lasting mistake the rule should fix, then others up to the usual part."""
    wanted = {i for i in lasting if truth[i] == (rule.label or rule.kind.true)}
    chosen = [group for group in requests if wanted.intersection(group)]
    if not chosen:
        return []
    others = (group for group in requests if not wanted.intersection(group))
    chosen += islice(others, max(0, ceil(len(requests) / TRIAL_PART) - len(chosen)))
    return [i for group in chosen for i in group]


def tried_out(rule: Rule, before: Sequence[Mapping[str, str]], after: Mapping[str, str],
              truth: Mapping[str, str]) -> dict[str, Any]:
    """How many lasting mistakes the rule set right, and how many safe answers it turned to its label.

    ``before`` holds every reading without the rule, for all images that writers look at. An image
    that was right only sometimes says nothing about the rule. The trial holds all mistakes the rule
    should fix but only some of the safe answers, so ``net`` counts what it broke for all of them.
    """
    safe = {i for i in truth if all(answers.get(i) == truth[i] for answers in before)}
    fixed, broke = [], []
    for i, label in after.items():
        if label == truth[i]:
            if rule.label in (None, label) and all(answers.get(i) != truth[i] for answers in before):
                fixed.append(i)
        elif i in safe and rule.label in (None, label):
            broke.append(i)
    in_all = len(broke) * len(safe) / max(1, len(safe & after.keys()))
    return {"fixed": len(fixed), "broke": len(broke), "broke_in_all": round(in_all, 1),
            "net": round(len(fixed) - in_all), "fixed_ids": sorted(fixed), "broke_ids": sorted(broke),
            "n_images": len(after)}


def worth_a_check(rules: Iterable[Rule], *, under: str, min_net: int) -> list[Rule]:
    """The rules that help under this policy, the best first."""
    return sorted((r for r in rules if r.status == "ranked" and r.under == under and r.net >= min_net),
                  key=lambda r: (-r.net, -r.trial["fixed"], r.step, r.writer))


def to_read_again(rules: Iterable[Rule], *, under: str, most: int) -> list[Rule]:
    """The best rules that were last tried out under an earlier policy."""
    return sorted((r for r in rules if r.status == "ranked" and r.under != under and r.net > 0),
                  key=lambda r: (-r.net, r.step, r.writer))[:most]


def earlier(rules: Iterable[Rule], kind: Kind, most: int = 8) -> list[dict[str, Any]]:
    """What became of the rules written for the same kind of mistake, for the next writer."""
    same = [r for r in rules if (r.kind.label, r.kind.true) == (kind.label, kind.true)]
    return [{"rule": r.doc["rule"], "favors": r.doc["favors"],
             **({"set_right": r.trial["fixed"], "set_wrong": r.trial["broke"]} if r.trial else {}),
             "outcome": {"ranked": "not checked yet"}.get(r.status, r.status)}
            for r in sorted(same, key=lambda r: (-r.net, r.step, r.writer))[:most]]
