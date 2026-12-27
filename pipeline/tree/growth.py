"""Growing a decision-tree policy from labeled items (no model calls here).

The growth rule is CART with language questions, in the spirit of ACT
(Agentic Classification Tree, arXiv 2509.26433): a drafter proposes yes/no
questions for one impure leaf, routers answer them on the fit items that
reached that leaf, and the split with the largest impurity decrease wins.
This module is the deterministic half: routing, impurity, split scoring, the
chance guard and leaf selection. Everything is a pure function of the answers
it is handed, so a run can be replayed from its answer log.

Samples are pooled per (item, router): each router routes an item by its own
answers, and impurity is computed over all of those samples together. A
question the routers answer inconsistently therefore scores worse, which
keeps the tree model-agnostic for the same reason the knowledge-graph loop
only trusts policy blame shared by two or more judges.
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from pipeline.scoring._common import ABSTAIN
from pipeline.tree.model import (
    NO,
    UNKNOWN,
    YES,
    Decision,
    DecisionTree,
    child_id,
    depth_of,
    normalize_answer,
    normalize_question,
    question_id,
)

CRITERIA = ("gini", "entropy")
DEFAULT_PERMUTATIONS = 200


@dataclass(frozen=True)
class Sample:
    """One (item, router) pair with the item's fit label."""

    image_id: str
    model_id: str
    truth: str

    @property
    def pair(self) -> tuple[str, str]:
        return (self.image_id, self.model_id)


def make_samples(
    image_ids: Iterable[str], model_ids: Sequence[str], truth: Mapping[str, str]
) -> list[Sample]:
    """Pooled samples for ``image_ids`` (items without a label are skipped)."""
    return [
        Sample(image_id=image_id, model_id=model_id, truth=str(truth[image_id]))
        for image_id in sorted(image_ids)
        if image_id in truth
        for model_id in model_ids
    ]


# ---------------------------------------------------------------------------
# Impurity


def gini(counts: Mapping[str, float]) -> float:
    total = float(sum(counts.values()))
    if total <= 0:
        return 0.0
    return 1.0 - sum((c / total) ** 2 for c in counts.values())


def entropy(counts: Mapping[str, float]) -> float:
    total = float(sum(counts.values()))
    if total <= 0:
        return 0.0
    out = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            out -= p * math.log2(p)
    return out


def impurity(counts: Mapping[str, float], criterion: str = "gini") -> float:
    if criterion == "gini":
        return gini(counts)
    if criterion == "entropy":
        return entropy(counts)
    raise ValueError(f"criterion must be one of {CRITERIA}, got {criterion!r}")


def majority_label(
    counts: Mapping[str, float], *, classes: Sequence[str], prefer: str | None = None
) -> str:
    """Majority class; ties go to ``prefer`` when tied, else class order."""
    if not counts or sum(counts.values()) <= 0:
        return str(prefer if prefer is not None else classes[0])
    top = max(counts.values())
    tied = [c for c in classes if counts.get(c, 0) == top]
    if not tied:  # labels outside the vocabulary — keep the caller's fallback
        return str(prefer if prefer is not None else classes[0])
    if prefer in tied:
        return str(prefer)
    return str(tied[0])


def errors_under(counts: Mapping[str, float], label: str) -> float:
    return float(sum(counts.values())) - float(counts.get(label, 0))


# ---------------------------------------------------------------------------
# Routing


def route(
    tree: DecisionTree,
    samples: Sequence[Sample],
    answers: Mapping[tuple[str, str], Mapping[str, str]],
) -> dict[tuple[str, str], Decision]:
    """Decide every sample from its own router's answers."""
    return {s.pair: tree.decide(answers.get(s.pair, {})) for s in samples}


def group_by_leaf(
    samples: Sequence[Sample], decisions: Mapping[tuple[str, str], Decision]
) -> dict[str, list[Sample]]:
    """The samples at each leaf. One without a first answer is at none (``DecisionTree.undecided``)."""
    out: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        if (decision := decisions[sample.pair]).label != ABSTAIN:
            out[decision.leaf_id].append(sample)
    return dict(out)


def leaf_report(
    tree: DecisionTree,
    by_leaf: Mapping[str, Sequence[Sample]],
    *,
    n_models: int,
    criterion: str = "gini",
) -> list[dict[str, Any]]:
    """Per-leaf fit statistics, in leaf-id order (empty leaves included)."""
    rows: list[dict[str, Any]] = []
    for leaf in tree.leaves():
        members = by_leaf.get(leaf.node_id, [])
        counts = Counter(s.truth for s in members)
        rows.append(
            {
                "leaf_id": leaf.node_id,
                "label": leaf.label,
                "depth": depth_of(leaf.node_id),
                "n_samples": len(members),
                "n_images": len({s.image_id for s in members}),
                "effective_images": round(len(members) / max(1, n_models), 3),
                "class_counts": dict(sorted(counts.items())),
                "errors": errors_under(counts, str(leaf.label)),
                "impurity": round(impurity(counts, criterion), 6),
            }
        )
    return rows


LEAF_PRIORITIES = ("errors", "impurity")


def leaf_priority_score(
    members: Sequence[Sample],
    label: str,
    *,
    priority: str = "errors",
    criterion: str = "gini",
    positive_class: str | None = None,
    fp_cost: float = 1.0,
) -> float:
    """How much a split of this leaf could gain, by ``priority``.

    * ``errors``: fit samples the leaf's label gets wrong (the original rule).
    * ``impurity``: the leaf's weighted impurity mass ``W * I_w``, the
      largest weighted impurity decrease any split of it can achieve (a split
      into pure children). Ranking by it is best-first, leaf-wise growth,
      as in LightGBM and XGBoost's ``lossguide`` policy: the next question
      goes where the hardest boundary is, not where the leaf is merely
      biggest. Negatives weigh ``fp_cost`` (false alarms count more).
    """
    if priority == "errors":
        return errors_under(Counter(s.truth for s in members), label)
    if priority == "impurity":
        from pipeline.experiment.purity import split_potential

        return split_potential([s.truth for s in members], positive_class=positive_class,
                               fp_cost=fp_cost, criterion=criterion)
    raise ValueError(f"priority must be one of {LEAF_PRIORITIES}, got {priority!r}")


def select_leaf(
    tree: DecisionTree,
    by_leaf: Mapping[str, Sequence[Sample]],
    *,
    n_models: int,
    min_leaf: int,
    max_depth: int,
    skip: Mapping[str, int] | None = None,
    priority: str = "errors",
    criterion: str = "gini",
    positive_class: str | None = None,
    fp_cost: float = 1.0,
    mistakes: Mapping[str, int] | None = None,
    min_mistakes: int = 1,
    refusals: Mapping[str, int] | None = None,
) -> str | None:
    """The leaf to try splitting next: the eligible leaf with the highest
    :func:`leaf_priority_score` (by default the most fit errors).

    ``mistakes`` replaces a leaf's errors with the number of its mistakes that
    repeat in every reading. A leaf with fewer than ``min_mistakes`` is passed over.
    ``refusals`` counts the steps that found no question for a leaf. Each one
    lowers its turn: 60 mistakes after two of them come behind 30 after none.

    Eligible leaves are impure, shallower than ``max_depth`` and hold at
    least ``2 * min_leaf`` effective images (so both children can satisfy the
    minimum). ``skip`` maps a leaf id to the sample count it had when a split
    attempt last failed; the leaf is passed over until it has gained at least
    ``min_leaf`` effective images since. Ties break on the leaf id.
    """
    skip = skip or {}
    best: tuple[float, str] | None = None
    for leaf in tree.leaves():
        members = by_leaf.get(leaf.node_id, [])
        if depth_of(leaf.node_id) >= max_depth:
            continue
        if len(members) < 2 * min_leaf * max(1, n_models):
            continue
        counts = Counter(s.truth for s in members)
        errors = (errors_under(counts, str(leaf.label)) if mistakes is None
                  else mistakes.get(leaf.node_id, 0))
        if errors < max(1, min_mistakes) or len(counts) < 2:
            continue
        if leaf.node_id in skip and len(members) - skip[leaf.node_id] < min_leaf * max(1, n_models):
            continue
        score = errors if priority == "errors" else leaf_priority_score(
            members, str(leaf.label), priority=priority, criterion=criterion,
            positive_class=positive_class, fp_cost=fp_cost,
        )
        key = (-score / (1 + (refusals or {}).get(leaf.node_id, 0)), leaf.node_id)
        if best is None or key < best:
            best = key
    return None if best is None else best[1]


def without_idle(tree: DecisionTree, kept: DecisionTree) -> DecisionTree:
    """``tree`` without the questions added to ``kept`` that decide nothing.

    A question whose branches all end in one label changes no answer, so the
    tree says the same without it, for less.
    """
    def is_new(node_id: str) -> bool:
        return node_id not in kept.nodes or kept.node(node_id).is_leaf

    new = [node.node_id for node in tree.question_nodes() if is_new(node.node_id)]
    for node_id in sorted(new, key=depth_of, reverse=True):
        yes, no = (tree.node(child_id(node_id, branch)) for branch in (YES, NO))
        if yes.is_leaf and no.is_leaf and yes.label == no.label:
            tree = tree.collapse(node_id, label=yes.label)
            tree.nodes[node_id].provenance.pop("collapsed")
    return tree


def node_report(
    tree: DecisionTree,
    samples: Sequence[Sample],
    decisions: Mapping[tuple[str, str], Decision],
    *,
    positive_class: str | None = None,
    fp_cost: float = 1.0,
    criterion: str = "gini",
) -> list[dict[str, Any]]:
    """Purity of EVERY node (questions and leaves), in node-id order.

    A node's evidence is the samples whose decision path passes through it,
    with the label the whole tree finally gave them, so an internal node's
    recall and FPR describe the subtree under it. The record is
    :func:`pipeline.experiment.purity.node_purity` plus the node's kind,
    depth, question or label, and the leaf priority under both rules.
    """
    from pipeline.experiment.purity import Evidence, node_purity

    through: dict[str, list[Evidence]] = defaultdict(list)
    for sample in samples:
        decision = decisions.get(sample.pair)
        if decision is None:
            continue
        ev = Evidence(image_id=sample.image_id, model_id=sample.model_id, truth=sample.truth,
                      decision=None if decision.label == ABSTAIN else decision.label)
        # An undecided item ends at the root it started from.
        for node_id in dict.fromkeys([*(s.node_id for s in decision.path), decision.leaf_id]):
            through[node_id].append(ev)
    rows: list[dict[str, Any]] = []
    for node_id in sorted(tree.nodes):
        node = tree.nodes[node_id]
        rec = node_purity(through.get(node_id, []), classes=tree.classes,
                          positive_class=positive_class, fp_cost=fp_cost,
                          criterion=criterion)
        rec.pop("wrong_image_ids", None)
        row: dict[str, Any] = {
            "node_id": node_id,
            "kind": node.kind,
            "depth": depth_of(node_id),
            "label": node.label if node.is_leaf else None,
            "question": node.question,
        }
        row.update(rec)
        if node.is_leaf:
            members = [s for s in samples
                       if s.pair in decisions and decisions[s.pair].leaf_id == node_id]
            row["priority_errors"] = leaf_priority_score(members, str(node.label))
            row["priority_impurity"] = round(leaf_priority_score(
                members, str(node.label), priority="impurity", criterion=criterion,
                positive_class=positive_class, fp_cost=fp_cost), 6)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Scoring one candidate split


@dataclass
class SplitEval:
    """How one candidate question splits the samples at one leaf."""

    question: str
    question_id: str
    leaf_id: str
    criterion: str
    n: int
    n_yes: int
    n_no: int
    n_unknown: int
    counts_yes: dict[str, int]
    counts_no: dict[str, int]
    impurity_before: float
    impurity_after: float
    gain: float
    errors_before: float
    errors_after: float
    yes_label: str
    no_label: str
    default_branch: str
    router_agreement: float | None
    p_value: float | None = None
    alpha: float | None = None
    valid: bool = True
    reject_reason: str | None = None
    rationale: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    # The same question at the other leaves where it corrects answers.
    also: list[SplitEval] = field(default_factory=list)

    @property
    def error_reduction(self) -> float:
        return self.errors_before - self.errors_after

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["error_reduction"] = self.error_reduction
        return out


def _split_gain(
    members: Sequence[Sample],
    branch_of: Mapping[tuple[str, str], str],
    truth_of: Mapping[str, str],
    criterion: str,
) -> float:
    counts = Counter(truth_of[s.image_id] for s in members)
    yes = Counter(truth_of[s.image_id] for s in members if branch_of[s.pair] == YES)
    no = Counter(truth_of[s.image_id] for s in members if branch_of[s.pair] == NO)
    n = len(members)
    after = (sum(yes.values()) / n) * impurity(yes, criterion) + (
        sum(no.values()) / n
    ) * impurity(no, criterion)
    return impurity(counts, criterion) - after


def permutations_for(n_permutations: int, *, alpha: float, n_candidates: int) -> int:
    """Permutations the chance test needs for ``n_candidates`` in one family.

    The add-one p-value can be no smaller than ``1 / (N + 1)``. At the old
    200 permutations and ``alpha`` 0.05 that floor sits above the Bonferroni
    level ``alpha / n`` from 11 candidates on, so no question could pass,
    and from 6 on a single matching shuffle fails it. Raise ``N`` until the
    floor is at most half the level; up to 5 candidates nothing changes.
    """
    if alpha <= 0:
        return n_permutations
    level = alpha / max(1, n_candidates)
    return max(int(n_permutations), math.ceil(2.0 / level) - 1)


def permutation_p_value(
    members: Sequence[Sample],
    branch_of: Mapping[tuple[str, str], str],
    *,
    criterion: str,
    observed_gain: float,
    n_permutations: int,
    rng: random.Random,
) -> float:
    """Chance guard: how often a label shuffle matches the observed gain.

    Labels are permuted across IMAGES (every router's sample of one image
    keeps sharing a label), so the pooled samples' dependence is respected.
    The shuffle stays within images seen by the same set of routers at this
    leaf: routers can send different mixes of images to a leaf, and a
    question whose yes rate differs by router would otherwise show a gain
    the shuffle cannot reproduce (an independent check on 2026-12-20 found
    3.2% false passes at 0.05/3 with unequal membership, against about 1%).
    Returns the add-one estimate ``(1 + #perm >= observed) / (1 + N)``.
    """
    routers_of: dict[str, set[str]] = defaultdict(set)
    truth_of: dict[str, str] = {}
    for s in members:
        routers_of[s.image_id].add(s.model_id)
        truth_of[s.image_id] = s.truth
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for image_id in sorted(routers_of):
        strata[tuple(sorted(routers_of[image_id]))].append(image_id)
    groups = [(ids, [truth_of[i] for i in ids]) for _, ids in sorted(strata.items())]
    hits = 0
    for _ in range(n_permutations):
        shuffled_truth: dict[str, str] = {}
        for ids, truths in groups:
            shuffled = truths[:]
            rng.shuffle(shuffled)
            shuffled_truth.update(zip(ids, shuffled))
        gain = _split_gain(members, branch_of, shuffled_truth, criterion)
        if gain >= observed_gain - 1e-12:
            hits += 1
    return (1 + hits) / (1 + n_permutations)


def evaluate_split(
    question: str,
    members: Sequence[Sample],
    answers: Mapping[tuple[str, str], str],
    *,
    leaf_id: str,
    classes: Sequence[str],
    leaf_label: str,
    n_models: int,
    criterion: str = "gini",
    min_leaf: int = 3,
    min_gain: float = 0.0,
    require_label_change: bool = True,
    alpha: float = 0.0,
    n_candidates: int = 1,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int | str = 0,
    rationale: str = "",
    test_members: Sequence[Sample] | None = None,
    labels: tuple[str, str] | None = None,
) -> SplitEval:
    """Score ``question`` as a split of the samples at one leaf.

    ``answers`` maps (image_id, model_id) to yes/no/unknown for this
    question. Unknown answers follow the split's default branch, which is the
    branch most known answers took. A split is ``valid`` when both children
    keep ``min_leaf`` effective images, the gain clears ``min_gain``, the
    children get different labels (unless ``require_label_change`` is off)
    and, with ``alpha > 0``, the permutation p-value clears the
    Bonferroni-corrected level ``alpha / n_candidates``.

    ``test_members``, when given, are the samples the chance test runs on
    (with the gain measured on them alone). A question carried over from an
    earlier attempt was picked as the best near miss on the samples seen
    then, so it is retested only on samples added since.

    ``labels``, when given, are what yes and no predict. They were chosen on other
    samples, so that these ones only test them. Otherwise each child predicts the
    label that most of its samples have.
    """
    text = normalize_question(question)
    qid = question_id(text)
    raw = {s.pair: normalize_answer(answers.get(s.pair)) for s in members}
    n_known_yes = sum(1 for a in raw.values() if a == YES)
    n_known_no = sum(1 for a in raw.values() if a == NO)
    n_unknown = sum(1 for a in raw.values() if a == UNKNOWN)
    default_branch = YES if n_known_yes > n_known_no else NO
    branch_of = {pair: (default_branch if a == UNKNOWN else a) for pair, a in raw.items()}

    counts = Counter(s.truth for s in members)
    counts_yes = Counter(s.truth for s in members if branch_of[s.pair] == YES)
    counts_no = Counter(s.truth for s in members if branch_of[s.pair] == NO)
    n = len(members)
    n_yes, n_no = sum(counts_yes.values()), sum(counts_no.values())
    before = impurity(counts, criterion)
    after = 0.0 if n == 0 else (n_yes / n) * impurity(counts_yes, criterion) + (
        n_no / n
    ) * impurity(counts_no, criterion)
    yes_label, no_label = labels or (
        majority_label(counts_yes, classes=classes, prefer=leaf_label),
        majority_label(counts_no, classes=classes, prefer=leaf_label))

    # Share of images (seen by 2+ routers at this leaf) with unanimous answers.
    per_image: dict[str, set[str]] = defaultdict(set)
    per_image_n: Counter[str] = Counter()
    for s in members:
        per_image[s.image_id].add(raw[s.pair])
        per_image_n[s.image_id] += 1
    multi = [i for i, c in per_image_n.items() if c >= 2]
    agreement = (
        round(sum(1 for i in multi if len(per_image[i]) == 1) / len(multi), 4) if multi else None
    )

    result = SplitEval(
        question=text,
        question_id=qid,
        leaf_id=leaf_id,
        criterion=criterion,
        n=n,
        n_yes=n_yes,
        n_no=n_no,
        n_unknown=n_unknown,
        counts_yes=dict(sorted(counts_yes.items())),
        counts_no=dict(sorted(counts_no.items())),
        impurity_before=round(before, 6),
        impurity_after=round(after, 6),
        gain=round(before - after, 6),
        errors_before=errors_under(counts, leaf_label),
        errors_after=errors_under(counts_yes, yes_label) + errors_under(counts_no, no_label),
        yes_label=yes_label,
        no_label=no_label,
        default_branch=default_branch,
        router_agreement=agreement,
        rationale=rationale,
    )

    floor = min_leaf * max(1, n_models)
    if n == 0:
        result.valid, result.reject_reason = False, "no samples at the leaf"
    elif n_unknown == n:
        result.valid, result.reject_reason = False, "no usable answers"
    elif min(n_yes, n_no) < floor:
        result.valid = False
        result.reject_reason = (
            f"a child would hold {min(n_yes, n_no) / max(1, n_models):g} effective "
            f"images (< min_leaf {min_leaf})"
        )
    elif result.gain < min_gain or result.gain <= 0:
        result.valid = False
        result.reject_reason = f"gain {result.gain:g} below min_gain {min_gain:g}"
    elif require_label_change and yes_label == no_label:
        result.valid = False
        result.reject_reason = f"both children would be labeled {yes_label!r}"
    elif alpha > 0:
        level = alpha / max(1, n_candidates)
        result.alpha = round(level, 6)
        test_set, observed = members, before - after
        if test_members is not None:
            test_set = list(test_members)
            result.extra["n_test"] = len(test_set)
            if not test_set:
                result.valid = False
                result.reject_reason = "no samples left to test it on"
                return result
            for s in test_set:
                if s.pair not in branch_of:
                    a = normalize_answer(answers.get(s.pair))
                    branch_of[s.pair] = default_branch if a == UNKNOWN else a
            observed = _split_gain(test_set, branch_of,
                                   {s.image_id: s.truth for s in test_set}, criterion)
            result.extra["test_gain"] = round(observed, 6)
        n_perm = permutations_for(n_permutations, alpha=alpha, n_candidates=n_candidates)
        if n_perm != n_permutations:
            result.extra["n_permutations"] = n_perm
        result.p_value = round(
            permutation_p_value(
                test_set, branch_of, criterion=criterion, observed_gain=observed,
                n_permutations=n_perm,
                rng=random.Random(f"{seed}:perm:{leaf_id}:{qid}"),
            ),
            6,
        )
        if result.p_value > level:
            result.valid = False
            result.reject_reason = (
                f"chance guard: p={result.p_value:g} above {level:g} "
                f"(alpha {alpha:g} / {max(1, n_candidates)} candidates)"
            )
    return result


def choose_best(evals: Sequence[SplitEval]) -> SplitEval | None:
    """Best valid split: largest gain, then error reduction, then question id."""
    valid = [e for e in evals if e.valid]
    if not valid:
        return None
    return sorted(valid, key=lambda e: (-e.gain, -e.error_reduction, e.question_id))[0]


def apply_split(
    tree: DecisionTree, chosen: SplitEval, *, version: str,
    provenance: Mapping[str, Any] | None = None,
) -> DecisionTree:
    """The candidate tree: ``chosen`` applied to its leaf, and to those of ``chosen.also``."""
    grown = tree.split_leaf(
        chosen.leaf_id,
        question=chosen.question,
        yes_label=chosen.yes_label,
        no_label=chosen.no_label,
        default_branch=chosen.default_branch,
        yes_stats={"class_counts": chosen.counts_yes, "n_samples": chosen.n_yes},
        no_stats={"class_counts": chosen.counts_no, "n_samples": chosen.n_no},
        provenance={
            "gain": chosen.gain,
            "criterion": chosen.criterion,
            "p_value": chosen.p_value,
            "router_agreement": chosen.router_agreement,
            **dict(provenance or {}),
        },
        version=version,
    )
    for other in chosen.also:
        grown = apply_split(grown, other, version=version,
                            provenance={**dict(provenance or {}), "written_for": chosen.leaf_id})
    return grown


def votes_from_decisions(
    decisions: Mapping[tuple[str, str], Decision]
) -> list[dict[str, Any]]:
    """Decisions as label-vote dicts, so the knowledge-graph loop's own
    metric and gate functions (``pipeline.experiment.panel_metrics`` /
    ``gate_comparison``) score the tree arm with identical code."""
    return [
        {
            "image_id": image_id,
            "labeler_id": model_id,
            "model_id": model_id,
            # The stored path still shows where the fallback led. A missing
            # answer on that path cannot cast a deciding vote for its leaf.
            "label": ABSTAIN if decision.n_defaulted else decision.label,
            "l2_label": decision.leaf_id,
            "n_defaulted": decision.n_defaulted,
            "depth": decision.depth,
        }
        for (image_id, model_id), decision in sorted(decisions.items())
    ]


__all__ = [
    "CRITERIA",
    "DEFAULT_PERMUTATIONS",
    "LEAF_PRIORITIES",
    "Sample",
    "SplitEval",
    "apply_split",
    "choose_best",
    "entropy",
    "errors_under",
    "evaluate_split",
    "gini",
    "group_by_leaf",
    "impurity",
    "leaf_priority_score",
    "leaf_report",
    "majority_label",
    "make_samples",
    "node_report",
    "permutation_p_value",
    "route",
    "select_leaf",
    "votes_from_decisions",
]
