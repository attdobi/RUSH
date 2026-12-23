"""Compile a tree from a pool of questions that are already answered.

The growth loop drafts a question for one leaf, asks it there and keeps it or
forgets it. Three papers of 2026 keep every question instead. ACT (arXiv
2509.26433) scores a split on all examples at a node, the correct ones too.
LLMT (EMNLP 2026) drafts a pool of rules once and picks the best one for each
node. SemTree (arXiv 2610.13999) stores every answer of the judge and compiles
the tree from the store. This module is that compile step for the tree of
:mod:`pipeline.tree.model`:

* every question of the pool is tried at every leaf where it was answered,
  so a question that was written for one branch can serve another;
* a split is scored on all training samples at its leaf, the ones the leaf
  labels correctly as much as its mistakes (the impurity of the true labels,
  :func:`pipeline.tree.growth.evaluate_split`);
* growth is best-first over the whole tree: the next split is the one that
  lowers the impurity of the whole training set most;
* the splits come out as an ordered list of gate units, so that a gate can
  test them one after the other on validation images, each at the full level,
  and stop at the first that fails (:func:`gate_in_sequence`);
* cross-validation says how many units hold on images that the compile did
  not see, before any validation image is paid for (:func:`cross_validate`).

Nothing here calls a model. Asking the pool's questions is the caller's job.
Compiling is free and can be repeated whenever the pool grows. A question's
answers can also come from a stored reading instead of a new call, for example
whether the reader scored its own answer above 0.8.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from pipeline.experiment.verdict import flip_p
from pipeline.scoring._common import ABSTAIN
from pipeline.tree import growth
from pipeline.tree.growth import Sample, SplitEval
from pipeline.tree.model import (
    UNKNOWN,
    Decision,
    DecisionTree,
    child_id,
    depth_of,
    normalize_answer,
    normalize_question,
    parent_id,
    question_id,
)

SCHEMA = "rush-pool-compile/1"
Pair = tuple[str, str]
Answers = Mapping[Pair, Mapping[str, Any]]


def pool_questions(questions: Iterable[str] | Mapping[str, str]) -> dict[str, str]:
    """``{question id: text}`` for a pool given as texts, without repeats."""
    texts = questions.values() if isinstance(questions, Mapping) else questions
    out: dict[str, str] = {}
    for raw in texts:
        text = normalize_question(raw)
        if text:
            out.setdefault(question_id(text), text)
    return out


def decide_all(tree: DecisionTree, samples: Sequence[Sample], answers: Answers
               ) -> dict[Pair, Decision | None]:
    """Each sample's decision from its own reader's answers.

    ``None`` is a sample that the tree cannot place. A first question with a
    choice of labels has no fallback, so without that answer no leaf is reached.
    """
    out: dict[Pair, Decision | None] = {}
    for sample in samples:
        try:
            out[sample.pair] = tree.decide(answers.get(sample.pair) or {})
        except ValueError:
            out[sample.pair] = None
    return out


def label_of(decision: Decision | None) -> str:
    """The label a decision counts as, the way the gate counts it
    (:func:`pipeline.tree.growth.votes_from_decisions`): no label when the
    tree could not place the sample or had to guess a branch."""
    return ABSTAIN if decision is None or decision.n_defaulted else decision.label


def right(tree: DecisionTree, samples: Sequence[Sample], answers: Answers) -> dict[Pair, bool]:
    decisions = decide_all(tree, samples, answers)
    return {s.pair: label_of(decisions[s.pair]) == s.truth for s in samples}


def wrong(tree: DecisionTree, samples: Sequence[Sample], answers: Answers) -> int:
    """How many samples the tree labels wrongly or not at all."""
    return sum(1 for ok in right(tree, samples, answers).values() if not ok)


@dataclass(frozen=True)
class PoolStep:
    """One split, in the order in which the compile took it."""

    index: int
    split: SplitEval          # scored on every training sample at its leaf
    drop: float               # how much it lowers the impurity of the whole training set
    share: float              # the leaf's share of all training samples
    changes_labels: bool      # False: both branches end in one label, it prepares a later split
    unit: int | None = None   # its gate unit. None: nothing below it ever changed a label

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "unit": self.unit, "drop": self.drop, "share": self.share,
                "changes_labels": self.changes_labels, **self.split.to_dict()}


@dataclass
class Compiled:
    """The result of :func:`compile_pool`.

    ``units`` lists the steps of each gate unit, in the order in which a gate
    should test them. A unit is one split that changes labels, together with
    the splits above it that changed none and that no earlier unit holds.
    Alone, such a split changes no answer, so no test could see it.
    """

    start: DecisionTree
    steps: list[PoolStep]
    units: list[list[int]]
    n_samples: int
    unplaced: int
    options: dict[str, Any] = field(default_factory=dict)

    def _with(self, indexes: Iterable[int], version: str | None) -> DecisionTree:
        tree = self.start
        for index in sorted(indexes):
            step = self.steps[index]
            tree = growth.apply_split(tree, step.split, version=tree.version, provenance={
                "source": "pool", "pool_step": step.index, "pool_unit": step.unit,
                "drop": step.drop})
        if version is not None and version != tree.version:
            tree = tree.copy()
            tree.version = version
        return tree

    def tree_after(self, n_units: int | None = None, *, version: str | None = None) -> DecisionTree:
        """The start tree with the first ``n_units`` units (default: all)."""
        if n_units is not None and not 0 <= n_units <= len(self.units):
            raise ValueError(f"n_units must be between 0 and {len(self.units)}, got {n_units}")
        return self._with((i for unit in self.units[:n_units] for i in unit), version)

    @property
    def tree(self) -> DecisionTree:
        return self.tree_after()

    def grown(self, n_steps: int | None = None, *, version: str | None = None) -> DecisionTree:
        """The start tree with the first ``n_steps`` steps, also those that move
        no label. Their leaves say how sure the labels are, which is what a
        caller needs who sends the unsure ones elsewhere."""
        if n_steps is not None and not 0 <= n_steps <= len(self.steps):
            raise ValueError(f"n_steps must be between 0 and {len(self.steps)}, got {n_steps}")
        return self._with(range(len(self.steps) if n_steps is None else n_steps), version)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "options": dict(self.options), "n_samples": self.n_samples,
                "unplaced": self.unplaced, "start": self.start.fingerprint(),
                "tree": self.tree.fingerprint(), "units": [list(unit) for unit in self.units],
                "steps": [step.to_dict() for step in self.steps]}


def _best_at(tree: DecisionTree, leaf_id: str, members: Sequence[Sample],
             texts: Mapping[str, str], known: Mapping[str, Mapping[Pair, str]], *,
             n_models: int, criterion: str, max_depth: int, min_leaf: int,
             min_coverage: float) -> SplitEval | None:
    """The pool's best split of one leaf, or ``None`` if nothing may split it."""
    if depth_of(leaf_id) >= max_depth or len(members) < 2 * min_leaf * max(1, n_models):
        return None
    if len({s.truth for s in members}) < 2:
        return None
    asked = {str(node.question_id) for node, _ in tree.path_to(leaf_id)}
    label = str(tree.node(leaf_id).label)
    need = min_coverage * len(members)
    evals = []
    for qid, text in texts.items():
        got = known[qid]
        if qid in asked or sum(1 for s in members if s.pair in got) < need:
            continue
        evals.append(growth.evaluate_split(
            text, members, got, leaf_id=leaf_id, classes=tree.classes, leaf_label=label,
            n_models=n_models, criterion=criterion, min_leaf=min_leaf,
            require_label_change=False))
    return growth.choose_best(evals)


def compile_pool(
    start: DecisionTree,
    samples: Sequence[Sample],
    answers: Answers,
    questions: Iterable[str] | Mapping[str, str],
    *,
    n_models: int = 1,
    criterion: str = "gini",
    max_depth: int = 6,
    min_leaf: int = 20,
    min_drop: float = 0.0,
    max_splits: int | None = None,
    min_coverage: float = 1.0,
) -> Compiled:
    """Grow ``start`` from the pool's stored answers, best split first.

    ``samples`` are the training samples, one for each image and reader.
    ``answers`` holds each sample's answers by question id, the first answer of
    a tree with a choice at its root included. A question is tried at a leaf
    only if at least ``min_coverage`` of the leaf's samples have an answer to
    it. With less than 1.0 the others take the split's default branch, and they
    have to be asked before the tree is used.

    Each branch of a split keeps ``min_leaf`` images for each reader. A split
    must lower the impurity of the whole training set by ``min_drop``: the
    leaf's share of all samples times the drop inside the leaf. Ties go to the
    split that corrects more labels, then to the leaf id and the question id,
    so the same answers always give the same tree.
    """
    if criterion not in growth.CRITERIA:
        raise ValueError(f"criterion must be one of {growth.CRITERIA}, got {criterion!r}")
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError(f"min_coverage must be above 0 and at most 1, got {min_coverage}")
    texts = pool_questions(questions)
    known: dict[str, dict[Pair, str]] = {qid: {} for qid in texts}
    for sample in samples:
        row = answers.get(sample.pair) or {}
        for qid in texts.keys() & row.keys():
            known[qid][sample.pair] = normalize_answer(row[qid])

    members: dict[str, list[Sample]] = {}
    for sample, decision in zip(samples, decide_all(start, samples, answers).values(), strict=True):
        if decision is not None:
            members.setdefault(decision.leaf_id, []).append(sample)
    total = sum(map(len, members.values()))

    tree, steps, best = start, [], {}
    while total and (max_splits is None or len(steps) < max_splits):
        for leaf in tree.leaves():
            if leaf.node_id not in best:
                best[leaf.node_id] = _best_at(
                    tree, leaf.node_id, members.get(leaf.node_id, ()), texts, known,
                    n_models=n_models, criterion=criterion, max_depth=max_depth,
                    min_leaf=min_leaf, min_coverage=min_coverage)
        ranked = sorted(
            ((round(len(members[c.leaf_id]) / total * c.gain, 9), c)
             for c in best.values() if c is not None),
            key=lambda item: (-item[0], -item[1].error_reduction, item[1].leaf_id,
                              item[1].question_id))
        if not ranked or ranked[0][0] < min_drop:
            break
        drop, chosen = ranked[0]
        tree = growth.apply_split(tree, chosen, version=tree.version)
        got = known[chosen.question_id]
        at_leaf = members.pop(chosen.leaf_id)
        for sample in at_leaf:
            answer = got.get(sample.pair, UNKNOWN)
            branch = chosen.default_branch if answer == UNKNOWN else answer
            members.setdefault(child_id(chosen.leaf_id, branch), []).append(sample)
        del best[chosen.leaf_id]
        steps.append(PoolStep(index=len(steps), split=chosen, drop=round(drop, 6),
                              share=round(len(at_leaf) / total, 6),
                              changes_labels=chosen.yes_label != chosen.no_label))

    units: list[list[int]] = []
    step_at = {step.split.leaf_id: step.index for step in steps}
    unit_of: dict[int, int] = {}
    for step in steps:
        if not step.changes_labels:
            continue
        chain, node = [step.index], parent_id(step.split.leaf_id)
        while node is not None and node in step_at and step_at[node] not in unit_of:
            chain.append(step_at[node])
            node = parent_id(node)
        for index in chain:
            unit_of[index] = len(units)
        units.append(sorted(chain))
    steps = [PoolStep(index=s.index, split=s.split, drop=s.drop, share=s.share,
                      changes_labels=s.changes_labels, unit=unit_of.get(s.index)) for s in steps]
    return Compiled(
        start=start, steps=steps, units=units, n_samples=total, unplaced=len(samples) - total,
        options={"n_models": n_models, "criterion": criterion, "max_depth": max_depth,
                 "min_leaf": min_leaf, "min_drop": min_drop, "max_splits": max_splits,
                 "min_coverage": min_coverage, "pool": len(texts)})


def _by_image(samples: Sequence[Sample]) -> dict[str, list[Sample]]:
    out: dict[str, list[Sample]] = {}
    for sample in samples:
        out.setdefault(sample.image_id, []).append(sample)
    return out


def draws_of(image_ids: Iterable[str], requests: Sequence[Sequence[str]] | None
             ) -> list[list[str]]:
    """The images by the request they shared. An image in no request stands alone."""
    ids = set(image_ids)
    grouped = [[i for i in group if i in ids] for group in requests or ()]
    seen = {i for group in grouped for i in group}
    return [group for group in grouped if group] + [[i] for i in sorted(ids - seen)]


def gate_in_sequence(
    compiled: Compiled,
    samples: Sequence[Sample],
    readings: Answers | Sequence[Answers],
    *,
    requests: Sequence[Sequence[str]] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Test the units in their order on images the compile did not see.

    Unit ``k`` is compared with the tree of the units before it. An image
    scores its right answers with the unit minus those without it, summed over
    its readers and over ``readings`` (one set of answers, or several readings
    of the same images). Judges lean the same way on the images of one request,
    so each of ``requests`` counts as one draw, as in
    :func:`pipeline.experiment.summed_comparison`.

    The order was fixed on training images, so each unit is tested at the full
    ``alpha`` and the first that fails ends the test: the chance of keeping any
    unit that does not help stays at ``alpha``, however many units there are.
    ``kept`` is the number of units that passed.
    """
    several = [readings] if isinstance(readings, Mapping) else list(readings)
    images = _by_image(samples)
    draws = draws_of(images, requests)
    tests: list[dict[str, Any]] = []
    before = [right(compiled.start, samples, answers) for answers in several]
    for k in range(1, len(compiled.units) + 1):
        tree = compiled.tree_after(k)
        after = [right(tree, samples, answers) for answers in several]
        gains = {image_id: sum(int(now[s.pair]) - int(was[s.pair])
                               for was, now in zip(before, after) for s in members)
                 for image_id, members in images.items()}
        sums = [sum(gains[i] for i in group) for group in draws]
        p = flip_p(sums) / 2 if sum(sums) > 0 else 1.0
        tests.append({
            "unit": k, "steps": list(compiled.units[k - 1]),
            "better": sum(1 for g in gains.values() if g > 0),
            "worse": sum(1 for g in gains.values() if g < 0),
            "gain": sum(gains.values()), "draws": sum(1 for n in sums if n),
            "p": round(p, 6), "passes": p <= alpha})
        if p > alpha:
            break
        before = after
    kept = sum(1 for test in tests if test["passes"])
    return {"alpha": alpha, "readings": len(several), "units": len(compiled.units),
            "kept": kept, "tests": tests}


def cross_validate(
    start: DecisionTree,
    samples: Sequence[Sample],
    answers: Answers,
    questions: Iterable[str] | Mapping[str, str],
    *,
    requests: Sequence[Sequence[str]] | None = None,
    folds: int = 5,
    seed: int | str = 0,
    test_answers: Answers | None = None,
    **options: Any,
) -> dict[str, Any]:
    """How many units hold on training images that the compile did not see.

    The images are dealt into ``folds`` parts, images of one request together.
    Each part in turn is left out, the pool is compiled on the others with
    ``options`` (those of :func:`compile_pool`), and the part left out is
    labelled by the tree of the first ``u`` units, for every ``u``. With
    ``test_answers`` it is labelled from that second reading of the same
    images, so that answers which change from one reading to the next count too.

    ``wrong_by_units[u]`` adds up the wrong labels of all parts. ``best_units``
    is the smallest ``u`` with the fewest. A compile on all samples that keeps
    that many units (:meth:`Compiled.tree_after`) is what goes to the gate.
    """
    if folds < 2:
        raise ValueError("cross-validation needs at least two folds")
    images = _by_image(samples)
    draws = sorted(draws_of(images, requests))
    random.Random(f"{seed}:folds").shuffle(draws)
    parts = [{i for group in draws[k::folds] for i in group} for k in range(folds)]
    curves: list[list[int]] = []
    for held in parts:
        compiled = compile_pool(start, [s for s in samples if s.image_id not in held], answers,
                                questions, **options)
        test = [s for s in samples if s.image_id in held]
        curves.append([wrong(compiled.tree_after(u), test, test_answers or answers)
                       for u in range(len(compiled.units) + 1)])
    longest = max(map(len, curves))
    totals = [sum(curve[min(u, len(curve) - 1)] for curve in curves) for u in range(longest)]
    return {"folds": folds, "n_samples": len(samples), "wrong_by_units": totals,
            "best_units": totals.index(min(totals)), "units_by_fold": [len(c) - 1 for c in curves],
            "wrong_by_fold": curves}


__all__ = [
    "Compiled",
    "PoolStep",
    "SCHEMA",
    "compile_pool",
    "cross_validate",
    "decide_all",
    "draws_of",
    "gate_in_sequence",
    "label_of",
    "pool_questions",
    "right",
    "wrong",
]
