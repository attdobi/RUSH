"""Gradient-boosted question trees: XGBoost-style growth with yes/no questions.

Why (2026-12-20). The single tree lost to the knowledge graph on the 200
benchmark images (158 against 173 at four questions; 152 at six, with false
alarms up from 3% to 36%). The limit is not depth: with 100 training images
each leaf sees few of them, and one wrong yes/no from a router sends an image
down the wrong branch for good. Attila: "At difficult boundaries new splits
should be created. Like a gini index or entropy ... think xgb gb decision
trees".

A boosted model fixes both. Every round is a small tree (a stump or depth 2)
fitted to ALL training images, so no question is chosen on a handful of
leaf images; and an image's score is a SUM of the rounds' leaf weights, so
one wrong answer moves the score by one round's weight instead of sending
the image down the wrong subtree.

The model, for a binary task with a positive class::

    F(x) = base + sum over rounds m of  w_m(leaf_m(x))      (margin, log-odds)
    P(positive | x) = sigmoid(F(x)),   label = positive  iff  F(x) > threshold

Growing round m (one cycle), with the logistic loss and per-sample weights
``c_i`` (``fp_cost`` for negatives, 1 for positives)::

    p_i = sigmoid(F_{m-1}(x_i))
    g_i = c_i (p_i - y_i)            gradient: the hard items have large |g|
    h_i = c_i p_i (1 - p_i)          hessian

    the drafter sees the images with the largest |g| (the difficult boundary)
    and proposes yes/no questions; routers answer them on every training image

    gain(q) = 1/2 [ G_yes^2/(H_yes+lambda) + G_no^2/(H_no+lambda)
                    - G^2/(H+lambda) ] - gamma
    w_leaf  = - eta * G_leaf / (H_leaf + lambda)

This is XGBoost's exact greedy split finding (Chen and Guestrin 2016), with
the candidate questions as the features. A depth-2 round picks the best
second question inside each branch from the same candidates, at no extra
router call (their answers on every training image are already paid for).

Guards before a question can enter: each child keeps ``min_child_weight``
of hessian and ``min_leaf`` effective images; a seeded permutation test
(residuals shuffled across images within the same router set) with a
Bonferroni correction over the candidates. Then the candidate model faces
the same recall/FPR gate on the validation (gate) images as a tree split or
a graph edit; nothing here changes the gate.

Samples are pooled per (image, router) as in :mod:`pipeline.tree.growth`:
each router's answers give that router its own score, and a question the
routers answer differently scores worse.

Pure functions and a serializable model; no model calls here. The loop that
calls routers and the drafter is :class:`pipeline.tree.boost_crank.BoostCrank`.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from pipeline.tree.model import (
    NO,
    UNKNOWN,
    YES,
    DecisionTree,
    PathStep,
    normalize_answer,
    normalize_question,
    question_id,
)

BOOST_SCHEMA = "rush-boosted-trees/1"


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _negative_class(classes: Sequence[str], positive_class: str) -> str:
    others = [c for c in classes if c != positive_class]
    if len(classes) != 2 or len(others) != 1:
        raise ValueError(
            "boosted question trees need a binary task with a positive class "
            f"(got classes {list(classes)!r}, positive {positive_class!r})"
        )
    return others[0]


# ---------------------------------------------------------------------------
# The model


@dataclass
class BoostRound:
    """One round: a small tree and the margin each of its leaves adds."""

    tree: DecisionTree
    weights: dict[str, float]
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"tree": self.tree.to_dict(),
                "weights": {k: round(v, 6) for k, v in sorted(self.weights.items())},
                "meta": self.meta}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BoostRound":
        return cls(tree=DecisionTree.from_dict(payload["tree"]),
                   weights={str(k): float(v) for k, v in payload["weights"].items()},
                   meta=dict(payload.get("meta") or {}))


@dataclass(frozen=True)
class BoostDecision:
    """A boosted decision, shaped like :class:`pipeline.tree.model.Decision`
    where the vote helpers need it (``label``, ``leaf_id``, ``path``)."""

    label: str
    margin: float
    probability: float
    leaf_id: str
    path: tuple[PathStep, ...]
    contributions: tuple[tuple[int, str, float], ...]  # (round, leaf, weight)

    @property
    def n_defaulted(self) -> int:
        return sum(1 for step in self.path if step.defaulted)

    @property
    def depth(self) -> int:
        return len(self.path)


class BoostedTrees:
    """A sum of small question trees over a binary label vocabulary."""

    def __init__(
        self,
        *,
        area: str,
        classes: Sequence[str],
        positive_class: str,
        base_score: float = 0.0,
        threshold: float = 0.0,
        rounds: Sequence[BoostRound] = (),
        version: str = "b0",
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.area = area
        self.classes = tuple(str(c) for c in classes)
        self.positive_class = str(positive_class)
        self.negative_class = _negative_class(self.classes, self.positive_class)
        self.base_score = float(base_score)
        self.threshold = float(threshold)
        self.rounds = list(rounds)
        self.version = version
        self.meta = dict(meta or {})

    # -- construction -------------------------------------------------------

    @classmethod
    def from_seed_tree(
        cls, tree: DecisionTree, *, positive_class: str, weight: float = 1.0,
        version: str = "b0",
    ) -> "BoostedTrees":
        """Round 0 from a seed tree: each leaf adds +``weight`` when it is
        labeled positive and -``weight`` otherwise, so the starting model
        decides exactly as the seed tree does. A one-leaf seed gives an
        empty model whose base score carries the leaf's sign."""
        model = cls(area=tree.area, classes=tree.classes, positive_class=positive_class,
                    version=version, meta={"init": "seed_tree", "seed_tree": tree.version,
                                           "seed_weight": weight})
        if not tree.question_nodes():
            label = tree.node("r").label
            model.base_score = weight if label == positive_class else -weight
            return model
        weights = {leaf.node_id: (weight if leaf.label == positive_class else -weight)
                   for leaf in tree.leaves()}
        model.rounds.append(BoostRound(tree=tree.copy(), weights=weights,
                                       meta={"kind": "seed", "seed_tree": tree.version}))
        return model

    def with_round(self, rnd: BoostRound, *, version: str) -> "BoostedTrees":
        return BoostedTrees(area=self.area, classes=self.classes,
                            positive_class=self.positive_class, base_score=self.base_score,
                            threshold=self.threshold, rounds=[*self.rounds, rnd],
                            version=version, meta=self.meta)

    def prefix(self, n_rounds: int, *, version: str | None = None) -> "BoostedTrees":
        """The model made of its first ``n_rounds`` rounds (an earlier version)."""
        return BoostedTrees(area=self.area, classes=self.classes,
                            positive_class=self.positive_class, base_score=self.base_score,
                            threshold=self.threshold, rounds=self.rounds[:n_rounds],
                            version=version or self.version, meta=self.meta)

    # -- deciding (pure) ----------------------------------------------------

    def questions(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for rnd in self.rounds:
            out.update(rnd.tree.questions())
        return out

    @property
    def n_questions(self) -> int:
        return len(self.questions())

    @property
    def n_rounds(self) -> int:
        return len(self.rounds)

    def decide(self, answers: Mapping[str, Any]) -> BoostDecision:
        """Score an item from its answers (question_id -> yes/no/unknown).

        A missing or unknown answer follows the node's default branch, as in
        a single tree, so a failed call never leaves a decision ambiguous.
        """
        margin = self.base_score
        path: list[PathStep] = []
        contributions: list[tuple[int, str, float]] = []
        leaves: list[str] = []
        for i, rnd in enumerate(self.rounds):
            decision = rnd.tree.decide(answers)
            w = float(rnd.weights.get(decision.leaf_id, 0.0))
            margin += w
            path.extend(decision.path)
            contributions.append((i, decision.leaf_id, round(w, 6)))
            leaves.append(f"{i}:{decision.leaf_id}")
        label = self.positive_class if margin > self.threshold else self.negative_class
        return BoostDecision(label=label, margin=round(margin, 6),
                             probability=round(sigmoid(margin), 6),
                             leaf_id="|".join(leaves) or "base", path=tuple(path),
                             contributions=tuple(contributions))

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": BOOST_SCHEMA,
            "area": self.area,
            "classes": list(self.classes),
            "positive_class": self.positive_class,
            "base_score": round(self.base_score, 6),
            "threshold": self.threshold,
            "version": self.version,
            "meta": self.meta,
            "n_rounds": self.n_rounds,
            "n_questions": self.n_questions,
            "fingerprint": self.fingerprint(),
            "rounds": [r.to_dict() for r in self.rounds],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BoostedTrees":
        return cls(area=payload["area"], classes=payload["classes"],
                   positive_class=payload["positive_class"],
                   base_score=float(payload.get("base_score") or 0.0),
                   threshold=float(payload.get("threshold") or 0.0),
                   rounds=[BoostRound.from_dict(r) for r in payload.get("rounds") or []],
                   version=str(payload.get("version") or "b0"),
                   meta=payload.get("meta") or {})

    def fingerprint(self) -> str:
        body = json.dumps({
            "base": round(self.base_score, 6), "threshold": self.threshold,
            "rounds": [{"tree": r.tree.structure(),
                        "weights": {k: round(v, 6) for k, v in sorted(r.weights.items())}}
                       for r in self.rounds],
        }, sort_keys=True)
        return hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str) -> "BoostedTrees":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def render_markdown(self) -> str:
        """The model as a points scorecard a person can audit by hand."""
        lines = [
            f"# {self.area} boosted question trees {self.version}",
            "",
            f"Start at {self.base_score:+.3f}. For each rule, follow the answers "
            "to one line and add its points. Decide "
            f"`{self.positive_class}` when the total is above {self.threshold:g}, "
            f"otherwise `{self.negative_class}`. A question nobody could answer "
            "follows its default branch.",
            "",
        ]
        for i, rnd in enumerate(self.rounds):
            kind = rnd.meta.get("kind", "round")
            lines.append(f"## Rule {i + 1} ({kind})")
            lines.append("")
            for leaf in rnd.tree.leaves():
                cond = " and ".join(
                    f"\"{node.question}\" is {branch}"
                    for node, branch in rnd.tree.path_to(leaf.node_id)
                ) or "always"
                lines.append(f"- If {cond}: {rnd.weights.get(leaf.node_id, 0.0):+.3f}")
            lines.append("")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Gradients


Pair = tuple[str, str]  # (image_id, model_id)


def gradients(
    margins: Mapping[Pair, float],
    truth: Mapping[str, str],
    *,
    positive_class: str,
    fp_cost: float = 1.0,
) -> dict[Pair, tuple[float, float]]:
    """(g, h) of the weighted logistic loss for every (image, router) pair."""
    out: dict[Pair, tuple[float, float]] = {}
    for pair, f in margins.items():
        image_id = pair[0]
        y = 1.0 if truth[image_id] == positive_class else 0.0
        c = 1.0 if y == 1.0 else float(fp_cost)
        p = sigmoid(float(f))
        out[pair] = (c * (p - y), c * p * (1.0 - p))
    return out


def log_loss(margins: Mapping[Pair, float], truth: Mapping[str, str], *,
             positive_class: str, fp_cost: float = 1.0) -> float | None:
    if not margins:
        return None
    total = weight = 0.0
    for (image_id, _), f in margins.items():
        y = truth[image_id] == positive_class
        c = 1.0 if y else float(fp_cost)
        p = min(1 - 1e-9, max(1e-9, sigmoid(float(f))))
        total += -c * math.log(p if y else 1.0 - p)
        weight += c
    return round(total / weight, 6)


def hard_items(
    grads: Mapping[Pair, tuple[float, float]], truth: Mapping[str, str],
    margins: Mapping[Pair, float], *, n: int,
) -> list[dict[str, Any]]:
    """Images by mean |g| across routers, largest first: the hard boundary."""
    per_image: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (image_id, _), (g, _h) in grads.items():
        per_image[image_id].append((g, margins[(image_id, _)]))
    rows = []
    for image_id, vals in per_image.items():
        mean_abs = sum(abs(g) for g, _ in vals) / len(vals)
        mean_p = sum(sigmoid(f) for _, f in vals) / len(vals)
        rows.append({"image_id": image_id, "truth": truth[image_id],
                     "mean_abs_g": round(mean_abs, 6), "mean_p_positive": round(mean_p, 6)})
    rows.sort(key=lambda r: (-r["mean_abs_g"], r["image_id"]))
    return rows[:n] if n >= 0 else rows


def easy_items(
    grads: Mapping[Pair, tuple[float, float]], truth: Mapping[str, str],
    margins: Mapping[Pair, float], *, n: int, seed: int | str,
    exclude: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """A seeded sample of the confidently right images (mean |g| < 0.5): the
    successes a new rule must not move."""
    rows = [r for r in hard_items(grads, truth, margins, n=-1)
            if r["mean_abs_g"] < 0.5 and r["image_id"] not in set(exclude)]
    if len(rows) <= n:
        return sorted(rows, key=lambda r: r["image_id"])
    rng = random.Random(f"{seed}:easy")
    return sorted(rng.sample(rows, n), key=lambda r: r["image_id"])


def contrast_items(
    grads: Mapping[Pair, tuple[float, float]], truth: Mapping[str, str],
    margins: Mapping[Pair, float], hard: Sequence[Mapping[str, Any]], *, n: int,
) -> list[dict[str, Any]]:
    """Contrast partners for the hardest images: for each of the first ``n``
    hard images, the image of another class (not hard, not used yet) whose
    current P(positive) is closest, i.e. one the rules treat the same way.
    Each row carries ``pair`` (1-based) and ``partner_of``."""
    rows = hard_items(grads, truth, margins, n=-1)
    hard_ids = {str(h.get("image_id")) for h in hard}
    pool = [r for r in rows if r["image_id"] not in hard_ids]
    used: set[str] = set()
    out: list[dict[str, Any]] = []
    for idx, h in enumerate(hard[: max(0, n)], start=1):
        options = [r for r in pool if r["truth"] != h.get("truth") and r["image_id"] not in used]
        if not options:
            continue
        p = float(h.get("mean_p_positive") or 0.5)
        best = min(options, key=lambda r: (abs(r["mean_p_positive"] - p), r["image_id"]))
        used.add(best["image_id"])
        out.append({**best, "pair": idx, "partner_of": h.get("image_id")})
    return out


# ---------------------------------------------------------------------------
# Scoring one candidate question


def newton_gain(g_l: float, h_l: float, g_r: float, h_r: float, *,
                reg_lambda: float, gamma: float = 0.0) -> float:
    """XGBoost's split gain: loss reduction of splitting one leaf in two."""
    def score(g: float, h: float) -> float:
        return g * g / (h + reg_lambda)
    return 0.5 * (score(g_l, h_l) + score(g_r, h_r) - score(g_l + g_r, h_l + h_r)) - gamma


def leaf_weight(g: float, h: float, *, reg_lambda: float, learning_rate: float = 1.0) -> float:
    return -learning_rate * g / (h + reg_lambda)


@dataclass
class QuestionEval:
    """How one candidate question splits a set of (image, router) samples."""

    question: str
    question_id: str
    node_id: str
    n: int
    n_yes: int
    n_no: int
    n_unknown: int
    default_branch: str
    G: float
    H: float
    G_yes: float
    H_yes: float
    G_no: float
    H_no: float
    gain: float
    w_yes: float
    w_no: float
    router_agreement: float | None
    p_value: float | None = None
    alpha: float | None = None
    valid: bool = True
    reject_reason: str | None = None
    rationale: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    # Class counts of the samples on each branch (when truth is given).
    counts_yes: dict[str, int] = field(default_factory=dict)
    counts_no: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key in ("G", "H", "G_yes", "H_yes", "G_no", "H_no", "gain", "w_yes", "w_no"):
            out[key] = round(float(out[key]), 6)
        return out


def _branches(pairs: Sequence[Pair], answers: Mapping[Pair, Any]
              ) -> tuple[dict[Pair, str], dict[Pair, str], str]:
    raw = {pair: normalize_answer(answers.get(pair)) for pair in pairs}
    n_yes = sum(1 for a in raw.values() if a == YES)
    n_no = sum(1 for a in raw.values() if a == NO)
    default = YES if n_yes > n_no else NO
    return raw, {pair: (default if a == UNKNOWN else a) for pair, a in raw.items()}, default


def _sums(pairs: Sequence[Pair], branch: Mapping[Pair, str],
          grads: Mapping[Pair, tuple[float, float]]) -> tuple[float, float, float, float]:
    gy = hy = gn = hn = 0.0
    for pair in pairs:
        g, h = grads[pair]
        if branch[pair] == YES:
            gy, hy = gy + g, hy + h
        else:
            gn, hn = gn + g, hn + h
    return gy, hy, gn, hn


def permutation_p_value(
    pairs: Sequence[Pair], branch: Mapping[Pair, str],
    grads: Mapping[Pair, tuple[float, float]], *, reg_lambda: float,
    observed_gain: float, n_permutations: int, rng: random.Random,
) -> float:
    """Chance guard for a boosting split.

    Under the null the question carries no information about the residuals,
    so the images' (g, h) are shuffled across images (each router's sample
    of an image moves together) within images seen by the same router set,
    and the split's gain is recomputed. Returns the add-one estimate.
    """
    routers_of: dict[str, list[str]] = defaultdict(list)
    for image_id, model_id in pairs:
        routers_of[image_id].append(model_id)
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for image_id in sorted(routers_of):
        strata[tuple(sorted(routers_of[image_id]))].append(image_id)
    hits = 0
    for _ in range(n_permutations):
        mapping: dict[str, str] = {}
        for _, ids in sorted(strata.items()):
            shuffled = ids[:]
            rng.shuffle(shuffled)
            mapping.update(zip(ids, shuffled))
        gy = hy = gn = hn = 0.0
        for image_id, model_id in pairs:
            g, h = grads[(mapping[image_id], model_id)]
            if branch[(image_id, model_id)] == YES:
                gy, hy = gy + g, hy + h
            else:
                gn, hn = gn + g, hn + h
        if newton_gain(gy, hy, gn, hn, reg_lambda=reg_lambda) >= observed_gain - 1e-12:
            hits += 1
    return (1 + hits) / (1 + n_permutations)


def evaluate_question(
    question: str,
    pairs: Sequence[Pair],
    answers: Mapping[Pair, Any],
    grads: Mapping[Pair, tuple[float, float]],
    *,
    node_id: str = "r",
    n_models: int,
    reg_lambda: float = 1.0,
    gamma: float = 0.0,
    learning_rate: float = 0.5,
    min_child_weight: float = 1.0,
    min_leaf: int = 3,
    alpha: float = 0.0,
    n_candidates: int = 1,
    n_permutations: int = 200,
    seed: int | str = 0,
    rationale: str = "",
    truth: Mapping[str, str] | None = None,
    screen_min_yes: int = 0,
    screen_min_agreement: float = 0.0,
) -> QuestionEval:
    """Score ``question`` as a split of ``pairs`` by Newton gain.

    ``truth`` (optional) records the class counts on each branch. The screen
    (``screen_min_yes`` yes samples, judges agreeing on ``screen_min_agreement``
    of images; 0 = off) runs before the chance test, see
    :func:`pipeline.tree.drafter_quality.screen`.

    Valid when both children keep ``min_child_weight`` of hessian and
    ``min_leaf`` effective images, the gain (after ``gamma``) is positive,
    and, with ``alpha > 0``, the permutation p-value clears
    ``alpha / n_candidates``.
    """
    text = normalize_question(question)
    qid = question_id(text)
    raw, branch, default = _branches(pairs, answers)
    gy, hy, gn, hn = _sums(pairs, branch, grads)
    n_yes = sum(1 for p in pairs if branch[p] == YES)
    n_no = len(pairs) - n_yes
    n_unknown = sum(1 for a in raw.values() if a == UNKNOWN)
    gain = newton_gain(gy, hy, gn, hn, reg_lambda=reg_lambda, gamma=gamma) if pairs else 0.0

    per_image: dict[str, set[str]] = defaultdict(set)
    per_image_n: dict[str, int] = defaultdict(int)
    for pair in pairs:
        per_image[pair[0]].add(raw[pair])
        per_image_n[pair[0]] += 1
    multi = [i for i, c in per_image_n.items() if c >= 2]
    agreement = (round(sum(1 for i in multi if len(per_image[i]) == 1) / len(multi), 4)
                 if multi else None)

    ev = QuestionEval(
        question=text, question_id=qid, node_id=node_id, n=len(pairs), n_yes=n_yes,
        n_no=n_no, n_unknown=n_unknown, default_branch=default,
        G=gy + gn, H=hy + hn, G_yes=gy, H_yes=hy, G_no=gn, H_no=hn, gain=gain,
        w_yes=leaf_weight(gy, hy, reg_lambda=reg_lambda, learning_rate=learning_rate),
        w_no=leaf_weight(gn, hn, reg_lambda=reg_lambda, learning_rate=learning_rate),
        router_agreement=agreement, rationale=rationale,
    )
    if truth is not None:
        for pair in pairs:
            side = ev.counts_yes if branch[pair] == YES else ev.counts_no
            label = str(truth.get(pair[0]))
            side[label] = side.get(label, 0) + 1
    floor = min_leaf * max(1, n_models)
    if not pairs:
        ev.valid, ev.reject_reason = False, "no samples"
    elif n_unknown == len(pairs):
        ev.valid, ev.reject_reason = False, "no usable answers"
    elif min(n_yes, n_no) < floor:
        ev.valid = False
        ev.reject_reason = (f"a child would hold {min(n_yes, n_no) / max(1, n_models):g} "
                            f"effective images (< min_leaf {min_leaf})")
    elif min(hy, hn) < min_child_weight:
        ev.valid = False
        ev.reject_reason = (f"a child would hold hessian {min(hy, hn):.3g} "
                            f"(< min_child_weight {min_child_weight:g})")
    elif gain <= 0:
        ev.valid = False
        ev.reject_reason = f"gain {gain:.4g} not above gamma {gamma:g}"
    elif (screen_min_yes > 0 or screen_min_agreement > 0) and _screen_reason(
            ev, screen_min_yes, screen_min_agreement):
        ev.valid = False
        ev.reject_reason = _screen_reason(ev, screen_min_yes, screen_min_agreement)
    elif alpha > 0:
        level = alpha / max(1, n_candidates)
        ev.alpha = round(level, 6)
        from pipeline.tree.growth import permutations_for

        n_perm = permutations_for(n_permutations, alpha=alpha, n_candidates=n_candidates)
        if n_perm != n_permutations:
            ev.extra["n_permutations"] = n_perm
        ev.p_value = round(permutation_p_value(
            pairs, branch, grads, reg_lambda=reg_lambda, observed_gain=gain + gamma,
            n_permutations=n_perm,
            rng=random.Random(f"{seed}:bperm:{node_id}:{qid}"),
        ), 6)
        if ev.p_value > level:
            ev.valid = False
            ev.reject_reason = (f"chance guard: p={ev.p_value:g} above {level:g} "
                                f"(alpha {alpha:g} / {max(1, n_candidates)} candidates)")
    return ev


def _screen_reason(ev: QuestionEval, min_yes: int, min_agreement: float) -> str | None:
    from pipeline.tree.drafter_quality import screen

    return screen({"n_yes": ev.n_yes, "router_agreement": ev.router_agreement},
                  min_yes=min_yes, min_agreement=min_agreement)


@dataclass
class GrowSettings:
    max_depth: int = 2
    reg_lambda: float = 1.0
    gamma: float = 0.0
    learning_rate: float = 0.5
    min_child_weight: float = 1.0
    min_leaf: int = 3
    alpha: float = 0.05
    n_permutations: int = 200
    screen_min_yes: int = 0
    screen_min_agreement: float = 0.0


def grow_round(
    candidates: Sequence[tuple[str, str]],
    pairs: Sequence[Pair],
    answers_by_question: Mapping[str, Mapping[Pair, Any]],
    grads: Mapping[Pair, tuple[float, float]],
    *,
    area: str,
    classes: Sequence[str],
    positive_class: str,
    n_models: int,
    settings: GrowSettings,
    seed: int | str,
    version: str,
    truth: Mapping[str, str] | None = None,
) -> tuple[BoostRound | None, dict[str, Any]]:
    """Fit one round (a stump, or depth 2) over ``candidates`` by Newton gain.

    ``candidates`` are (question, rationale); ``answers_by_question`` maps a
    question id to its answers on ``pairs``. The root is the best valid
    candidate; with ``max_depth`` 2 each branch takes the best valid other
    candidate on its own samples (same guards, its own Bonferroni family).
    Returns ``(None, record)`` when no candidate passes the guards.
    """
    negative = _negative_class(classes, positive_class)
    s = settings

    def _eval(q: str, r: str, members: Sequence[Pair], node_id: str, n_cand: int) -> QuestionEval:
        return evaluate_question(
            q, members, answers_by_question.get(question_id(normalize_question(q)), {}),
            grads, node_id=node_id, n_models=n_models, reg_lambda=s.reg_lambda,
            gamma=s.gamma, learning_rate=s.learning_rate,
            min_child_weight=s.min_child_weight, min_leaf=s.min_leaf, alpha=s.alpha,
            n_candidates=n_cand, n_permutations=s.n_permutations, seed=seed, rationale=r,
            truth=truth, screen_min_yes=s.screen_min_yes,
            screen_min_agreement=s.screen_min_agreement,
        )

    evals = [_eval(q, r, pairs, "r", len(candidates)) for q, r in candidates]
    record: dict[str, Any] = {"candidates": [e.to_dict() for e in evals]}
    valid = sorted((e for e in evals if e.valid), key=lambda e: (-e.gain, e.question_id))
    if not valid:
        record["status"] = "no_valid_split"
        return None, record
    root = valid[0]

    def _label(w: float) -> str:
        return positive_class if w > 0 else negative

    tree = DecisionTree.stump(area=area, classes=classes, label=_label(-root.G),
                              version=version, meta={"kind": "boost_round"})
    tree = tree.split_leaf(
        "r", question=root.question, yes_label=_label(root.w_yes), no_label=_label(root.w_no),
        default_branch=root.default_branch,
        yes_stats={"n_samples": root.n_yes, "G": round(root.G_yes, 6), "H": round(root.H_yes, 6)},
        no_stats={"n_samples": root.n_no, "G": round(root.G_no, 6), "H": round(root.H_no, 6)},
        provenance={"gain": round(root.gain, 6), "p_value": root.p_value,
                    "router_agreement": root.router_agreement},
        version=version,
    )
    weights = {"r.y": root.w_yes, "r.n": root.w_no}
    record["root"] = root.to_dict()
    record["children"] = {}
    if s.max_depth >= 2 and len(candidates) > 1:
        _, branch, _ = _branches(pairs, answers_by_question.get(root.question_id, {}))
        others = [(q, r) for q, r in candidates
                  if question_id(normalize_question(q)) != root.question_id]
        for side in (YES, NO):
            child = "r.y" if side == YES else "r.n"
            members = [p for p in pairs if branch[p] == side]
            sub = [_eval(q, r, members, child, len(others)) for q, r in others]
            ok = sorted((e for e in sub if e.valid), key=lambda e: (-e.gain, e.question_id))
            record["children"][child] = {"candidates": [e.to_dict() for e in sub]}
            if not ok:
                continue
            best = ok[0]
            tree = tree.split_leaf(
                child, question=best.question, yes_label=_label(best.w_yes),
                no_label=_label(best.w_no), default_branch=best.default_branch,
                yes_stats={"n_samples": best.n_yes, "G": round(best.G_yes, 6),
                           "H": round(best.H_yes, 6)},
                no_stats={"n_samples": best.n_no, "G": round(best.G_no, 6),
                          "H": round(best.H_no, 6)},
                provenance={"gain": round(best.gain, 6), "p_value": best.p_value},
                version=version,
            )
            weights.pop(child)
            weights[f"{child}.y"] = best.w_yes
            weights[f"{child}.n"] = best.w_no
            record["children"][child]["chosen"] = best.to_dict()
    record["status"] = "grown"
    record["weights"] = {k: round(v, 6) for k, v in sorted(weights.items())}
    record["questions"] = sorted(tree.questions().values())
    return BoostRound(tree=tree, weights=weights,
                      meta={"kind": "boost", "gain": round(root.gain, 6)}), record


# ---------------------------------------------------------------------------
# The drafter for a boosting round

BOOST_DRAFTER_SYSTEM_PROMPT = (
    "You are RUSH's rule writer for a boosted decision policy. The policy is a "
    "sum of small yes/no rules: each rule asks one question about what is "
    "directly observable in an image (sometimes a second question inside one "
    "answer), and each answer adds or subtracts points. The image's total "
    "decides its label. A separate router model answers the questions and "
    "code adds up the points, so a question only helps if a careful reader "
    "with no expert knowledge would answer it the same way every time.\n"
    "\n"
    "You are given the HARD images: the training images the current rules "
    "score most wrongly (largest residual), with their true labels and the "
    "current probability of the positive class, and a few EASY images the "
    "rules already get right. Propose up to {max_candidates} new yes/no "
    "questions whose answers would separate the hard positives from the hard "
    "negatives, without moving the easy ones. Every candidate will be "
    "answered on every training image and kept only if it measurably "
    "reduces the loss (Newton gain) and passes a chance test, so make the "
    "candidates genuinely different from each other and from the rules "
    "already in the policy.\n"
    "\n"
    "RULES FOR A QUESTION.\n"
    "- Ask about visible evidence only. Never ask for the label itself or for "
    "a judgment that restates a class name.\n"
    "- Answerable with yes or no from the image alone. End it with a "
    "question mark.\n"
    "- One condition, or at most two joined by and/or. No vague words without "
    "saying what to look for.\n"
    "- Do not repeat or paraphrase a question already in the policy or "
    "already tried.\n"
    "- General, not per-image: never describe one specific example.\n"
    "{area_guidance}"
    "\n"
    "Return JSON only, no prose and no markdown fences:\n"
    "{{\"candidates\": [{{\"question\": \"...?\", \"rationale\": \"one "
    "sentence on which hard images should answer yes and why\"}}]}}"
)


def boost_drafter_system_prompt(*, area: str, max_candidates: int) -> str:
    from pipeline.tree.drafter import GENAI_QUESTION_GUIDANCE, MNIST_QUESTION_GUIDANCE

    guidance = MNIST_QUESTION_GUIDANCE if area == "MNIST_Digits" else GENAI_QUESTION_GUIDANCE
    return BOOST_DRAFTER_SYSTEM_PROMPT.format(max_candidates=max_candidates,
                                              area_guidance=guidance)


def build_boost_messages(
    *,
    model: BoostedTrees,
    hard: Sequence[Mapping[str, Any]],
    easy: Sequence[Mapping[str, Any]],
    max_candidates: int,
    k: int,
    tried: Sequence[str] = (),
    images: Sequence[Mapping[str, Any]] | None = None,
    provider: str = "openai",
    gate_context: Mapping[str, Any] | None = None,
    tried_questions: Sequence[Mapping[str, Any]] | None = None,
    contrast_pairs: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """The drafter packet for one boosting round (training images only).

    ``gate_context``, ``tried_questions`` and ``contrast_pairs`` are the
    drafter fixes (``pipeline.tree.drafter_quality``); when any is given the
    payload carries it and the system prompt gains ``DRAFTER_FEEDBACK_GUIDANCE``.
    With ``contrast_pairs`` the easy images are the hard images' partners."""
    payload: dict[str, Any] = {
        "task": ("Propose yes/no questions that separate the hard positives from "
                 "the hard negatives."),
        "area": model.area,
        "classes": list(model.classes),
        "positive_class": model.positive_class,
        "model_version": model.version,
        "cycle_k": k,
        "max_candidates": max_candidates,
        "current_rules": model.render_markdown(),
        "hard_images": [{"image_id": h.get("image_id"), "truth": h.get("truth"),
                         "p_positive_now": h.get("mean_p_positive")} for h in hard],
        "easy_images": [{"image_id": e.get("image_id"), "truth": e.get("truth"),
                         "p_positive_now": e.get("mean_p_positive")} for e in easy],
    }
    if tried:
        payload["questions_already_tried"] = list(dict.fromkeys(tried))
    if gate_context:
        payload["gate_context"] = dict(gate_context)
    if tried_questions:
        payload["tried_questions"] = [dict(row) for row in tried_questions]
    if contrast_pairs:
        payload["contrast_pairs"] = [dict(row) for row in contrast_pairs]
    system_text = boost_drafter_system_prompt(area=model.area, max_candidates=max_candidates)
    if gate_context or tried_questions or contrast_pairs:
        from pipeline.tree.drafter_quality import DRAFTER_FEEDBACK_GUIDANCE

        system_text += "\n\n" + DRAFTER_FEEDBACK_GUIDANCE
    system = {"role": "system", "content": system_text}
    if not images:
        return [system, {"role": "user", "content": json.dumps(payload, indent=2)}]
    parts: list[dict[str, Any]] = [
        {"type": "text", "text": json.dumps(payload, indent=2)},
        {"type": "text", "text": ("The images follow, each preceded by its id, its true "
                                  "label and whether it is HARD or EASY.")},
    ]
    kinds = {str(h.get("image_id")): "HARD" for h in hard}
    kinds.update({str(e.get("image_id")): "EASY" for e in easy})
    pair_of: dict[str, int] = {}
    for row in contrast_pairs or ():
        pair_of[str(row.get("a"))] = int(row.get("pair") or 0)
        pair_of[str(row.get("b"))] = int(row.get("pair") or 0)
    for image in images:
        image_id = str(image.get("image_id"))
        pair_note = f" (pair {pair_of[image_id]})" if image_id in pair_of else ""
        parts.append({"type": "text", "text": (
            f"{kinds.get(image_id, 'example')} {image.get('image_id')}"
            f" — true label: {image.get('truth')}{pair_note}")})
        mime = image.get("mime_type") or "image/jpeg"
        if provider == "anthropic":
            parts.append({"type": "image", "source": {"type": "base64", "media_type": mime,
                                                      "data": image["b64"]}})
        else:
            parts.append({"type": "image_url",
                          "image_url": {"url": f"data:{mime};base64,{image['b64']}"}})
    return [system, {"role": "user", "content": parts}]


def parse_boost_candidates(
    raw: str,
    *,
    model: BoostedTrees,
    max_candidates: int,
    allow_label_questions: bool = False,
    already_tried: Sequence[str] = (),
    forbidden_terms: Sequence[str] = (),
    reject_format_cues: bool = False,
) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    """Parse the drafter's JSON into (question, rationale) candidates.

    Same rules as the tree drafter's parser: no label questions, no repeats
    of a question in the model or already tried, no training item ids.
    """
    from pipeline.tree.drafter import MAX_QUESTION_CHARS, _loads_object, label_leak_reason
    from pipeline.tree.drafter_quality import format_cue_reason

    obj = _loads_object(raw)
    entries = obj.get("candidates") if isinstance(obj, dict) else obj
    if not isinstance(entries, list):
        raise ValueError("drafter response has no 'candidates' array")
    in_model = set(model.questions())
    tried = {question_id(q) for q in already_tried}
    forbidden = [str(t).lower() for t in forbidden_terms if len(str(t)) >= 4]
    accepted: list[tuple[str, str]] = []
    rejected: list[dict[str, str]] = []
    seen: set[str] = set()
    for entry in entries:
        if isinstance(entry, str):
            entry = {"question": entry}
        if not isinstance(entry, dict):
            continue
        text = normalize_question(str(entry.get("question") or ""))
        if not text:
            continue
        if not text.endswith("?"):
            text += "?"
        qid = question_id(text)
        reason: str | None = None
        if len(text) > MAX_QUESTION_CHARS:
            reason = f"longer than {MAX_QUESTION_CHARS} characters"
        elif qid in seen:
            reason = "duplicate candidate"
        elif qid in in_model:
            reason = "already a rule in the model"
        elif qid in tried:
            reason = "already tried"
        elif any(term in text.lower() for term in forbidden):
            reason = "names a specific training item"
        elif reject_format_cues and format_cue_reason(text):
            reason = format_cue_reason(text)
        elif not allow_label_questions:
            reason = label_leak_reason(text, area=model.area, classes=model.classes)
        if reason:
            rejected.append({"question": text, "reason": reason})
            continue
        seen.add(qid)
        if len(accepted) >= max_candidates:
            rejected.append({"question": text, "reason": "over the candidate cap"})
            continue
        accepted.append((text, str(entry.get("rationale") or "")[:400]))
    return accepted, rejected


def fake_boost_drafter() -> Callable[..., str]:
    """Offline drafter: fresh placeholder questions each round (dry runs)."""

    def _chat(messages: list[dict[str, Any]], **_: Any) -> str:
        content = messages[-1]["content"]
        if isinstance(content, list):
            content = next(p["text"] for p in content if p.get("type") == "text")
        payload = json.loads(content)
        k = payload.get("cycle_k", 0)
        n = int(payload.get("max_candidates") or 1)
        version = payload.get("model_version", "b0")
        return json.dumps({"candidates": [
            {"question": f"Dry-run placeholder rule {i + 1} for {version} at cycle {k}?",
             "rationale": "dry-run drafter: no model was called"}
            for i in range(n)
        ]})

    return _chat


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]


__all__ = [
    "BOOST_SCHEMA",
    "BoostDecision",
    "BoostRound",
    "BoostedTrees",
    "GrowSettings",
    "QuestionEval",
    "build_boost_messages",
    "easy_items",
    "evaluate_question",
    "fake_boost_drafter",
    "gradients",
    "grow_round",
    "hard_items",
    "leaf_weight",
    "log_loss",
    "newton_gain",
    "parse_boost_candidates",
    "permutation_p_value",
    "sigmoid",
]
