"""Node purity: the per-node statistics that steer impurity-guided growth.

A *node* is any place in a policy that decisions pass through:

* a question node or a leaf of a decision tree (the samples whose path
  reaches it), or
* a knowledge-graph node (the judge votes that cite it as ``l2_label`` or in
  ``policy_citations``).

Its *evidence* is the (item, judge) samples that reached it, each with the
item's true label and the decision the policy produced for it. From that
evidence every node gets the same purity record, whichever arm it belongs
to:

* the truth mix: class counts, Gini and entropy (how mixed the classes are
  at the node, the CART view);
* the decision quality: TP / FP / TN / FN for the positive class (binary) or
  one-vs-rest macro rates (multiclass), recall, FPR, precision, F1, accuracy;
* the error mass and the *split potential*: how much loss a perfect split of
  the node could remove. That is what growth ranks nodes by, so the next
  split goes where the hardest boundary is, the way best-first (leaf-wise)
  growth does in LightGBM and XGBoost's ``lossguide`` policy.

Negatives can weigh more than positives (``fp_cost``), so a node whose errors
are false alarms ranks higher: in trust and safety a false positive costs
more than a miss, and the gate holds FPR separately anyway.

Pure functions only; no model calls. The design is written up in
``docs/DESIGN-impurity-guided-growth.md``.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

CRITERIA = ("gini", "entropy")


@dataclass(frozen=True)
class Evidence:
    """One (item, judge or router) sample that reached a node.

    ``decision`` is the label the policy gave this sample (``None`` when the
    judge abstained or the decision is not known). ``p_positive`` is an
    optional soft score for the positive class (a judge's confidence turned
    into P(positive), or a boosted model's probability); with it the record
    also carries gradient sums.
    """

    image_id: str
    model_id: str
    truth: str
    decision: str | None = None
    p_positive: float | None = None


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


def sample_weight(truth: str, *, positive_class: str | None, fp_cost: float) -> float:
    """Weight of one sample: ``fp_cost`` for a negative of a binary task, else 1.

    A negative is where a false positive can happen, so up-weighting
    negatives makes false alarms count more in the error mass and impurity.
    """
    if positive_class is not None and truth != positive_class:
        return float(fp_cost)
    return 1.0


def weighted_counts(
    truths: Iterable[str], *, positive_class: str | None, fp_cost: float
) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for t in truths:
        out[t] += sample_weight(t, positive_class=positive_class, fp_cost=fp_cost)
    return dict(out)


def split_potential(
    truths: Sequence[str], *, positive_class: str | None = None, fp_cost: float = 1.0,
    criterion: str = "gini",
) -> float:
    """Weighted impurity mass ``W * I_w`` of a node.

    This is the largest weighted impurity decrease (in sample-weight units)
    that ANY split of the node can achieve: a split into pure children takes
    the impurity to zero. Ranking leaves by it is best-first growth.
    """
    counts = weighted_counts(truths, positive_class=positive_class, fp_cost=fp_cost)
    return float(sum(counts.values())) * impurity(counts, criterion)


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 6) if den > 0 else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 6)


def _binary_rates(rows: Sequence[Evidence], positive: str) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for r in rows:
        said = r.decision == positive
        is_pos = r.truth == positive
        if said and is_pos:
            tp += 1
        elif said:
            fp += 1
        elif is_pos:
            fn += 1
        else:
            tn += 1
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": recall,
        "fpr": _ratio(fp, fp + tn),
        "precision": precision,
        "f1": _f1(precision, recall),
        "accuracy": _ratio(tp + tn, tp + fp + tn + fn),
    }


def _macro_rates(rows: Sequence[Evidence], classes: Sequence[str]) -> dict[str, Any]:
    """One-vs-rest rates averaged over the classes that occur at the node."""
    present = [c for c in classes if any(r.truth == c or r.decision == c for r in rows)]
    recalls, fprs, precisions, f1s = [], [], [], []
    for c in present:
        b = _binary_rates(rows, c)
        for key, bucket in (("recall", recalls), ("fpr", fprs),
                            ("precision", precisions), ("f1", f1s)):
            if b[key] is not None:
                bucket.append(b[key])
    correct = sum(1 for r in rows if r.decision == r.truth)

    def _avg(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 6) if values else None

    return {
        "recall": _avg(recalls),
        "fpr": _avg(fprs),
        "precision": _avg(precisions),
        "f1": _avg(f1s),
        "accuracy": _ratio(correct, len(rows)),
        "averaging": "macro one-vs-rest over classes present at the node",
    }


def logistic_gradients(
    p_positive: float, truth: str, *, positive_class: str, weight: float = 1.0
) -> tuple[float, float]:
    """(g, h) of the weighted logistic loss at P(positive) = ``p_positive``."""
    p = min(1.0 - 1e-6, max(1e-6, float(p_positive)))
    y = 1.0 if truth == positive_class else 0.0
    return weight * (p - y), weight * p * (1.0 - p)


def action_hint(record: Mapping[str, Any], *, positive_class: str | None) -> str:
    """What kind of growth step the node's evidence points at (advisory).

    Read against what the node mostly decides (its decisions' majority):

    * ``split``: the node conflates two patterns. Either both kinds of error
      are common at a mixed node, or a node that mostly decides NEGATIVE is
      where positives hide (misses dominate): carve them out with a child
      rule or an exception that has a sharper, observable condition.
    * ``narrow``: a node that mostly decides POSITIVE and whose errors are
      mostly false positives: tighten it or add an exception (FPR down).
    * ``broaden``: a node that mostly decides positive but still misses
      positives, or a negative node whose errors are false alarms: extend
      the rule to cover them.
    * ``fix``: multiclass errors at a node that is not mixed: its text sends
      judges to the wrong class.
    * ``keep``: no errors at the node.
    """
    d = record.get("decisions") or {}
    n_err = int(record.get("errors") or 0)
    if n_err == 0:
        return "keep"
    mixed = (record.get("minority_share") or 0.0) >= 0.2
    if positive_class is None:
        return "split" if mixed else "fix"
    fp, fn = int(d.get("fp") or 0), int(d.get("fn") or 0)
    tp, tn = int(d.get("tp") or 0), int(d.get("tn") or 0)
    says_positive = (tp + fp) >= (tn + fn)
    if mixed and min(fp, fn) * 3 >= n_err:
        return "split"
    if says_positive:
        return "narrow" if fp >= fn else "broaden"
    return "split" if fn >= fp else "broaden"


def node_purity(
    rows: Sequence[Evidence],
    *,
    classes: Sequence[str],
    positive_class: str | None = None,
    fp_cost: float = 1.0,
    criterion: str = "gini",
) -> dict[str, Any]:
    """The purity record of one node from its evidence (see the module doc).

    ``split_potential`` is the weighted impurity mass of the truth mix (what
    a perfect split could remove, the best-first ranking key for a tree
    leaf). ``error_mass`` is the weighted count of wrong decisions (what a
    perfect fix could remove, the ranking key for a graph node, whose
    decisions differ sample by sample). Both use ``fp_cost`` on negatives.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}")
    truths = [r.truth for r in rows]
    counts = Counter(truths)
    wcounts = weighted_counts(truths, positive_class=positive_class, fp_cost=fp_cost)
    total = len(rows)
    majority = None
    if counts:
        top = max(counts.values())
        majority = next(c for c in [*classes, *sorted(counts)] if counts.get(c) == top)
    decided = [r for r in rows if r.decision not in (None, "")]
    wrong = [r for r in decided if r.decision != r.truth]
    error_mass = sum(sample_weight(r.truth, positive_class=positive_class, fp_cost=fp_cost)
                     for r in wrong)
    if positive_class is not None:
        decisions = _binary_rates(decided, positive_class)
    else:
        decisions = _macro_rates(decided, classes)
    decisions["n_decided"] = len(decided)
    record: dict[str, Any] = {
        "n_samples": total,
        "n_images": len({r.image_id for r in rows}),
        "n_models": len({r.model_id for r in rows}),
        "class_counts": dict(sorted(counts.items())),
        "majority": majority,
        "minority_share": round(1.0 - max(counts.values()) / total, 6) if total else 0.0,
        "gini": round(gini(counts), 6),
        "entropy": round(entropy(counts), 6),
        "criterion": criterion,
        "fp_cost": fp_cost,
        "weight_total": round(sum(wcounts.values()), 6),
        "impurity_weighted": round(impurity(wcounts, criterion), 6),
        "split_potential": round(sum(wcounts.values()) * impurity(wcounts, criterion), 6),
        "decisions": decisions,
        "errors": len(wrong),
        "error_mass": round(error_mass, 6),
        "models_wrong": sorted({r.model_id for r in wrong}),
        "n_models_wrong": len({r.model_id for r in wrong}),
        "wrong_image_ids": sorted({r.image_id for r in wrong}),
    }
    soft = [r for r in rows if r.p_positive is not None]
    if positive_class is not None and soft:
        G = H = abs_g = 0.0
        for r in soft:
            w = sample_weight(r.truth, positive_class=positive_class, fp_cost=fp_cost)
            g, h = logistic_gradients(float(r.p_positive), r.truth,
                                      positive_class=positive_class, weight=w)
            G, H, abs_g = G + g, H + h, abs_g + abs(g)
        record["gradient"] = {
            "n": len(soft), "G": round(G, 6), "H": round(H, 6),
            "mean_abs_g": round(abs_g / len(soft), 6),
        }
    record["hint"] = action_hint(record, positive_class=positive_class)
    return record


def rank_nodes(
    table: Mapping[str, Mapping[str, Any]],
    *,
    key: str = "error_mass",
    min_models_wrong: int = 1,
    exclude: Iterable[str] = (),
) -> list[str]:
    """Node ids by descending ``key``, ties by node id.

    ``min_models_wrong`` keeps only nodes where at least that many distinct
    judges erred, so one model's quirk never picks the growth target (the
    same model-agnostic rule as the graph loop's policy blame).
    """
    skip = set(exclude)
    rows = [
        (node_id, rec) for node_id, rec in table.items()
        if node_id not in skip and int(rec.get("n_models_wrong") or 0) >= min_models_wrong
        and float(rec.get(key) or 0.0) > 0
    ]
    rows.sort(key=lambda item: (-float(item[1].get(key) or 0.0), item[0]))
    return [node_id for node_id, _ in rows]


__all__ = [
    "CRITERIA",
    "Evidence",
    "action_hint",
    "entropy",
    "gini",
    "impurity",
    "logistic_gradients",
    "node_purity",
    "rank_nodes",
    "sample_weight",
    "split_potential",
    "weighted_counts",
]


# ---------------------------------------------------------------------------
# Knowledge-graph nodes: evidence from the judges' citations


def _cited_nodes(vote: Mapping[str, Any]) -> set[str]:
    cited = {str(c) for c in (vote.get("policy_citations") or []) if c}
    if vote.get("l2_label"):
        cited.add(str(vote["l2_label"]))
    return cited


def vote_p_positive(vote: Mapping[str, Any], *, positive_class: str) -> float | None:
    """A judge's vote as P(positive): its confidence, flipped for a negative."""
    label = vote.get("label")
    confidence = vote.get("confidence")
    if label in (None, "") or confidence is None:
        return None
    try:
        c = min(1.0, max(0.0, float(confidence)))
    except (TypeError, ValueError):
        return None
    return c if str(label) == positive_class else 1.0 - c


def graph_node_evidence(
    misalignment_records: Sequence[Mapping[str, Any]],
    *,
    positive_class: str | None,
    abstain: str = "abstain",
    image_ids: Iterable[str] | None = None,
) -> dict[str, list[Evidence]]:
    """Evidence per policy node: every decisive vote that cites the node.

    A vote cites the node it applied (``l2_label``) and any node in
    ``policy_citations``; a vote that cites several nodes is evidence for
    each of them. ``image_ids`` restricts the evidence to those items (the
    training batch, so gate and benchmark items never steer growth).
    """
    allowed = set(image_ids) if image_ids is not None else None
    out: dict[str, list[Evidence]] = defaultdict(list)
    for rec in misalignment_records:
        image_id = str(rec.get("image_id"))
        if allowed is not None and image_id not in allowed:
            continue
        truth = rec.get("sme_truth")
        if truth in (None, ""):
            continue
        for vote in rec.get("votes") or []:
            label = vote.get("label")
            if label in (None, "", abstain):
                continue
            model = str(vote.get("labeler_id") or vote.get("model_id") or "?")
            p = (vote_p_positive(vote, positive_class=positive_class)
                 if positive_class is not None else None)
            for node in _cited_nodes(vote):
                out[node].append(Evidence(image_id=image_id, model_id=model,
                                          truth=str(truth), decision=str(label),
                                          p_positive=p))
    return dict(out)


def graph_node_purity(
    misalignment_records: Sequence[Mapping[str, Any]],
    *,
    classes: Sequence[str],
    positive_class: str | None,
    fp_cost: float = 1.0,
    criterion: str = "gini",
    abstain: str = "abstain",
    image_ids: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Purity record per cited policy node (see :func:`node_purity`)."""
    evidence = graph_node_evidence(misalignment_records, positive_class=positive_class,
                                   abstain=abstain, image_ids=image_ids)
    return {
        node: node_purity(rows, classes=classes, positive_class=positive_class,
                          fp_cost=fp_cost, criterion=criterion)
        for node, rows in sorted(evidence.items())
    }


def graph_growth_target(
    table: Mapping[str, Mapping[str, Any]],
    *,
    min_models_wrong: int = 2,
    exclude: Iterable[str] = (),
) -> dict[str, Any] | None:
    """The node to grow next: the largest weighted error mass where at least
    ``min_models_wrong`` judges erred (falls back to one judge only when no
    node reaches that, and says so). ``None`` when no node carries an error.
    """
    ranked = rank_nodes(table, key="error_mass", min_models_wrong=min_models_wrong,
                        exclude=exclude)
    fallback = False
    if not ranked and min_models_wrong > 1:
        ranked = rank_nodes(table, key="error_mass", min_models_wrong=1, exclude=exclude)
        fallback = bool(ranked)
    if not ranked:
        return None
    node = ranked[0]
    rec = table[node]
    return {
        "node": node,
        "hint": rec.get("hint"),
        "rank_key": "error_mass",
        "error_mass": rec.get("error_mass"),
        "split_potential": rec.get("split_potential"),
        "min_models_wrong": 1 if fallback else min_models_wrong,
        "single_judge_fallback": fallback,
        "runner_up": ranked[1:4],
        "purity": {key: rec.get(key) for key in (
            "n_samples", "n_images", "class_counts", "gini", "entropy",
            "minority_share", "decisions", "errors", "models_wrong", "gradient",
        ) if key in rec},
        "wrong_image_ids": list(rec.get("wrong_image_ids") or []),
    }


def compact_purity_table(
    table: Mapping[str, Mapping[str, Any]], *, top_n: int | None = None,
) -> list[dict[str, Any]]:
    """The table as rows for a record or an agent packet, worst first."""
    order = sorted(table, key=lambda n: (-float(table[n].get("error_mass") or 0.0), n))
    rows = []
    for node in order[: top_n if top_n is not None else len(order)]:
        rec = table[node]
        d = rec.get("decisions") or {}
        rows.append({
            "node": node,
            "n_samples": rec.get("n_samples"),
            "n_images": rec.get("n_images"),
            "class_counts": rec.get("class_counts"),
            "gini": rec.get("gini"),
            "entropy": rec.get("entropy"),
            "recall": d.get("recall"),
            "fpr": d.get("fpr"),
            "precision": d.get("precision"),
            "f1": d.get("f1"),
            "accuracy": d.get("accuracy"),
            "tp": d.get("tp"), "fp": d.get("fp"), "tn": d.get("tn"), "fn": d.get("fn"),
            "errors": rec.get("errors"),
            "error_mass": rec.get("error_mass"),
            "split_potential": rec.get("split_potential"),
            "n_models_wrong": rec.get("n_models_wrong"),
            "hint": rec.get("hint"),
        })
    return rows


__all__ += [
    "compact_purity_table",
    "graph_growth_target",
    "graph_node_evidence",
    "graph_node_purity",
    "vote_p_positive",
]
