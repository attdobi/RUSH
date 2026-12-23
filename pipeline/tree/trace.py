"""Per-item decision traces, their aggregate, and the escalation cascade.

A path may start with a digit choice, followed by yes/no answers. When the router reports a
probability with each answer (Decisions predicates normally do, the
LLM routers report their own estimate in the ``probability`` field), the
path also carries a confidence. This module turns the answers a run already
logged into:

* one **trace** per (item, router): every step on the path with its question,
  answer, P(yes), the confidence of the branch taken and whether the default
  branch was used, plus the leaf, the label, the truth and the cost;
* a **soft decision** per trace: each branch's probability multiplied down
  the tree gives a probability per label. It needs a probability for every
  question the item can reach, which ask scope ``tree`` provides; under
  ``path`` scope the hard label and its path confidence stand in;
* an **aggregate** per router: accuracy and macro F1, accuracy by confidence
  band, the least sure questions and leaves, and the cost per 1,000
  decisions;
* a **cascade** curve: the tree decides first and an item is escalated to a
  second source (for example a judge given the full policy prompt) when its
  confidence is under a threshold. Cost and quality are computed from answers
  that were already paid for, for every threshold at once.

Nothing here calls a model.
"""
from __future__ import annotations

import json
import math
import operator
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from pipeline.scoring._common import ABSTAIN
from pipeline.scoring.decision_quality_multiclass import compute_multiclass_metrics
from pipeline.scoring.thresholds import best_cut, is_probability
from pipeline.tree.answers import Answer
from pipeline.tree.model import NO, UNKNOWN, YES, DecisionTree, child_id

TRACE_SCHEMA = "rush-tree-trace/1"
# Confidence bands for the calibration table: [lo, hi).
CONFIDENCE_BANDS: tuple[float, ...] = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0000001)
# A step whose branch confidence is under this counts as "unsure".
UNSURE_BELOW = 0.8
# Escalate when the item's confidence is strictly below the threshold.
DEFAULT_THRESHOLDS: tuple[float, ...] = (
    0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0000001,
)
CONFIDENCE_KEYS = ("soft", "path", "min_step")
# Unknown predictions count as errors. The normal ABSTAIN sentinel would
# instead remove the item from the denominator of multiclass metrics.
_UNANSWERED = "__unanswered__"


def _defaulted(t: Mapping[str, Any]) -> bool:
    return bool(t.get("n_defaulted") or any(s.get("defaulted") for s in t.get("path", ())))


def _prediction(t: Mapping[str, Any], *, soft: bool = False) -> str:
    """Retain the routing label in the trace, but never credit a guessed branch."""
    if _defaulted(t):
        return _UNANSWERED
    label = (t["soft"] if soft else t).get("label")
    return _UNANSWERED if label in (None, "", ABSTAIN) else str(label)


def hard_label(row: Mapping[str, Any]) -> str | None:
    """The label of a finished walk, or None if any question went unanswered."""
    label = _prediction(row)
    return None if label == _UNANSWERED else label


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


def branch_confidence(branch: str | None, p_yes: float | None) -> float | None:
    """Probability of the branch taken, from the router's P(yes)."""
    if not is_probability(p_yes) or branch not in (YES, NO):
        return None
    p = float(p_yes)
    return p if branch == YES else 1.0 - p


def soft_label_distribution(
    tree: DecisionTree, rows: Mapping[str, Answer | None]
) -> tuple[dict[str, float], bool]:
    """Probability per label, walking every branch with its probability.

    A question with a logged P(yes) splits the mass between its children. A
    question with an answer but no probability sends all of it down that
    branch; one with no usable answer sends it down the default branch. The
    flag says whether every question that received any mass had a
    probability (only then is the distribution fully soft).
    """
    dist: dict[str, float] = {label: 0.0 for label in tree.classes}
    complete = True
    stack: list[tuple[str, float]] = [("r", 1.0)]
    while stack:
        node_id, mass = stack.pop()
        node = tree.nodes[node_id]
        if node.is_leaf:
            dist[str(node.label)] = dist.get(str(node.label), 0.0) + mass
            continue
        row = rows.get(str(node.question_id))
        p_yes = None if row is None else row.probability
        answer = UNKNOWN if row is None else row.answer
        if node.options:
            # Use all ten masses, including off-path branches. If any
            # positive-mass branch lacks a reading this is a hard trace only.
            scores = row.distribution if row else None
            if (scores and set(scores) == set(node.options)
                    and all(is_probability(p) for p in scores.values())
                    and math.isclose(math.fsum(scores.values()), 1.0, abs_tol=0.050000001)):
                split = scores
            else:
                complete = False
                branch = node.route(answer)[1]
                split = {branch: 1.0}
        elif is_probability(p_yes) and answer in (YES, NO):
            p = float(p_yes)
            split = {YES: p, NO: 1.0 - p}
        else:
            complete = False
            branch = answer if answer in (YES, NO) else node.default_branch
            split = {YES: 1.0 if branch == YES else 0.0, NO: 1.0 if branch == NO else 0.0}
        for branch, share in split.items():
            if share > 0.0:
                stack.append((child_id(node_id, branch), mass * share))
    return {k: _round(v) or 0.0 for k, v in sorted(dist.items())}, complete


def item_trace(
    tree: DecisionTree,
    rows: Mapping[str, Answer | None],
    *,
    image_id: str,
    model_id: str,
    truth: str | None = None,
    ask_scope: str = "path",
    role: str = "",
) -> dict[str, Any]:
    """The decision path of one (item, router), with confidence and cost."""
    answers = {qid: row.answer for qid, row in rows.items() if row is not None}
    root = tree.node("r")
    unread = bool(root.options) and answers.get(str(root.question_id)) not in root.options
    decision = tree.undecided() if unread else tree.decide(answers)
    steps: list[dict[str, Any]] = []
    for step in decision.path:
        row = rows.get(step.question_id)
        p_yes = None if row is None else row.probability
        choice = bool(tree.node(step.node_id).options)
        if choice:
            # A winning digit can have less than half of the mass.
            # API confidence is a separate field from P(chosen digit).
            # A chat judge gives one number, its confidence in the digit it chose.
            scores = (row.distribution if row else None) or {}
            conf = scores.get(step.branch) if scores else p_yes if is_probability(p_yes) else None
            inconsistent = bool(scores) and conf is not None and conf < max(scores.values())
        else:
            conf = None if step.defaulted else branch_confidence(step.branch, p_yes)
            inconsistent = conf is not None and conf < 0.5
        steps.append({
            "node_id": step.node_id,
            "question_id": step.question_id,
            "question": tree.nodes[step.node_id].question,
            "answer": step.answer,
            "branch": step.branch,
            "defaulted": step.defaulted,
            **({"distribution": scores, "provider_choice": row.provider_choice if row else None,
                "provider_confidence": row.confidence if row else None}
               if choice else {"p_yes": _round(p_yes) if is_probability(p_yes) else None}),
            "branch_confidence": _round(conf),
            "inconsistent": inconsistent,
            "reason": row.reason if row else None,
            "error": ("not_asked" if row is None else row.error) or None,
        })
    confs = [s["branch_confidence"] for s in steps]
    if not steps:
        path_conf: float | None = 1.0
        min_conf: float | None = 1.0
    elif any(c is None for c in confs):
        path_conf = min_conf = None
    else:
        path_conf = math.prod(confs)  # type: ignore[arg-type]
        min_conf = min(confs)  # type: ignore[type-var]
    label_probs, complete = (None, False) if unread else soft_label_distribution(tree, rows)
    if complete:
        top: float | None = max(label_probs.values()) if label_probs else 0.0
        leaders = sorted(k for k, v in label_probs.items() if v == top)
        soft_label = decision.label if decision.label in leaders else leaders[0]
    else:
        # Off-path questions were never asked (ask scope "path"), so the mass
        # that would flow through them is unknown: no soft decision, the hard
        # one and its path confidence stand in.
        label_probs, top, soft_label = None, path_conf, decision.label
    needed = (
        list(tree.questions()) if ask_scope == "tree"
        else list(dict.fromkeys(step.question_id for step in decision.path))
    )
    cost = 0.0
    n_answers = 0
    for qid in needed:
        row = rows.get(qid)
        if row is not None:
            n_answers += 1
            cost += float(row.cost_usd or 0.0)
    return {
        "schema": TRACE_SCHEMA,
        "role": role,
        "image_id": image_id,
        "model_id": model_id,
        "tree_version": tree.version,
        "tree_fingerprint": tree.fingerprint(),
        "truth": truth,
        "label": decision.label,
        "correct": None if truth is None else not decision.n_defaulted and decision.label == truth,
        "leaf_id": decision.leaf_id,
        "depth": decision.depth,
        "n_defaulted": decision.n_defaulted,
        "path": steps,
        "path_confidence": _round(path_conf),
        "min_step_confidence": _round(min_conf),
        "soft": {
            "label_probs": label_probs,
            "label": soft_label,
            "confidence": _round(top),
            "complete": complete,
            "correct": None if truth is None else not decision.n_defaulted and soft_label == truth,
        },
        "n_answers": n_answers,
        "cost_usd": _round(cost, 8),
    }


def confidence_of(trace: Mapping[str, Any], key: str = "soft") -> float | None:
    """The number an escalation rule compares with its threshold."""
    if _defaulted(trace):
        return None
    if key == "soft":
        # Equals the path confidence when the soft decision is incomplete.
        return trace["soft"]["confidence"]
    if key == "path":
        return trace["path_confidence"]
    if key == "min_step":
        return trace["min_step_confidence"]
    raise ValueError(f"confidence key must be one of {CONFIDENCE_KEYS}")


def build_traces(
    tree: DecisionTree,
    store: Any,
    images: Mapping[str, Any],
    image_ids: Iterable[str],
    model_ids: Sequence[str],
    truth: Mapping[str, str],
    *,
    ask_scope: str = "path",
    role: str = "",
) -> list[dict[str, Any]]:
    """Traces for every (item, router) from an :class:`AnswerStore`."""
    qids = list(tree.questions())
    out: list[dict[str, Any]] = []
    for image_id in sorted(image_ids):
        image = images[image_id]
        for model_id in model_ids:
            rows = {qid: store.get(image.key, qid, model_id) for qid in qids}
            out.append(item_trace(
                tree, rows, image_id=image_id, model_id=model_id,
                truth=truth.get(image_id), ask_scope=ask_scope, role=role,
            ))
    return out


def write_traces(path: Path | str, traces: Iterable[Mapping[str, Any]]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return out


def load_traces(path: Path | str) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# Aggregate


def label_metrics(pairs: Sequence[tuple[str, str]], classes: Sequence[str]) -> dict[str, Any]:
    if not pairs:
        return {"n": 0, "accuracy": None, "macro_f1": None}
    m = compute_multiclass_metrics(
        [p for p, _ in pairs], [t for _, t in pairs], classes=tuple(classes)
    )
    return {"n": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}


def _mean(values: Iterable[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return _round(sum(vals) / len(vals)) if vals else None


def calibration(
    traces: Sequence[Mapping[str, Any]], *, key: str = "soft",
    bands: Sequence[float] = CONFIDENCE_BANDS,
) -> list[dict[str, Any]]:
    """Accuracy per confidence band (is a 0.9 really right 9 times in 10?)."""
    rows: list[dict[str, Any]] = []
    for lo, hi in zip(bands, bands[1:]):
        members = [
            t for t in traces
            if t.get("correct") is not None
            and (c := confidence_of(t, key)) is not None and lo <= c < hi
        ]
        label_key = "soft" if key == "soft" else None
        correct = [
            (t["soft"]["correct"] if label_key and t["soft"]["complete"] else t["correct"])
            for t in members
        ]
        rows.append({
            "band": [lo, min(hi, 1.0)],
            "n": len(members),
            "mean_confidence": _mean(confidence_of(t, key) for t in members),
            "accuracy": _round(sum(correct) / len(correct)) if correct else None,
        })
    missing = sum(1 for t in traces if confidence_of(t, key) is None)
    if missing:
        rows.append({"band": None, "n": missing, "note": "no confidence (a step had none)"})
    return rows


def aggregate(
    traces: Sequence[Mapping[str, Any]], classes: Sequence[str], *,
    unsure_below: float = UNSURE_BELOW, key: str = "soft",
) -> dict[str, Any]:
    """Per-router summary of a set of traces (one role, one tree)."""
    by_model: dict[str, list[Mapping[str, Any]]] = {}
    for t in traces:
        by_model.setdefault(str(t["model_id"]), []).append(t)
    out: dict[str, Any] = {"n_traces": len(traces), "unsure_below": unsure_below,
                           "confidence_key": key, "models": {}}
    for model_id, rows in sorted(by_model.items()):
        scored = [t for t in rows if t.get("truth") is not None]
        hard = label_metrics([(_prediction(t), t["truth"]) for t in scored], classes)
        soft = label_metrics([(_prediction(t, soft=True), t["truth"]) for t in scored], classes)
        nodes: dict[str, dict[str, Any]] = {}
        for t in rows:
            for step in t["path"]:
                node = nodes.setdefault(step["node_id"], {
                    "question_id": step["question_id"], "question": step["question"],
                    "n": 0, "yes": 0, "defaulted": 0, "inconsistent": 0, "unsure": 0,
                    "_conf": [], "_correct": [],
                })
                node["n"] += 1
                if "distribution" in step:
                    node.pop("yes", None)
                    counts = node.setdefault("choices", dict.fromkeys(classes, 0))
                    if not step["defaulted"]:
                        counts[step["branch"]] += 1
                else:
                    node["yes"] += step["branch"] == YES
                node["defaulted"] += bool(step["defaulted"])
                node["inconsistent"] += bool(step.get("inconsistent"))
                conf = step["branch_confidence"]
                node["_conf"].append(conf)
                node["unsure"] += conf is None or conf < unsure_below
                if t.get("correct") is not None:
                    node["_correct"].append(_prediction(t) == t["truth"])
        node_rows = []
        for node_id, node in sorted(nodes.items()):
            conf_vals, correct = node.pop("_conf"), node.pop("_correct")
            node_rows.append({
                "node_id": node_id, **node,
                "mean_branch_confidence": _mean(conf_vals),
                "unsure_share": _round(node["unsure"] / node["n"]) if node["n"] else None,
                "accuracy_of_items_through": (
                    _round(sum(correct) / len(correct)) if correct else None
                ),
            })
        leaves: dict[str, dict[str, Any]] = {}
        for t in rows:
            leaf = leaves.setdefault(t["leaf_id"], {"label": t["label"], "n": 0,
                                                    "_conf": [], "_correct": []})
            leaf["n"] += 1
            leaf["_conf"].append(confidence_of(t, key))
            if t.get("correct") is not None:
                leaf["_correct"].append(_prediction(t) == t["truth"])
        leaf_rows = []
        for leaf_id, leaf in sorted(leaves.items()):
            conf_vals, correct = leaf.pop("_conf"), leaf.pop("_correct")
            leaf_rows.append({
                "leaf_id": leaf_id, **leaf,
                "mean_confidence": _mean(conf_vals),
                "accuracy": _round(sum(correct) / len(correct)) if correct else None,
            })
        cost = sum(float(t.get("cost_usd") or 0.0) for t in rows)
        confs = [confidence_of(t, key) for t in rows]
        out["models"][model_id] = {
            "n": len(rows),
            "hard": hard,
            "soft": soft,
            "soft_complete_share": _round(
                sum(1 for t in rows if t["soft"]["complete"]) / len(rows)
            ) if rows else None,
            "soft_differs_from_hard": sum(1 for t in rows if t["soft"]["label"] != t["label"]),
            "mean_confidence": _mean(confs),
            "unsure_share": _round(
                sum(1 for c in confs if c is None or c < unsure_below) / len(confs)
            ) if confs else None,
            "items_with_default": sum(_defaulted(t) for t in rows),
            "unanswered": sum(_prediction(t) == _UNANSWERED for t in scored),
            "coverage": _mean(_prediction(t) != _UNANSWERED for t in scored),
            "items_with_error": sum(
                1 for t in rows if any(s.get("error") for s in t["path"])
            ),
            "mean_path_length": _mean(t["depth"] for t in rows),
            "cost_usd": _round(cost, 6),
            "cost_per_1k_decisions_usd": _round(cost / len(rows) * 1000, 4) if rows else None,
            "calibration": calibration(rows, key=key),
            "nodes": node_rows,
            "leaves": leaf_rows,
        }
    return out


# ---------------------------------------------------------------------------
# Cascade


def escalation_from_votes(
    votes: Iterable[Mapping[str, Any]], *, model: str = "system",
) -> dict[str, dict[str, Any]]:
    """``{image_id: {"label", "cost_usd", "n_votes"}}`` from a run's
    ``label_votes.jsonl`` rows: one judge's label, or the panel majority
    (``model="system"``; a tie gives ``label=None``). Cost is what that
    judge, or the whole panel, spent on the item."""
    per_image: dict[str, list[Mapping[str, Any]]] = {}
    for vote in votes:
        per_image.setdefault(str(vote.get("image_id") or ""), []).append(vote)
    out: dict[str, dict[str, Any]] = {}
    for image_id, rows in per_image.items():
        if not image_id:
            continue
        if model != "system":
            rows = [v for v in rows if str(v.get("labeler_id") or v.get("model_id")) == model]
            if not rows:
                continue
        labels = [str(v.get("label")) for v in rows
                  if v.get("label") not in (None, "", ABSTAIN)]
        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        top = max(counts.values()) if counts else 0
        winners = [k for k, v in counts.items() if v == top]
        out[image_id] = {
            "label": winners[0] if len(winners) == 1 else None,
            "cost_usd": sum(float(v.get("cost_usd") or 0.0) for v in rows),
            "n_votes": len(rows),
        }
    return out


def cascade_curve(
    traces: Sequence[Mapping[str, Any]],
    escalation: Mapping[str, Mapping[str, Any]],
    classes: Sequence[str],
    *,
    key: str = "soft",
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    use_soft_label: bool = False,
) -> list[dict[str, Any]]:
    """Quality and cost for each threshold, for ONE router's traces.

    An item escalates when its confidence is below the threshold (no
    confidence counts as zero). An escalated item takes the second source's
    label; when that source has none (a tie, or the item is missing) the
    tree's label stands and the item is counted under ``fallback``. Cost is
    the tree's cost for every item plus the second source's measured cost
    for each escalated one.
    """
    rows = [t for t in traces if t.get("truth") is not None]
    out: list[dict[str, Any]] = []
    for threshold in thresholds:
        pairs: list[tuple[str, str]] = []
        cost = 0.0
        n_esc = n_fallback = 0
        for t in rows:
            conf = confidence_of(t, key)
            cheap = _prediction(t, soft=use_soft_label)
            cost += float(t.get("cost_usd") or 0.0)
            label = cheap
            if (conf if conf is not None else 0.0) < threshold:
                n_esc += 1
                second = escalation.get(t["image_id"]) or {}
                cost += float(second.get("cost_usd") or 0.0)
                if second.get("label") not in (None, "", ABSTAIN):
                    label = str(second["label"])
                else:
                    n_fallback += 1
            pairs.append((label, t["truth"]))
        n = len(rows)
        out.append({
            "threshold": float(threshold),
            "rule": ("never escalate" if threshold <= 0 else
                     "always escalate" if threshold > 1 else f"escalate below {threshold:g}"),
            "escalated": n_esc,
            "escalated_share": _round(n_esc / n) if n else None,
            "fallback": n_fallback,
            "unanswered": sum(label == _UNANSWERED for label, _ in pairs),
            "coverage": _mean(label != _UNANSWERED for label, _ in pairs),
            **label_metrics(pairs, classes),
            "cost_usd": _round(cost, 6),
            "cost_per_1k_decisions_usd": _round(cost / n * 1000, 4) if n else None,
        })
    return out


def pick_threshold(curve: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Best macro F1 (then accuracy), cheapest on a tie. Pick it on validation (gate) items
    and read the same threshold off the benchmark (test) curve."""
    rows = [r for r in curve if r.get("macro_f1") is not None]
    if not rows:
        return None
    return sorted(rows, key=lambda r: (-r["macro_f1"], -(r["accuracy"] or 0.0),
                                       r["cost_usd"]))[0]


# Retained for explicit replay of the original strict-greater-than grid.
PROBABILITY_CUTS: tuple[float, ...] = (
    0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4,
    0.5, 0.6, 0.7, 0.8, 0.9, 0.95,
)


def _positive_probability(t: Mapping[str, Any], positive: str) -> float | None:
    soft = t.get("soft") or {}
    probs = soft.get("label_probs") or {}
    if t.get("truth") is None or _defaulted(t) or soft.get("complete") is False:
        return None
    p = probs.get(positive)
    return float(p) if is_probability(p) else None


def probability_coverage(traces: Sequence[Mapping[str, Any]], positive: str) -> dict[str, Any]:
    """Defaulted items are a subset of unanswered probability predictions."""
    scored = [t for t in traces if t.get("truth") is not None]
    n = len(scored)
    usable = sum(_positive_probability(t, positive) is not None for t in scored)
    return {"n": n, "n_usable": usable, "unanswered": n - usable,
            "defaulted": sum(_defaulted(t) for t in scored),
            "missing_truth": len(traces) - n,
            "coverage": _round(usable / n) if n else None}


def probability_auc(traces: Sequence[Mapping[str, Any]], positive: str) -> float | None:
    """Rank AUC of soft P(positive) against the truth (ties count half).
    Only traces with a complete soft distribution count."""
    pos, neg = [], []
    for t in traces:
        p = _positive_probability(t, positive)
        if p is None:
            continue
        (pos if t["truth"] == positive else neg).append(p)
    if not pos or not neg:
        return None
    wins = sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg)
    return _round(wins / (len(pos) * len(neg)))


def probability_cut_curve(
    traces: Sequence[Mapping[str, Any]], classes: Sequence[str], positive: str,
    cuts: Sequence[float] | None = None, *, legacy_grid: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate soft probabilities at validation candidates or supplied cuts.

    The default candidates are observed probabilities. For a benchmark,
    always supply the frozen validation cuts. Missing scores stay wrong.
    """
    others = [c for c in classes if c != positive]
    if len(classes) != 2 or len(others) != 1:
        raise ValueError("a probability cut needs a binary task with the positive class in it")
    scored = [(_positive_probability(t, positive), t["truth"]) for t in traces
              if t.get("truth") is not None]
    usable = [p for p, _ in scored if p is not None]
    if cuts is None:
        cuts = PROBABILITY_CUTS if legacy_grid else sorted(set(usable))
    rows: list[dict[str, Any]] = []
    meets = operator.gt if legacy_grid else operator.ge
    for cut in cuts:
        pairs = [(_UNANSWERED if p is None else
                  positive if meets(p, cut) else others[0], truth)
                 for p, truth in scored]
        rows.append({"cut": cut, "n_usable": len(usable), "n_traces": len(traces),
                     "unanswered": len(scored) - len(usable),
                     "right": sum(pred == truth for pred, truth in pairs),
                     **label_metrics(pairs, classes)})
    return rows


def pick_cut(curve: Sequence[Mapping[str, Any]], *,
             legacy_grid: bool = False) -> Mapping[str, Any] | None:
    """Apply the direct baseline's validation tie rule, or replay the old grid."""
    rows = [r for r in curve if r.get("accuracy") is not None and r.get("n_usable", 1)]
    if not rows:
        return None
    if not legacy_grid:
        rows.sort(key=lambda r: r["cut"])
        cut = best_cut([r["cut"] for r in rows], [r.get("right", r["accuracy"]) for r in rows])
        return next(r for r in rows if r["cut"] == cut)
    best = max((r["accuracy"], r["macro_f1"] or 0.0) for r in rows)
    tied = [r for r in rows if (r["accuracy"], r["macro_f1"] or 0.0) == best]
    return tied[(len(tied) - 1) // 2]


__all__ = [
    "CONFIDENCE_BANDS",
    "CONFIDENCE_KEYS",
    "DEFAULT_THRESHOLDS",
    "TRACE_SCHEMA",
    "UNSURE_BELOW",
    "aggregate",
    "branch_confidence",
    "build_traces",
    "calibration",
    "cascade_curve",
    "confidence_of",
    "escalation_from_votes",
    "item_trace",
    "label_metrics",
    "load_traces",
    "pick_threshold",
    "PROBABILITY_CUTS",
    "pick_cut",
    "probability_auc",
    "probability_coverage",
    "probability_cut_curve",
    "soft_label_distribution",
    "write_traces",
]
