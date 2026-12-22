"""Many trees, merged: does tree growth converge to the same rules?

Compare the rules and paths learned under different training orders,
then evaluate a single tree merged from those runs.

The trees are grown independently (``scripts/run_tree_forest.py`` runs the
tree arm once per seed: the seed changes the order of training batches, the
drafter's examples and the chance test's shuffles). Nothing passes from one
tree to the next, so any agreement between them is the method's, not
leakage. Afterwards every question of every tree is answered on the same
images (one call per image and judge), and this module, without any model
call:

* groups questions into **rules** by what the judges answered, not by
  wording: two questions are the same rule when their answers agree on at
  least 90% of the (image, judge) samples both have, or the same rule
  inverted when they disagree on 90% (:func:`equivalence_clusters`);
* measures **convergence** across the trees: how many rules recur, rule-set
  overlap, and how often two trees decide a benchmark sample the same way and
  by the same path (:func:`convergence`);
* builds the **deterministic merge**: one tree fit greedily (Gini, the same
  depth, leaf and chance limits as the arm) over all the trees' questions on
  the training images (:func:`fit_tree`);
* builds and parses the **high-reasoning merge**: one drafter call that sees
  every tree, the rules and their training numbers, and writes one tree from
  those questions only (:func:`merge_messages`, :func:`parse_merge`), so it
  needs no new answers;
* scores every tree and merge on the validation (gate) and benchmark (test)
  images, and gates each merge against the best single tree with the arm's
  own recall/FPR rule (:func:`gate_verdict`).
"""
from __future__ import annotations

import itertools
import json
import re
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable, Mapping, Sequence

from pipeline import experiment as exp
from pipeline.tree import growth
from pipeline.tree.model import NO, YES, Decision, DecisionTree

EQUIV_MIN_AGREEMENT = 0.9
EQUIV_MIN_OVERLAP = 20       # (image, judge) samples both questions answered

Answers = Mapping[tuple[str, str], Mapping[str, str]]   # (image, judge) -> {qid: answer}


# ---------------------------------------------------------------------------
# Questions and rules


def union_questions(trees: Mapping[str, DecisionTree]) -> dict[str, str]:
    """``{question_id: text}`` over every tree, in tree order."""
    out: dict[str, str] = {}
    for tree in trees.values():
        for node in tree.question_nodes():
            out.setdefault(str(node.question_id), str(node.question))
    return out


def digit_seed(trees: Mapping[str, DecisionTree]) -> DecisionTree | None:
    """Recover the common direct choice without transferring any learned splits."""
    digit_trees = [t for t in trees.values() if t.node("r").options]
    if not digit_trees:
        return None
    first = digit_trees[0]
    root = first.node("r")
    if len(digit_trees) != len(trees) or any(
            t.area != first.area or t.node("r").question != root.question for t in digit_trees):
        raise ValueError("A digit forest requires the same direct choice in every tree")
    return DecisionTree.digit_root(area=first.area, classes=first.classes,
                                   question=str(root.question), meta={"init": "simple_prompt"})


def equivalence_clusters(
    question_ids: Sequence[str],
    answers: Answers,
    *,
    min_agreement: float = EQUIV_MIN_AGREEMENT,
    min_overlap: int = EQUIV_MIN_OVERLAP,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Group questions that the judges answer alike into rules.

    Returns ``(rule_of, pairs)``. ``rule_of[qid]`` is ``{"rule": "R1",
    "sign": +1 or -1}``: sign -1 means the question is the rule asked the
    other way round (yes where the rule's first question says no). ``pairs``
    lists every pair with enough overlap and its agreement share.
    """
    ids = list(dict.fromkeys(question_ids))
    parent = {q: q for q in ids}
    flip = {q: 1 for q in ids}          # sign relative to the parent

    def _find(q: str) -> tuple[str, int]:
        sign = 1
        while parent[q] != q:
            sign *= flip[q]
            q = parent[q]
        return q, sign

    pairs: list[dict[str, Any]] = []
    for a, b in itertools.combinations(ids, 2):
        same = differ = 0
        for by_q in answers.values():
            x, y = by_q.get(a), by_q.get(b)
            if x in (YES, NO) and y in (YES, NO):
                if x == y:
                    same += 1
                else:
                    differ += 1
        n = same + differ
        if n < min_overlap:
            continue
        share = same / n
        pairs.append({"a": a, "b": b, "n": n, "agreement": round(share, 4)})
        sign = 1 if share >= min_agreement else (-1 if share <= 1 - min_agreement else 0)
        if not sign:
            continue
        ra, sa = _find(a)
        rb, sb = _find(b)
        if ra != rb:
            parent[rb] = ra
            flip[rb] = sa * sb * sign
    roots: dict[str, str] = {}
    rule_of: dict[str, dict[str, Any]] = {}
    for q in ids:
        root, sign = _find(q)
        roots.setdefault(root, f"R{len(roots) + 1}")
        rule_of[q] = {"rule": roots[root], "sign": sign}
    return rule_of, pairs


# ---------------------------------------------------------------------------
# Deciding and scoring from cached answers


def decide(tree: DecisionTree, image_ids: Iterable[str], models: Sequence[str],
           truth: Mapping[str, str], answers: Answers) -> dict[tuple[str, str], Decision]:
    samples = growth.make_samples(image_ids, models, truth)
    return growth.route(tree, samples, answers)


def score(decisions: Mapping[tuple[str, str], Decision], truth: Mapping[str, str], *,
          task: Any) -> dict[str, Any]:
    """Accuracy over samples, and the gate's recall and FPR (every item)."""
    votes = growth.votes_from_decisions(decisions)
    ids = sorted({image_id for image_id, _ in decisions})
    sub = {i: truth[i] for i in ids}
    cmp = exp.gate_comparison(votes, votes, sub, task=task, basis="all")
    n = len(decisions)
    unanswered = sum(bool(d.n_defaulted) for d in decisions.values())
    per_model: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for (image_id, model_id), d in decisions.items():
        per_model[model_id][0] += int(not d.n_defaulted and d.label == truth[image_id])
        per_model[model_id][1] += 1
    right = sum(r for r, _ in per_model.values())
    return {
        "n_samples": n,
        "unanswered": unanswered,
        "coverage": round(1 - unanswered / n, 4) if n else None,
        "accuracy": round(right / n, 4) if n else None,
        "accuracy_by_judge": {m: round(r / t, 4) for m, (r, t) in sorted(per_model.items())},
        "recall": cmp.get("recall_before"),
        "fpr": cmp.get("fpr_before"),
        "mean_path_length": (round(sum(d.depth for d in decisions.values()) / n, 3)
                             if n else None),
    }


def gate_verdict(
    candidate: Mapping[tuple[str, str], Decision],
    incumbent: Mapping[tuple[str, str], Decision],
    truth: Mapping[str, str],
    *,
    task: Any,
    baseline: Mapping[tuple[str, str], Decision] | None = None,
    recall_tol: float = exp.DEFAULT_GATE_RECALL_TOL,
    fpr_tol: float = exp.DEFAULT_GATE_FPR_TOL,
    min_items: int = exp.DEFAULT_GATE_MIN_ITEMS,
    flip_alpha: float = exp.DEFAULT_GATE_FLIP_ALPHA,
) -> dict[str, Any]:
    """The arm's hard recall/FPR rule: ``candidate`` against ``incumbent`` on
    the same gate images (no re-asks; the answers are fixed)."""
    ids = sorted({image_id for image_id, _ in candidate})
    sub = {i: truth[i] for i in ids}
    cmp = exp.gate_comparison(growth.votes_from_decisions(incumbent),
                              growth.votes_from_decisions(candidate), sub,
                              task=task, basis="all")
    anchor = cmp if baseline is None else exp.gate_comparison(
        growth.votes_from_decisions(baseline), growth.votes_from_decisions(candidate),
        sub, task=task, basis="all")
    rule = exp.recall_fpr_rule(cmp, recall_tol=recall_tol, fpr_tol=fpr_tol,
                               min_items=min_items, anchor=anchor, flip_alpha=flip_alpha)
    return {
        "pass": bool(rule.get("pass")),
        "recall_before": cmp.get("recall_before"), "recall_after": cmp.get("recall_after"),
        "fpr_before": cmp.get("fpr_before"), "fpr_after": cmp.get("fpr_after"),
        "flips": cmp.get("flips"),
        "reason": rule.get("reason"),
    }


# ---------------------------------------------------------------------------
# Convergence


def _path_key(decision: Decision, rule_of: Mapping[str, Mapping[str, Any]]) -> tuple:
    """A decision path as rules and branches, with inverted questions turned
    round, so two trees asking the same rule in other words match."""
    out = []
    for step in decision.path:
        rule = rule_of.get(step.question_id, {"rule": step.question_id, "sign": 1})
        branch = step.branch
        if rule["sign"] < 0:
            branch = NO if branch == YES else YES
        out.append((rule["rule"], branch))
    return tuple(out)


def convergence(
    trees: Mapping[str, DecisionTree],
    decisions: Mapping[str, Mapping[tuple[str, str], Decision]],
    rule_of: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """How alike the trees are: rules, decisions and paths.

    ``decisions`` holds each tree's decisions on one common sample set (the
    benchmark). Pairwise numbers are averaged over every pair of trees.
    """
    names = list(trees)
    # Every MNIST tree must ask the identical first question. Counting it
    # would give perfect rule overlap even when no split survived.
    learned = {n: [q for q in trees[n].question_nodes() if not q.options] for n in names}
    rules = {n: {rule_of[str(q.question_id)]["rule"] for q in learned[n]}
             for n in names}
    use = Counter(r for n in names for r in rules[n])
    roots = {n: (rule_of[str(trees[n].node("r").question_id)]["rule"]
                 if not trees[n].node("r").options and not trees[n].node("r").is_leaf
                 else None) for n in names}
    n_questions = sum(len(learned[n]) for n in names)
    recurring_q = sum(1 for n in names for q in learned[n]
                      if use[rule_of[str(q.question_id)]["rule"]] >= 2)
    pair_rows = []
    for a, b in itertools.combinations(names, 2):
        common = set(decisions[a]) & set(decisions[b])
        same_label = sum(1 for s in common if decisions[a][s].label == decisions[b][s].label)
        same_path = sum(1 for s in common
                        if _path_key(decisions[a][s], rule_of)
                        == _path_key(decisions[b][s], rule_of))
        union = rules[a] | rules[b]
        pair_rows.append({
            "a": a, "b": b,
            "rule_jaccard": round(len(rules[a] & rules[b]) / len(union), 4) if union else None,
            "decision_agreement": round(same_label / len(common), 4) if common else None,
            "path_agreement": round(same_path / len(common), 4) if common else None,
            "same_root_rule": (None if trees[a].node("r").options or trees[b].node("r").options
                               else roots[a] is not None and roots[a] == roots[b]),
        })

    def _mean(key: str) -> float | None:
        vals = [r[key] for r in pair_rows if r[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "n_trees": len(names),
        "n_questions": n_questions,
        "n_rules": len(use),
        "rules_by_trees_using": dict(sorted(Counter(use.values()).items())),
        "recurring_question_share": (round(recurring_q / n_questions, 4)
                                     if n_questions else None),
        "rules_in_every_tree": sorted(r for r, c in use.items() if c == len(names)),
        "root_rules": roots,
        "mean_rule_jaccard": _mean("rule_jaccard"),
        "mean_decision_agreement": _mean("decision_agreement"),
        "mean_path_agreement": _mean("path_agreement"),
        "same_root_share": _mean("same_root_rule"),
        "pairs": pair_rows,
    }


# ---------------------------------------------------------------------------
# Deterministic merge


def fit_tree(
    questions: Mapping[str, str],
    image_ids: Sequence[str],
    models: Sequence[str],
    truth: Mapping[str, str],
    answers: Answers,
    *,
    area: str,
    classes: Sequence[str],
    criterion: str = "gini",
    max_depth: int = 4,
    max_leaves: int = 8,
    min_leaf: int = 3,
    min_gain: float = 0.01,
    alpha: float = 0.05,
    permutations: int = growth.DEFAULT_PERMUTATIONS,
    seed: str = "merge",
    version: str = "m-fit",
    digit_root: DecisionTree | None = None,
) -> tuple[DecisionTree, list[dict[str, Any]]]:
    """One tree fit greedily over ``questions`` from cached answers.

    Starts from the direct digit choice or a training majority leaf, then repeatedly
    splits the leaf with the most training errors by the question with the
    largest impurity decrease that passes the arm's own split guards (minimum
    leaf size, minimum gain, children labelled differently, the chance test
    over every question tried there), until no leaf can be split or the
    depth or leaf budget is used. Returns the tree and one row per split.
    """
    samples = growth.make_samples(image_ids, models, truth)
    if digit_root is not None:
        root = digit_root.node("r")
        if not root.options or digit_root.area != area or root.options != tuple(classes):
            raise ValueError("Incompatible digit seed for this merge")
        tree = DecisionTree.digit_root(area=area, classes=classes, question=str(root.question),
                                       version=version, meta={"init": "merge_fit"})
        if tree.max_depth > max_depth or tree.n_leaves > max_leaves:
            raise ValueError("The digit question requires depth one and ten leaves")
    else:
        counts = Counter(s.truth for s in samples)
        label = growth.majority_label(counts, classes=classes)
        tree = DecisionTree.stump(area=area, classes=classes, label=label, version=version,
                                  meta={"init": "merge_fit"})
    log: list[dict[str, Any]] = []
    blocked: set[str] = set()
    while tree.n_leaves < max_leaves:
        routed = growth.route(tree, samples, answers)
        members: dict[str, list[growth.Sample]] = defaultdict(list)
        for s in samples:
            members[routed[s.pair].leaf_id].append(s)
        order = sorted(
            (leaf for leaf in members if leaf not in blocked
             and len(tree.path_to(leaf)) < max_depth),
            key=lambda leaf: (-sum(1 for s in members[leaf]
                                   if s.truth != tree.node(leaf).label), leaf))
        grown = False
        for leaf in order:
            on_path = {str(n.question_id) for n, _ in tree.path_to(leaf)}
            options = [q for q in questions if q not in on_path]
            evals = []
            for qid in options:
                pair_answers = {s.pair: (answers.get(s.pair) or {}).get(qid)
                                for s in members[leaf]}
                evals.append(growth.evaluate_split(
                    questions[qid], members[leaf], pair_answers, leaf_id=leaf,
                    classes=classes, leaf_label=str(tree.node(leaf).label),
                    n_models=len(models), criterion=criterion, min_leaf=min_leaf,
                    min_gain=min_gain, alpha=alpha, n_candidates=max(1, len(options)),
                    n_permutations=permutations, seed=seed))
            best = growth.choose_best(evals)
            if best is None:
                blocked.add(leaf)
                continue
            tree = growth.apply_split(tree, best, version=version,
                                      provenance={"merge": "fit"})
            log.append({"leaf_id": leaf, "question": best.question, "gain": best.gain,
                        "p_value": best.p_value, "yes_label": best.yes_label,
                        "no_label": best.no_label})
            grown = True
            break
        if not grown:
            break
    return tree, log


# ---------------------------------------------------------------------------
# High-reasoning merge

MERGE_SYSTEM_PROMPT = (
    "You are RUSH's tree merger. Several decision trees were grown "
    "independently for the same task, each from a different order of the same "
    "training images. Each internal node asks one yes/no question about what "
    "is visible in an image; each leaf gives a label. Write ONE tree that "
    "keeps what the trees agree on and is as accurate as possible.\n"
    "Rules:\n"
    "- Use only question ids from the `questions` table. Do not invent or "
    "reword questions: every answer is already measured for those ids.\n"
    "- `rule` groups questions the judges answer alike (sign -1: the same "
    "rule asked the other way round). Prefer rules several trees use and "
    "questions with clear training numbers; do not use two questions of one "
    "rule on one path.\n"
    "- At most {max_depth} questions on any path and at most {max_leaves} "
    "leaves. Labels must be one of {classes}.\n"
    "- `yes_counts` / `no_counts` are the training images (summed over "
    "judges) per class for which the judges answered yes / no.\n"
    "Reply with JSON only: {{\"tree\": NODE, \"rationale\": \"...\"}} where "
    "NODE is either {{\"label\": \"<class>\"}} or {{\"question_id\": \"<id>\", "
    "\"yes\": NODE, \"no\": NODE}}."
)


def _nested(tree: DecisionTree, node_id: str = "r") -> dict[str, Any]:
    node = tree.node(node_id)
    if node.is_leaf:
        return {"label": node.label}
    return {"question_id": node.question_id, "question": node.question,
            "yes": _nested(tree, f"{node_id}.y"), "no": _nested(tree, f"{node_id}.n")}


def question_table(questions: Mapping[str, str], rule_of: Mapping[str, Mapping[str, Any]],
                   trees: Mapping[str, DecisionTree], answers: Answers,
                   truth: Mapping[str, str], image_ids: Iterable[str]) -> list[dict[str, Any]]:
    """Per question: text, rule, trees using it, and training yes/no counts per class."""
    keep = set(image_ids)
    used = {q: [n for n, t in trees.items() if q in t.questions()] for q in questions}
    rows = []
    for qid, text in questions.items():
        yes: Counter[str] = Counter()
        no: Counter[str] = Counter()
        for (image_id, _model), by_q in answers.items():
            if image_id not in keep:
                continue
            a = by_q.get(qid)
            if a == YES:
                yes[truth[image_id]] += 1
            elif a == NO:
                no[truth[image_id]] += 1
        rows.append({"question_id": qid, "question": text, **rule_of.get(qid, {}),
                     "trees": used[qid], "yes_counts": dict(sorted(yes.items())),
                     "no_counts": dict(sorted(no.items()))})
    return rows


def merge_messages(trees: Mapping[str, DecisionTree], table: Sequence[Mapping[str, Any]], *,
                   classes: Sequence[str], max_depth: int, max_leaves: int,
                   scores: Mapping[str, Mapping[str, Any]] | None = None,
                   ) -> list[dict[str, Any]]:
    system = MERGE_SYSTEM_PROMPT.format(max_depth=max_depth, max_leaves=max_leaves,
                                        classes=list(classes))
    payload = {
        "task": "Merge these trees into one.",
        "classes": list(classes),
        "budget": {"max_depth": max_depth, "max_leaves": max_leaves},
        "trees": [{"name": n, "tree": _nested(t),
                   **({"validation_score": dict(scores[n])} if scores and n in scores else {})}
                  for n, t in trees.items()],
        "questions": [dict(r) for r in table],
    }
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, indent=1)}]


def _json_object(raw: str) -> Any:
    text = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def tree_from_spec(spec: Mapping[str, Any], *, questions: Mapping[str, str], area: str,
                   classes: Sequence[str], max_depth: int, max_leaves: int,
                   version: str = "m-llm") -> DecisionTree:
    """Build a tree from a nested spec, checking ids, labels and budget."""
    classes = [str(c) for c in classes]

    def _label(node: Mapping[str, Any]) -> str:
        label = str(node.get("label"))
        if label not in classes:
            raise ValueError(f"unknown label {label!r}")
        return label

    def _first_label(node: Mapping[str, Any]) -> str:
        while "label" not in node:
            child = node.get("no")
            if not isinstance(child, Mapping):
                raise ValueError("a question node needs yes and no children")
            node = child
        return _label(node)

    tree = DecisionTree.stump(area=area, classes=classes, label=_first_label(spec),
                              version=version, meta={"init": "merge_llm"})

    def _grow(node: Mapping[str, Any], node_id: str, depth: int) -> None:
        nonlocal tree
        if "label" in node:
            return
        qid = str(node.get("question_id"))
        if qid not in questions:
            raise ValueError(f"question id {qid!r} is not in the table")
        if depth >= max_depth:
            raise ValueError(f"deeper than {max_depth} questions")
        yes, no = node.get("yes"), node.get("no")
        if not isinstance(yes, Mapping) or not isinstance(no, Mapping):
            raise ValueError("a question node needs yes and no children")
        tree = tree.split_leaf(node_id, question=questions[qid], yes_label=_first_label(yes),
                               no_label=_first_label(no), version=version,
                               provenance={"merge": "llm"})
        _grow(yes, f"{node_id}.y", depth + 1)
        _grow(no, f"{node_id}.n", depth + 1)

    _grow(spec, "r", 0)
    if tree.n_leaves > max_leaves:
        raise ValueError(f"{tree.n_leaves} leaves, more than {max_leaves}")
    return tree


def parse_merge(raw: str, **kwargs: Any) -> tuple[DecisionTree, str]:
    obj = _json_object(raw)
    if not isinstance(obj, Mapping) or not isinstance(obj.get("tree"), Mapping):
        raise ValueError("reply needs a top-level 'tree' object")
    return tree_from_spec(obj["tree"], **kwargs), str(obj.get("rationale") or "")


def fake_merge_chat(trees: Mapping[str, DecisionTree]) -> Callable[..., str]:
    """Offline stand-in: returns the first tree unchanged (no model call)."""
    first = next(iter(trees.values()))

    def _chat(messages: Sequence[Mapping[str, Any]], **_: Any) -> str:
        return json.dumps({"tree": _strip(_nested(first)), "rationale": "offline fake"})

    return _chat


def _strip(node: Mapping[str, Any]) -> dict[str, Any]:
    if "label" in node:
        return {"label": node["label"]}
    return {"question_id": node["question_id"], "yes": _strip(node["yes"]),
            "no": _strip(node["no"])}


__all__ = [
    "EQUIV_MIN_AGREEMENT",
    "convergence",
    "decide",
    "digit_seed",
    "equivalence_clusters",
    "fake_merge_chat",
    "fit_tree",
    "gate_verdict",
    "merge_messages",
    "parse_merge",
    "question_table",
    "score",
    "tree_from_spec",
    "union_questions",
]
