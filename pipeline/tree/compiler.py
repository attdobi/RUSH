"""Compile historical policy bundles and exchange nested decision trees.

The compiler produces binary questions. The nested format also supports
the direct MNIST choice and any learned binary refinements below it.
Live experiments always create the direct question from the task.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Sequence

from pipeline.tree.drafter import _loads_object, label_leak_reason
from pipeline.tree.model import (
    LEAF,
    NO,
    QUESTION,
    ROOT_ID,
    YES,
    DecisionTree,
    TreeNode,
    child_id,
    normalize_question,
    question_id,
)

COMPILER_SYSTEM_PROMPT = (
    "You are RUSH's policy compiler. Rewrite the supplied policy document as "
    "a binary decision tree that a router model can execute one question at "
    "a time.\n"
    "\n"
    "RULES.\n"
    "- Every internal node asks ONE yes/no question about what is directly "
    "observable in the image. Never ask for the label itself.\n"
    "- Every leaf carries exactly one label from the allowed classes.\n"
    "- Use only rules and cues that the policy document states. Do not add "
    "knowledge of your own and do not invent thresholds the text lacks.\n"
    "- Put the most decisive, most reliably answerable question first. Keep "
    "the tree at most {max_depth} questions deep with at most {max_leaves} "
    "leaves. Prefer a small tree that captures the main decision procedure "
    "over a large one that encodes every exception.\n"
    "- Where the policy names a default for insufficient evidence, make that "
    "the label of the leaf reached when every cue is answered no.\n"
    "- Do not ask the same question twice on one path.\n"
    "\n"
    "Return JSON only, no prose and no markdown fences. A node is either\n"
    "  {{\"question\": \"...?\", \"yes\": <node>, \"no\": <node>}}\n"
    "or\n"
    "  {{\"label\": \"<one of the allowed classes>\"}}\n"
    "and the reply is {{\"tree\": <node>}}."
)


def build_compile_messages(
    *,
    policy_markdown: str,
    area: str,
    classes: Sequence[str],
    max_depth: int,
    max_leaves: int,
) -> list[dict[str, Any]]:
    """The compiler packet: the policy bundle and the allowed classes only."""
    payload = {
        "task": "Compile this policy document into a binary decision tree.",
        "area": area,
        "allowed_classes": list(classes),
        "max_depth": max_depth,
        "max_leaves": max_leaves,
        "policy_markdown": policy_markdown,
    }
    return [
        {
            "role": "system",
            "content": COMPILER_SYSTEM_PROMPT.format(
                max_depth=max_depth, max_leaves=max_leaves
            ),
        },
        {"role": "user", "content": json.dumps(payload, indent=2)},
    ]


def tree_from_nested(
    nested: Mapping[str, Any],
    *,
    area: str,
    classes: Sequence[str],
    version: str = "t0",
    max_depth: int | None = None,
    max_leaves: int | None = None,
    allow_label_questions: bool = False,
    meta: Mapping[str, Any] | None = None,
) -> DecisionTree:
    """Build a :class:`DecisionTree` from nested question nodes.

    The only ten-way node is the digit root. Below it the usual label-leak
    and size constraints apply to all refinements.
    """
    class_set = {str(c) for c in classes}
    nodes: dict[str, TreeNode] = {}

    def _visit(raw: Any, node_id: str) -> None:
        if not isinstance(raw, Mapping):
            raise ValueError(f"node {node_id} is not an object")
        if "options" in raw or "children" in raw:
            children = raw.get("children")
            if (node_id != ROOT_ID or set(raw) != {"question", "options", "children"}
                    or not isinstance(raw["question"], str) or raw["options"] != list(classes)
                    or not isinstance(children, Mapping) or set(children) != class_set):
                raise ValueError("expected one digit root with one child for each option")
            root = DecisionTree.digit_root(area=area, classes=classes, question=raw["question"])
            nodes[ROOT_ID] = root.node(ROOT_ID)
            for digit in nodes[ROOT_ID].options:
                child = child_id(ROOT_ID, digit)
                _visit(children[digit], child)
                if not nodes[child].is_leaf:
                    nodes[child].label = digit
            return
        if "question" in raw:
            text = normalize_question(str(raw.get("question") or ""))
            if not text:
                raise ValueError(f"node {node_id} has an empty question")
            if not text.endswith("?"):
                text += "?"
            if not allow_label_questions:
                leak = label_leak_reason(text, area=area, classes=list(classes))
                if leak:
                    raise ValueError(f"node {node_id} {leak}: {text!r}")
            if "yes" not in raw or "no" not in raw:
                raise ValueError(f"question node {node_id} needs both 'yes' and 'no'")
            default = str(raw.get("default") or NO).strip().lower()
            if default not in {YES, NO}:
                raise ValueError(f"node {node_id} has a bad default {default!r}")
            nodes[node_id] = TreeNode(
                node_id=node_id, kind=QUESTION, question=text,
                question_id=question_id(text), default_branch=default,
                provenance={"source": "compiled"},
            )
            _visit(raw["yes"], child_id(node_id, YES))
            _visit(raw["no"], child_id(node_id, NO))
            return
        label = str(raw.get("label") if raw.get("label") is not None else "").strip()
        if label not in class_set:
            raise ValueError(
                f"leaf {node_id} has label {label!r}; allowed: {sorted(class_set)}"
            )
        nodes[node_id] = TreeNode(
            node_id=node_id, kind=LEAF, label=label, provenance={"source": "compiled"}
        )

    _visit(nested, ROOT_ID)
    tree = DecisionTree(area=area, classes=classes, nodes=nodes, version=version, meta=meta)
    if max_depth is not None and tree.max_depth > max_depth:
        raise ValueError(f"tree is {tree.max_depth} questions deep (limit {max_depth})")
    if max_leaves is not None and tree.n_leaves > max_leaves:
        raise ValueError(f"tree has {tree.n_leaves} leaves (limit {max_leaves})")
    return tree


def parse_compiled_tree(raw: str, **kwargs: Any) -> DecisionTree:
    """Parse the compiler's reply (``{"tree": <node>}`` or a bare node)."""
    obj = _loads_object(raw)
    nested = obj.get("tree", obj) if isinstance(obj, dict) else obj
    if isinstance(nested, Mapping) and "options" in nested:
        raise ValueError("the compiler can only propose binary questions")
    return tree_from_nested(nested, **kwargs)


def tree_to_nested(tree: DecisionTree) -> dict[str, Any]:
    """Inverse of :func:`tree_from_nested` (handy for hand-editing a seed)."""

    def _node(node_id: str) -> dict[str, Any]:
        node = tree.node(node_id)
        if node.is_leaf:
            return {"label": node.label}
        if node.options:
            return {
                "question": node.question,
                "options": list(node.options),
                "children": {b: _node(child_id(node_id, b)) for b in node.options},
            }
        return {
            "question": node.question,
            "default": node.default_branch,
            "yes": _node(child_id(node_id, YES)),
            "no": _node(child_id(node_id, NO)),
        }

    return _node(ROOT_ID)


def fake_compiler(classes: Sequence[str]) -> Callable[..., str]:
    """Offline compiler: a stump on the first class (no model called)."""

    def _chat(messages: list[dict[str, Any]], **_: Any) -> str:
        return json.dumps({"tree": {"label": str(classes[0])}})

    return _chat


__all__ = [
    "COMPILER_SYSTEM_PROMPT",
    "build_compile_messages",
    "fake_compiler",
    "parse_compiled_tree",
    "tree_from_nested",
    "tree_to_nested",
]
