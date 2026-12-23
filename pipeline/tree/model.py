"""A decision tree of binary splits with an optional ten-way digit root.

A :class:`DecisionTree` is the tree arm's whole policy document. MNIST
can begin with the direct digit choice. Learned splits ask yes/no
questions. Each leaf assigns a label. A decision depends only on the answers:

    label = tree.decide({root_id: "9", split_id: "yes"}).label

Nothing in this module calls a model. The answers come from a router
(:mod:`pipeline.tree.answers`); given the same answers the same tree always
returns the same leaf, which is the determinism the knowledge-graph arm cannot
offer (there a judge re-reads the whole bundle and decides holistically).

Node ids are path-shaped and therefore stable under growth: the root is
``r``. Its digit children are ``r.0`` through ``r.9``. The yes/no children
of node ``x`` are ``x.y`` and ``x.n``. Splitting
leaf ``r.y`` turns it into a question node with the same id and adds the
leaves ``r.y.y`` and ``r.y.n``. No other node moves, so a split can only
change decisions for items that used to stop at the split leaf.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from pipeline.scoring._common import ABSTAIN

SCHEMA = "rush-policy-tree/1"
YES = "yes"
NO = "no"
UNKNOWN = "unknown"
BRANCHES: tuple[str, str] = (YES, NO)
ROOT_ID = "r"
QUESTION = "question"
LEAF = "leaf"

_DIGITS = tuple(str(n) for n in range(10))
_NODE_ID_RE = re.compile(r"r(?:\.[0-9])?(?:\.[yn])*")
_WS_RE = re.compile(r"\s+")


def normalize_question(text: str) -> str:
    """Canonical question text: trimmed, single-spaced."""
    return _WS_RE.sub(" ", str(text or "")).strip()


def question_id(text: str) -> str:
    """Stable id for a question: a hash of its normalized, lower-cased text.

    The id is the answer-cache key, so two nodes that ask the same thing share
    one answer per (item, router) and are never billed twice.
    """
    digest = hashlib.sha256(normalize_question(text).lower().encode("utf-8")).hexdigest()
    return f"q_{digest[:12]}"


def choice_question_id(text: str, options: Iterable[str]) -> str:
    """Separate a choice from any predicate with identical wording."""
    key = json.dumps([normalize_question(text).lower(), list(options)], separators=(",", ":"))
    return "c_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def normalize_answer(value: Any) -> str:
    """Coerce a router's raw answer to ``yes`` / ``no`` / ``unknown``."""
    if isinstance(value, bool):
        return YES if value else NO
    text = str(value if value is not None else "").strip().lower()
    if text in {"yes", "y", "true", "1"}:
        return YES
    if text in {"no", "n", "false", "0"}:
        return NO
    return UNKNOWN


def child_id(node_id: str, branch: str) -> str:
    if node_id == ROOT_ID and branch in _DIGITS:
        return f"{node_id}.{branch}"
    if branch not in BRANCHES:
        raise ValueError(f"invalid branch {branch!r} at node {node_id}")
    return f"{node_id}.{'y' if branch == YES else 'n'}"


def parent_id(node_id: str) -> str | None:
    return node_id.rsplit(".", 1)[0] if "." in node_id else None


def depth_of(node_id: str) -> int:
    """Number of questions answered before reaching ``node_id`` (root = 0)."""
    return node_id.count(".")


@dataclass
class TreeNode:
    """One node. ``label`` is the leaf's label; on a question node it keeps the
    label the node carried before it was split (an audit trail, and the label
    a pruned subtree collapses back to)."""

    node_id: str
    kind: str
    label: str | None = None
    question: str | None = None
    question_id: str | None = None
    # Only binary splits have a fallback. A missing digit must stop scoring.
    default_branch: str | None = NO
    stats: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    options: tuple[str, ...] = ()

    @property
    def is_leaf(self) -> bool:
        return self.kind == LEAF

    @property
    def branches(self) -> tuple[str, ...]:
        return () if self.is_leaf else self.options or BRANCHES

    def route(self, raw: Any) -> tuple[str, str]:
        """Return the recorded answer and branch, keeping '0' and '1' literal."""
        if self.is_leaf:
            raise ValueError(f"node {self.node_id} is a leaf")
        if self.options:
            if not isinstance(raw, str) or raw not in self.options:
                raise ValueError(f"missing or invalid digit choice at node {self.node_id}")
            return raw, raw
        answer = normalize_answer(raw)
        return answer, str(self.default_branch) if answer == UNKNOWN else answer

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"node_id": self.node_id, "kind": self.kind, "label": self.label}
        if self.kind == QUESTION:
            out.update(question=self.question, question_id=self.question_id)
            if self.options:
                out["options"] = list(self.options)
            else:
                out["default_branch"] = self.default_branch
        if self.stats:
            out["stats"] = self.stats
        if self.provenance:
            out["provenance"] = self.provenance
        return out


@dataclass(frozen=True)
class PathStep:
    node_id: str
    question_id: str
    answer: str       # what the router said: digit or yes / no / unknown
    branch: str       # the branch taken: digit or yes / no ("" if none was)
    defaulted: bool   # True when ``answer`` was unknown and the default applied


@dataclass(frozen=True)
class Decision:
    label: str
    leaf_id: str
    path: tuple[PathStep, ...]

    @property
    def n_defaulted(self) -> int:
        return sum(1 for step in self.path if step.defaulted)

    @property
    def depth(self) -> int:
        return len(self.path)


class DecisionTree:
    """A decision-tree policy over a closed label vocabulary."""

    def __init__(
        self,
        *,
        area: str,
        classes: Iterable[str],
        nodes: Mapping[str, TreeNode],
        version: str = "t0",
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.area = area
        self.classes: tuple[str, ...] = tuple(str(c) for c in classes)
        self.nodes: dict[str, TreeNode] = dict(nodes)
        self.version = version
        self.meta: dict[str, Any] = dict(meta or {})
        self.validate()

    # ------------------------------------------------------------------
    # Construction

    @classmethod
    def stump(
        cls, *, area: str, classes: Iterable[str], label: str, version: str = "t0",
        meta: Mapping[str, Any] | None = None,
    ) -> "DecisionTree":
        """The cold-start tree: one leaf, no questions, one constant label."""
        return cls(
            area=area,
            classes=classes,
            nodes={ROOT_ID: TreeNode(node_id=ROOT_ID, kind=LEAF, label=str(label))},
            version=version,
            meta=meta,
        )

    @classmethod
    def digit_root(
        cls, *, area: str, classes: Iterable[str], question: str, version: str = "t0",
        meta: Mapping[str, Any] | None = None,
    ) -> "DecisionTree":
        """The direct digit control, one question and ten unchanged answers."""
        text = normalize_question(question)
        root = TreeNode(
            node_id=ROOT_ID, kind=QUESTION, question=text, options=_DIGITS,
            question_id=choice_question_id(text, _DIGITS), default_branch=None,
        )
        nodes = {ROOT_ID: root}
        for digit in root.options:
            nid = child_id(ROOT_ID, digit)
            nodes[nid] = TreeNode(node_id=nid, kind=LEAF, label=digit)
        return cls(area=area, classes=classes, nodes=nodes, version=version, meta=meta)

    def copy(self) -> "DecisionTree":
        return DecisionTree(
            area=self.area,
            classes=self.classes,
            nodes={nid: copy.deepcopy(node) for nid, node in self.nodes.items()},
            version=self.version,
            meta=copy.deepcopy(self.meta),
        )

    # ------------------------------------------------------------------
    # Structure

    def node(self, node_id: str) -> TreeNode:
        try:
            return self.nodes[node_id]
        except KeyError as exc:
            raise KeyError(f"no such tree node: {node_id!r}") from exc

    def leaves(self) -> list[TreeNode]:
        return [self.nodes[nid] for nid in sorted(self.nodes) if self.nodes[nid].is_leaf]

    def question_nodes(self) -> list[TreeNode]:
        """Question nodes in breadth-first order (depth, then id)."""
        ids = [nid for nid, node in self.nodes.items() if not node.is_leaf]
        return [self.nodes[nid] for nid in sorted(ids, key=lambda n: (depth_of(n), n))]

    def questions(self) -> dict[str, str]:
        """``{question_id: text}`` for every distinct question in the tree."""
        return {str(n.question_id): str(n.question) for n in self.question_nodes()}

    @property
    def n_leaves(self) -> int:
        return sum(1 for node in self.nodes.values() if node.is_leaf)

    @property
    def n_questions(self) -> int:
        return len(self.nodes) - self.n_leaves

    @property
    def max_depth(self) -> int:
        return max(depth_of(nid) for nid in self.nodes)

    def path_to(self, node_id: str) -> list[tuple[TreeNode, str]]:
        """The (question node, branch taken) pairs from the root to ``node_id``."""
        self.node(node_id)
        steps: list[tuple[TreeNode, str]] = []
        parts = node_id.split(".")
        current = ROOT_ID
        for part in parts[1:]:
            steps.append((self.nodes[current], {"y": YES, "n": NO}.get(part, part)))
            current = f"{current}.{part}"
        return steps

    # ------------------------------------------------------------------
    # Deciding (pure)

    def decide(self, answers: Mapping[str, Any]) -> Decision:
        """Walk the tree with answers keyed by question id.

        Missing and unknown binary answers take the default branch. A digit
        root requires one of its explicit options.
        """
        node = self.nodes[ROOT_ID]
        path: list[PathStep] = []
        while not node.is_leaf:
            answer, branch = node.route(answers.get(str(node.question_id)))
            path.append(
                PathStep(
                    node_id=node.node_id,
                    question_id=str(node.question_id),
                    answer=answer,
                    branch=branch,
                    defaulted=answer == UNKNOWN,
                )
            )
            node = self.nodes[child_id(node.node_id, branch)]
        return Decision(label=str(node.label), leaf_id=node.node_id, path=tuple(path))

    def undecided(self) -> Decision:
        """For an image whose digit question got no valid answer. No branch is
        guessed, so it stays at the root, reaches no leaf and has no label."""
        step = PathStep(ROOT_ID, str(self.nodes[ROOT_ID].question_id), UNKNOWN, "", True)
        return Decision(label=ABSTAIN, leaf_id=ROOT_ID, path=(step,))

    def next_question(self, answers: Mapping[str, Any]) -> TreeNode | None:
        """The first question on this item's path that has NO recorded answer.

        A recorded ``unknown`` on a binary question routes by default. A
        malformed digit stops traversal. Neither is re-billed in a loop.
        ``None`` means the item can already be decided.
        """
        node = self.nodes[ROOT_ID]
        while not node.is_leaf:
            qid = str(node.question_id)
            if qid not in answers:
                return node
            _, branch = node.route(answers[qid])
            node = self.nodes[child_id(node.node_id, branch)]
        return None

    # ------------------------------------------------------------------
    # Growth (returns a NEW tree; the receiver is never mutated)

    def split_leaf(
        self,
        leaf_id: str,
        *,
        question: str,
        yes_label: str,
        no_label: str,
        default_branch: str = NO,
        yes_stats: Mapping[str, Any] | None = None,
        no_stats: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        version: str | None = None,
    ) -> "DecisionTree":
        leaf = self.node(leaf_id)
        if not leaf.is_leaf:
            raise ValueError(f"node {leaf_id} is not a leaf")
        text = normalize_question(question)
        if not text:
            raise ValueError("a split needs a non-empty question")
        qid = question_id(text)
        on_path = {str(node.question_id) for node, _ in self.path_to(leaf_id)}
        if qid in on_path:
            raise ValueError(f"question already asked on the path to {leaf_id}: {text!r}")
        if default_branch not in BRANCHES:
            raise ValueError(f"default_branch must be yes or no, got {default_branch!r}")
        grown = self.copy()
        grown.nodes[leaf_id] = TreeNode(
            node_id=leaf_id,
            kind=QUESTION,
            label=leaf.label,
            question=text,
            question_id=qid,
            default_branch=default_branch,
            stats=dict(leaf.stats),
            provenance=dict(provenance or {}),
        )
        for branch, label, stats in ((YES, yes_label, yes_stats), (NO, no_label, no_stats)):
            cid = child_id(leaf_id, branch)
            grown.nodes[cid] = TreeNode(
                node_id=cid, kind=LEAF, label=str(label), stats=dict(stats or {}),
                provenance=dict(provenance or {}),
            )
        if version is not None:
            grown.version = version
        grown.validate()
        return grown

    def collapse(self, node_id: str, *, label: str | None = None,
                 version: str | None = None) -> "DecisionTree":
        """Prune: turn question node ``node_id`` back into a leaf."""
        node = self.node(node_id)
        if node.is_leaf:
            raise ValueError(f"node {node_id} is already a leaf")
        if node.options:
            raise ValueError("cannot prune the direct digit question")
        pruned = self.copy()
        prefix = f"{node_id}."
        for nid in [n for n in pruned.nodes if n.startswith(prefix)]:
            del pruned.nodes[nid]
        pruned.nodes[node_id] = TreeNode(
            node_id=node_id, kind=LEAF, label=str(label if label is not None else node.label),
            stats=dict(node.stats), provenance={**node.provenance, "collapsed": True},
        )
        if version is not None:
            pruned.version = version
        pruned.validate()
        return pruned

    # ------------------------------------------------------------------
    # Validation + identity

    def validate(self) -> None:
        if not self.classes:
            raise ValueError("a tree needs at least one class")
        if ROOT_ID not in self.nodes:
            raise ValueError("tree has no root node 'r'")
        class_set = set(self.classes)
        for nid, node in self.nodes.items():
            if nid != node.node_id or not _NODE_ID_RE.fullmatch(nid):
                raise ValueError(f"malformed node id: {nid!r}")
            parent = parent_id(nid)
            if parent is not None and (parent not in self.nodes or self.nodes[parent].is_leaf):
                raise ValueError(f"node {nid} hangs off a missing or leaf parent")
            if parent == ROOT_ID and bool(self.nodes[ROOT_ID].options) != (nid[-1] in _DIGITS):
                raise ValueError(f"node {nid} does not match the root branches")
            if node.options and (nid != ROOT_ID or node.kind != QUESTION
                                 or node.options != _DIGITS or self.classes != _DIGITS):
                raise ValueError("digit choices require a root question and classes 0 to 9 in order")
            if node.kind == LEAF:
                if node.label not in class_set:
                    raise ValueError(f"leaf {nid} has label {node.label!r} outside {self.classes}")
                if parent == ROOT_ID and self.nodes[ROOT_ID].options and node.label != nid[-1]:
                    raise ValueError(f"direct digit leaf {nid} must preserve the selected digit")
                if any(child_id(nid, b) in self.nodes for b in BRANCHES):
                    raise ValueError(f"leaf {nid} has children")
            elif node.kind == QUESTION:
                if not normalize_question(node.question or ""):
                    raise ValueError(f"question node {nid} has no question text")
                if node.options:
                    if node.default_branch is not None or node.label is not None:
                        raise ValueError("the digit question has no fallback label or default_branch")
                    expected = choice_question_id(node.question, node.options)
                else:
                    if node.default_branch not in BRANCHES:
                        raise ValueError(f"question node {nid} has a bad default_branch")
                    expected = question_id(node.question)
                if node.question_id != expected:
                    raise ValueError(f"question node {nid} has a stale question_id")
                for branch in node.branches:
                    if child_id(nid, branch) not in self.nodes:
                        raise ValueError(f"question node {nid} is missing its {branch} child")
            else:
                raise ValueError(f"node {nid} has unknown kind {node.kind!r}")
        for leaf in self.leaves():
            seen: set[str] = set()
            for node, _ in self.path_to(leaf.node_id):
                if node.question_id in seen:
                    raise ValueError(
                        f"question {node.question_id} repeats on the path to {leaf.node_id}"
                    )
                seen.add(str(node.question_id))

    def structure(self) -> dict[str, Any]:
        """The decision-relevant content only (no stats, provenance, version)."""
        return {
            "schema": SCHEMA,
            "area": self.area,
            "classes": list(self.classes),
            "nodes": {
                nid: (
                    {"leaf": self.nodes[nid].label}
                    if self.nodes[nid].is_leaf
                    else {
                        "q": self.nodes[nid].question,
                        **({"options": list(self.nodes[nid].options)} if self.nodes[nid].options
                           else {"default": self.nodes[nid].default_branch}),
                    }
                )
                for nid in sorted(self.nodes)
            },
        }

    def fingerprint(self) -> str:
        """sha256 over :meth:`structure` — pins the exact decision function."""
        blob = json.dumps(self.structure(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Serialization

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "area": self.area,
            "classes": list(self.classes),
            "version": self.version,
            "fingerprint": self.fingerprint(),
            "n_leaves": self.n_leaves,
            "max_depth": self.max_depth,
            "meta": self.meta,
            "nodes": [self.nodes[nid].to_dict() for nid in sorted(self.nodes)],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DecisionTree":
        if payload.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} document: schema={payload.get('schema')!r}")
        nodes: dict[str, TreeNode] = {}
        for raw in payload.get("nodes") or []:
            kind = raw.get("kind")
            options = raw.get("options", ())
            if not isinstance(options, (tuple, list)):
                raise ValueError("question options must be a list")
            node = TreeNode(
                node_id=str(raw.get("node_id")),
                kind=str(kind),
                label=None if raw.get("label") is None else str(raw.get("label")),
                question=normalize_question(raw["question"]) if raw.get("question") else None,
                question_id=raw.get("question_id"),
                options=tuple(options),
                default_branch=raw.get("default_branch") if options else str(raw.get("default_branch") or NO),
                stats=dict(raw.get("stats") or {}),
                provenance=dict(raw.get("provenance") or {}),
            )
            if node.kind == QUESTION and not node.question_id:
                node.question_id = (choice_question_id(node.question or "", node.options)
                                    if node.options else question_id(node.question or ""))
            if node.node_id in nodes:
                raise ValueError(f"duplicate node id {node.node_id}")
            nodes[node.node_id] = node
        return cls(
            area=str(payload.get("area") or ""),
            classes=payload.get("classes") or (),
            nodes=nodes,
            version=str(payload.get("version") or "t0"),
            meta=payload.get("meta") or {},
        )

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path | str) -> "DecisionTree":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------------
    # The human-readable policy document

    def render_markdown(self) -> str:
        """The tree as one Markdown policy document.

        Byte-deterministic for a given tree, so (version, fingerprint) pins the
        exact prompt when a holistic judge is asked to walk the document
        instead of a router answering node by node.
        """
        lines = [
            "---",
            f"id: {self.area}.tree",
            f"title: {self.area} decision-tree policy",
            "node_type: decision_tree",
            f"version: {self.version}",
            f"fingerprint: {self.fingerprint()}",
            "---",
            f"# {self.area} decision-tree policy ({self.version})",
            "",
            "## Decision procedure",
            "",
            "Start at step `r`. Answer the step's question from what is visible in "
            "the item only, follow the matching branch, and repeat until you reach "
            "a LEAF. The leaf's label is the decision. Cite the leaf id as the "
            "applied node and every step you visited.",
            "",
        ]

        def _walk(node_id: str, indent: int, lead: str) -> None:
            node = self.nodes[node_id]
            pad = "  " * indent
            if node.is_leaf:
                lines.append(f"{pad}- {lead}**`{node_id}`** LEAF: label `{node.label}`")
                return
            instruction = ("(choose one digit from 0 to 9)" if node.options else
                           f"(if unanswerable, follow `{node.default_branch}`)")
            lines.append(f"{pad}- {lead}**`{node_id}`** QUESTION: {node.question} {instruction}")
            for branch in node.branches:
                _walk(child_id(node_id, branch), indent + 1, f"{branch} -> ")

        _walk(ROOT_ID, 0, "")
        lines += ["", "## Leaves", "", "| leaf | label | path |", "| --- | --- | --- |"]
        for leaf in self.leaves():
            path = " ; ".join(
                f"`{node.node_id}`={branch}" for node, branch in self.path_to(leaf.node_id)
            ) or "(root)"
            lines.append(f"| `{leaf.node_id}` | `{leaf.label}` | {path} |")
        return "\n".join(lines) + "\n"

    def write_policy_dir(self, out_dir: Path | str) -> Path:
        """Write ``tree.json`` plus the rendered ``<area>.tree.md``.

        The directory is a valid ``--policy-dir`` for
        ``scripts/run_bulk_labeling.py``, so the existing judge panel can label
        under the tree-shaped document (the "document" execution mode).
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.save(out / "tree.json")
        (out / f"{self.area}.tree.md").write_text(self.render_markdown(), encoding="utf-8")
        return out


__all__ = [
    "SCHEMA",
    "YES",
    "NO",
    "UNKNOWN",
    "BRANCHES",
    "ROOT_ID",
    "QUESTION",
    "LEAF",
    "TreeNode",
    "PathStep",
    "Decision",
    "DecisionTree",
    "normalize_question",
    "normalize_answer",
    "question_id",
    "choice_question_id",
    "child_id",
    "parent_id",
    "depth_of",
]
