"""Route a knowledge-graph policy: send the judge only the nodes that apply.

Attila's step 4 (2026-12-20): a cheap router picks the sub-graph for each
image so the judge's prompt carries fewer input tokens than the full policy.

How it works
    A routing file (``data/policy-routing/<area>.<version>.json``) lists
    ``always`` nodes (the root, the negative class, the generic boundaries)
    and one applicability question per routed node ("Are any hands visible?").
    A router answers every question about one image in one call. A node is
    selected when its answer's P(yes) is at least ``threshold``, or when the
    router could not answer (unknown keeps the node: safety over size). The
    selection is then closed: parents of a selected node up to the root,
    exception children of a selected node, and the targets of the edge types
    the routing file names (``boundary_with``, ``confused_with``). Edges of
    the always-on nodes are not followed: they point at every topic, and
    following them would put the whole policy back.

    A node that has no question and is not ``always`` is kept, unless it is a
    parent whose children are all routed; such a parent comes in through its
    children. New nodes minted by the graph loop therefore stay in the prompt
    until someone writes their question.

The sub-graph is a PROJECTION of the full bundle, like the compressed render
(``pipeline/policy_render.py``): node chunks are kept or dropped whole, in
the bundle's own order, so a node's text never changes.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROUTING_SCHEMA = "rush-policy-routing/1"
DEFAULT_THRESHOLD = 0.2

_MARKER_RE = re.compile(r"^<!-- (?P<name>[^>]+)\.md -->$", re.MULTILINE)
_FIELD_RE = re.compile(r"^(?P<key>id|parent|node_type):\s*(?P<value>.*?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class NodeMeta:
    node_id: str
    parent: str | None
    node_type: str


@dataclass
class Routing:
    area: str
    policy_version: str
    always: tuple[str, ...]
    applies_when: dict[str, str]
    parents_follow: bool = True
    edge_types_followed: tuple[str, ...] = ("boundary_with", "confused_with")
    source: str = ""

    @classmethod
    def load(cls, path: Path) -> "Routing":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != ROUTING_SCHEMA:
            raise ValueError(f"{path}: schema must be {ROUTING_SCHEMA!r}")
        return cls(
            area=str(data["area"]),
            policy_version=str(data["policy_version"]),
            always=tuple(data.get("always") or ()),
            applies_when={str(k): str(v) for k, v in (data.get("applies_when") or {}).items()},
            parents_follow=bool(data.get("parents_follow", True)),
            edge_types_followed=tuple(data.get("edge_types_followed")
                                      or ("boundary_with", "confused_with")),
            source=Path(path).name,
        )


def split_bundle(markdown: str) -> dict[str, str]:
    """``load_policy_markdown`` output -> {node file stem: its chunk}, in order."""
    marks = list(_MARKER_RE.finditer(markdown))
    if not marks:
        raise ValueError("no <!-- node.md --> markers in the policy bundle")
    chunks: dict[str, str] = {}
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(markdown)
        chunks[mark.group("name")] = markdown[mark.start():end].rstrip("\n") + "\n"
    return chunks


def node_meta(chunks: Mapping[str, str]) -> dict[str, NodeMeta]:
    """Parent and node type of every node, read from its frontmatter."""
    out: dict[str, NodeMeta] = {}
    for name, chunk in chunks.items():
        front = chunk.split("---", 2)[1] if chunk.count("---") >= 2 else ""
        fields = {m.group("key"): m.group("value") for m in _FIELD_RE.finditer(front)}
        node_id = fields.get("id") or name
        parent = fields.get("parent") or None
        if parent in {"null", "None", "~", ""}:
            parent = None
        out[node_id] = NodeMeta(node_id=node_id, parent=parent,
                                node_type=fields.get("node_type", ""))
    return out


def load_edges(policy_dir: Path) -> list[dict[str, str]]:
    path = Path(policy_dir) / "edges.json"
    if not path.is_file():
        return []
    return [
        {"source": str(e["source_node_id"]), "target": str(e["target_node_id"]),
         "type": str(e["edge_type"])}
        for e in json.loads(path.read_text(encoding="utf-8"))
    ]


@dataclass
class Selection:
    selected: list[str]
    reasons: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"selected": list(self.selected), "reasons": dict(self.reasons)}


def select_nodes(
    probabilities: Mapping[str, float | None],
    routing: Routing,
    meta: Mapping[str, NodeMeta],
    edges: Sequence[Mapping[str, str]] = (),
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> Selection:
    """Nodes the judge sees for one image, each with the reason it is there.

    ``probabilities`` maps a routed node id to the router's P(yes) for its
    question (None when unanswered). Returned in the bundle's node order.
    """
    reasons: dict[str, str] = {}
    children: dict[str, list[str]] = {}
    for node in meta.values():
        if node.parent:
            children.setdefault(node.parent, []).append(node.node_id)

    def add(node_id: str, why: str) -> bool:
        if node_id in meta and node_id not in reasons:
            reasons[node_id] = why
            return True
        return False

    for node_id in routing.always:
        add(node_id, "always")
    for node_id in routing.applies_when:
        p = probabilities.get(node_id)
        if p is None:
            add(node_id, "router unsure (no answer)")
        elif p >= threshold:
            add(node_id, f"applies (P={p:.2f})")
    for node_id in meta:
        if node_id in routing.always or node_id in routing.applies_when:
            continue
        kids = children.get(node_id, [])
        routed_parent = bool(kids) and all(k in routing.applies_when for k in kids)
        if not (routing.parents_follow and routed_parent):
            add(node_id, "no routing question (kept)")

    # Closure, repeated until nothing new comes in.
    changed = True
    while changed:
        changed = False
        for node_id in list(reasons):
            parent = meta[node_id].parent if node_id in meta else None
            if routing.parents_follow and parent:
                changed |= add(parent, f"parent of {node_id}")
            for child in children.get(node_id, []):
                if meta[child].node_type == "exception":
                    changed |= add(child, f"exception under {node_id}")
            if reasons[node_id] == "always":
                continue  # the core's own edges point at every topic; routing decides those
            for edge in edges:
                if edge["source"] == node_id and edge["type"] in routing.edge_types_followed:
                    changed |= add(edge["target"], f"{edge['type']} from {node_id}")
    order = list(meta)
    return Selection(selected=[n for n in order if n in reasons], reasons=reasons)


def subgraph_markdown(chunks: Mapping[str, str], selected: Iterable[str]) -> str:
    """The bundle with only ``selected`` node chunks, in the bundle's order."""
    keep = set(selected)
    kept = [chunk for name, chunk in chunks.items() if name in keep]
    if not kept:
        raise ValueError("the selection keeps no node of the bundle")
    return "\n".join(kept)


__all__ = [
    "DEFAULT_THRESHOLD",
    "NodeMeta",
    "ROUTING_SCHEMA",
    "Routing",
    "Selection",
    "load_edges",
    "node_meta",
    "select_nodes",
    "split_bundle",
    "subgraph_markdown",
]
