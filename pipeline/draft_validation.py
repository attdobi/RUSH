"""Offline checks for proposed RUSH policy Markdown.

RUSH uses a small frontmatter dialect. Its readers recognize top-level
scalars, a one-level coverage map and lists with inline {type, to} edges.
Reject unsupported syntax instead of silently discarding or evaluating it.
Only return fixed error codes. Draft text and example IDs stay private.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from pipeline.providers.kg_label import CLUSTER, THEME, name_examples_by_label

ERROR_HINTS = {
    "unsafe_file": "Use a single plain .md filename per node, without directories or repeated edits.",
    "invalid_frontmatter": "Use the original --- metadata block with the same indentation and field syntax.",
    "duplicate_key": "Each metadata key, including each coverage field, must occur exactly once.",
    "missing_metadata": "Preserve required node metadata, including coverage_target.",
    "invalid_metadata": "Copy the metadata format and allowed values from an existing node.",
    "metadata_changed": "Copy the existing frontmatter verbatim. Change only the rule body.",
    "node_identity": "Keep the original node identity, area, type, version and parent. Match the filename.",
    "missing_decision": "Include a nonempty ## Decision rule or ## Boundary section.",
    "invalid_edge": "Use unique edges of the form - {type: boundary_with, to: GA.root} with valid targets.",
    "dangling_link": "Use only existing policy IDs for links and parents. Preserve every referenced node.",
    "parent_cycle": "Every parent chain must end at the root without returning to the same node.",
    "missing_parent_edge": "Declare the subtype_of edge to the parent or both confused_with edges for a digit inventory.",
    "hidden_comment": "Remove all hidden comments, including comments in frontmatter.",
    "judge_metadata": "Remove provider or model names, judge notes, example IDs and experimental statistics.",
}
_REQUIRED = {"id", "area", "version", "title", "node_type", "parent", "polarity", "coverage_target"}
_LISTS = {"edges", "canonical_examples", "source_anchors"}
_FIELDS = _REQUIRED | _LISTS | {"status", "coverage_weight"}
_TYPES = {"category", "boundary", "digit_class", "exception", "example", "clarification", "root"}
_POLARITIES = {"positive", "negative", "hard-positive", "hard-negative", "mixed"}
_EDGE_TYPES = {"subtype_of", "exception_to", "boundary_with", "confused_with", "clarifies",
               "example_of", "negative_example_of"}
_DECISION = re.compile(r"^##[ \t]+(?:decision rule|boundary|positive criteria|negative rule|hard negatives?)\b",
                       re.IGNORECASE)
_DIAGNOSTICS = re.compile(
    r"\b(?:openai|anthropic|gemini|claude|haiku|luna|astra|terra|gpt[- .]?\d[\w.-]*|"
    r"(?:judge|labeler|operator)[ _-]?(?:health|notes?|votes?|stats?|diagnostics?)|"
    r"(?:run|sample|image|experiment)[ _-]?id|non[- ]?compliant judge|run\s+#?\d+|"
    r"(?:training|validation|panel|batch)[ _-]?(?:stats?|votes?|accuracy|recall|fpr|set)|"
    r"(?:fpr|fnr|recall|precision|accuracy|false positive rate|negative rate)\s*(?:[=:]|of|at|was|is)?\s*\d+|"
    r"dev_golden_\w+|(?:exp-)?\d{8}T\d{6}-[a-f\d]+)\b|(?:openai|anthropic|google)/[\w.-]+",
    re.IGNORECASE,
)
_NODE_REF = re.compile(r"\b(?:GA|MD|FD)\.[\w.-]+")
_HEADER = re.compile(r"\A---\n(.*?)\n---(?:\n|\Z)", re.DOTALL)


@dataclass
class _Node:
    meta: dict[str, str]
    edges: list[tuple[str, str]]
    body: str


def _field(item: str, fields: dict[str, str], errors: set[str]) -> None:
    key, _, raw = item.partition(":")
    key, raw = key.strip(), raw.strip()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", key) or ":" not in item:
        errors.add("invalid_frontmatter")
        return
    if key in fields:
        errors.add("duplicate_key")
    if raw.startswith(("'", '"')):
        if len(raw) < 2 or raw[-1] != raw[0]:
            errors.add("invalid_frontmatter")
        raw = raw[1:-1]
    elif raw.startswith(("&", "*", "!", "|", ">")):
        errors.add("invalid_frontmatter")
    fields[key] = raw


def _parse(text: str, errors: set[str]) -> _Node:
    match = _HEADER.match(text)
    if not match:
        errors.add("invalid_frontmatter")
        return _Node({}, [], text)
    meta, coverage, edges = {}, {}, []
    active = None
    for line in match[1].splitlines():
        if not line.strip():
            continue
        if re.search(r"(?:^|\s)#", line):
            errors.add("hidden_comment")
        if not line[0].isspace():
            _field(line, meta, errors)
            active = line.partition(":")[0].strip()
        elif active == "coverage_target" and line.startswith("  ") and not line[2].isspace():
            _field(line[2:], coverage, errors)
        elif active in _LISTS and line.startswith("  - ") and not meta.get(active):
            item = line[4:].strip()
            if active == "edges":
                edge = {}
                if not item.startswith("{") or not item.endswith("}"):
                    errors.add("invalid_edge")
                    continue
                for pair in item[1:-1].split(","):
                    _field(pair, edge, errors)
                if set(edge) != {"type", "to"}:
                    errors.add("invalid_edge")
                else:
                    edges.append((edge["type"], edge["to"]))
            elif not item or item.startswith(("{", "[", "&", "*", "!")):
                errors.add("invalid_frontmatter")
        else:
            errors.add("invalid_frontmatter")
    if _REQUIRED - meta.keys():
        errors.add("missing_metadata")
    if (meta.keys() - _FIELDS or any(not meta.get(k) for k in _REQUIRED - {"coverage_target"})
            or meta.get("title", "").startswith(("{", "["))
            or meta.get("node_type") not in _TYPES or meta.get("polarity") not in _POLARITIES
            or meta.get("status", "draft") not in {"draft", "active", "deprecated", "superseded"}
            or any(meta.get(k, "") not in {"", "[]"} for k in _LISTS)
            or not re.fullmatch(r"\d+(?:\.\d+)?", meta.get("coverage_weight", "1"))
            or meta.get("coverage_target") not in ("", "{}")
            or bool(coverage) != (meta.get("coverage_target") == "")
            or any(not re.fullmatch(r"\d+", value) for value in coverage.values())):
        errors.add("invalid_metadata")
    return _Node(meta, edges, text[match.end():])


def _references(node: _Node) -> set[str]:
    links = {target.split("|", 1)[0].strip() for target in re.findall(r"\[\[([^\n\]]*)\]\]", node.body)}
    links.update(name.rstrip(".").removesuffix(".md") for name in _NODE_REF.findall(node.body))
    links.update(to for _, to in node.edges)
    return links


def _manifest(base_dir: Path) -> list[dict]:
    edges = json.loads((base_dir / "edges.json").read_text(encoding="utf-8"))
    if not isinstance(edges, list):
        raise ValueError("invalid_edge")
    seen = set()
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("invalid_edge")
        relation = tuple(edge.get(k) for k in ("source_node_id", "target_node_id", "edge_type"))
        if (not all(isinstance(part, str) and part for part in relation) or relation in seen
                or relation[0] == relation[1] or relation[2] not in _EDGE_TYPES):
            raise ValueError("invalid_edge")
        seen.add(relation)
    return edges


def _check_new_node(key: str, node: _Node, old: dict[str, _Node], errors: set[str]) -> None:
    """Each area has its own growth contract in the drafting instructions."""
    m = node.meta
    # The original label inventories connect to both digit nodes. A graph grown
    # from one task has no such nodes, so its rules link to the root.
    root = old.get("MD.root")
    task_only = (root is not None and root.meta.get("version") == "MNIST_Digits.v0.0"
                 and all(name.startswith(("MD.root", "MD.boundary.", "MD.learned.")) for name in old))
    if m.get("area") == "MNIST_Digits" and not (task_only and key.startswith("MD.learned.")):
        digits = re.fullmatch(r"MD\.boundary\.([0-9])_vs_([0-9])", key)
        if (not digits or digits[1] == digits[2] or m.get("node_type") != "boundary"
                or m.get("polarity") != "mixed"):
            errors.add("node_identity")
        elif task_only:
            if (digits[1] > digits[2] or m.get("parent") != "MD.root"
                    or m.get("version") != "MNIST_Digits.v0.0"):
                errors.add("node_identity")
            if node.edges != [("subtype_of", "MD.root")]:
                errors.add("missing_parent_edge")
        elif m.get("parent") != f"MD.digit.{digits[1]}":
            errors.add("node_identity")
        elif set(node.edges) != {("confused_with", f"MD.digit.{d}") for d in digits.groups()}:
            errors.add("missing_parent_edge")
    elif ("subtype_of", m.get("parent")) not in node.edges:
        errors.add("missing_parent_edge")


def _check_links(key: str, nodes: dict[str, _Node], errors: set[str]) -> None:
    node = nodes[key]
    for target in _references(node):
        ref = nodes.get(target)
        if not ref or ref.meta.get("id") != target or ref.meta.get("area") != node.meta.get("area"):
            errors.add("dangling_link")
    if node.body.count("[[") != node.body.count("]]"):
        errors.add("dangling_link")
    seen = set()
    current = key
    while current in nodes and nodes[current].meta.get("node_type") != "root":
        if current in seen:
            errors.add("parent_cycle")
            return
        seen.add(current)
        current = nodes[current].meta.get("parent")
    if current not in nodes or nodes[current].meta.get("area") != node.meta.get("area"):
        errors.add("dangling_link")


def _review(base_dir: Path, files: dict[str, str], removed: list[str]) -> tuple[set[str], list[dict]]:
    errors: set[str] = set()
    names = [*files, *removed]
    if (len(names) != len({name.casefold() for name in names}) or any(
            not re.fullmatch(r"[\w-]+(?:\.[\w-]+)*\.md", name, re.ASCII)
            or len(name) > 255 or (base_dir / name).is_symlink() for name in names)):
        return {"unsafe_file"}, []
    original = {p.stem: p.read_text(encoding="utf-8") for p in base_dir.glob("*.md") if p.is_file()}
    # A case-only alias can overwrite another node on case-insensitive volumes.
    canonical = {key.casefold(): key for key in original}
    if any(canonical.get(name[:-3].casefold(), name[:-3]) != name[:-3] for name in names):
        return {"unsafe_file"}, []
    # Plain Markdown bundles from before the graph format have no typed nodes.
    if not any(t.startswith("---\n") and "\nnode_type:" in t for t in original.values()):
        return set(), []
    try:
        manifest = _manifest(base_dir)
    except (OSError, ValueError):
        return {"invalid_edge"}, []
    # Strictly parse edits, but an unrelated legacy node is not itself a proposal.
    old = {key: _parse(text, set()) for key, text in original.items()}
    deleted = {Path(name).stem for name in removed}
    nodes = {key: node for key, node in old.items() if key not in deleted}
    edits = {Path(name).stem: text for name, text in files.items() if text != original.get(Path(name).stem)}
    nodes.update({key: _parse(text, errors) for key, text in edits.items()})
    if deleted:
        if any(e[k] in deleted for e in manifest for k in ("source_node_id", "target_node_id")):
            errors.add("dangling_link")
        if any(_references(node) & deleted or node.meta.get("parent") in deleted for node in nodes.values()):
            errors.add("dangling_link")
        if any(old[k].meta.get("node_type") == "root" for k in deleted & old.keys()):
            errors.add("node_identity")

    declared = []
    existing = {(e["source_node_id"], e["target_node_id"], e["edge_type"]) for e in manifest}
    for key, text in sorted(edits.items()):
        node = nodes[key]
        m = node.meta
        parent = m.get("parent")
        area = m.get("area", "")
        prior = old.get(key)
        root = m.get("node_type") == "root"
        if re.search(r"[\x00\ud800-\udfff]", text):
            errors.add("invalid_frontmatter")
        if "<!--" in text or re.search(r"^\s*\[//\]:", text, re.MULTILINE):
            errors.add("hidden_comment")
        # The program lists a rule's example pictures itself, and their files may carry any name.
        if _DIAGNOSTICS.search(name_examples_by_label(text)):
            errors.add("judge_metadata")
        if m.get("id") != key or area not in {"Generative_AI", "MNIST_Digits", "Flagged_Digits"}:
            errors.add("node_identity")
        if prior and any(m.get(k) != prior.meta.get(k) for k in ("id", "area", "version", "node_type", "parent")):
            errors.add("node_identity")
        if prior:
            before, after = _HEADER.match(original[key]), _HEADER.match(text)
            if before and after and before[1] != after[1]:
                errors.add("metadata_changed")
        elif (root or not re.fullmatch(re.escape(area) + r"\.v\d+\.\d+", m.get("version", ""))
              or (area == "Generative_AI" and (not key.startswith("GA.") or m.get("node_type") == "digit_class"))
              or (area == "Flagged_Digits" and not key.startswith("FD."))):
            errors.add("node_identity")
        # A theme is a heading for the rules below it and says nothing itself.
        if not THEME.fullmatch(key) and not any(_DECISION.match(section) and section.partition("\n")[2].strip()
                                                for section in re.split(r"(?m)(?=^#{1,6}\s)", node.body)):
            errors.add("missing_decision")
        _check_links(key, nodes, errors)
        if root and parent not in ("null", "~"):
            errors.add("node_identity")
        if len(set(node.edges)) != len(node.edges):
            errors.add("invalid_edge")
        for kind, target in node.edges:
            inherited = prior and (kind, target) in prior.edges
            if (target == key or (kind not in _EDGE_TYPES and not inherited)
                    or (kind == "subtype_of" and target != parent)):
                errors.add("invalid_edge")
            if not prior:
                declared.append(dict(source_node_id=key, target_node_id=target, edge_type=kind,
                                     confidence=None, provenance="draft_frontmatter", version=m.get("version")))
        if not prior:
            # Only the node of a cluster or a theme may join the graph in the same step as a node below it.
            if (parent not in old and not (parent in edits and (CLUSTER.fullmatch(parent) or THEME.fullmatch(parent)))
                    or any(e["source_node_id"] == key or e["target_node_id"] == key for e in manifest)):
                errors.add("missing_parent_edge")
            _check_new_node(key, node, old, errors)
        elif not root and not any((key, parent, kind) in existing for kind in ("subtype_of", "exception_to")):
            if area != "MNIST_Digits" or ("confused_with", parent) not in node.edges:
                errors.add("missing_parent_edge")
    return errors, declared


def validate_candidate(*, base_dir: Path, files: dict[str, str], removed: list[str]) -> list[str]:
    """Return stable, non-sensitive error codes for the clipped candidate."""
    try:
        errors, _ = _review(base_dir, files, removed)
    except (OSError, UnicodeError):
        return ["unsafe_file"]
    return sorted(errors)


def sync_declared_edges(*, base_dir: Path, out_dir: Path, files: dict[str, str]) -> None:
    """Project only explicitly declared edges from validated new nodes."""
    if not any(not (base_dir / name).exists() for name in files):
        return
    errors, added = _review(base_dir, files, [])
    if errors:
        raise ValueError(sorted(errors)[0])
    if added:
        if base_dir.resolve() == out_dir.resolve() or (out_dir / "edges.json").is_symlink():
            raise ValueError("unsafe_file")
        edges = _manifest(base_dir)
        (out_dir / "edges.json").write_text(json.dumps(edges + added, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
