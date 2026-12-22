"""A single attributable policy change per training step.

A short, contiguous edit can still express several ideas. Reviewers can use
the summary to inspect changes. The summary stays out of the judging prompt,
and causal interpretation requires further testing.
"""
from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
import re

from pipeline.draft_validation import ERROR_HINTS, _DIAGNOSTICS, validate_candidate

REPLY = (
    'Choose just ONE generalizable decision boundary. Name the visual relationship '
    'and a plausible alternative explanation. Make one local change only. '
    'Respond only with JSON in this form: '
    '{"summary":"One short sentence describing the rule",'
    '"files":[{"path":"name.md","change":"modified",'
    '"before":"exact unique passage","after":"its replacement"}]}. '
    'Copy before exactly from ONE existing line of body prose below a heading. '
    'Use an entire sentence or a unique substring of at least 12 characters. '
    'Put the new rule in after, one line at most 100 words. Each field is at most '
    '750 characters. To extend a sentence, copy it into after and append a condition. '
    'Leave the rest of the file untouched. No newlines in before or after. '
    'No deletions or heading changes. Use a plain-language summary, at most 140 '
    'characters, stating the visible cue and its consequence. Exclude sample details, '
    'identifiers, model names, markup, scores and links from the summary.'
)
NEW_NODE_REPLY = (
    ' Alternatively, when the evidence calls for a new node, submit a single '
    '{"path":"name.md","change":"added","content":"complete new file"} inside '
    'files with the same top-level summary. Include all required YAML and explicit '
    'edges, one # title and one ## Decision rule or ## Boundary heading with a '
    'single paragraph of at most 100 words. No other sections. Leave source_anchors '
    'and canonical_examples empty.'
)


REPAIR = (
    "Choose one rule. Return only a brief summary and one unique exact before/after "
    "body passage, or one valid new node. Exclude sample identifiers and diagnostics."
)


class StructuralError(ValueError):
    """Carry only a trusted validator code to the retry loop."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(ERROR_HINTS[code])


def focus_prompt(system: str, *, allow_add: bool = True) -> str:
    """Replace the general writer contract, retaining evidence and gate feedback."""
    from pipeline.experiment import _BODY_REPLY

    if system.count(_BODY_REPLY) != 1:
        raise ValueError("Single-rule drafting needs the body edit contract")
    # The older replay study specifies a complete body in its area guidance.
    system = system.replace(
        "Return only the complete Markdown body in the body field. RUSH retains the YAML header.",
        "RUSH retains the YAML header and applies one passage replacement.")
    start = system.index("EDIT REPERTOIRE:")
    end = system.index("HARD BUDGET:", start)
    system = system[:start] + system[end:]
    if not allow_add:
        # Keep the locked edit-only comparison prompt reproducible.
        return system.replace(_BODY_REPLY, REPLY + " Only modify an existing node.")
    # The general-purpose prompt also permits deletion and longer new nodes.
    # Remove those instructions in the worker's one-rule mode.
    start = system.index("HARD BUDGET:")
    end = system.index("TARGET THE MOST SPECIFIC NODE", start)
    system = (system[:start] + "HARD BUDGET: one replacement or one addition. "
              "Match any attached images to their text records by image ID. Some "
              "records may have text only. Never infer unseen visual details. " + system[end:])
    start = system.index("PROMPT BUDGET:")
    end = system.index("The policy must always demand", start)
    system = system[:start] + "Keep the policy concise and avoid duplicating rules. " + system[end:]
    return system.replace(_BODY_REPLY, REPLY + NEW_NODE_REPLY)


def _object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Each JSON field must occur once")
    return obj


def _line(value: object, limit: int) -> bool:
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= limit
            and value.isprintable())


def _patch(text: str, before: str, after: str) -> str:
    header, sep, body = text.partition("\n---\n") if text.startswith("---\n") else ("", "", text)
    if text.startswith("---\n") and not sep:
        raise ValueError("The node has no valid header")
    if (not _line(before, 750) or len(before.strip()) < 12 or body.count(before) != 1
            or not _line(after, 750) or len(after.split()) > 100
            or before.strip() == after.strip()):
        raise ValueError("Use one unique exact excerpt of 12 to 750 characters and a changed single-line rule")
    offset = body.index(before)
    left = body.rfind("\n", 0, offset) + 1
    right = body.find("\n", offset + len(before))
    line = body[left:right if right >= 0 else None]
    replacement = line.replace(before, after, 1)
    if any(s.lstrip().startswith(("#", "---", "```", "~~~")) for s in (line, replacement)):
        raise ValueError("Only replace body prose, preserving headings")
    return header + sep + body.replace(before, after, 1)


def parse_rule(raw: str, *, base_dir: Path, reserved: Iterable[str] = (),
               allow_add: bool = True) -> tuple[dict[str, str], list[str], dict]:
    """Parse one edit or return a fixed, non-sensitive error for a retry."""
    try:
        doc = json.loads(raw, object_pairs_hook=_object)
    except (ValueError, RecursionError, TypeError):
        raise ValueError("Return exactly one valid summary and files JSON object") from None
    if (not isinstance(doc, dict) or set(doc) != {"files", "summary"}
            or not isinstance(doc["files"], list) or len(doc["files"]) != 1
            or not isinstance(doc["files"][0], dict)):
        raise ValueError("Return a summary and exactly one file change")
    item, summary = doc["files"][0], doc["summary"]
    ids = {i for i in reserved if isinstance(i, str) and i}
    if (not _line(summary, 140) or _DIAGNOSTICS.search(summary)
            or re.search(r"[<>\[\]{}@/`\\]|https?:|\b(?:GA|MD|FD)\.|\b\w+_\w+_\d+", summary, re.I)
            or any(i in summary for i in ids)):
        raise ValueError("Use a brief plain-language rule summary without IDs, links or diagnostics")
    name = item.get("path")
    if (not isinstance(name, str) or len(name) > 255
            or not re.fullmatch(r"[\w-]+(?:\.[\w-]+)*\.md", name, re.ASCII)
            or (base_dir / name).is_symlink()):
        raise ValueError("Choose a plain Markdown filename")
    path = base_dir / name
    change = item.get("change")
    if change == "modified" and path.is_file() and set(item) == {"path", "change", "before", "after"}:
        content = _patch(path.read_text(encoding="utf-8"), item["before"], item["after"])
    elif (allow_add and change == "added" and not path.exists()
          and set(item) == {"path", "change", "content"} and isinstance(item["content"], str)):
        content = item["content"]
        body = content.partition("\n---\n")[2].strip()
        sections = re.fullmatch(r"# ([^\n]+)\n+## (?:Decision rule|Boundary)\n+([^\n]+)", body)
        if (not sections or not _line(sections[1], 140) or not _line(sections[2], 750)
                or len(sections[2].split()) > 100 or sections[2].lstrip().startswith("#")):
            raise ValueError("Use one title, one decision or boundary heading and one short rule paragraph")
        if re.search(r"^(?:source_anchors|canonical_examples):[ \t]*\n[ \t]+-", content, re.M):
            raise ValueError("Leave example lists empty")
        if not any(text.startswith("---\n") and "\nnode_type:" in text
                   for text in (p.read_text(encoding="utf-8") for p in base_dir.glob("*.md"))):
            raise ValueError("A new node requires an existing graph")
    else:
        raise ValueError("Follow the single-rule format and use before and after for an existing file")
    if allow_add:
        # The web trace uses the rule summary. Neither the trace nor the new
        # prose should carry image payloads, raw anchor handles or external links.
        written = item["after"] if change == "modified" else content
        if re.search(r"\bdata:|base64|https?://|\b[\w-]{48,}\b|\b[\w.-]+\.(?:jpe?g|png|webp)\b",
                     summary + "\n" + written, re.I):
            raise ValueError("Use plain text without image data, filenames or external links")
    if any(i in content or i in name for i in ids):
        raise ValueError("Remove example identifiers from the rule")
    files = {name: content}
    errors = validate_candidate(base_dir=base_dir, files=files, removed=[])
    if errors:
        raise StructuralError(errors[0])
    return files, [], dict(summary=summary.strip(), node=path.stem, change=change)


def fake_reply(base_dir: Path) -> str:
    """Exercise the exact-passage path in an offline dry run."""
    for path in sorted(base_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        body = text.partition("\n---\n")[2] if text.startswith("---\n") else text
        for line in body.splitlines():
            before = line.strip()
            after = before + " Check that the visual cues share a cause."
            try:
                _patch(text, before, after)
            except ValueError:
                continue
            return json.dumps({
                "summary": "Check whether the visible cues point to a shared cause.",
                "files": [dict(path=path.name, change="modified", before=before, after=after)],
            })
    return json.dumps({"files": []})
