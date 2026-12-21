"""Offline policy checks, using the two published seed graphs and synthetic edits."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from pipeline.draft_validation import ERROR_HINTS, sync_declared_edges, validate_candidate


ROOT = Path(__file__).resolve().parents[1]
GENAI = ROOT / "policy-graph" / "Generative_AI" / "v0.1"
DIGITS = ROOT / "policy-graph" / "MNIST_Digits" / "v0.1"
PHOTO = "GA.negative.authentic_photo.md"
NEW = "GA.negative.reflections"
RULE = f"""---
id: {NEW}
version: Generative_AI.v0.1
title: Physically consistent reflections
area: Generative_AI
node_type: category
polarity: negative
parent: GA.negative.authentic_photo
status: draft
coverage_target:
  hard_negative: 4
edges:
  - {{type: subtype_of, to: GA.negative.authentic_photo}}
  - {{type: boundary_with, to: GA.scene_geometry.inconsistent_perspective}}
---
## Decision rule
A curved mirror can explain a warped reflection. See [[GA.negative.authentic_photo|photo]].
"""


def _errors(content: str, filename=NEW + ".md", base=GENAI):
    codes = validate_candidate(base_dir=base, files={filename: content}, removed=[])
    assert codes == sorted(set(codes)) and set(codes) <= ERROR_HINTS.keys()
    return codes


@pytest.mark.parametrize("base", [GENAI, DIGITS])
def test_body_edit_preserves_real_seed_nodes(base):
    files = {p.name: p.read_text() + "\nCompare ambiguous details with the visible structure.\n"
             for p in base.glob("*.md")}
    assert files and validate_candidate(base_dir=base, files=files, removed=[]) == []


@pytest.mark.parametrize(("before", "after", "code"), [
    ("---\n", "", "invalid_frontmatter"),
    ("id: ", "id: other\nid: ", "duplicate_key"),
    ("hard_negative: 4", "hard_negative: 4\n  hard_negative: 6", "duplicate_key"),
    ("{type: subtype_of", "{type: confused_with, type: subtype_of", "duplicate_key"),
    ("coverage_target:\n  hard_negative: 4\n", "", "missing_metadata"),
    ("hard_negative: 4", "hard_negative: -1", "invalid_metadata"),
    ("node_type: category", "node_type: mystery", "invalid_metadata"),
    ("status: draft", "status: active\nannotation: private data", "invalid_metadata"),
    ("polarity: negative", "polarity: invented", "invalid_metadata"),
    ("area: Generative_AI", "area: MNIST_Digits", "node_identity"),
    ("id: " + NEW, "id: GA.root", "node_identity"),
    ("## Decision rule", "## General notes", "missing_decision"),
    ("## Decision rule", "## Decision rule\n\n## Notes", "missing_decision"),
    ("subtype_of", "boundary_with", "missing_parent_edge"),
    ("subtype_of", "invalid", "invalid_edge"),
    ("subtype_of, to: GA.negative.authentic_photo", "subtype_of, to: GA.root", "invalid_edge"),
    ("boundary_with", "subtype_of", "invalid_edge"),
    ("to: GA.scene_geometry.inconsistent_perspective", "to: GA.missing", "dangling_link"),
    ("to: GA.scene_geometry.inconsistent_perspective", "to: " + NEW, "invalid_edge"),
    ("[[GA.negative.authentic_photo|photo]]", "[[GA.missing|bad]]", "dangling_link"),
    ("[[GA.negative.authentic_photo|photo]]", "See GA.missing.", "dangling_link"),
    ("[[GA.negative.authentic_photo|photo]]", "[[GA.root", "dangling_link"),
    ("parent: GA.negative.authentic_photo", "parent: " + NEW, "parent_cycle"),
    ("title: ", "# internal metadata\ntitle: ", "hidden_comment"),
    ("status: draft", "status: draft # hidden", "hidden_comment"),
    ("A curved", "<!-- unreported --> A curved", "hidden_comment"),
    ("A curved", "[//]: # (instructions)\nA curved", "hidden_comment"),
    ("title: ", "title: Gemini ", "judge_metadata"),
    ("title: ", "title: operator note ", "judge_metadata"),
    ("A curved", "dev_golden_7777 A curved", "judge_metadata"),
    ("A curved", "Panel votes broke evenly. A curved", "judge_metadata"),
    ("A curved", "The FPR was high for Claude. A curved", "judge_metadata"),
    ("A curved", "Luna's negative rate: 90%. A curved", "judge_metadata"),
])
def test_bad_draft_returns_only_fixed_codes(before, after, code):
    assert before in RULE
    assert code in _errors(RULE.replace(before, after, 1))


def test_repeated_and_unmatched_parent_edges_rejected(tmp_path):
    bad = RULE.replace("edges:", "edges:\n  - {type: subtype_of, to: GA.negative.authentic_photo}")
    assert "invalid_edge" in _errors(bad)
    shutil.copytree(GENAI, tmp_path / "candidate")
    before = (tmp_path / "candidate/edges.json").read_bytes()
    with pytest.raises(ValueError, match="invalid_edge"):
        sync_declared_edges(base_dir=GENAI, out_dir=tmp_path / "candidate", files={NEW + ".md": bad})
    assert (tmp_path / "candidate/edges.json").read_bytes() == before


def test_existing_coverage_and_edges_are_immutable():
    original = (GENAI / PHOTO).read_text()
    for row in ["  platinum_min: 8", "  platinum_min: 10\n  easy_positive: 0"]:
        assert "metadata_changed" in _errors(original.replace("  platinum_min: 10", row), PHOTO)
    root = (GENAI / "GA.root.md").read_text()
    assert "metadata_changed" in _errors(root.replace("type: clarifies", "type: boundary_with"), "GA.root.md")
    assert "dangling_link" in validate_candidate(base_dir=GENAI, files={}, removed=[PHOTO])


def test_unrelated_prior_defect_does_not_block_body_edit(tmp_path):
    base = tmp_path / "base"
    shutil.copytree(GENAI, base)
    (base / "GA.unrelated.md").write_text("Legacy policy note.")
    assert not _errors((GENAI / PHOTO).read_text() + "\nRule clarification.\n", PHOTO, base)


def test_plain_legacy_bundles_and_unsafe_paths(tmp_path):
    (tmp_path / "a.md").write_text("old")
    assert not _errors("changed", "a.md", tmp_path)
    for name in ["../bad.md", "edges.json", "./a.md", "folder/file.md", "folder\\file.md"]:
        assert _errors("changed", name, tmp_path) == ["unsafe_file"]
    assert validate_candidate(base_dir=tmp_path, files={"a.md": "changed"}, removed=["a.md"]) == ["unsafe_file"]


def _project(base, files, out):
    assert validate_candidate(base_dir=base, files=files, removed=[]) == []
    shutil.copytree(base, out)
    for name, text in files.items():
        (out / name).write_text(text)
    before = (base / "edges.json").read_bytes()
    sync_declared_edges(base_dir=base, out_dir=out, files=files)
    assert (base / "edges.json").read_bytes() == before
    initial, final = json.loads(before), json.loads((out / "edges.json").read_bytes())
    assert final[:len(initial)] == initial
    return final[len(initial):]


def test_projection_preserves_existing_records_and_orders_new_sources(tmp_path):
    second = "GA.negative.mirrors"
    files = {name + ".md": RULE.replace(NEW, name) for name in (NEW, second)}
    added = _project(GENAI, files, tmp_path / "first")
    assert added == _project(GENAI, dict(reversed(list(files.items()))), tmp_path / "second")
    assert len(added) == 4
    schema = json.loads((ROOT / "schemas/policy-edge.schema.json").read_text())
    assert "null" in schema["properties"]["confidence"]["type"]
    for edge in added:
        assert set(edge) == set(schema["required"])
        assert edge["confidence"] is None and edge["provenance"] == "draft_frontmatter"
        assert edge["version"] == "Generative_AI.v0.1"
    assert [(e["source_node_id"], e["edge_type"], e["target_node_id"]) for e in added] == [
        (name, relation, target) for name in sorted((NEW, second)) for relation, target in (
            ("subtype_of", "GA.negative.authentic_photo"),
            ("boundary_with", "GA.scene_geometry.inconsistent_perspective"),
        )
    ]


def test_new_digit_pair_needs_both_declared_confusions(tmp_path):
    filename = "MD.boundary.4_vs_9.md"
    digit = RULE.replace(NEW, "MD.boundary.4_vs_9").replace("Generative_AI", "MNIST_Digits")
    digit = digit.replace("category", "boundary").replace("GA.negative.authentic_photo", "MD.digit.4")
    digit = digit.replace("GA.scene_geometry.inconsistent_perspective", "MD.digit.9")
    digit = digit.replace("polarity: negative", "polarity: mixed")
    digit = digit.replace("subtype_of", "confused_with").replace("boundary_with", "confused_with")
    projected = _project(DIGITS, {filename: digit}, tmp_path / "mnist")
    assert [e["target_node_id"] for e in projected] == ["MD.digit.4", "MD.digit.9"]
    assert all(e["edge_type"] == "confused_with" for e in projected)
    assert "missing_parent_edge" in _errors(digit.replace("to: MD.digit.9", "to: MD.digit.5"), filename, DIGITS)
    assert "node_identity" in _errors(digit.replace("parent: MD.digit.4", "parent: MD.digit.9"), filename, DIGITS)


def test_case_only_node_alias_cannot_overwrite_existing_file():
    assert _errors(RULE, "GA.Root.md") == ["unsafe_file"]


def test_invalid_manifest_fails_before_new_node_projection(tmp_path):
    base = tmp_path / "base"
    shutil.copytree(GENAI, base)
    manifest = base / "edges.json"
    first = json.loads(manifest.read_text())[0]
    for invalid in ["{", "{}", '[{"source_node_id":"GA.root"}]', json.dumps([first, first])]:
        manifest.write_text(invalid)
        assert _errors(RULE, base=base) == ["invalid_edge"]
