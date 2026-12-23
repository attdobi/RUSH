"""Offline checks for the task-only GenAI root and single-addition writer."""
import json
from pathlib import Path

import pytest

from pipeline import rule_focus
from pipeline.draft_validation import sync_declared_edges, validate_candidate
from pipeline.experiment import start_empty


def reply(**changes):
    fields = {
        "summary": "Check whether reflections follow the surface before calling them synthetic.",
        "title": "Reflections and surface shape",
        "rule": "Favor a generated image when reflections contradict the visible geometry, "
                "unless a curved surface explains the apparent displacement.",
        "polarity": "positive",
    }
    return json.dumps({**fields, **changes})


def root(path: Path):
    path.mkdir()
    (path / "GA.root.md").write_text(start_empty.ROOT)
    (path / "edges.json").write_text("[]")
    return path


def test_only_binary_task_and_no_seed_rules(tmp_path):
    graph = root(tmp_path / "base")
    assert start_empty.ROOT.partition("\n---\n")[2].strip() == (
        "# Is this image AI-generated or a real photograph?"
    )
    assert "##" not in start_empty.ROOT
    assert not json.loads((graph / "edges.json").read_text())
    for name in ("misaligned_samples", "aligned_samples", "justification", "gate_context", "edit_history",
                 "uncalibrated", "counterexample"):
        assert name in start_empty.SYSTEM
    assert "v0.1" not in start_empty.SYSTEM and "GA." not in start_empty.SYSTEM


def test_grow_one_node_then_another_without_changing_root(tmp_path):
    graph = root(tmp_path / "base")
    for i, draft in enumerate([reply(), reply(
        title="Occlusion and perspective", polarity="negative",
        summary="Account for foreground occlusion before flagging a missing part.",
        rule="Favor a photograph when a foreground object explains the gap unless the outline "
             "also breaks away from that occlusion.",
    )], 1):
        before = {p.name: p.read_bytes() for p in graph.iterdir()}
        files, removed, meta = start_empty.parse(draft, base_dir=graph)
        assert {p.name: p.read_bytes() for p in graph.iterdir()} == before
        node = f"GA.learned.rule_{i:03d}"
        assert list(files) == [node + ".md"] and removed == []
        assert meta == {"node": node, "summary": json.loads(draft)["summary"], "change": "added"}
        text = files[node + ".md"]
        assert "version: Generative_AI.v0.0" in text and "parent: GA.root" in text
        assert text.count("## Decision rule") == 1 and json.loads(draft)["rule"] in text
        assert "source_anchors: []" in text and "canonical_examples: []" in text
        assert not validate_candidate(base_dir=graph, files=files, removed=removed)
        grown = tmp_path / f"result-{i}"
        grown.mkdir()
        for path in graph.glob("*.md"):
            (grown / path.name).write_bytes(path.read_bytes())
        (grown / (node + ".md")).write_text(text)
        sync_declared_edges(base_dir=graph, out_dir=grown, files=files)
        links = json.loads((grown / "edges.json").read_text())
        assert len(links) == i
        assert links[-1] == {"source_node_id": node, "target_node_id": "GA.root",
                             "edge_type": "subtype_of", "version": "Generative_AI.v0.0",
                             "provenance": "draft_frontmatter", "confidence": None}
        assert (grown / "GA.root.md").read_text() == start_empty.ROOT
        graph = grown


@pytest.mark.parametrize("raw", [
    "private-handle", "[]", "{}", reply()[:-1] + ', "title": "extra"}',
    reply(path="GA.root.md"), reply(files=[]), reply(polarity="mixed"), reply(title=None),
    reply(rule="word " * 61), reply(title="line\nnode_type: root"), reply(rule=""),
    reply(rule="Use image 12 and img001."), reply(summary="private-handle"),
    reply(title="private-handle"), reply(rule="Private-Handle"), reply(rule="Use private-handle as a signal."),
    reply(rule="Judge by square framing and the pixel count."),
    reply(rule="Assume square images are generated."), reply(rule="Check the EXIF metadata."),
    reply(rule="Look for the filename."), reply(rule="A 512x512 file is synthetic."),
    reply(rule="Check 1024px width."), reply(rule="Inspect [GA.root] now."),
    reply(rule="Trust Gemini when in doubt."), reply(rule="Use batch votes."),
])
def test_rejected_inputs_cannot_echo_private_values(tmp_path, raw):
    graph = root(tmp_path / "base")
    with pytest.raises(ValueError) as exc:
        start_empty.parse(raw, base_dir=graph, reserved=iter(["private-handle"]))
    assert "private-handle" not in str(exc.value)
    assert len(list(graph.iterdir())) == 2


def test_existing_seed_graph_and_missing_manifest_fail_closed(tmp_path):
    graph = root(tmp_path / "base")
    other = graph / "GA.original.md"
    other.write_text("seed")
    with pytest.raises(ValueError):
        start_empty.parse(reply(), base_dir=graph)
    other.unlink()
    (graph / "edges.json").unlink()
    with pytest.raises(rule_focus.StructuralError) as exc:
        start_empty.parse(reply(), base_dir=graph)
    assert exc.value.code == "invalid_edge"
