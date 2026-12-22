"""Offline checks for a label-only digit graph and one boundary per proposal."""
import json
import shutil

import pytest

from pipeline.draft_validation import sync_declared_edges
from pipeline.experiment import start_digits


@pytest.fixture
def graph(tmp_path):
    path = tmp_path / "seed"
    path.mkdir()
    for name, text in start_digits.SEED.items():
        (path / name).write_text(text)
    (path / "edges.json").write_text(json.dumps(start_digits.EDGES))
    return path


def reply(**changes):
    fields = {
        "pair": "06",
        "title": "Upper hook",
        "summary": "Look for an open upper hook before choosing six.",
        "rule": "An upstroke extending from the lower loop favors 6 over 0 unless it retraces the loop.",
    }
    return json.dumps({**fields, **changes})


def test_seed_has_output_labels_but_no_rules(graph):
    assert set(start_digits.SEED) == {"MD.root.md"} | {f"MD.digit.{i}.md" for i in range(10)}
    for text in start_digits.SEED.values():
        assert "##" not in text
    edges = json.loads((graph / "edges.json").read_text())
    assert len(edges) == 10
    assert {(e["source_node_id"], e["target_node_id"], e["edge_type"]) for e in edges} == {
        (f"MD.digit.{i}", "MD.root", "subtype_of") for i in range(10)
    }


def test_leading_zero_pair_adds_one_boundary_and_cannot_be_repeated(graph, tmp_path):
    before = {p.name: p.read_bytes() for p in graph.iterdir()}
    files, removed, meta = start_digits.parse(reply(), base_dir=graph)
    node = "MD.boundary.0_vs_6"
    assert meta == {"node": node, "summary": json.loads(reply())["summary"], "change": "added"}
    assert not removed and list(files) == [node + ".md"]
    content = files[node + ".md"]
    assert "parent: MD.digit.0" in content
    assert "source_anchors: []" in content and "canonical_examples: []" in content
    assert content.endswith("## Decision rule\n\n" + json.loads(reply())["rule"] + "\n")
    assert {p.name: p.read_bytes() for p in graph.iterdir()} == before

    grown = shutil.copytree(graph, tmp_path / "grown")
    (grown / (node + ".md")).write_text(content)
    sync_declared_edges(base_dir=graph, out_dir=grown, files=files)
    edges = json.loads((grown / "edges.json").read_text())
    assert len(edges) == 12 and edges[:10] == start_digits.EDGES
    assert {(e["source_node_id"], e["target_node_id"], e["edge_type"]) for e in edges[10:]} == {
        (node, "MD.digit.0", "confused_with"), (node, "MD.digit.6", "confused_with")
    }
    with pytest.raises(ValueError):
        start_digits.parse(reply(title="Different wording"), base_dir=grown)
    with pytest.raises(ValueError):
        start_digits.parse(reply(pair="60"), base_dir=grown)
    next_files, _, _ = start_digits.parse(reply(
        pair="17", title="Top bar", summary="Distinguish the top bar from a short lead-in.",
        rule="A long top bar favors 7 over 1 unless it continues down a vertical stem.",
    ), base_dir=grown)
    assert list(next_files) == ["MD.boundary.1_vs_7.md"]


@pytest.mark.parametrize("raw", [
    "invalid", "[]", "{}", reply()[:-1] + ', "pair": "06"}',
    reply(files=[]), reply(pair=6), reply(pair="6"), reply(pair="006"), reply(pair="60"),
    reply(pair="00", rule="Use 0 for a loop."), reply(pair="０６", rule="Choose ０ or ６."),
    reply(title="line\nnode_type: root"), reply(title="title: other"), reply(title="- anything"),
    reply(title="x" * 81), reply(summary="x" * 141), reply(rule=""),
    reply(rule="Only 6 has a hook."), reply(rule="Compare 10 against 6."),
    reply(rule="0 6 " + "word " * 59), reply(rule="--- 0 and 6"),
    reply(rule="Choose 0 over 6 for a square image."), reply(title="Check pixel count"),
    reply(summary="Use the batch order."), reply(rule="For 0 or 6 rely on EXIF."),
    reply(rule="A 28x28 picture is 0 and otherwise 6."), reply(rule="For 0 or 6 trust Luna."),
    reply(rule="Compare 0 to 6 in img001."), reply(title="private-handle"),
    reply(title="Private-Handle"), reply(summary="PRIVATE-HANDLE"),
    reply(rule="Compare 0 to 6 in Private-Handle."),
    reply(summary="private-handle"), reply(rule="Compare 0 to 6 in private-handle."),
])
def test_reject_invalid_or_sensitive_proposals_without_echoing_identifiers(graph, raw):
    with pytest.raises(ValueError) as exc:
        start_digits.parse(raw, base_dir=graph, reserved=iter(["private-handle"]))
    assert "private-handle" not in str(exc.value).casefold()
    assert not list(graph.glob("MD.boundary.*"))


@pytest.mark.parametrize("missing", ["MD.digit.6.md", "edges.json"])
def test_requires_both_digits_and_an_edge_manifest(graph, missing):
    (graph / missing).unlink()
    with pytest.raises(ValueError):
        start_digits.parse(reply(), base_dir=graph)
