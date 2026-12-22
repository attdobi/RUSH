"""Offline checks for a one-node digit task and one boundary per proposal."""
import json
import shutil
from pathlib import Path

import pytest

from pipeline.draft_validation import sync_declared_edges, validate_candidate
from pipeline.manifest import load_policy_markdown
from pipeline.providers import kg_label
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


def test_seed_has_one_task_no_edges_and_ten_legal_outputs(graph):
    seed = Path(__file__).resolve().parents[1] / "policy-graph/MNIST_Digits/v0.0"
    assert {p.name: p.read_text() for p in seed.glob("*.md")} == start_digits.SEED == {"MD.root.md": start_digits.ROOT}
    assert json.loads((seed / "edges.json").read_text()) == start_digits.EDGES == []
    assert "##" not in start_digits.ROOT
    system, question = kg_label.brief_prompt(load_policy_markdown(graph))
    assert 'a single digit string "0" through "9"' in system
    assert question == kg_label.MNIST_QUESTION


def test_leading_zero_pair_adds_one_boundary_and_cannot_be_repeated(graph, tmp_path):
    before = {p.name: p.read_bytes() for p in graph.iterdir()}
    files, removed, meta = start_digits.parse(reply(), base_dir=graph)
    node = "MD.boundary.0_vs_6"
    assert meta == {"node": node, "summary": json.loads(reply())["summary"], "change": "added"}
    assert not removed and list(files) == [node + ".md"]
    content = files[node + ".md"]
    assert "parent: MD.root" in content and "MD.digit." not in content
    assert "source_anchors: []" in content and "canonical_examples: []" in content
    assert content.endswith("## Decision rule\n\n" + json.loads(reply())["rule"] + "\n")
    assert {p.name: p.read_bytes() for p in graph.iterdir()} == before

    grown = shutil.copytree(graph, tmp_path / "grown")
    (grown / (node + ".md")).write_text(content)
    sync_declared_edges(base_dir=graph, out_dir=grown, files=files)
    edges = json.loads((grown / "edges.json").read_text())
    assert [(e["source_node_id"], e["target_node_id"], e["edge_type"]) for e in edges] == [
        (node, "MD.root", "subtype_of")
    ]
    with pytest.raises(ValueError):
        start_digits.parse(reply(title="Different wording"), base_dir=grown)
    with pytest.raises(ValueError):
        start_digits.parse(reply(pair="60"), base_dir=grown)
    next_files, _, _ = start_digits.parse(reply(
        pair="17", title="Top bar", summary="Distinguish the top bar from a short lead-in.",
        rule="A long top bar favors 7 over 1 unless it continues down a vertical stem.",
    ), base_dir=grown)
    assert list(next_files) == ["MD.boundary.1_vs_7.md"]
    second = shutil.copytree(grown, tmp_path / "second")
    for name, text in next_files.items():
        (second / name).write_text(text)
    sync_declared_edges(base_dir=grown, out_dir=second, files=next_files)
    assert len(list(second.glob("*.md"))) == 3
    assert len(json.loads((second / "edges.json").read_text())) == 2
    question = kg_label.mnist_start_prompt(load_policy_markdown(second))
    assert question.startswith(kg_label.MNIST_QUESTION + "\n\nRules\n- ")
    assert question.count("\n- ") == 2 and "MD." not in question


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


@pytest.mark.parametrize("missing", ["MD.root.md", "edges.json"])
def test_requires_the_root_and_an_edge_manifest(graph, missing):
    (graph / missing).unlink()
    with pytest.raises(ValueError):
        start_digits.parse(reply(), base_dir=graph)


@pytest.mark.parametrize(("old", "new"), [
    ("type: subtype_of", "type: confused_with"),
    ("to: MD.root", "to: MD.digit.0"),
    ("parent: MD.root", "parent: MD.digit.0"),
    ("version: MNIST_Digits.v0.0", "version: MNIST_Digits.v0.1"),
])
def test_root_boundaries_require_the_single_declared_edge(graph, old, new):
    files, _, _ = start_digits.parse(reply(), base_dir=graph)
    name, content = next(iter(files.items()))
    assert validate_candidate(base_dir=graph, files={name: content.replace(old, new)}, removed=[])


def test_digit_inventory_is_replay_only(graph, tmp_path):
    from scripts import build_digit_start as archive

    assert archive.size(archive.BASE) == (11, 10)
    assert archive.BASE.parent.name == "mnist-label-inventory"
    assert archive.seed_prompts(archive.BASE)["user"] == kg_label.MNIST_QUESTION
    assert archive.archived_prompt(archive.BASE) == kg_label.brief_prompt(load_policy_markdown(graph))
    with pytest.raises(ValueError):
        kg_label.mnist_start_prompt(load_policy_markdown(archive.BASE))
    with pytest.raises(ValueError):
        start_digits.parse(reply(), base_dir=archive.BASE)
    files, _, _ = archive.archived_rule(reply(), archive.BASE, [])
    assert next(iter(files.values())).count("type: confused_with") == 2
    copy = shutil.copytree(archive.BASE, tmp_path / "archive")
    (copy / "MD.digit.0.md").write_text("# Digit 0 with an added hint")
    with pytest.raises(ValueError):
        archive.archived_prompt(copy)
