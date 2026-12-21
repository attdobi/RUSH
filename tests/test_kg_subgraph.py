"""KG sub-graph routing (Attila's step 4, 2026-12-20): a router picks which
policy nodes the judge sees. Offline only: no provider is called."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.manifest import load_policy_markdown  # noqa: E402
from pipeline.policy_graph import subgraph as sg  # noqa: E402

POLICY = ROOT / "policy-graph" / "Generative_AI" / "v0.1"
ROUTING = ROOT / "data" / "policy-routing" / "Generative_AI.v0.1.json"
PLAN = ROOT / "data" / "split-plans" / "Generative_AI.seed42.fit100.gate100.val200.json"


def _policy():
    markdown = load_policy_markdown(POLICY)
    chunks = sg.split_bundle(markdown)
    return markdown, chunks, sg.node_meta(chunks), sg.load_edges(POLICY), sg.Routing.load(ROUTING)


def test_routing_file_names_real_nodes_with_distinct_questions() -> None:
    _, chunks, meta, _, routing = _policy()
    assert set(chunks) == set(meta)
    named = [*routing.always, *routing.applies_when]
    assert set(named) <= set(meta) and len(set(named)) == len(named)
    questions = list(routing.applies_when.values())
    assert len(set(questions)) == len(questions)
    # Applicability, never the verdict.
    assert not any("generat" in q.lower() for q in questions)


def test_nothing_applies_keeps_the_core_only() -> None:
    markdown, chunks, meta, edges, routing = _policy()
    sel = sg.select_nodes({n: 0.0 for n in routing.applies_when}, routing, meta, edges)
    assert set(routing.always) <= set(sel.selected)
    assert not set(routing.applies_when) & set(sel.selected)
    # Parents whose children are all routed do not come in on their own.
    assert "GA.visual_artifacts" not in sel.selected and "GA.surface_texture" not in sel.selected
    sub = sg.subgraph_markdown(chunks, sel.selected)
    assert len(sub) < 0.5 * len(markdown)


def test_closure_brings_parents_exceptions_and_boundaries() -> None:
    _, _, meta, edges, routing = _policy()
    probs = {n: 0.0 for n in routing.applies_when}
    probs.update({"GA.visual_artifacts.eyes": 0.9,
                  "GA.visual_artifacts.anatomy.hands": 0.25,
                  "GA.scene_geometry.inconsistent_perspective": 0.5,
                  "GA.visual_artifacts.text_symbols": None})       # unanswered: kept
    sel = sg.select_nodes(probs, routing, meta, edges, threshold=0.2)
    why = sel.reasons
    assert why["GA.visual_artifacts"] == "parent of GA.visual_artifacts.eyes"
    assert why["GA.exception.medical_prosthetic"].startswith("exception under")
    assert why["GA.boundary.cgi_game_render"].startswith("boundary_with from")
    assert why["GA.visual_artifacts.text_symbols"] == "router unsure (no answer)"
    assert "GA.visual_artifacts.repeated_details" not in sel.selected
    assert sel.selected == [n for n in meta if n in why]        # bundle order


def test_everything_selected_rebuilds_the_bundle_exactly() -> None:
    markdown, chunks, meta, edges, routing = _policy()
    sel = sg.select_nodes({n: 1.0 for n in routing.applies_when}, routing, meta, edges)
    assert sel.selected == list(meta)
    assert sg.subgraph_markdown(chunks, sel.selected) == markdown


def test_a_node_without_a_question_is_kept(tmp_path: Path) -> None:
    _, chunks, meta, edges, routing = _policy()
    routing.applies_when.pop("GA.visual_artifacts.repeated_details")
    sel = sg.select_nodes({n: 0.0 for n in routing.applies_when}, routing, meta, edges)
    assert sel.reasons["GA.visual_artifacts.repeated_details"] == "no routing question (kept)"


def test_dry_run_writes_routing_labels_and_summary(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RUSH_PORTABLE", "1")
    from scripts import run_kg_subgraph as kgs

    out = tmp_path / "run"
    code = kgs.main(["--split-plan", str(PLAN), "--limit", "4", "--out", str(out),
                     "--arms", "full,subgraph,subgraph_compressed"])
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["live"] is False and summary["n_images"] == 4
    arms = {(row["judge"], row["arm"]) for row in summary["arms"]}
    assert len(arms) == 2 * 3
    chars = summary["router"]["mean_policy_chars"]
    assert chars["subgraph_compressed"] <= chars["subgraph"] <= chars["full"]
    routes = [json.loads(line) for line in (out / "routing.jsonl").read_text().splitlines()]
    assert len(routes) == 4 and all(len(r["probabilities"]) == 10 for r in routes)
    labels = (out / "labels.jsonl").read_text().splitlines()
    assert len(labels) == 4 * 2 * 3
    assert (out / "summary.md").read_text().startswith("# Knowledge graph with a router")


def test_live_needs_a_cap_and_estimate_calls_nothing(capsys, monkeypatch) -> None:
    monkeypatch.setenv("RUSH_PORTABLE", "1")
    from scripts import run_kg_subgraph as kgs

    assert kgs.main(["--split-plan", str(PLAN), "--live", "--allow-spend"]) == 2
    assert kgs.main(["--split-plan", str(PLAN), "--arms", "everything"]) == 2
    assert kgs.main(["--split-plan", str(PLAN), "--estimate"]) == 0
    est = json.loads(capsys.readouterr().out)
    assert est["router_calls"] == 200 and est["judge_calls"] == 200 * 2 * 2
    assert est["assumed_usd"]["total"] > 0
