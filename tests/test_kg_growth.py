"""Regression checks against aggregates only. No image access or paid calls."""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from scripts.build_kg_growth import MODELS, RUN, check_blocks
from scripts.replay_kg_edits import changes, overlay


@pytest.fixture(scope="module")
def report():
    text = (Path(__file__).resolve().parents[1] / "web" / "kg-growth.json").read_text()
    assert not re.search(r'(?i)image_id|sample_id|dev_golden_|/users/|data:image|sme_truth|https?://|messages|api_key', text)
    return json.loads(text)


def test_stack_preserves_previous_edits_and_refuses_conflicting_rules():
    assert overlay(None, "new", None) == "new"
    assert overlay(None, "new", "taken") is None
    assert overlay("a\nb\n", "a\nc\n", "d\nb\n") == "d\nc\n"
    assert overlay("a\nb\n", "a\nc\n", "a\nd\n") is None
    assert overlay("a\nb\n", "a\nc\n", "b\nb\n") is None
    with pytest.raises(ValueError):
        overlay("a\nb\n", "d\nc\n", "a\nb\n")


def test_replay_refuses_deletions_and_multi_rule_changes(tmp_path):
    base, proposal = tmp_path / "base", tmp_path / "proposal"
    base.mkdir()
    proposal.mkdir()
    (base / "old.md").write_text("a")
    with pytest.raises(ValueError, match="deleted"):
        changes(base, proposal)
    (proposal / "old.md").write_text("b")
    assert changes(base, proposal) == ("old.md", "a", "b")
    (proposal / "new.md").write_text("c")
    with pytest.raises(ValueError, match="unexpected"):
        changes(base, proposal)
    assert (base / "old.md").read_text() == "a"


def test_recheck_requires_the_original_group_membership_for_each_reader():
    groups = [["a", "b"], ["c", "d"]]
    rows = [dict(model_id=m, batch_index=i, image_id=j) for m in MODELS for i, g in enumerate(groups) for j in g]
    check_blocks(rows, groups)
    rows[-1]["batch_index"], rows[-3]["batch_index"] = 0, 1
    with pytest.raises(ValueError, match="group"):
        check_blocks(rows, groups)


def check_pair(start, end, fixed, lost):
    for reading in (start, end):
        assert [r["model"] for r in reading] == ["panel", *MODELS]
        for r in reading:
            assert r["unanswered"] == 0
            assert 0 <= r["caught"] <= 100 and 0 <= r["false_alarms"] <= 100
            assert r["correct"] == r["caught"] + 100 - r["false_alarms"]
    assert end[0]["correct"] - start[0]["correct"] == fixed - lost


def test_five_steps_are_traceable_without_counting_rejected_drafts(report):
    assert report["experiment_id"] == RUN
    assert report["run_number"] == 14
    assert len(report["steps"]) == 5
    assert sum(s["anchors"]["panel_errors"] for s in report["steps"]) == 10
    assert sum(s["anchors"]["minority_errors"] for s in report["steps"]) == 22
    active = report["start"]
    size = report["start_nodes"], report["start_edges"]
    for k, s in enumerate(report["steps"], 1):
        assert s["iteration"] == k and s["feedback_steps"] == k - 1
        assert 0 < s["anchors"]["errors"] <= 10 and 0 < s["anchors"]["correct"] <= 5
        assert s["attempts"] == s["invalid_attempts"] + len(s["screens"])
        assert bool(s["rows"]) == bool(s["training"] and s["training"]["passed"])
        if s["rows"]:
            assert s["initial_baseline"] == active
            check_pair(active, s["first_reading"], s["initial_fixed"], s["initial_wrong"])
            check_pair(s["baseline"], s["rows"], s["fixed"], s["newly_wrong"])
            assert s["rechecked"] == s["initial_fixed"] + s["initial_wrong"]
            assert s["recheck_group_images"] % 10 == 0
        if s["kept"]:
            assert s["rows"] and s["sign_p"] <= .1
            active = s["first_reading"]
            size = s["candidate_nodes"], s["candidate_edges"]
    assert report["final"] == active
    assert (report["final_nodes"], report["final_edges"]) == size
    assert sum(r["drafter_cost_usd"] for r in report["steps"]) == pytest.approx(report["drafter_cost_usd"], abs=.000005)


def test_each_request_and_dollar_belongs_to_one_arm(report):
    ids = set()
    for arm in (report, report["replay"]):
        total = arm.get("drafter_cost_usd", 0)
        for p in arm["passes"]:
            assert p["run_id"] not in ids
            assert bool(p["errors"]) == bool(p.get("excluded"))
            ids.add(p["run_id"])
            total += p["cost_usd"]
            assert set(p["requests"]) == set(MODELS)
            for groups in p["requests"].values():
                assert groups == ({"10": 1, "6": 1} if p["images"] == 16 else {"10": p["images"] // 10})
        assert total == pytest.approx(arm["cost_usd"], abs=.000001)
    replay = report["replay"]
    assert len(replay["checks"]) == 3
    assert sum(not p.get("excluded") for p in replay["passes"]) == sum(s["applied"] for s in replay["steps"]) + 4
    assert replay["checks"][0]["start"] == report["start"]
    assert replay["checks"][0]["final"] == replay["steps"][-1]["rows"]
    for step, actual in zip(replay["steps"], report["steps"]):
        assert step["source_attempt"] == actual["screens"][0]["attempt"]
        assert step["rule"] == actual["screens"][0]["rule"]
        for screen in actual["screens"]:
            assert screen["node"] and bool(screen["parent"]) == screen["added"]
    assert len({s["policy_fingerprint"] for s in replay["steps"]}) == 5
    for pair in replay["checks"]:
        check_pair(pair["start"], pair["final"], pair["fixed"], pair["newly_wrong"])
