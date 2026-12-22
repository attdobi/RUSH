"""Check the published comparison without access to the training data or any APIs."""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from scripts.build_focused_batches import ARMS
from scripts.build_kg_schedules import MODELS


@pytest.fixture(scope="module")
def report():
    raw = (Path(__file__).resolve().parents[1] / "web" / "focused-batches.json").read_text()
    assert not re.search(r'(?i)image_id|sample_id|train_ids|dev_golden_|data:image|sme_truth|https?://|messages|api_key', raw)
    return json.loads(raw)


def test_shared_training_pool_and_different_grouping(report):
    assert report["schema"] == "rush.focused-batches/1"
    assert report["area"] == "Generative_AI"
    assert re.fullmatch("[0-9a-f]{64}", report["schedule_sha256"])
    mixed, focused = report["arms"]
    assert mixed["plan"] == focused["plan"]
    assert 0 <= report["starting_disagreements"] <= 200
    assert [s["train_positive"] for s in mixed["steps"]] == [s["train_positive"] for s in focused["steps"]]
    assert [s["prior_misses"] for s in mixed["steps"]] == [1, 4, 3, 1, 1]
    for s in focused["steps"]:
        assert s["prior_misses"] == 2 and s["topic"] and s["match_note"]
        assert 0 <= s["unanimous_matches"] <= s["matched_controls"] <= 4
        if s["training"]:
            assert s["rule_fit"]
    for a in (mixed, focused):
        assert sum(s["recurring"] for s in a["steps"]) == 9
        assert sum(s["train_positive"] for s in a["steps"]) == 40
        assert len(a["steps"]) * a["train_batch"] == 80


def test_scores_and_roles(report):
    def full(rows):
        assert [r["model"] for r in rows] == ["panel", *MODELS]
        for row in rows:
            assert row["unanswered"] == 0
            assert 0 <= row["caught"] <= 100 and 0 <= row["false_alarms"] <= 100
            assert row["correct"] == row["caught"] + 100 - row["false_alarms"]

    for a in report["arms"]:
        assert (a["run_number"], a["experiment_id"]) == ARMS[a["kind"]]
        current = a["start"]
        version = "v0.1"
        full(current)
        for k, s in enumerate(a["steps"], 1):
            assert s["iteration"] == k
            assert s["attempts"] == s["invalid_attempts"] + len(s["screens"]) <= 2
            assert s["target_errors"] <= s["prior_misses"]
            assert s["target_shown"] + s["target_controls"] + s["target_absent"] == s["prior_misses"]
            assert s["anchors"]["errors"] <= 10
            assert s["unanimous_controls"] <= s["anchors"]["correct"] <= 5
            if not s["writer_excluded"]:
                assert s["unanimous_controls"] == s["anchors"]["correct"]
            assert s["training"] == (s["screens"][-1] if s["screens"] else None)
            for r in s["screens"]:
                assert r["target_fixed"] <= min(r["fixed"], s["target_errors"])
                assert r["target_lost"] <= min(r["newly_wrong"], s["prior_misses"] - s["target_errors"])
                assert r["matched_errors"] <= r["control_errors"] <= r["newly_wrong"]
                assert r["after"][0]["correct"] - r["before"][0]["correct"] == r["fixed"] - r["newly_wrong"]
            assert bool(s["rows"]) == bool(s["training"] and s["training"]["passed"])
            if s["rows"]:
                assert s["initial_baseline"] == current
                assert s["rechecked"] == s["initial_fixed"] + s["initial_wrong"]
                for before, after, fixed, lost in (
                    (current, s["first_reading"], s["initial_fixed"], s["initial_wrong"]),
                    (s["baseline"], s["rows"], s["fixed"], s["newly_wrong"]),
                ):
                    full(before)
                    full(after)
                    assert after[0]["correct"] - before[0]["correct"] == fixed - lost
            if s["kept"]:
                assert s["rows"] and s["sign_p"] <= .1
                version = f"v{a['run_number']}.{k}"
                current = s["first_reading"]
            assert s["version"] == version
        assert a["final_version"] == version
        assert a["final"] == current


def test_audit_is_complete_and_charged_once(report):
    ids = set()
    expected = 0
    for arm in report["arms"]:
        total = arm["drafter_cost_usd"]
        assert total == pytest.approx(sum(s["drafter_cost_usd"] for s in arm["steps"]), abs=.000005)
        for p in arm["passes"]:
            assert p["run_id"] not in ids
            ids.add(p["run_id"])
            if p["errors"]:
                assert arm["kind"] == "focused" and p["iteration"] == 4 and p["role"].endswith("reading 3")
                assert p["errors"] == 8 and p["missing_scored"] == 1 and p["missing_context"] == 7
                assert p["majority_invariant"] is True
            total += p["cost_usd"]
            assert set(p["requests"]) == set(MODELS)
            for groups in p["requests"].values():
                assert groups == ({"10": 1, "6": 1} if p["images"] == 16 else {"10": p["images"] // 10})
        assert arm["cost_usd"] == pytest.approx(total, abs=.000001)
        expected += total
    assert sum(p["errors"] for a in report["arms"] for p in a["passes"]) == 8
    assert report["cost_usd"] == pytest.approx(expected, abs=.000001)
