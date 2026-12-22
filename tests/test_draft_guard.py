"""Offline regression checks for graph edits from draft through publication."""
import json

import pytest

from pipeline import experiment as exp
from pipeline import policy_diff
from pipeline.draft_validation import ERROR_HINTS
from scripts import run_experiment as driver


ROOT = """---
id: GA.root
version: Generative_AI.v0.1
area: Generative_AI
title: Image rules
node_type: root
polarity: mixed
parent: null
coverage_target: {}
edges: []
---

## Decision rule
Inspect the whole image.
"""
GOOD = ROOT + "Trace the contour of each object.\n"
BAD = ROOT + "<!-- private diagnostic -->\n"
CHILD = (ROOT.replace("GA.root", "GA.line").replace("node_type: root", "node_type: category")
         .replace("parent: null", "parent: GA.root")
         .replace("edges: []", "edges:\n  - {type: subtype_of, to: GA.root}"))


@pytest.fixture
def base(tmp_path):
    folder = tmp_path / "policy-graph/Generative_AI/v0.1"
    folder.mkdir(parents=True)
    (folder / "GA.root.md").write_text(ROOT)
    (folder / "edges.json").write_text("[]")
    return folder


def test_manual_approval_rechecks_disk_before_minting(base, tmp_path):
    p = policy_diff.propose_diff(repo_root=tmp_path, run_id="case", proposed_files={"GA.root.md": GOOD})
    staged = tmp_path / "data/policy_proposals" / p["proposal_id"] / "proposed/GA.root.md"
    staged.write_text(BAD)
    with pytest.raises(ValueError, match="hidden_comment"):
        policy_diff.accept_proposal(repo_root=tmp_path, proposal_id=p["proposal_id"])
    assert sorted(base.parent.iterdir()) == [base]
    assert policy_diff.get_proposal(repo_root=tmp_path, proposal_id=p["proposal_id"])["status"] == "pending"


def test_approval_requires_the_scored_version_and_rebuilds_declared_edges(base, tmp_path):
    files = {"GA.line.md": CHILD}
    judged = exp.materialize_candidate(base_dir=base, out_dir=tmp_path / "graded", files=files, removed=[])
    expected = policy_diff.candidate_contents(judged)
    p = policy_diff.propose_diff(repo_root=tmp_path, run_id="case", proposed_files=files)
    params = dict(repo_root=tmp_path, proposal_id=p["proposal_id"], expected_candidate=expected)
    staged = tmp_path / "data/policy_proposals" / p["proposal_id"] / "proposed/GA.line.md"
    staged.write_text(CHILD + "A different, well formed rule.")
    with pytest.raises(ValueError, match="differs from the scored candidate"):
        policy_diff.accept_proposal(**params)
    assert sorted(base.parent.iterdir()) == [base]
    staged.write_text(CHILD)
    accepted = tmp_path / policy_diff.accept_proposal(**params)["path"]
    assert policy_diff.candidate_contents(accepted) == expected
    assert json.loads((accepted / "edges.json").read_text())[0]["source_node_id"] == "GA.line"
    assert json.loads((base / "edges.json").read_text()) == []


@pytest.fixture
def worker(tmp_path, monkeypatch, base):
    """Synthetic examples, a deterministic writer and no subprocesses or paid transport."""
    manifest = tmp_path / "examples.jsonl"
    manifest.write_text("".join(
        json.dumps(dict(sample_id=f"seed{i}", label="ai_generated" if i % 2 else "not_ai_generated",
                        label_int=i % 2, split="dev_golden", truth_tier="gold",
                        repo_rel_path=f"seed{i}.jpg")) + "\n" for i in range(16)))
    attempts = []
    requests = []

    def read(*, sample_ids, label, models, live, **kwargs):
        assert not live
        requests.append(label)
        folder = tmp_path / "data/runs" / f"pass{len(requests)}"
        (folder / "scoring").mkdir(parents=True)
        correct = "screen" in label or "candidate" in label
        records = []
        for i in sample_ids:
            positive = int(i[4:]) % 2 == 1
            truth = "gen_ai" if positive else "not_gen_ai"
            guess = "gen_ai" if positive == correct else "not_gen_ai"
            votes = [dict(image_id=i, model_id=m, label=guess) for m in models]
            records.append(dict(image_id=i, sme_truth=truth, votes=votes))
        (folder / "label_votes.jsonl").write_text("".join(
            json.dumps(v) + "\n" for r in records for v in r["votes"]))
        (folder / "scoring/misalignment.json").write_text(json.dumps({"records": records}))
        return dict(run_id=folder.name, errored_calls=0)

    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "_run_child", read)
    monkeypatch.setattr(driver.signal, "signal", lambda *args: None)
    monkeypatch.setattr(driver, "_run_cost", lambda _: 0.01)

    def run(replies, *args):
        def chat(messages, **_):
            attempts.append(messages)
            content = replies[len(attempts) - 1]
            files = content if isinstance(content, dict) else {"GA.root.md": content}
            return json.dumps({"files": [dict(path=path, change="modified", content=body)
                                         for path, body in files.items()]})

        monkeypatch.setattr(exp, "fake_drafter_callable", lambda _: chat)
        assert driver.main(["--area", "Generative_AI", "--manifest", str(manifest), "--models", "judge-a,judge-b",
                            "--policy-version", "v0.1", "--seed", "2", "--k-max", "1", "--batch-n", "4", "--test-n", "4",
                            "--gate-mode", "metric_only", "--gate-reask", "0",
                            "--draft-attempts", "1", *args]) == 0
        path = next((tmp_path / "data/experiments").glob("*/experiment.json"))
        return json.loads(path.read_text()), requests, attempts

    return run


@pytest.mark.parametrize("screen", ["on", "off"])
def test_invalid_edit_does_not_reach_judges_or_staging(worker, tmp_path, screen):
    state, requests, attempts = worker([BAD], "--draft-screen", screen)
    cycle = state["cycles"][1]
    assert len(attempts) == 1 and len(requests) == 2  # baseline and original training pass
    assert cycle["draft_validation"] == [dict(attempt=1, passed=False, errors=["hidden_comment"])]
    assert cycle["status"] == "skipped" and cycle["n_changes_applied"] == 0
    assert cycle["cost_usd"] == 0.01 and state["cost_usd_total"] == 0.02
    assert "private diagnostic" not in json.dumps(cycle)
    assert not (tmp_path / "data/policy_proposals").exists()


def test_only_repaired_edit_can_be_scored_or_promoted(worker):
    state, requests, attempts = worker([BAD, GOOD], "--draft-attempts", "2")
    cycle = state["cycles"][1]
    assert [row["passed"] for row in cycle["draft_validation"]] == [False, True]
    assert cycle["draft_screen"]["screens"][0]["attempt"] == 2
    assert len(requests) == 4 and len(attempts) == 2
    assert ERROR_HINTS["hidden_comment"] in json.loads(attempts[-1][-1]["content"])["repairs"]
    assert "private diagnostic" not in json.dumps(attempts[-1])
    assert cycle["status"] == "accepted"


def test_failed_single_attempt_gives_next_cycle_only_safe_feedback(worker):
    state, requests, attempts = worker([BAD, GOOD], "--k-max", "2")
    assert len(requests) == 5 and len(attempts) == 2
    followup = json.dumps(attempts[-1])
    assert ERROR_HINTS["hidden_comment"] in followup and "private diagnostic" not in followup
    assert state["cycles"][2]["status"] == "accepted"


def test_omitted_sibling_is_rejected_after_clipping(worker):
    reply = {"GA.root.md": GOOD + "[[GA.line]]", "GA.line.md": CHILD}
    state, requests, _ = worker([reply], "--max-changes", "1")
    assert len(requests) == 2
    cycle = state["cycles"][1]
    assert cycle["edit_clipped"] and "dangling_link" in cycle["draft_validation"][0]["errors"]


def test_bad_last_draft_does_not_contaminate_prior_stack(worker, base):
    state, requests, _ = worker([{"GA.line.md": CHILD}, BAD], "--k-max", "2", "--stack-size", "2")
    final = state["cycles"][-1]
    assert final["stack_gate"]["cycles"] == [1]
    assert "hidden_comment" in final["own_draft"]["error"]
    assert len(requests) == 5
    accepted = base.parent / state["current_version"]
    assert (accepted / "GA.line.md").read_text() == CHILD
    assert (accepted / "GA.root.md").read_text() == ROOT


def test_combined_stack_must_be_revalidated_before_gate(worker, monkeypatch, tmp_path):
    # Each draft on its own passes, but the resulting combined change is malformed.
    original = exp.policy_dir_changes

    def broken_merge(base_dir, cand_dir):
        files, removed = original(base_dir, cand_dir)
        files["GA.root.md"] = BAD
        return files, removed

    monkeypatch.setattr(exp, "policy_dir_changes", broken_merge)
    state, requests, _ = worker([GOOD, GOOD + "More detail."], "--k-max", "2", "--stack-size", "2")
    assert len(requests) == 5  # baseline, training and screen for each draft
    final = state["cycles"][-1]
    assert final["stack_gate"]["validation_errors"] == ["hidden_comment"]
    assert final["status"] == "failed" and final["stack_outcome"] == "failed"
    assert state["current_version"] == "v0.1"
    assert not (tmp_path / "data/policy_proposals").exists()
