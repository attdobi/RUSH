"""Synthetic, offline coverage for the MNIST growth audit."""
from __future__ import annotations

import json
from shutil import copytree
from types import SimpleNamespace

import pytest

from scripts import build_digit_start as audit


def readings(truth):
    return [dict(model_id=model, image_id=i, label=d, confidence=.75, justification="private cue")
            for i, d in truth.items() for model in audit.PANEL]


def test_full_denominator_and_decided_only_rates_differ_on_ties():
    truth = {"private-" + d: d for d in audit.DIGITS}
    before, after = readings(truth), readings(truth)
    before[1]["label"], before[2]["label"] = "4", "6"  # Tie on zero.
    before[3]["label"] = before[4]["label"] = "7"  # Majority wrong on one.
    after[6]["label"] = after[7]["label"] = "3"  # Newly wrong on two.
    left, right = audit.score_pair(before, after, truth)
    panel = left[0]
    assert panel["ties"] == 1 and panel["ties_by_digit"] == [1] + [0] * 9
    assert panel["matrix"][1][7] == 1 and sum(panel["matrix"][0]) == 0
    assert panel["correct"] == 8 and panel["answered"] == 9
    assert panel["recall"] == .8 and panel["answered_recall"] == pytest.approx(8/9)
    assert panel["fpr"] == pytest.approx(1/90, abs=1e-6)
    assert panel["answered_fpr"] == .0125
    assert [r["ties"] for r in left[1:]] == [0, 0, 0]
    assert [r["model"] for r in left] == ["panel", *audit.PANEL]
    assert [right[0][k] for k in ("fixed", "lost", "common", "both_answered")] == [2, 1, 10, 9]
    comparison = audit.comparison(before, after, truth)
    assert panel["recall"] == comparison["recall_before"] and panel["fpr"] == comparison["fpr_before"]
    assert right[0]["fixed"] == comparison["flips"]["good"]
    assert "private" not in json.dumps(left + right)


def test_abstention_or_omitted_vote_is_not_a_tie():
    truth = {"a": "0"}
    votes = readings(truth)
    with pytest.raises(ValueError, match="vote"):
        audit.scores(votes[:-1], truth)
    with pytest.raises(ValueError, match="vote"):
        audit.scores([votes[0], votes[1], votes[1]], truth)
    with pytest.raises(ValueError, match="metrics"):
        audit.scores(votes, truth, stored={})
    votes[1]["label"] = audit.TASK.abstain
    with pytest.raises(ValueError, match="vote"):
        audit.scores(votes, truth)


def test_reject_wrong_plan_before_accessing_manifest(monkeypatch):
    monkeypatch.setattr(audit, "MNIST_SAMPLE_MANIFEST", None)
    with pytest.raises(ValueError, match="plan"):
        audit.development_inputs(dict(fingerprint="other"))


@pytest.fixture
def seed(tmp_path):
    base = tmp_path / "v0.0"
    base.mkdir()
    for name, text in audit.start_digits.SEED.items():
        (base / name).write_text(text)
    (base / "edges.json").write_text(json.dumps(audit.start_digits.EDGES))
    return base


def test_initial_prompt_contains_no_label_stubs_or_rules(seed):
    assert audit.seed_prompts(seed)["user"] == audit.kg_label.MNIST_QUESTION
    (seed / "MD.digit.0.md").write_text("extra rule")
    with pytest.raises(ValueError, match="inventory"):
        audit.seed_prompts(seed)


def test_public_boundary_matches_review_and_scored_content(seed, tmp_path, monkeypatch):
    raw = json.dumps(dict(title="Stroke crossing", pair="17", summary="Check the top bar.",
                          rule="Favor 7 over 1 when a long bar crosses the top."))
    dst = copytree(seed, tmp_path / "candidates" / "k1-screen1")
    files, _, _ = audit.start_digits.parse(raw, base_dir=seed)
    name, content = next(iter(files.items()))
    (dst / name).write_text(content)
    (tmp_path / "agents").mkdir()
    doc = dict(messages=[], raw_response=raw)
    (tmp_path / "agents" / "k1-drafter.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Unreviewed"):
        audit.reviewed_rule(tmp_path, seed, 1, 1, [])
    monkeypatch.setattr(audit, "REVIEWED", {(1, 1): audit.digest(raw)})
    result = audit.reviewed_rule(tmp_path, seed, 1, 1, [])
    assert result["pair"] == "17" and result["text"] == json.loads(raw)["rule"]
    (dst / name).write_text(content + "unreviewed")
    with pytest.raises(ValueError, match="differs"):
        audit.reviewed_rule(tmp_path, seed, 1, 1, [])


def test_writer_anchors_distinguish_tie_and_wrong_majority(seed, monkeypatch):
    runner = object.__new__(audit.DigitStart)
    runner.state = dict(cycles=[])
    runner.version, runner.folder = seed, seed.parent
    runner.truth = {"private-a": "1", "private-b": "4", "private-c": "8"}
    runner.feedback_row = dict(recall=.92, fpr=.009)
    runner.passes = [dict(costs={})]
    votes = readings(runner.truth)
    votes[0]["label"], votes[1]["label"] = "2", "3"
    votes[3]["label"] = votes[4]["label"] = "7"
    evidence = [dict(image_id=i, sme_truth=d, votes=[v for v in votes if v["image_id"] == i],
                     decision_counts=dict(right=3, wrong=0) if d == "8" else dict(right=1, wrong=2))
                for i, d in runner.truth.items()]
    c = dict(k=1, drafter_feedback=dict(edit_history_rows=0, error_mix={}, current_recall=.92, current_fpr=.009),
             metrics=dict(train=audit.exp.panel_metrics(votes, runner.truth, task=audit.TASK)))
    packet = dict(cycle_k=1, base_version=seed.name, misaligned_samples=evidence[:2], aligned_samples=evidence[2:],
                  error_mix={}, gate_context=dict(current_recall=.92, current_fpr=.009))
    messages = [{}, dict(content=[dict(text=json.dumps(dict(policy_markdown=audit.writer_markdown(seed))))])]
    monkeypatch.setattr(audit, "verify_packet", lambda *a, **kw: (dict(errors=2, correct=1), messages, packet))
    monkeypatch.setattr(audit.kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    result = runner.writer_context(c, {}, set(runner.truth), votes)
    anchors = result["anchors"]
    assert (anchors["panel_errors"], anchors["ties"], anchors["minority_errors"]) == (1, 1, 0)
    assert anchors["wrong_votes"] == 4 and anchors["images"] == 3
    assert "private" not in json.dumps(result)
    runner.feedback_row["fpr"] = .1
    with pytest.raises(ValueError, match="feedback"):
        runner.writer_context(c, {}, set(runner.truth), votes)


def test_partial_experiments_cannot_export():
    runner = object.__new__(audit.DigitStart)
    runner.state = dict(status="running")
    with pytest.raises(ValueError, match="Incomplete"):
        runner.report()


def test_child_ledger_rejects_wrong_cost_group_image_and_study(tmp_path, monkeypatch):
    rid, version = "20260101T123456-a0a0a0a0", "MNIST_Digits.v0.0"
    models = audit.PANEL
    ids = [f"sample-{i}" for i in range(10)]
    hashes = {i: "digest-" + i for i in ids}
    usage = {m: dict(priced_images=10, physical_requests=1, unverified_request_groups=0,
                     request_size_histogram={"10": 1}, total_cost_usd=.01) for m in models}
    m = dict(run_id=rid, status="completed", dry_run=False, area=audit.AREA, split="dev_golden",
             sample_manifest_path=str(audit.MNIST_SAMPLE_MANIFEST), batch_order="mixed", batch_size=10, concurrency=4,
             policy_graph_version=version, prompt_version=audit.kg_label.BRIEF, models=[dict(model_id=x) for x in models],
             sample_ids=ids, cost=dict(total_cost_usd=.03, per_model=usage))
    votes = readings(dict.fromkeys(ids, "4"))
    bill = []
    for v in votes:
        v.update(run_id=rid, labeler_id=v["model_id"], prepared_image_sha256=hashes[v["image_id"]],
                 prompt_version=audit.kg_label.BRIEF, policy_graph_version=version)
        bill.append(dict(run_id=rid, image_id=v["image_id"], model_id=v["model_id"], batch_index=1, cost_usd=.001))
    monkeypatch.setattr(audit, "DATA", tmp_path)
    monkeypatch.setattr(audit, "read", lambda path: m)
    monkeypatch.setattr(audit.exp, "load_votes", lambda path: votes)
    monkeypatch.setattr(audit, "lines", lambda path: bill)
    monkeypatch.setattr(audit.kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))

    def collect():
        return audit.child_pass(rid, [ids], hashes, version, dict(run_id=rid, models=usage))[1]

    report = collect()
    assert report["cost_usd"] == .03 and report["costs"]["panel"] == .03
    assert report["costs"][models[0]] == .01 and "sample-" not in json.dumps(report)
    for target, key, value in [(bill[0], "cost_usd", .01), (bill[0], "batch_index", 2),
                               (votes[0], "prepared_image_sha256", "mismatch"), (m, "area", "Generative_AI")]:
        old = target[key]
        target[key] = value
        with pytest.raises(ValueError):
            collect()
        target[key] = old


def expanded_plan():
    from pipeline.experiment.split_plan import SCHEMA, plan_fingerprint

    plan = dict(schema=SCHEMA, area=audit.AREA, development_only=True, seed=42,
                pool_split="dev_golden", validation_split="validation",
                fit_ids=[f"fit-{i}" for i in range(200)], gate_ids=[f"gate-{i}" for i in range(200)],
                validation_ids=[f"locked-{i}" for i in range(1000)],
                leak_checks=dict(sha256_disjoint=True, base=audit.PLAN, id_and_source_history=True,
                                 retained_gate=148, retained_original_fit=38, historical_fit_in_gate=0,
                                 historical_gate_in_fit=0, protected_role_overlap=0))
    plan["fingerprint"] = plan_fingerprint(plan)
    return plan


def test_expanded_plan_checks_history_separately_from_role_membership(monkeypatch):
    plan = expanded_plan()
    monkeypatch.setattr(audit, "EXPANDED_PLAN", plan["fingerprint"])
    audit.check_plan(plan, expanded=True)
    groups = audit.development_batches(plan, batch_n=40, steps=5, seed=42)
    assert [len(g) for g in groups] == [40] * 5
    assert sorted(i for group in groups for i in group) == sorted(plan["fit_ids"])
    with pytest.raises(ValueError, match="plan"):
        audit.check_plan(plan)
    for name, value in (("historical_fit_in_gate", 1), ("historical_gate_in_fit", 1),
                        ("protected_role_overlap", 1), ("id_and_source_history", False), ("retained_gate", 200)):
        invalid = dict(plan, leak_checks={**plan["leak_checks"], name: value})
        with pytest.raises(ValueError, match="Historical"):
            audit.check_plan(invalid, expanded=True)
    plan["fit_ids"][0] = plan["gate_ids"][0]
    with pytest.raises(ValueError, match="leaks"):
        audit.check_plan(plan, expanded=True)


def test_expanded_run_and_draft_pins_are_separate(tmp_path, monkeypatch):
    (tmp_path / "digits").mkdir()
    pointer = tmp_path / "digits" / "id"
    for expanded, wrong in ((False, audit.EXPANDED_RUN), (True, audit.RUN)):
        pointer.write_text(wrong)
        with pytest.raises(ValueError, match="Wrong experiment"):
            audit.DigitStart(tmp_path, expanded=expanded)
    (tmp_path / "agents").mkdir()
    raw = "synthetic response"
    (tmp_path / "agents" / "k1-drafter.json").write_text(json.dumps(dict(messages=[], raw_response=raw)))
    monkeypatch.setattr(audit, "REVIEWED", {(1, 1): audit.digest(raw)})
    with pytest.raises(ValueError, match="Unreviewed"):
        audit.reviewed_rule(tmp_path, tmp_path, 1, 1, [], expanded=True)


def test_two_closed_steps_cannot_complete_five_step_run():
    runner = object.__new__(audit.DigitStart)
    runner.planned_steps = 5
    runner.state = dict(status="completed", cycles=[dict(k=k) for k in range(3)])
    with pytest.raises(ValueError, match="Incomplete"):
        runner.report()


def test_perfect_majority_cannot_pass_screen_even_when_one_judge_improves(monkeypatch):
    runner = object.__new__(audit.DigitStart)
    runner.expanded, runner.run = True, audit.EXPANDED_RUN
    runner.version, runner.folder = audit.BASE, None
    runner.truth = {str(i): str(i % 10) for i in range(40)}
    before, after = readings(runner.truth), readings(runner.truth)
    before[0]["label"] = "7"
    runner.train_costs = None
    runner.passes = [dict(cost_usd=.01, costs=None)]
    runner.read = lambda *a, **kw: after
    monkeypatch.setattr(audit, "reviewed_rule", lambda *a, **kw: {})
    result = audit.exp.screen_draft_rule(audit.comparison(before, after, runner.truth), **audit.TOLERANCE)
    entry = dict(run_id="test", attempt=1, cost_usd=.01, **result)
    screen = runner.screen(dict(k=3), set(runner.truth), before, entry)
    assert not screen["passed"] and screen["fixed"] == screen["newly_wrong"] == 0
    assert screen["rows"][1]["fixed"] == 1
    assert "40/40" in screen["reason"]
