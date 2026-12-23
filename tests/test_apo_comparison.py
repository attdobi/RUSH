"""Synthetic fixtures for the public comparison. No private runs are needed."""
import base64
import hashlib
import json

import pytest

from scripts import build_apo_comparison as report


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_scores_count_unanswered_and_pair_by_id():
    truth = {"a": "gen_ai", "b": "gen_ai", "c": "not_gen_ai", "d": "not_gen_ai"}
    old = {"d": "gen_ai", "c": "not_gen_ai", "a": None, "b": "gen_ai"}
    new = {**truth, "b": "not_gen_ai"}
    row = report.measures(old, truth)
    assert row["right"] == 2 and row["unanswered"] == 1 and row["coverage"] == .75
    assert row["valid_accuracy"] == 2/3 and row["recall"] == row["fpr"] == .5
    assert row["tp"] == row["tn"] == row["fp"] == row["fn"] == 1
    pair = report.paired(old, new, truth)
    assert (pair["gained"], pair["lost"], pair["delta"]) == (2, 1, 1)
    assert pair["both_answered"] == 3 and pair["common_gained"] == pair["common_lost"] == 1
    with pytest.raises(ValueError, match="mismatched"):
        report.paired(old, {"a": "gen_ai"}, truth)


def test_macro_digit_metrics():
    truth = {"a": "0", "b": "0", "c": "1", "d": "2"}
    row = report.measures({**truth, "c": "0"}, truth)
    assert row["accuracy"] == .75
    assert row["recall"] == pytest.approx(2/3) and row["fpr"] == pytest.approx(1/6)


def test_absent_votes_require_errors_and_image_content_must_match(tmp_path):
    rid = report.PLAIN[report.GEN]
    folder = tmp_path / "runs" / rid
    first, second = report.JUDGES
    manifest = dict(area=report.GEN, run_id=rid, status="completed", dry_run=False,
                    policy_version="zero-shot", sample_ids=["private"], batch_size=10,
                    batch_size_overrides={second: 1}, batch_order="mixed",
                    policy_graph_version="example", prompt_version="v1")
    save(folder / "run_manifest.json", manifest)
    vote = dict(model_id=first, image_id="private", prepared_image_sha256="a"*64, label="gen_ai",
                run_id=rid, policy_graph_version="example", prompt_version="v1")
    save(folder / "label_votes.jsonl", vote)

    def read_votes(hashes):
        return report.labels(tmp_path, rid, report.GEN, "zero-shot", {"private": "gen_ai"}, hashes)

    with pytest.raises(ValueError, match="missing vote"):
        read_votes({})
    save(folder / "errors.jsonl", dict(model_id=second, image_id="private", error="sensitive"))
    rows, batches, order = read_votes({})
    assert rows[second]["private"] is None
    assert order == "mixed" and batches == {first: 10, second: 1}
    with pytest.raises(ValueError, match="image content"):
        read_votes({"private": "b"*64})
    save(folder / "run_manifest.json", {**manifest, "sample_ids": ["other"]})
    with pytest.raises(ValueError, match="IDs"):
        read_votes({})


def test_role_signatures_and_disjointness():
    plan = dict(area=report.GEN, seed=42, fingerprint="a"*64, leak_checks={"sha256_disjoint": True},
                fit_ids=[f"a{i}" for i in range(100)], gate_ids=[f"b{i}" for i in range(100)],
                validation_ids=[f"c{i}" for i in range(200)])
    summary = dict(fingerprint=plan["fingerprint"], gate_n=100)
    for role in ("fit", "gate", "validation"):
        ids = plan[role + "_ids"]
        summary[role + "_ids_sha256"] = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    state = dict(area=report.GEN, split_plan=summary, splits={"test_ids": plan["gate_ids"]})
    fit, bench = report.verify_plan(plan, state)
    assert not fit & bench
    plan["fit_ids"][0] = plan["validation_ids"][0]
    with pytest.raises(ValueError, match="disagree"):
        report.verify_plan(plan, state)
    summary["fit_ids_sha256"] = hashlib.sha256("\n".join(sorted(plan["fit_ids"])).encode()).hexdigest()
    with pytest.raises(ValueError, match="overlapping"):
        report.verify_plan(plan, state)


def test_drafter_attachments_and_redaction_provenance():
    anchors = [{"image_id": "secret", "sme_truth": "gen_ai"}]
    url = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8payload\xff\xd9").decode()
    part = {"type": "image_url", "image_url": {"url": url}}
    caption = {"type": "text", "text": "anchor secret — SME truth: gen_ai"}
    messages = [dict(role="user", content=[caption, part])]
    assert report.image_count(messages, anchors) == (1, "archived")
    part["image_url"]["url"] = "<image-bytes-omitted>"
    with pytest.raises(ValueError, match="unconfirmed"):
        report.image_count(messages, anchors)
    evidence = dict(aligned_images=1, misaligned_images=0)
    assert report.image_count(messages, anchors, evidence) == (1, "redacted")
    caption["text"] = "wrong label"
    with pytest.raises(ValueError, match="order or label"):
        report.image_count(messages, anchors, evidence)


def test_screen_and_gate_are_distinct_and_only_safe_verdict_is_exposed(tmp_path):
    gate = dict(decision="skip", decided_by="metric_rule", metric_pass=False,
                gate_model="openai/gpt-5.5", raw_response='{"decision":"skip","rationale":"private"}',
                flips={"good": 99}, comparison={"flips": {"good": 1, "bad": 3, "sign_p": .9375}})
    anchor = dict(image_id="private", sme_truth="gen_ai", votes=[{"label": "gen_ai"}])
    first = dict(k=1, status="stacked", stack_outcome="rejected", train_ids=["private"],
                 aligned_anchors=[anchor], anchors=[])
    second = dict(k=2, status="skipped", stack_gate={"cycles": [1]}, draft_screen={"passed": False},
                  train_ids=[], gate=gate, gate_reask={"first_reading": {"good": 1, "bad": 6},
                                                     "repeats": 2})
    state = dict(area=report.GEN, drafter_context="text_only", cycles=[{}, first, second])
    rows = report.history(tmp_path, state, {"private"})
    assert rows[0]["aligned_gen_ai"] == rows[0]["aligned_correct"] == rows[0]["single_vote"] == 1
    assert rows[0]["gated_at"] == 2 and rows[1]["stack"] == [1]
    assert rows[1]["outcome"] == "screen_failed"
    g = rows[1]["gate"]
    assert g["reviewer_decision"] == "skip" and g["metric_passed"] is False
    assert (g["gained"], g["lost"], g["first_lost"], g["rechecks"]) == (1, 3, 6, 2)
    assert "private" not in json.dumps(rows)
    with pytest.raises(ValueError, match="outside training"):
        report.history(tmp_path, state, set())


def test_tree_counts_hits_separately_from_kept_splits(tmp_path):
    metrics = {j: dict(n=200, accuracy=.55, n_abstained=0) for j in report.TREE_MODELS}
    quality = dict(hit_rate=.5, n_candidates=2, n_hits=1,
                   rule=dict(min_abs_separation=.2, min_router_agreement=.8))
    candidates = [dict(question_id="private", valid=True),
                  dict(valid=False, reject_reason="chance guard: private")]
    split = dict(status="accepted", chosen={"question_id": "private"}, candidates=candidates)
    cycle = dict(k=1, splits=[split], n_accepted=1)
    state = dict(experiment_id=report.TREE_FEEDBACK, status="completed", area=report.GEN,
                 dry_run=False, base_tree={"fingerprint": "v0"}, current_tree={"fingerprint": "v1"},
                 cost_usd_total=.7, n_accepted=1, cycles=[{}, cycle], drafter_quality=quality,
                 benchmark={"start": {"metrics": metrics}, "final": {"metrics": metrics}})
    save(tmp_path / "tree-experiments" / report.TREE_FEEDBACK / "experiment.json", state)
    row = report.tree_memo(tmp_path, report.TREE_FEEDBACK)
    assert row["accepted_cycles"] == [1] and row["before"][0]["right"] == 110
    assert row["drafter_quality"]["n_hits"] == 1
    assert row["cycles"][0]["reasons"] == {"kept": 1, "chance": 1}
    assert "private" not in json.dumps(row)


def test_flat_panel_can_hide_opposite_reader_changes():
    a, b = report.JUDGES
    truth = {"x": "gen_ai", "y": "not_gen_ai"}
    before = {a: {"x": "not_gen_ai", "y": "not_gen_ai"}, b: truth}
    after = {a: truth, b: {"x": "not_gen_ai", "y": "gen_ai"}}
    rows = report.judge_changes(before, after, truth)
    assert [r["changes"]["delta"] for r in rows] == [1, -2]
    assert rows[1]["after"]["fp"] == 1
    assert '"x"' not in json.dumps(rows)


def test_rechecks_with_only_positive_examples_can_still_return_negative(tmp_path):
    run = "20260101T000000-12345678"
    path = tmp_path / "runs" / run
    meta = dict(area=report.GEN, policy_version="v0.1", run_id=run, dry_run=False,
                status="completed", sample_ids=["i"], prompt_version="p",
                policy_graph_version="g", batch_size=1)
    save(path / "run_manifest.json", meta)
    votes = [dict(meta, image_id="i", label="not_gen_ai", model_id=j,
                  prepared_image_sha256="a"*64) for j in report.JUDGES]
    (path / "label_votes.jsonl").write_text("".join(json.dumps(v)+"\n" for v in votes))
    result, _, _ = report.labels(tmp_path, run, report.GEN, "v0.1", {"i": "gen_ai"}, {})
    assert all(row["i"] == "not_gen_ai" for row in result.values())
