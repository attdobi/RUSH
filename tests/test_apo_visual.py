"""Training evidence and the optional critic's view of a gate comparison."""
import json
from types import SimpleNamespace

import pytest

from pipeline import experiment as exp
from pipeline.tree.crank import TreeCrank
from scripts import run_experiment as driver


def _record(i, truth, *labels):
    return {"image_id": i, "sme_truth": truth, "votes": [{"label": x} for x in labels]}


def test_training_controls_keep_successes_on_both_sides():
    rows = [_record("a", "real", "real"), _record("b", "real", "real", "abstain"),
            _record("c", "ai", "ai"), _record("d", "ai", "ai", "real"),
            _record("e", "ai", "real"), _record("f", "ai", "abstain"),
            _record("held", "ai", "ai")]
    allowed = list("abcdef")
    clean = exp.drafting_records(rows, train_ids=allowed)
    assert [r["image_id"] for r in clean] == list("abcde")
    assert [r["misalignment_type"] for r in clean] == [
        "all_agree", "all_agree", "all_agree", "model_vs_sme", "consensus_wrong"]
    assert clean[3]["decision_counts"] == {"right": 1, "wrong": 1}
    assert exp.diverse_controls(clean[:2], clean, train_ids=allowed) == [clean[0], clean[2]]
    assert exp.diverse_controls(clean[:2], clean, train_ids=["a", "b"]) == clean[:2]
    assert exp.diverse_controls(clean[:1], clean, train_ids=allowed) == clean[:1]
    assert "decision_counts" not in rows[0]


def test_graph_visual_draft_requires_all_selected_training_files(tmp_path, monkeypatch):
    row = {"image_id": "fit", "sme_truth": "ai", "repo_rel_path": "missing.jpg"}
    for bad in (row, dict(row, repo_rel_path="../file"), dict(row, image_id="gate")):
        with pytest.raises(ValueError):
            driver._load_anchor_images([bad], train_ids=["fit"], root=tmp_path)
    monkeypatch.setattr(driver, "prepare_image",
                        lambda _: SimpleNamespace(mime_type="image/jpeg", to_base64=lambda: "img"))
    assert driver._load_anchor_images([row], train_ids=["fit"], root=tmp_path)[0]["b64"] == "img"


def test_visual_tree_fails_before_drafting_without_training_image():
    ctx = SimpleNamespace(config=SimpleNamespace(drafter_context="text_and_images", dry_run=False),
                          fit_pool=["fit"], image_loader=None)
    fit = [{"image_id": "fit"}]
    for loader in [None, lambda _: None, lambda _: {"b64": ""}]:
        ctx.image_loader = loader
        with pytest.raises(ValueError):
            TreeCrank._example_images(ctx, fit)
    ctx.image_loader = lambda _: {"b64": "ok"}
    with pytest.raises(ValueError):
        TreeCrank._example_images(ctx, [{"image_id": "gate"}])
    assert TreeCrank._example_images(ctx, fit)[0]["b64"] == "ok"
    ctx.image_loader = None
    ctx.config.dry_run = True
    assert TreeCrank._example_images(ctx, fit) == []


def test_local_agent_log_strips_pixels_without_mutating_request(tmp_path):
    url = "data:image/jpeg;base64," + "a" * 2048
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]
    driver._persist_agent_exchange(tmp_path, k=3, role="drafter", messages=messages, raw="ok")
    assert url not in (tmp_path / "agents/k3-drafter.json").read_text()
    assert messages[0]["content"][0]["image_url"]["url"] == url


@pytest.mark.parametrize("sole", [True, False])
def test_gate_critic_reads_one_rule_and_aggregate_evidence_only(sole):
    rule = {"objective": "recall_fpr", "pass": False, "reason": "could be chance"}
    msgs = exp.build_gate_messages(
        metric="test_system_recall_fpr", value_before=.7, value_after=.8, epsilon=0.,
        metric_pass=False, metrics_before={}, metrics_after={}, k=2, diffs=[],
        anchors=[{"image_id": "private-id", "decision_counts": {"right": 1, "wrong": 1}}],
        training_screens=[{"pass": True, "good_ids": ["private-id"], "flips_good": 2}],
        comparison={"flips": {"good": 1, "good_ids": ["private-id"], "sign_p": .5}},
        agent_is_sole_gate=sole, rule_text=exp.gate_rule_text(
            "recall_fpr", rel_tol=0., abs_tol=0., epsilon=0.), rule_result=rule)
    assert "private-id" not in json.dumps(msgs)
    assert "value_after > value_before" not in msgs[0]["content"]
    packet = json.loads(msgs[1]["content"])
    assert packet["metric_role"] == ("advisory" if sole else "binding")
    assert packet["computed_rule"] == rule
    assert packet["training_screens"][0]["flips_good"] == 2
    assert packet["comparison_coverage"]["flips"] == {"good": 1, "sign_p": .5}
    assert "value_after" not in packet


def test_feedback_keeps_true_veto_reason_and_nested_flip_counts_without_ids():
    gate = {"decided_by": "gate_agent_veto", "rationale": "relies on square frames",
            "rule": {"reason": "passed"}, "comparison": {
                "flips": {"good": 6, "bad": 1, "good_ids": ["private-id"]}}}
    rows = exp.drafter_edit_history([{"k": 2, "status": "skipped", "gate": gate}])
    assert rows[0]["reason"] == "relies on square frames"
    assert (rows[0]["flips_good"], rows[0]["flips_bad"]) == (6, 1)
    assert "private-id" not in json.dumps(rows)
