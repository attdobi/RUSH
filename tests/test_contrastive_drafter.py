"""Offline contrastive writer and audit tests using synthetic training cases."""
import json

import pytest

from pipeline import experiment as exp
from pipeline import policy_diff, rule_focus
from pipeline.drafter_evidence import validate_packet
from pipeline.experiment import focused_training as focused, split_plan
from scripts import run_experiment as driver
from tests.test_draft_guard import ROOT, base, worker  # noqa: F401 (shared fixtures)
from tests.test_focused_inputs import ALIGNED, HARD, TRAIN, _image
from tests.test_focused_training import cli, plan, schedule  # noqa: F401 (shared fixtures)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_only_shown_targets_and_current_correct_controls_marked(provider):
    args = dict(area="Generative_AI", max_changes=1, single_rule=True, body_edits=True,
                k=1, policy_markdown="Example", base_version="v0.1", provider=provider,
                anchors=exp.drafting_records(HARD, train_ids=TRAIN),
                aligned_anchors=exp.drafting_records(ALIGNED, train_ids=TRAIN),
                anchor_images=list(map(_image, HARD)), aligned_images=list(map(_image, ALIGNED)),
                gate_context={"rule": "metric only"})
    old = exp.build_drafter_messages(**args)
    group = dict(targets=["b", "g", "absent"], controls=["c", "e", "unshown"])
    new = exp.build_drafter_messages(**args, contrastive_group=group)
    assert focused.writer_templates() == {"original": old[0]["content"], "contrastive": new[0]["content"]}
    assert "at least three" in old[0]["content"] and "at least three" not in new[0]["content"]
    assert "counterexample" in new[0]["content"] and rule_focus.REPLY in new[0]["content"]
    assert "training_role" not in json.dumps(old)
    assert '"absent"' not in json.dumps(new) and "unshown" not in json.dumps(new)
    assert new[1]["content"][2:] == old[1]["content"][2:]
    counts = validate_packet(new, require_images=True, train_ids=TRAIN)
    assert (counts["misaligned_images"], counts["aligned_images"]) == (4, 3)
    payload = json.loads(new[1]["content"][1]["text"])
    rows = {r["image_id"]: r for r in payload["misaligned_samples"] + payload["aligned_samples"]}
    marked = {i: row["training_role"] for i, row in rows.items() if "training_role" in row}
    assert marked == {"b": "target", "g": "target", "e": "matched_control"}
    assert rows["b"]["decision_counts"] == {"right": 1, "wrong": 2}
    assert rows["g"]["decision_counts"] == {"right": 3, "wrong": 0}


@pytest.mark.parametrize("settings", [
    {"area": "MNIST_Digits"}, {"gate_context": None}, {"single_rule": False},
    {"growth_target": {"node": "GA.root"}},
])
def test_no_mixed_prompt_contracts(settings):
    args = dict(area="Generative_AI", max_changes=1, single_rule=True, k=1, anchors=[],
                base_version="v0.1", policy_markdown="Example", gate_context={"rule": "test"},
                contrastive_group={"targets": ["a"], "controls": ["b"]})
    with pytest.raises(ValueError, match="Contrasts require"):
        exp.build_drafter_messages(**{**args, **settings})


def test_feedback_distinguishes_target_fixes_from_other_changes():
    cycle = dict(anchor_ids=["a", "b", "c"], aligned_anchor_ids=["d", "e"],
                 focused_training=dict(targets=["b", "d"], controls=["c", "e"]))
    screen = dict(good_ids=["b", "other"], bad_ids=["c", "d", "e"], flips_good=2, flips_bad=3)
    screen["contrasts"] = focused.screen_contrasts(screen, cycle)
    assert screen["contrasts"] == dict(targets_shown=2, matched_controls_shown=1, targets_fixed=1,
                                       targets_lost=1, matched_controls_lost=1)
    result = json.loads(exp.drafter_screen_message(screen, k=1, attempt=1, attempts=2,
                                                  shown_ids=set("abcde")))["screen_result"]
    assert result["contrasts"] == screen["contrasts"] and result["flips_good"] == 2
    assert result["good_ids"] == ["b"] and screen["good_ids"] == ["b", "other"]


@pytest.mark.parametrize("options", [
    ["--gate-mode", "agent"], ["--gate-mode", "off"], ["--gate-objective", "macro_f1"],
    ["--drafter-context", "text_only"], ["--drafter-images", "scaled"],
    ["--draft-screen", "off"], ["--drafter-feedback", "off"], ["--max-aligned-anchors", "0"],
    ["--max-anchors", "0"],
])
def test_cli_guard_before_any_experiment(cli, options):
    assert not driver.parse_args(cli).contrastive_drafter
    assert driver.main([*cli, "--split-plan", "plan", "--single-rule", "--contrastive-drafter",
                        "--gate-mode", "metric_only", *options]) == 2


def test_cli_requires_focused_single_rule(cli):
    options = ["--split-plan", "plan", "--contrastive-drafter", "--gate-mode", "metric_only"]
    assert driver.main([*cli, *options]) == 2
    assert cli[-2] == "--focused-training"
    assert driver.main([*cli[:-2], *options, "--single-rule"]) == 2


def test_worker_sends_only_rule_and_aggregate_history(worker, base, tmp_path, monkeypatch):
    """A failed training attempt, successful retry, and numerical validation rejection."""
    ids = [f"seed{i}" for i in range(16)]
    plan = dict(fit_ids=ids[:8], gate_ids=ids[8:12], validation_ids=ids[12:],
                area="Generative_AI", development_only=True, seed=2,
                fingerprint="test", validation_split="validation")
    monkeypatch.setattr(split_plan, "load_split_plan", lambda *a, **kw: plan)
    groups = [dict(train_ids=ids[i:i+4], targets=ids[i:i+2], controls=ids[i+2:i+4])
              for i in (0, 4)]
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps(dict(schema=focused.SCHEMA, split="test", batches=groups)))
    original = driver._run_child

    def judge(**kwargs):
        if kwargs["label"] == "k1 draft screen 1":
            kwargs["label"] = "no improvement"
        return original(**kwargs)

    def complete(chat, messages, **kwargs):
        chat(messages)
        return rule_focus.fake_reply(base)

    monkeypatch.setattr(driver, "_run_child", judge)
    monkeypatch.setattr(policy_diff, "_call_chat_with_retries", complete)
    state, calls, attempts = worker([ROOT] * 3, "--k-max", "2", "--single-rule",
                                    "--split-plan", "plan", "--focused-training", str(path),
                                    "--strategy", "majority_first", "--contrastive-drafter",
                                    "--draft-attempts", "2", "--gate-flip-alpha", ".05")
    assert state["contrastive_drafter"] and state["current_version"] == "v0.1"
    assert not state["benchmark"] and not state["holdout"]
    assert len(calls) == 8 and len(attempts) == 3
    assert all(a[0]["content"] == focused.contrastive_prompt() for a in attempts)
    assert json.loads(attempts[1][-1]["content"])["screen_result"]["contrasts"]["targets_fixed"] == 0
    history = json.loads(attempts[2][1]["content"])["edit_history"]
    first, second = history
    assert not first["training"]["pass"] and "development_validation" not in first
    assert second["training"]["pass"] and second["training"]["contrasts"]["targets_fixed"] == 2
    assert second["rule"] == state["cycles"][1]["rule_focus"]["summary"]
    gate = second["development_validation"]
    assert not gate["kept"] and gate["flips_good"] == 4
    assert all(i not in json.dumps(history) for i in ids)
    assert all(i not in json.dumps(attempts) for i in ids[8:])
