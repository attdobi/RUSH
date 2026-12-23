"""Unit tests for the experiment crank core (pipeline/experiment).

The driver's subprocess loop is exercised by dry-running
``scripts/run_experiment.py`` manually; these tests pin the pure logic every
cycle depends on: seeded partitions/batches/anchors, the 1..5 change clip,
panel metrics (per judge + system), and the PPO gate truth table.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.scoring.decision_quality_multiclass import (  # noqa: E402
    compute_multiclass_metrics,
)
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS  # noqa: E402


@dataclass(frozen=True)
class FakeRecord:
    sample_id: str
    split: str
    sme_label: str


def _pool(n_per_class: int = 30, split: str = "dev_golden") -> list[FakeRecord]:
    return [
        FakeRecord(f"img_{digit}_{i:03d}", split, str(digit))
        for digit in range(10)
        for i in range(n_per_class)
    ]


# ---------------------------------------------------------------------------
# Seeded partition + sampling


def test_partition_is_deterministic_disjoint_and_stratified():
    records = _pool() + [FakeRecord("hold_1", "holdout", "3")]
    test_a, pool_a = exp.partition_test_train(records, seed=42, test_n=50)
    test_b, pool_b = exp.partition_test_train(records, seed=42, test_n=50)
    assert test_a == test_b and pool_a == pool_b  # same seed -> same partition
    assert len(test_a) == 50
    assert not set(test_a) & set(pool_a)
    assert len(test_a) + len(pool_a) == 300  # holdout excluded
    assert "hold_1" not in test_a and "hold_1" not in pool_a
    # Stratified: 50 / 10 classes = 5 per digit.
    per_class = {d: sum(1 for s in test_a if s.startswith(f"img_{d}_")) for d in range(10)}
    assert all(v == 5 for v in per_class.values())


def test_partition_different_seed_differs():
    records = _pool()
    test_a, _ = exp.partition_test_train(records, seed=1, test_n=50)
    test_b, _ = exp.partition_test_train(records, seed=2, test_n=50)
    assert test_a != test_b


def test_partition_rejects_degenerate_sizes():
    records = _pool(n_per_class=2)  # pool of 20
    with pytest.raises(ValueError):
        exp.partition_test_train(records, seed=1, test_n=20)
    with pytest.raises(ValueError):
        exp.partition_test_train(records, seed=1, test_n=0)


def test_train_batch_without_replacement_then_top_up():
    pool = [f"s{i:02d}" for i in range(10)]
    used: set[str] = set()
    batch1 = exp.sample_train_batch(pool, used, seed=7, k=1, batch_n=6)
    used.update(batch1)
    batch2 = exp.sample_train_batch(pool, used, seed=7, k=2, batch_n=6)
    assert len(batch1) == 6 and len(batch2) == 6
    assert not set(batch1) & (set(batch2) - set(pool[:0]) - (set(batch2) & set(batch1)))
    # batch2 must contain the 4 remaining fresh ids, topped up with 2 reused.
    fresh_remaining = set(pool) - set(batch1)
    assert fresh_remaining <= set(batch2)
    assert len(set(batch2) & set(batch1)) == 2
    # Determinism.
    assert batch1 == exp.sample_train_batch(pool, set(), seed=7, k=1, batch_n=6)


def test_cycle_seed_stable():
    assert exp.cycle_seed(42, 3) == exp.cycle_seed(42, 3)
    assert exp.cycle_seed(42, 3) != exp.cycle_seed(42, 4)


# ---------------------------------------------------------------------------
# S1 anchors


def _mis(image_id: str, mtype: str = "consensus_wrong") -> dict:
    return {"image_id": image_id, "misalignment_type": mtype, "severity": "high"}


def test_anchors_filter_all_agree_and_respect_cap():
    records = [_mis(f"a{i}") for i in range(20)] + [_mis("ok1", "all_agree")]
    anchors = exp.select_anchors(records, seed=5, k=1, max_anchors=8)
    assert len(anchors) == 8
    assert all(a["misalignment_type"] != "all_agree" for a in anchors)
    assert anchors == exp.select_anchors(records, seed=5, k=1, max_anchors=8)
    assert anchors != exp.select_anchors(records, seed=5, k=2, max_anchors=8)


def test_anchors_restricted_to_train_ids():
    records = [_mis("in1"), _mis("out1")]
    anchors = exp.select_anchors(records, seed=1, k=1, max_anchors=8, train_ids=["in1"])
    assert [a["image_id"] for a in anchors] == ["in1"]


# ---------------------------------------------------------------------------
# The 1..5 change clip


def test_clip_drops_noops_and_enforces_cap(tmp_path):
    base = tmp_path / "v0.1"
    base.mkdir()
    for name in ("a.md", "b.md", "c.md"):
        (base / name).write_text(f"# {name}\n", encoding="utf-8")
    proposed = {
        "a.md": "# a.md\n",          # no-op -> dropped, not counted
        "b.md": "# b.md CHANGED\n",  # 1: modified
        "d.md": "# new\n",           # 2: added
        "e.md": "# new2\n",          # 3: added
    }
    removed = ["c.md", "zz.md"]      # 4: removed; zz.md doesn't exist -> dropped
    clip = exp.clip_changes(proposed, removed, base_dir=base, max_changes=2)
    assert clip["n_proposed"] == 4
    assert clip["n_applied"] == 2
    assert clip["clipped"] is True
    # Emission order preserved: b.md then d.md survive the clip.
    assert [c["path"] for c in clip["changes"]] == ["b.md", "d.md"]
    assert clip["removed"] == []
    assert [d["path"] for d in clip["dropped"]] == ["e.md", "c.md"]


def test_clip_hard_cap_bounds():
    with pytest.raises(ValueError):
        exp.clip_changes({}, [], base_dir=Path("."), max_changes=0)
    with pytest.raises(ValueError):
        exp.clip_changes({}, [], base_dir=Path("."), max_changes=6)


def test_materialize_candidate_overlays_and_removes(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "keep.md").write_text("keep\n", encoding="utf-8")
    (base / "mod.md").write_text("old\n", encoding="utf-8")
    (base / "gone.md").write_text("bye\n", encoding="utf-8")
    out = exp.materialize_candidate(
        base_dir=base,
        out_dir=tmp_path / "cand",
        files={"mod.md": "new\n", "added.md": "hello\n"},
        removed=["gone.md"],
    )
    assert (out / "keep.md").read_text(encoding="utf-8") == "keep\n"
    assert (out / "mod.md").read_text(encoding="utf-8") == "new\n"
    assert (out / "added.md").exists()
    assert not (out / "gone.md").exists()
    # Base untouched.
    assert (base / "gone.md").exists()
    assert (base / "mod.md").read_text(encoding="utf-8") == "old\n"


# ---------------------------------------------------------------------------
# Panel metrics: per judge + the system of judges


def _vote(image_id: str, model: str, label: str) -> dict:
    return {"image_id": image_id, "model_id": model, "label": label}


def test_panel_metrics_per_judge_and_system_majority():
    truth = {"i1": "1", "i2": "2", "i3": "3", "i4": "4"}
    votes = []
    # m1 always right; m2 right except i2; m3 right except i2/i3.
    answers = {
        "m1": {"i1": "1", "i2": "2", "i3": "3", "i4": "4"},
        "m2": {"i1": "1", "i2": "7", "i3": "3", "i4": "4"},
        "m3": {"i1": "1", "i2": "7", "i3": "9", "i4": "4"},
    }
    for model, by_img in answers.items():
        votes.extend(_vote(i, model, lab) for i, lab in by_img.items())
    out = exp.panel_metrics(votes, truth, task=MNIST_MULTICLASS)
    assert set(out) == {"m1", "m2", "m3", exp.SYSTEM_SCORER}
    assert out["m1"]["accuracy"] == 1.0
    assert out["m2"]["accuracy"] == 0.75
    # System majority: i2 -> 7 (2 of 3, wrong), rest correct -> 3/4.
    assert out[exp.SYSTEM_SCORER]["accuracy"] == 0.75
    assert out[exp.SYSTEM_SCORER]["n"] == 4
    # All six tracked metric families present, macro + micro.
    for key in (
        "accuracy", "macro_f1", "macro_precision", "macro_recall", "macro_fpr",
        "macro_fnr", "micro_f1", "micro_precision", "micro_recall", "micro_fpr",
        "micro_fnr",
    ):
        assert key in out["m1"], key
    # Confusion matrix stripped from the cycle records.
    assert "confusion_matrix" not in out["m1"]


def test_panel_metrics_tie_excluded_and_abstain_counted():
    truth = {"i1": "1"}
    votes = [
        _vote("i1", "m1", "1"),
        _vote("i1", "m2", "2"),  # 1-1 tie -> system excluded
        _vote("i1", "m3", "abstain"),
    ]
    out = exp.panel_metrics(votes, truth, task=MNIST_MULTICLASS)
    assert exp.SYSTEM_SCORER not in out  # no decided majority anywhere
    assert out["m3"]["n"] == 0 and out["m3"]["n_abstained"] == 1


def test_fnr_in_multiclass_metrics():
    metrics = compute_multiclass_metrics(
        ["1", "1", "2", "2"], ["1", "2", "2", "2"], classes=("1", "2")
    )
    # class 2: tp=2 fn=1 -> fnr = 1/3 = 1 - recall.
    assert metrics["per_class"]["2"]["fnr"] == pytest.approx(1 / 3, abs=1e-6)
    assert metrics["per_class"]["2"]["fnr"] == pytest.approx(
        1 - metrics["per_class"]["2"]["recall"], abs=1e-6
    )
    assert metrics["micro_fnr"] == pytest.approx(1 - metrics["micro_recall"], abs=1e-6)
    assert metrics["macro_fnr"] is not None
    assert metrics["micro_f1"] is not None


# ---------------------------------------------------------------------------
# The PPO gate


def test_metric_passes_rule():
    assert exp.metric_passes(0.80, 0.81)
    assert not exp.metric_passes(0.80, 0.80)  # strict improvement
    assert not exp.metric_passes(0.80, 0.79)
    assert not exp.metric_passes(None, 0.9)  # undefined baseline never passes
    assert not exp.metric_passes(0.9, None)
    assert not exp.metric_passes(0.80, 0.81, epsilon=0.02)
    assert exp.metric_passes(0.80, 0.83, epsilon=0.02)


def test_gate_truth_table():
    accept = {"decision": "accept", "rationale": "r", "risk_flags": []}
    veto = {"decision": "skip", "rationale": "leaky", "risk_flags": ["leak"]}
    # Rule fail: agent can never force an accept.
    out = exp.resolve_gate_decision(metric_pass=False, agent=accept)
    assert out["decision"] == "skip" and out["decided_by"] == "override_guard"
    out = exp.resolve_gate_decision(metric_pass=False, agent=None)
    assert out["decision"] == "skip" and out["decided_by"] == "metric_rule"
    # Rule pass.
    out = exp.resolve_gate_decision(metric_pass=True, agent=None)
    assert out["decision"] == "accept" and out["decided_by"] == "metric_rule"
    out = exp.resolve_gate_decision(metric_pass=True, agent=accept)
    assert out["decision"] == "accept" and out["decided_by"] == "gate_agent"
    out = exp.resolve_gate_decision(metric_pass=True, agent=veto)
    assert out["decision"] == "skip" and out["decided_by"] == "gate_agent_veto"
    assert out["risk_flags"] == ["leak"]


def test_gate_rationale_names_the_rule_that_decided():
    # Under the recall/FPR rule the record must not claim F1 decided.
    out = exp.resolve_gate_decision(
        metric_pass=False, agent=None, rule_reason="FPR rose 0.0400, more than its tolerance 0.0100"
    )
    assert out["rationale"].startswith("FPR rose") and "F1" not in out["rationale"]
    out = exp.resolve_gate_decision(
        metric_pass=True, agent=None, rule_reason="neither rate regressed"
    )
    assert out["rationale"] == "neither rate regressed (metric_only gate)"
    out = exp.resolve_gate_decision(metric_pass=False, agent=None)
    assert "macro-F1" in out["rationale"]


def test_gate_agent_only_verdict_decides_regardless_of_metric():
    accept = {"decision": "accept", "rationale": "sound boundary node", "risk_flags": []}
    veto = {"decision": "skip", "rationale": "overfits", "risk_flags": ["overfit"]}
    # The critic may accept a metric-FAILING edit (the whole point of the mode).
    out = exp.resolve_gate_decision(metric_pass=False, agent=accept, agent_only=True)
    assert out["decision"] == "accept" and out["decided_by"] == "gate_agent"
    # And may skip a metric-passing one.
    out = exp.resolve_gate_decision(metric_pass=True, agent=veto, agent_only=True)
    assert out["decision"] == "skip" and out["decided_by"] == "gate_agent"
    assert out["risk_flags"] == ["overfit"]
    # No verdict (agent error): fall back to the metric rule — the gate never
    # silently degrades to gate-off.
    out = exp.resolve_gate_decision(metric_pass=True, agent=None, agent_only=True)
    assert out["decision"] == "accept" and out["decided_by"] == "metric_rule"
    assert "gate_agent_unavailable" in out["risk_flags"]
    out = exp.resolve_gate_decision(metric_pass=False, agent=None, agent_only=True)
    assert out["decision"] == "skip" and out["decided_by"] == "metric_rule"


def test_gate_agent_only_prompt_selection():
    kwargs = dict(
        metric=exp.GATE_METRIC, value_before=0.9, value_after=0.9, epsilon=0.0,
        metric_pass=False, metrics_before={}, metrics_after={}, diffs=[],
        anchors=[], k=1,
    )
    default_messages = exp.build_gate_messages(**kwargs)
    critic_messages = exp.build_gate_messages(**kwargs, agent_is_sole_gate=True)
    assert default_messages[0]["content"].startswith(exp.GATE_SYSTEM_PROMPT)
    assert critic_messages[0]["content"].startswith(exp.GATE_AGENT_ONLY_SYSTEM_PROMPT)
    assert "verdict alone decides" in critic_messages[0]["content"]


def test_gate_persona_stance_appended_and_validated():
    kwargs = dict(
        metric=exp.GATE_METRIC, value_before=0.9, value_after=0.9, epsilon=0.0,
        metric_pass=False, metrics_before={}, metrics_after={}, diffs=[],
        anchors=[], k=1,
    )
    # Default = lenient (Attila 2026-07-09: the old implicit stance read as
    # too strict — metric-flat-but-sound edits were skipped).
    assert exp.DEFAULT_GATE_PERSONA == "lenient"
    default = exp.build_gate_messages(**kwargs)[0]["content"]
    assert "STANCE — LENIENT" in default
    for persona, marker in (
        ("lenient", "STANCE — LENIENT"),
        ("moderate", "STANCE — MODERATE"),
        ("strict", "STANCE — STRICT"),
    ):
        for sole in (False, True):
            content = exp.build_gate_messages(
                **kwargs, agent_is_sole_gate=sole, persona=persona
            )[0]["content"]
            assert marker in content
    with pytest.raises(ValueError):
        exp.build_gate_messages(**kwargs, persona="ruthless")


def test_gate_packet_carries_bundle_size_and_prompts_watch_bloat():
    # Prompt-mass watch (Attila 2026-07-09, after the qwen probe: a 7B judge
    # collapses under a bloated bundle). The gate packet carries measured
    # before/after bundle sizes; both gate prompts and the drafter treat
    # needless growth as a defect.
    kwargs = dict(
        metric=exp.GATE_METRIC, value_before=0.9, value_after=0.95, epsilon=0.0,
        metric_pass=True, metrics_before={}, metrics_after={}, diffs=[],
        anchors=[], k=1,
    )
    packet = json.loads(exp.build_gate_messages(
        **kwargs, bundle_chars_before=24000, bundle_chars_after=26500
    )[1]["content"])
    size = packet["policy_bundle_size"]
    assert size["chars_before"] == 24000
    assert size["chars_after"] == 26500
    assert size["delta_chars"] == 2500
    assert size["approx_tokens_after"] == 26500 // 4
    # Sizes omitted -> no block (old callers / failed loads unaffected).
    bare = json.loads(exp.build_gate_messages(**kwargs)[1]["content"])
    assert "policy_bundle_size" not in bare
    for prompt in (exp.GATE_SYSTEM_PROMPT, exp.GATE_AGENT_ONLY_SYSTEM_PROMPT):
        assert "balloons the policy's prompt mass" in prompt
    assert "gross prompt bloat" in exp.GATE_PERSONAS["lenient"]
    for area in ("MNIST_Digits", "Generative_AI"):
        drafter = exp.drafter_system_prompt(area=area, max_changes=3)
        assert "PROMPT BUDGET" in drafter
        assert "DELETING redundant" in drafter


def test_build_run_summary_deltas_and_metadata():
    state = {
        "experiment_id": "exp-x", "run_number": 7, "status": "completed",
        "area": "MNIST_Digits", "seed": 42, "k_max": 2, "batch_n": 10,
        "test_n": 50, "max_changes": 2, "max_anchors": 8, "epsilon": 0.0,
        "strategy": "random_misalignment", "gate_mode": "agent",
        "gate_model": "openai/gpt-5.5", "drafter_model": "openai/gpt-5.5",
        "judge_models": ["m/a", "m/b"], "concurrency": 4, "dry_run": False,
        "base_version": "v0.1", "current_version": "v0.2",
        "cost_usd_total": 1.5, "started_at": "t0", "finished_at": "t1",
        "cycles": [
            {"k": 0, "status": "baseline", "metrics": {"test": {
                "m/a": {"accuracy": 0.90, "macro_f1": 0.88, "n": 50},
                "system": {"accuracy": 0.95, "macro_f1": 0.94, "n": 50},
            }}},
            {"k": 1, "status": "accepted", "new_version": "v0.2", "metrics": {"test": {
                "m/a": {"accuracy": 0.92, "macro_f1": 0.91, "n": 50},
                "system": {"accuracy": 0.97, "macro_f1": None, "n": 50},
            }}},
        ],
        "benchmark": {"n": 10, "start": {"metrics": {"system": {"macro_f1": 0.9}}},
                      "final": {"metrics": {"system": {"macro_f1": 0.93}}}},
    }
    summary = exp.build_run_summary(state)
    assert summary["run_number"] == 7
    assert summary["policy"] == {
        "base_version": "v0.1", "final_version": "v0.2",
        "accepted_cycles": [1], "n_cycles": 1,
    }
    delta_a = summary["test_metrics"]["m/a"]["delta"]
    assert delta_a["accuracy"] == 0.02 and delta_a["macro_f1"] == 0.03
    # None on either side -> delta None, never a crash.
    assert summary["test_metrics"]["system"]["delta"]["macro_f1"] is None
    assert summary["config"]["gate_mode"] == "agent"
    assert summary["benchmark_system"]["final"]["macro_f1"] == 0.93
    # No benchmark block -> key present but None (holdout likewise).
    state.pop("benchmark")
    assert exp.build_run_summary(state)["benchmark_system"] is None


def test_drafter_prompt_formats_and_targets_subnodes():
    # The {max_changes} placeholder must survive the JSON braces, and the
    # node-targeting directives (Attila 2026-07-06) must be present.
    rendered = exp.drafter_system_prompt(area="MNIST_Digits", max_changes=3)
    assert "at most 3 file changes" in rendered
    assert "MOST SPECIFIC NODE" in rendered
    assert "boundary node" in rendered
    assert "frozen" in rendered  # the root is not a dumping ground
    assert "abstain" in rendered  # decisive-label rule retained
    # Two anchor sets: fix the misaligned without regressing the aligned.
    assert "MISALIGNED" in rendered and "ALIGNED" in rendered
    assert "regress" in rendered


def test_drafter_prompt_area_guidance():
    # MNIST grows confusion-pair boundary nodes; the binary GenAI area grows
    # KG sub-category cue nodes (subtype_of edges) — the drafter must be told
    # the right graph idiom per area (Attila 2026-07-09).
    mnist = exp.drafter_system_prompt(area="MNIST_Digits", max_changes=3)
    assert "MD.boundary.4_vs_9.md" in mnist
    assert "confused_with" in mnist
    genai = exp.drafter_system_prompt(area="Generative_AI", max_changes=3)
    assert "sub-category" in genai
    assert "subtype_of" in genai
    assert "GA." in genai and "MD." not in genai
    # Shared spine either way: root frozen, decisive labels, JSON contract.
    for rendered in (mnist, genai):
        assert "frozen" in rendered and "abstain" in rendered
        assert "at most 3 file changes" in rendered


def test_gate_off_accepts_regardless_of_metric_and_agent():
    # --gate-mode off: the metric is recorded but never enforced; even a
    # metric-failing candidate (and any stray agent verdict) lands.
    veto = {"decision": "skip", "rationale": "leaky", "risk_flags": ["leak"]}
    out = exp.resolve_gate_decision(metric_pass=False, agent=None, gate_off=True)
    assert out["decision"] == "accept" and out["decided_by"] == "gate_off"
    out = exp.resolve_gate_decision(metric_pass=True, agent=veto, gate_off=True)
    assert out["decision"] == "accept" and out["decided_by"] == "gate_off"


def test_parse_gate_response_tolerant_and_strict():
    parsed = exp.parse_gate_response('{"decision": "Accept", "rationale": "ok"}')
    assert parsed["decision"] == "accept"
    fenced = "```json\n{\"decision\": \"skip\", \"rationale\": \"no\"}\n```"
    assert exp.parse_gate_response(fenced)["decision"] == "skip"
    with pytest.raises(ValueError):
        exp.parse_gate_response('{"verdict": "yes"}')


def test_fake_gate_defers_to_metric_rule():
    gate = exp.fake_gate_callable()
    messages = [
        {"role": "system", "content": "x"},
        {"role": "user", "content": json.dumps({"metric_pass": True})},
    ]
    assert exp.parse_gate_response(gate(messages))["decision"] == "accept"
    messages[1]["content"] = json.dumps({"metric_pass": False})
    assert exp.parse_gate_response(gate(messages))["decision"] == "skip"


def test_fake_drafter_emits_one_countable_change(tmp_path):
    base = tmp_path / "v0.1"
    base.mkdir()
    (base / "MD.root.md").write_text("# root\n", encoding="utf-8")
    drafter = exp.fake_drafter_callable(base)
    raw = drafter([{"role": "user", "content": json.dumps({"cycle_k": 3})}])
    files, removed = json.loads(raw)["files"], []
    assert len(files) == 1 and files[0]["change"] == "modified"
    clip = exp.clip_changes(
        {files[0]["path"]: files[0]["content"]}, removed, base_dir=base, max_changes=5
    )
    assert clip["n_applied"] == 1 and not clip["clipped"]


# ---------------------------------------------------------------------------
# State I/O + review recording


def test_state_roundtrip_and_listing(tmp_path):
    state = {
        "experiment_id": exp.mint_experiment_id(),
        "run_number": 1,
        "area": "MNIST_Digits",
        "seed": 42,
        "k_max": 3,
        "status": "running",
        "started_at": exp.utcnow_iso(),
        "gate_mode": "agent_only",
        "gate_persona": "lenient",
        "drafter_model": "openai/gpt-5.5",
        "drafter_context": "text_only",
        "strategy": "random_misalignment",
        "cycles": [{"k": 0}, {"k": 1, "status": "accepted"}],
        # The compact shape the Benchmarks tab consumes.
        "benchmark": {
            "n": 1000,
            "split": "validation",
            "start": {"version": "v0.1",
                      "metrics": {"system": {"macro_f1": 0.9710, "accuracy": 0.9717}}},
            "final": {"version": "v1.1",
                      "metrics": {"system": {"macro_f1": 0.9800, "accuracy": 0.9805}}},
        },
    }
    exp.write_state(tmp_path, state)
    loaded = exp.load_state(tmp_path, state["experiment_id"])
    assert loaded["seed"] == 42 and loaded["updated_at"]
    listing = exp.list_experiments(tmp_path)
    assert len(listing) == 1
    assert listing[0]["accepted"] == 1
    assert listing[0]["cycles_done"] == 1  # k=0 baseline excluded
    # Knobs + compact benchmark readout ride the list payload (Benchmarks tab).
    assert listing[0]["gate_mode"] == "agent_only"
    assert listing[0]["gate_persona"] == "lenient"
    assert listing[0]["drafter_context"] == "text_only"
    assert listing[0]["benchmark"] == {
        "n": 1000,
        "start_version": "v0.1",
        "final_version": "v1.1",
        "start_macro_f1": 0.9710,
        "final_macro_f1": 0.9800,
        "start_accuracy": 0.9717,
        "final_accuracy": 0.9805,
    }
    assert listing[0]["holdout"] is None  # no holdout readout on this run
    assert exp.next_run_number(tmp_path, "MNIST_Digits") == 2
    assert exp.next_run_number(tmp_path, "Generative_AI") == 1


def test_experiment_id_validation():
    good = exp.mint_experiment_id()
    assert exp.validate_experiment_id(good) == good
    for bad in ("", "exp-x", "../etc", "exp-20260101T000000-zzzzzz!"):
        with pytest.raises(ValueError):
            exp.validate_experiment_id(bad)


def test_record_gate_review(tmp_path, monkeypatch):
    from pipeline.experiment import store as exp_store

    monkeypatch.setattr(exp_store, "try_sync_gate_review", lambda **_: False)
    exp_id = exp.mint_experiment_id()
    state = {
        "experiment_id": exp_id,
        "area": "MNIST_Digits",
        "status": "completed",
        "started_at": exp.utcnow_iso(),
        "cycles": [
            {"k": 0},
            {"k": 1, "status": "accepted", "gate": {"decision": "accept"}},
        ],
    }
    exp.write_state(tmp_path, state)
    review = exp.record_gate_review(
        tmp_path, exp_id, 1, verdict="correct", reviewer="attila", comment="good gate"
    )
    assert review["verdict"] == "correct"
    loaded = exp.load_state(tmp_path, exp_id)
    assert loaded["cycles"][1]["review"]["reviewer"] == "attila"
    with pytest.raises(ValueError):
        exp.record_gate_review(tmp_path, exp_id, 1, verdict="meh", reviewer="x")
    with pytest.raises(ValueError):
        # k=0 baseline has no gate to review.
        exp.record_gate_review(tmp_path, exp_id, 0, verdict="correct", reviewer="x")
    with pytest.raises(KeyError):
        exp.record_gate_review(tmp_path, exp_id, 9, verdict="correct", reviewer="x")


# ---------------------------------------------------------------------------
# Review-driven fixes (2026-07-07 adversarial pass)


def test_clip_drops_contradictory_modify_plus_remove(tmp_path):
    base = tmp_path / "v0.1"
    base.mkdir()
    (base / "a.md").write_text("old\n", encoding="utf-8")
    clip = exp.clip_changes({"a.md": "new\n"}, ["a.md"], base_dir=base, max_changes=5)
    # The content change wins; the contradictory removal is dropped, so the
    # result can never trip propose_diff's both-proposed-and-removed error.
    assert clip["n_applied"] == 1
    assert clip["removed"] == []
    assert "a.md" in clip["files"]


def _votes_for(decisions: dict[str, dict[str, str]]) -> list[dict]:
    return [
        {"image_id": image_id, "model_id": model, "label": label}
        for image_id, by_model in decisions.items()
        for model, label in by_model.items()
    ]


def test_gate_comparison_scores_common_subset_only():
    truth = {f"i{n}": "1" for n in range(4)}
    truth.update({f"j{n}": "2" for n in range(4)})
    # Baseline: verdicts on all 8 images, 6 correct.
    before = {i: {"m1": "1", "m2": "1", "m3": "1"} for i in ("i0", "i1", "i2", "i3")}
    before.update({j: {"m1": "2", "m2": "2", "m3": "2"} for j in ("j0", "j1")})
    before.update({j: {"m1": "1", "m2": "1", "m3": "1"} for j in ("j2", "j3")})  # wrong
    # Candidate: the two hard images errored out (no votes at all) and the
    # rest is identical — full-run F1 would LOOK better purely on coverage.
    after = {k: v for k, v in before.items() if k not in ("j2", "j3")}
    comparison = exp.gate_comparison(
        _votes_for(before), _votes_for(after), truth, task=MNIST_MULTICLASS
    )
    assert comparison["n_before"] == 8
    assert comparison["n_after"] == 6
    assert comparison["n_common"] == 6
    # Over the SAME 6 images both sides are identical: no improvement.
    assert comparison["value_before"] == comparison["value_after"]
    assert not exp.metric_passes(comparison["value_before"], comparison["value_after"])


def test_gate_comparison_detects_real_improvement():
    truth = {"i1": "1", "i2": "2", "i3": "1", "i4": "2"}
    before = {
        "i1": {"m1": "1", "m2": "1"}, "i2": {"m1": "1", "m2": "1"},  # i2 wrong
        "i3": {"m1": "1", "m2": "1"}, "i4": {"m1": "2", "m2": "2"},
    }
    after = dict(before)
    after["i2"] = {"m1": "2", "m2": "2"}  # candidate fixes i2
    comparison = exp.gate_comparison(
        _votes_for(before), _votes_for(after), truth, task=MNIST_MULTICLASS
    )
    assert comparison["n_common"] == 4
    assert comparison["value_after"] > comparison["value_before"]
    assert exp.metric_passes(comparison["value_before"], comparison["value_after"])


def test_gate_comparison_empty_common_is_none():
    truth = {"i1": "1"}
    comparison = exp.gate_comparison(
        _votes_for({"i1": {"m1": "1", "m2": "2"}}),  # tie -> no system verdict
        _votes_for({"i1": {"m1": "1", "m2": "1"}}),
        truth, task=MNIST_MULTICLASS,
    )
    assert comparison["n_common"] == 0
    assert comparison["value_before"] is None
    assert not exp.metric_passes(comparison["value_before"], comparison["value_after"])


def test_merge_disk_reviews_preserves_web_review(tmp_path):
    exp_id = exp.mint_experiment_id()
    driver_state = {
        "experiment_id": exp_id,
        "area": "MNIST_Digits",
        "status": "running",
        "started_at": exp.utcnow_iso(),
        "cycles": [{"k": 0}, {"k": 1, "status": "skipped", "gate": {"decision": "skip"}}],
    }
    exp.write_state(tmp_path, driver_state)
    # The web endpoint writes a review into the same file from another process.
    disk = exp.load_state(tmp_path, exp_id)
    disk["cycles"][1]["review"] = {"verdict": "correct", "reviewer": "attila"}
    exp.write_state(tmp_path, disk)
    # The driver's next rewrite must fold it in, not clobber it.
    exp.merge_disk_reviews(tmp_path, driver_state)
    exp.write_state(tmp_path, driver_state)
    final = exp.load_state(tmp_path, exp_id)
    assert final["cycles"][1]["review"]["verdict"] == "correct"


def test_effort_suffixed_gpt_variants_apply_their_effort():
    from pipeline.providers.openai_chat import _effective_effort

    assert _effective_effort("openai/gpt-5.5-low", "high") == "low"
    assert _effective_effort("openai/gpt-5.5-medium", "high") == "medium"
    assert _effective_effort("openai/gpt-5.5", "high") == "high"  # caller wins


def test_multiclass_snapshot_passes_schema_validation(tmp_path):
    # The FNR/micro additions must stay inside the schema contract
    # (additionalProperties: false) — regression guard for --validate-schemas.
    import json

    from pipeline.scoring import _common as scoring_common

    metrics = compute_multiclass_metrics(
        ["1", "2", "1"], ["1", "2", "2"], classes=("1", "2")
    )
    snapshot = {
        "policy_graph_version": "MNIST_Digits.v0.1",
        "task": "mnist_multiclass",
        "classes": ["1", "2"],
        "ground_truth_tier": ["gold"],
        "labelers": [{"labeler_id": "m1", "labeler_type": "llm", "metrics": metrics}],
    }
    schema_path = ROOT / "schemas" / "decision-quality-multiclass.schema.json"
    errors = scoring_common.try_validate(
        snapshot, schema_path, label="decision-quality-multiclass"
    )
    assert errors == [], errors
    assert "fnr" in json.loads(schema_path.read_text())["$defs"]["per_class_metrics"]["properties"]


def test_accept_proposal_allow_branch_from_fixed_baseline(tmp_path):
    # Fixed-k=0 runs: run #2 accepts from v0.1 even after run #1 minted v0.2.
    from pipeline.policy_diff import accept_proposal, propose_diff

    graph = tmp_path / "policy-graph" / "MNIST_Digits"
    (graph / "v0.1").mkdir(parents=True)
    (graph / "v0.1" / "MD.root.md").write_text("# root v0.1\n", encoding="utf-8")
    (graph / "v0.2").mkdir()  # run #1's accepted version — v0.1 is now stale
    (graph / "v0.2" / "MD.root.md").write_text("# root v0.2\n", encoding="utf-8")

    proposal = propose_diff(
        repo_root=tmp_path, run_id="r1", base_version="v0.1", domain="MNIST_Digits",
        proposed_files={"MD.root.md": "# root improved from v0.1\n"},
    )
    # The manual path still refuses stale bases…
    with pytest.raises(ValueError, match="stale"):
        accept_proposal(repo_root=tmp_path, proposal_id=proposal["proposal_id"])
    # …the crank branches from the fixed baseline.
    accepted = accept_proposal(
        repo_root=tmp_path, proposal_id=proposal["proposal_id"], allow_branch=True
    )
    assert accepted["new_version"] == "v0.3"
    new_root = graph / "v0.3" / "MD.root.md"
    assert new_root.read_text(encoding="utf-8") == "# root improved from v0.1\n"


# ---------------------------------------------------------------------------
# SME re-adjudication queue (wave 5): gradient formalism, panel signal,
# end-of-run flagging, cross-run aggregation


def _mis_record(image_id, truth, votes, mis_type="consensus_wrong",
                severity="high", split="dev_golden"):
    return {
        "image_id": image_id,
        "repo_rel_path": f"data/{image_id}.png",
        "sme_truth": truth,
        "split": split,
        "misalignment_type": mis_type,
        "severity": severity,
        "votes": votes,
    }


def test_vote_gradient_formalism():
    import math

    # confident-correct: p = c, |g| = 1 - c (ignorable)
    g = exp.vote_gradient({"label": "7", "confidence": 0.9}, "7")
    assert g["p_true"] == pytest.approx(0.9)
    assert g["magnitude"] == pytest.approx(0.1)
    # confident-wrong: p = 1 - c -> the most informative error
    g = exp.vote_gradient({"label": "1", "confidence": 0.9}, "7")
    assert g["p_true"] == pytest.approx(0.1)
    assert g["magnitude"] == pytest.approx(0.9)
    assert g["loss"] == pytest.approx(-math.log(0.1))
    assert g["hessian"] == pytest.approx(0.09)
    # abstains and missing confidences are excluded (rush.sample_gradient)
    assert exp.vote_gradient({"label": "abstain", "confidence": 0.9}, "7") is None
    assert exp.vote_gradient({"label": "7", "confidence": None}, "7") is None


def test_panel_signal_consensus_confidence_difficulty():
    record = _mis_record("img1", "7", [
        {"label": "1", "confidence": 0.9, "difficulty": "high",
         "is_boundary": True, "is_boundary_between": ["1", "7"]},
        {"label": "1", "confidence": 0.7, "difficulty": "medium"},
        {"label": "7", "confidence": 0.5, "difficulty": "low"},
        {"label": "abstain", "confidence": 0.1, "difficulty": "high"},
    ])
    signal = exp.panel_signal(record)
    assert signal["n_judges"] == 4
    assert signal["majority_label"] == "1"
    assert signal["consensus"]["decisive"] == 3
    assert signal["consensus"]["majority_count"] == 2
    assert signal["consensus"]["fraction"] == pytest.approx(2 / 3, abs=1e-6)
    assert signal["consensus"]["tie"] is False
    # confidence and difficulty averaged across judges (abstain's difficulty
    # still counts toward difficulty; its confidence is not decisive)
    assert signal["avg_confidence"] == pytest.approx((0.9 + 0.7 + 0.5) / 3)
    assert signal["difficulty_score"] == pytest.approx((1 + 0.5 + 0 + 1) / 4)
    # gradient over decisive votes: wrong@0.9 -> .9, wrong@0.7 -> .7, right@0.5 -> .5
    assert signal["gradient"]["n"] == 3
    assert signal["gradient"]["avg_magnitude"] == pytest.approx((0.9 + 0.7 + 0.5) / 3)
    assert signal["gradient"]["max_magnitude"] == pytest.approx(0.9)
    assert signal["any_boundary"] is True
    assert signal["boundary_pairs"] == ["1↔7"]


def test_panel_signal_tie_has_no_majority():
    record = _mis_record("img2", "3", [
        {"label": "3", "confidence": 0.6, "difficulty": "low"},
        {"label": "5", "confidence": 0.6, "difficulty": "low"},
    ])
    signal = exp.panel_signal(record)
    assert signal["majority_label"] is None
    assert signal["consensus"]["tie"] is True


def test_build_readjudication_sources_and_ranking():
    state = {
        "area": "MNIST_Digits",
        "current_version": "v0.2",
        "holdout": None,
        "benchmark": {"n": 2, "final": {"run_id": "run-bench", "version": "v0.2"}},
        "cycles": [
            {"k": 0, "test_run_id": "run-test0",
             "generator_before": "MNIST_Digits.v0.1", "status": "baseline"},
            {"k": 1, "train_run_id": "run-train1",
             "generator_before": "MNIST_Digits.v0.1", "status": "skipped"},
            {"k": 2, "train_run_id": "run-train2", "candidate_run_id": "run-cand2",
             "generator_before": "MNIST_Digits.v0.1",
             "generator_after": "MNIST_Digits.v0.2", "status": "accepted"},
        ],
    }
    by_run = {
        "run-train1": [
            _mis_record("train_a", "7",
                        [{"label": "1", "confidence": 0.9, "difficulty": "high"}]),
            _mis_record("train_ok", "3",
                        [{"label": "3", "confidence": 0.9, "difficulty": "low"}],
                        mis_type="all_agree", severity="low"),
        ],
        "run-train2": [
            _mis_record("train_b", "8", [
                {"label": "6", "confidence": 0.4, "difficulty": "medium"},
                {"label": "8", "confidence": 0.4, "difficulty": "medium"},
            ], mis_type="model_vs_sme", severity="medium"),
        ],
        "run-cand2": [
            _mis_record("test_c", "4",
                        [{"label": "9", "confidence": 0.95, "difficulty": "high"}]),
        ],
        "run-bench": [
            _mis_record("bench_d", "2",
                        [{"label": "abstain", "confidence": None, "difficulty": "high"}],
                        mis_type="model_vs_sme", severity="medium", split="validation"),
        ],
    }
    block = exp.build_readjudication(
        state,
        load_misalignment=lambda run_id: by_run.get(run_id, []),
        sha_by_image={"train_a": "sha-a"},
    )
    assert block["n_flagged"] == 4  # the all_agree row is not queued
    kinds = {(s["kind"], s["run_id"]) for s in block["sources"]}
    # test evidence = the ACCEPTED candidate eval, not the stale k=0 baseline
    assert ("test", "run-cand2") in kinds
    assert ("test", "run-test0") not in kinds
    assert ("benchmark", "run-bench") in kinds
    items = {i["image_id"]: i for i in block["items"]}
    assert items["train_a"]["sha256"] == "sha-a"
    assert items["train_a"]["source"]["k"] == 1
    assert items["test_c"]["source"]["policy"] == "MNIST_Digits.v0.2"
    assert items["bench_d"]["source"]["policy"] == "MNIST_Digits.v0.2"
    # Four-tier importance rank: the confident-unanimous-wrong panels (T1)
    # lead, most-confident first (test_c @0.95 > train_a @0.9); the split
    # panel (train_b) next; the no-signal all-abstain panel (bench_d) last.
    assert [i["image_id"] for i in block["items"]] == [
        "test_c", "train_a", "train_b", "bench_d",
    ]
    # T1 = misaligned (majority disagrees with SME) + high LLM-consensus.
    assert items["test_c"]["importance"]["tier"] == 1
    assert items["test_c"]["sme_agreement"]["fraction"] == 0.0
    assert items["test_c"]["consensus"]["fraction"] == 1.0


def test_build_readjudication_falls_back_to_baseline_test():
    state = {
        "area": "MNIST_Digits", "current_version": "v0.1",
        "holdout": None, "benchmark": None,
        "cycles": [{"k": 0, "test_run_id": "run-test0",
                    "generator_before": "MNIST_Digits.v0.1", "status": "baseline"}],
    }
    block = exp.build_readjudication(
        state,
        load_misalignment=lambda run_id: [
            _mis_record("t", "1", [{"label": "2", "confidence": 0.8, "difficulty": "low"}]),
        ],
    )
    assert block["sources"][0]["kind"] == "test"
    assert block["sources"][0]["run_id"] == "run-test0"
    assert block["n_flagged"] == 1
    assert block["items"][0]["sha256"] is None


def _write_flagging_state(tmp_path, run_number, *, dry, conf,
                          image_id="img_x", sha="sha-x", area="MNIST_Digits"):
    state = {
        "experiment_id": exp.mint_experiment_id(),
        "run_number": run_number,
        "area": area,
        "seed": run_number,
        "dry_run": dry,
        "status": "completed",
        "started_at": exp.utcnow_iso(),
        "cycles": [],
        "readjudication": {"items": [{
            "image_id": image_id, "sha256": sha, "repo_rel_path": "p.png",
            "split": "dev_golden", "sme_truth": "7",
            "misalignment_type": "consensus_wrong", "severity": "high",
            "source": {"kind": "test", "k": 2, "run_id": f"r{run_number}",
                       "policy": "MNIST_Digits.v0.2"},
            "n_judges": 1, "majority_label": "1",
            "consensus": {"decisive": 1, "majority_count": 1,
                          "fraction": 1.0, "tie": False},
            "avg_confidence": conf, "difficulty_score": 0.5,
            "gradient": {"n": 1, "avg_magnitude": conf, "max_magnitude": conf,
                         "avg_hessian": 0.2, "avg_loss": 1.0},
            "any_boundary": False, "boundary_pairs": [], "votes": [],
        }]},
    }
    exp.write_state(tmp_path, state)


def test_aggregate_readjudication_dedupes_across_runs_and_skips_dry(tmp_path):
    _write_flagging_state(tmp_path, 1, dry=False, conf=0.6)
    _write_flagging_state(tmp_path, 2, dry=False, conf=0.8)
    _write_flagging_state(tmp_path, 3, dry=True, conf=0.9)  # dry -> excluded
    _write_flagging_state(tmp_path, 4, dry=False, conf=0.9,
                          image_id="other", sha="sha-y", area="Generative_AI")
    queue = exp.aggregate_readjudication(tmp_path, area="MNIST_Digits")
    assert queue["n_items"] == 1
    item = queue["items"][0]
    assert item["run_numbers"] == [1, 2]
    assert item["n_runs"] == 2
    assert item["agg"]["avg_confidence"] == pytest.approx(0.7)
    assert item["latest"]["run_number"] == 2
    with_dry = exp.aggregate_readjudication(
        tmp_path, area="MNIST_Digits", include_dry=True
    )
    assert with_dry["items"][0]["n_runs"] == 3
    everything = exp.aggregate_readjudication(tmp_path)
    assert everything["n_items"] == 2


def test_benchmark_images_stay_out_of_the_review_queue(tmp_path):
    for number, split in enumerate(("dev_golden", "holdout", "validation"), start=1):
        _write_flagging_state(tmp_path, number, dry=False, conf=0.6,
                              image_id=f"img-{split}", sha=f"sha-{split}")
        path = next(p for p in exp.experiments_root(tmp_path).glob("*/experiment.json")
                    if json.loads(p.read_text())["run_number"] == number)
        state = json.loads(path.read_text())
        state["readjudication"]["items"][0]["split"] = split
        path.write_text(json.dumps(state))
    queue = exp.aggregate_readjudication(tmp_path, area="MNIST_Digits")
    assert [item["image_id"] for item in queue["items"]] == ["img-dev_golden"]
    assert queue["n_items"] == queue["n_open"] == 1
    assert queue["n_benchmark_held_out"] == 2


def test_aggregate_readjudication_rebuilds_queue_for_unflagged_runs(tmp_path):
    # A driver killed mid-run (SIGKILL, stuck "running", benchmark crash)
    # never reaches end-of-run flagging, so experiment.json has no
    # readjudication block — but its labels are on disk. The aggregate must
    # rebuild the queue from data/runs/<id>/scoring/misalignment.json so any
    # run with recorded labels still surfaces its residual misalignments.
    state = {
        "experiment_id": exp.mint_experiment_id(),
        "run_number": 7,
        "area": "MNIST_Digits",
        "seed": 7,
        "dry_run": False,
        "status": "stopped",          # died before finalize
        "current_version": "v0.1",
        "started_at": exp.utcnow_iso(),
        "holdout": None, "benchmark": None,
        "readjudication": None,        # <- the gap this test locks
        "cycles": [{"k": 0, "test_run_id": "run-killed",
                    "generator_before": "MNIST_Digits.v0.1",
                    "status": "baseline"}],
    }
    exp.write_state(tmp_path, state)
    scoring = tmp_path / "data" / "runs" / "run-killed" / "scoring"
    scoring.mkdir(parents=True)
    (scoring / "misalignment.json").write_text(json.dumps({"records": [
        _mis_record("img_dead", "3",
                    [{"label": "8", "confidence": 0.9, "difficulty": "low"}]),
    ]}), encoding="utf-8")

    queue = exp.aggregate_readjudication(tmp_path, area="MNIST_Digits")
    assert queue["n_items"] == 1
    item = queue["items"][0]
    assert item["image_id"] == "img_dead"
    assert item["run_numbers"] == [7]
    assert item["latest"]["run_id"] == "run-killed"


def test_mnist_prompts_never_recommend_abstain():
    # Attila's standing rule: judges must always return a label; confidence
    # [0,1] + difficulty carry the uncertainty. The parser still falls back
    # to the abstain sentinel on malformed replies but the PROMPT must never
    # suggest it.
    from pipeline.providers.ontology import (
        MNIST_SYSTEM_PROMPT, MNIST_USER_INSTRUCTIONS,
    )
    lowered = MNIST_SYSTEM_PROMPT.lower()
    assert "abstain is legitimate" not in lowered
    assert "never abstain" in lowered
    assert "always return exactly one digit" in lowered
    assert "or \"abstain\"" not in MNIST_USER_INSTRUCTIONS.lower()


def test_genai_prompts_never_recommend_abstain():
    # Same rule for the GenAI area (Attila 2026-07-09: gemma abstained on
    # 7/50). The prompt demands a decisive label, the enum offers none, and
    # legacy policy clauses that mention abstain are explicitly overridden.
    from pipeline.providers._prompts import (
        LABELING_RESPONSE_SCHEMA,
        LABELING_SYSTEM_PROMPT,
        LABELING_USER_INSTRUCTIONS,
    )
    lowered = LABELING_SYSTEM_PROMPT.lower()
    assert "abstain is a legitimate answer" not in lowered
    assert "never abstain" in lowered
    assert "still commit" in lowered
    assert "this output contract overrides it" in lowered
    assert "label=abstain" not in lowered
    assert "never abstain" in LABELING_USER_INSTRUCTIONS.lower()
    assert "abstain" not in LABELING_RESPONSE_SCHEMA["properties"]["label"]["enum"]


def _blame_vote(model, label, cites, conf=0.9, l2=None):
    return {"labeler_id": model, "label": label, "confidence": conf,
            "policy_citations": cites, "l2_label": l2 or ""}


def test_policy_blame_is_model_agnostic_and_ranks_shared_failures():
    # Attila 2026-07-10: a failure observed in one judge should improve the
    # guideline for ALL judges — so blame requires ≥2 DISTINCT models, and a
    # single model's quirk never steers the policy.
    records = [
        {"image_id": "img_a", "sme_truth": "gen_ai", "votes": [
            _blame_vote("m/one", "not_gen_ai", ["GA.boundary.cgi_game_render"]),
            _blame_vote("m/two", "not_gen_ai", [], l2="GA.boundary.cgi_game_render"),
            _blame_vote("m/three", "gen_ai", ["GA.surface_texture.plastic_skin"]),
        ]},
        {"image_id": "img_b", "sme_truth": "gen_ai", "votes": [
            _blame_vote("m/one", "not_gen_ai",
                        ["GA.boundary.cgi_game_render", "GA.quirk.solo"]),
            _blame_vote("m/two", "gen_ai", ["GA.boundary.cgi_game_render"]),
        ]},
    ]
    blame = exp.policy_blame(records)
    assert [b["node"] for b in blame] == ["GA.boundary.cgi_game_render"]
    top = blame[0]
    # 3 wrong votes (l2_label counts as a citation), 1 right vote (m/two on
    # img_b cited the node while agreeing with truth), 2 distinct models.
    assert top["n_wrong_votes"] == 3
    assert top["n_right_votes"] == 1
    assert top["n_models_wrong"] == 2
    assert top["models_wrong"] == ["m/one", "m/two"]
    assert top["example_images"] == ["img_a", "img_b"]
    # GA.quirk.solo: wrong-cited by ONE model only -> excluded.
    # plastic_skin: only right votes -> excluded.
    assert exp.policy_blame(records, min_models=1)[0]["node"] == "GA.boundary.cgi_game_render"


def test_blame_share_amplifies_anchor_value_and_steers_top_importance():
    # amp = (1 + mean|g|)(1 + ½b)(1 + s_blame) — the blame factor applies
    # only when blamed_nodes is passed (anchor-selection side); the SME
    # queue's historical rank stays byte-identical.
    base = exp.importance_scores(
        sme_fraction=0.0, consensus_fraction=1.0, majority_aligned=False,
        mean_grad=0.5, boundary_rate=0.0)
    boosted = exp.importance_scores(
        sme_fraction=0.0, consensus_fraction=1.0, majority_aligned=False,
        mean_grad=0.5, boundary_rate=0.0, blame_share=1.0)
    assert boosted["anchor"] == pytest.approx(base["anchor"] * 2.0)
    assert base["blame_share"] == 0.0 and boosted["blame_share"] == 1.0

    # Two misaligned images: A's wrong votes cite a blamed node, B's do not.
    # Same confidences, so without blame they tie-break by id (A first
    # anyway) — make B strictly stronger without blame to prove the flip.
    rec_a = {"image_id": "img_a", "sme_truth": "gen_ai",
             "misalignment_type": "consensus_wrong", "votes": [
                 _blame_vote("m/1", "not_gen_ai", ["GA.bad.clause"], conf=0.8),
                 _blame_vote("m/2", "not_gen_ai", ["GA.bad.clause"], conf=0.8)]}
    rec_b = {"image_id": "img_b", "sme_truth": "gen_ai",
             "misalignment_type": "consensus_wrong", "votes": [
                 _blame_vote("m/1", "not_gen_ai", ["GA.fine.node"], conf=0.95),
                 _blame_vote("m/2", "not_gen_ai", ["GA.fine.node"], conf=0.95)]}
    without = exp.select_anchors(
        [rec_a, rec_b], seed=1, k=1, max_anchors=1, strategy="top_importance")
    assert without[0]["image_id"] == "img_b"   # higher |g| wins unblamed
    with_blame = exp.select_anchors(
        [rec_a, rec_b], seed=1, k=1, max_anchors=1, strategy="top_importance",
        blamed_nodes=frozenset({"GA.bad.clause"}))
    assert with_blame[0]["image_id"] == "img_a"  # policy-attributable wins


def test_policy_blame_wrong_share_and_hints():
    def rec(image_id, votes):
        return {"image_id": image_id, "sme_truth": "gen_ai", "votes": votes}
    records = [rec(f"img_{i}", [
        _blame_vote("m/1", "not_gen_ai", ["GA.mostly_wrong"]),
        _blame_vote("m/2", "not_gen_ai", ["GA.mostly_wrong", "GA.mixed"]),
        _blame_vote("m/3", "gen_ai", ["GA.mixed"]),
    ]) for i in range(3)]
    table = {r["node"]: r for r in exp.policy_blame(records, min_models=1, top_n=None)}
    assert table["GA.mostly_wrong"]["wrong_share"] == 1.0
    assert table["GA.mostly_wrong"]["hint"] == "remove_or_narrow"
    # GA.mixed: 3 wrong (m/2) + 3 right (m/3) -> share 0.5 at volume -> split.
    assert table["GA.mixed"]["wrong_share"] == 0.5
    assert table["GA.mixed"]["hint"] == "split_or_tighten"
    # Full table (top_n=None) keeps single-model rows too.
    assert exp.policy_blame(records, min_models=2, top_n=None) != []


def test_policy_blame_flows_into_drafter_and_gate_packets():
    blame = [{"node": "GA.boundary.cgi_game_render", "n_wrong_votes": 3,
              "n_right_votes": 1, "n_models_wrong": 2,
              "models_wrong": ["m/one", "m/two"],
              "avg_wrong_confidence": 0.9, "example_images": ["img_a"]}]
    drafter = exp.build_drafter_messages(
        policy_markdown="# P", base_version="v0.1", area="Generative_AI",
        anchors=[], max_changes=3, k=1, policy_blame=blame,
    )
    payload = json.loads(drafter[1]["content"])
    assert payload["policy_blame"] == blame
    bare = exp.build_drafter_messages(
        policy_markdown="# P", base_version="v0.1", area="Generative_AI",
        anchors=[], max_changes=3, k=1,
    )
    assert "policy_blame" not in json.loads(bare[1]["content"])

    gate = json.loads(exp.build_gate_messages(
        metric=exp.GATE_METRIC, value_before=0.9, value_after=0.95, epsilon=0.0,
        metric_pass=True, metrics_before={}, metrics_after={}, diffs=[],
        anchors=[], k=1, policy_blame=blame,
    )[1]["content"])
    assert gate["policy_blame_nodes"] == blame


def test_prompts_carry_blame_guidance_and_removal_freedom():
    # The drafter may delete/narrow/simplify — not just append (Attila
    # 2026-07-10) — and both gate prompts must not treat removal as unsound.
    for area in ("MNIST_Digits", "Generative_AI"):
        prompt = exp.drafter_system_prompt(area=area, max_changes=3)
        assert "POLICY BLAME" in prompt
        assert "EDIT REPERTOIRE" in prompt
        assert "REMOVE" in prompt
        assert "not limited to" in prompt
        assert "restrains ADDITIONS" in prompt
    for gate_prompt in (exp.GATE_SYSTEM_PROMPT, exp.GATE_AGENT_ONLY_SYSTEM_PROMPT):
        assert "never treat removal or simplification as inherently unsound" in gate_prompt
        assert "policy_blame_nodes" in gate_prompt


def test_drafter_prompt_forbids_abstain_and_unknown_nodes():
    # The policy-updater must never grow abstain/unknown/uncertain labels,
    # nodes, or routing rules — uncertainty lives in confidence/difficulty.
    for area in ("MNIST_Digits", "Generative_AI"):
        prompt = exp.drafter_system_prompt(area=area, max_changes=3).lower()
        assert "never add" in prompt
        assert "'abstain'/'unknown'/'uncertain'" in prompt


def test_build_readjudication_clears_stale_flag_on_later_all_agree():
    # sample_train_batch re-uses train ids once the pool runs short: an image
    # misaligned at k=1 but re-judged all_agree at k=3 must NOT stay queued.
    state = {
        "area": "MNIST_Digits", "current_version": "v0.1",
        "holdout": None, "benchmark": None,
        "cycles": [
            {"k": 1, "train_run_id": "run-t1",
             "generator_before": "MNIST_Digits.v0.1", "status": "skipped"},
            {"k": 3, "train_run_id": "run-t3",
             "generator_before": "MNIST_Digits.v0.1", "status": "skipped"},
        ],
    }
    by_run = {
        "run-t1": [_mis_record("img_reused", "7",
                               [{"label": "1", "confidence": 0.9, "difficulty": "high"}])],
        "run-t3": [_mis_record("img_reused", "7",
                               [{"label": "7", "confidence": 0.9, "difficulty": "low"}],
                               mis_type="all_agree", severity="low")],
    }
    block = exp.build_readjudication(
        state, load_misalignment=lambda run_id: by_run.get(run_id, []),
    )
    assert block["n_flagged"] == 0
    assert block["items"] == []


def test_build_readjudication_holdout_start_leg_fallback():
    # A run stopped between the paid start leg and the final leg still
    # surfaces the start leg's misalignments (latest available evidence).
    state = {
        "area": "MNIST_Digits", "current_version": "v0.1",
        "holdout": {"n": 1, "start": {"run_id": "run-hold-start", "version": "v0.1"}},
        "benchmark": None,
        "cycles": [],
    }
    block = exp.build_readjudication(
        state,
        load_misalignment=lambda run_id: [
            _mis_record("hold_x", "5",
                        [{"label": "6", "confidence": 0.8, "difficulty": "medium"}],
                        split="holdout"),
        ] if run_id == "run-hold-start" else [],
    )
    assert [(s["kind"], s["run_id"]) for s in block["sources"]] == [
        ("holdout", "run-hold-start"),
    ]
    assert block["items"][0]["source"]["policy"] == "MNIST_Digits.v0.1"


def test_policy_quotes_hard_capped_at_schema_limit():
    # A model ignoring the soft <=240-char instruction must not produce a
    # vote that fails llm-output schema validation (maxLength 600).
    from pipeline.providers.base import coerce_label_fields

    fields = coerce_label_fields({
        "label": "7", "l2_label": "MD.digit.7",
        "justification": "long enough to pass the sanity floor",
        "confidence": 0.9, "difficulty": "low", "is_boundary": False,
        "policy_citations": ["MD.digit.7"],
        "policy_quotes": ["q" * 700, "short"],
    })
    assert len(fields["policy_quotes"][0]) == 600
    assert fields["policy_quotes"][1] == "short"


# ---------------------------------------------------------------------------
# Wave 6: named versions (vRUN.k), top-gradient anchors, multimodal drafter


def test_accept_proposal_explicit_version_name(tmp_path):
    from pipeline.policy_diff import accept_proposal, propose_diff

    graph = tmp_path / "policy-graph" / "MNIST_Digits"
    (graph / "v0.1").mkdir(parents=True)
    (graph / "v0.1" / "MD.root.md").write_text("# root v0.1\n", encoding="utf-8")

    proposal = propose_diff(
        repo_root=tmp_path, run_id="r1", base_version="v0.1", domain="MNIST_Digits",
        proposed_files={"MD.root.md": "# improved\n"},
    )
    accepted = accept_proposal(
        repo_root=tmp_path, proposal_id=proposal["proposal_id"],
        allow_branch=True, new_version="v5.3",
    )
    assert accepted["new_version"] == "v5.3"
    assert (graph / "v5.3" / "MD.root.md").exists()

    # Name collision falls back to the global mint instead of failing the
    # paid accept; bad formats are rejected outright.
    proposal2 = propose_diff(
        repo_root=tmp_path, run_id="r2", base_version="v0.1", domain="MNIST_Digits",
        proposed_files={"MD.root.md": "# improved again\n"},
    )
    with pytest.raises(ValueError, match="vMAJOR.MINOR"):
        accept_proposal(repo_root=tmp_path, proposal_id=proposal2["proposal_id"],
                        allow_branch=True, new_version="run5-k3")
    accepted2 = accept_proposal(
        repo_root=tmp_path, proposal_id=proposal2["proposal_id"],
        allow_branch=True, new_version="v5.3",
    )
    assert accepted2["new_version"] == "v5.4"  # max(v0.1, v5.3) minor + 1


def test_select_anchors_top_gradient_ranks_confident_wrong_first():
    records = [
        # right at 0.9 -> |g| = 0.1
        _mis_record("img_low", "7",
                    [{"label": "7", "confidence": 0.9, "difficulty": "low"}],
                    mis_type="model_vs_sme", severity="medium"),
        # wrong at 0.95 -> |g| = 0.95
        _mis_record("img_high", "7",
                    [{"label": "1", "confidence": 0.95, "difficulty": "high"}]),
        # wrong at 0.6 -> |g| = 0.6
        _mis_record("img_mid", "7",
                    [{"label": "1", "confidence": 0.6, "difficulty": "medium"}]),
        # all-abstain -> no gradient signal at all -> ranked first
        _mis_record("img_nosignal", "7",
                    [{"label": "abstain", "confidence": None, "difficulty": "high"}],
                    mis_type="model_vs_sme", severity="medium"),
        _mis_record("img_agree", "7",
                    [{"label": "7", "confidence": 0.9, "difficulty": "low"}],
                    mis_type="all_agree", severity="low"),
    ]
    anchors = exp.select_anchors(records, seed=1, k=1, max_anchors=3,
                                 strategy="top_gradient")
    assert [a["image_id"] for a in anchors] == ["img_nosignal", "img_high", "img_mid"]
    with pytest.raises(ValueError, match="unknown anchor strategy"):
        exp.select_anchors(records, seed=1, k=1, max_anchors=3, strategy="s9")


def test_build_drafter_messages_attaches_images_per_provider():
    anchors = [{"image_id": "img1", "sme_truth": "7", "misalignment_type": "consensus_wrong",
                "severity": "high", "votes": []}]
    images = [{"image_id": "img1", "sme_truth": "7",
               "mime_type": "image/jpeg", "b64": "QUJD"}]
    base = dict(policy_markdown="# policy", base_version="v0.1",
                area="MNIST_Digits", anchors=anchors, max_changes=1, k=2)

    plain = exp.build_drafter_messages(**base)
    assert isinstance(plain[1]["content"], str)

    openai_msgs = exp.build_drafter_messages(**base, anchor_images=images,
                                             provider="openai")
    parts = openai_msgs[1]["content"]
    assert isinstance(parts, list)
    image_parts = [p for p in parts if p.get("type") == "image_url"]
    assert image_parts[0]["image_url"]["url"] == "data:image/jpeg;base64,QUJD"
    assert any(p.get("type") == "text" and "img1" in p.get("text", "")
               for p in parts)

    anthropic_msgs = exp.build_drafter_messages(**base, anchor_images=images,
                                                provider="anthropic")
    blocks = anthropic_msgs[1]["content"]
    image_blocks = [p for p in blocks if p.get("type") == "image"]
    assert image_blocks[0]["source"] == {
        "type": "base64", "media_type": "image/jpeg", "data": "QUJD",
    }
    # System stays a plain string either way (anthropic flattens it to text).
    assert isinstance(openai_msgs[0]["content"], str)


# ---------------------------------------------------------------------------
# Aligned anchors (Attila 2026-07-07): learn from correct classifications too


def test_select_aligned_anchors_picks_only_correct_and_respects_cap():
    records = ([_mis(f"ok{i}", "all_agree") for i in range(15)]
               + [_mis(f"bad{i}") for i in range(5)])
    aligned = exp.select_aligned_anchors(records, seed=5, k=1, max_aligned=8)
    assert len(aligned) == 8
    assert all(a["misalignment_type"] == "all_agree" for a in aligned)
    # seeded + reproducible; varies by cycle k
    assert aligned == exp.select_aligned_anchors(records, seed=5, k=1, max_aligned=8)
    assert aligned != exp.select_aligned_anchors(records, seed=5, k=2, max_aligned=8)


def test_select_aligned_anchors_respects_train_ids_and_disable():
    records = [_mis("in1", "all_agree"), _mis("out1", "all_agree"),
               _mis("in2", "consensus_wrong")]
    aligned = exp.select_aligned_anchors(records, seed=1, k=1, max_aligned=5,
                                         train_ids=["in1", "in2"])
    assert [a["image_id"] for a in aligned] == ["in1"]  # out1 excluded, in2 not all_agree
    # max_aligned == 0 disables the aligned side entirely
    assert exp.select_aligned_anchors(records, seed=1, k=1, max_aligned=0) == []


def test_build_drafter_messages_carries_aligned_anchors_and_images():
    mis = [{"image_id": "wrong1", "sme_truth": "4", "misalignment_type": "consensus_wrong",
            "severity": "high", "votes": []}]
    aligned = [{"image_id": "right1", "sme_truth": "8", "misalignment_type": "all_agree",
                "severity": "low", "votes": []}]
    mis_imgs = [{"image_id": "wrong1", "sme_truth": "4", "mime_type": "image/jpeg", "b64": "QUJD"}]
    aligned_imgs = [{"image_id": "right1", "sme_truth": "8", "mime_type": "image/jpeg", "b64": "WFla"}]

    # Text-only path still carries aligned_samples in the JSON payload.
    plain = exp.build_drafter_messages(
        policy_markdown="# p", base_version="v0.1", area="MNIST_Digits",
        anchors=mis, aligned_anchors=aligned, max_changes=1, k=2)
    payload = json.loads(plain[1]["content"])
    assert [s["image_id"] for s in payload["misaligned_samples"]] == ["wrong1"]
    assert [s["image_id"] for s in payload["aligned_samples"]] == ["right1"]

    # Multimodal: BOTH image groups attach, each labeled, aligned marked correct.
    msgs = exp.build_drafter_messages(
        policy_markdown="# p", base_version="v0.1", area="MNIST_Digits",
        anchors=mis, aligned_anchors=aligned, max_changes=1, k=2,
        anchor_images=mis_imgs, aligned_images=aligned_imgs, provider="openai")
    parts = msgs[1]["content"]
    urls = [p["image_url"]["url"] for p in parts if p.get("type") == "image_url"]
    assert urls == ["data:image/jpeg;base64,QUJD", "data:image/jpeg;base64,WFla"]
    texts = " ".join(p.get("text", "") for p in parts if p.get("type") == "text")
    assert "MISALIGNED" in texts and "ALIGNED" in texts and "CORRECTLY" in texts

    # Aligned images alone (misaligned images suppressed) still trigger multimodal.
    only_aligned = exp.build_drafter_messages(
        policy_markdown="# p", base_version="v0.1", area="MNIST_Digits",
        anchors=mis, aligned_anchors=aligned, max_changes=1, k=2,
        aligned_images=aligned_imgs, provider="openai")
    assert isinstance(only_aligned[1]["content"], list)


def _cvote(label, cites=()):
    return {"label": label, "policy_citations": list(cites)}


def test_drafter_feedback_is_opt_in_per_packet_and_changes_nothing_without_it():
    # docs/drafter-acceptance-review.md, steps A and B.
    mis = [{"image_id": "a1", "sme_truth": "gen_ai", "misalignment_type": "consensus_wrong",
            "votes": []}]
    base = exp.build_drafter_messages(
        policy_markdown="# p", base_version="v0.1", area="Generative_AI",
        anchors=mis, max_changes=1, k=2)
    assert base[0]["content"] == exp.drafter_system_prompt(area="Generative_AI", max_changes=1)
    assert not {"gate_context", "edit_history", "error_mix"} & set(json.loads(base[1]["content"]))
    fed = exp.build_drafter_messages(
        policy_markdown="# p", base_version="v0.1", area="Generative_AI",
        anchors=mis, max_changes=1, k=2,
        gate_context={"rule": "Hard rule", "current_recall": 0.7, "current_fpr": 0.1},
        edit_history=[{"cycle_k": 1, "outcome": "rejected"}],
        error_mix={"misaligned_by_truth": {"gen_ai": 5}})
    payload = json.loads(fed[1]["content"])
    assert payload["gate_context"]["current_fpr"] == 0.1
    assert payload["edit_history"][0]["outcome"] == "rejected"
    assert fed[0]["content"].endswith(exp.DRAFTER_FEEDBACK_GUIDANCE)


def test_drafter_edit_history_keeps_decided_cycles_with_gate_numbers():
    cycles = [
        {"k": 0, "status": "baseline"},
        {"k": 1, "status": "skipped",
         "learned": [{"kind": "node", "change": "modified", "node_id": "GA.x", "title": "X"}],
         "gate": {"rule": {"reason": "FPR rose 0.06, more than its tolerance 0.03"},
                  "recall_before": 0.7, "recall_after": 0.8, "fpr_before": 0.1,
                  "fpr_after": 0.16, "flips": {"good": 9, "bad": 6}}},
        {"k": 2, "status": "open"},
    ]
    rows = exp.drafter_edit_history(cycles)
    assert len(rows) == 1 and rows[0]["outcome"] == "rejected"
    assert rows[0]["nodes"] == ["modified GA.x (X)"]
    assert rows[0]["fpr"] == [0.1, 0.16] and rows[0]["flips_bad"] == 6
    assert rows[0]["reason"].startswith("FPR rose")


def test_contrast_aligned_anchors_show_the_other_class_at_the_same_nodes():
    # Most errors are AI images called real, citing GA.texture; the aligned
    # anchors should be the real photos that also cite GA.texture first.
    anchors = [
        {"image_id": f"m{i}", "sme_truth": "gen_ai", "misalignment_type": "consensus_wrong",
         "votes": [_cvote("not_gen_ai", ["GA.texture"])]} for i in range(3)
    ]
    right = [
        {"image_id": "r_tex", "sme_truth": "not_gen_ai", "misalignment_type": "all_agree",
         "votes": [_cvote("not_gen_ai", ["GA.texture"])]},
        {"image_id": "r_other", "sme_truth": "not_gen_ai", "misalignment_type": "all_agree",
         "votes": [_cvote("not_gen_ai", ["GA.light"])]},
        {"image_id": "g_tex", "sme_truth": "gen_ai", "misalignment_type": "all_agree",
         "votes": [_cvote("gen_ai", ["GA.texture"])]},
        {"image_id": "g_other", "sme_truth": "gen_ai", "misalignment_type": "all_agree",
         "votes": [_cvote("gen_ai", ["GA.light"])]},
    ]
    records = anchors + right
    picked = exp.select_contrast_aligned_anchors(records, anchors, seed=1, k=1, max_aligned=2)
    assert [r["image_id"] for r in picked] == ["r_other", "r_tex"]
    picked = exp.select_contrast_aligned_anchors(records, anchors, seed=1, k=1, max_aligned=3)
    assert "g_tex" in {r["image_id"] for r in picked}
    assert exp.select_contrast_aligned_anchors(records, anchors, seed=1, k=1,
                                               max_aligned=0) == []
    mix = exp.drafter_error_mix(anchors, records)
    assert mix["misaligned_by_truth"] == {"gen_ai": 3}
    assert mix["batch_images_by_truth"] == {"gen_ai": 5, "not_gen_ai": 2}


# ---------------------------------------------------------------------------
# Wave 7: the importance formalism — SME alignment vs LLM consensus, 4 tiers


def _panel(truth, votes):
    return _mis_record("x", truth, votes, mis_type="model_vs_sme")


def test_panel_signal_splits_sme_alignment_from_llm_consensus():
    # 4 judges, SME truth = 7. Three say "1" (wrong, agree with each other),
    # one says "7" (right). LLM consensus is HIGH (3/4 on "1"); SME agreement
    # is LOW (1/4 match the human). The two signals must not be conflated.
    sig = exp.panel_signal(_panel("7", [
        {"label": "1", "confidence": 0.9, "difficulty": "high"},
        {"label": "1", "confidence": 0.9, "difficulty": "high"},
        {"label": "1", "confidence": 0.8, "difficulty": "medium"},
        {"label": "7", "confidence": 0.6, "difficulty": "low"},
    ]))
    assert sig["consensus"]["fraction"] == 0.75          # LLM<->LLM
    assert sig["sme_agreement"]["fraction"] == 0.25      # LLM<->SME
    assert sig["sme_agreement"]["n_agree"] == 1
    assert sig["majority_aligned"] is False              # plurality "1" != 7
    assert sig["importance"]["tier"] == 1                # misaligned + high consensus


def test_importance_four_tier_ordering():
    def score(sme_frac, consensus, aligned):
        return exp.importance_scores(
            sme_fraction=sme_frac, consensus_fraction=consensus,
            majority_aligned=aligned, mean_grad=0.5, boundary_rate=0.0,
        )
    t1 = score(0.0, 1.0, False)   # misaligned + high consensus
    t2 = score(0.0, 0.34, False)  # misaligned + low consensus
    t3 = score(1.0, 0.34, True)   # aligned + low consensus
    t4 = score(1.0, 1.0, True)    # aligned + high consensus (ideal)
    assert (t1["tier"], t2["tier"], t3["tier"], t4["tier"]) == (1, 2, 3, 4)
    # The continuous base score respects the same ordering.
    assert t1["base"] > t2["base"] > t3["base"] > t4["base"]


def test_importance_boundary_and_confidence_amplify():
    plain = exp.importance_scores(sme_fraction=0.0, consensus_fraction=1.0,
                                  majority_aligned=False, mean_grad=0.0,
                                  boundary_rate=0.0)
    boundaried = exp.importance_scores(sme_fraction=0.0, consensus_fraction=1.0,
                                       majority_aligned=False, mean_grad=0.9,
                                       boundary_rate=1.0)
    assert boundaried["anchor"] > plain["anchor"]        # both amplifiers raise it
    assert boundaried["tier"] == plain["tier"] == 1      # tier is amplifier-blind


def test_human_confidence_fades_readjudication():
    assert exp.human_confidence(0) == 0.0
    assert exp.human_confidence(1) == pytest.approx(0.8, abs=1e-5)
    assert exp.human_confidence(2) == pytest.approx(0.833333, abs=1e-5)
    assert exp.human_confidence(3) > exp.human_confidence(2)
    # A re-confirmed label (m=3) has lower re-adjudication priority than a
    # default single-confirmation one, with identical panel evidence.
    common = dict(sme_fraction=0.0, consensus_fraction=1.0, majority_aligned=False,
                  mean_grad=0.9, boundary_rate=0.0)
    fresh = exp.importance_scores(**common, sme_confirmations=1)
    confirmed = exp.importance_scores(**common, sme_confirmations=3)
    assert confirmed["readjudication"] < fresh["readjudication"]
    assert confirmed["anchor"] == fresh["anchor"]        # policy value is unchanged


def test_select_anchors_top_importance_leads_with_confident_unanimous_wrong():
    records = [
        # aligned, unanimous (T4) — least important
        _mis_record("aligned", "7", [
            {"label": "7", "confidence": 0.9, "difficulty": "low"},
            {"label": "7", "confidence": 0.9, "difficulty": "low"},
        ], mis_type="model_vs_sme"),
        # misaligned, split (T2)
        _mis_record("split", "7", [
            {"label": "1", "confidence": 0.6, "difficulty": "medium"},
            {"label": "3", "confidence": 0.6, "difficulty": "medium"},
        ]),
        # misaligned, unanimous & confident (T1) — most important
        _mis_record("systematic", "7", [
            {"label": "1", "confidence": 0.95, "difficulty": "high"},
            {"label": "1", "confidence": 0.95, "difficulty": "high"},
        ]),
    ]
    anchors = exp.select_anchors(records, seed=1, k=1, max_anchors=3,
                                 strategy="top_importance")
    assert anchors[0]["image_id"] == "systematic"


def test_importance_tie_is_low_consensus_not_high():
    # An even split (1-1, 2-2) has consensus fraction exactly 0.5 — a TIE, not
    # consensus. It must land in the low-consensus tier (T2 misaligned / T3
    # aligned), never T1/T4. The continuous score is unaffected (only the badge).
    tie_misaligned = exp.importance_scores(
        sme_fraction=0.0, consensus_fraction=0.5, majority_aligned=False,
        mean_grad=0.5, boundary_rate=0.0)
    assert tie_misaligned["tier"] == 2
    real_consensus = exp.importance_scores(
        sme_fraction=0.0, consensus_fraction=0.75, majority_aligned=False,
        mean_grad=0.5, boundary_rate=0.0)
    assert real_consensus["tier"] == 1
    # A 4-judge 2-2 split, both pairs wrong different ways, is tier 2 via panel_signal.
    sig = exp.panel_signal({"sme_truth": "7", "votes": [
        {"label": "1", "confidence": 0.9}, {"label": "1", "confidence": 0.9},
        {"label": "3", "confidence": 0.9}, {"label": "3", "confidence": 0.9}]})
    assert sig["consensus"]["fraction"] == 0.5 and sig["consensus"]["tie"] is True
    assert sig["importance"]["tier"] == 2


# ---------------------------------------------------------------------------
# SME re-adjudication actions (confirm fades, overturn re-scores)


def _seed_queue_experiment(tmp_path, votes, truth="7"):
    """Write one completed experiment.json whose queue holds a single item."""
    exp_dir = tmp_path / "data" / "experiments" / "exp-20260101T000000-aaaaaa"
    exp_dir.mkdir(parents=True)
    sig = exp.panel_signal({"sme_truth": truth, "votes": votes})
    item = {"image_id": "img1", "sha256": "sha-1", "repo_rel_path": "p.png",
            "split": "dev_golden", "sme_truth": truth,
            "misalignment_type": "consensus_wrong", "severity": "high",
            "source": {"kind": "test", "k": 0, "run_id": "r0", "policy": "MNIST_Digits.v0.1"},
            **sig, "votes": votes}
    state = {"experiment_id": "exp-20260101T000000-aaaaaa", "run_number": 1,
             "area": "MNIST_Digits", "seed": 1, "status": "completed",
             "started_at": "2026-01-01T00:00:00Z", "dry_run": False,
             "cycles": [], "readjudication": {"items": [item]}}
    (exp_dir / "experiment.json").write_text(json.dumps(state), encoding="utf-8")


def test_record_and_fold_adjudications(tmp_path):
    exp.record_adjudication(tmp_path, area="MNIST_Digits", key="k1", image_id="i1",
                            verdict="confirm", prior_truth="7")
    exp.record_adjudication(tmp_path, area="MNIST_Digits", key="k1", image_id="i1",
                            verdict="confirm")
    by_key = exp.load_adjudications(tmp_path, area="MNIST_Digits")
    eff, conf, res = exp._fold_reviews(by_key["k1"], "7")
    assert (eff, conf, res) == ("7", 3, "confirmed")  # seed + 2 confirms
    # An overturn resets to the new label with the overturning SME as sole confirmer.
    exp.record_adjudication(tmp_path, area="MNIST_Digits", key="k1", image_id="i1",
                            verdict="overturn", new_label="1")
    by_key = exp.load_adjudications(tmp_path, area="MNIST_Digits")
    eff, conf, res = exp._fold_reviews(by_key["k1"], "7")
    assert (eff, conf, res) == ("1", 1, "overturned")
    with pytest.raises(ValueError):
        exp.record_adjudication(tmp_path, area="MNIST_Digits", key="k1", image_id="i1",
                                verdict="overturn")  # missing new_label
    with pytest.raises(ValueError):
        exp.record_adjudication(tmp_path, area="MNIST_Digits", key="k1", image_id="i1",
                                verdict="bogus")


def test_confirm_fades_and_overturn_reclassifies(tmp_path):
    # 4 judges all say "1"; SME truth "7" -> T1 (unanimous & wrong).
    votes = [{"model": f"m{i}", "label": "1", "confidence": 0.9, "difficulty": "high",
              "is_boundary": False} for i in range(4)]
    _seed_queue_experiment(tmp_path, votes, truth="7")

    q0 = exp.aggregate_readjudication(tmp_path, area="MNIST_Digits")
    it0 = q0["items"][0]
    assert q0["n_open"] == 1
    assert it0["review"]["resolution"] == "open"
    base_imp = it0["agg"]["effective_importance"]
    assert it0["agg"]["worst_tier"] == 1

    # CONFIRM: the golden label holds, human confidence rises -> importance fades.
    exp.record_adjudication(tmp_path, area="MNIST_Digits", key="sha-1", image_id="img1",
                            verdict="confirm", prior_truth="7")
    q1 = exp.aggregate_readjudication(tmp_path, area="MNIST_Digits")
    it1 = q1["items"][0]
    assert it1["review"]["resolution"] == "confirmed"
    assert it1["review"]["resolved"] is True      # m=2 (seed + confirm) -> ≥2 SMEs agree
    assert q1["n_open"] == 0
    assert it1["agg"]["effective_importance"] < base_imp
    assert it1["agg"]["human_confidence"] > 0.5   # m=2 -> 0.833

    # OVERTURN to "1" (what the panel confidently said): the item is re-scored
    # against the new truth and becomes T4 (aligned & unanimous) — it drops.
    exp.record_adjudication(tmp_path, area="MNIST_Digits", key="sha-1", image_id="img1",
                            verdict="overturn", prior_truth="7", new_label="1")
    q2 = exp.aggregate_readjudication(tmp_path, area="MNIST_Digits")
    it2 = q2["items"][0]
    assert it2["review"]["resolution"] == "overturned"
    assert it2["review"]["effective_label"] == "1"
    assert it2["review"]["overturned_from"] == "7"
    # A lone overturn is one SME's new opinion (m=1) — it stays OPEN for a 2nd.
    assert it2["review"]["resolved"] is False
    assert q2["n_open"] == 1
    assert it2["agg"]["recomputed"]["tier"] == 4          # aligned + high consensus
    assert it2["agg"]["recomputed"]["sme_fraction"] == 1.0
    assert it2["agg"]["effective_importance"] < base_imp  # dropped hard


def test_still_misaligned_overturn_stays_open_and_top_priority(tmp_path):
    # The review's finding: overturning to a label NO judge gave leaves the
    # panel still misaligned (T1). It must stay OPEN and high-priority — a
    # lone overturn is not a resolution, and the item still needs a 2nd SME.
    votes = [{"model": f"m{i}", "label": "9", "confidence": 0.9, "difficulty": "high",
              "is_boundary": False} for i in range(4)]
    _seed_queue_experiment(tmp_path, votes, truth="8")
    exp.record_adjudication(tmp_path, area="MNIST_Digits", key="sha-1", image_id="img1",
                            verdict="overturn", prior_truth="8", new_label="3")
    q = exp.aggregate_readjudication(tmp_path, area="MNIST_Digits")
    it = q["items"][0]
    assert it["review"]["resolution"] == "overturned"
    assert it["review"]["effective_label"] == "3"
    assert it["review"]["resolved"] is False       # only 1 SME so far
    assert q["n_open"] == 1                          # still needs a human
    assert it["agg"]["recomputed"]["tier"] == 1     # panel still confidently wrong vs "3"
    assert it["agg"]["recomputed"]["sme_fraction"] == 0.0
    # A second SME confirming the overturn (m=2) finally resolves it.
    exp.record_adjudication(tmp_path, area="MNIST_Digits", key="sha-1", image_id="img1",
                            verdict="confirm", prior_truth="3")
    q2 = exp.aggregate_readjudication(tmp_path, area="MNIST_Digits")
    assert q2["items"][0]["review"]["resolved"] is True
    assert q2["n_open"] == 0


def test_judge_health_flags_constant_output_judge():
    # qwen-shaped failure (GenAI run 5, 2026-07-10): one judge answers the
    # same class regardless of input; a healthy judge varies and is mostly
    # right. Only the constant judge is flagged degenerate.
    records = []
    for i in range(12):
        truth = "gen_ai" if i % 2 == 0 else "not_gen_ai"
        records.append(_mis_record(f"img_{i}", truth, [
            {"labeler_id": "local/flatliner", "label": "not_gen_ai"},
            {"labeler_id": "openai/healthy", "label": truth if i % 3 else "gen_ai"},
        ]))
    health = {h["model"]: h for h in exp.judge_health(records)}
    flat = health["local/flatliner"]
    assert flat["compliant"] is False
    assert flat["top_label"] == "not_gen_ai"
    assert flat["top_share"] == 1.0
    assert flat["accuracy"] == pytest.approx(0.5)
    assert health["openai/healthy"]["compliant"] is True
    assert exp.noncompliant_judges(exp.judge_health(records)) == frozenset({"local/flatliner"})
    # Below the vote floor nothing is flagged — one batch of two votes is
    # not evidence of non-compliance.
    tiny = exp.judge_health(records[:2])
    assert all(h["compliant"] for h in tiny)


def test_judge_health_flows_into_drafter_packet_and_prompt():
    health = [{"model": "local/flatliner", "n_votes": 20,
               "label_counts": {"not_gen_ai": 20}, "top_label": "not_gen_ai",
               "top_share": 1.0, "accuracy": 0.5, "compliant": False}]
    drafter = exp.build_drafter_messages(
        policy_markdown="# P", base_version="v0.1", area="Generative_AI",
        anchors=[], max_changes=3, k=1, judge_health=health,
    )
    payload = json.loads(drafter[1]["content"])
    assert payload["judge_health"] == health
    bare = exp.build_drafter_messages(
        policy_markdown="# P", base_version="v0.1", area="Generative_AI",
        anchors=[], max_changes=3, k=1,
    )
    assert "judge_health" not in json.loads(bare[1]["content"])
    # The system prompt must tell the drafter a non-compliant judge has no
    # policy-text gradient — do not chase it with clause edits.
    for area in ("MNIST_Digits", "Generative_AI"):
        prompt = exp.drafter_system_prompt(area=area, max_changes=3)
        assert "JUDGE HEALTH" in prompt
        assert "non-compliant" in prompt


def test_drafter_keeps_judge_diagnostics_out_of_policy_files():
    # The only output channel is full policy files. A request for an operator
    # rationale once led the writer to embed model notes in HTML comments.
    for area in ("MNIST_Digits", "Generative_AI"):
        prompt = exp.drafter_system_prompt(area=area, max_changes=1)
        assert "note the non-compliant judge" not in prompt
        assert "Use judge health only to weigh evidence" in prompt
        assert "provider-neutral" in prompt
        for item in ("provider or model names", "vote notes", "sample or run IDs",
                     "experiment statistics", "operator notes", "hidden comments"):
            assert item in prompt
        assert "no duplicate keys" in prompt and "coverage_target" in prompt
        assert "## Decision rule" in prompt and "## Boundary" in prompt


def test_deweight_excludes_noncompliant_from_system_vote_only():
    # 3-judge panel: two compliant judges are right, the flatliner is wrong.
    # Deweighted, the system vote is unanimous-right; undeweighted, the
    # flatliner still can't outvote 2-1 here, so assert on a tie case: with
    # 2 judges split and the flatliner breaking the tie, exclusion flips the
    # system verdict from decided-wrong to right (or tie-excluded).
    truth = {"img_1": "gen_ai"}
    votes = [
        {"image_id": "img_1", "labeler_id": "openai/a", "label": "gen_ai"},
        {"image_id": "img_1", "labeler_id": "google/b", "label": "not_gen_ai"},
        {"image_id": "img_1", "labeler_id": "local/flatliner", "label": "not_gen_ai"},
    ]
    full = exp.panel_metrics(votes, truth, task=GENAI_BINARY)
    assert full[exp.SYSTEM_SCORER]["accuracy"] == 0.0  # 2-1 wrong majority
    # Per-judge rows survive the deweight; the system row loses the vote and
    # the remaining 1-1 tie yields no decided system verdict at all.
    deweighted = exp.panel_metrics(
        votes, truth, task=GENAI_BINARY,
        system_exclude=frozenset({"local/flatliner"}),
    )
    assert "local/flatliner" in deweighted
    assert exp.SYSTEM_SCORER not in deweighted  # tie -> no system verdict
    decisions = exp.system_decisions(
        votes, truth, task=GENAI_BINARY,
        system_exclude=frozenset({"local/flatliner"}),
    )
    assert decisions == {}


def test_strip_noncompliant_votes_recomputes_alignment():
    records = [
        _mis_record("img_1", "gen_ai", [
            {"labeler_id": "openai/a", "label": "gen_ai"},
            {"labeler_id": "local/flatliner", "label": "not_gen_ai"},
        ], mis_type="minority_wrong"),
        _mis_record("img_2", "gen_ai", [
            {"labeler_id": "openai/a", "label": "not_gen_ai"},
            {"labeler_id": "local/flatliner", "label": "not_gen_ai"},
        ], mis_type="consensus_wrong"),
    ]
    stripped = exp.strip_noncompliant_votes(records, frozenset({"local/flatliner"}))
    # img_1: only the flatliner was wrong -> now all remaining votes agree
    # with truth -> reclassified all_agree (leaves the anchor/blame pool).
    assert stripped[0]["misalignment_type"] == "all_agree"
    assert all(v["labeler_id"] != "local/flatliner" for v in stripped[0]["votes"])
    # img_2: a compliant judge is still wrong -> stays misaligned.
    assert stripped[1]["misalignment_type"] == "consensus_wrong"
    # Originals untouched (optimization-time view, never a rewrite).
    assert len(records[0]["votes"]) == 2
    assert records[0]["misalignment_type"] == "minority_wrong"
    # No-op fast path.
    assert exp.strip_noncompliant_votes(records, frozenset()) is records


def test_gate_comparison_honors_system_exclude():
    truth = {"img_1": "gen_ai", "img_2": "not_gen_ai"}
    def _votes(a_labels):
        out = []
        for img, (a, flat) in a_labels.items():
            out.append({"image_id": img, "labeler_id": "openai/a", "label": a})
            out.append({"image_id": img, "labeler_id": "openai/b", "label": a})
            out.append({"image_id": img, "labeler_id": "local/flatliner", "label": flat})
        return out
    before = _votes({"img_1": ("gen_ai", "not_gen_ai"), "img_2": ("not_gen_ai", "not_gen_ai")})
    after = _votes({"img_1": ("gen_ai", "not_gen_ai"), "img_2": ("not_gen_ai", "not_gen_ai")})
    excl = frozenset({"local/flatliner"})
    comparison = exp.gate_comparison(
        before, after, truth, task=GENAI_BINARY, system_exclude=excl
    )
    assert comparison["n_common"] == 2
    assert comparison["value_before"] == comparison["value_after"] == 1.0


# ---------------------------------------------------------------------------
# The 2D gate: recall and FPR (Attila, 2026-12-20)


def _cmp(rb, ra, fb, fa, n=100):
    return {"recall_before": rb, "recall_after": ra, "fpr_before": fb, "fpr_after": fa,
            "rates_basis": "positive class gen_ai", "n_common": n}


def _rule(comparison, **kwargs):
    """The rule with the 5% relative tolerance alone (the first setting,
    04:40 UTC), so these tests keep checking the relative path. The flip
    check is off here; its own tests are below."""
    params = {"rel_tol": 0.05, "recall_tol": 0.0, "fpr_tol": 0.0, "flip_alpha": 1.0}
    params.update(kwargs)
    return exp.recall_fpr_rule(comparison, **params)


def test_default_tolerance_is_a_fixed_amount_per_rate() -> None:
    # Attila 05:56 UTC: "0.03 regression in FPR is ok as long as a gain in recall".
    assert exp.DEFAULT_GATE_FPR_TOL == exp.DEFAULT_GATE_RECALL_TOL == 0.03
    assert exp.DEFAULT_GATE_REL_TOL == 0.0
    assert exp.recall_fpr_rule(_cmp(0.70, 0.75, 0.10, 0.13))["pass"]
    rule = exp.recall_fpr_rule(_cmp(0.70, 0.75, 0.10, 0.14))
    assert not rule["pass"] and rule["fpr_slack"] == pytest.approx(0.03)
    assert exp.recall_fpr_rule(_cmp(0.70, 0.67, 0.10, 0.08))["pass"]
    assert not exp.recall_fpr_rule(_cmp(0.70, 0.66, 0.10, 0.08))["pass"]
    # The same fixed amount from a start at FPR 0.
    assert exp.recall_fpr_rule(_cmp(0.40, 0.56, 0.0, 0.02))["pass"]
    # Separate per rate: a strict FPR with a looser recall.
    rule = exp.recall_fpr_rule(_cmp(0.70, 0.62, 0.10, 0.08), recall_tol=0.10, fpr_tol=0.0)
    assert rule["pass"] and rule["recall_tol"] == 0.10 and rule["fpr_tol"] == 0.0
    assert not exp.recall_fpr_rule(_cmp(0.70, 0.75, 0.10, 0.11), fpr_tol=0.0)["pass"]
    with pytest.raises(ValueError):
        exp.recall_fpr_rule(_cmp(0.7, 0.8, 0.1, 0.1), fpr_tol=-0.01)


def test_recall_fpr_rule_accepts_a_tolerated_trade() -> None:
    # Recall up 0.10, FPR up 0.004: within 5% of 0.10.
    rule = _rule(_cmp(0.70, 0.80, 0.100, 0.104))
    assert rule["pass"] and rule["improved"] and rule["fpr_slack"] == pytest.approx(0.005)
    # The same trade with FPR up 0.02 is past the tolerance.
    rule = _rule(_cmp(0.70, 0.80, 0.10, 0.12))
    assert not rule["pass"] and rule["reason"].startswith("FPR rose")
    # F1 might rise here; the 2D gate still refuses a recall drop past 5%.
    rule = _rule(_cmp(0.80, 0.70, 0.20, 0.05))
    assert not rule["pass"] and rule["reason"].startswith("recall fell")


def test_recall_fpr_rule_needs_an_improvement_and_measurable_rates() -> None:
    assert not _rule(_cmp(0.8, 0.8, 0.1, 0.1))["pass"]
    assert _rule(_cmp(0.8, 0.8, 0.1, 0.1))["reason"] == \
        "neither recall nor FPR improved"
    assert not _rule(_cmp(0.8, None, 0.1, 0.1))["pass"]
    # Zero FPR before: a relative tolerance allows no new false positive...
    assert not _rule(_cmp(0.6, 0.9, 0.0, 0.02))["pass"]
    # ...unless an absolute floor says one image of fifty is fine.
    assert _rule(_cmp(0.6, 0.9, 0.0, 0.02), abs_tol=0.02)["pass"]
    with pytest.raises(ValueError):
        _rule(_cmp(0.6, 0.9, 0.0, 0.0), rel_tol=-0.1)


def test_recall_fpr_rule_stops_drift_against_the_start() -> None:
    step = _cmp(0.80, 0.85, 0.100, 0.104)              # fine on its own
    drifted = _cmp(0.80, 0.85, 0.080, 0.104)           # start FPR 0.08: +0.024 overall
    rule = _rule(step, anchor=drifted)
    assert not rule["pass"] and rule["anchor"]["ok"] is False
    assert rule["reason"].startswith("drifted")
    assert _rule(step, anchor=step)["pass"]
    # A step that fails twice names both checks (the replay of the first
    # grown tree had FPR 0 -> 0.31 both on the step and against the start).
    jump = _cmp(0.24, 0.71, 0.0, 0.31)
    rule = _rule(jump, anchor=jump)
    assert rule["reason"].startswith("FPR rose") and "drifted" in rule["reason"]


def test_recall_fpr_rule_allows_one_dimension_worse_than_the_start() -> None:
    # Attila 2026-12-20: "Hard gate for sure. Only allow regression in one
    # dimension". Per step one rate must improve; against the start, the
    # candidate may not be worse on both, even if each is within tolerance.
    params = {"recall_tol": 0.03, "fpr_tol": 0.03, "rel_tol": 0.0, "flip_alpha": 1.0}
    step = _cmp(0.70, 0.68, 0.10, 0.09)                 # FPR improves, recall -0.02
    both_worse = _cmp(0.70, 0.68, 0.08, 0.09)           # vs start: recall -0.02, FPR +0.01
    rule = exp.recall_fpr_rule(step, anchor=both_worse, **params)
    assert not rule["pass"] and rule["anchor"]["both_worse"] is True
    assert rule["reason"] == "both recall and FPR are worse than at the run's start"
    one_worse = _cmp(0.70, 0.68, 0.09, 0.09)            # vs start: recall -0.02, FPR equal
    rule = exp.recall_fpr_rule(step, anchor=one_worse, **params)
    assert rule["pass"] and rule["anchor"]["both_worse"] is False
    text = exp.gate_rule_text("recall_fpr", rel_tol=0.0, abs_tol=0.0, epsilon=0.0)
    assert "may not both be worse than at the start" in text


def test_gate_comparison_reports_recall_and_fpr_of_the_positive_class() -> None:
    from pipeline.scoring.tasks import GENAI_BINARY

    truth = {"a": "gen_ai", "b": "gen_ai", "c": "not_gen_ai", "d": "not_gen_ai"}

    def votes(labels):
        return [{"image_id": i, "model_id": m, "label": lab}
                for i, lab in labels.items() for m in ("j1", "j2", "j3")]

    before = votes({"a": "gen_ai", "b": "not_gen_ai", "c": "gen_ai", "d": "not_gen_ai"})
    after = votes({"a": "gen_ai", "b": "gen_ai", "c": "not_gen_ai", "d": "not_gen_ai"})
    cmp = exp.gate_comparison(before, after, truth, task=GENAI_BINARY)
    assert cmp["rates_basis"] == "positive class gen_ai"
    assert (cmp["recall_before"], cmp["recall_after"]) == (0.5, 1.0)
    assert (cmp["fpr_before"], cmp["fpr_after"]) == (0.5, 0.0)
    assert (cmp["recall_unit"], cmp["fpr_unit"]) == (0.5, 0.5)
    assert _rule(cmp)["pass"]


def test_learned_from_edit_names_nodes_and_titles() -> None:
    clip = {"files": {"GA.new.md": "---\nid: GA.new\ntitle: Melted jewelry\n---\nbody"},
            "changes": [{"change": "added", "path": "GA.new.md"},
                        {"change": "removed", "path": "GA.old.md"}]}
    rows = exp.learned_from_edit(clip, accepted=True)
    assert rows[0] == {"kind": "node", "change": "added", "node_id": "GA.new",
                       "title": "Melted jewelry", "accepted": True}
    assert rows[1]["node_id"] == "GA.old" and rows[1]["title"] is None


def test_rate_units_are_one_image_of_each_rate() -> None:
    from pipeline.scoring.tasks import GENAI_BINARY

    truths = ["gen_ai"] * 20 + ["not_gen_ai"] * 32
    units = exp.rate_units(truths, GENAI_BINARY)
    assert units["recall"] == pytest.approx(1 / 20) and units["fpr"] == pytest.approx(1 / 32)
    assert exp.rate_units(["gen_ai"] * 3, GENAI_BINARY)["fpr"] is None


def test_min_items_gives_one_image_of_room() -> None:
    # FPR 0 before: 5% relative and abs 0 allow nothing, one image's worth allows 1/32.
    one_more = {**_cmp(0.60, 0.70, 0.0, 1 / 32), "recall_unit": 1 / 20, "fpr_unit": 1 / 32}
    assert not _rule(one_more, min_items=0)["pass"]
    rule = _rule(one_more, min_items=1)
    assert rule["pass"] and rule["fpr_slack"] == pytest.approx(1 / 32, abs=1e-6)
    two_more = {**one_more, "fpr_after": 2 / 32}
    assert not _rule(two_more, min_items=1)["pass"]
    # The anchor gets the same one image, measured on its own items: two
    # one-image steps in a row are stopped by the check against the start.
    start = {**_cmp(0.60, 0.80, 0.0, 2 / 32), "recall_unit": 1 / 20, "fpr_unit": 1 / 32}
    rule = _rule(one_more, min_items=1, anchor=start)
    assert not rule["pass"] and "drifted" in rule["reason"]
    # Without units (an old record) min_items changes nothing.
    assert not _rule(_cmp(0.6, 0.7, 0.0, 0.03), min_items=1)["pass"]
    with pytest.raises(ValueError):
        _rule(one_more, min_items=-1)


def test_gate_comparison_all_items_counts_undecided_as_not_flagged() -> None:
    from pipeline.scoring.tasks import GENAI_BINARY

    truth = {"a": "gen_ai", "b": "gen_ai", "c": "not_gen_ai", "d": "not_gen_ai"}

    def votes(per_judge):
        return [{"image_id": i, "model_id": m, "label": lab}
                for m, labels in per_judge.items() for i, lab in labels.items()]

    # Before: the judges disagree on a and c (undecided), b right, d right.
    before = votes({"j1": {"a": "gen_ai", "b": "gen_ai", "c": "gen_ai", "d": "not_gen_ai"},
                    "j2": {"a": "not_gen_ai", "b": "gen_ai", "c": "not_gen_ai",
                           "d": "not_gen_ai"}})
    # After: they agree on a (flagged) and on c (not flagged).
    after = votes({"j1": {"a": "gen_ai", "b": "gen_ai", "c": "not_gen_ai", "d": "not_gen_ai"},
                   "j2": {"a": "gen_ai", "b": "gen_ai", "c": "not_gen_ai", "d": "not_gen_ai"}})
    common = exp.gate_comparison(before, after, truth, task=GENAI_BINARY)
    assert common["n_common"] == 2 and common["recall_before"] == common["recall_after"] == 1.0
    assert not exp.recall_fpr_rule(common)["pass"]  # the gain on a is invisible
    every = exp.gate_comparison(before, after, truth, task=GENAI_BINARY, basis="all")
    assert every["basis"] == "all" and every["n_common"] == 4
    assert (every["recall_before"], every["recall_after"]) == (0.5, 1.0)
    assert (every["fpr_before"], every["fpr_after"]) == (0.0, 0.0)  # undecided c: no alarm
    assert every["recall_unit"] == 0.5 and every["fpr_unit"] == 0.5
    assert every["flips"]["good"] == 1 and every["flips"]["bad"] == 0
    assert exp.recall_fpr_rule(every, flip_alpha=1.0)["pass"]
    # One good flip is a coin toss (p 0.5): the default flip check refuses it.
    rule = exp.recall_fpr_rule(every)
    assert not rule["pass"] and rule["reason"].startswith("could be chance")
    with pytest.raises(ValueError):
        exp.gate_comparison(before, after, truth, task=GENAI_BINARY, basis="some")


def test_one_image_of_slack_survives_rounded_rates() -> None:
    # 36 negatives: one false alarm is 1/36 = 0.027778 rounded, the unit is not.
    cmp = {**_cmp(0.50, 0.60, 0.0, round(1 / 36, 6)), "recall_unit": 1 / 24,
           "fpr_unit": 1 / 36}
    assert _rule(cmp, min_items=1)["pass"]
    cmp = {**_cmp(round(19 / 24, 6), round(18 / 24, 6), 0.10, 0.05),
           "recall_unit": 1 / 24, "fpr_unit": 1 / 36}
    assert _rule(cmp, min_items=1)["pass"]


# ---------------------------------------------------------------------------
# Paired flip check (2026-12-20): count the gate images an edit changed


def test_sign_test_p_values() -> None:
    assert exp.sign_test_p(0, 0) == 1.0
    assert exp.sign_test_p(3, 0) == pytest.approx(0.125)
    assert exp.sign_test_p(4, 0) == pytest.approx(0.0625)
    assert exp.sign_test_p(5, 1) == pytest.approx(7 / 64)
    assert exp.sign_test_p(6, 1) == pytest.approx(8 / 128)
    assert exp.sign_test_p(0, 3) == 1.0
    assert exp.DEFAULT_GATE_FLIP_ALPHA == 0.10


def _flip_votes(labels):
    return [{"image_id": i, "model_id": "j1", "label": lab} for i, lab in labels.items()]


def test_gate_comparison_counts_flips_by_true_class() -> None:
    from pipeline.scoring.tasks import GENAI_BINARY

    truth = {f"p{i}": "gen_ai" for i in range(6)}
    truth.update({f"n{i}": "not_gen_ai" for i in range(6)})
    before = {i: "not_gen_ai" for i in truth}          # every positive missed
    after = dict(before)
    for i in ("p0", "p1", "p2", "p3", "p4"):
        after[i] = "gen_ai"                              # five misses fixed
    after["n0"] = "gen_ai"                               # one new false alarm
    cmp = exp.gate_comparison(_flip_votes(before), _flip_votes(after), truth,
                              task=GENAI_BINARY, basis="all")
    flips = cmp["flips"]
    assert (flips["good"], flips["bad"]) == (5, 1)
    assert flips["by_truth"] == {"gen_ai": {"good": 5, "bad": 0},
                                 "not_gen_ai": {"good": 0, "bad": 1}}
    assert flips["good_ids"] == ["p0", "p1", "p2", "p3", "p4"] and flips["bad_ids"] == ["n0"]
    assert flips["sign_p"] == pytest.approx(7 / 64, abs=1e-6)
    # Recall +5/6 with FPR +1/6: the rates alone would pass with a big
    # enough FPR tolerance; the flips (5 vs 1, p 0.109) are not past 0.10.
    rule = exp.recall_fpr_rule(cmp, fpr_tol=0.2)
    assert rule["recall_ok"] and rule["fpr_ok"] and rule["improved"]
    assert rule["flip_checked"] and not rule["flip_ok"] and not rule["pass"]
    assert (rule["flips_good"], rule["flips_bad"]) == (5, 1)
    assert "5 image(s) went wrong to right and 1 right to wrong" in rule["reason"]
    assert exp.recall_fpr_rule(cmp, fpr_tol=0.2, flip_alpha=0.15)["pass"]
    assert exp.recall_fpr_rule(cmp, fpr_tol=0.2, flip_alpha=1.0)["flip_checked"] is False


def test_flip_check_passes_four_clean_fixes_and_names_them() -> None:
    from pipeline.scoring.tasks import GENAI_BINARY

    truth = {f"p{i}": "gen_ai" for i in range(10)}
    truth.update({f"n{i}": "not_gen_ai" for i in range(10)})
    before = {i: ("gen_ai" if i in ("p8", "p9") else "not_gen_ai") for i in truth}
    after = dict(before)
    for i in ("p0", "p1", "p2", "p3"):
        after[i] = "gen_ai"
    cmp = exp.gate_comparison(_flip_votes(before), _flip_votes(after), truth,
                              task=GENAI_BINARY, basis="all")
    rule = exp.recall_fpr_rule(cmp)
    assert rule["pass"] and rule["flip_p"] == pytest.approx(0.0625)
    assert "4 image(s) went wrong to right and 0 right to wrong" in rule["reason"]
    # Three are not enough at the default.
    after["p3"] = "not_gen_ai"
    cmp = exp.gate_comparison(_flip_votes(before), _flip_votes(after), truth,
                              task=GENAI_BINARY, basis="all")
    assert not exp.recall_fpr_rule(cmp)["pass"]
    with pytest.raises(ValueError):
        exp.recall_fpr_rule(cmp, flip_alpha=0.0)


def test_flip_check_multiclass_counts_exact_matches() -> None:
    from pipeline.scoring.tasks import MNIST_MULTICLASS as MNIST_TASK

    truth = {"a": "1", "b": "2", "c": "3"}
    before = {"a": "7", "b": "2", "c": "3"}
    after = {"a": "1", "b": "2", "c": "8"}
    cmp = exp.gate_comparison(_flip_votes(before), _flip_votes(after), truth,
                              task=MNIST_TASK, basis="all")
    assert (cmp["flips"]["good"], cmp["flips"]["bad"]) == (1, 1)
    assert cmp["flips"]["sign_p"] == pytest.approx(0.75)


def test_gate_rule_text_names_the_flip_check() -> None:
    text = exp.gate_rule_text("recall_fpr", rel_tol=0, abs_tol=0, epsilon=0)
    assert "sign test p <= 0.1" in text
    off = exp.gate_rule_text("recall_fpr", rel_tol=0, abs_tol=0, epsilon=0, flip_alpha=1.0)
    assert "sign test" not in off


def test_majority_over_readings_smooths_only_the_named_images() -> None:
    def v(image_id, model, label, **extra):
        return {"image_id": image_id, "model_id": model, "label": label, **extra}

    first = [v("a", "j1", "gen_ai", l2_label="x1"), v("a", "j2", "not_gen_ai"),
             v("b", "j1", "gen_ai"), v("c", "j1", "not_gen_ai")]
    again = [[v("a", "j1", "not_gen_ai", l2_label="x2"), v("a", "j2", "not_gen_ai"),
              v("c", "j1", "gen_ai"), v("d", "j1", "gen_ai")],
             [v("a", "j1", "not_gen_ai", l2_label="x3"), v("a", "j2", "gen_ai"),
              v("c", "j1", "abstain"), v("d", "j1", "gen_ai")]]
    out = exp.majority_over_readings(first, again, ["a", "c", "d"])
    by = {(r["image_id"], r["model_id"]): r for r in out}
    # j1 on a: gen_ai once, not_gen_ai twice -> not_gen_ai, from the earliest such reading.
    assert by[("a", "j1")]["label"] == "not_gen_ai" and by[("a", "j1")]["l2_label"] == "x2"
    assert by[("a", "j1")]["n_readings"] == 3
    assert by[("a", "j2")]["label"] == "not_gen_ai"
    assert by[("b", "j1")] == first[2]                      # not named: untouched
    assert by[("c", "j1")]["label"] == "not_gen_ai"         # three-way tie keeps the first
    assert by[("d", "j1")]["label"] == "gen_ai"             # no first reading: majority of repeats
    assert len(out) == 5


def test_flipped_ids_lists_good_then_bad() -> None:
    cmp = {"flips": {"good_ids": ["p1", "p2"], "bad_ids": ["n1"]}}
    assert exp.flipped_ids(cmp) == ["p1", "p2", "n1"]
    assert exp.flipped_ids({}) == []
    assert exp.DEFAULT_GATE_REASK == 2


def test_graph_loop_reask_turns_a_noisy_flip_back() -> None:
    """The graph loop's re-ask helper: a candidate 'fixes' two images on the
    first reading only; the two extra readings outvote it, the flip check then
    sees nothing, and every run and its cost are recorded."""
    from pipeline.scoring.tasks import GENAI_BINARY
    from scripts.run_experiment import reask_flipped_gate

    truth = {"p1": "gen_ai", "p2": "gen_ai", "p3": "gen_ai", "n1": "not_gen_ai"}

    def votes(labels):
        return [{"image_id": i, "model_id": "j1", "label": lab} for i, lab in labels.items()]

    before = votes({"p1": "not_gen_ai", "p2": "not_gen_ai", "p3": "gen_ai", "n1": "not_gen_ai"})
    after = votes({"p1": "gen_ai", "p2": "gen_ai", "p3": "gen_ai", "n1": "not_gen_ai"})
    compare = lambda b, a: exp.gate_comparison(b, a, truth, task=GENAI_BINARY, basis="all")
    first = compare(before, after)
    ids = exp.flipped_ids(first)
    assert ids == ["p1", "p2"]
    calls = []

    def read(side, reading):
        calls.append((side, reading))
        # On a re-read the candidate misses p1 and p2 like the current version.
        return {"run_id": f"{side}-{reading}", "cost_usd": 0.01, "errored_calls": 0,
                "votes": votes({"p1": "not_gen_ai", "p2": "not_gen_ai"})}

    new, vb, va, record = reask_flipped_gate(first, ids, repeats=2, votes_before=before,
                                             votes_after=after, read=read, compare=compare)
    assert calls == [("current", 2), ("candidate", 2), ("current", 3), ("candidate", 3)]
    assert record["first_reading"]["good"] == 2 and record["after_reask"]["good"] == 0
    assert new["recall_after"] == new["recall_before"] == pytest.approx(1 / 3, abs=1e-6)
    assert record["cost_usd"] == pytest.approx(0.04) and len(record["runs"]) == 4
    assert not exp.recall_fpr_rule(new)["pass"]


def _screen_cmp(rb, ra, fb, fa, good, bad):
    return {"recall_before": rb, "recall_after": ra, "fpr_before": fb, "fpr_after": fa,
            "recall_unit": 0.1, "fpr_unit": 0.1, "n_common": 20, "rates_basis": "x",
            "flips": {"good": good, "bad": bad, "sign_p": exp.sign_test_p(good, bad),
                      "good_ids": [f"g{i}" for i in range(good)],
                      "bad_ids": [f"b{i}" for i in range(bad)]}}


def test_screen_draft_rule_needs_more_fixed_than_broken_within_tolerance():
    # One image fixed, nothing broken: passes (no sign test on 20 images).
    ok = exp.screen_draft_rule(_screen_cmp(0.5, 0.6, 0.1, 0.1, 1, 0))
    assert ok["pass"] and ok["flips_good"] == 1 and ok["good_ids"] == ["g0"]
    # Nothing moved.
    none = exp.screen_draft_rule(_screen_cmp(0.5, 0.5, 0.1, 0.1, 0, 0))
    assert not none["pass"]
    assert none["reason"] == "the edit changed no answer on its own training images"
    # As many broken as fixed, rates within one image of slack.
    tie = exp.screen_draft_rule(_screen_cmp(0.5, 0.7, 0.1, 0.2, 2, 2))
    assert not tie["pass"] and tie["reason"].startswith("2 training image(s) went wrong")
    # More fixed than broken, but FPR rose two images' worth.
    fpr = exp.screen_draft_rule(_screen_cmp(0.5, 0.8, 0.1, 0.3, 3, 2))
    assert not fpr["pass"] and fpr["reason"].startswith("FPR rose")
    assert fpr["fpr_ok"] is False and fpr["recall_ok"] is True


def test_drafter_screen_message_is_a_json_packet_with_the_moved_images():
    screen = exp.screen_draft_rule(_screen_cmp(0.5, 0.7, 0.1, 0.2, 2, 2))
    msg = json.loads(exp.drafter_screen_message(screen, k=3, attempt=1, attempts=2))
    assert msg["cycle_k"] == 3 and msg["redraft_attempt"] == 2
    assert msg["screen_result"]["bad_ids"] == ["b0", "b1"]
    assert "replaces your previous edit" in msg["instruction"]


def test_a_failed_rule_is_described_on_images_its_writer_can_look_at():
    screen = {**exp.screen_draft_rule(_screen_cmp(0.5, 0.7, 0.1, 0.2, 2, 2)), "gain": 1, "chance_p": .3}
    message = lambda **more: json.loads(exp.rule_redraft_message(  # noqa: E731
        screen, k=3, attempt=1, attempts=3, seen_ids={"g1", "b0", "elsewhere"}, **more))
    seen = message(every_image_so_far=True, readings=3, broken=[{"image_id": "b0", "sme_truth": "gen_ai"}])
    assert (seen["cycle_k"], seen["redraft_attempt"], seen["redraft_attempts"]) == (3, 2, 3)
    result = seen["screen_result"]
    # The counts are over every image. The names are not.
    assert (result["flips_good"], result["flips_bad"], result["gain"]) == (2, 2, 1)
    assert (result["good_ids"], result["bad_ids"]) == (["g1"], ["b0"])
    assert [row["image_id"] for row in seen["broken_samples"]] == ["b0"]
    for said in ("every training image so far", "asked 3 times", "more than chance explains",
                 "replaces your last one", "Their pictures follow"):
        assert said in seen["instruction"]
    # It adds one rule and never edits another, so it is not asked to change a node.
    assert "node" not in seen["instruction"] and "boundary" not in seen["instruction"]
    one_step = message(every_image_so_far=False)
    assert "this step's training images" in one_step["instruction"]
    assert "asked" not in one_step["instruction"] and "broken_samples" not in one_step


def test_drafter_edit_history_lists_failed_screens_with_training_numbers():
    screen = {"pass": False, "reason": "the edit changed no answer on its own training "
              "images", "recall_before": 0.4, "recall_after": 0.4, "fpr_before": 0.0,
              "fpr_after": 0.0, "flips_good": 0, "flips_bad": 0}
    cycles = [
        {"k": 1, "status": "skipped", "error": "drafter_error: x"},
        {"k": 2, "status": "skipped", "draft_screen": {"passed": False, "screens": [
            {**screen, "learned": [{"kind": "node", "change": "modified", "node_id": "GA.y"}]},
            {**screen, "learned": [{"kind": "node", "change": "added", "node_id": "GA.z",
                                    "title": "Hands", "rule": "Count the fingers."}]}]}},
    ]
    rows = exp.drafter_edit_history(cycles)
    assert [r["nodes"] for r in rows] == [["modified GA.y"], ["added GA.z (Hands)"]]
    assert "rules" not in rows[0] and rows[1]["rules"] == ["Count the fingers."]
    assert {r["outcome"] for r in rows} == {"failed training screen"}
    assert {r["measured_on"] for r in rows} == {"training images"}


def test_drafter_funnel_sorts_cycles_by_where_they_stopped():
    def gate(good, bad, **rule):
        return {"flips": {"good": good, "bad": bad}, "rule": rule}
    cycles = [
        {"k": 0, "status": "baseline"},
        {"k": 1, "status": "skipped", "error": "drafter proposed no effective changes"},
        {"k": 2, "status": "skipped", "draft_screen": {"passed": False, "screens": [{}]}},
        {"k": 3, "status": "skipped", "gate": gate(0, 0, improved=False)},
        {"k": 4, "status": "skipped", "gate": gate(5, 1, recall_ok=True, fpr_ok=False)},
        {"k": 5, "status": "skipped",
         "gate": gate(3, 0, recall_ok=True, fpr_ok=True, flip_ok=False, improved=True)},
        {"k": 6, "status": "skipped",
         "gate": gate(4, 0, recall_ok=True, fpr_ok=True, flip_ok=True,
                      anchor={"ok": False})},
        {"k": 7, "status": "accepted", "gate": gate(6, 0)},
        {"k": 8, "status": "open"},
    ]
    funnel = exp.drafter_funnel(cycles)
    assert [r["stage"] for r in funnel["cycles"]] == [
        "no_edit", "failed_screen", "moved_nothing", "rate_limit", "chance",
        "rate_limit", "kept"]
    assert funnel["n_cycles"] == 7 and funnel["counts"]["rate_limit"] == 2
    assert exp.build_run_summary({"cycles": cycles})["drafter_funnel"] == funnel


def test_policy_dir_changes_lists_added_changed_and_removed_files(tmp_path):
    base, cand = tmp_path / "base", tmp_path / "cand"
    base.mkdir()
    (base / "a.md").write_text("same", encoding="utf-8")
    (base / "b.md").write_text("old", encoding="utf-8")
    (base / "gone.md").write_text("x", encoding="utf-8")
    (base / "edges.json").write_text("[]", encoding="utf-8")
    cand = exp.materialize_candidate(
        base_dir=base, out_dir=cand,
        files={"b.md": "new", "c.md": "added"}, removed=["gone.md"])
    (cand / "edges.json").write_text("[{}]", encoding="utf-8")
    files, removed = exp.policy_dir_changes(base, cand)
    assert files == {"b.md": "new", "c.md": "added"}
    assert removed == ["gone.md"]
    assert exp.policy_dir_changes(base, base) == ({}, [])


def test_stack_context_tells_the_drafter_which_edits_are_waiting():
    assert exp.stack_context([], stack_size=3) is None
    ctx = exp.stack_context(
        [{"k": 1, "changes": [{"change": "modified", "path": "n1.md"}]},
         {"k": 2, "changes": [{"change": "added", "path": "n9.md"}]}], stack_size=3)
    assert ctx["stack_size"] == 3
    assert ctx["edits_waiting"] == [{"cycle_k": 1, "changes": ["modified n1.md"]},
                                    {"cycle_k": 2, "changes": ["added n9.md"]}]
    assert "2 earlier edit(s)" in ctx["note"] and "do not undo" in ctx["note"]


def test_resolve_stack_marks_every_member_and_its_learned_rows():
    cycles = [
        {"k": 1, "status": "stacked", "learned": [{"kind": "node", "accepted": False}]},
        {"k": 2, "status": "skipped"},
        {"k": 3, "status": "accepted", "learned": [{"kind": "node", "accepted": True}]},
    ]
    exp.resolve_stack(cycles, [1, 3], outcome="kept", gated_at=3)
    assert cycles[0]["stack_outcome"] == "kept" and cycles[0]["stack_gated_at"] == 3
    assert cycles[0]["learned"][0]["accepted"] is True
    assert "stack_outcome" not in cycles[1]
    exp.resolve_stack(cycles, [1, 3], outcome="rejected", gated_at=3)
    assert cycles[0]["learned"][0]["accepted"] is False
    assert cycles[2]["learned"][0]["accepted"] is False


def test_funnel_and_edit_history_show_stacked_cycles_and_the_stack_gate():
    screen = {"pass": True, "reason": "2 training image(s) went wrong to right and 0 "
              "right to wrong", "recall_before": 0.4, "recall_after": 0.5,
              "fpr_before": 0.0, "fpr_after": 0.0, "flips_good": 2, "flips_bad": 0}
    cycles = [
        {"k": 0, "status": "baseline"},
        {"k": 1, "status": "stacked", "stack_outcome": "rejected", "stack_gated_at": 2,
         "draft_screen": {"passed": True, "n_drafts": 1, "screens": [screen]},
         "learned": [{"kind": "node", "change": "modified", "node_id": "n1",
                      "title": "Hands", "accepted": False}]},
        {"k": 2, "status": "skipped", "stack_gate": {"cycles": [1, 2], "n_changes": 2},
         "gate": {"flips": {"good": 3, "bad": 2}, "rule": {
             "recall_ok": True, "fpr_ok": True, "flip_ok": False, "improved": True,
             "reason": "flip test"}, "recall_before": 0.4, "recall_after": 0.42,
             "fpr_before": 0.0, "fpr_after": 0.0},
         "learned": [{"kind": "node", "change": "added", "node_id": "n9",
                      "accepted": False}]},
        {"k": 3, "status": "stacked",
         "draft_screen": {"passed": True, "n_drafts": 2, "screens": [screen]},
         "learned": []},
    ]
    funnel = exp.drafter_funnel(cycles)
    assert [r["stage"] for r in funnel["cycles"]] == ["stacked", "chance", "stacked"]
    assert funnel["counts"]["stacked"] == 2
    assert funnel["cycles"][0]["stack_outcome"] == "rejected"
    assert funnel["cycles"][1]["stack_cycles"] == [1, 2]
    rows = exp.drafter_edit_history(cycles)
    assert [r["outcome"] for r in rows] == [
        "stacked; the stack was rejected at cycle 2", "rejected",
        "stacked, waiting for the gate"]
    assert rows[0]["measured_on"] == "training images" and rows[0]["flips_good"] == 2
    assert rows[0]["nodes"] == ["modified n1 (Hands)"]
    assert rows[1]["gated_together_with_cycles"] == [1]
    assert "gated_together_with_cycles" not in rows[2]


def test_next_run_number_passes_runs_and_versions_in_other_checkouts(tmp_path):
    runs, site = tmp_path / "runs", tmp_path / "site"
    for root, rid, number in ((runs, "exp-20261220T000000-aaaaaa", 3),
                              (site, "exp-20260707T000000-bbbbbb", 4)):
        d = exp.experiments_root(root) / rid
        d.mkdir(parents=True)
        (d / "experiment.json").write_text(json.dumps(
            {"experiment_id": rid, "run_number": number, "area": "Generative_AI",
             "cycles": []}), encoding="utf-8")
    for name in ("v0.1", "v5.3", "v2.1", "notes"):
        (site / "policy-graph" / "Generative_AI" / name).mkdir(parents=True)
    assert exp.next_run_number(runs, "Generative_AI") == 4
    assert exp.next_run_number(runs, "Generative_AI", also_count=[site]) == 6
    assert exp.next_run_number(runs, "MNIST_Digits", also_count=[site]) == 1


def test_mnist_drafter_and_gate_text_drop_the_genai_specific_advice():
    mis = [{"image_id": "m1", "sme_truth": "4", "misalignment_type": "consensus_wrong",
            "votes": []}]
    fed = exp.build_drafter_messages(
        policy_markdown="# p", base_version="v0.1", area="MNIST_Digits",
        anchors=mis, max_changes=1, k=1, gate_context={"rule": "Hard rule"})
    system = fed[0]["content"]
    assert system.endswith(exp.MNIST_DRAFTER_FEEDBACK_GUIDANCE)
    for genai_only in ("square-image", "generated images called authentic",
                       "at least three"):
        assert genai_only not in system
    mnist = exp.gate_rule_text("recall_fpr", rel_tol=0, abs_tol=0, epsilon=0,
                               area="MNIST_Digits")
    genai = exp.gate_rule_text("recall_fpr", rel_tol=0, abs_tol=0, epsilon=0)
    assert "trust and safety" in genai and "trust and safety" not in mnist
    assert "ten digits" in mnist
