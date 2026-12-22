"""Exercise fixed development schedules without any image or provider access."""
import hashlib
import json

import pytest

from pipeline.runner import parse_batch_size_for
from pipeline.experiment.split_plan import SCHEMA, plan_fingerprint
from pipeline.web import _safety, run_registry, study
from scripts.run_experiment import parse_args


@pytest.fixture
def preset(monkeypatch):
    monkeypatch.setattr(_safety, "_dev_golden_pool_n", lambda area: 300)
    monkeypatch.setattr(study, "available", lambda area: area == "Generative_AI")
    return {"area": "Generative_AI", "study_batch_n": 20, "live": False}


@pytest.mark.parametrize("batch", (16, 20, 40))
def test_preset_plan(preset, batch, monkeypatch, tmp_path):
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda state, argv: state)
    request = _safety.validate_experiment_payload({**preset, "study_batch_n": batch})
    state = registry.start_experiment_job(request)
    args = parse_args(state["argv"][3:])
    assert state["experiment_config"]["study_batch_n"] == batch
    assert args.manifest == study.GENAI_PORTABLE_MANIFEST
    assert args.split_plan == study.ACTIVE_PLAN and args.seed == 42
    assert args.split_plan.name == "GenAI-strict-80-200.json"
    assert str(study.PLAN) not in state["argv"]
    assert args.batch_n == batch and args.batch_n * args.k_max == 80
    assert args.test_n == 200 and args.test_mode == "fixed"
    assert args.drafter_context == "text_and_images"
    assert args.drafter_model == "openai/gpt-6.3-astra-medium"
    cold = batch == 16
    assert args.policy_version == ("v0.0" if cold else "v0.1")
    assert args.strategy == "majority_first"
    prompt = "kg-brief-v1" if cold else "kg-label-v1"
    assert args.judge_prompt == state["experiment_config"]["judge_prompt"] == prompt
    assert args.max_anchors == 10 and args.max_aligned_anchors == 5
    assert args.max_changes == args.stack_size == 1
    assert args.draft_attempts == (2 if cold else 1)
    if cold:
        assert args.k_max == 5 and state["mode"] == "cold_start"
        assert args.drafter_images == "all" and args.drafter_effort == "medium"
        assert args.single_rule and args.gate_reask_original_groups and args.gate_reask == 2
        assert args.drafter_feedback == args.draft_screen == "on"
        assert args.gate_flip_alpha == 0.10 and args.gate_basis == "all"
        assert args.aligned_mode == "contrast" and args.concurrency == 4
        assert not args.focused_training and not args.contrastive_drafter
        for key in study.worker_options(batch):
            assert state["experiment_config"][key] == getattr(args, key)
            assert state["argv"].count("--" + key.replace("_", "-")) == 1
    assert request["models"] == state["models"] == args.models.split(",") == [
        "openai/gpt-6-luna-low", "google/gemini-3.5-flash-lite", "anthropic/claude-haiku-5-5-low"
    ]
    assert args.batch_size == 10
    assert parse_batch_size_for(args.batch_size_for) == {}
    assert args.anthropic_prompt_cache == "on"
    assert args.gate_mode == "metric_only" and args.gate_objective == "recall_fpr"
    assert args.gate_fpr_tol == args.gate_recall_tol == 0.03
    assert not any((args.live, args.allow_spend, args.validation_final, args.holdout_final, args.label_cache))


@pytest.mark.parametrize("change", [
    {"area": "MNIST_Digits"}, {"seed": 43}, {"study_batch_n": 20.0}, {"study_batch_n": 10},
    {"judge_prompt": "v0.1"}, {"judge_prompt": "kg-brief-v1"},
    {"gate_mode": "off"}, {"test_mode": "resample"}, {"gate_objective": "macro_f1"},
    {"validation_final": True}, {"label_cache": True}, {"models": []}, {"batch_n": 40},
    {"models": [study.LUNA, study.GEMINI]},
    {"models": [study.LUNA, study.GEMINI, study.HAIKU]},
    {"gate_fpr_tol": 0.05}, {"policy_version": "v9.2"}, {"holdout_final": "false"},
])
def test_mismatched_controls_fail_closed(preset, change):
    with pytest.raises(_safety.APIError):
        _safety.validate_experiment_payload({**preset, **change})


def test_study_identities_are_distinct():
    assert study.PLAN.name == "GenAI-development-80-200.json"
    assert study.FINGERPRINT == "a018fbd7046646e8e1d03f32671b15afb44a5acfcbf715c697cf2c1bffcf90a9"
    assert study.ACTIVE_FINGERPRINT == "90e44963b5f71024ed9ab88b3cd5a2fa1223fe8925c582ea50ff7d5968ffb899"


def test_release_never_falls_back_to_a_different_split(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "PLAN", tmp_path / study.PLAN.name)
    monkeypatch.setattr(study, "ACTIVE_PLAN", tmp_path / study.ACTIVE_PLAN.name)
    monkeypatch.setattr(study, "GENAI_PORTABLE_MANIFEST", tmp_path / "manifest")
    study.GENAI_PORTABLE_MANIFEST.write_text("test")
    monkeypatch.setattr(study, "MANIFEST_HASH", hashlib.sha256(b"test").hexdigest())
    monkeypatch.setattr(_safety, "_dev_golden_pool_n", lambda area: 300)
    area = "Generative_AI"
    old = dict(schema=SCHEMA, area=area, seed=42, validation_split="holdout", development_only=True,
               fit_ids=[f"old{i}" for i in range(80)], gate_ids=[f"gate{i}" for i in range(200)],
               validation_ids=["locked"])
    active = dict(old, fit_ids=[f"new{i}" for i in range(80)])
    for plan in (old, active):
        plan["fingerprint"] = plan_fingerprint(plan)
    monkeypatch.setattr(study, "FINGERPRINT", old["fingerprint"])
    monkeypatch.setattr(study, "ACTIVE_FINGERPRINT", active["fingerprint"])
    study.PLAN.write_text(json.dumps(old))
    assert study.archived_available(area)
    assert not study.available(area) and not study.schedules(area)

    study.ACTIVE_PLAN.write_text(json.dumps(active))
    assert study.available(area) and not study.available("MNIST_Digits")
    requests = [_safety.validate_experiment_payload(dict(area=area, study_batch_n=n, live=False))
                for n in study.SCHEDULES]
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda *_: pytest.fail("unexpected launch"))
    for bad in (old, dict(active, development_only=False), dict(active, fit_ids=old["fit_ids"])):
        study.ACTIVE_PLAN.write_text(json.dumps(bad))
        assert study.archived_available(area) and not study.schedules(area)
        for request in requests:
            with pytest.raises(_safety.APIError):
                registry.start_experiment_job(request)

    study.ACTIVE_PLAN.write_text(json.dumps(active))
    study.PLAN.unlink()
    assert study.available(area) and not study.archived_available(area)
    study.GENAI_PORTABLE_MANIFEST.write_text("other")
    assert not study.available(area)


def test_number_reserved_by_a_summary_only_run(preset, tmp_path, monkeypatch):
    from pipeline import experiment, io_paths
    from pipeline.web import handlers_experiment

    archive = tmp_path / "archive"
    record = archive / "data/experiments/exp-20260101T000000-abcdef/experiment.json"
    record.parent.mkdir(parents=True)
    record.write_text('{"area":"Generative_AI","run_number":8,"cycles":[]}')
    monkeypatch.setattr(io_paths, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_registry, "EXPERIMENT_ARCHIVES", (archive,))
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda state, argv: state)
    state = registry.start_experiment_job(_safety.validate_experiment_payload(preset))
    args = parse_args(state["argv"][3:])
    assert args.count_runs_in == [archive]
    _, stats = handlers_experiment.handle_area_stats({"demo": ["genai"]})
    assert stats["next_run_number"] == experiment.next_run_number(tmp_path, "Generative_AI", also_count=args.count_runs_in) == 9
    assert str(archive) not in str(stats)


@pytest.mark.parametrize("gemini", ["google/gemini-3.1-flash-lite", "google/gemini-3.5-flash-lite"])
def test_custom_template_version_is_pinned_for_worker_and_history(preset, monkeypatch, tmp_path, gemini):
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda state, argv: state)
    base = dict(area="Generative_AI", models=[study.LUNA, gemini, study.HAIKU], live=False)
    for version in ("v0.1", "kg-label-v1", "kg-brief-v1"):
        strategy = "top_gradient" if version == "kg-brief-v1" else "majority_first"
        payload = _safety.validate_experiment_payload(
            {**base, "judge_prompt": version, "strategy": strategy})
        result = registry.start_experiment_job(payload)
        assert result["experiment_config"]["judge_prompt"] == version
        args = parse_args(result["argv"][3:])
        assert args.judge_prompt == version and args.strategy == strategy
        assert args.models.split(",") == base["models"]
    for patch in (dict(judge_prompt="invented"), dict(strategy="impurity_focus"),
                  dict(strategy="top_gradient"), dict(area="MNIST_Digits"), dict(label_cache=True),
                  dict(models=[study.LUNA, "local/qwen3.8-27b"])):
        with pytest.raises(_safety.APIError):
            _safety.experiment_launch_settings({**base, "judge_prompt": "kg-label-v1", **patch})
        if patch.get("strategy") != "top_gradient":
            with pytest.raises(_safety.APIError):
                _safety.experiment_launch_settings({**base, "judge_prompt": "kg-brief-v1", **patch})


def test_empty_study_requires_unchanged_seed_at_dispatch(preset, monkeypatch, tmp_path):
    from pipeline.experiment import start_empty

    monkeypatch.setattr(study, "COLD_SEED", tmp_path)
    cold = {**preset, "study_batch_n": 16}
    assert study.schedules("Generative_AI") == (20, 40)
    assert study.schedules("MNIST_Digits") == ()
    with pytest.raises(_safety.APIError):
        _safety.validate_experiment_payload(cold)
    root = tmp_path / "GA.root.md"
    root.write_text(start_empty.ROOT)
    (tmp_path / "edges.json").write_text("[]")
    assert study.schedules("Generative_AI") == (16, 20, 40)
    request = _safety.validate_experiment_payload(cold)
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda *_: pytest.fail("unexpected launch"))
    for path, changed in [(root, start_empty.ROOT + "extra"), (tmp_path / "edges.json", "[1]"),
                          (tmp_path / "GA.seed.md", "unwanted")]:
        path.write_text(changed)
        assert study.schedules("Generative_AI") == (20, 40)
        with pytest.raises(_safety.APIError):
            registry.start_experiment_job(request)
        root.write_text(start_empty.ROOT)
        (tmp_path / "edges.json").write_text("[]")


@pytest.mark.parametrize("change", [
    {"policy_version": "v0.1"}, {"judge_prompt": "kg-label-v1"},
    {"draft_screen": "off"}, {"drafter_effort": "high"}, {"gate_reask": 0},
    {"gate_reask_original_groups": False}, {"drafter_images": "focused"},
    {"draft_attempts": 1}, {"drafter_feedback": "off"}, {"single_rule": False},
    {"holdout_final": True}, {"validation_final": True}, {"stack_size": 2},
    {"split_plan": "other"}, {"focused_training": "other"}, {"contrastive_drafter": True},
])
def test_empty_study_rejects_overrides_and_benchmark(preset, change, monkeypatch, tmp_path):
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda *_: pytest.fail("unexpected launch"))
    request = _safety.validate_experiment_payload({**preset, "study_batch_n": 16})
    for validate in (_safety.validate_experiment_payload, registry.start_experiment_job):
        with pytest.raises(_safety.APIError) as exc:
            validate({**request, **change})
        assert exc.value.details == {"field": next(iter(change))}


def test_custom_job_cannot_inherit_task_only_seed(preset):
    with pytest.raises(_safety.APIError) as exc:
        _safety.validate_experiment_payload(dict(area="Generative_AI", models=list(study.PANEL),
                                                  policy_version="v0.0", live=False))
    assert exc.value.details == {"field": "policy_version"}
