"""Exercise both development schedules without any image or provider access."""
import hashlib

import pytest

from pipeline.runner import parse_batch_size_for
from pipeline.web import _safety, run_registry, study
from scripts.run_experiment import parse_args


@pytest.fixture
def preset(monkeypatch):
    monkeypatch.setattr(_safety, "_dev_golden_pool_n", lambda area: 300)
    monkeypatch.setattr(study, "available", lambda area: area == "Generative_AI")
    return {"area": "Generative_AI", "study_batch_n": 20, "live": False}


@pytest.mark.parametrize("batch", (20, 40))
def test_preset_plan(preset, batch, monkeypatch, tmp_path):
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda state, argv: state)
    request = _safety.validate_experiment_payload({**preset, "study_batch_n": batch})
    state = registry.start_experiment_job(request)
    args = parse_args(state["argv"][3:])
    assert state["experiment_config"]["study_batch_n"] == batch
    assert args.manifest == study.GENAI_PORTABLE_MANIFEST
    assert args.split_plan == study.PLAN and args.seed == 42
    assert args.batch_n == batch and args.batch_n * args.k_max == 80
    assert args.test_n == 200 and args.test_mode == "fixed"
    assert args.drafter_context == "text_and_images"
    assert args.drafter_model == "openai/gpt-6.3-astra-medium"
    assert args.policy_version == "v0.1" and args.strategy == "majority_first"
    assert args.judge_prompt == state["experiment_config"]["judge_prompt"] == "kg-label-v1"
    assert args.max_anchors == 10 and args.max_aligned_anchors == 5
    assert args.max_changes == args.draft_attempts == 1
    assert request["models"] == state["models"] == args.models.split(",") == [
        "openai/gpt-6-luna-low", "google/gemini-3.1-flash-lite", "anthropic/claude-haiku-5-5-low"
    ]
    assert args.batch_size == 10
    assert parse_batch_size_for(args.batch_size_for) == {}
    assert args.anthropic_prompt_cache == "on"
    assert args.gate_mode == "metric_only" and args.gate_objective == "recall_fpr"
    assert args.gate_fpr_tol == args.gate_recall_tol == 0.03
    assert not any((args.live, args.allow_spend, args.validation_final, args.holdout_final, args.label_cache))


@pytest.mark.parametrize("change", [
    {"area": "MNIST_Digits"}, {"seed": 43}, {"study_batch_n": 20.0}, {"study_batch_n": 10},
    {"judge_prompt": "v0.1"}, {"gate_mode": "off"}, {"test_mode": "resample"}, {"gate_objective": "macro_f1"},
    {"validation_final": True}, {"label_cache": True}, {"models": []}, {"batch_n": 40},
    {"models": [study.LUNA, study.GEMINI]},
    {"gate_fpr_tol": 0.05}, {"policy_version": "v9.2"}, {"holdout_final": "false"},
])
def test_mismatched_controls_fail_closed(preset, change):
    with pytest.raises(_safety.APIError):
        _safety.validate_experiment_payload({**preset, **change})


def test_release_never_falls_back_to_a_different_split(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "PLAN", tmp_path / "missing.json")
    monkeypatch.setattr(study, "GENAI_PORTABLE_MANIFEST", tmp_path / "manifest")
    assert not study.available("Generative_AI")
    study.GENAI_PORTABLE_MANIFEST.write_text("test")
    monkeypatch.setattr(study, "MANIFEST_HASH", hashlib.sha256(b"test").hexdigest())
    plan = {"development_only": True, "fingerprint": study.FINGERPRINT}
    monkeypatch.setattr(study, "load_split_plan", lambda *_: plan)
    assert study.available("Generative_AI")
    assert not study.available("MNIST_Digits")
    plan["development_only"] = False
    assert not study.available("Generative_AI")
    plan.update(development_only=True, fingerprint="other")
    assert not study.available("Generative_AI")
    plan["fingerprint"] = study.FINGERPRINT
    study.GENAI_PORTABLE_MANIFEST.write_text("other")
    assert not study.available("Generative_AI")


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


def test_custom_template_version_is_pinned_for_worker_and_history(preset, monkeypatch, tmp_path):
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda state, argv: state)
    base = dict(area="Generative_AI", models=[study.LUNA, study.GEMINI], live=False)
    for version in ("v0.1", "kg-label-v1"):
        payload = _safety.validate_experiment_payload({**base, "judge_prompt": version})
        result = registry.start_experiment_job(payload)
        assert result["experiment_config"]["judge_prompt"] == version
        assert parse_args(result["argv"][3:]).judge_prompt == version
    for patch in (dict(judge_prompt="invented"), dict(strategy="impurity_focus"),
                  dict(strategy="top_gradient"), dict(area="MNIST_Digits"), dict(label_cache=True),
                  dict(models=[study.LUNA, "local/qwen3.8-27b"])):
        with pytest.raises(_safety.APIError):
            _safety.experiment_launch_settings({**base, "judge_prompt": "kg-label-v1", **patch})
