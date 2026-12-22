"""Exercise custom KG judge grouping without any live requests or dataset access."""
from types import SimpleNamespace

import pytest

from pipeline.providers.registry import MODEL_REGISTRY
from pipeline.runner import _build_work_batches, parse_batch_size_for
from pipeline.web import _safety, run_registry, study


LOCAL = "local/qwen3.8-27b"
SECOND_OPENAI = "openai/gpt-5.5-low"


@pytest.fixture
def custom(tmp_path, monkeypatch):
    monkeypatch.setattr(_safety, "_dev_golden_pool_n", lambda area: 300)
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda state, argv: state)
    return registry, {
        "area": "Generative_AI",
        "models": [study.LUNA, study.GEMINI, study.HAIKU],
        "batch_n": 40, "live": False,
    }


def test_default_grouping_and_cache(custom):
    registry, payload = custom
    request = _safety.validate_experiment_payload(payload)
    state = registry.start_experiment_job(request)
    for record in (request, state["experiment_config"]):
        assert record["images_per_call"] == {"openai": 10, "google": 10, "anthropic": 10}
        assert record["anthropic_prompt_cache"] is True
        assert record["batch_n"] == 40
    argv = state["argv"]
    assert argv[argv.index("--batch-size") + 1] == "10"
    assert "--batch-size-for" not in argv
    assert argv[argv.index("--anthropic-prompt-cache") + 1] == "on"
    assert "--label-cache" not in argv
    assert "--allow-spend" not in argv


def test_provider_widths_reach_selected_judges_and_leave_local_alone(custom):
    registry, payload = custom
    models = [*payload["models"], SECOND_OPENAI, LOCAL]
    request = _safety.validate_experiment_payload({
        **payload, "models": models, "images_per_call": {"openai": 2, "anthropic": 20},
        "anthropic_prompt_cache": False, "label_cache": True,
    })
    state = registry.start_experiment_job(request)
    config = state["experiment_config"]
    assert config["images_per_call"] == {"openai": 2, "google": 10, "anthropic": 20}
    assert config["anthropic_prompt_cache"] is False
    argv = state["argv"]
    assert argv[argv.index("--anthropic-prompt-cache") + 1] == "off"
    assert "--label-cache" in argv
    overrides = parse_batch_size_for(argv[argv.index("--batch-size-for") + 1])
    assert overrides == {study.LUNA: 2, SECOND_OPENAI: 2, study.HAIKU: 20}
    batches = _build_work_batches(
        [SimpleNamespace(sample_id=str(i)) for i in range(20)],
        [MODEL_REGISTRY[m] for m in models],
        batch_size=int(argv[argv.index("--batch-size") + 1]), batch_size_overrides=overrides)
    widths = {m: [len(b) for b in batches if b[0][1].model_id == m] for m in models}
    assert widths == {
        study.LUNA: [2] * 10, SECOND_OPENAI: [2] * 10, study.GEMINI: [10, 10],
        study.HAIKU: [20], LOCAL: [1] * 20,
    }


def test_exclude_unselected_provider_from_cli_overrides(custom):
    registry, payload = custom
    request = _safety.validate_experiment_payload({
        **payload, "models": [study.GEMINI, study.LUNA],
        "images_per_call": {"google": 8, "anthropic": 12},
    })
    argv = registry.start_experiment_job(request)["argv"]
    assert argv[argv.index("--batch-size-for") + 1] == f"{study.GEMINI}=8"


@pytest.mark.parametrize("field,bad", [
    *(("images_per_call", value) for value in [
        None, 3, "10", [], {"local": 10}, {"gemini": 10}, {study.LUNA: 10},
        {"openai": 1}, {"google": 21}, {"google": 3.0}, {"anthropic": "4"},
        {"openai": True}, {"anthropic": None}, {"openai": 10, "unknown": 9},
    ]),
    *(("anthropic_prompt_cache", value) for value in [None, 0, 1, "on", "false", [], {}]),
])
def test_invalid_grouping_rejected_at_both_boundaries(custom, field, bad):
    registry, payload = custom
    request = _safety.validate_experiment_payload(payload)
    for validate in (_safety.validate_experiment_payload, registry.start_experiment_job):
        with pytest.raises(_safety.APIError) as err:
            validate({**request, field: bad})
        assert err.value.status == 400
        assert err.value.details == {"field": field}


@pytest.mark.parametrize("field,override", [
    ("images_per_call", {"anthropic": 8}), ("anthropic_prompt_cache", False),
])
def test_custom_fields_cannot_override_study(custom, field, override, monkeypatch):
    registry, _ = custom
    monkeypatch.setattr(study, "available", lambda area: True)
    request = _safety.validate_experiment_payload({
        "area": "Generative_AI", "study_batch_n": 40, "live": False,
    })
    for validate in (_safety.validate_experiment_payload, registry.start_experiment_job):
        with pytest.raises(_safety.APIError) as err:
            validate({**request, field: override})
        assert err.value.status == 400
        assert err.value.details == {"field": field}


@pytest.mark.parametrize("total,cap,sizes", [
    (200, 10, [10] * 20), (500, 20, [20] * 25), (1000, 20, [20] * 50),
    (21, 10, [10, 9, 2]), (1, 10, [1]), (3, 2, [2, 1]), (2, 1, [1, 1]), (0, 10, []),
])
def test_chunks_preserve_sample_order_and_avoid_unnecessary_singletons(total, cap, sizes):
    from pipeline.runner import _chunked
    items = list(range(total))
    chunks = _chunked(items, cap)
    assert list(map(len, chunks)) == sizes
    assert [item for chunk in chunks for item in chunk] == items


def test_read_aggregate_per_pass_only_and_recover_partial_cost(monkeypatch, tmp_path):
    import json
    from scripts import run_experiment as driver

    monkeypatch.setattr(driver, "_run_dir", lambda _: tmp_path)
    (tmp_path / "costs.jsonl").write_text('{"cost_usd":0.34}\n{"cost_usd":0.11}\n{')
    assert driver._run_cost("partial") == 0.45
    assert driver._request_record("partial", "baseline") is None
    costs = {"total_cost_usd": 0.6, "per_model": {"judge": {
        "physical_requests": 2, "request_size_histogram": {"10": 2},
        "total_cached_input_tokens": 321, "total_cache_write_tokens": 42,
        "total_cost_usd": 0.6, "raw": "do not share",
    }}}
    (tmp_path / "run_manifest.json").write_text(json.dumps({"cost": costs, "finished_at": "done"}))
    assert driver._run_cost("done") == 0.6
    record = driver._request_record("done", "baseline")
    assert record["models"]["judge"]["request_size_histogram"] == {"10": 2}
    assert record["models"]["judge"]["total_cached_input_tokens"] == 321
    assert "raw" not in record["models"]["judge"]
