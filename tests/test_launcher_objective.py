"""Exercise the hosted launch contract without starting a worker or reading images."""
from __future__ import annotations

import pytest

from pipeline import manifest
from pipeline.web import _safety, handlers_experiment, run_registry
from pipeline.web.run_registry import RunRegistry
from scripts.run_experiment import parse_args


@pytest.fixture
def payload(monkeypatch):
    monkeypatch.setattr(_safety, "_dev_golden_pool_n", lambda area: 300)
    return {
        "area": "MNIST_Digits",
        "models": ["openai/gpt-6-luna-low", "google/gemini-3.1-flash-lite"],
        "live": False,
    }


@pytest.mark.parametrize("overrides, expected", [
    ({}, ("recall_fpr", .03, .03, "agent", 0)),
    ({"gate_objective": "recall_fpr", "gate_recall_tol": .05, "gate_fpr_tol": .01,
      "gate_mode": "metric_only"}, ("recall_fpr", .05, .01, "metric_only", 0)),
    ({"gate_recall_tol": 0, "gate_fpr_tol": 1, "gate_mode": "agent_only"},
     ("recall_fpr", 0, 1, "agent_only", 0)),
    ({"gate_objective": "macro_f1", "epsilon": .005, "test_mode": "resample"},
     ("macro_f1", .03, .03, "agent", .005)),
])
def test_gate_request_matches_cli_and_saved_job(payload, overrides, expected, tmp_path, monkeypatch):
    registry = RunRegistry(tmp_path)

    def save_only(state, argv):
        assert state["argv"] == argv
        registry._write_state(state)
        return registry._read_state(state["job_id"])

    monkeypatch.setattr(registry, "_spawn_and_monitor", save_only)
    monkeypatch.setattr(run_registry, "EXPERIMENT_DRIVER", "release/run_experiment.py")
    request = _safety.validate_experiment_payload({**payload, **overrides})
    saved = registry.start_experiment_job(request)
    assert saved["argv"][2] == "release/run_experiment.py"
    args = parse_args(saved["argv"][3:])
    fields = ("gate_objective", "gate_recall_tol", "gate_fpr_tol", "gate_mode", "epsilon")
    for record in (request, saved["experiment_config"], vars(args)):
        assert tuple(record[key] for key in fields) == expected
        assert record["test_mode"] == overrides.get("test_mode", "fixed")
        assert record["holdout_final"] is False
        assert record["validation_final"] is False
    assert not args.live and not args.allow_spend and not saved["allow_holdout"]


@pytest.mark.parametrize("bad", ["", "f1", "recall", "cost", False, None, [], {}])
def test_reject_bad_objective(payload, bad):
    with pytest.raises(_safety.APIError) as exc:
        _safety.validate_experiment_payload({**payload, "gate_objective": bad})
    assert exc.value.status == 400
    assert exc.value.details == {"field": "gate_objective"}


@pytest.mark.parametrize("field", ["gate_recall_tol", "gate_fpr_tol"])
@pytest.mark.parametrize("bad", [
    -.01, 1.01, float("inf"), float("-inf"), float("nan"), True, False, "0.03", None, [],
])
def test_reject_bad_tolerance(payload, field, bad):
    with pytest.raises(_safety.APIError) as exc:
        _safety.validate_experiment_payload({**payload, field: bad})
    assert exc.value.status == 400
    assert exc.value.details == {"field": field}


def test_area_stats_advertise_worker_defaults(payload, monkeypatch):
    monkeypatch.setattr(manifest, "load_records", lambda path: [])
    status, stats = handlers_experiment.handle_area_stats({"demo": ["mnist"]})
    assert status == 200
    request = _safety.validate_experiment_payload(payload)
    for field in ("gate_objective", "gate_recall_tol", "gate_fpr_tol"):
        assert stats[f"default_{field}"] == request[field]


@pytest.mark.parametrize("field", ["validation_final", "holdout_final"])
@pytest.mark.parametrize("value", [True, None, 0, 1, "false", "true", [], {}])
def test_development_launcher_refuses_benchmark_flags(payload, field, value):
    with pytest.raises(_safety.APIError) as exc:
        _safety.validate_experiment_payload({**payload, field: value})
    assert exc.value.status == 400
    assert exc.value.details == {"field": field}


@pytest.mark.parametrize("field, value", [
    ("test_mode", "resample"), ("validation_final", True), ("holdout_final", True),
])
def test_reject_unsafe_partitions_before_spawn(payload, field, value, tmp_path, monkeypatch):
    registry = RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda *args: pytest.fail("spawn attempted"))
    request = _safety.validate_experiment_payload({**payload, "holdout_final": False,
                                                   "validation_final": False})
    for validate in (_safety.validate_experiment_payload, registry.start_experiment_job):
        with pytest.raises(_safety.APIError) as exc:
            validate({**request, field: value})
        assert exc.value.status == 400
        assert exc.value.details == {"field": field}
