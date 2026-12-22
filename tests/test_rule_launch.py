"""Check web settings through mocked dispatch without launching any process."""
import pytest

from pipeline.web import _safety, run_registry, study
from pipeline.web.study import GEMINI, HAIKU, LUNA
from scripts import run_experiment as worker


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "available", lambda area: True)
    monkeypatch.setattr(_safety, "_dev_golden_pool_n", lambda area: 300)
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda state, argv: state)
    return registry, {"area": "Generative_AI", "live": False, "models": [LUNA, GEMINI, HAIKU]}


@pytest.mark.parametrize("options,single,images,limit", [
    ({}, False, "all", 3),  # legacy clients
    ({"max_changes": 5}, False, "all", 5),
    ({"single_rule": True, "drafter_images": "focused"}, True, "focused", 1),
    ({"single_rule": True, "drafter_images": "scaled", "batch_n": 40}, True, "scaled", 1),
    ({"single_rule": True, "drafter_context": "text_only"}, True, "all", 1),
    ({"single_rule": False, "drafter_images": "focused", "max_changes": 2}, False, "focused", 2),
    ({"single_rule": True, "drafter_images": "all", "area": "MNIST_Digits"}, True, "all", 1),
])
def test_draft_controls_round_trip_to_state_and_worker(launcher, options, single, images, limit):
    registry, payload = launcher
    request = _safety.validate_experiment_payload({**payload, **options})
    state = registry.start_experiment_job(request)
    argv = state["argv"]
    args = worker.parse_args(argv[3:])
    for settings in (request, state["experiment_config"], vars(args)):
        assert settings["single_rule"] is single
        assert settings["drafter_images"] == images
        assert settings["max_changes"] == limit
        assert settings["drafter_context"] == options.get("drafter_context", "text_and_images")
    assert ("--single-rule" in argv) is single
    assert ("--drafter-images" in argv) is (images != "all")
    assert not (args.live or args.allow_spend or args.holdout_final or args.validation_final)


@pytest.mark.parametrize("selection", ["focused", "scaled"])
@pytest.mark.parametrize("invalid", [
    *({"single_rule": value} for value in (None, 1, "true", [])),
    *({"drafter_images": value} for value in (None, 4, "four", True, [], {})),
    *({key: value} for key in ("max_changes", "stack_size") for value in (True, 1.0, 2)),
    {"area": []}, {"area": "unrecognized"}, {"area": None, "demo": {}},
    {"area": "MNIST_Digits"}, {"area": None, "demo": "mnist"},
    {"drafter_context": "text_only"}, {"drafter_model": GEMINI}, {"drafter_model": f" {GEMINI}"},
])
def test_reject_incompatible_settings_before_dispatch(launcher, invalid, selection):
    registry, payload = launcher
    request = _safety.validate_experiment_payload({**payload, "single_rule": True, "drafter_images": selection})
    if "drafter_model" in invalid:
        request.pop("drafter_context")
    for validate in (_safety.validate_experiment_payload, registry.start_experiment_job):
        with pytest.raises(_safety.APIError) as exc:
            validate({**request, **invalid})
        assert exc.value.status == 400


@pytest.mark.parametrize("size", study.SCHEDULES)
def test_preset_fixes_draft_controls_even_with_default_override(launcher, size):
    registry, payload = launcher
    request = _safety.validate_experiment_payload(
        {**payload, "models": list(study.PANEL), "study_batch_n": size})
    state = registry.start_experiment_job(request)
    argv = state["argv"]
    args = worker.parse_args(argv[3:])
    empty = size == study.COLD_BATCH
    assert args.batch_n == size and args.drafter_images == "all" and args.single_rule is empty
    assert ("--single-rule" in argv) is empty and ("--drafter-images" in argv) is empty
    for key, value in (("single_rule", True), ("single_rule", False),
                       ("drafter_images", "focused"), ("drafter_images", "scaled"), ("drafter_images", "all")):
        assert key not in request
        assert state["experiment_config"].get(key) == (getattr(args, key) if empty else None)
        for validate in (_safety.validate_experiment_payload, registry.start_experiment_job):
            with pytest.raises(_safety.APIError) as exc:
                validate({**request, key: value})
            assert exc.value.details == {"field": key}


@pytest.mark.parametrize("key,limit", [("max_anchors", 10), ("max_aligned_anchors", 5)])
def test_genai_limits_are_independent_and_checked_before_dispatch(launcher, key, limit):
    registry, payload = launcher
    request = _safety.validate_experiment_payload({**payload, "max_anchors": 8, "max_aligned_anchors": 2})
    assert (request["max_anchors"], request["max_aligned_anchors"]) == (8, 2)
    with pytest.raises(_safety.APIError):
        _safety.validate_experiment_payload({**payload, key: limit + 1})
    with pytest.raises(_safety.APIError):
        registry.start_experiment_job({**request, key: limit + 1})
    assert _safety.validate_experiment_payload({**payload, "area": "MNIST_Digits", key: 15})[key] == 15
