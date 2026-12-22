"""Exercise mixed rechecks without launching a worker or using a provider."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pipeline import experiment as exp
from pipeline import runner
from pipeline.manifest import SampleRecord, select_samples
from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.web import _safety, run_registry, study
from pipeline.web.study import GEMINI, HAIKU, LUNA
from scripts import run_experiment as driver


def _records(n):
    return [SampleRecord(sample_id=f"case_{i:03d}", split="dev_golden", repo_rel_path="",
                         dataset="test", sme_label_raw="", sme_label="gen_ai", sha256="",
                         sampling_version="test") for i in range(n)]


def _dispatch(records, ids):
    """Use the real worker to verify the alias position and peers for each judge."""
    return runner._build_work_batches(
        select_samples(records, sample_ids=ids),
        runner._coerce_models([GEMINI, HAIKU, LUNA]),
        batch_size=10, batch_order="mixed",
    )


@pytest.mark.parametrize("n", [2, 10, 11, 21, 45, 200])
def test_rechecking_original_groups_preserves_order_peers_and_tails(n):
    records = _records(n)
    gate = [r.sample_id for r in records]
    # Non-gate items in the same manifest must never become peers.
    records += [replace(records[0], sample_id="other", split="validation"),
                replace(records[0], sample_id="training")]
    first = _dispatch(records, gate)
    for flips in ([], [gate[0]], gate[::11], gate[::-1]):
        groups = driver.original_gate_groups(records[::-1], gate[::-1], flips)
        selected = [i for group in groups for i in group]
        assert set(flips) <= set(selected) <= set(gate)
        assert len(selected) == len(set(selected))
        assert _dispatch(records, selected) == [
            group for group in first if any(rec.sample_id in flips for rec, _ in group)
        ]
    if n == 21:
        assert list(map(len, groups)) == [10, 9, 2]
        for subset in ([groups[1]], groups[1:], [groups[0], groups[2]]):
            assert driver.original_gate_groups(records, gate, [g[0] for g in subset]) == subset


def test_recheck_rejects_bad_membership_and_protected_data():
    one, two = _records(2)
    a, b = one.sample_id, two.sample_id
    for records, gate, flips in (
        ([one, two], [a], [b]), ([one, two], [a, a], [a]),
        ([one, two], [a, b], [a, a]), ([one], [a, b], [a]),
        ([one, one], [a, b], [a]), ([one, replace(two, split="holdout")], [a, b], [a]),
        ([one, replace(two, split="validation")], [a, b], [a]),
    ):
        with pytest.raises(ValueError):
            driver.original_gate_groups(records, gate, flips)


def test_recheck_counts_extra_votes_but_only_rescores_flips():
    records = _records(30)
    gate = [r.sample_id for r in records]
    all_groups = driver.original_gate_groups(records, gate, gate)
    flips = [*all_groups[0][:2], all_groups[2][-1]]
    peers = driver.original_gate_groups(records, gate, flips)
    assert peers == [all_groups[0], all_groups[2]]
    context = [i for group in peers for i in group]
    counts = driver._original_group_counts(peers, flips=len(flips), judges=3, repeats=2)
    assert counts == {
        "grouping": "original_mixed", "original_group_sizes": [10, 10], "scored_images": 3,
        "images_per_pass": 20, "context_images_per_pass": 17,
        "extra_scheduled_judgments": 17 * 3 * 4, "extra_scheduled_requests": 1 * 3 * 4,
    }
    truth = {i: "gen_ai" for i in gate}

    def votes(ids, missed):
        return [dict(image_id=i, model_id=m, label="not_gen_ai" if i in missed else "gen_ai")
                for i in ids for m in [GEMINI, HAIKU, LUNA]]

    def compare(a, b):
        return exp.gate_comparison(a, b, truth, task=GENAI_BINARY, basis="all")

    def read(side, reading):
        # All context votes change under the new policy on both repeat passes.
        missed = context if side == "candidate" else flips
        return dict(run_id=f"{side}-{reading}", cost_usd=.025, votes=votes(context, missed))

    before, after = votes(gate, flips), votes(gate, [])
    initial = compare(before, after)
    assert set(exp.flipped_ids(initial)) == set(flips)
    result, current, edited, record = driver.reask_flipped_gate(
        initial, flips, repeats=2, votes_before=before, votes_after=after, read=read, compare=compare)
    assert result["flips"]["good"] == result["flips"]["bad"] == 0
    assert result["recall_before"] == result["recall_after"] == .9
    assert all(r.get("n_readings", 1) == (3 if r["image_id"] in flips else 1)
               for r in current + edited)
    assert record["ids"] == flips and record["cost_usd"] == pytest.approx(.10)
    assert [(r["side"], r["reading"]) for r in record["runs"]] == [
        ("current", 2), ("candidate", 2), ("current", 3), ("candidate", 3)]


@pytest.mark.parametrize("extra", [
    ["--batch-size", "20"], ["--batch-size-for", GEMINI + "=5"],
    ["--gate-reask", "0"], ["--gate-objective", "macro_f1"],
    ["--models", f"{LUNA},local/qwen3.8-27b"], ["--models", f"{LUNA},{LUNA}"],
    ["--models", f"{LUNA},unknown"],
])
def test_unsupported_modes_stop_before_reading_data(monkeypatch, extra, capsys):
    args = ["--policy-version", "v0.1", "--models", f"{GEMINI},{LUNA},{HAIKU}"]
    assert not driver.parse_args(args).gate_reask_original_groups
    monkeypatch.setattr(driver, "signal", SimpleNamespace(SIGTERM=15, SIGINT=2, signal=Mock()))
    monkeypatch.setattr(driver, "_COMPRESSED_MODELS_ARG", "")
    monkeypatch.setattr(driver, "_version_dir", lambda *_: pytest.fail("read a policy"))
    assert driver.main([*args, "--gate-reask-original-groups", *extra]) == 2
    assert "--gate-reask-original-groups requires" in capsys.readouterr().err


def test_supported_panel_reaches_worker_validation(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(driver, "signal", SimpleNamespace(SIGTERM=15, SIGINT=2, signal=Mock()))
    monkeypatch.setattr(driver, "_version_dir", lambda *_: tmp_path / "no-policy")
    for key in ("_COMPRESSED_MODELS_ARG", "_BATCH_SIZE_FOR_ARG",
                "_ANTHROPIC_PROMPT_CACHE", "_LABEL_CACHE_ARG"):
        monkeypatch.setattr(driver, key, getattr(driver, key))
    args = ["--models", f"{GEMINI},{LUNA},{HAIKU}", "--gate-reask-original-groups"]
    assert driver.main(args) == 2
    assert "no such policy version" in capsys.readouterr().err


def test_worker_argv_pins_mixed_order_and_bypasses_vote_cache(monkeypatch, tmp_path):
    capture = Mock(side_effect=RuntimeError("intercepted before dispatch"))
    monkeypatch.setattr(driver, "subprocess", SimpleNamespace(Popen=capture, PIPE=-1))
    monkeypatch.setattr(driver, "_LABEL_CACHE_ARG", True)
    with pytest.raises(RuntimeError, match="intercepted before dispatch"):
        driver._run_child(
            models=[LUNA, GEMINI, HAIKU], area="Generative_AI",
            sample_ids=[r.sample_id for r in _records(10)], manifest=tmp_path / "unused",
            concurrency=4, batch_size=10, batch_order="mixed", live=True,
            policy_version="v0.1", bypass_label_cache=True, label="recheck")
    argv = capture.call_args.args[0]
    assert argv[argv.index("--batch-order") + 1] == "mixed"
    assert argv[argv.index("--batch-size") + 1] == "10"
    assert "--allow-holdout" not in argv and "--label-cache" not in argv


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "available", lambda area: True)
    monkeypatch.setattr(_safety, "_dev_golden_pool_n", lambda area: 300)
    registry = run_registry.RunRegistry(tmp_path)
    monkeypatch.setattr(registry, "_spawn_and_monitor", lambda state, argv: state)
    return registry, {
        "area": "Generative_AI", "live": False, "models": [LUNA, GEMINI, HAIKU],
    }


@pytest.mark.parametrize("options,enabled", [
    ({}, False),
    ({"gate_reask_original_groups": False, "images_per_call": {"google": 20}}, False),
    ({"gate_reask_original_groups": True}, True),
    ({"gate_reask_original_groups": True, "models": [GEMINI, HAIKU],
      "images_per_call": {"google": 10, "openai": 20}}, True),
])
def test_launch_original_groups_is_opt_in_and_recorded(launcher, options, enabled):
    registry, payload = launcher
    request = _safety.validate_experiment_payload({**payload, "policy_version": "v0.1", **options})
    state = registry.start_experiment_job(request)
    assert request["gate_reask_original_groups"] is enabled
    assert state["experiment_config"]["gate_reask_original_groups"] is enabled
    args = driver.parse_args(state["argv"][3:])
    assert args.gate_reask_original_groups is enabled
    assert args.gate_reask == exp.DEFAULT_GATE_REASK > 0
    assert "--allow-spend" not in state["argv"]


@pytest.mark.parametrize("invalid", [
    *({"gate_reask_original_groups": value} for value in (None, 1, "true", [])),
    {"gate_objective": "macro_f1"},
    {"test_mode": "resample"},
    {"models": [GEMINI, "local/qwen3.8-27b"]},
    {"models": [LUNA, GEMINI, GEMINI]},
    {"models": [LUNA, "google/unknown"]},
    *({"images_per_call": {provider: 20}} for provider in ("openai", "google", "anthropic")),
])
def test_launch_original_groups_rejects_incompatible_jobs_at_both_boundaries(launcher, invalid):
    registry, payload = launcher
    request = _safety.validate_experiment_payload({**payload, "gate_reask_original_groups": True})
    for validate in (_safety.validate_experiment_payload, registry.start_experiment_job):
        with pytest.raises(_safety.APIError) as exc:
            validate({**request, **invalid})
        assert exc.value.status == 400


@pytest.mark.parametrize("size", study.SCHEDULES)
def test_fixed_study_keeps_original_recheck_protocol(launcher, size):
    registry, payload = launcher
    request = _safety.validate_experiment_payload(
        {**payload, "models": list(study.PANEL), "study_batch_n": size})
    assert "gate_reask_original_groups" not in request
    argv = registry.start_experiment_job(request)["argv"]
    assert "--gate-reask-original-groups" in argv
    for validate in (_safety.validate_experiment_payload, registry.start_experiment_job):
        with pytest.raises(_safety.APIError) as exc:
            validate({**request, "gate_reask_original_groups": True})
        assert exc.value.details == {"field": "gate_reask_original_groups"}
