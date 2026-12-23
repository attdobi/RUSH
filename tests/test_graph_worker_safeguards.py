"""Experiment worker argument checks with no child processes or dataset reads."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import pipeline
from scripts import run_experiment as driver


@pytest.fixture
def worker_args(monkeypatch, tmp_path):
    # Stop after argument validation, before any manifest reads or writes.
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "_version_dir", lambda *_: tmp_path / "absent")
    monkeypatch.setattr(driver, "signal", SimpleNamespace(SIGTERM=15, SIGINT=2, signal=Mock()))
    monkeypatch.setattr(driver, "load_records", lambda *_: pytest.fail("read a manifest"))
    monkeypatch.setattr(driver, "_LABEL_CACHE_ARG", False)
    monkeypatch.setattr(driver, "_BATCH_SIZE_FOR_ARG", "")
    monkeypatch.setattr(driver, "_COMPRESSED_MODELS_ARG", "")
    return ["--models", "judge-a,judge-b", "--policy-version", "v0.1",
            "--manifest", str(tmp_path / "unused")]


@pytest.mark.parametrize("objective", [[], ["--gate-objective", "recall_fpr"]])
def test_recall_fpr_refuses_to_compare_different_samples(worker_args, objective, capsys):
    assert driver.main([*worker_args, *objective, "--test-mode", "resample"]) == 2
    assert "recall_fpr requires --test-mode fixed" in capsys.readouterr().err


@pytest.mark.parametrize("options", [
    [],
    ["--gate-objective", "macro_f1", "--test-mode", "resample"],
])
def test_single_batch_runner_needs_no_override_parser(worker_args, options, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "runner", SimpleNamespace(), raising=False)
    assert driver.main([*worker_args, *options]) == 2
    assert "no such policy version" in capsys.readouterr().err
    assert driver._BATCH_SIZE_FOR_ARG == ""
    assert driver.main([*worker_args, *options, "--batch-size-for", "judge-a=1"]) == 2
    assert "does not support --batch-size-for" in capsys.readouterr().err


def test_per_judge_overrides_still_validated_and_forwarded(worker_args, capsys):
    assert driver.main([*worker_args, "--batch-size-for", "judge-a=1"]) == 2
    assert "no such policy version" in capsys.readouterr().err
    assert driver._BATCH_SIZE_FOR_ARG == "judge-a=1"
    assert driver.main([*worker_args, "--batch-size-for", "judge-a=0"]) == 2
    assert "must be >= 1" in capsys.readouterr().err
    assert driver.main([*worker_args, "--batch-size-for", "unknown=1"]) == 2
    assert "outside --models" in capsys.readouterr().err


@pytest.mark.parametrize("live, recheck, expect_cache", [
    (True, False, True),
    (True, True, False),
    (False, False, False),
])
def test_gate_rechecks_bypass_cache_even_when_enabled(
    monkeypatch, tmp_path, live, recheck, expect_cache,
):
    # Intercept the command before launch. No process or provider is involved.
    capture = Mock(side_effect=RuntimeError("intercepted"))
    monkeypatch.setattr(driver, "subprocess", SimpleNamespace(Popen=capture, PIPE=-1))
    monkeypatch.setattr(driver, "_LABEL_CACHE_ARG", True)
    for candidate in (None, tmp_path / "candidate"):
        with pytest.raises(RuntimeError, match="intercepted"):
            driver._run_child(
                models=["judge-a", "judge-b"], area="MNIST_Digits", sample_ids=["item"],
                manifest=tmp_path / "unused", concurrency=1, batch_size=1, live=live,
                policy_version="v0.1", policy_dir=candidate, policy_label="candidate",
                bypass_label_cache=recheck, label="example",
            )
        argv = capture.call_args.args[0]
        assert ("--label-cache" in argv) is expect_cache
        assert "--allow-holdout" not in argv
