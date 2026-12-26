from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pipeline.web._safety import APIError
from pipeline.web import run_registry as run_registry_mod
from pipeline.web.run_registry import RunRegistry, _manifest_is_completed, _per_model_rollup


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_run(runs_root: Path, run_id: str, *, started_at: str) -> None:
    run_dir = runs_root / run_id
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "started_at": started_at,
            "finished_at": "2026-05-10T23:01:00Z",
            "split": "dev_golden",
            "policy_graph_version": "v0.1",
            "models": [{"model_id": "openai/gpt-5.5"}],
            "totals": {"expected_calls": 1, "completed_calls": 1, "errored_calls": 0},
        },
    )


def test_list_runs_ignores_internal_dirs(tmp_path: Path) -> None:
    runs_root = tmp_path / "data" / "runs"
    _make_run(runs_root, "20260510T230000-aaaaaaaa", started_at="2026-05-10T23:00:00Z")
    _make_run(runs_root, "20260510T231000-bbbbbbbb", started_at="2026-05-10T23:10:00Z")
    _write_json(runs_root / "_jobs" / "run_manifest.json", {"run_id": "bad"})
    _write_json(runs_root / "_junk" / "run_manifest.json", {"run_id": "bad"})
    (runs_root / "20260510T231000-bbbbbbbb" / "scoring").mkdir(parents=True)
    (runs_root / "20260510T231000-bbbbbbbb" / "scoring" / "decision_quality.json").write_text("{}")

    registry = RunRegistry(tmp_path)
    runs = registry.list_runs()

    assert [r["run_id"] for r in runs] == [
        "20260510T231000-bbbbbbbb",
        "20260510T230000-aaaaaaaa",
    ]
    assert runs[0]["scoring_done"] is True
    assert all(not r["run_id"].startswith("_") for r in runs)


def test_visitors_who_come_at_once_have_each_manifest_read_once(monkeypatch, tmp_path: Path) -> None:
    for n in range(3):
        _make_run(tmp_path / "data/runs", f"20260510T23000{n}-aaaaaaaa", started_at=f"2026-05-10T23:00:0{n}Z")
    read, read_json = [], run_registry_mod._read_json

    def slowly(path: Path) -> dict:
        read.append(path)
        time.sleep(0.03)
        return read_json(path)

    monkeypatch.setattr(run_registry_mod, "_read_json", slowly)
    registry = RunRegistry(tmp_path)
    with ThreadPoolExecutor(6) as visitors:
        lists = list(visitors.map(lambda _: registry.list_runs(), range(6)))
    assert len(read) == 3 and all(one == lists[0] and len(one) == 3 for one in lists)


def test_status_includes_running_cost_estimate(tmp_path: Path) -> None:
    runs_root = tmp_path / "data" / "runs"
    run_id = "20260510T230000-aaaaaaaa"
    _make_run(runs_root, run_id, started_at="2026-05-10T23:00:00Z")
    run_dir = runs_root / run_id
    (run_dir / "label_votes.jsonl").write_text(
        '{"cost_usd": 0.10}\n{"cost_usd": null}\n{"cost_usd": 0.25}\n',
        encoding="utf-8",
    )

    status = RunRegistry(tmp_path).status(run_id)

    assert status["completed_calls"] == 3
    assert status["running_cost_usd_estimate"] == 0.35


def test_aborted_manifest_is_not_completed() -> None:
    assert (
        _manifest_is_completed(
            {
                "status": "aborted",
                "finished_at": "2026-05-10T23:01:00Z",
                "totals": {
                    "expected_calls": 1,
                    "completed_calls": 1,
                    "errored_calls": 0,
                },
            }
        )
        is False
    )


def test_status_includes_per_model_speed_rollup(tmp_path: Path) -> None:
    runs_root = tmp_path / "data" / "runs"
    run_id = "20260510T230000-dddddddd"
    run_dir = runs_root / run_id
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "started_at": "2026-05-10T23:00:00Z",
            "finished_at": "2026-05-10T23:02:00Z",
            "split": "dev_golden",
            "policy_graph_version": "v0.1",
            "models": [{"model_id": "openai/gpt-5.5"}, {"model_id": "local/qwen3.6-27b"}],
            "totals": {"expected_calls": 4, "completed_calls": 3, "errored_calls": 0},
        },
    )
    (run_dir / "label_votes.jsonl").write_text(
        '{"model_id": "openai/gpt-5.5", "latency_ms": 1000}\n'
        '{"model_id": "openai/gpt-5.5", "latency_ms": 3000}\n'
        '{"model_id": "local/qwen3.6-27b", "latency_ms": 60000}\n',
        encoding="utf-8",
    )

    status = RunRegistry(tmp_path).status(run_id)

    assert status["elapsed_seconds"] == 120.0
    per_model = {r["model_id"]: r for r in status["per_model"]}
    assert set(per_model) == {"openai/gpt-5.5", "local/qwen3.6-27b"}
    gpt = per_model["openai/gpt-5.5"]
    assert gpt["calls_done"] == 2
    assert gpt["calls_total"] == 2
    assert gpt["avg_latency_ms"] == 2000.0
    assert gpt["done"] is True
    qwen = per_model["local/qwen3.6-27b"]
    assert qwen["calls_done"] == 1
    assert qwen["calls_total"] == 2
    assert qwen["avg_latency_ms"] == 60000.0
    assert qwen["done"] is False
    # Slowest/incomplete first: qwen (still running) ahead of finished gpt.
    assert status["per_model"][0]["model_id"] == "local/qwen3.6-27b"


def test_status_surfaces_model_speed_summary_for_render(tmp_path: Path) -> None:
    # FIX 2 render-input contract: X3's per-model speed table reads
    # status.model_speed_summary (avg_s_per_call / tokens_per_sec / totals).
    # Guard that a persisted summary is surfaced non-null on status.
    runs_root = tmp_path / "data" / "runs"
    run_id = "20260510T234500-eeeeeeee"
    run_dir = runs_root / run_id
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "started_at": "2026-05-10T23:45:00Z",
            "finished_at": "2026-05-10T23:45:10Z",
            "split": "dev_golden",
            "policy_graph_version": "MNIST_Digits.v1",
            "models": [{"model_id": "local/gemma-4-26b-a4b-qat"}],
            "totals": {"expected_calls": 1, "completed_calls": 1, "errored_calls": 0},
        },
    )
    _write_json(
        run_dir / "model_speed_summary.json",
        {
            "run_id": run_id,
            "generated_at": "2026-05-10T23:45:10Z",
            "models": [
                {
                    "model": "local/gemma-4-26b-a4b-qat",
                    "n_calls": 1,
                    "avg_s_per_call": 1.9,
                    "tokens_per_sec": 80.0,
                    "total_output_tokens": 152,
                    "total_input_tokens": 20,
                    "total_cost": 0.0,
                    "total_cost_usd": 0.0,
                }
            ],
        },
    )

    status = RunRegistry(tmp_path).status(run_id)

    summary = status["model_speed_summary"]
    assert summary is not None
    assert summary["models"][0]["avg_s_per_call"] == 1.9
    assert summary["models"][0]["tokens_per_sec"] == 80.0
    row = status["per_model"][0]
    assert row["tokens_per_sec"] == 80.0
    assert row["total_input_tokens"] == 20
    assert row["total_output_tokens"] == 152
    assert row["total_cost_usd"] == 0.0


def test_status_computes_live_model_speed_from_partial_llm_outputs(tmp_path: Path) -> None:
    # LIVE speed: while a run is in progress there is no finalized
    # model_speed_summary.json yet, but per-call rows are already streaming into
    # llm_outputs.jsonl. status() must compute tokens_per_sec + images_per_min
    # per model from that partial data (not None) for models with >=1 call.
    runs_root = tmp_path / "data" / "runs"
    run_id = "20260510T235500-ffffffff"
    run_dir = runs_root / run_id
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "started_at": "2026-05-10T23:55:00Z",
            # No finished_at / no model_speed_summary.json => run in progress.
            "split": "dev_golden",
            "policy_graph_version": "MNIST_Digits.v1",
            "models": [{"model_id": "openai/gpt-5.5"}],
            "totals": {"expected_calls": 4, "completed_calls": 2, "errored_calls": 0},
        },
    )
    # Two completed calls for gpt-5.5: latencies 1000ms + 3000ms => avg 2.0s;
    # output tokens 10 + 30 = 40 over 4.0s => 10 tok/s; 60/2.0 => 30 img/min.
    with (run_dir / "llm_outputs.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "image_id": "a", "model_id": "openai/gpt-5.5",
            "recorded_at": "2026-05-10T23:55:01Z",
            "output": {"input_tokens": 100, "output_tokens": 10, "latency_ms": 1000, "cost_usd": 0.25},
        }) + "\n")
        fh.write(json.dumps({
            "image_id": "b", "model_id": "openai/gpt-5.5",
            "recorded_at": "2026-05-10T23:55:03Z",
            "output": {"input_tokens": 200, "output_tokens": 30, "latency_ms": 3000, "cost_usd": 0.75},
        }) + "\n")
        # Tolerate a partial/half-written trailing line mid-flush.
        fh.write('{"image_id": "c", "model_id": "openai/gpt-5.5", "output"')

    status = RunRegistry(tmp_path).status(run_id)

    summary = status["model_speed_summary"]
    assert summary is not None
    assert summary.get("live") is True
    model = summary["models"][0]
    assert model["model"] == "openai/gpt-5.5"
    assert model["n_calls"] == 2
    assert model["avg_s_per_call"] == 2.0
    assert model["first_started_at"] == "2026-05-10T23:55:00Z"
    assert model["last_finished_at"] == "2026-05-10T23:55:03Z"
    assert model["active_elapsed_s"] == 3.0
    assert model["tokens_per_sec"] == 40.0 / 3.0
    assert model["images_per_min"] == 40.0
    assert model["total_input_tokens"] == 300
    assert model["total_output_tokens"] == 40
    assert model["total_cost"] == 1.0
    per_model = status["per_model"][0]
    assert per_model["images_per_min"] == 40.0
    assert per_model["throughput_imgs_per_min"] == 40.0
    assert per_model["tokens_per_sec"] == 40.0 / 3.0
    assert per_model["total_input_tokens"] == 300
    assert per_model["total_output_tokens"] == 40
    assert per_model["total_cost_usd"] == 1.0


def test_finished_model_images_per_min_freezes_as_run_elapsed_grows(tmp_path: Path) -> None:
    votes = tmp_path / "label_votes.jsonl"
    with votes.open("w", encoding="utf-8") as fh:
        for _ in range(3):
            fh.write(json.dumps({"model_id": "local/gemma", "latency_ms": 1000}) + "\n")
        fh.write(json.dumps({"model_id": "local/qwen", "latency_ms": 2000}) + "\n")

    model_summary_rows = [
        {
            "model": "local/gemma",
            "model_id": "local/gemma",
            "n_calls": 3,
            "calls_done": 3,
            "first_started_at": "2026-05-10T23:55:00Z",
            "last_finished_at": "2026-05-10T23:55:06Z",
            "active_elapsed_s": 6.0,
            "avg_s_per_call": 1.0,
            "avg_latency_ms": 1000.0,
            "images_per_min": 30.0,
            "throughput_imgs_per_min": 30.0,
            "tokens_per_sec": 12.0,
            "total_input_tokens": 300,
            "total_output_tokens": 72,
            "total_cost_usd": 0.0,
            "total_cost": 0.0,
        },
        {
            "model": "local/qwen",
            "model_id": "local/qwen",
            "n_calls": 1,
            "calls_done": 1,
            "first_started_at": "2026-05-10T23:55:04Z",
            "last_finished_at": "2026-05-10T23:55:08Z",
            "active_elapsed_s": 4.0,
            "avg_s_per_call": 2.0,
            "avg_latency_ms": 2000.0,
            "images_per_min": 15.0,
            "throughput_imgs_per_min": 15.0,
            "tokens_per_sec": 5.0,
            "total_input_tokens": 100,
            "total_output_tokens": 20,
            "total_cost_usd": 0.0,
            "total_cost": 0.0,
        },
    ]

    early = _per_model_rollup(
        votes,
        ["local/gemma", "local/qwen"],
        elapsed_seconds=10.0,
        expected_calls=6,
        model_summary_rows=model_summary_rows,
    )
    late = _per_model_rollup(
        votes,
        ["local/gemma", "local/qwen"],
        elapsed_seconds=600.0,
        expected_calls=6,
        model_summary_rows=model_summary_rows,
    )

    early_by_model = {row["model_id"]: row for row in early}
    late_by_model = {row["model_id"]: row for row in late}
    assert early_by_model["local/gemma"]["done"] is True
    assert early_by_model["local/gemma"]["images_per_min"] == 30.0
    assert late_by_model["local/gemma"]["images_per_min"] == 30.0
    assert early_by_model["local/qwen"]["done"] is False
    assert late_by_model["local/qwen"]["images_per_min"] == 15.0


def test_dead_job_state_is_not_running_and_aborts_manifest(monkeypatch, tmp_path: Path) -> None:
    runs_root = tmp_path / "data" / "runs"
    run_id = "20260510T233000-deadbeef"
    job_id = "job-20260510T233001-deadbeef"
    run_dir = runs_root / run_id
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "started_at": "2026-05-10T23:30:00Z",
            "finished_at": None,
            "split": "dev_golden",
            "policy_graph_version": "v0.1",
            "models": [{"model_id": "openai/gpt-5.5"}],
            "totals": {"expected_calls": 3, "completed_calls": 1, "errored_calls": 0},
        },
    )
    _write_json(
        runs_root / "_jobs" / f"{job_id}.json",
        {
            "job_id": job_id,
            "run_id": run_id,
            "pid": 99999999,
            "started_at": "2026-05-10T23:30:00Z",
            "finished_at": None,
            "returncode": None,
        },
    )
    monkeypatch.setattr(run_registry_mod, "_process_is_alive", lambda pid: False)

    registry = RunRegistry(tmp_path)
    assert registry.is_job_running(job_id) is False

    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    state = json.loads((runs_root / "_jobs" / f"{job_id}.json").read_text())
    assert manifest["status"] == "aborted"
    assert manifest["finished_at"]
    assert state["status"] == "aborted"
    assert state["returncode"] == -9


def test_cancel_live_job_finalizes_canceled_and_removes_process(tmp_path: Path) -> None:
    runs_root = tmp_path / "data" / "runs"
    run_id = "20260510T233100-cancel01"
    job_id = "job-20260510T233101-cancel01"
    run_dir = runs_root / run_id
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "started_at": "2026-05-10T23:31:00Z",
            "finished_at": None,
            "split": "dev_golden",
            "policy_graph_version": "v0.1",
            "models": [{"model_id": "openai/gpt-5.5"}],
            "totals": {"expected_calls": 3, "completed_calls": 1, "errored_calls": 0},
        },
    )
    _write_json(
        runs_root / "_jobs" / f"{job_id}.json",
        {
            "job_id": job_id,
            "run_id": run_id,
            "pid": 4242,
            "started_at": "2026-05-10T23:31:01Z",
            "finished_at": None,
            "returncode": None,
        },
    )

    class FakeProc:
        pid = 4242

        def __init__(self) -> None:
            self.returncode: int | None = None
            self.terminated = 0
            self.killed = 0

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.terminated += 1
            self.returncode = -15

        def kill(self) -> None:
            self.killed += 1
            self.returncode = -9

        def wait(self, timeout=None) -> int:  # noqa: ANN001
            assert self.returncode is not None
            return self.returncode

    registry = RunRegistry(tmp_path)
    proc = FakeProc()
    with registry._lock:
        registry._processes[job_id] = proc  # type: ignore[assignment]

    payload = registry.cancel_run(job_id)

    assert payload == {
        "run_id": run_id,
        "job_id": job_id,
        "running": False,
        "status": "canceled",
    }
    assert proc.terminated == 1
    assert proc.killed == 0
    with registry._lock:
        assert registry._processes == {}
    assert registry.is_job_running(job_id) is False

    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    state = json.loads((runs_root / "_jobs" / f"{job_id}.json").read_text())
    assert manifest["status"] == "canceled"
    assert manifest["finished_at"]
    assert manifest["abort_reason"] == "canceled by user"
    assert manifest["returncode"] == -15
    assert state["status"] == "canceled"
    assert state["returncode"] == -15
    assert state["finished_at"]
    assert registry.status(job_id)["status"] == "canceled"
    assert registry.list_runs()[0]["status"] == "canceled"


def test_cancel_unknown_job_raises_404(tmp_path: Path) -> None:
    with pytest.raises(APIError) as excinfo:
        RunRegistry(tmp_path).cancel_run("missing-run")

    assert excinfo.value.status == 404
    assert excinfo.value.code == "run_not_found"


def test_cancel_finished_job_is_idempotent_and_does_not_signal(tmp_path: Path) -> None:
    runs_root = tmp_path / "data" / "runs"
    run_id = "20260510T233200-done0001"
    job_id = "job-20260510T233201-done0001"
    _write_json(
        runs_root / "_jobs" / f"{job_id}.json",
        {
            "job_id": job_id,
            "run_id": run_id,
            "pid": 5151,
            "started_at": "2026-05-10T23:32:01Z",
            "finished_at": "2026-05-10T23:32:10Z",
            "returncode": 0,
            "status": "completed",
        },
    )

    class FakeProc:
        def __init__(self) -> None:
            self.terminated = 0

        def terminate(self) -> None:
            self.terminated += 1

    registry = RunRegistry(tmp_path)
    proc = FakeProc()
    with registry._lock:
        registry._processes[job_id] = proc  # type: ignore[assignment]

    payload = registry.cancel_run(run_id)

    assert payload == {
        "run_id": run_id,
        "job_id": job_id,
        "running": False,
        "status": "completed",
    }
    assert proc.terminated == 0


def test_cancel_dead_pid_finalizes_without_signal(monkeypatch, tmp_path: Path) -> None:
    runs_root = tmp_path / "data" / "runs"
    run_id = "20260510T233300-deadpid0"
    job_id = "job-20260510T233301-deadpid0"
    run_dir = runs_root / run_id
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "started_at": "2026-05-10T23:33:00Z",
            "finished_at": None,
            "split": "dev_golden",
            "policy_graph_version": "v0.1",
            "models": [{"model_id": "openai/gpt-5.5"}],
            "totals": {"expected_calls": 3, "completed_calls": 1, "errored_calls": 0},
        },
    )
    _write_json(
        runs_root / "_jobs" / f"{job_id}.json",
        {
            "job_id": job_id,
            "run_id": run_id,
            "pid": 99999999,
            "started_at": "2026-05-10T23:33:01Z",
            "finished_at": None,
            "returncode": None,
        },
    )
    monkeypatch.setattr(run_registry_mod, "_process_is_alive", lambda pid: False)
    monkeypatch.setattr(
        run_registry_mod.os,
        "kill",
        lambda pid, sig: (_ for _ in ()).throw(AssertionError("should not signal")),
    )

    payload = RunRegistry(tmp_path).cancel_run(job_id)

    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    state = json.loads((runs_root / "_jobs" / f"{job_id}.json").read_text())
    assert payload["status"] == "canceled"
    assert manifest["status"] == "canceled"
    assert manifest["finished_at"]
    assert manifest["returncode"] == -15
    assert state["status"] == "canceled"
    assert state["returncode"] == -15


def test_cancel_stale_live_pid_sends_sigterm_then_finalizes(monkeypatch, tmp_path: Path) -> None:
    runs_root = tmp_path / "data" / "runs"
    run_id = "20260510T233400-livepid1"
    job_id = "job-20260510T233401-livepid1"
    run_dir = runs_root / run_id
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "started_at": "2026-05-10T23:34:00Z",
            "finished_at": None,
            "split": "dev_golden",
            "policy_graph_version": "v0.1",
            "models": [{"model_id": "openai/gpt-5.5"}],
            "totals": {"expected_calls": 3, "completed_calls": 1, "errored_calls": 0},
        },
    )
    _write_json(
        runs_root / "_jobs" / f"{job_id}.json",
        {
            "job_id": job_id,
            "run_id": run_id,
            "pid": 123456,
            "started_at": "2026-05-10T23:34:01Z",
            "finished_at": None,
            "returncode": None,
        },
    )
    alive_calls = 0

    def fake_alive(pid):  # noqa: ANN001
        nonlocal alive_calls
        alive_calls += 1
        return alive_calls == 1

    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(run_registry_mod, "_process_is_alive", fake_alive)
    monkeypatch.setattr(
        run_registry_mod.os,
        "kill",
        lambda pid, sig: signals.append((pid, sig)),
    )

    payload = RunRegistry(tmp_path).cancel_run(run_id)

    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    state = json.loads((runs_root / "_jobs" / f"{job_id}.json").read_text())
    assert payload["status"] == "canceled"
    assert signals == [(123456, run_registry_mod.signal.SIGTERM)]
    assert manifest["status"] == "canceled"
    assert manifest["returncode"] == -15
    assert state["status"] == "canceled"
    assert state["returncode"] == -15


def test_status_transitions_from_running_job_to_resolved_run(monkeypatch, tmp_path: Path) -> None:
    run_id = "20260510T232000-cccccccc"
    done = threading.Event()
    created: list["FakePopen"] = []

    class BlockingStdout:
        def __iter__(self):
            done.wait(timeout=2)
            yield json.dumps({"run_id": run_id}) + "\n"

    class FakePopen:
        def __init__(self, argv, **kwargs):
            assert kwargs["shell"] is False
            assert kwargs["stderr"] is run_registry_mod.subprocess.STDOUT
            self.argv = argv
            self.pid = 12345
            self.stdout = BlockingStdout()
            created.append(self)

        def poll(self):
            return 0 if done.is_set() else None

        def wait(self):
            done.wait(timeout=2)
            return 0

    monkeypatch.setattr(run_registry_mod.subprocess, "Popen", FakePopen)
    registry = RunRegistry(tmp_path)
    state = registry.start_job(
        {
            "models": ["openai/gpt-5.5"],
            "split": "dev_golden",
            "limit": 3,
            "sample_ids": None,
            "policy_version": "v0.1",
            "mode": "cold_start",
            "reasoning_effort": "high",
            "allow_spend": True,
            "allow_holdout": False,
            "concurrency": 1,
        }
    )

    assert created
    expected_python = run_registry_mod._runner_python(tmp_path.resolve())
    assert created[0].argv[:4] == [expected_python, "-u", "scripts/run_bulk_labeling.py", "--models"]
    # Machine-independent: the interpreter comes from the checkout or from the
    # running Python, never from a path written into the code (regression guard).
    assert created[0].argv[0] in {
        str(tmp_path.resolve() / ".venv" / "bin" / "python"),
        run_registry_mod.sys.executable,
    }
    assert "--reasoning-effort" in created[0].argv
    assert created[0].argv[created[0].argv.index("--reasoning-effort") + 1] == "high"
    assert state["reasoning_effort"] == "high"
    running = registry.status(state["job_id"])
    assert running["running"] is True
    assert running["run_id"] == state["job_id"]

    run_dir = tmp_path / "data" / "runs" / run_id
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "started_at": "2026-05-10T23:20:00Z",
            "finished_at": "2026-05-10T23:20:05Z",
            "split": "dev_golden",
            "policy_graph_version": "v0.1",
            "models": [{"model_id": "openai/gpt-5.5"}],
            "totals": {"expected_calls": 3, "completed_calls": 3, "errored_calls": 0},
        },
    )
    (run_dir / "label_votes.jsonl").write_text('{"a": 1}\n{"a": 2}\n{"a": 3}\n', encoding="utf-8")

    done.set()
    for _ in range(100):
        status = registry.status(state["job_id"])
        if status["running"] is False and status["run_id"] == run_id:
            break
        time.sleep(0.01)

    assert status["running"] is False
    assert status["run_id"] == run_id
    assert status["expected_calls"] == 3
    assert status["completed_calls"] == 3
    assert status["progress"] == 1.0
    assert any(run_id in line for line in status["log_tail"])


def test_start_job_omits_reasoning_arg_when_variant_carries_effort(monkeypatch, tmp_path: Path) -> None:
    created: list["FakePopen"] = []

    class EmptyStdout:
        def __iter__(self):
            return iter(())

    class FakePopen:
        def __init__(self, argv, **kwargs):
            self.argv = argv
            self.pid = 23456
            self.stdout = EmptyStdout()
            created.append(self)

        def poll(self):
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(run_registry_mod.subprocess, "Popen", FakePopen)
    registry = RunRegistry(tmp_path)
    state = registry.start_job(
        {
            "models": ["openai/gpt-5.5-xhigh", "openai/gpt-5.5-high"],
            "split": "dev_golden",
            "limit": 3,
            "sample_ids": None,
            "policy_version": "v0.1",
            "mode": "cold_start",
            "reasoning_effort": None,
            "allow_spend": True,
            "allow_holdout": False,
            "concurrency": 1,
        }
    )

    assert created
    assert "--reasoning-effort" not in created[0].argv
    assert state["reasoning_effort"] is None


def test_start_job_threads_local_reasoning_arg_and_state(monkeypatch, tmp_path: Path) -> None:
    created: list["FakePopen"] = []

    class EmptyStdout:
        def __iter__(self):
            return iter(())

    class FakePopen:
        def __init__(self, argv, **kwargs):
            self.argv = argv
            self.pid = 45678
            self.stdout = EmptyStdout()
            created.append(self)

        def poll(self):
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(run_registry_mod.subprocess, "Popen", FakePopen)
    registry = RunRegistry(tmp_path)
    state = registry.start_job(
        {
            "models": ["local/qwen3.6-27b", "local/gemma-4-26b-a4b-qat"],
            "split": "dev_golden",
            "limit": 3,
            "sample_ids": None,
            "policy_version": "v0.1",
            "mode": "cold_start",
            "reasoning_effort": None,
            "local_reasoning": {
                "local/qwen3.6-27b": True,
                "local/gemma-4-26b-a4b-qat": False,
                "local/inkling-2-mini": "minimal",
            },
            "allow_spend": True,
            "allow_holdout": False,
            "concurrency": 1,
        }
    )

    argv = created[0].argv
    assert argv[argv.index("--local-reasoning") + 1] == (
        "local/qwen3.6-27b=on,local/gemma-4-26b-a4b-qat=off,local/inkling-2-mini=minimal"
    )
    assert state["local_reasoning"] == {
        "local/qwen3.6-27b": True,
        "local/gemma-4-26b-a4b-qat": False,
        "local/inkling-2-mini": "minimal",
    }


def test_start_job_threads_mnist_area_manifest_and_policy(monkeypatch, tmp_path: Path) -> None:
    created: list["FakePopen"] = []

    class EmptyStdout:
        def __iter__(self):
            return iter(())

    class FakePopen:
        def __init__(self, argv, **kwargs):
            self.argv = argv
            self.pid = 34567
            self.stdout = EmptyStdout()
            created.append(self)

        def poll(self):
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(run_registry_mod.subprocess, "Popen", FakePopen)
    registry = RunRegistry(tmp_path)
    state = registry.start_job(
        {
            "models": ["local/qwen3.6-27b"],
            "split": "all",
            "limit": 2,
            "sample_ids": None,
            "policy_version": "v0.1",
            "mode": "cold_start",
            "reasoning_effort": None,
            "allow_spend": True,
            "allow_holdout": True,
            "concurrency": 1,
            "area": "MNIST_Digits",
            "demo": "mnist",
        }
    )

    argv = created[0].argv
    assert argv[argv.index("--area") + 1] == "MNIST_Digits"
    assert argv[argv.index("--policy-version") + 1] == "v0.1"
    assert argv[argv.index("--manifest") + 1].endswith(
        "data/images/mnist-classification/manifests/combined_labels.jsonl"
    )
    assert state["area"] == "MNIST_Digits"
    assert state["policy_graph_version"] == "MNIST_Digits.v0.1"


def test_runner_python_prefers_repo_venv_then_falls_back(tmp_path: Path) -> None:
    # No venv on disk -> fall back to the running interpreter, never a path
    # written into the code (regression guard for a hardcoded home directory).
    resolved = run_registry_mod._runner_python(tmp_path)
    assert resolved == run_registry_mod.sys.executable

    venv_python = tmp_path / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")
    assert run_registry_mod._runner_python(tmp_path) == str(venv_python)


def test_start_job_spawn_failure_raises_api_error_and_leaves_no_orphan(
    monkeypatch, tmp_path: Path
) -> None:
    def boom(*_args, **_kwargs):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(run_registry_mod.subprocess, "Popen", boom)
    registry = RunRegistry(tmp_path)

    with pytest.raises(run_registry_mod.APIError) as excinfo:
        registry.start_job(
            {
                "models": ["openai/gpt-5.5"],
                "split": "dev_golden",
                "limit": 1,
                "sample_ids": None,
                "policy_version": "v0.1",
                "mode": "cold_start",
                "reasoning_effort": None,
                "allow_spend": True,
                "allow_holdout": False,
                "concurrency": 1,
            }
        )

    assert excinfo.value.status == 500
    assert excinfo.value.code == "runner_spawn_failed"
    # No orphan job-state file left behind for liveness checks to reap.
    assert list((tmp_path / "data" / "runs" / "_jobs").glob("*.json")) == []
    assert registry.list_runs() == []


def test_start_cascade_job_builds_cascade_argv(monkeypatch, tmp_path: Path) -> None:
    created: list = []

    class FakePopen:
        def __init__(self, argv, **kwargs):
            assert kwargs["shell"] is False
            self.argv = argv
            self.pid = 4242
            self.stdout = iter(())
            created.append(self)

        def poll(self):
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(run_registry_mod.subprocess, "Popen", FakePopen)
    registry = RunRegistry(tmp_path)
    state = registry.start_cascade_job(
        {
            "models": ["local/gemma-4-26b-a4b-qat", "local/qwen2.5-vl-7b"],
            "escalate_models": ["anthropic/claude-sonnet-5-medium"],
            "area": "MNIST_Digits",
            "split": "all",
            "limit": 20,
            "sample_ids": None,
            "policy_version": "v0.1",
            "mode": "cold_start",
            "allow_spend": True,
            "allow_holdout": True,
            "concurrency": 2,
        }
    )

    assert created
    argv = created[0].argv
    expected_python = run_registry_mod._runner_python(tmp_path.resolve())
    assert argv[:3] == [expected_python, "-u", "scripts/run_cascade.py"]
    assert argv[argv.index("--cheap") + 1] == "local/gemma-4-26b-a4b-qat,local/qwen2.5-vl-7b"
    assert argv[argv.index("--escalate") + 1] == "anthropic/claude-sonnet-5-medium"
    assert argv[argv.index("--limit") + 1] == "20"
    assert "--allow-holdout" in argv
    # The job tracks the CHEAP panel so live status inference resolves to the
    # tier-1 run while it labels.
    assert state["kind"] == "cascade"
    assert state["models"] == ["local/gemma-4-26b-a4b-qat", "local/qwen2.5-vl-7b"]
    assert state["escalate_models"] == ["anthropic/claude-sonnet-5-medium"]


def test_experiment_status_tracks_newest_child(tmp_path: Path) -> None:
    """The live card must follow the pass labeling NOW, not the cycle-0 child.

    Regression: _infer_run_id_for_job pinned the experiment job's run_id to
    the FIRST child discovered, so after the baseline eval finished the bar
    sat at 100% for the rest of the run. While the driver is alive, status()
    must re-resolve to the newest matching child on every call.
    """
    import os

    runs_root = tmp_path / "data" / "runs"
    panel = [
        {"model_id": "google/gemini-3.1-flash-lite"},
        {"model_id": "openai/gpt-5.4-mini-low"},
    ]
    first = "20260708T150000-aaaaaaaa"  # cycle-0 baseline eval — finished
    second = "20260708T151500-bbbbbbbb"  # cycle-1 train batch — labeling now
    _write_json(
        runs_root / first / "run_manifest.json",
        {
            "run_id": first,
            "started_at": "2026-07-08T15:00:00Z",
            "finished_at": "2026-07-08T15:10:00Z",
            "status": "completed",
            "split": "dev_golden",
            "area": "MNIST_Digits",
            "models": panel,
            "totals": {"expected_calls": 200, "completed_calls": 200, "errored_calls": 0},
        },
    )
    _write_json(
        runs_root / second / "run_manifest.json",
        {
            "run_id": second,
            "started_at": "2026-07-08T15:15:00Z",
            "split": "dev_golden",
            "area": "MNIST_Digits",
            "models": panel,
            "totals": {"expected_calls": 40, "completed_calls": 0, "errored_calls": 0},
        },
    )
    (runs_root / second / "label_votes.jsonl").write_text(
        '{"model_id": "openai/gpt-5.4-mini-low"}\n' * 7, encoding="utf-8"
    )
    # Make mtime ordering explicit: the first child's manifest is older.
    old = time.time() - 600
    os.utime(runs_root / first / "run_manifest.json", (old, old))

    job_id = "job-20260708T145900-abcd1234"
    job_state = {
        "job_id": job_id,
        "kind": "experiment",
        "run_id": first,  # the stale pin the bug left behind
        "pid": os.getpid(),  # alive -> the job counts as running
        "argv": [],
        "started_at": "2026-07-08T14:59:00Z",
        "finished_at": None,
        "returncode": None,
        "models": ["google/gemini-3.1-flash-lite", "openai/gpt-5.4-mini-low"],
        "area": "MNIST_Digits",
        "split": "dev_golden",
    }
    _write_json(runs_root / "_jobs" / f"{job_id}.json", job_state)

    registry = RunRegistry(tmp_path)
    status = registry.status(job_id)

    assert status["run_id"] == second
    assert status["expected_calls"] == 40
    assert status["completed_calls"] == 7
    assert status["running"] is True

    # Once the job has finished, the override stops and the pinned run_id
    # (whatever the finalize trailer recorded) is authoritative again.
    job_state["finished_at"] = "2026-07-08T15:40:00Z"
    job_state["returncode"] = 0
    _write_json(runs_root / "_jobs" / f"{job_id}.json", job_state)
    done = RunRegistry(tmp_path).status(job_id)
    assert done["run_id"] == first


def test_a_study_never_takes_the_pass_of_another_study(monkeypatch, tmp_path: Path) -> None:
    """Studies of two datasets can run at once with the same judges. When one dies, the pass that the
    other is paying for must stay open."""
    runs_root = tmp_path / "data" / "runs"
    job_id, other = "job-20261223T000226-abcd1234", "20261223T000300-aaaaaaaa"
    models = ["anthropic/claude-haiku-5-5-low", "openai/gpt-6-luna-low"]
    _write_json(runs_root / other / "run_manifest.json", {
        "run_id": other, "started_at": "2026-12-23T00:03:00Z", "split": "dev_golden",
        "area": "Generative_AI", "models": [{"model_id": model} for model in models]})
    _write_json(runs_root / "_jobs" / f"{job_id}.json", {
        "job_id": job_id, "kind": "study", "study": "mnist-growth", "run_id": None, "pid": 4242, "argv": [],
        "started_at": "2026-12-23T00:02:26Z", "finished_at": None, "returncode": None,
        "models": models, "area": None, "split": "dev_golden"})
    monkeypatch.setattr(run_registry_mod, "_process_is_alive", lambda pid: False)

    assert RunRegistry(tmp_path).list_jobs(running_only=True) == []

    job = json.loads((runs_root / "_jobs" / f"{job_id}.json").read_text())
    assert (job["status"], job["run_id"]) == ("aborted", None)
    assert "finished_at" not in json.loads((runs_root / other / "run_manifest.json").read_text())


def test_ended_jobs_are_not_searched_for_again(monkeypatch, tmp_path: Path) -> None:
    job_id = "job-20261223T000226-abcd1234"
    _write_json(tmp_path / "data/runs/_jobs" / f"{job_id}.json", {
        "job_id": job_id, "kind": "run", "run_id": None, "pid": 4242, "argv": [], "models": [],
        "started_at": "2026-12-23T00:02:26Z", "finished_at": "2026-12-23T00:02:30Z", "returncode": 1})
    monkeypatch.setattr(RunRegistry, "_infer_run_id_for_job", lambda *_: pytest.fail("searched again"))
    assert [job["job_id"] for job in RunRegistry(tmp_path).list_jobs()] == [job_id]


@pytest.mark.parametrize("kind, seconds", [("study", 60.0), ("run", 5.0)])
def test_a_canceled_study_gets_time_to_close_its_record(monkeypatch, tmp_path: Path, kind: str, seconds: float) -> None:
    job_id, waited = "job-20261223T000226-abcd1234", []
    _write_json(tmp_path / "data/runs/_jobs" / f"{job_id}.json", {
        "job_id": job_id, "kind": kind, "run_id": None, "pid": 4242, "argv": [], "models": [],
        "started_at": "2026-12-23T00:02:26Z", "finished_at": None, "returncode": None})
    monkeypatch.setattr(run_registry_mod, "_process_is_alive", lambda pid: True)
    monkeypatch.setattr(RunRegistry, "_terminate_pid", lambda self, pid, *, timeout: waited.append(timeout) or -15)
    assert RunRegistry(tmp_path).cancel_run(job_id)["status"] == "canceled"
    assert waited == [seconds]
