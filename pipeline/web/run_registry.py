"""Run discovery and job lifecycle tracking for the local web API."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

from pipeline.experiment import daily_limit
from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, genai_manifest_default
from pipeline.io_paths import RUN_ID_PATTERN
from pipeline.scoring import run_scoring
from pipeline.scoring.cost_ledger import build_model_speed_summary

from ._safety import (
    APIError, EXPERIMENT_IMAGES_PER_CALL, apply_study_schedule, experiment_launch_settings, utcnow_iso,
)
from .demo_area import DEFAULT_POLICY_AREA, MNIST_POLICY_AREA
from .study_images import is_closed_run

_ARCHIVE_PREFIX = "_"
EXPERIMENT_DRIVER = "scripts/run_experiment.py"
# Read-only archives reserve run numbers even when only aggregates were published.
EXPERIMENT_ARCHIVES: tuple[Path, ...] = ()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        return {}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as fh:
        return sum(1 for line in fh if line.strip())


def _sum_jsonl_cost(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0.0
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            value = row.get("cost_usd")
            if value is None or isinstance(value, bool):
                continue
            try:
                total += float(value)
            except (TypeError, ValueError):
                continue
    return total


def _process_is_alive(pid: object) -> bool:
    try:
        pid_int = int(pid)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    try:
        os.kill(pid_int, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _finalize_manifest_aborted(
    manifest_path: Path,
    *,
    finished_at: str,
    reason: str,
    returncode: int | None = None,
    status: str = "aborted",
) -> bool:
    manifest = _read_json(manifest_path)
    if not manifest or manifest.get("finished_at"):
        return False
    current_status = str(manifest.get("status") or "").lower()
    if current_status == "completed":
        return False
    manifest["finished_at"] = finished_at
    manifest["status"] = status
    manifest["abort_reason"] = reason
    if returncode is not None:
        manifest["returncode"] = returncode
    _atomic_write_json(manifest_path, manifest)
    return True


def _read_model_speed_summary(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "model_speed_summary.json"
    return _speed_summary(path, path.stat().st_mtime_ns) if path.exists() else None


@lru_cache(maxsize=8192)
def _speed_summary(path: Path, _changed_ns: int) -> dict[str, Any] | None:
    return _read_json(path) or None


def _live_model_speed_rows(run_dir: Path | None) -> list[dict[str, Any]]:
    """Stream completed call rows from ``llm_outputs.jsonl`` for live rollups."""
    if run_dir is None:
        return []
    path = run_dir / "llm_outputs.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                try:
                    env = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(env, dict):
                    continue
                output = env.get("output")
                if not isinstance(output, dict):
                    output = {}
                rows.append(
                    {
                        "model_id": env.get("model_id"),
                        "input_tokens": output.get("input_tokens"),
                        "output_tokens": output.get("output_tokens"),
                        "cached_input_tokens": output.get("cached_input_tokens"),
                        "cache_creation_input_tokens": output.get(
                            "cache_creation_input_tokens"
                        ),
                        "latency_ms": output.get("latency_ms"),
                        "cost_usd": output.get("cost_usd"),
                        "recorded_at": env.get("recorded_at"),
                    }
                )
    except OSError:
        return []
    return rows


def _live_model_speed_summary(run_dir: Path | None) -> list[dict[str, Any]] | None:
    """Compute a LIVE per-model speed/cost summary from ``llm_outputs.jsonl``.

    Each envelope carries ``model_id``, ``recorded_at``, and an ``output`` block
    with latency/tokens/cost. We map those into the shared
    ``build_model_speed_summary`` row shape so live and finalize-time summaries
    share one aggregation path. Malformed trailing lines are ignored while a run
    is still writing.
    """
    rows = _live_model_speed_rows(run_dir)
    if not rows:
        return None
    return build_model_speed_summary(rows)


def _summary_rows(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    models = payload.get("models")
    if isinstance(models, list):
        return [row for row in models if isinstance(row, dict)]
    timing = payload.get("per_model_timing")
    if isinstance(timing, dict) and isinstance(timing.get("per_model"), list):
        return [row for row in timing["per_model"] if isinstance(row, dict)]
    return []


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    text = ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _elapsed_seconds(started_at: str | None, finished_at: str | None) -> float:
    """Wall-clock seconds from started_at to finished_at (or now if running)."""
    start = _parse_iso(started_at)
    if start is None:
        return 0.0
    end = _parse_iso(finished_at) or datetime.now(timezone.utc)
    return max(0.0, (end - start).total_seconds())


def _per_model_rollup(
    votes_path: Path | None,
    model_ids: list[str],
    elapsed_seconds: float,
    expected_calls: int,
    model_summary_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Per-model live telemetry for the status endpoint.

    ``calls_total`` is derived from the manifest's expected_calls split evenly
    across configured models. Speed/tokens/cost come from model summary rows
    built from completed call timestamps, so a finished model's throughput no
    longer decays with run-level elapsed wall clock.
    """
    _ = elapsed_seconds  # Kept for compatibility; per-model speed must not use it.
    done: dict[str, int] = {}
    latency_sum: dict[str, int] = {}
    latency_n: dict[str, int] = {}
    for mid in model_ids:
        done[mid] = 0
        latency_sum[mid] = 0
        latency_n[mid] = 0
    if votes_path and votes_path.exists():
        with votes_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mid = row.get("model_id")
                if not isinstance(mid, str):
                    continue
                done[mid] = done.get(mid, 0) + 1
                lat = row.get("latency_ms")
                if isinstance(lat, (int, float)) and not isinstance(lat, bool) and lat >= 0:
                    latency_sum[mid] = latency_sum.get(mid, 0) + int(lat)
                    latency_n[mid] = latency_n.get(mid, 0) + 1
    summaries: dict[str, dict[str, Any]] = {}
    for row in model_summary_rows or []:
        mid = row.get("model_id") or row.get("model")
        if isinstance(mid, str):
            summaries[mid] = row
    n_models = len(model_ids)
    per_model_total = (expected_calls // n_models) if (n_models and expected_calls) else 0
    rollup: list[dict[str, Any]] = []
    all_ids = list(
        dict.fromkeys(
            [
                *model_ids,
                *[m for m in done if m not in model_ids],
                *[m for m in summaries if m not in model_ids and m not in done],
            ]
        )
    )
    for mid in all_ids:
        summary = summaries.get(mid, {})
        calls_done = int(summary.get("calls_done") or summary.get("n_calls") or done.get(mid, 0))
        calls_total = per_model_total if mid in model_ids else calls_done
        n = latency_n.get(mid, 0)
        avg_latency_ms = summary.get("avg_latency_ms")
        if avg_latency_ms is None and summary.get("avg_s_per_call") is not None:
            avg_latency_ms = float(summary["avg_s_per_call"]) * 1000.0
        if avg_latency_ms is None:
            avg_latency_ms = (latency_sum.get(mid, 0) / n) if n else None
        throughput = summary.get("images_per_min") or summary.get("throughput_imgs_per_min")
        if throughput is None and latency_sum.get(mid, 0) > 0:
            active_elapsed_s = latency_sum[mid] / 1000.0
            throughput = calls_done / (active_elapsed_s / 60.0) if active_elapsed_s > 0 else None
        row = {
            "model_id": mid,
            "model": summary.get("model") or mid,
            "calls_done": calls_done,
            "n_calls": calls_done,
            "calls_total": calls_total,
            "first_started_at": summary.get("first_started_at"),
            "last_finished_at": summary.get("last_finished_at"),
            "active_elapsed_s": summary.get("active_elapsed_s"),
            "avg_s_per_call": summary.get("avg_s_per_call"),
            "avg_latency_ms": avg_latency_ms,
            "images_per_min": throughput,
            "throughput_imgs_per_min": throughput,
            "tokens_per_sec": summary.get("tokens_per_sec"),
            "total_input_tokens": int(summary.get("total_input_tokens") or 0),
            "total_output_tokens": int(summary.get("total_output_tokens") or 0),
            "total_cached_input_tokens": int(summary.get("total_cached_input_tokens") or 0),
            "total_cache_write_tokens": int(summary.get("total_cache_write_tokens") or 0),
            # Provider-consistent processed-token total (Anthropic cache
            # reads/writes added back in); falls back to in+out for summaries
            # predating the cache-aware ledger.
            "total_tokens": int(
                summary.get("total_tokens")
                or (
                    int(summary.get("total_input_tokens") or 0)
                    + int(summary.get("total_output_tokens") or 0)
                )
            ),
            "total_cost_usd": float(summary.get("total_cost_usd") or summary.get("total_cost") or 0.0),
            "total_cost": float(summary.get("total_cost") or summary.get("total_cost_usd") or 0.0),
            "done": bool(calls_total) and calls_done >= calls_total,
        }
        rollup.append(row)
    # Slowest-first: models still with work / lowest throughput bubble up; done last.
    rollup.sort(
        key=lambda r: (
            r["done"],
            r["throughput_imgs_per_min"] if r["throughput_imgs_per_min"] is not None else float("inf"),
        )
    )
    return rollup


def _job_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"job-{stamp}-{secrets.token_hex(4)}"


def _last_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    last: dict[str, Any] | None = None
    for idx, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            last = obj
    return last


def _manifest_models(manifest: dict[str, Any]) -> list[str]:
    models: list[str] = []
    for item in manifest.get("models", []):
        if isinstance(item, str):
            models.append(item)
        elif isinstance(item, dict) and isinstance(item.get("model_id"), str):
            models.append(item["model_id"])
    return models


@lru_cache(maxsize=8192)
def _manifest_facts(path: Path, _changed_ns: int) -> dict[str, Any]:
    """What the list of runs repeats from a manifest. A growth study leaves hundreds of
    runs and every page asks for the list, so a file is read again only when it changed."""
    manifest = _read_json(path)
    return {
        "run_id": manifest.get("run_id") or path.parent.name,
        **{key: manifest.get(key) for key in (
            "started_at", "finished_at", "split", "policy_graph_version", "policy_version", "area")},
        "models": _manifest_models(manifest),
        "totals": manifest.get("totals", {}),
        "status": manifest.get("status"),
        "completed_with_errors": bool(manifest.get("completed_with_errors")),
    }


def _manifest_is_completed(manifest: dict[str, Any]) -> bool:
    status = str(manifest.get("status") or "").lower()
    if status in {"aborted", "failed", "cancelled", "canceled"}:
        return False
    if status == "completed":
        return True
    totals = manifest.get("totals", {}) if isinstance(manifest.get("totals"), dict) else {}
    expected = int(totals.get("expected_calls") or 0)
    completed = int(totals.get("completed_calls") or 0)
    errored = int(totals.get("errored_calls") or 0)
    return (
        bool(manifest.get("finished_at"))
        and completed > 0
        and (expected == 0 or completed + errored >= expected)
    )


def _scoring_done(run_dir: Path) -> bool:
    scoring = run_dir / "scoring"
    return (scoring / "decision_quality.json").exists() or (
        scoring / "decision_quality_multiclass.json"
    ).exists()


def _runner_python(repo_root: Path) -> str:
    """Resolve the interpreter used to launch the bulk-labeling subprocess.

    The runner needs the repo venv (it has ``openai`` etc.); a bare system
    ``python3`` would ``ModuleNotFoundError`` and abstain on every call. Prefer
    the repo's own ``.venv/bin/python`` when present, else fall back to the
    interpreter running the server (which is that venv when started per the
    LaunchAgent). Must stay machine-independent — no hardcoded home dirs.
    """
    candidate = repo_root / ".venv" / "bin" / "python"
    if candidate.exists():
        return str(candidate)
    return sys.executable


class RunRegistry:
    """Discovers completed runs and tracks subprocess-backed live jobs."""

    def __init__(self, repo_root: Path, *, runs_root: Path | None = None) -> None:
        self.repo_root = repo_root.resolve()
        self.runs_root = (runs_root or self.repo_root / "data" / "runs").resolve()
        self.jobs_root = self.runs_root / "_jobs"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._listing = threading.Lock()
        self._processes: dict[str, subprocess.Popen] = {}
        self._tails: dict[str, deque[str]] = {}

    def _state_path(self, job_id: str) -> Path:
        return self.jobs_root / f"{job_id}.json"

    def _log_path(self, job_id: str) -> Path:
        return self.jobs_root / f"{job_id}.log"

    def _write_state(self, state: dict[str, Any]) -> None:
        _atomic_write_json(self._state_path(state["job_id"]), state)

    def _read_state(self, job_id: str) -> dict[str, Any]:
        return _read_json(self._state_path(job_id))

    def start_job(self, request: dict[str, Any]) -> dict[str, Any]:
        job_id = _job_id()
        area = str(request.get("area") or DEFAULT_POLICY_AREA)
        policy_version = str(request["policy_version"])
        policy_graph_version = (
            f"{area}.{policy_version}" if area == MNIST_POLICY_AREA else policy_version
        )
        sample_manifest = (
            MNIST_SAMPLE_MANIFEST if area == MNIST_POLICY_AREA else genai_manifest_default()
        )
        # X2 MNIST separation: keep the web launcher responsible only for
        # threading demo area + the matching sample manifest into the runner.
        # X1 may merge liveness/finalization changes around this block.
        argv = [
            _runner_python(self.repo_root),
            "-u",
            "scripts/run_bulk_labeling.py",
            "--models",
            ",".join(request["models"]),
            "--split",
            request["split"],
            "--live",
            "--allow-spend",
            "--concurrency",
            str(request["concurrency"]),
            "--policy-version",
            policy_version,
            "--area",
            area,
            "--manifest",
            str(sample_manifest),
            "--batch-size",
            str(request.get("batch_size") or 20),
        ]
        if request.get("reasoning_effort") is not None:
            argv.extend(["--reasoning-effort", request["reasoning_effort"]])
        local_reasoning = dict(request.get("local_reasoning") or {})
        if local_reasoning:
            local_reasoning_arg = ",".join(
                f"{model_id}={level if isinstance(level, str) else ('on' if level else 'off')}"
                for model_id, level in local_reasoning.items()
            )
            argv.extend(["--local-reasoning", local_reasoning_arg])
        if request.get("compressed_models"):
            argv.extend(["--compressed-models",
                         ",".join(request["compressed_models"])])
        if request.get("label_cache"):
            argv.append("--label-cache")
        if request.get("limit") is not None:
            argv.extend(["--limit", str(request["limit"])])
        if request.get("sample_ids"):
            argv.extend(["--sample-ids", request["sample_ids"]])
        if request.get("split") == "holdout" or request.get("allow_holdout"):
            argv.append("--allow-holdout")

        state: dict[str, Any] = {
            "job_id": job_id,
            "run_id": None,
            "pid": None,
            "argv": argv,
            "started_at": utcnow_iso(),
            "finished_at": None,
            "returncode": None,
            "models": list(request["models"]),
            "demo": request.get("demo"),
            "area": area,
            "split": request["split"],
            "mode": request["mode"],
            # New picker flow encodes reasoning in model ids; keep this nullable
            # and let per-model ids/runtime config be the source of truth.
            "reasoning_effort": request.get("reasoning_effort"),
            "local_reasoning": local_reasoning,
            "policy_version": policy_version,
            "policy_graph_version": policy_graph_version,
            "sample_manifest_path": str(sample_manifest),
            "allow_spend": bool(request["allow_spend"]),
            "allow_holdout": bool(request.get("allow_holdout")),
            "limit": request.get("limit"),
            "sample_ids": request.get("sample_ids"),
            "batch_size": request.get("batch_size"),
        }
        return self._spawn_and_monitor(state, argv)

    def start_cascade_job(self, request: dict[str, Any]) -> dict[str, Any]:
        """Launch the two-tier escalation cascade as a tracked job.

        ``scripts/run_cascade.py`` runs the cheap panel over the full slice,
        escalates the non-consensus residual to the tier-2 panel, and writes
        ``cascade.json`` into the tier-1 run dir. The job's ``models`` are the
        CHEAP panel so live status inference resolves to the tier-1 run while
        it labels; the orchestrator's final stdout JSON pins ``run_id`` there.
        """
        job_id = _job_id()
        area = str(request.get("area") or DEFAULT_POLICY_AREA)
        policy_version = str(request["policy_version"])
        policy_graph_version = (
            f"{area}.{policy_version}" if area == MNIST_POLICY_AREA else policy_version
        )
        sample_manifest = (
            MNIST_SAMPLE_MANIFEST if area == MNIST_POLICY_AREA else genai_manifest_default()
        )
        cheap = list(request["models"])
        escalate = list(request["escalate_models"])
        argv = [
            _runner_python(self.repo_root),
            "-u",
            "scripts/run_cascade.py",
            "--area",
            area,
            "--split",
            request["split"],
            "--limit",
            str(request["limit"]),
            "--policy-version",
            policy_version,
            "--manifest",
            str(sample_manifest),
            "--cheap",
            ",".join(cheap),
            "--escalate",
            ",".join(escalate),
            "--concurrency",
            str(request["concurrency"]),
        ]
        if request.get("split") == "holdout" or request.get("allow_holdout"):
            argv.append("--allow-holdout")

        state: dict[str, Any] = {
            "job_id": job_id,
            "kind": "cascade",
            "run_id": None,
            "pid": None,
            "argv": argv,
            "started_at": utcnow_iso(),
            "finished_at": None,
            "returncode": None,
            "models": cheap,
            "escalate_models": escalate,
            "demo": request.get("demo"),
            "area": area,
            "split": request["split"],
            "mode": request["mode"],
            "reasoning_effort": None,
            "local_reasoning": {},
            "policy_version": policy_version,
            "policy_graph_version": policy_graph_version,
            "sample_manifest_path": str(sample_manifest),
            "allow_spend": bool(request["allow_spend"]),
            "allow_holdout": bool(request.get("allow_holdout")),
            "limit": request.get("limit"),
            "sample_ids": None,
            "batch_size": request.get("batch_size"),
        }
        return self._spawn_and_monitor(state, argv)

    def start_experiment_job(self, request: dict[str, Any]) -> dict[str, Any]:
        """Launch the seeded PPO experiment crank as a tracked job.

        ``scripts/run_experiment.py`` runs k_max cycles of train-batch ->
        clipped edit -> candidate test eval -> gate, spawning its own
        run_bulk_labeling children and forwarding SIGTERM to them (so Cancel
        works). Live progress is read from
        ``data/experiments/<experiment_id>/experiment.json`` via the
        /api/experiments endpoints; this job state covers process lifecycle +
        log tail. ``models`` is the judge panel so live run inference resolves
        to whichever child is currently labeling.
        """
        if request.get("live", True) and "study_batch_n" not in request:
            raise APIError(400, "validation_error", "A verified simple-prompt study is required.")
        request = apply_study_schedule(request, request.get("area") or DEFAULT_POLICY_AREA)
        request = {**request, **experiment_launch_settings(request)}
        job_id = _job_id()
        area = str(request.get("area") or DEFAULT_POLICY_AREA)
        argv = [
            _runner_python(self.repo_root),
            "-u",
            EXPERIMENT_DRIVER,
            "--area",
            area,
            "--models",
            ",".join(request["models"]),
            "--k-max",
            str(request["k_max"]),
            "--batch-n",
            str(request["batch_n"]),
            "--test-n",
            str(request["test_n"]),
            "--max-changes",
            str(request["max_changes"]),
            "--max-anchors",
            str(request["max_anchors"]),
            "--max-aligned-anchors",
            str(request["max_aligned_anchors"]),
            "--epsilon",
            str(request["epsilon"]),
            "--gate-objective",
            request["gate_objective"],
            "--gate-recall-tol",
            str(request["gate_recall_tol"]),
            "--gate-fpr-tol",
            str(request["gate_fpr_tol"]),
            "--gate-model",
            request["gate_model"],
            "--gate-mode",
            request["gate_mode"],
            "--gate-persona",
            request.get("gate_persona") or "lenient",
            "--drafter-model",
            request["drafter_model"],
            "--drafter-context",
            request.get("drafter_context") or "text_and_images",
            "--strategy",
            request.get("strategy") or "random_misalignment",
            "--concurrency",
            str(request["concurrency"]),
        ]
        if request.get("judge_prompt", "v0.1") != "v0.1":
            argv.extend(["--judge-prompt", request["judge_prompt"]])
        for archive in EXPERIMENT_ARCHIVES:
            argv.extend(["--count-runs-in", str(archive)])
        if "study_batch_n" in request:
            from . import study

            argv.extend(study.arguments(request["study_batch_n"], area=area))
        else:
            # Only selected hosted judges receive per-model overrides. Local
            # models retain the runner's single-image dispatch.
            if request["single_rule"]:
                argv.append("--single-rule")
            if request["drafter_images"] != "all":
                argv.extend(["--drafter-images", request["drafter_images"]])
            sizes = request["images_per_call"]
            overrides = []
            for model in request["models"]:
                size = sizes.get(model.split("/", 1)[0])
                if size is not None and size != EXPERIMENT_IMAGES_PER_CALL:
                    overrides.append(f"{model}={size}")
            argv.extend(["--batch-size", str(EXPERIMENT_IMAGES_PER_CALL),
                         "--anthropic-prompt-cache", "on" if request["anthropic_prompt_cache"] else "off"])
            if overrides:
                argv.extend(["--batch-size-for", ",".join(overrides)])
            if request["gate_reask_original_groups"]:
                argv.append("--gate-reask-original-groups")
        if request.get("seed") is not None:
            argv.extend(["--seed", str(request["seed"])])
        if request.get("compressed_models"):
            argv.extend(["--compressed-models",
                         ",".join(request["compressed_models"])])
        if request.get("label_cache"):
            # Live-only inside the driver: dry children never see the flag.
            argv.append("--label-cache")
        if request.get("test_mode") == "resample":
            argv.extend(["--test-mode", "resample"])
        if request.get("corrupt_labels"):
            # Protocol A label corruption — only threaded when nonzero so
            # clean runs keep a knob-free argv.
            argv.extend(["--corrupt-labels", str(request["corrupt_labels"]),
                         "--corrupt-mode", request.get("corrupt_mode") or "random"])
        if request.get("compliance_deweight") is False:
            argv.extend(["--compliance-deweight", "off"])
        if request.get("policy_version"):
            argv.extend(["--policy-version", request["policy_version"]])
        if request.get("live", True):
            argv.extend(["--live", "--allow-spend"])

        state: dict[str, Any] = {
            "job_id": job_id,
            "kind": "experiment",
            "experiment_id": None,  # backfilled from the driver's JSON trailer
            "run_id": None,
            "pid": None,
            "argv": argv,
            "started_at": utcnow_iso(),
            "finished_at": None,
            "returncode": None,
            "models": list(request["models"]),
            "demo": request.get("demo"),
            "area": area,
            "split": "dev_golden",
            "mode": "warm_start",
            "reasoning_effort": None,
            "local_reasoning": {},
            "policy_version": request.get("policy_version") or "",
            "policy_graph_version": "",
            "sample_manifest_path": "",
            "allow_spend": bool(request.get("allow_spend")),
            "allow_holdout": False,
            "limit": None,
            "sample_ids": None,
            "batch_size": None,
            "experiment_config": {
                key: request.get(key)
                for key in (
                    "seed", "k_max", "batch_n", "study_batch_n", "study_custom", "test_n", "max_changes",
                    "images_per_call", "anthropic_prompt_cache", "gate_reask_original_groups",
                    "single_rule", "drafter_images", "judge_prompt",
                    "max_anchors", "max_aligned_anchors", "epsilon",
                    "gate_objective", "gate_recall_tol", "gate_fpr_tol",
                    "gate_model", "gate_mode", "gate_persona", "drafter_model",
                    "drafter_context", "compressed_models", "label_cache",
                    "test_mode", "corrupt_labels", "corrupt_mode",
                    "compliance_deweight", "live", "holdout_final", "validation_final",
                )
            },
        }
        if "study_batch_n" in request:
            options = study.worker_options(request["study_batch_n"])
            state["experiment_config"].update(options)
            state["batch_size"] = options["batch_size"]
            state["mode"] = "cold_start"
            state["experiment_config"]["policy_version"] = request["policy_version"]
            state["experiment_config"]["split_fingerprint"] = (
                study.DIGIT_FINGERPRINT if area == MNIST_POLICY_AREA else study.ACTIVE_FINGERPRINT
            )
        return self._spawn_and_monitor(state, argv)

    def start_study_job(self, study: dict[str, Any], *, resume: str | None = None) -> dict[str, Any]:
        """Launch one agreed study, or go on with a stopped record of it. Its steps and
        models live in ``scripts/studies.json``, so the request only names the study."""
        from . import study as standard

        driver = Path(EXPERIMENT_DRIVER).with_name("run_study.py")
        argv = [_runner_python(self.repo_root), "-u", str(driver), "--study", study["id"],
                "--plans", str(standard.PLAN.parent), "--live", "--allow-spend"]
        if resume:
            argv.extend(["--resume", resume])
        for archive in EXPERIMENT_ARCHIVES:
            argv.extend(["--count-runs-in", str(archive)])
        state: dict[str, Any] = {
            "job_id": _job_id(), "kind": "study", "study": study["id"],
            "experiment_id": None, "run_id": None, "pid": None, "argv": argv,
            "started_at": utcnow_iso(), "finished_at": None, "returncode": None,
            "models": list(standard.PANEL), "area": None, "split": "dev_golden",
            "allow_spend": True, "allow_holdout": False, "sample_ids": None,
            "experiment_config": {"study": study["id"],
                                  "cap_usd": daily_limit.read(Path(self.repo_root) / "data")},
        }
        return self._spawn_and_monitor(state, argv)

    def _spawn_and_monitor(self, state: dict[str, Any], argv: list[str]) -> dict[str, Any]:
        job_id = state["job_id"]
        self._write_state(state)

        env = os.environ.copy()
        log_path = self._log_path(job_id)
        tail: deque[str] = deque(maxlen=200)
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(self.repo_root),
                env=env,
                shell=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            # Spawn failed (e.g. interpreter missing) before any process
            # existed. Remove the just-written state so we don't leak an
            # orphan job that liveness checks would later have to reap.
            self._state_path(job_id).unlink(missing_ok=True)
            raise APIError(
                500,
                "runner_spawn_failed",
                "Could not start the labeling worker. Check the server configuration.",
            ) from exc
        state["pid"] = proc.pid
        self._write_state(state)

        with self._lock:
            self._processes[job_id] = proc
            self._tails[job_id] = tail

        thread = threading.Thread(
            target=self._monitor_process,
            args=(job_id, proc, log_path, tail),
            name=f"rush-web-job-{job_id}",
            daemon=True,
        )
        thread.start()
        return state

    def _monitor_process(
        self,
        job_id: str,
        proc: subprocess.Popen,
        log_path: Path,
        tail: deque[str],
    ) -> None:
        output_parts: list[str] = []
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            stdout = proc.stdout
            if stdout is not None:
                for line in stdout:
                    log.write(line)
                    log.flush()
                    output_parts.append(line)
                    tail.append(line.rstrip("\n"))
            returncode = proc.wait()

        parsed = _last_json_object("".join(output_parts))
        run_id = parsed.get("run_id") if isinstance(parsed, dict) else None
        state = self._read_state(job_id)
        existing_status = str(state.get("status") or "").lower()
        was_canceled = existing_status == "canceled"
        if isinstance(run_id, str):
            state["run_id"] = run_id
        if isinstance(parsed, dict) and isinstance(parsed.get("experiment_id"), str):
            state["experiment_id"] = parsed["experiment_id"]
        state["finished_at"] = state.get("finished_at") or utcnow_iso()
        state["returncode"] = returncode
        manifest: dict[str, Any] = {}
        if isinstance(run_id, str):
            manifest = _read_json(self.runs_root / run_id / "run_manifest.json")
            if manifest.get("completed_with_errors") is not None:
                state["completed_with_errors"] = bool(manifest.get("completed_with_errors"))
            totals = manifest.get("totals", {}) if isinstance(manifest.get("totals"), dict) else {}
            if totals.get("errored_calls") is not None:
                state["errored_calls"] = int(totals.get("errored_calls") or 0)
        if was_canceled:
            state["status"] = "canceled"
            state["abort_reason"] = state.get("abort_reason") or "canceled by user"
        else:
            manifest_status = str(manifest.get("status") or "").lower()
            state["status"] = (
                "finished"
                if returncode == 0
                else ("failed" if manifest_status == "failed" else "aborted")
            )
            if returncode != 0:
                state["abort_reason"] = (
                    manifest.get("abort_reason")
                    or f"run subprocess exited with returncode {returncode}"
                )
        self._write_state(state)

        if returncode != 0:
            resolved_run_id = run_id if isinstance(run_id, str) else self._infer_run_id_for_job(state)
            if isinstance(resolved_run_id, str):
                abort_status = "canceled" if was_canceled else str(state.get("status") or "aborted")
                _finalize_manifest_aborted(
                    self.runs_root / resolved_run_id / "run_manifest.json",
                    finished_at=state["finished_at"],
                    reason=state["abort_reason"],
                    returncode=returncode,
                    status=abort_status,
                )

        if returncode == 0 and isinstance(run_id, str) and not was_canceled:
            run_dir = self.runs_root / run_id
            manifest = manifest or _read_json(run_dir / "run_manifest.json")
            if _manifest_is_completed(manifest):
                state["status"] = "scoring"
                state["scoring_started_at"] = utcnow_iso()
                self._write_state(state)
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"\n[web] auto-scoring run {run_id}\n")
                    log.flush()
                    try:
                        score_result = self.compute_now(run_id)
                        state["status"] = "completed"
                        state["scoring_finished_at"] = utcnow_iso()
                        state["scoring_result"] = score_result
                        log.write("[web] auto-scoring completed\n")
                    except Exception as exc:  # pragma: no cover - defensive job monitor path
                        state["status"] = "scoring_failed"
                        state["scoring_finished_at"] = utcnow_iso()
                        state["scoring_error"] = str(exc)
                        log.write("[web] auto-scoring failed:\n")
                        log.write(traceback.format_exc())
                    log.flush()
                self._write_state(state)
        with self._lock:
            self._processes.pop(job_id, None)

    def _job_states(self) -> list[dict[str, Any]]:
        states: list[dict[str, Any]] = []
        for path in sorted(self.jobs_root.glob("*.json")):
            state = _read_json(path)
            if state.get("job_id"):
                states.append(state)
        return states

    def _latest_experiment_child(self, state: dict[str, Any]) -> str | None:
        """Newest child labeling run of a live experiment job. Never persisted.

        An experiment spawns many children over its life (baseline test,
        per-cycle train + candidate test, holdout, benchmark), so unlike
        ``_infer_run_id_for_job`` this re-scans on every call and skips the
        split filter (holdout/benchmark children run on other splits). The
        newest manifest mtime is the pass currently labeling — or the pass
        that just finished while the driver drafts/gates in between.
        """
        if not self.runs_root.exists():
            return None
        requested_models = sorted(state.get("models") or [])
        requested_area = state.get("area")
        job_started = state.get("started_at") or ""
        candidates: list[tuple[float, str]] = []
        for run_dir in self.runs_root.iterdir():
            if not run_dir.is_dir() or run_dir.name.startswith(_ARCHIVE_PREFIX):
                continue
            manifest_path = run_dir / "run_manifest.json"
            if not manifest_path.exists():
                continue
            manifest = _read_json(manifest_path)
            run_id = manifest.get("run_id") or run_dir.name
            if not isinstance(run_id, str) or not RUN_ID_PATTERN.match(run_id):
                continue
            if requested_models and sorted(_manifest_models(manifest)) != requested_models:
                continue
            if requested_area and manifest.get("area") != requested_area:
                continue
            started_at = manifest.get("started_at") or ""
            if job_started and started_at and started_at < job_started:
                continue
            candidates.append((manifest_path.stat().st_mtime, run_id))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0][1]

    def _infer_run_id_for_job(self, state: dict[str, Any]) -> str | None:
        """Best-effort early run_id discovery while the runner is still live."""
        existing = state.get("run_id")
        if isinstance(existing, str):
            return existing
        # A study keeps its own list of passes. A guess could name a run of the other dataset's study.
        if state.get("kind") == "study" or not self.runs_root.exists():
            return None

        requested_models = sorted(state.get("models") or [])
        requested_split = state.get("split")
        requested_area = state.get("area")
        job_started = state.get("started_at") or ""
        candidates: list[tuple[float, str]] = []
        for run_dir in self.runs_root.iterdir():
            if not run_dir.is_dir() or run_dir.name.startswith(_ARCHIVE_PREFIX):
                continue
            manifest_path = run_dir / "run_manifest.json"
            if not manifest_path.exists():
                continue
            manifest = _read_json(manifest_path)
            run_id = manifest.get("run_id") or run_dir.name
            if not isinstance(run_id, str) or not RUN_ID_PATTERN.match(run_id):
                continue
            if requested_split and manifest.get("split") != requested_split:
                continue
            if requested_models and sorted(_manifest_models(manifest)) != requested_models:
                continue
            if requested_area and manifest.get("area") != requested_area:
                continue
            started_at = manifest.get("started_at") or ""
            if job_started and started_at and started_at < job_started:
                continue
            candidates.append((manifest_path.stat().st_mtime, run_id))

        if not candidates:
            return None
        candidates.sort(reverse=True)
        run_id = candidates[0][1]
        updated = dict(state)
        updated["run_id"] = run_id
        self._write_state(updated)
        return run_id

    def find_job(self, token: str) -> dict[str, Any] | None:
        if token.startswith("job-"):
            state = self._read_state(token)
            # An ended job was searched for when it ended. The study page asks for all jobs every few seconds.
            if state and not state.get("finished_at"):
                self._infer_run_id_for_job(state)
                state = self._read_state(token)
            return state or None
        for state in self._job_states():
            if state.get("run_id") == token:
                return state
        return None

    def resolve_run_id(self, token: str) -> str | None:
        if RUN_ID_PATTERN.match(token):
            return token
        state = self.find_job(token)
        if not state:
            return None
        run_id = state.get("run_id")
        if isinstance(run_id, str):
            return run_id
        return self._infer_run_id_for_job(state)

    def _finalize_dead_job(
        self,
        job_id: str,
        state: dict[str, Any],
        *,
        returncode: int | None = None,
        reason: str = "run subprocess is no longer alive",
        status: str = "aborted",
    ) -> None:
        if state.get("finished_at") or state.get("returncode") is not None:
            return
        finished_at = utcnow_iso()
        updated = dict(state)
        updated["finished_at"] = finished_at
        updated["returncode"] = -9 if returncode is None else returncode
        updated["status"] = status
        updated["abort_reason"] = reason
        run_id = updated.get("run_id")
        if not isinstance(run_id, str):
            run_id = self._infer_run_id_for_job(updated)
            if isinstance(run_id, str):
                updated["run_id"] = run_id
        self._write_state(updated)
        if isinstance(run_id, str):
            _finalize_manifest_aborted(
                self.runs_root / run_id / "run_manifest.json",
                finished_at=finished_at,
                reason=reason,
                returncode=updated["returncode"],
                status=status,
            )

    def _terminate_pid(self, pid: object, *, timeout: float = 5.0) -> int:
        try:
            pid_int = int(pid)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return -15
        if pid_int <= 0:
            return -15
        try:
            os.kill(pid_int, signal.SIGTERM)
        except ProcessLookupError:
            return -15
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not _process_is_alive(pid_int):
                return -15
            time.sleep(0.05)
        try:
            os.kill(pid_int, signal.SIGKILL)
        except ProcessLookupError:
            return -15
        return -9

    def _cancel_payload(
        self,
        token: str,
        state: dict[str, Any],
        *,
        status: str,
    ) -> dict[str, Any]:
        return {
            "run_id": state.get("run_id") or token,
            "job_id": state.get("job_id"),
            "running": False,
            "status": status,
        }

    def cancel_run(self, token: str) -> dict[str, Any]:
        state = self.find_job(token)
        if not state:
            raise APIError(404, "run_not_found", f"unknown run or job id: {token}")

        job_id = state["job_id"]
        if state.get("finished_at") or state.get("returncode") is not None:
            return self._cancel_payload(
                token,
                state,
                status=str(state.get("status") or "finished"),
            )

        returncode = -15
        # A study first waits for the reply that its drafter is writing, then closes its record.
        grace = 60.0 if state.get("kind") == "study" else 5.0
        with self._lock:
            proc = self._processes.get(job_id)
        if proc is not None and proc.poll() is None:
            self._finalize_dead_job(
                job_id,
                state,
                returncode=-15,
                reason="canceled by user",
                status="canceled",
            )
            proc.terminate()
            try:
                returncode = proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                proc.kill()
                returncode = proc.wait()
            with self._lock:
                self._processes.pop(job_id, None)
        else:
            refreshed = self._read_state(job_id) or state
            pid = refreshed.get("pid")
            if _process_is_alive(pid):
                returncode = self._terminate_pid(pid, timeout=grace)

        refreshed = self._read_state(job_id) or state
        self._finalize_dead_job(
            job_id,
            refreshed,
            returncode=returncode,
            reason="canceled by user",
            status="canceled",
        )
        canceled = self._read_state(job_id) or refreshed
        return self._cancel_payload(token, canceled, status="canceled")

    def is_job_running(self, token: str) -> bool:
        state = self.find_job(token)
        if not state:
            return False
        job_id = state["job_id"]
        with self._lock:
            proc = self._processes.get(job_id)
        if proc is not None:
            returncode = proc.poll()
            if returncode is None:
                return True
            if returncode != 0:
                self._finalize_dead_job(
                    job_id,
                    state,
                    returncode=returncode,
                    reason=f"run subprocess exited with returncode {returncode}",
                )
            return False
        refreshed = self._read_state(job_id)
        if refreshed.get("returncode") is not None or refreshed.get("finished_at"):
            return False
        if _process_is_alive(refreshed.get("pid")):
            return True
        self._finalize_dead_job(job_id, refreshed)
        return False

    def log_tail(self, token: str, *, n: int = 40) -> list[str]:
        state = self.find_job(token)
        if not state:
            return []
        job_id = state["job_id"]
        with self._lock:
            tail = self._tails.get(job_id)
            if tail:
                return list(tail)[-n:]
        path = self._log_path(job_id)
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n:]

    def list_runs(self) -> list[dict[str, Any]]:
        # The first list after a start reads every manifest. A page asks for it in several forms at once, so one
        # of them reads, and the others find what it has read.
        with self._listing:
            return self._list_runs()

    def _list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        if not self.runs_root.exists():
            return runs
        # Read once, not for every run.
        jobs: dict[str, str] = {}
        for state in self._job_states():
            jobs.setdefault(str(state.get("run_id")), state["job_id"])
        for run_dir in self.runs_root.iterdir():
            if not run_dir.is_dir() or run_dir.name.startswith(_ARCHIVE_PREFIX):
                continue
            manifest_path = run_dir / "run_manifest.json"
            if not manifest_path.exists():
                continue
            facts = _manifest_facts(manifest_path, manifest_path.stat().st_mtime_ns)
            run_id = facts["run_id"]
            if not isinstance(run_id, str) or is_closed_run(self.repo_root, run_dir):
                continue
            runs.append(
                {
                    **facts,
                    "scoring_done": _scoring_done(run_dir),
                    "running": run_id in jobs and self.is_job_running(jobs[run_id]),
                    "model_speed_summary": _read_model_speed_summary(run_dir),
                }
            )
        return sorted(runs, key=lambda row: row.get("started_at") or "", reverse=True)

    def list_jobs(self, *, running_only: bool = False) -> list[dict[str, Any]]:
        """Job-level view (experiments included) — lifecycle state per job.

        The loop view uses this after a page reload to re-attach its live
        labeling card + Cancel button to an in-flight experiment: run dirs
        alone can't say which JOB owns the currently-labeling child.
        """
        out: list[dict[str, Any]] = []
        if not self.jobs_root.exists():
            return out
        for path in sorted(self.jobs_root.glob("job-*.json")):
            job_id = str(_read_json(path).get("job_id") or path.stem)
            # is_job_running may finalize a dead job (rewrites the file); read
            # the state AFTER so status/finished_at reflect that reconciliation.
            running = self.is_job_running(job_id)
            if running_only and not running:
                continue
            state = _read_json(path)
            out.append(
                {
                    "job_id": job_id,
                    "kind": state.get("kind") or "run",
                    "study": state.get("study"),
                    "run_id": state.get("run_id"),
                    "experiment_id": state.get("experiment_id"),
                    "area": state.get("area"),
                    "models": state.get("models") or [],
                    "status": state.get("status"),
                    "running": running,
                    "started_at": state.get("started_at"),
                    "finished_at": state.get("finished_at"),
                }
            )
        out.sort(key=lambda row: str(row.get("started_at") or ""), reverse=True)
        return out

    def status(self, token: str) -> dict[str, Any]:
        state = self.find_job(token)
        run_id = self.resolve_run_id(token)
        # An experiment job spans many child labeling runs; the pinned run_id
        # is only the FIRST child discovered, so a live status would keep
        # reporting a pass that finished minutes ago (the bar fills at cycle 0
        # and never moves again). While the driver is alive, re-resolve to the
        # newest child so the card tracks the pass that is labeling right now.
        if (
            state is not None
            and str(state.get("kind") or "") in ("experiment", "study")
            and self.is_job_running(str(state.get("job_id") or token))
        ):
            live_child = self._latest_experiment_child(state)
            if live_child:
                run_id = live_child
        manifest: dict[str, Any] = {}
        run_dir: Path | None = None
        if run_id:
            run_dir = self.runs_root / run_id
            manifest = _read_json(run_dir / "run_manifest.json")
        elif state is None:
            raise APIError(404, "run_not_found", f"unknown run or job id: {token}")

        totals = manifest.get("totals", {}) if manifest else {}
        expected = int(totals.get("expected_calls") or 0)
        votes_path = run_dir / "label_votes.jsonl" if run_dir else None
        completed = _count_jsonl_lines(votes_path) if votes_path else 0
        running_cost_usd_estimate = _sum_jsonl_cost(votes_path) if votes_path else 0.0
        errored = int(totals.get("errored_calls") or 0)
        running = self.is_job_running(token) or (bool(run_id) and self.is_job_running(run_id))
        finished_at = manifest.get("finished_at") or (state or {}).get("finished_at")
        started_at = manifest.get("started_at") or (state or {}).get("started_at")
        progress = (completed / expected) if expected else 0.0
        elapsed_seconds = _elapsed_seconds(started_at, finished_at if not running else None)
        model_ids = _manifest_models(manifest) or list((state or {}).get("models") or [])
        # Prefer the durable finalize-time summary; while the run is still in
        # progress (no finalized artifact yet), compute a LIVE summary from the
        # partial llm_outputs.jsonl so tokens/sec + images/min populate live.
        speed_summary = _read_model_speed_summary(run_dir) if run_dir else None
        if speed_summary is None:
            live_models = _live_model_speed_summary(run_dir)
            if live_models:
                speed_summary = {
                    "run_id": run_id or token,
                    "generated_at": utcnow_iso(),
                    "live": True,
                    "models": live_models,
                }
        per_model = _per_model_rollup(
            votes_path,
            model_ids,
            elapsed_seconds,
            expected,
            _summary_rows(speed_summary),
        )
        manifest_cost = manifest.get("cost") if isinstance(manifest.get("cost"), dict) else None
        recorded_cost = (
            manifest_cost.get("total_cost_usd") if manifest_cost else None
        )

        return {
            "run_id": run_id or token,
            "job_id": (state or {}).get("job_id"),
            "running": running,
            "started_at": started_at,
            "finished_at": finished_at,
            "expected_calls": expected,
            "completed_calls": completed,
            "errored_calls": errored,
            "progress": progress,
            "elapsed_seconds": elapsed_seconds,
            "per_model": per_model,
            "running_cost_usd_estimate": running_cost_usd_estimate,
            "cost": manifest_cost,
            "recorded_cost_usd": recorded_cost,
            "status": manifest.get("status") or (state or {}).get("status"),
            "completed_with_errors": bool(
                manifest.get("completed_with_errors")
                or (state or {}).get("completed_with_errors")
            ),
            "model_speed_summary": speed_summary,
            "scoring_done": bool(run_dir and _scoring_done(run_dir)),
            "returncode": (state or {}).get("returncode"),
            "log_tail": self.log_tail(token),
        }

    def compute_now(self, token: str) -> dict[str, Any]:
        run_id = self.resolve_run_id(token)
        if not run_id:
            raise APIError(404, "run_not_found", f"unknown run or unresolved job id: {token}")
        run_dir = self.runs_root / run_id
        if not (run_dir / "run_manifest.json").exists():
            raise APIError(404, "run_not_found", f"run not found: {run_id}")
        try:
            return run_scoring(run_id, self.repo_root, runs_root=self.runs_root)
        except FileNotFoundError as exc:
            raise APIError(404, "run_not_found", str(exc)) from exc
        except Exception as exc:
            raise APIError(500, "score_failed", str(exc)) from exc

    def score(self, token: str) -> dict[str, Any]:
        """Backward-compatible alias for older Score now buttons."""
        return self.compute_now(token)
