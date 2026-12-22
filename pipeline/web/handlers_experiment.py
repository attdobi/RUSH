"""API handlers for the experiment crank (seeded PPO policy-iteration runs).

File-based like the rest of the web layer: everything is served from the
portable ``data/experiments/<id>/experiment.json`` the driver rewrites
atomically — a fresh clone demos with no database. SME gate reviews are the
one write path; they update the JSON and best-effort mirror to Postgres
(``rush.gate_review``) as future RLHF data for the critic agent.

Endpoints (dispatched from handlers_runs.handle_api):
    GET  /api/experiments                     — newest-first summaries
    GET  /api/experiments/{id}                — full state (the UI poll target)
    POST /api/experiments/start               — spawn run_experiment.py (registry job)
    POST /api/experiments/{id}/review         — {k, verdict, reviewer?, comment?}
    GET  /api/adjudication[?area=...]         — cross-run SME re-adjudication queue
    GET  /api/area-stats[?demo=|area=]        — the area's manifest split sizes
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from pipeline import experiment as exp

from ._safety import APIError
from . import policy_origins, study
from .run_spend import run_spend


# A run whose record still says running can be one that stopped without
# finishing: its job died with the server, or a command-line run was killed.
# Mark a run stalled if its server job is no longer alive. For runs without
# a known server job, use STALL_AFTER_S seconds without a record update.
LIVE_STATUSES = ("running", "open")
STALL_AFTER_S = 2 * 3600


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def last_activity_at(state: Mapping[str, Any]) -> str | None:
    """The newest time stamp in a run record (run level and every cycle)."""
    stamps: list[Any] = [state.get("updated_at"), state.get("started_at")]
    for cycle in state.get("cycles") or []:
        if isinstance(cycle, Mapping):
            stamps += [cycle.get("closed_at"), cycle.get("started_at")]
    parsed = [(when, raw) for raw in stamps if (when := _parse_utc(raw)) is not None]
    return max(parsed)[1] if parsed else None


def annotate_liveness(
    entry: dict[str, Any],
    state: Mapping[str, Any],
    jobs: Iterable[Mapping[str, Any]] | None,
    *,
    now: datetime | None = None,
) -> None:
    """Add ``last_activity_at`` and ``stalled`` to a run that says it is running."""
    if entry.get("status") not in LIVE_STATUSES:
        return
    last = last_activity_at(state)
    entry["last_activity_at"] = last
    exp_id = entry.get("experiment_id") or state.get("experiment_id")
    job = next((j for j in (jobs or []) if j.get("experiment_id") == exp_id), None)
    if job is not None:
        entry["stalled"] = not bool(job.get("running"))
        if entry["stalled"]:
            _count_closed_cycles(entry, state)
        return
    when = _parse_utc(last)
    now = now or datetime.now(timezone.utc)
    entry["stalled"] = when is None or (now - when).total_seconds() > STALL_AFTER_S
    if entry["stalled"]:
        _count_closed_cycles(entry, state)


def _count_closed_cycles(entry: dict[str, Any], state: Mapping[str, Any]) -> None:
    """A stalled run's open cycle never tried its edit: count only the cycles that closed."""
    if "cycles_done" not in entry:
        return
    cycles = state.get("cycles") or []
    entry["cycles_done"] = sum(
        1 for c in cycles
        if isinstance(c, Mapping) and isinstance(c.get("k"), int) and c["k"] >= 1
        and c.get("status") not in ("open", "stopped")
    )


def handle_list_experiments(
    repo_root: Path | str,
    jobs_fn: Callable[[], Iterable[Mapping[str, Any]]] | None = None,
) -> tuple[int, dict[str, Any]]:
    entries = exp.list_experiments(repo_root)
    live = [e for e in entries if e.get("status") in LIVE_STATUSES]
    if live:
        jobs = list(jobs_fn()) if jobs_fn else []
        for entry in live:
            try:
                state = exp.load_state(repo_root, str(entry.get("experiment_id")))
            except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError):
                state = entry
            annotate_liveness(entry, state, jobs)
    archived = policy_origins.archived_runs(repo_root)
    for entry in entries:
        entry["archived"] = entry["experiment_id"] in archived
    return 200, {"experiments": entries}


def _genai_manifests_dir() -> Path:
    from pipeline.io_paths import REPO_ROOT

    return REPO_ROOT / "data" / "images" / "genai-classification" / "manifests"


def _genai_mint_marker() -> Path:
    return _genai_manifests_dir() / ".mint_in_progress.json"


def _mint_status() -> dict[str, Any] | None:
    """The in-flight split mint, or None. A dead pid clears the marker."""
    import json as _json
    import os as _os

    marker = _genai_mint_marker()
    if not marker.exists():
        return None
    try:
        info = _json.loads(marker.read_text(encoding="utf-8"))
        pid = int(info.get("pid") or 0)
        _os.kill(pid, 0)  # signal 0: existence probe only
        return info
    except (ValueError, TypeError, _json.JSONDecodeError, ProcessLookupError):
        marker.unlink(missing_ok=True)
        return None
    except PermissionError:
        # Pid exists but is another user's — treat as alive to stay safe.
        return info


def handle_mint_splits(
    repo_root: Path | str, body: dict[str, Any] | None, registry: Any
) -> tuple[int, dict[str, Any]]:
    """POST /api/genai/splits/mint — re-mint the GenAI split manifests.

    Runs ``scripts/sample_genai_gold_sets.py --seed S --n-dev D --n-holdout H
    --n-validation V --force`` detached (hashing the 20k-image tree takes a
    minute or two); the UI polls /api/area-stats until ``mint_running`` clears
    and the split sizes land. GenAI-only by design: MNIST's splits are
    committed; GenAI's are minted per machine — the SEED is the alignment
    contract between machines, which is exactly why it is user-visible.

    Guards: the source tree must exist (nothing to sample otherwise), no
    labeling/experiment job may be running (re-assigning splits under a live
    run corrupts its premise), and one mint at a time.
    """
    import subprocess
    import sys as _sys

    from pipeline.io_paths import _genai_source_tree_has_images
    from pipeline.web.run_registry import utcnow_iso

    body = body or {}

    def _int_field(name: str, default: int, lo: int, hi: int) -> int:
        raw = body.get(name, default)
        if raw is None:
            raw = default
        if not isinstance(raw, int) or isinstance(raw, bool) or not lo <= raw <= hi:
            raise APIError(400, "validation_error",
                           f"{name} must be an integer in [{lo}, {hi}]",
                           details={"field": name})
        return raw

    seed = _int_field("seed", 20260510, 0, 2**32 - 1)
    n_dev = _int_field("n_dev", 2000, 10, 10000)
    n_holdout = _int_field("n_holdout", 1000, 10, 10000)
    n_validation = _int_field("n_validation", 200, 0, 10000)

    if not _genai_source_tree_has_images():
        raise APIError(
            409, "source_tree_missing",
            "the GenAI source-datasets tree has no images on this machine — "
            "splits can only be minted where the data lives",
        )
    running = registry.list_jobs(running_only=True) if registry is not None else []
    if running:
        raise APIError(
            409, "run_in_flight",
            "a labeling/experiment job is running — re-assigning splits under "
            "a live run would corrupt it; wait or cancel first",
        )
    if _mint_status() is not None:
        raise APIError(409, "mint_in_progress", "a split mint is already running")

    root = Path(repo_root)
    venv_python = root / ".venv" / "bin" / "python"
    python = str(venv_python) if venv_python.exists() else _sys.executable
    argv = [
        python, "scripts/sample_genai_gold_sets.py",
        "--seed", str(seed),
        "--n-dev", str(n_dev),
        "--n-holdout", str(n_holdout),
        "--n-validation", str(n_validation),
        "--force",
    ]
    manifests_dir = _genai_manifests_dir()
    manifests_dir.mkdir(parents=True, exist_ok=True)
    log_path = manifests_dir / ".mint.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(argv, cwd=str(root), stdout=log, stderr=log)
    params = {"seed": seed, "n_dev": n_dev, "n_holdout": n_holdout,
              "n_validation": n_validation}
    _genai_mint_marker().write_text(
        json.dumps({"pid": proc.pid, "started_at": utcnow_iso(), **params}),
        encoding="utf-8",
    )
    return 202, {"status": "minting", **params}


def handle_area_stats(
    query: dict[str, list[str]] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Split sizes of the active area's manifest, for demo-aware form sizing.

    The run form sizes training and validation from the dev_golden pool.
    The benchmark stays closed in the launcher. Counts reflect
    whichever manifest :func:`genai_manifest_default` resolves on THIS host —
    portable sample on sparse clones, the full manifest where the source
    image tree exists.
    """
    from pipeline.io_paths import (
        MNIST_SAMPLE_MANIFEST,
        REPO_ROOT,
        genai_manifest_default,
    )
    from pipeline.manifest import load_records

    from .demo_area import MNIST_POLICY_AREA, area_from_query

    try:
        area = area_from_query(query or {})
    except ValueError as exc:
        raise APIError(400, "validation_error", str(exc)) from exc
    manifest = (
        MNIST_SAMPLE_MANIFEST if area == MNIST_POLICY_AREA else genai_manifest_default()
    )
    splits: dict[str, int] = {"dev_golden": 0, "holdout": 0, "validation": 0}
    try:
        for record in load_records(manifest):
            if record.split in splits:
                splits[record.split] += 1
    except (OSError, ValueError) as exc:
        raise APIError(503, "manifest_unavailable",
                       f"cannot read the {area} manifest: {exc}") from exc
    # The sampling seed is the cross-machine alignment contract for minted
    # (GenAI) splits — surface it so the UI can display and re-mint with it.
    sampling_seed: int | None = None
    if area != MNIST_POLICY_AREA:
        summary_path = _genai_manifests_dir() / "sampling_summary.json"
        try:
            sampling_seed = json.loads(summary_path.read_text(encoding="utf-8")).get("seed")
        except (OSError, ValueError):
            sampling_seed = None
    from .run_registry import EXPERIMENT_ARCHIVES

    return 200, {
        "area": area,
        "next_run_number": exp.next_run_number(REPO_ROOT, area, also_count=EXPERIMENT_ARCHIVES),
        "manifest": _public_manifest_path(manifest, REPO_ROOT),
        "splits": splits,
        "study_schedules": list(study.schedules(area)),
        "default_gate_objective": exp.DEFAULT_GATE_OBJECTIVE,
        "default_gate_recall_tol": exp.DEFAULT_GATE_RECALL_TOL,
        "default_gate_fpr_tol": exp.DEFAULT_GATE_FPR_TOL,
        "total": sum(splits.values()),
        "sampling_seed": sampling_seed,
        "mint_running": (area != MNIST_POLICY_AREA) and _mint_status() is not None,
    }


def _public_manifest_path(manifest: Path, repo_root: Path) -> str:
    """Name a manifest for a public response without the host's folders.

    The site is public, so a response never carries an absolute path. Inside
    the repository the path is given relative to its root; anywhere else only
    the file name is kept.
    """
    resolved = Path(manifest).resolve()
    try:
        return resolved.relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return resolved.name


def handle_get_experiment(
    repo_root: Path | str,
    experiment_id: str,
    jobs_fn: Callable[[], Iterable[Mapping[str, Any]]] | None = None,
) -> tuple[int, dict[str, Any]]:
    try:
        exp.validate_experiment_id(experiment_id)
    except ValueError as excinfo:
        raise APIError(400, "validation_error", str(excinfo)) from excinfo
    try:
        state = exp.load_state(repo_root, experiment_id)
    except FileNotFoundError as excinfo:
        raise APIError(
            404, "not_found", f"unknown experiment: {experiment_id}"
        ) from excinfo
    if state.get("status") in LIVE_STATUSES:
        annotate_liveness(state, state, list(jobs_fn()) if jobs_fn else [])
    folder = exp.experiment_dir(repo_root, experiment_id)
    return 200, {**state, "spend": run_spend(repo_root, folder, state)}


def handle_adjudication_queue(
    repo_root: Path | str, query: dict[str, list[str]] | None = None
) -> tuple[int, dict[str, Any]]:
    """The running cross-run list of items flagged for SME re-adjudication,
    aggregated at read time from every experiment.json (dry runs excluded —
    their deterministic fake votes are not human work)."""
    area = ((query or {}).get("area") or [""])[0].strip() or None
    return 200, _queue(repo_root, area)


def _queue(repo_root: Path | str, area: str | None) -> dict[str, Any]:
    """The queue, with the items that only archived runs flagged marked as such."""
    queue = exp.aggregate_readjudication(repo_root, area=area)
    archived = policy_origins.archived_runs(repo_root)
    for item in queue["items"]:
        item["archived"] = all(run["experiment_id"] in archived for run in item["runs"])
    return queue


def handle_adjudication_review(
    repo_root: Path | str, body: dict[str, Any] | None
) -> tuple[int, dict[str, Any]]:
    """Record an SME's confirm / overturn / uncertain verdict on a queue item,
    then return the refreshed queue for the item's area."""
    body = body or {}
    area = str(body.get("area") or "").strip()
    key = str(body.get("key") or "").strip()
    verdict = str(body.get("verdict") or "").strip()
    if not area or not key:
        raise APIError(400, "validation_error", "area and key are required",
                       details={"field": "key" if area else "area"})
    if verdict not in exp.VERDICTS:
        raise APIError(400, "validation_error",
                       "verdict must be one of: " + ", ".join(exp.VERDICTS),
                       details={"field": "verdict"})
    new_label = body.get("new_label")
    if verdict == "overturn" and not str(new_label or "").strip():
        raise APIError(400, "validation_error", "overturn requires a new_label",
                       details={"field": "new_label"})
    try:
        record = exp.record_adjudication(
            repo_root, area=area, key=key,
            image_id=str(body.get("image_id") or "") or None,
            verdict=verdict, prior_truth=str(body.get("prior_truth") or "") or None,
            new_label=str(new_label or "") or None,
            reviewer=str(body.get("reviewer") or "sme"),
            comment=str(body.get("comment") or ""),
        )
    except ValueError as excinfo:
        raise APIError(400, "validation_error", str(excinfo)) from excinfo
    return 200, {"recorded": record,
                 "queue": _queue(repo_root, area)}


def handle_gate_review(
    repo_root: Path | str, experiment_id: str, body: dict[str, Any] | None
) -> tuple[int, dict[str, Any]]:
    body = body or {}
    try:
        exp.validate_experiment_id(experiment_id)
    except ValueError as excinfo:
        raise APIError(400, "validation_error", str(excinfo)) from excinfo
    k = body.get("k")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise APIError(
            400, "validation_error", "k must be a positive integer",
            details={"field": "k"},
        )
    verdict = str(body.get("verdict") or "")
    reviewer = str(body.get("reviewer") or "sme")[:80]
    comment = str(body.get("comment") or "")[:2000]
    try:
        review = exp.record_gate_review(
            repo_root, experiment_id, k,
            verdict=verdict, reviewer=reviewer, comment=comment,
        )
    except FileNotFoundError as excinfo:
        raise APIError(
            404, "not_found", f"unknown experiment: {experiment_id}"
        ) from excinfo
    except KeyError as excinfo:
        raise APIError(404, "not_found", str(excinfo)) from excinfo
    except ValueError as excinfo:
        raise APIError(400, "validation_error", str(excinfo)) from excinfo
    return 200, {"experiment_id": experiment_id, "k": k, "review": review}
