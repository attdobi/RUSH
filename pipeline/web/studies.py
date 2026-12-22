"""Agreed studies that start from the site. The server owns every setting."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from pipeline.experiment.split_plan import load_split_plan

from . import run_registry, study as standard
from ._safety import APIError

_STUDY_ID = re.compile(r"study-\d{8}T\d{6}-[0-9a-f]{6}")


def definitions() -> list[dict[str, Any]]:
    path = Path(run_registry.EXPERIMENT_DRIVER).with_name("studies.json")
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    return json.loads(path.read_text(encoding="utf-8"))["studies"]


def ready(study: dict[str, Any]) -> bool:
    """The private plans and manifests this study reads are on this computer."""
    folder = standard.PLAN.parent
    try:
        plans = [load_split_plan(folder / name) for name in {s["plan"] for s in study["steps"]}]
        return all(plan.get("development_only") is True and (folder / str(plan["manifest"])).is_file()
                   for plan in plans)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _running(registry: Any) -> bool:
    return any(job["kind"] in ("study", "experiment") for job in registry.list_jobs(running_only=True))


def records(repo_root: Path, *, running: bool) -> list[dict[str, Any]]:
    """Paid studies, newest first. Rehearsals stay out."""
    out = []
    for path in sorted((Path(repo_root) / "data/studies").glob("study-*/study.json"), reverse=True):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not _STUDY_ID.fullmatch(path.parent.name) or not state.get("live"):
            continue
        if state["status"] == "running" and not running:
            # The worker was killed before it could close its record.
            state.update(status="stopped", stop_reason="worker_ended")
        out.append(state)
    return out


def overview(repo_root: Path, registry: Any) -> dict[str, Any]:
    running = _running(registry)
    return {
        "running": running,
        "studies": [{**{key: study[key] for key in ("id", "title", "asks", "cap_usd", "estimate_usd")},
                     "steps": [step["title"] for step in study["steps"]], "ready": ready(study)}
                    for study in definitions()],
        "records": records(repo_root, running=running),
    }


def start(body: dict[str, Any], registry: Any) -> dict[str, Any]:
    """The request names a study and accepts its cap. Nothing else is read."""
    study = next((s for s in definitions() if s["id"] == body.get("study")), None)
    if study is None:
        raise APIError(400, "validation_error", "Unknown study.", details={"field": "study"})
    if body.get("allow_spend") is not True:
        raise APIError(402, "spend_not_allowed", "This study spends money. Confirm the cap first.",
                       details={"field": "allow_spend"})
    if not ready(study):
        raise APIError(409, "study_not_ready", "The images for this study are not in place yet.")
    if _running(registry):
        raise APIError(409, "run_in_flight", "Another experiment is running. Wait for it to finish.")
    return registry.start_study_job(study)
