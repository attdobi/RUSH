"""Agreed studies that start from the site. The server owns every setting."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

from pipeline.experiment.split_plan import load_split_plan

from . import run_registry, study as standard
from ._safety import APIError

_STUDY_ID = re.compile(r"study-\d{8}T\d{6}-[0-9a-f]{6}")
# With less than this left of its cap, a stopped study cannot finish another step.
_MIN_LEFT_USD = 0.05
# What a direct reading shows. Everything else in its files stays private.
_READING_FIELDS = (
    "run_id", "status", "started_at", "finished_at", "git_commit", "area", "api", "provider_model",
    "price_input_per_mtok_usd", "split_plan_fingerprint", "question", "input_text", "plain_rule",
    "calls", "unpriced_calls", "cost_usd", "known_cost_usd", "wall_s", "pricing_note",
)
_ANSWER_FIELDS = ("image_id", "truth", "confidence", "probabilities", "input_tokens", "cost_usd",
                  "latency_ms", "at")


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


def _resumable(study: dict[str, Any], found: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The study's newest record, if it stopped early with money left."""
    newest = next((state for state in found if state["study"] == study["id"]), None)
    if newest is None or newest["status"] != "stopped":
        return None
    left = round(newest["cap_usd"] - newest["cost_usd_total"], 2)
    return {"study_id": newest["study_id"], "left_usd": left} if left >= _MIN_LEFT_USD else None


def overview(repo_root: Path, registry: Any) -> dict[str, Any]:
    running = _running(registry)
    found = records(repo_root, running=running)
    return {
        "running": running,
        "studies": [{**{key: study[key] for key in ("id", "title", "asks", "cap_usd", "estimate_usd")},
                     "steps": [step["title"] for step in study["steps"]], "ready": ready(study),
                     "resume": _resumable(study, found)}
                    for study in definitions()],
        "records": found,
    }


@lru_cache(maxsize=4)
def _image_paths(manifest: Path, _mtime_ns: int) -> dict[str, str]:
    rows = map(json.loads, manifest.read_text(encoding="utf-8").splitlines())
    return {row["sample_id"]: row["repo_rel_path"] for row in rows}


def reading(repo_root: Path, token: str) -> dict[str, Any]:
    """One direct reading of a listed study: its question, settings and every answer.

    Only validation images are listed. The call log is complete even when the
    reading was canceled before it could write its summary.
    """
    listed = {item["id"] for state in records(repo_root, running=True) for step in state["steps"]
              for part in (step, *step.get("earlier_tries", []))
              for item in part["records"] if item["kind"] == "direct"}
    folder = Path(repo_root) / "data/zero-shot" / token
    if token not in listed or not (folder / "calls.jsonl").is_file():
        raise APIError(404, "not_found", "Unknown reading.")
    run = (json.loads((folder / "run.json").read_text(encoding="utf-8"))
           if (folder / "run.json").is_file() else {"run_id": token, "status": "canceled"})
    manifest = standard.PLAN.parent / Path(str(run.get("manifest"))).name
    paths = _image_paths(manifest, manifest.stat().st_mtime_ns) if manifest.is_file() else {}
    answers = []
    for line in (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines():
        call = json.loads(line)
        if call["set"] == "validation":
            answers.append({**{key: call.get(key) for key in _ANSWER_FIELDS},
                            "answer": call["pred_plain_rule"], "error": call.get("error"),
                            "repo_rel_path": paths.get(call["image_id"])})
    return {**{key: run.get(key) for key in _READING_FIELDS},
            "scores": (run.get("scores") or {}).get("validation"),
            "answers": sorted(answers, key=lambda row: row["image_id"])}


def start(body: dict[str, Any], registry: Any) -> dict[str, Any]:
    """The request names a study and accepts its cap. With ``resume`` it also names
    the stopped record to go on with. Nothing else is read."""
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
    resume = body.get("resume")
    if resume is not None:
        stopped = _resumable(study, records(registry.repo_root, running=False))
        if stopped is None or stopped["study_id"] != resume:
            raise APIError(409, "not_resumable", "This run cannot go on. Start the study again instead.",
                           details={"field": "resume"})
    return registry.start_study_job(study, resume=resume)
