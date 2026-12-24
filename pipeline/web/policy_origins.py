"""Which run made each policy version, read from the run records.

Pages name a graph by its run and by how many rules it had learned, never by the version number.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any


def _answers(cycle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Image -> what the judges had answered when the iteration began, where they gave one answer."""
    out = {}
    for image in [*(cycle.get("anchors") or []), *(cycle.get("aligned_anchors") or [])]:
        votes = [vote for vote in image.get("votes") or [] if vote.get("label") not in (None, "")]
        if image.get("image_id") and votes and len({vote["label"] for vote in votes}) == 1:
            sure = votes[0].get("confidence") if len(votes) == 1 else None
            out[image["image_id"]] = {"read": str(votes[0]["label"]), **({"sure": sure} if sure is not None else {})}
    return out


@lru_cache(maxsize=512)
def _run(path: Path, _mtime_ns: int) -> dict[str, Any] | None:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {"id": path.parent.name, "area": state.get("area"), "base": state.get("base_version"),
            "kept": [cycle["new_version"] for cycle in state.get("cycles") or []
                     if cycle.get("status") == "accepted" and cycle.get("new_version")],
            "read": {rule["node_id"]: _answers(cycle) for cycle in state.get("cycles") or [] if cycle.get("status") == "accepted"
                     for rule in cycle.get("learned") or [] if rule.get("node_id") and rule.get("change") == "added"},
            "started_at": str(state.get("started_at") or "")}


def _runs(repo_root: Path | str, area: str) -> list[dict[str, Any]]:
    """The runs of an area, oldest first."""
    found = [_run(path, path.stat().st_mtime_ns)
             for path in (Path(repo_root) / "data/experiments").glob("exp-*/experiment.json")]
    return sorted((run for run in found if run and run["area"] == area), key=lambda run: run["started_at"])


def made_by(repo_root: Path | str, area: str) -> dict[str, dict[str, Any]]:
    """Version -> its run, the policy that run began with, and which of the run's kept changes it is.
    When two runs used one number, the version on disk is the newer run's."""
    return {version: {"run": run["id"], "from": run["base"], "change": place, "of": len(run["kept"])}
            for run in _runs(repo_root, area) for place, version in enumerate(run["kept"], 1)}


def read_before(repo_root: Path | str, area: str, version: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Rule -> image -> how the judge had read it when the run that made this version took it in."""
    return next((run["read"] for run in reversed(_runs(repo_root, area)) if version in run["kept"]), {})


def run_with(repo_root: Path | str, area: str, version: str) -> str | None:
    """The run that made this version, else the newest one that began with it."""
    runs = _runs(repo_root, area)[::-1]
    return next((run["id"] for made in (True, False) for run in runs
                 if (version in run["kept"] if made else version == run["base"])), None)
