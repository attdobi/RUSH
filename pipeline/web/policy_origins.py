"""Which run made each policy version, read from the run records.

Pages name a graph by its run and by how many rules it had learned, never by the version number.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any


@lru_cache(maxsize=512)
def _run(path: Path, _mtime_ns: int) -> dict[str, Any] | None:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {"id": path.parent.name, "area": state.get("area"), "base": state.get("base_version"),
            "kept": [cycle["new_version"] for cycle in state.get("cycles") or []
                     if cycle.get("status") == "accepted" and cycle.get("new_version")],
            "started_at": str(state.get("started_at") or "")}


def made_by(repo_root: Path | str, area: str) -> dict[str, dict[str, Any]]:
    """Version -> its run, the policy that run began with, and which of the run's kept changes it is.
    When two runs used one number, the version on disk is the newer run's."""
    found = [_run(path, path.stat().st_mtime_ns)
             for path in (Path(repo_root) / "data/experiments").glob("exp-*/experiment.json")]
    runs = sorted((run for run in found if run and run["area"] == area), key=lambda run: run["started_at"])
    return {version: {"run": run["id"], "from": run["base"], "change": place, "of": len(run["kept"])}
            for run in runs for place, version in enumerate(run["kept"], 1)}
