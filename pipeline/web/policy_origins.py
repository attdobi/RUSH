"""Where each policy version came from, read from the runs that kept it.

A version or run is archived when it goes back to the graph written by hand. Later runs begin with
the question alone and have to learn every rule themselves.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

COLD_START = "v0.0"
_BY_HAND = re.compile(r"v0\.[1-9]\d*")


@lru_cache(maxsize=512)
def _run(path: Path, _mtime_ns: int) -> dict[str, Any] | None:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {"id": path.parent.name, "area": state.get("area"), "base": str(state.get("base_version") or ""),
            "kept": [cycle["new_version"] for cycle in state.get("cycles") or []
                     if cycle.get("status") == "accepted" and cycle.get("new_version")],
            "started_at": str(state.get("started_at") or ""),
            "finished": state.get("status") == "completed" and not state.get("dry_run")}


def _runs(repo_root: Path | str) -> list[dict[str, Any]]:
    """Every graph run, oldest first."""
    found = [_run(path, path.stat().st_mtime_ns)
             for path in (Path(repo_root) / "data/experiments").glob("exp-*/experiment.json")]
    return sorted(filter(None, found), key=lambda run: run["started_at"])


def _by_hand(version: str, parents: dict[str, str]) -> bool:
    seen = set()
    while version in parents and version not in seen:
        seen.add(version)
        version = parents[version]
    return bool(_BY_HAND.fullmatch(version))


def _parents(runs: list[dict[str, Any]], area: str) -> dict[str, str]:
    """The version each kept version was grown from. When two runs used one number, the version
    on disk is the newer run's."""
    parents: dict[str, str] = {}
    for run in runs:
        if run["area"] == area:
            parents.update(zip(run["kept"], [run["base"], *run["kept"]]))
    return parents


def archived_runs(repo_root: Path | str) -> set[str]:
    runs = _runs(repo_root)
    parents = {area: _parents(runs, area) for area in {run["area"] for run in runs}}
    return {run["id"] for run in runs if _by_hand(run["base"], parents[run["area"]])}


def origins(repo_root: Path | str, area: str, versions: list[str]) -> dict[str, Any]:
    """``opens_on`` is what the newest finished run from the bare question ended with, or the bare
    question itself while no such run kept a rule. ``grew_from`` names each version's parent."""
    runs = _runs(repo_root)
    parents = _parents(runs, area)
    grown = [run["kept"][-1] for run in runs if run["area"] == area and run["finished"] and run["kept"]
             and run["kept"][-1] in versions and not _by_hand(run["base"], parents)]
    return {"opens_on": grown[-1] if grown else COLD_START if COLD_START in versions else None,
            "archived": [v for v in versions if _by_hand(v, parents)],
            "grew_from": {v: parents[v] for v in versions if v in parents}}
