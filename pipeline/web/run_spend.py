"""The spending split of a run, for records written before runs carried one.

``pipeline.experiment.spend`` writes a ``spend`` block into new records. For an
older record it is worked out from the run folder on the first read and kept in
memory until the record changes. Nothing is written and no call is made.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from pipeline.experiment.spend import rebuild_spend


@lru_cache(maxsize=256)
def _rebuilt(folder: Path, runs_dir: Path, _changed_ns: int) -> dict[str, Any]:
    return rebuild_spend(folder, runs_dir)


def run_spend(repo_root: Path | str, folder: Path, record: Mapping[str, Any]) -> dict[str, Any] | None:
    """The record's own ``spend`` block, or one rebuilt from its folder."""
    if isinstance(record.get("spend"), Mapping):
        return dict(record["spend"])
    name = "forest.json" if (folder / "forest.json").is_file() else "experiment.json"
    try:
        changed_ns = (folder / name).stat().st_mtime_ns
        return _rebuilt(folder, Path(repo_root) / "data" / "runs", changed_ns)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None          # A record this code cannot read still opens, without the split.
