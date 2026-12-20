#!/usr/bin/env python3
"""Publish finished experiment runs from one checkout to the checkout the site serves.

Attila, 2026-12-20: the Prompt lab "is the core of the demo", its graph and trees "should evolve"
with the real runs. Runs are made in a separate checkout, so until now a run reached the site only
when someone copied its folders over by hand. This script does that copy, the same way every time:

* it picks finished runs only: graph runs (``data/experiments/exp-*``) and tree runs
  (``data/tree-experiments/texp-*``) whose status is completed or stopped, that are not dry runs,
  not simulations and not read-outs with no cycle (``k_max`` 0); folders starting with ``_`` stay out;
  sets of trees (``data/tree-forests/fexp-*``, PR 10's ``forest.json``) once completed and live;
* with each run it takes the scoring runs its record names (``data/runs/<id>``) and, for a graph
  run, the policy versions its kept edits made (``policy-graph/<area>/<version>``);
* it never overwrites: a folder that already exists on the site with the same content is skipped,
  one with other content stops that run (for example a policy version name used by another run);
* it writes a home folder with a real user name as ``~`` in the copy (the source is left as it
  is; Attila, 2026-12-20: "Scrub anything that's not needed in public"), and checks every text file
  for any extra pattern given in a local, git-ignored file (``--patterns-file``, one literal per
  line), stopping the run on a hit, naming the file and line, never the match;
* without ``--apply`` it only reports. With ``--apply`` it copies and writes a manifest of exactly
  what it added, which ``--rollback`` removes again.

The site reads these folders on each request, so a published run shows without a restart or a
release. Paths are given on the command line; none is written here.

    python3 scripts/publish_runs.py --source ../experiments-checkout --target .            # report
    python3 scripts/publish_runs.py --source ../experiments-checkout --target . --apply    # copy
    python3 scripts/publish_runs.py --target . --rollback local-notes/publish/<file>.json --apply
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

FINISHED = {"completed", "stopped"}
# A set of trees is finished once its readout and merges ran ("readout_incomplete" still has every
# tree and is published with a note on the page).
FOREST_FINISHED = {"completed", "readout_incomplete"}
RECORD = {"graph": "experiment.json", "tree": "experiment.json", "forest": "forest.json"}
RUN_ID = re.compile(r"\b\d{8}T\d{6}-[0-9a-f]{6,12}\b")
# A home folder with a real-looking user name, as tests/test_public_hygiene.py defines it.
HOME_PATH = re.compile(r"(?<![A-Za-z0-9_.-])/(?:Users|home)/([A-Za-z0-9_.-]+)/")
PLACEHOLDER_USERS = {"someone", "user", "you", "me", "name", "username", "runner", "Shared"}
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".txt", ".csv", ".log", ".yaml", ".yml", ".html"}
NEVER_COPY = {".env", ".DS_Store"}
MAX_SCAN_BYTES = 64 * 1024 * 1024


@dataclass
class Plan:
    run_id: str
    kind: str  # "graph", "tree" or "forest"
    area: str
    label: str
    folders: list[str] = field(default_factory=list)  # repo-relative, to copy
    same: list[str] = field(default_factory=list)  # already on the site, identical
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # worth knowing, not a reason to stop
    skipped: str | None = None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _redact(text: str) -> tuple[str, int]:
    """A home folder with a real user name becomes ``~/``. Returns the text and how many were changed."""
    count = 0

    def swap(match: re.Match[str]) -> str:
        nonlocal count
        if match.group(1) in PLACEHOLDER_USERS:
            return match.group(0)
        count += 1
        return "~/"
    return HOME_PATH.sub(swap, text), count


def _is_text(path: Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES and path.stat().st_size <= MAX_SCAN_BYTES


def _published_bytes(path: Path) -> bytes:
    """A file as the site gets it: text files with home folders written as ``~``."""
    data = path.read_bytes()
    if not _is_text(path):
        return data
    try:
        return _redact(data.decode("utf-8"))[0].encode("utf-8")
    except UnicodeDecodeError:
        return data


def _digest(folder: Path) -> str:
    """Content digest of a folder as published, so a source folder and its copy on the site match."""
    h = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        h.update(path.relative_to(folder).as_posix().encode())
        h.update(b"\0")
        h.update(_published_bytes(path))
        h.update(b"\0")
    return h.hexdigest()


def _redact_tree(folder: Path) -> int:
    """Write home folders as ``~`` in every text file of a fresh copy. Returns the lines changed."""
    changed = 0
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and _is_text(p)):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        new, count = _redact(text)
        if count:
            path.write_text(new, encoding="utf-8")
            changed += count
    return changed


def _why_not(state: Any, kind: str) -> str | None:
    if not isinstance(state, dict):
        return "no readable record"
    if kind == "forest":
        if state.get("schema") != "rush.tree_forest.v1":
            return "not a forest record"
        if state.get("status") not in FOREST_FINISHED:
            return f"not finished ({state.get('status') or 'no status'})"
        return None if state.get("live") else "simulation"
    if state.get("status") not in FINISHED:
        return f"not finished ({state.get('status') or 'no status'})"
    if state.get("dry_run"):
        return "dry run"
    notes = state.get("notes")
    if isinstance(notes, dict) and notes.get("simulation"):
        return "simulation"
    if kind in ("graph", "tree") and isinstance(state.get("k_max"), int) and state["k_max"] < 1:
        return "read-out with no cycle"
    return None


def _label(state: dict[str, Any], kind: str, run_id: str) -> str:
    started = str(state.get("started_at") or "")[:16].replace("T", " ")
    number = state.get("run_number")
    what = {"graph": "graph run", "tree": "tree run", "forest": "set of trees"}[kind] + (f" #{number}" if number is not None else "")
    return f"{what} {run_id} ({state.get('area') or '?'}, {started or 'no date'})"


def _kept_versions(state: dict[str, Any]) -> list[str]:
    versions: list[str] = []
    for cycle in state.get("cycles") or []:
        if isinstance(cycle, dict) and cycle.get("status") == "accepted" and cycle.get("new_version"):
            versions.append(str(cycle["new_version"]))
    current = state.get("current_version")
    if current and current != state.get("base_version") and current not in versions:
        versions.append(str(current))
    return versions


def _named_runs(run_dir: Path, source: Path) -> list[str]:
    ids: set[str] = set()
    for path in run_dir.rglob("*.json"):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        ids.update(RUN_ID.findall(text))
    runs_root = source / "data" / "runs"
    return sorted(i for i in ids if (runs_root / i).is_dir())


def _scan(folder: Path, rel: str, extra: list[str], notes: list[str] | None = None) -> list[str]:
    hits: list[str] = []
    homes = 0
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        name = f"{rel}/{path.relative_to(folder).as_posix()}"
        if path.name in NEVER_COPY or path.name.endswith((".key", ".pem")):
            hits.append(f"{name}: a file that is never published")
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES or path.stat().st_size > MAX_SCAN_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            # The patterns are checked on the line as it will be published, after the home folder
            # is written as ~ (a patterns file can hold the home folder itself).
            shown, changed = _redact(line)
            homes += changed
            for index, literal in enumerate(extra, start=1):
                if literal and literal in shown:
                    hits.append(f"{name}:{number}: pattern {index} of the patterns file")
            if len(hits) > 20:
                return hits
    if homes and notes is not None:
        notes.append(f"{rel}: {homes} home folder path(s) written as ~ in the copy")
    return hits


def plan_runs(source: Path, target: Path, *, area: str | None = None, only: Iterable[str] = (),
              extra_patterns: list[str] | None = None) -> list[Plan]:
    """What publishing would do, run by run. Touches nothing."""
    only = set(only)
    extra = extra_patterns or []
    plans: list[Plan] = []
    # Run numbers count per checkout, so a run made elsewhere can share its number with one on the
    # site (and its policy versions, v<run>.<cycle>, their names: those are refused below).
    site_numbers: dict[tuple[str, int], str] = {}
    for run_dir in sorted((target / "data/experiments").glob("exp-*")):
        state = _read_json(run_dir / "experiment.json")
        if isinstance(state, dict) and isinstance(state.get("run_number"), int):
            site_numbers[(str(state.get("area")), state["run_number"])] = str(state.get("started_at") or "")[:10]
    for kind, base, prefix in (("graph", "data/experiments", "exp-"), ("tree", "data/tree-experiments", "texp-"),
                               ("forest", "data/tree-forests", "fexp-")):
        root = source / base
        if not root.is_dir():
            continue
        for run_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix)):
            run_id = run_dir.name
            if only and run_id not in only:
                continue
            state = _read_json(run_dir / RECORD[kind])
            plan = Plan(run_id=run_id, kind=kind, area=str((state or {}).get("area") or ""),
                        label=_label(state or {}, kind, run_id))
            plans.append(plan)
            if area and plan.area != area:
                plan.skipped = f"other area ({plan.area})"
                continue
            if (target / base / run_id).exists():
                plan.skipped = "already on the site"
                continue
            plan.skipped = _why_not(state, kind)
            if plan.skipped:
                continue
            number = state.get("run_number") if isinstance(state, dict) else None
            if kind == "graph" and (plan.area, number) in site_numbers:
                plan.notes.append(f"run #{number} also names a run on the site from {site_numbers[(plan.area, number)] or 'an unknown date'}; "
                                  "the pickers tell them apart by date")
            wanted = [f"{base}/{run_id}"] + [f"data/runs/{i}" for i in _named_runs(run_dir, source)]
            if kind == "graph":
                for version in _kept_versions(state):
                    rel = f"policy-graph/{plan.area}/{version}"
                    if (source / rel).is_dir():
                        wanted.append(rel)
                    else:
                        plan.problems.append(f"{rel}: the record names it but the source has no such folder")
            for rel in wanted:
                src, dst = source / rel, target / rel
                if dst.exists():
                    if dst.is_dir() and _digest(src) == _digest(dst):
                        plan.same.append(rel)
                    else:
                        plan.problems.append(f"{rel}: already on the site with other content; nothing is overwritten")
                    continue
                plan.folders.append(rel)
            for rel in plan.folders:
                plan.problems.extend(_scan(source / rel, rel, extra, plan.notes))
    return plans


def apply_plans(source: Path, target: Path, plans: list[Plan], manifest_dir: Path) -> Path | None:
    """Copy the folders of every run that has no problem; write the manifest. Returns its path."""
    added: list[dict[str, Any]] = []
    for plan in plans:
        if plan.skipped or plan.problems or not plan.folders:
            continue
        done: list[str] = []
        try:
            for rel in plan.folders:
                src, dst = source / rel, target / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.parent / f".{dst.name}.publishing"
                if tmp.exists():
                    shutil.rmtree(tmp)
                shutil.copytree(src, tmp, ignore=shutil.ignore_patterns(*NEVER_COPY))
                _redact_tree(tmp)
                if dst.exists():
                    shutil.rmtree(tmp)
                    raise FileExistsError(rel)
                tmp.rename(dst)
                done.append(rel)
        except Exception as exc:  # undo this run's part, keep the others
            for rel in done:
                shutil.rmtree(target / rel, ignore_errors=True)
            plan.problems.append(f"copy failed and was undone: {exc}")
            continue
        added.append({"run": plan.run_id, "kind": plan.kind, "area": plan.area, "folders": done,
                      "digests": {rel: _digest(target / rel) for rel in done}})
    if not added:
        return None
    manifest_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = manifest_dir / f"publish-{stamp}.json"
    path.write_text(json.dumps({"published_at": stamp, "runs": added}, indent=1) + "\n", encoding="utf-8")
    return path


def rollback(target: Path, manifest: Path, *, apply: bool) -> list[str]:
    """Remove exactly what a manifest added, if it is unchanged since. Returns what it did or would do."""
    data = _read_json(manifest)
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
        raise SystemExit(f"not a publish manifest: {manifest.name}")
    said: list[str] = []
    for run in data["runs"]:
        for rel in run.get("folders") or []:
            folder = target / rel
            if not folder.is_dir():
                said.append(f"{rel}: already gone")
                continue
            if _digest(folder) != (run.get("digests") or {}).get(rel):
                said.append(f"{rel}: changed since it was published; left in place")
                continue
            if apply:
                shutil.rmtree(folder)
            said.append(f"{rel}: {'removed' if apply else 'would be removed'}")
    return said


def _report(plans: list[Plan], *, applied: bool) -> str:
    lines: list[str] = []
    ready = [p for p in plans if not p.skipped and not p.problems and p.folders]
    stopped = [p for p in plans if not p.skipped and p.problems]
    skipped = [p for p in plans if p.skipped]
    lines.append(f"{len(ready)} run(s) {'published' if applied else 'ready to publish'}, "
                 f"{len(stopped)} stopped by a problem, {len(skipped)} skipped.")
    for p in ready:
        lines.append(f"  + {p.label}: {len(p.folders)} folder(s)" + (f", {len(p.same)} already there" if p.same else ""))
        lines.extend(f"      {rel}" for rel in p.folders)
        lines.extend(f"      note: {note}" for note in p.notes)
    for p in stopped:
        lines.append(f"  ! {p.label}")
        lines.extend(f"      {problem}" for problem in p.problems)
        lines.extend(f"      note: {note}" for note in p.notes)
    for p in skipped:
        lines.append(f"  - {p.label}: {p.skipped}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, help="the checkout the runs were made in")
    parser.add_argument("--target", type=Path, required=True, help="the checkout the site serves")
    parser.add_argument("--area", help="only this area, e.g. Generative_AI or MNIST_Digits")
    parser.add_argument("--only", nargs="*", default=(), help="only these run ids")
    parser.add_argument("--patterns-file", type=Path, help="local file of extra literals to refuse, one per line")
    parser.add_argument("--manifest-dir", type=Path, help="where manifests go (default <target>/local-notes/publish)")
    parser.add_argument("--rollback", type=Path, help="remove what this manifest added")
    parser.add_argument("--apply", action="store_true", help="copy (or remove, with --rollback); without it, only report")
    args = parser.parse_args(argv)
    target = args.target.resolve()
    if args.rollback:
        for line in rollback(target, args.rollback, apply=args.apply):
            print(line)
        return 0
    if not args.source:
        parser.error("--source is required unless --rollback is given")
    source = args.source.resolve()
    if source == target:
        parser.error("--source and --target are the same checkout")
    extra: list[str] = []
    if args.patterns_file:
        extra = [line.strip() for line in args.patterns_file.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.startswith("#")]
    plans = plan_runs(source, target, area=args.area, only=args.only, extra_patterns=extra)
    manifest = None
    if args.apply:
        manifest = apply_plans(source, target, plans, args.manifest_dir or target / "local-notes" / "publish")
    print(_report(plans, applied=args.apply))
    if manifest:
        print(f"Manifest: {manifest.relative_to(target) if manifest.is_relative_to(target) else manifest.name}")
    return 1 if any(not p.skipped and p.problems for p in plans) else 0


if __name__ == "__main__":
    sys.exit(main())
