"""What a run cost, split by step, stage, agent and model.

Every run record carries one ``spend`` block, with the same shape for graph,
tree and forest runs::

    {"schema": 1, "total_usd": 1.11, "unattributed_usd": 0.0, "rows": [
        {"step": 1, "stage": "training", "role": "judge",
         "model_id": "openai/gpt-6-luna-low", "calls": 4,
         "input_tokens": 1272, "cached_input_tokens": 0,
         "output_tokens": 3792, "cost_usd": 0.002023}, ...]}

There is one row per combination of step, stage, role and model. Step 0 is the
start. Failed calls that were billed are included. ``unattributed_usd`` holds
spend that the record totals but cannot split. Token counts are the ones the
provider reports: Anthropic leaves cached tokens out of ``input_tokens``, while
OpenAI and Google count them inside it.

``rebuild_spend`` works out the block from a run folder, so older runs can show
it too. It reads finished records and makes no calls.
"""
from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

SCHEMA = 1
ROLES = ("judge", "router", "drafter", "gate_reviewer", "merge")
STAGES = ("start", "training", "draft_check", "validation", "recheck", "final", "benchmark")
_TOKENS = ("input_tokens", "cached_input_tokens", "output_tokens")
# Run totals are rounded at every addition. A smaller gap than this is rounding.
_ROUNDING_USD = 1e-6
_AGENT_ROW = re.compile(r"^k(\d+)-(drafter|gate)-\d+$")
_AGENT = {"drafter": ("training", "drafter"), "gate": ("validation", "gate_reviewer")}
# Labels of passes in ``judge_requests``, for runs that stopped mid-step.
_PASS_LABEL = re.compile(r"^k(\d+) (train|rule|draft screen|gate re-ask)")
_PASS_STAGE = {"train": "training", "rule": "draft_check", "draft screen": "draft_check",
               "gate re-ask": "recheck"}
_TREE_STAGE = {"fit": "training", "candidates": "draft_check", "drafter": "training",
               "validation": "benchmark", "repeat": "benchmark"}
_EFFORT = re.compile(r"-(low|medium|high|xhigh)$")


def with_effort(model_id: str, effort: str | None) -> str:
    """A model id ends in the reasoning effort it sends by default. This names the one that was sent."""
    return _EFFORT.sub(f"-{effort}", model_id) if effort else model_id


# Who is writing. A call with a time limit runs in a thread of its own, but in the context of its writer.
_WRITER: ContextVar[str | None] = ContextVar("writer", default=None)


class UsageLog(list):
    """What each drafter call used. Several drafters can write to it at the same time."""

    def append(self, row: Mapping[str, Any]) -> None:
        super().append({**row, "writer": _WRITER.get()})


def own_usage(usage: Sequence[Mapping[str, Any]]) -> Callable[[], list[Mapping[str, Any]]]:
    """Call this before a drafter's first call. The result returns the rows that this drafter has added since."""
    since, me = len(usage), uuid4().hex
    _WRITER.set(me)
    return lambda: [row for row in usage[since:] if row.get("writer", me) == me]


class Spend:
    """Running total by step, stage, role and model."""

    def __init__(self) -> None:
        self._rows: dict[tuple[int, str, str, str], dict[str, Any]] = {}
        self._n_added = 0

    def add(self, *, step: int, stage: str, role: str, model_id: str, calls: int = 1,
            input_tokens: Any = 0, cached_input_tokens: Any = 0, output_tokens: Any = 0,
            cost_usd: Any = 0.0) -> None:
        if stage not in STAGES or role not in ROLES:
            raise ValueError(f"Unknown spend stage or role: {stage!r}, {role!r}")
        row = self._rows.setdefault((int(step), stage, role, str(model_id)), {
            "calls": 0, **dict.fromkeys(_TOKENS, 0), "cost_usd": 0.0})
        row["calls"] += int(calls)
        row["input_tokens"] += int(input_tokens or 0)
        row["cached_input_tokens"] += int(cached_input_tokens or 0)
        row["output_tokens"] += int(output_tokens or 0)
        row["cost_usd"] += float(cost_usd or 0.0)
        self._n_added += 1

    def include(self, other: Spend) -> None:
        for (step, stage, role, model_id), row in other._rows.items():
            self.add(step=step, stage=stage, role=role, model_id=model_id, **row)

    def merge(self, block: Mapping[str, Any] | None) -> None:
        for row in (block or {}).get("rows") or []:
            self.add(**row)

    @property
    def split_usd(self) -> float:
        return sum(row["cost_usd"] for row in self._rows.values())

    def block(self, total_usd: float | None = None) -> dict[str, Any]:
        """``total_usd`` is the run's own total. A run that died early can have
        recorded less than its calls cost. The larger figure is reported."""
        split = self.split_usd
        total = split if total_usd is None else float(total_usd)
        gap = total - split
        slack = _ROUNDING_USD * max(10, self._n_added)
        if gap < -slack:
            total = split
        order = sorted(self._rows, key=lambda key: (
            key[0], STAGES.index(key[1]), ROLES.index(key[2]), key[3]))
        return {
            "schema": SCHEMA,
            "total_usd": round(total, 8),
            "unattributed_usd": round(gap, 8) if gap > slack else 0.0,
            "rows": [{"step": key[0], "stage": key[1], "role": key[2], "model_id": key[3],
                      **self._rows[key], "cost_usd": round(self._rows[key]["cost_usd"], 10)}
                     for key in order],
        }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue          # A run that was killed can leave half a line.
                if isinstance(row, dict):
                    yield row
    except OSError:
        return


def graph_passes(state: Mapping[str, Any]) -> list[tuple[str, int, str]]:
    """``(run_id, step, stage)`` for every labeling pass a graph run paid for."""
    found: dict[str, tuple[int, str]] = {}

    def note(run_id: Any, step: int, stage: str) -> None:
        if run_id:
            found.setdefault(str(run_id), (step, stage))

    # Passes noted as they were launched. This includes the ones that failed.
    for row in state.get("passes") or []:
        note(row.get("run_id"), int(row.get("step") or 0), row.get("stage") or "validation")
    # Older records name each pass only where its result was used.
    step = 0
    for cycle in state.get("cycles") or []:
        step = int(cycle.get("k") or 0)
        note(cycle.get("test_run_id"), step, "validation" if step else "start")
        note(cycle.get("train_run_id"), step, "training")
        for screen in (cycle.get("draft_screen") or {}).get("screens") or []:
            note(screen.get("run_id"), step, "draft_check")
        note(cycle.get("candidate_run_id"), step, "validation")
        for run in (cycle.get("gate_reask") or {}).get("runs") or []:
            note(run.get("run_id"), step, "recheck")
    for name in ("holdout", "benchmark"):
        for side in ("start", "final"):
            note(((state.get(name) or {}).get(side) or {}).get("run_id"), step, "benchmark")
    # A pass that was cut short is only named in the request log.
    for row in state.get("judge_requests") or []:
        match = _PASS_LABEL.match(str(row.get("label") or ""))
        note(row.get("run_id"), int(match.group(1)) if match else step,
             _PASS_STAGE[match.group(2)] if match else "validation" if step else "start")
    return [(run_id, k, stage) for run_id, (k, stage) in found.items()]


def judge_rows(run_dir: Path) -> list[dict[str, Any]]:
    """One row per judge for a labeling pass, from its summary when it finished."""
    manifest = _read_json(run_dir / "run_manifest.json")
    per_model = (manifest.get("cost") or {}).get("per_model") or {}
    if manifest.get("finished_at") and per_model:
        return [{"model_id": model_id,
                 "calls": row.get("physical_requests") or row.get("images") or 0,
                 "input_tokens": row.get("total_input_tokens"),
                 "cached_input_tokens": row.get("total_cached_input_tokens"),
                 "output_tokens": row.get("total_output_tokens"),
                 "cost_usd": row.get("total_cost_usd")}
                for model_id, row in per_model.items()]
    return _judge_calls(_read_jsonl(run_dir / "costs.jsonl"))    # Interrupted.


def _judge_calls(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per judge, from the ledger of a pass.

    The ledger has a row for each image. Images of one request share a batch id.
    """
    totals: dict[str, dict[str, Any]] = {}
    batches: dict[str, set[Any]] = {}
    for row in rows:
        model_id = str(row.get("model_id") or "unknown")
        out = totals.setdefault(model_id, {"model_id": model_id, "cost_usd": 0.0,
                                           **dict.fromkeys(_TOKENS, 0)})
        batches.setdefault(model_id, set()).add(row.get("batch_id"))
        for key in _TOKENS:
            out[key] += int(row.get(key) or 0)
        out["cost_usd"] += float(row.get("cost_usd") or 0.0)
    return [{**row, "calls": len(batches[model_id])} for model_id, row in totals.items()]


def _agent_rows(rows: Iterable[Mapping[str, Any]], _memory: Any = None) -> Iterator[dict[str, Any]]:
    """The drafter and gate reviewer calls in the ledger of a graph run."""
    for row in rows:
        if match := _AGENT_ROW.match(str(row.get("image_id") or "")):
            stage, role = _AGENT[match.group(2)]
            yield {"step": int(match.group(1)), "stage": stage, "role": role,
                   "model_id": with_effort(row.get("model_id") or "unknown", row.get("reasoning_effort")),
                   **{key: row.get(key) for key in (*_TOKENS, "cost_usd")}}


def graph_spend(experiment_dir: Path, runs_dir: Path,
                state: Mapping[str, Any] | None = None) -> dict[str, Any]:
    state = _read_json(experiment_dir / "experiment.json") if state is None else state
    spend = Spend()
    for run_id, step, stage in graph_passes(state):
        for row in judge_rows(runs_dir / run_id):
            spend.add(step=step, stage=stage, role="judge", **row)
    for row in _agent_rows(_read_jsonl(experiment_dir / "costs.jsonl")):
        spend.add(**row)
    return spend.block(state.get("cost_usd_total"))


def direct_runs(folder: Path, *, before: Container[str], truth: Mapping[str, str]) -> list[Path]:
    """My direct readings in ``folder``: the ones that are not in ``before``, oldest first.

    A study of another area may run at the same time and name its images alike.
    ``truth`` holds the labels of my images. A reading is mine if its first image
    has the same label there. One that made no call has nothing to show.
    """
    started = [path for path in sorted(folder.glob("zs-*")) if path.name not in before]
    return [path for path in started if (call := next(_read_jsonl(path / "calls.jsonl"), None))
            and call["truth"] == truth.get(call["image_id"])]


def direct_model(folder: Path) -> str:
    """The Decisions model that a direct reading asked."""
    return next(_read_jsonl(folder / "calls.jsonl"))["api"]


def direct_spend(folders: Iterable[Path], *, stage: str = "start") -> Spend:
    """Direct readings by Decisions models, from their call logs.

    The logs are complete even when the reading was canceled. These models are
    the readers here, so their role is router, as in a tree.
    """
    spend = Spend()
    for folder in folders:
        for row in _direct_rows(_read_jsonl(folder / "calls.jsonl")):
            spend.add(stage=stage, **row)
    return spend


def _direct_rows(calls: Iterable[Mapping[str, Any]], _memory: Any = None) -> Iterator[dict[str, Any]]:
    for call in calls:
        yield {"step": 0, "role": "router", "model_id": call["api"], "cost_usd": call.get("cost_usd"),
               "input_tokens": call.get("input_tokens"), "cached_input_tokens": call.get("cached_tokens")}


def tree_stage(phase: str, k: int | None) -> str:
    """The stage of a tree call that is not a recheck."""
    if phase == "gate":
        return "recheck" if k is None else "validation" if k else "start"
    return _TREE_STAGE[phase]


def _tree_rows(calls: Iterable[Mapping[str, Any]], memory: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """``memory`` keeps what a log said so far, for one that is read in parts."""
    memory = {} if memory is None else memory
    answered: set[tuple[str, str, str]] = memory.setdefault("answered", set())
    for call in calls:
        phase, k = str(call.get("phase") or ""), call.get("k")
        last = memory["last"] = max(memory.get("last", 0), int(k or 0))
        if phase == "forest_readout":
            stage = "final"
        elif phase in _TREE_STAGE or phase == "gate":
            stage = call.get("stage") or tree_stage(phase, k)
        else:
            continue
        if phase == "gate" and not call.get("stage"):
            # Older logs do not name rechecks. A question that already has an
            # answer for the same image and model is only asked again in one.
            keys = {(str(call.get("model_id")), str(call.get("image_id")), str(q))
                    for q in call.get("question_ids") or []}
            if keys and keys <= answered:
                stage = "recheck"
            if not call.get("error"):
                answered |= keys
        yield {"step": last if k is None else int(k), "stage": stage,
               "role": "drafter" if call.get("role") == "drafter" else "router",
               "model_id": with_effort(call.get("model_id") or "unknown", call.get("reasoning_effort")),
               "calls": int(call.get("n_calls") or 1),
               **{key: call.get(key) for key in (*_TOKENS, "cost_usd")}}


def tree_spend(experiment_dir: Path, state: Mapping[str, Any] | None = None) -> dict[str, Any]:
    state = _read_json(experiment_dir / "experiment.json") if state is None else state
    spend = Spend()
    for row in _tree_rows(_read_jsonl(experiment_dir / "calls.jsonl")):
        spend.add(**row)
    return spend.block(state.get("cost_usd_total"))


def forest_spend(forest_dir: Path, record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """All trees of a forest plus the shared readout and the model merge. Trees
    that were set aside and grown again stay in ``unattributed_usd``."""
    record = _read_json(forest_dir / "forest.json") if record is None else record
    spend = Spend()
    last = 0
    for run in record.get("runs") or []:
        tree_dir = forest_dir / "trees" / str(run.get("experiment_id") or "")
        if not run.get("experiment_id") or not tree_dir.is_dir():
            continue
        block = tree_spend(tree_dir)
        spend.merge(block)
        last = max([last, *(row["step"] for row in block["rows"])])
    for row in _tree_rows(_read_jsonl(forest_dir / "calls.jsonl")):
        spend.add(**{**row, "step": last})
    merge = (record.get("merges") or {}).get("llm") or {}
    if merge.get("cost_usd"):
        usage = merge.get("usage") or []
        spend.add(step=last, stage="final", role="merge",
                  model_id=merge.get("model") or "unknown", calls=len(usage) or 1,
                  cost_usd=merge["cost_usd"],
                  **{key: sum(int(row.get(key) or 0) for row in usage) for key in _TOKENS})
    return spend.block(record.get("cost_usd_total"))


class _Log:
    """A log that a run writes to, with what was read of it so far."""

    def __init__(self) -> None:
        self.at = 0
        self.spend = Spend()
        self.memory: dict[str, Any] = {}

    def new_rows(self, path: Path) -> Iterator[dict[str, Any]]:
        """The rows since the last reading. Half a line at the end is left for the next one."""
        try:
            with path.open("rb") as fh:
                fh.seek(self.at)
                for line in fh:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        if not line.endswith(b"\n"):
                            return
                        row = None    # Half a line of a run that was killed.
                    self.at += len(line)
                    if isinstance(row, dict):
                        yield row
        except OSError:
            return


class SpendCount:
    """What every paid call since ``start`` has cost so far, by agent and model.

    ``data`` is a checkout's data folder. A run's name carries its start time in
    UTC. Of a run that began before ``start`` only the later calls count, by the
    time each one has in the log. Judge passes are counted from their own
    folders, so a graph run adds only its drafter and reviewer here.

    A day of growth leaves hundreds of thousands of calls. Whoever asks again
    keeps the count: it reads only what the logs have gained since.
    """

    def __init__(self, data: Path, start: datetime) -> None:
        start = start.astimezone(timezone.utc)
        self._data, self._start = data, start.timestamp()
        self._stamp, self._moment = f"{start:%Y%m%dT%H%M%S}", f"{start:%Y-%m-%dT%H:%M:%S}"
        self._logs: dict[Path, _Log] = {}
        self._whole: dict[Path, tuple[Any, Spend]] = {}
        self._lock = threading.Lock()

    def now(self) -> Spend:
        with self._lock:
            return self._add_up()

    def _add_up(self) -> Spend:
        total = Spend()
        for run, fresh in self._runs("runs"):
            total.include(self._judges(run, fresh))
        for run, fresh in self._runs("experiments", "exp-"):
            total.include(self._calls(run / "costs.jsonl", fresh, _agent_rows))
        for run, fresh in self._runs("tree-experiments", "texp-"):
            total.include(self._calls(run / "calls.jsonl", fresh, _tree_rows))
        for run, fresh in self._runs("tree-forests", "fexp-"):
            logs = [*run.glob("trees/*/calls.jsonl"), run / "calls.jsonl"]
            if fresh:
                total.include(self._unless_changed(run, [run / "forest.json", *logs], lambda: forest_spend(run)["rows"]))
            else:
                for log in logs:
                    total.include(self._calls(log, fresh, _tree_rows))
        for run, fresh in self._runs("zero-shot", "zs-"):
            total.include(self._calls(run / "calls.jsonl", fresh, _direct_rows))
        # Most final readings only use runs of their own. One of pairs asks the questions of its tree itself.
        for run, fresh in self._runs("final-readings", "final-"):
            total.include(self._calls(run / "calls.jsonl", fresh, _tree_rows))
        return total

    def _runs(self, folder: str, prefix: str = "") -> Iterator[tuple[Path, bool]]:
        """Every run of a kind, and whether it began since ``start``."""
        for path in sorted((self._data / folder).glob(f"{prefix}2*")):
            yield path, path.name[len(prefix):] >= self._stamp

    def _judges(self, run: Path, fresh: bool) -> Spend:
        log = run / "costs.jsonl"
        if not fresh and self._untouched(log):
            return Spend()
        return self._unless_changed(run, [run / "run_manifest.json", log], lambda: (
            judge_rows(run) if fresh else _judge_calls(self._later(_read_jsonl(log)))))

    def _unless_changed(self, run: Path, files: Iterable[Path], count: Callable[[], Iterable[Mapping[str, Any]]]) -> Spend:
        state = [(at.st_size, at.st_mtime_ns) if (at := _stat(path)) else None for path in files]
        if run not in self._whole or self._whole[run][0] != state:
            spend = Spend()
            for row in count():
                spend.add(**{"step": 0, "stage": "start", "role": "judge", **row})
            self._whole[run] = state, spend
        return self._whole[run][1]

    def _calls(self, path: Path, fresh: bool, rows: Callable[..., Iterable[Mapping[str, Any]]]) -> Spend:
        if not fresh and self._untouched(path):
            return Spend()
        log, at = self._logs.get(path), _stat(path)
        if log is None or at is None or at.st_size < log.at:
            log = self._logs[path] = _Log()
        if at is not None and at.st_size > log.at:
            new = log.new_rows(path)
            for row in rows(new if fresh else self._later(new), log.memory):
                log.spend.add(**{"stage": "start", **row})
        return log.spend

    def _untouched(self, log: Path) -> bool:
        """Few logs of older runs still changed."""
        at = _stat(log)
        return at is None or at.st_mtime < self._start

    def _later(self, rows: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        return (row for row in rows if str(row.get("recorded_at") or row.get("at") or "") >= self._moment)


def _stat(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError:
        return None


def spent_since(data: Path, start: datetime) -> Spend:
    """``SpendCount`` for a single question."""
    return SpendCount(data, start).now()


def rebuild_spend(experiment_dir: Path | str, runs_dir: Path | str) -> dict[str, Any]:
    """The ``spend`` block of a graph, tree or forest run, from its folder.

    ``runs_dir`` is the folder with the labeling passes of graph runs."""
    folder = Path(experiment_dir)
    if (folder / "forest.json").is_file():
        return forest_spend(folder)
    state = _read_json(folder / "experiment.json")
    if state.get("policy_kind") == "tree" or (folder / "calls.jsonl").is_file():
        return tree_spend(folder, state)
    return graph_spend(folder, Path(runs_dir), state)
