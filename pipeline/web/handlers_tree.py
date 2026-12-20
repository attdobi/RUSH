"""Read-only API for decision-tree runs (the tree arm).

The tree runner (``scripts/run_tree_experiment.py``) writes each run to
``data/tree-experiments/<id>/``: ``experiment.json`` (schema
``rush-tree-experiment/1``) and one ``trees/t<n>.json`` per accepted version
(schema ``rush-policy-tree/1``). This module only reads those files, so it
works whether or not the tree package itself is importable, and it never
starts a run.

Endpoints (dispatched from handlers_runs.handle_api):
    GET /api/tree-experiments[?area=...]   newest-first summaries
    GET /api/tree-experiments/{id}         state, accepted trees and the
                                           knowledge-graph runs on the same
                                           split plan

The run state is rebuilt from an allowlist of fields. Local file paths, item
id lists and raw model output stay on disk.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from ._safety import APIError

TREE_EXPERIMENT_SCHEMA = "rush-tree-experiment/1"
POLICY_TREE_SCHEMA = "rush-policy-tree/1"

_ID_RE = re.compile(r"^texp-[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_VERSION_RE = re.compile(r"^t(0|[1-9][0-9]{0,3})$")
_MAX_STATE_BYTES = 16 * 1024 * 1024
_MAX_TREE_BYTES = 1024 * 1024
_MAX_TREES = 200

_STATE_FIELDS = (
    "schema", "experiment_id", "area", "policy_kind", "status", "phase", "dry_run",
    "seed", "k_max", "batch_n", "epsilon", "gate_mode", "judge_models", "drafter_model",
    "started_at", "growth_finished_at", "finished_at", "updated_at", "wall_s",
    "base_tree", "current_tree", "n_accepted", "cost_usd_total", "ledger_total",
    "summary", "benchmark", "flip_rate",
)
_CONFIG_FIELDS = (
    "allow_label_questions", "ask_scope", "batch_n", "candidates", "chance_alpha",
    "criterion", "document_final", "drafter_context", "drafter_model", "dry_run",
    "epsilon", "examples_per_class", "flip_n", "flip_repeats", "gate_mode", "k_max",
    "max_cost_usd", "max_depth", "max_leaves", "min_gain", "min_leaf", "models",
    "permutations", "seed", "splits_per_cycle", "validation_final",
    # Since PR 7: carried questions, refine rounds and the recall and FPR gate.
    "carry_over", "refine_rounds", "gate_objective", "gate_rel_tol", "gate_abs_tol",
    "gate_min_items", "gate_basis", "gate_recall_tol", "gate_fpr_tol",
    # Since PR 7's 050ab2e: the paired flip check (sign test) on the validation items.
    "gate_flip_alpha",
)
_SPLIT_PLAN_FIELDS = (
    "area", "fingerprint", "seed", "fit_n", "gate_n", "validation_n", "pool_split",
    "validation_split",
)
_SPLITS_FIELDS = ("pool_split", "train_pool_n", "validation_locked", "validation_n", "validation_split")
_CYCLE_DROP = {"train_ids"}
_SPLIT_DROP = {"example_ids"}
_METRIC_FIELDS = (
    "accuracy", "macro_f1", "macro_precision", "macro_recall", "macro_fpr", "macro_fnr",
    "n", "n_abstained",
)


def tree_experiments_root(repo_root: Path | str) -> Path:
    return Path(repo_root) / "data" / "tree-experiments"


def validate_tree_experiment_id(experiment_id: str) -> str:
    if not _ID_RE.match(experiment_id or ""):
        raise ValueError(f"invalid tree experiment id: {experiment_id!r}")
    return experiment_id


def _read_json(path: Path, *, max_bytes: int) -> Any:
    """Load a JSON file, or return None when it is missing, too large or broken."""
    try:
        if not path.is_file() or path.stat().st_size > max_bytes:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _load_state(run_dir: Path) -> dict[str, Any] | None:
    state = _read_json(run_dir / "experiment.json", max_bytes=_MAX_STATE_BYTES)
    if not isinstance(state, dict) or state.get("schema") != TREE_EXPERIMENT_SCHEMA:
        return None
    return state


def _pick(source: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(source, Mapping):
        return {}
    return {key: source[key] for key in fields if key in source}


def _system(metrics: Any) -> dict[str, Any]:
    row = metrics.get("system") if isinstance(metrics, Mapping) else None
    return row if isinstance(row, Mapping) else {}


def _is_simulated(state: Mapping[str, Any]) -> bool:
    notes = state.get("notes")
    return bool(isinstance(notes, Mapping) and notes.get("simulation"))


def _summary(state: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    summary = state.get("summary") if isinstance(state.get("summary"), Mapping) else {}
    plan = state.get("split_plan") if isinstance(state.get("split_plan"), Mapping) else {}
    benchmark = state.get("benchmark") if isinstance(state.get("benchmark"), Mapping) else {}
    cycles = [c for c in state.get("cycles") or [] if isinstance(c, Mapping) and c.get("k")]
    return {
        "experiment_id": state.get("experiment_id") or run_id,
        "area": state.get("area"),
        "seed": state.get("seed"),
        "status": state.get("status"),
        "phase": state.get("phase"),
        "dry_run": bool(state.get("dry_run")),
        "simulated": _is_simulated(state),
        "started_at": state.get("started_at"),
        "finished_at": state.get("finished_at"),
        "k_max": state.get("k_max"),
        "cycles_done": len(cycles),
        "n_accepted": int(state.get("n_accepted") or 0),
        "judge_models": list(state.get("judge_models") or []),
        "drafter_model": state.get("drafter_model"),
        "base_tree": _pick(state.get("base_tree"), ("version", "n_leaves", "n_questions", "max_depth")),
        "final_tree": _pick(state.get("current_tree"), ("version", "n_leaves", "n_questions", "max_depth")),
        "gate_macro_f1_start": summary.get("gate_macro_f1_start"),
        "gate_macro_f1_final": summary.get("gate_macro_f1_final"),
        "cost_usd_total": state.get("cost_usd_total"),
        "split_plan_fingerprint": plan.get("fingerprint"),
        "has_validation": bool(benchmark.get("final")),
    }


def list_tree_experiments(repo_root: Path | str, area: str | None = None) -> list[dict[str, Any]]:
    root = tree_experiments_root(repo_root)
    out: list[dict[str, Any]] = []
    if not root.is_dir():
        return out
    for entry in root.iterdir():
        if not entry.is_dir() or not _ID_RE.match(entry.name):
            continue
        state = _load_state(entry)
        if state is None:
            continue
        if area and state.get("area") != area:
            continue
        out.append(_summary(state, entry.name))
    out.sort(key=lambda row: (str(row.get("started_at") or ""), str(row["experiment_id"])), reverse=True)
    return out


def _public_cycle(cycle: Any) -> dict[str, Any] | None:
    if not isinstance(cycle, Mapping):
        return None
    out = {key: value for key, value in cycle.items() if key not in _CYCLE_DROP}
    splits = out.get("splits")
    if isinstance(splits, list):
        out["splits"] = [_public_split(split) for split in splits if isinstance(split, Mapping)]
    return out


def _public_split(split: Mapping[str, Any]) -> dict[str, Any]:
    out = {key: value for key, value in split.items() if key not in _SPLIT_DROP}
    drafter = out.get("drafter")
    if isinstance(drafter, list):
        # A provider error message can be long. The page only needs to know there was one.
        out["drafter"] = [
            {**row, "error": (str(row["error"])[:240] if row.get("error") else None)}
            for row in drafter
            if isinstance(row, Mapping)
        ]
    return out


def public_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a tree run's state that the browser may see."""
    out = _pick(state, _STATE_FIELDS)
    out["config"] = _pick(state.get("config"), _CONFIG_FIELDS)
    out["split_plan"] = _pick(state.get("split_plan"), _SPLIT_PLAN_FIELDS)
    splits = state.get("splits") if isinstance(state.get("splits"), Mapping) else {}
    out["splits"] = _pick(splits, _SPLITS_FIELDS)
    test_ids = splits.get("test_ids")
    out["splits"]["gate_n"] = len(test_ids) if isinstance(test_ids, list) else None
    out["cycles"] = [c for c in (_public_cycle(c) for c in state.get("cycles") or []) if c]
    notes = state.get("notes") if isinstance(state.get("notes"), Mapping) else {}
    simulation = notes.get("simulation")
    out["simulated"] = bool(simulation)
    if isinstance(simulation, Mapping):
        out["simulation"] = _pick(simulation, ("accuracy", "warning"))
    return out


def _load_trees(run_dir: Path) -> dict[str, Any]:
    trees: dict[str, Any] = {}
    folder = run_dir / "trees"
    if not folder.is_dir():
        return trees
    names = sorted(
        (p for p in folder.iterdir() if p.suffix == ".json" and _VERSION_RE.match(p.stem)),
        key=lambda p: int(p.stem[1:]),
    )
    for path in names[:_MAX_TREES]:
        tree = _read_json(path, max_bytes=_MAX_TREE_BYTES)
        if isinstance(tree, dict) and tree.get("schema") == POLICY_TREE_SCHEMA:
            trees[path.stem] = tree
    return trees


def _graph_leg(leg: Any) -> dict[str, Any] | None:
    if not isinstance(leg, Mapping):
        return None
    system = _system(leg.get("metrics"))
    if not system:
        return None
    out = _pick(system, _METRIC_FIELDS)
    out["version"] = leg.get("version")
    per_class = system.get("per_class")
    if isinstance(per_class, Mapping):
        out["per_class"] = {
            str(label): _pick(row, ("recall", "fpr", "precision", "f1", "support"))
            for label, row in per_class.items()
            if isinstance(row, Mapping)
        }
    return out


def _graph_summary(state: Mapping[str, Any], tree_state: Mapping[str, Any]) -> dict[str, Any]:
    cycles = [c for c in state.get("cycles") or [] if isinstance(c, Mapping)]
    curve = []
    for cycle in cycles:
        row = _system((cycle.get("metrics") or {}).get("test") if isinstance(cycle.get("metrics"), Mapping) else None)
        curve.append({
            "k": cycle.get("k"),
            "status": cycle.get("status"),
            "system_macro_f1": row.get("macro_f1"),
        })
    best_k, best = None, curve[0]["system_macro_f1"] if curve else None
    for row in curve[1:]:
        value = row["system_macro_f1"]
        if value is not None and (best is None or value > best):
            best, best_k = value, row["k"]
    benchmark = state.get("benchmark") if isinstance(state.get("benchmark"), Mapping) else {}
    learning = [c for c in cycles if c.get("k")]
    return {
        "experiment_id": state.get("experiment_id"),
        "run_number": state.get("run_number"),
        "seed": state.get("seed"),
        "status": state.get("status"),
        "dry_run": bool(state.get("dry_run")),
        "base_version": state.get("base_version"),
        "current_version": state.get("current_version"),
        "judge_models": list(state.get("judge_models") or []),
        "drafter_model": state.get("drafter_model"),
        "gate_mode": state.get("gate_mode"),
        "cost_usd_total": state.get("cost_usd_total"),
        "cycles": len(learning),
        "accepted": sum(1 for c in learning if c.get("status") == "accepted"),
        "cycles_to_best_gate": best_k,
        "gate_curve": curve,
        "validation": {
            "n": benchmark.get("n"),
            "split": benchmark.get("split"),
            "start": _graph_leg(benchmark.get("start")),
            "final": _graph_leg(benchmark.get("final")),
        } if benchmark.get("final") else None,
        "checks": {
            "same_seed": state.get("seed") == tree_state.get("seed"),
            "same_models": sorted(state.get("judge_models") or []) == sorted(tree_state.get("judge_models") or []),
            "same_drafter": state.get("drafter_model") == tree_state.get("drafter_model"),
            "both_completed": state.get("status") == "completed" and tree_state.get("status") == "completed",
            "both_live": not state.get("dry_run") and not tree_state.get("dry_run") and not _is_simulated(tree_state),
        },
    }


def matching_graph_runs(repo_root: Path | str, tree_state: Mapping[str, Any]) -> dict[str, Any]:
    """Knowledge-graph runs of the same area, split by whether they recorded the
    tree run's split plan fingerprint. Only those saw the same items."""
    plan = tree_state.get("split_plan") if isinstance(tree_state.get("split_plan"), Mapping) else {}
    fingerprint = plan.get("fingerprint")
    root = Path(repo_root) / "data" / "experiments"
    matched: list[dict[str, Any]] = []
    other = 0
    if root.is_dir():
        for entry in root.iterdir():
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            state = _read_json(entry / "experiment.json", max_bytes=_MAX_STATE_BYTES)
            if not isinstance(state, dict) or state.get("area") != tree_state.get("area"):
                continue
            graph_plan = state.get("split_plan") if isinstance(state.get("split_plan"), Mapping) else {}
            if fingerprint and graph_plan.get("fingerprint") == fingerprint:
                matched.append(_graph_summary(state, tree_state))
            else:
                other += 1
    matched.sort(key=lambda row: str(row.get("experiment_id") or ""), reverse=True)
    return {"matched": matched, "other_runs_in_area": other}


def handle_list_tree_experiments(
    repo_root: Path | str, query: Mapping[str, list[str]] | None = None
) -> tuple[int, dict[str, Any]]:
    area = ((query or {}).get("area") or [""])[0].strip() or None
    return 200, {"experiments": list_tree_experiments(repo_root, area)}


def handle_get_tree_experiment(
    repo_root: Path | str, experiment_id: str
) -> tuple[int, dict[str, Any]]:
    try:
        validate_tree_experiment_id(experiment_id)
    except ValueError as excinfo:
        raise APIError(400, "validation_error", str(excinfo)) from excinfo
    root = tree_experiments_root(repo_root).resolve()
    run_dir = (root / experiment_id).resolve()
    if run_dir.parent != root or not run_dir.is_dir():
        raise APIError(404, "not_found", f"unknown tree experiment: {experiment_id}")
    state = _load_state(run_dir)
    if state is None:
        raise APIError(404, "not_found", f"unknown tree experiment: {experiment_id}")
    return 200, {
        "experiment": public_state(state),
        "trees": _load_trees(run_dir),
        "graph_runs": matching_graph_runs(repo_root, state),
    }
