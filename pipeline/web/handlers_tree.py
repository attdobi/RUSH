"""Read-only API for decision-tree runs (the tree arm).

The tree runner (``scripts/run_tree_experiment.py``) writes each run to
``data/tree-experiments/<id>/``: ``experiment.json`` (schema
``rush-tree-experiment/1``) and one ``trees/t<n>.json`` per accepted version
(schema ``rush-policy-tree/1``). This module only reads those files, so it
works whether or not the tree package itself is importable, and it never
starts a run.

Endpoints (dispatched from handlers_runs.handle_api):
    GET /api/tree-forests[?area=...]       many trees, merged: summaries
    GET /api/tree-forests/{id}             one forest record (see the end of this file)
    GET /api/tree-experiments[?area=...]   newest-first summaries
    GET /api/tree-experiments/{id}         state, accepted trees and the
                                           knowledge-graph runs on the same
                                           split plan
    GET /api/tree-experiments/{id}/images/{version}
                                           the path of every validation image
                                           through one version, with ?some=1
                                           of a few images at each place
    GET /api/tree-experiments/{id}/images  the images behind each question that
                                           the run learned

The run state is rebuilt from an allowlist of fields. Local file paths, item
id lists and raw model output stay on disk. An image is named only where the
site already shows it.
"""
from __future__ import annotations

from functools import lru_cache
import json
import re
from pathlib import Path
from typing import Any, Mapping

from . import study_images, tree_images
from ._safety import APIError
from .run_spend import run_spend

TREE_EXPERIMENT_SCHEMA = "rush-tree-experiment/1"
POLICY_TREE_SCHEMA = "rush-policy-tree/1"

_ID_RE = re.compile(r"^texp-[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
# t<n> is a kept version. k<n> is the working tree after iteration n added a question.
_VERSION_RE = re.compile(r"^[tk](0|[1-9][0-9]{0,3})$")
_MAX_STATE_BYTES = 16 * 1024 * 1024
_MAX_TREE_BYTES = 1024 * 1024
_MAX_TREES = 200
# The paths a run records for its validation images, one file per tree version.
_TRACE_RE = re.compile(r"^gate-([tk](?:0|[1-9][0-9]{0,3}))\.jsonl$")
_MAX_TRACE_BYTES = 64 * 1024 * 1024

_STATE_FIELDS = (
    "schema", "experiment_id", "area", "policy_kind", "status", "phase", "dry_run",
    "seed", "k_max", "batch_n", "epsilon", "gate_mode", "judge_models", "drafter_model",
    "started_at", "growth_finished_at", "finished_at", "updated_at", "wall_s",
    "base_tree", "current_tree", "grown_tree", "growth_stopped", "pool", "n_accepted", "cost_usd_total", "ledger_total",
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
        "grown_tree": _pick(state.get("grown_tree"), ("version", "n_leaves", "n_questions", "max_depth")) or None,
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
    if notes.get("start_policy"):  # The graph whose answers this tree starts from.
        out["start_policy"] = _pick(notes["start_policy"], ("record", "version", "rules"))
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
        key=lambda p: (p.stem[0] == "k", int(p.stem[1:])),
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


def _run(repo_root: Path | str, experiment_id: str) -> tuple[Path, dict[str, Any]]:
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
    return run_dir, state


def _picture(repo_root: Path | str, area: Any, image_id: str) -> str | None:
    """Where the site shows an image of a run. The runs before the studies read published development images."""
    return study_images.picture(repo_root, area, image_id) or study_images.published(Path(repo_root), area).get(image_id)


def _traced(repo_root: Path | str, run_dir: Path, area: Any) -> list[str]:
    """The versions whose validation images the site can show with their paths."""
    out = []
    for path in run_dir.glob("traces/gate-*.jsonl"):
        name = _TRACE_RE.match(path.name)
        if name and path.stat().st_size <= _MAX_TRACE_BYTES:
            with path.open(encoding="utf-8") as fh:
                first = fh.readline()
            if first and _picture(repo_root, area, json.loads(first)["image_id"]):
                out.append(name[1])
    return sorted(out, key=lambda version: (version[0] == "k", int(version[1:])))


def _image_path(row: Mapping[str, Any], src: str) -> dict[str, Any]:
    """One image's way through the tree. An image with an unanswered question has no label: the
    run counts it as wrong, although a default branch led it to a prediction."""
    return {
        "id": row["image_id"], "src": src, "judge": row["model_id"], "truth": row["truth"],
        "label": None if row["n_defaulted"] else row["label"], "leaf": row["leaf_id"],
        "path": [{"node": step["node_id"], "answer": step["answer"],
                  "p": step["branch_confidence"], "reason": step.get("reason")}
                 for step in row["path"]],
    }


def handle_get_tree_images(
    repo_root: Path | str, experiment_id: str, version: str, some: bool = False
) -> tuple[int, dict[str, Any]]:
    run_dir, state = _run(repo_root, experiment_id)
    if version not in _traced(repo_root, run_dir, state.get("area")):
        raise APIError(404, "not_found", f"no image paths for version {version[:20]!r} of {experiment_id}")
    path = run_dir / "traces" / f"gate-{version}.jsonl"
    if some:
        return 200, {"version": version, **_sample(repo_root, path, state.get("area"), path.stat().st_mtime_ns)}
    return 200, {"version": version, "images": _paths(repo_root, path, state.get("area"))}


def _paths(repo_root: Path | str, path: Path, area: Any) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            # An image that the site does not open is left out, with its label and answers.
            src = _picture(repo_root, area, row["image_id"])
            if src:
                rows.append(_image_path(row, src))
    return rows


@lru_cache(maxsize=32)
def _sample(repo_root: Path | str, path: Path, area: Any, _changed_ns: int) -> dict[str, Any]:
    """Every visitor who opens a tree asks for this, so the file is read once."""
    return tree_images.sample(_paths(repo_root, path, area))


def handle_get_learned_images(repo_root: Path | str, experiment_id: str) -> tuple[int, dict[str, Any]]:
    """The images that each question of the finished tree was written from, and those that it turned."""
    run_dir, _ = _run(repo_root, experiment_id)
    return 200, {"learned": _learned(repo_root, run_dir, (run_dir / "experiment.json").stat().st_mtime_ns)}


@lru_cache(maxsize=32)
def _learned(repo_root: Path | str, run_dir: Path, _changed_ns: int) -> dict[str, Any]:
    state = _load_state(run_dir) or {}
    tree = _load_trees(run_dir).get((state.get("current_tree") or {}).get("version")) or {"nodes": []}
    return tree_images.learned(run_dir, state, tree, lambda image: _picture(repo_root, state.get("area"), image))


def handle_get_tree_experiment(
    repo_root: Path | str, experiment_id: str
) -> tuple[int, dict[str, Any]]:
    run_dir, state = _run(repo_root, experiment_id)
    return 200, {
        "experiment": {**public_state(state), "spend": run_spend(repo_root, run_dir, state)},
        "trees": _load_trees(run_dir),
        "traced": _traced(repo_root, run_dir, state.get("area")),
        "graph_runs": matching_graph_runs(repo_root, state),
    }


# ---- many trees, merged (PR 10's scripts/run_tree_forest.py) ---------------------------
#
#     GET /api/tree-forests[?area=...]   newest-first summaries
#     GET /api/tree-forests/{id}         the forest record for the Prompt lab
#
# A forest is data/tree-forests/<forest-id>/forest.json (schema rush.tree_forest.v1): N trees
# grown with different seeds, one shared readout, the rules grouped by their answers, the
# convergence numbers and the merged trees. Built from an allowlist like the tree runs: the
# runner's own arguments (tree_args) can hold local paths and never leave the machine.

FOREST_SCHEMA = "rush.tree_forest.v1"
_FOREST_ID_RE = re.compile(r"^fexp-[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_MAX_FOREST_BYTES = 16 * 1024 * 1024
_FOREST_FIELDS = (
    "schema", "forest_id", "started_at", "finished_at", "live", "status", "area", "classes",
    "positive_class", "models", "drafter_model", "merge_model", "k_max", "max_depth",
    "max_leaves", "per_tree_max_cost_usd", "trees_requested", "seed_base", "max_cost_usd",
    "cost_usd_total", "best_single_by_validation_accuracy",
)
_FOREST_RUN_FIELDS = ("tree", "experiment_id", "seed", "status", "cost_usd", "n_accepted")
_GATE_FIELDS = ("pass", "recall_before", "recall_after", "fpr_before", "fpr_after", "reason")
_SCORE_ROLES = ("training", "validation", "benchmark")
_SCORE_FIELDS = ("n_samples", "accuracy", "accuracy_by_judge", "recall", "fpr", "mean_path_length")


def tree_forests_root(repo_root: Path | str) -> Path:
    return Path(repo_root) / "data" / "tree-forests"


def validate_forest_id(forest_id: str) -> str:
    if not _FOREST_ID_RE.match(forest_id or ""):
        raise ValueError(f"invalid forest id: {forest_id!r}")
    return forest_id


def _load_forest(forest_dir: Path) -> dict[str, Any] | None:
    record = _read_json(forest_dir / "forest.json", max_bytes=_MAX_FOREST_BYTES)
    if not isinstance(record, dict) or record.get("schema") != FOREST_SCHEMA:
        return None
    return record


def _tree_doc(tree: Any) -> dict[str, Any] | None:
    return dict(tree) if isinstance(tree, Mapping) and tree.get("schema") == POLICY_TREE_SCHEMA else None


def _scores(scores: Any) -> dict[str, Any]:
    if not isinstance(scores, Mapping):
        return {}
    return {role: _pick(scores.get(role), _SCORE_FIELDS) for role in _SCORE_ROLES if isinstance(scores.get(role), Mapping)}


def _gate(verdict: Any) -> dict[str, Any] | None:
    if not isinstance(verdict, Mapping):
        return None
    out = _pick(verdict, _GATE_FIELDS)
    flips = verdict.get("flips")
    if isinstance(flips, Mapping):
        out["flips"] = _pick(flips, ("good", "bad", "sign_p"))
    return out


def _public_merges(merges: Any) -> dict[str, Any]:
    merges = merges if isinstance(merges, Mapping) else {}
    out: dict[str, Any] = {}
    fit = merges.get("fit")
    if isinstance(fit, Mapping):
        out["fit"] = {
            "tree": _tree_doc(fit.get("tree")),
            "scores": _scores(fit.get("scores")),
            "gate_vs_best": _gate(fit.get("gate_vs_best")),
            "splits": [
                _pick(row, ("leaf_id", "question", "gain", "p_value", "yes_label", "no_label"))
                for row in fit.get("splits") or [] if isinstance(row, Mapping)
            ],
        }
    halves = merges.get("split_halves")
    if isinstance(halves, Mapping):
        out["split_halves"] = {
            "trees": {str(k): list(v) for k, v in (halves.get("trees") or {}).items() if isinstance(v, list)},
            "convergence": _pick(halves.get("convergence"), (
                "mean_rule_jaccard", "mean_decision_agreement", "mean_path_agreement", "same_root_share")),
            "scores": {str(k): _scores(v) for k, v in (halves.get("scores") or {}).items()},
        }
    llm = merges.get("llm")
    if isinstance(llm, Mapping):
        out["llm"] = {
            **_pick(llm, ("model", "effort", "calls", "cost_usd", "skipped")),
            "error": str(llm["error"])[:240] if llm.get("error") else None,
            "tree": _tree_doc(llm.get("tree")),
            "rationale": str(llm["rationale"])[:4000] if llm.get("rationale") else None,
            "scores": _scores(llm.get("scores")),
            "gate_vs_best": _gate(llm.get("gate_vs_best")),
        }
    return out


def public_forest(record: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a forest record that the browser may see."""
    out = _pick(record, _FOREST_FIELDS)
    out["development_only"] = record.get("development_only") is True
    plan = record.get("split_plan")
    out["split_plan"] = Path(str(plan)).name if plan else None
    out["runs"] = [_pick(row, _FOREST_RUN_FIELDS) for row in record.get("runs") or [] if isinstance(row, Mapping)]
    out["readout"] = _pick(record.get("readout"), ("calls", "errors", "cost_usd", "questions", "stopped"))
    out["questions"] = [
        _pick(row, ("question_id", "question", "rule", "sign"))
        for row in record.get("questions") or [] if isinstance(row, Mapping)
    ]
    equivalence = record.get("equivalence")
    out["equivalence"] = _pick(equivalence, ("min_agreement", "min_overlap"))
    trees = record.get("trees") if isinstance(record.get("trees"), Mapping) else {}
    out["trees"] = {
        str(name): {"tree": _tree_doc(row.get("tree")), "scores": _scores(row.get("scores"))}
        for name, row in trees.items() if isinstance(row, Mapping) and _tree_doc(row.get("tree"))
    }
    convergence = record.get("convergence")
    if isinstance(convergence, Mapping):
        out["convergence"] = {
            **_pick(convergence, (
                "n_trees", "n_questions", "n_rules", "rules_by_trees_using", "recurring_question_share",
                "rules_in_every_tree", "root_rules", "mean_rule_jaccard", "mean_decision_agreement",
                "mean_path_agreement", "same_root_share")),
            "pairs": [
                _pick(row, ("a", "b", "rule_jaccard", "decision_agreement", "path_agreement", "same_root_rule"))
                for row in convergence.get("pairs") or [] if isinstance(row, Mapping)
            ],
        }
    out["merges"] = _public_merges(record.get("merges"))
    return out


def _forest_summary(record: Mapping[str, Any], forest_id: str) -> dict[str, Any]:
    trees = record.get("trees") if isinstance(record.get("trees"), Mapping) else {}
    merges = record.get("merges") if isinstance(record.get("merges"), Mapping) else {}
    return {
        "forest_id": record.get("forest_id") or forest_id,
        "area": record.get("area"),
        "status": record.get("status"),
        "live": bool(record.get("live")),
        "started_at": record.get("started_at"),
        "finished_at": record.get("finished_at"),
        "trees_requested": record.get("trees_requested"),
        "n_trees": len(trees),
        "max_depth": record.get("max_depth"),
        "models": list(record.get("models") or []),
        "cost_usd_total": record.get("cost_usd_total"),
        "best_single": record.get("best_single_by_validation_accuracy"),
        "merged": sorted(k for k in ("fit", "llm") if isinstance(merges.get(k), Mapping) and merges[k].get("tree")),
    }


def list_tree_forests(repo_root: Path | str, area: str | None = None) -> list[dict[str, Any]]:
    root = tree_forests_root(repo_root)
    out: list[dict[str, Any]] = []
    if not root.is_dir():
        return out
    for entry in root.iterdir():
        if not entry.is_dir() or not _FOREST_ID_RE.match(entry.name):
            continue
        record = _load_forest(entry)
        if record is None or (area and record.get("area") != area):
            continue
        out.append(_forest_summary(record, entry.name))
    out.sort(key=lambda row: (str(row.get("started_at") or ""), str(row["forest_id"])), reverse=True)
    return out


def handle_list_tree_forests(
    repo_root: Path | str, query: Mapping[str, list[str]] | None = None
) -> tuple[int, dict[str, Any]]:
    area = ((query or {}).get("area") or [""])[0].strip() or None
    return 200, {"forests": list_tree_forests(repo_root, area)}


def handle_get_tree_forest(repo_root: Path | str, forest_id: str) -> tuple[int, dict[str, Any]]:
    try:
        validate_forest_id(forest_id)
    except ValueError as excinfo:
        raise APIError(400, "validation_error", str(excinfo)) from excinfo
    root = tree_forests_root(repo_root).resolve()
    forest_dir = (root / forest_id).resolve()
    if forest_dir.parent != root or not forest_dir.is_dir():
        raise APIError(404, "not_found", f"unknown forest: {forest_id}")
    record = _load_forest(forest_dir)
    if record is None:
        raise APIError(404, "not_found", f"unknown forest: {forest_id}")
    return 200, {"forest": {**public_forest(record), "spend": run_spend(repo_root, forest_dir, record)}}
