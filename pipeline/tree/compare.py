"""Compare a tree run with a knowledge-graph run: quality, cost, iterations.

Both drivers write an ``experiment.json``. This module reduces each to the
same small summary and lines the two up:

* decision quality — system (majority-vote) macro-F1 and accuracy on the
  locked benchmark (test) items, under the starting and the final policy;
* cost — total spend, the part spent learning, the benchmark (test) readout, and
  the serving cost per 1,000 decisions under the final policy;
* time — cycles run, accepted changes, cycles to the best gate score, model
  calls and wall time;
* determinism — how often an outcome changes when the frozen policy is asked
  again with nothing cached.

It also checks that the comparison is fair: same area, same seed, the same
frozen split plan (so the same validation (gate) and benchmark (test) items) and the same
models. A failed check is reported next to the numbers, never hidden.

Nothing here calls a model; it only reads files a run already wrote.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

SYSTEM = "system"
TREE = "tree"
GRAPH = "graph"
# Reader-facing names of the split-plan roles (the identifiers stay as they are).
_ROLE_LABEL = {"validation": "benchmark (test)", "gate": "validation (gate)", "fit": "training"}


# ---------------------------------------------------------------------------
# Loading


def load_state(path: Path | str) -> dict[str, Any]:
    """Read an ``experiment.json`` (a file, or a run folder that holds one)."""
    target = Path(path)
    if target.is_dir():
        target = target / "experiment.json"
    return json.loads(target.read_text(encoding="utf-8"))


def resolve_state_path(ref: str, *, repo_root: Path | str, kind: str) -> Path:
    """A path as given, or an experiment id looked up under the repo's
    ``data/tree-experiments`` (tree) or ``data/experiments`` (graph)."""
    direct = Path(ref)
    if direct.exists():
        return direct / "experiment.json" if direct.is_dir() else direct
    folder = "tree-experiments" if kind == TREE else "experiments"
    return Path(repo_root) / "data" / folder / ref / "experiment.json"


def arm_kind(state: Mapping[str, Any]) -> str:
    return TREE if state.get("policy_kind") == TREE else GRAPH


def _ids_hash(ids: Sequence[str] | None) -> str | None:
    if not ids:
        return None
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def _system(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
    return dict((metrics or {}).get(SYSTEM) or {})


def _per_judge(metrics: Mapping[str, Any] | None, key: str = "macro_f1") -> dict[str, Any]:
    return {
        scorer: row.get(key)
        for scorer, row in sorted((metrics or {}).items())
        if scorer != SYSTEM and isinstance(row, dict)
    }


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _wall_seconds(state: Mapping[str, Any]) -> float | None:
    if isinstance(state.get("wall_s"), (int, float)):
        return float(state["wall_s"])
    start, end = _parse_time(state.get("started_at")), _parse_time(state.get("finished_at"))
    if start is None or end is None:
        return None
    return round((end - start).total_seconds(), 1)


def _gate_curve(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    curve = []
    for cycle in state.get("cycles") or []:
        row = _system((cycle.get("metrics") or {}).get("test"))
        curve.append({
            "k": cycle.get("k"),
            "status": cycle.get("status"),
            "system_macro_f1": row.get("macro_f1"),
            "system_accuracy": row.get("accuracy"),
        })
    return curve


def _cycles_to_best(curve: Sequence[Mapping[str, Any]]) -> int | None:
    """First cycle whose gate score is the run's best and beats the baseline."""
    if not curve:
        return None
    best_k, best = None, curve[0].get("system_macro_f1")
    for row in curve[1:]:
        value = row.get("system_macro_f1")
        if value is not None and (best is None or value > best):
            best, best_k = value, row.get("k")
    return best_k


def _ratio(part: Any, whole: Any) -> float | None:
    try:
        return round(float(part) / float(whole), 6) if part is not None and whole else None
    except (TypeError, ValueError):
        return None


def _validation_block(state: Mapping[str, Any]) -> dict[str, Any] | None:
    block = state.get("benchmark")
    if not isinstance(block, dict) or not block.get("start"):
        return None
    out: dict[str, Any] = {"n": block.get("n"), "split": block.get("split")}
    n_items = block.get("n")
    for tag in ("start", "final"):
        leg = block.get(tag) or {}
        system = _system(leg.get("metrics"))
        n_scored, accuracy = system.get("n"), system.get("accuracy")
        out[tag] = {
            "version": leg.get("version"),
            "system_macro_f1": system.get("macro_f1"),
            "system_accuracy": accuracy,
            "n_scored": n_scored,
            # The system score skips items with no majority (a two-judge
            # tie), so read it next to how many items it covers, and next to
            # accuracy over every item with no decision counted as wrong.
            "system_coverage": _ratio(n_scored, n_items),
            "system_accuracy_all_items": (
                None if accuracy is None or not n_scored or not n_items
                else round(accuracy * n_scored / n_items, 6)
            ),
            "per_judge_macro_f1": _per_judge(leg.get("metrics")),
            "per_judge_accuracy": _per_judge(leg.get("metrics"), "accuracy"),
        }
    start, final = out["start"]["system_macro_f1"], out["final"]["system_macro_f1"]
    out["delta_macro_f1"] = (
        None if start is None or final is None else round(final - start, 6)
    )
    if block.get("trajectory"):
        out["trajectory"] = block["trajectory"]
    document = block.get("document")
    if isinstance(document, dict) and document.get("metrics"):
        system = _system(document["metrics"])
        out["document"] = {
            "version": document.get("version"),
            "system_macro_f1": system.get("macro_f1"),
            "system_accuracy": system.get("accuracy"),
            "cost_per_1k_decisions_usd": document.get("cost_per_1k_decisions_usd"),
            "models": document.get("models"),
        }
    return out


# ---------------------------------------------------------------------------
# Per-arm summaries


def _common(state: Mapping[str, Any], arm: str) -> dict[str, Any]:
    splits = state.get("splits") or {}
    plan = state.get("split_plan") or {}
    curve = _gate_curve(state)
    cycles = [c for c in (state.get("cycles") or []) if c.get("k")]
    fit_seen: set[str] = set()
    for cycle in cycles:
        fit_seen.update(cycle.get("train_ids") or [])
    notes = state.get("notes") or {}
    return {
        "arm": arm,
        "experiment_id": state.get("experiment_id"),
        "area": state.get("area"),
        "seed": state.get("seed"),
        "status": state.get("status"),
        "dry_run": bool(state.get("dry_run")),
        "simulated": bool(notes.get("simulation")),
        "models": list(state.get("judge_models") or []),
        "drafter_model": state.get("drafter_model"),
        "gate_mode": state.get("gate_mode"),
        "epsilon": state.get("epsilon"),
        "split_plan_fingerprint": plan.get("fingerprint"),
        "gate_ids_sha256": _ids_hash(splits.get("test_ids")),
        "gate_n": len(splits.get("test_ids") or []),
        "fit_pool_n": splits.get("train_pool_n"),
        "iterations": {
            "cycles": len(cycles),
            "accepted": sum(1 for c in cycles if c.get("status") == "accepted"),
            "cycles_to_best_gate": _cycles_to_best(curve),
            "fit_items_seen": len(fit_seen),
        },
        "gate_curve": curve,
        "validation": _validation_block(state),
        "wall_s": _wall_seconds(state),
    }


def summarize_tree(state: Mapping[str, Any]) -> dict[str, Any]:
    out = _common(state, TREE)
    summary = state.get("summary") or {}
    ledger = state.get("ledger_total") or summary.get("ledger") or {}
    base, final = state.get("base_tree") or {}, state.get("current_tree") or {}
    out["policy"] = {
        "start": base.get("version"),
        "final": final.get("version"),
        "final_size": f"{final.get('n_leaves')} leaves, depth {final.get('max_depth')}",
        "fingerprint": final.get("fingerprint"),
    }
    out["iterations"]["accepted"] = int(state.get("n_accepted") or 0)
    readout = sum(
        float((ledger.get(phase) or {}).get("cost_usd") or 0.0)
        for phase in ("validation", "repeat", "document")
    )
    total = float(state.get("cost_usd_total") or 0.0)
    final_leg = ((state.get("benchmark") or {}).get("final") or {})
    decision_cost = final_leg.get("decision_cost") or {}
    out["cost"] = {
        "total_usd": round(total, 6),
        "learning_usd": round(total - readout, 6),
        "readout_usd": round(readout, 6),
        "serving_per_1k_decisions_usd": decision_cost.get("cost_per_1k_decisions_usd"),
        "serving_basis": (
            "logged cost of the answers on each item's path, final tree, benchmark (test) items"
            if decision_cost else "unavailable (no benchmark (test) readout)"
        ),
        "answers_per_decision": decision_cost.get("answers_per_decision"),
    }
    out["calls"] = {
        "judge_or_router": int(ledger.get("router_calls") or 0),
        "drafter": int(ledger.get("drafter_calls") or 0),
        "gate_agent": 0,
        "basis": "run ledger",
    }
    flip = state.get("flip_rate")
    if isinstance(flip, dict) and flip.get("repeats"):
        rates = [r.get("system_decision_flip_rate") for r in flip["repeats"]]
        rates = [r for r in rates if r is not None]
        out["flip_rate"] = {
            "role": flip.get("role"),
            "n": flip.get("n"),
            "repeats": len(flip["repeats"]),
            "system_decision_flip_rate": round(sum(rates) / len(rates), 4) if rates else None,
            "detail": flip["repeats"],
        }
    else:
        out["flip_rate"] = None
    return out


def _run_manifest(runs_root: Path | None, run_id: str | None) -> dict[str, Any] | None:
    if runs_root is None or not run_id:
        return None
    path = Path(runs_root) / run_id / "run_manifest.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _manifest_cost(manifest: Mapping[str, Any] | None) -> float | None:
    if manifest is None:
        return None
    total = (manifest.get("per_model_timing") or {}).get("total") or {}
    return round(float(total.get("total_cost_usd") or 0.0), 6)


def _manifest_calls(manifest: Mapping[str, Any] | None) -> int | None:
    if manifest is None:
        return None
    totals = manifest.get("totals") or {}
    return int(totals.get("completed_calls") or 0) + int(totals.get("errored_calls") or 0)


def summarize_graph(state: Mapping[str, Any], *, runs_root: Path | str | None = None) -> dict[str, Any]:
    """Summary of a knowledge-graph run. ``runs_root`` (``data/runs``) lets the
    readout legs be priced from their run manifests; without it the serving
    cost is reported as unavailable rather than guessed."""
    out = _common(state, GRAPH)
    root = Path(runs_root) if runs_root is not None else None
    out["policy"] = {
        "start": state.get("base_version"),
        "final": state.get("current_version"),
        "final_size": None,
        "fingerprint": None,
    }
    models = out["models"]
    n_models = max(1, len(models))
    cycles = state.get("cycles") or []
    gate_n = out["gate_n"]

    # Model calls: one per (image, judge) in every labeling leg.
    derived = 0
    run_ids: list[str] = []
    for cycle in cycles:
        if cycle.get("k") == 0:
            derived += gate_n * n_models
            run_ids.append(cycle.get("test_run_id"))
            continue
        derived += len(cycle.get("train_ids") or []) * n_models
        run_ids.append(cycle.get("train_run_id"))
        if cycle.get("candidate_run_id"):
            derived += len(cycle.get("test_ids") or []) * n_models or gate_n * n_models
            run_ids.append(cycle.get("candidate_run_id"))

    readout_cost: float | None = 0.0
    serving: float | None = None
    for block_name in ("benchmark", "holdout"):
        block = state.get(block_name)
        if not isinstance(block, dict):
            continue
        seen: set[str] = set()
        for tag in ("start", "final"):
            run_id = (block.get(tag) or {}).get("run_id")
            if not run_id or run_id in seen:
                continue
            seen.add(run_id)
            derived += int(block.get("n") or 0) * n_models
            run_ids.append(run_id)
            cost = _manifest_cost(_run_manifest(root, run_id))
            if cost is None:
                readout_cost = None
            elif readout_cost is not None:
                readout_cost += cost
            if block_name == "benchmark" and tag == "final" or (
                block_name == "benchmark" and tag == "start"
                and (block.get("final") or {}).get("run_id") == run_id
            ):
                n = int(block.get("n") or 0)
                serving = None if cost is None or not n else round(cost / n * 1000, 4)

    manifests = [_run_manifest(root, run_id) for run_id in run_ids if run_id]
    if manifests and all(m is not None for m in manifests):
        judge_calls = sum(_manifest_calls(m) or 0 for m in manifests)
        basis = "run manifests"
    else:
        judge_calls, basis = derived, "derived (images x judges per labeling leg)"

    total = float(state.get("cost_usd_total") or 0.0)
    out["cost"] = {
        "total_usd": round(total, 6),
        "learning_usd": None if readout_cost is None else round(total - readout_cost, 6),
        "readout_usd": None if readout_cost is None else round(readout_cost, 6),
        "serving_per_1k_decisions_usd": serving,
        "serving_basis": (
            "benchmark (test) leg under the final version, from its run manifest"
            if serving is not None else "unavailable (no run manifest for the benchmark (test) leg)"
        ),
        "answers_per_decision": 1.0,
    }
    out["calls"] = {
        "judge_or_router": judge_calls,
        "drafter": sum(1 for c in cycles if c.get("k") and (c.get("proposal_id") or c.get("drafter"))),
        "gate_agent": sum(
            1 for c in cycles if c.get("k") and (c.get("gate") or {}).get("gate_model")
        ),
        "basis": basis,
    }
    out["flip_rate"] = None
    return out


def summarize(state: Mapping[str, Any], *, runs_root: Path | str | None = None) -> dict[str, Any]:
    return summarize_tree(state) if arm_kind(state) == TREE else summarize_graph(
        state, runs_root=runs_root
    )


# ---------------------------------------------------------------------------
# Flip rate of a holistic judge panel, from repeated labeling runs


def flip_rate_from_votes(vote_sets: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any] | None:
    """How often labels change between the first vote set and each repeat.

    Each vote set is one labeling run's ``label_votes`` rows over the same
    items under the same policy with nothing cached. Reports the per-judge
    label flip rate and the system (majority-vote) decision flip rate.
    """
    if len(vote_sets) < 2:
        return None

    def _index(votes: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], str]:
        out: dict[tuple[str, str], str] = {}
        for vote in votes:
            labeler = str(vote.get("labeler_id") or vote.get("model_id") or "")
            out[(str(vote.get("image_id") or ""), labeler)] = str(vote.get("label"))
        return out

    def _majority(index: Mapping[tuple[str, str], str]) -> dict[str, str | None]:
        per_image: dict[str, list[str]] = {}
        for (image_id, _), label in index.items():
            per_image.setdefault(image_id, []).append(label)
        out: dict[str, str | None] = {}
        for image_id, labels in per_image.items():
            counts: dict[str, int] = {}
            for label in labels:
                counts[label] = counts.get(label, 0) + 1
            top = max(counts.values())
            winners = sorted(label for label, c in counts.items() if c == top)
            out[image_id] = winners[0] if len(winners) == 1 else None  # tie = undecided
        return out

    base = _index(vote_sets[0])
    base_system = _majority(base)
    repeats: list[dict[str, Any]] = []
    for number, votes in enumerate(vote_sets[1:], start=1):
        again = _index(votes)
        common = sorted(set(base) & set(again))
        per_judge: dict[str, list[int]] = {}
        for pair in common:
            per_judge.setdefault(pair[1], []).append(1 if base[pair] != again[pair] else 0)
        system = _majority(again)
        images = sorted(set(base_system) & set(system))
        repeats.append({
            "repeat": number,
            "n_votes_compared": len(common),
            "label_flip_rate_per_judge": {
                judge: round(sum(flags) / len(flags), 4) for judge, flags in sorted(per_judge.items())
            },
            "system_decision_flip_rate": (
                round(sum(1 for i in images if base_system[i] != system[i]) / len(images), 4)
                if images else None
            ),
        })
    rates = [r["system_decision_flip_rate"] for r in repeats
             if r["system_decision_flip_rate"] is not None]
    return {
        "role": "repeat labeling runs",
        "n": len({image_id for image_id, _ in base}),
        "repeats": len(repeats),
        "system_decision_flip_rate": round(sum(rates) / len(rates), 4) if rates else None,
        "detail": repeats,
    }


def flip_rate_from_run_dirs(run_dirs: Sequence[Path | str]) -> dict[str, Any] | None:
    from pipeline.scoring import _common as scoring_common

    vote_sets = [
        scoring_common.load_label_votes(Path(run_dir) / "label_votes.jsonl")
        for run_dir in run_dirs
    ]
    return flip_rate_from_votes(vote_sets)


# ---------------------------------------------------------------------------
# The comparison


def compare(tree: Mapping[str, Any], graph: Mapping[str, Any]) -> dict[str, Any]:
    """Line up a tree summary and a graph summary (see :func:`summarize`)."""
    t_val, g_val = tree.get("validation"), graph.get("validation")
    checks = {
        "same_area": tree.get("area") == graph.get("area"),
        "same_seed": tree.get("seed") == graph.get("seed"),
        "same_split_plan": bool(tree.get("split_plan_fingerprint"))
        and tree.get("split_plan_fingerprint") == graph.get("split_plan_fingerprint"),
        "same_gate_items": bool(tree.get("gate_ids_sha256"))
        and tree.get("gate_ids_sha256") == graph.get("gate_ids_sha256"),
        "same_models": sorted(tree.get("models") or []) == sorted(graph.get("models") or []),
        "same_drafter": tree.get("drafter_model") == graph.get("drafter_model"),
        "both_completed": tree.get("status") == "completed" and graph.get("status") == "completed",
        "both_live": not tree.get("dry_run") and not graph.get("dry_run"),
        "both_have_validation": bool(t_val) and bool(g_val),
        "same_validation_size": bool(t_val) and bool(g_val) and t_val.get("n") == g_val.get("n"),
    }
    warnings: list[str] = []
    if not checks["both_live"]:
        warnings.append(
            "At least one arm is a dry run (offline fakes). Its numbers are not "
            "measurements and must not be quoted as results."
        )
    if tree.get("simulated") or graph.get("simulated"):
        warnings.append(
            "The tree arm used a simulated signal (answers synthesized from gold "
            "labels). Its scores describe the simulator only."
        )
    if not checks["same_split_plan"]:
        warnings.append(
            "The arms did not record the same split plan fingerprint, so they may not "
            "have seen the same training (fit), validation (gate) and benchmark (test) items."
        )
    if not checks["same_gate_items"]:
        warnings.append("The arms were gated on different items.")
    if not checks["same_seed"]:
        warnings.append(
            "The arms used different seeds, so their training (fit) batches were not drawn in "
            "the same order."
        )
    if not checks["same_area"]:
        warnings.append("The arms ran on different areas.")
    if not checks["same_models"]:
        warnings.append("The arms used different model panels.")
    if not checks["same_drafter"]:
        warnings.append("The arms used different drafter models.")
    if checks["both_have_validation"] and not checks["same_validation_size"]:
        warnings.append("The arms scored benchmark (test) sets of different sizes.")
    if not checks["both_have_validation"]:
        warnings.append("At least one arm has no benchmark (test) readout (run it with "
                        "--validation-final).")
    if not checks["both_completed"]:
        warnings.append("At least one arm did not complete.")

    def _delta(a: Any, b: Any) -> float | None:
        if a is None or b is None:
            return None
        return round(float(a) - float(b), 6)

    def _final(block: Mapping[str, Any] | None, key: str) -> Any:
        return ((block or {}).get("final") or {}).get(key)

    deltas = {
        "validation_final_macro_f1": _delta(
            _final(t_val, "system_macro_f1"), _final(g_val, "system_macro_f1")
        ),
        "validation_final_accuracy": _delta(
            _final(t_val, "system_accuracy"), _final(g_val, "system_accuracy")
        ),
        "total_cost_usd": _delta(tree["cost"]["total_usd"], graph["cost"]["total_usd"]),
        "learning_cost_usd": _delta(tree["cost"]["learning_usd"], graph["cost"]["learning_usd"]),
        "serving_per_1k_decisions_usd": _delta(
            tree["cost"]["serving_per_1k_decisions_usd"],
            graph["cost"]["serving_per_1k_decisions_usd"],
        ),
        "model_calls": _delta(
            tree["calls"]["judge_or_router"], graph["calls"]["judge_or_router"]
        ),
        "cycles_to_best_gate": _delta(
            tree["iterations"]["cycles_to_best_gate"], graph["iterations"]["cycles_to_best_gate"]
        ),
    }
    fair = all(checks[k] for k in ("same_area", "same_split_plan", "same_gate_items",
                                   "same_models", "both_have_validation"))
    return {
        "schema": "rush-arm-comparison/1",
        "comparable": fair,
        "measured": checks["both_live"] and not tree.get("simulated"),
        "checks": checks,
        "warnings": warnings,
        "deltas_tree_minus_graph": deltas,
        "arms": {TREE: dict(tree), GRAPH: dict(graph)},
    }


# ---------------------------------------------------------------------------
# Markdown report


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _money(value: Any) -> str:
    return "n/a" if value is None else f"${float(value):.4f}"


def render_markdown(comparison: Mapping[str, Any]) -> str:
    tree, graph = comparison["arms"][TREE], comparison["arms"][GRAPH]
    t_val, g_val = tree.get("validation") or {}, graph.get("validation") or {}
    lines = [
        f"# Decision tree vs knowledge graph: {tree.get('area')}, seed {tree.get('seed')}",
        "",
        f"Tree run `{tree.get('experiment_id')}` against graph run "
        f"`{graph.get('experiment_id')}`.",
        "",
    ]
    if not comparison.get("measured"):
        lines += ["> NOT A MEASUREMENT. " + " ".join(comparison.get("warnings") or []), ""]
    elif comparison.get("warnings"):
        lines += [f"> {w}" for w in comparison["warnings"]] + [""]

    lines += ["## Fairness checks", ""]
    labels = {
        "same_area": "Same area",
        "same_seed": "Same seed",
        "same_split_plan": "Same frozen split plan",
        "same_gate_items": "Same gate items",
        "same_models": "Same model panel",
        "same_drafter": "Same drafter model",
        "both_completed": "Both runs completed",
        "both_live": "Both runs are live (not dry runs)",
        "both_have_validation": "Both have a benchmark (test) readout",
        "same_validation_size": "Same benchmark (test) size",
    }
    for key, label in labels.items():
        lines.append(f"- {label}: {_fmt(comparison['checks'].get(key))}")
    lines += [
        "",
        f"## Decision quality on the locked benchmark (test) items "
        f"(tree n={_fmt(t_val.get('n'))}, graph n={_fmt(g_val.get('n'))})",
        "",
        "| | tree | graph |",
        "| --- | --- | --- |",
        f"| Policy at start | {_fmt(tree['policy']['start'])} | {_fmt(graph['policy']['start'])} |",
        f"| Policy at end | {_fmt(tree['policy']['final'])} "
        f"({_fmt(tree['policy']['final_size'])}) | {_fmt(graph['policy']['final'])} |",
    ]
    for tag, title in (("start", "start"), ("final", "final")):
        t_leg, g_leg = t_val.get(tag) or {}, g_val.get(tag) or {}
        lines.append(f"| System macro-F1, {title} policy | {_fmt(t_leg.get('system_macro_f1'))} "
                     f"| {_fmt(g_leg.get('system_macro_f1'))} |")
        lines.append(f"| System accuracy, {title} policy | {_fmt(t_leg.get('system_accuracy'))} "
                     f"| {_fmt(g_leg.get('system_accuracy'))} |")
    t_fin, g_fin = t_val.get("final") or {}, g_val.get("final") or {}
    lines.append(f"| System coverage, final policy (items with a majority) | "
                 f"{_fmt(t_fin.get('system_coverage'))} | {_fmt(g_fin.get('system_coverage'))} |")
    lines.append(f"| System accuracy over all items, final policy (no majority counts "
                 f"as wrong) | {_fmt(t_fin.get('system_accuracy_all_items'))} "
                 f"| {_fmt(g_fin.get('system_accuracy_all_items'))} |")
    lines.append(f"| Change in macro-F1 | {_fmt(t_val.get('delta_macro_f1'))} "
                 f"| {_fmt(g_val.get('delta_macro_f1'))} |")
    document = t_val.get("document")
    if document:
        lines.append(f"| Final tree read as a document by the judges, macro-F1 | "
                     f"{_fmt(document.get('system_macro_f1'))} | |")
        lines.append(f"| Final tree read as a document by the judges, accuracy | "
                     f"{_fmt(document.get('system_accuracy'))} | |")
    t_judges = (t_val.get("final") or {}).get("per_judge_macro_f1") or {}
    g_judges = (g_val.get("final") or {}).get("per_judge_macro_f1") or {}
    t_acc = (t_val.get("final") or {}).get("per_judge_accuracy") or {}
    g_acc = (g_val.get("final") or {}).get("per_judge_accuracy") or {}
    for judge in sorted(set(t_judges) | set(g_judges)):
        lines.append(f"| Final macro-F1, {judge} | {_fmt(t_judges.get(judge))} "
                     f"| {_fmt(g_judges.get(judge))} |")
        lines.append(f"| Final accuracy, {judge} | {_fmt(t_acc.get(judge))} "
                     f"| {_fmt(g_acc.get(judge))} |")
    lines += [
        "",
        "Macro-F1 averages only the classes a policy ever predicts, so a policy that "
        "gives every item one label scores 0.667 on a balanced binary set. Read it next "
        "to accuracy.",
    ]

    lines += [
        "",
        "## Cost",
        "",
        "| | tree | graph |",
        "| --- | --- | --- |",
        f"| Total spend | {_money(tree['cost']['total_usd'])} | {_money(graph['cost']['total_usd'])} |",
        f"| Learning spend (before the benchmark (test) readout) | "
        f"{_money(tree['cost']['learning_usd'])} | {_money(graph['cost']['learning_usd'])} |",
        f"| Benchmark (test) readout spend | {_money(tree['cost']['readout_usd'])} "
        f"| {_money(graph['cost']['readout_usd'])} |",
        f"| Serving cost per 1,000 decisions, final policy | "
        f"{_money(tree['cost']['serving_per_1k_decisions_usd'])} "
        f"| {_money(graph['cost']['serving_per_1k_decisions_usd'])} |",
        f"| Model calls per decision and model | {_fmt(tree['cost']['answers_per_decision'])} "
        f"| {_fmt(graph['cost']['answers_per_decision'])} |",
        *([f"| Serving cost per 1,000 decisions, tree read as a document | "
           f"{_money(document.get('cost_per_1k_decisions_usd'))} | |"] if document else []),
        "",
        f"Serving cost basis. Tree: {tree['cost']['serving_basis']}. "
        f"Graph: {graph['cost']['serving_basis']}.",
        "",
        "## Time and iterations",
        "",
        "| | tree | graph |",
        "| --- | --- | --- |",
        f"| Cycles run | {tree['iterations']['cycles']} | {graph['iterations']['cycles']} |",
        f"| Accepted changes | {tree['iterations']['accepted']} "
        f"| {graph['iterations']['accepted']} |",
        f"| Cycles to the best gate score | {_fmt(tree['iterations']['cycles_to_best_gate'])} "
        f"| {_fmt(graph['iterations']['cycles_to_best_gate'])} |",
        f"| Training (fit) items seen | {tree['iterations']['fit_items_seen']} "
        f"| {graph['iterations']['fit_items_seen']} |",
        f"| Router or judge calls | {tree['calls']['judge_or_router']} "
        f"| {graph['calls']['judge_or_router']} |",
        f"| Drafter calls | {tree['calls']['drafter']} | {graph['calls']['drafter']} |",
        f"| Gate agent calls | {tree['calls']['gate_agent']} | {graph['calls']['gate_agent']} |",
        f"| Wall time (s) | {_fmt(tree.get('wall_s'), 1)} | {_fmt(graph.get('wall_s'), 1)} |",
        "",
        f"Call counts. Tree: {tree['calls']['basis']}. Graph: {graph['calls']['basis']}.",
        "",
        "## Gate score per cycle (system macro-F1 on the gate items)",
        "",
        "| cycle | tree | tree status | graph | graph status |",
        "| --- | --- | --- | --- | --- |",
    ]
    t_curve = {row["k"]: row for row in tree.get("gate_curve") or []}
    g_curve = {row["k"]: row for row in graph.get("gate_curve") or []}
    for k in sorted(set(t_curve) | set(g_curve), key=lambda v: (v is None, v)):
        t_row, g_row = t_curve.get(k) or {}, g_curve.get(k) or {}
        lines.append(
            f"| {k} | {_fmt(t_row.get('system_macro_f1'))} | {_fmt(t_row.get('status'))} "
            f"| {_fmt(g_row.get('system_macro_f1'))} | {_fmt(g_row.get('status'))} |"
        )
    trajectory = t_val.get("trajectory")
    if trajectory:
        lines += [
            "",
            "## Tree quality per accepted version (benchmark (test) images, no extra calls)",
            "",
            "| version | accepted at cycle | leaves | system macro-F1 | system accuracy |",
            "| --- | --- | --- | --- | --- |",
        ]
        for row in trajectory:
            lines.append(
                f"| {row.get('version')} | {row.get('accepted_at_cycle')} | {row.get('n_leaves')} "
                f"| {_fmt(row.get('system_macro_f1'))} | {_fmt(row.get('system_accuracy'))} |"
            )

    lines += ["", "## Determinism (outcomes that change on an uncached re-ask)", ""]
    for name, arm in (("Tree", tree), ("Graph", graph)):
        flip = arm.get("flip_rate")
        if not flip:
            lines.append(f"- {name}: not measured.")
            continue
        lines.append(
            f"- {name}: system decision flip rate {_fmt(flip.get('system_decision_flip_rate'))} "
            f"over {flip.get('repeats')} repeat(s) on {flip.get('n')} items ({_ROLE_LABEL.get(flip.get('role'), flip.get('role'))})."
        )
    lines += [
        "",
        "Given the same answers a tree always returns the same label; its flip rate "
        "measures only how often the routers change an answer. A graph judge re-reads "
        "the whole policy, so its flip rate is the judge's own run-to-run variation.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "GRAPH",
    "TREE",
    "arm_kind",
    "compare",
    "flip_rate_from_run_dirs",
    "flip_rate_from_votes",
    "load_state",
    "render_markdown",
    "resolve_state_path",
    "summarize",
    "summarize_graph",
    "summarize_tree",
]
