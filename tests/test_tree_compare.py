"""Tree run vs knowledge-graph run: summaries, fairness checks, the report."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from pipeline.tree import compare as cmp

MODELS = ["m1", "m2", "m3"]
GATE_IDS = [f"gate_{i:02d}" for i in range(10)]
PLAN = {"fingerprint": "f" * 64, "fit_n": 40, "gate_n": 10, "validation_n": 20}


def _metrics(f1: float, acc: float | None = None) -> dict[str, Any]:
    row = {"macro_f1": f1, "accuracy": acc if acc is not None else f1, "n": 20}
    return {"system": row, **{m: {"macro_f1": round(f1 - 0.05, 4), "accuracy": f1} for m in MODELS}}


def _tree_state() -> dict[str, Any]:
    return {
        "schema": "rush-tree-experiment/1", "policy_kind": "tree",
        "experiment_id": "texp-1", "area": "Generative_AI", "seed": 42, "status": "completed",
        "dry_run": False, "judge_models": MODELS, "drafter_model": "openai/gpt-5.5",
        "gate_mode": "metric", "epsilon": 0.0, "n_accepted": 2, "wall_s": 321.5,
        "split_plan": PLAN, "notes": {},
        "splits": {"test_ids": GATE_IDS, "train_pool_n": 40},
        "base_tree": {"version": "t0", "n_leaves": 1, "max_depth": 0},
        "current_tree": {"version": "t2", "n_leaves": 3, "max_depth": 2, "fingerprint": "abc"},
        "cost_usd_total": 1.5,
        "ledger_total": {
            "router_calls": 900, "drafter_calls": 3, "cost_usd": 1.5,
            "fit": {"cost_usd": 0.2}, "candidates": {"cost_usd": 0.5}, "gate": {"cost_usd": 0.3},
            "drafter": {"cost_usd": 0.1}, "validation": {"cost_usd": 0.3},
            "repeat": {"cost_usd": 0.1},
        },
        "cycles": [
            {"k": 0, "status": "baseline", "metrics": {"test": _metrics(0.50)}},
            {"k": 1, "status": "accepted", "train_ids": ["a", "b"], "metrics": {"test": _metrics(0.80)}},
            {"k": 2, "status": "skipped", "train_ids": ["c", "d"], "metrics": {"test": _metrics(0.80)}},
            {"k": 3, "status": "accepted", "train_ids": ["e"], "metrics": {"test": _metrics(0.90)}},
        ],
        "benchmark": {
            "n": 20, "split": "holdout",
            "start": {"version": "t0", "metrics": _metrics(0.50)},
            "final": {"version": "t2", "metrics": _metrics(0.88, 0.9),
                      "decision_cost": {"cost_per_1k_decisions_usd": 2.4,
                                        "answers_per_decision": 1.6}},
            "trajectory": [
                {"version": "t0", "accepted_at_cycle": 0, "n_leaves": 1,
                 "system_macro_f1": 0.5, "system_accuracy": 0.5},
                {"version": "t2", "accepted_at_cycle": 3, "n_leaves": 3,
                 "system_macro_f1": 0.88, "system_accuracy": 0.9},
            ],
        },
        "flip_rate": {"role": "validation", "n": 20, "tree": "t2", "repeats": [
            {"repeat": 1, "system_decision_flip_rate": 0.0},
            {"repeat": 2, "system_decision_flip_rate": 0.1},
        ]},
    }


def _graph_state() -> dict[str, Any]:
    return {
        "experiment_id": "exp-1", "area": "Generative_AI", "seed": 42, "status": "completed",
        "dry_run": False, "judge_models": list(reversed(MODELS)),
        "drafter_model": "openai/gpt-5.5", "gate_mode": "metric_only", "epsilon": 0.0,
        "base_version": "v0.1", "current_version": "v0.3", "cost_usd_total": 4.0,
        "started_at": "2026-12-20T10:00:00+00:00", "finished_at": "2026-12-20T10:10:30+00:00",
        "split_plan": PLAN, "splits": {"test_ids": list(reversed(GATE_IDS)), "train_pool_n": 40},
        "cycles": [
            {"k": 0, "status": "baseline", "test_run_id": "run-base",
             "metrics": {"test": _metrics(0.70)}},
            {"k": 1, "status": "accepted", "train_ids": ["a", "b"], "train_run_id": "run-t1",
             "candidate_run_id": "run-c1", "proposal_id": "p1",
             "gate": {"gate_model": None}, "metrics": {"test": _metrics(0.85)}},
            {"k": 2, "status": "skipped", "train_ids": ["c", "d"], "train_run_id": "run-t2",
             "candidate_run_id": "run-c2", "proposal_id": "p2",
             "gate": {"gate_model": "openai/gpt-5.5"}, "metrics": {"test": _metrics(0.85)}},
        ],
        "benchmark": {
            "n": 20, "split": "holdout",
            "start": {"version": "v0.1", "run_id": "run-v-start", "metrics": _metrics(0.72)},
            "final": {"version": "v0.3", "run_id": "run-v-final", "metrics": _metrics(0.84)},
        },
    }


def _runs_root(tmp_path: Path, costs: dict[str, float], calls: int = 60) -> Path:
    root = tmp_path / "runs"
    for run_id, cost in costs.items():
        (root / run_id).mkdir(parents=True)
        (root / run_id / "run_manifest.json").write_text(json.dumps({
            "per_model_timing": {"total": {"total_cost_usd": cost}},
            "totals": {"completed_calls": calls, "errored_calls": 0},
        }))
    return root


ALL_RUNS = {"run-base": 0.3, "run-t1": 0.1, "run-c1": 0.3, "run-t2": 0.1, "run-c2": 0.3,
            "run-v-start": 0.9, "run-v-final": 1.2}


def test_arm_kind_and_tree_summary() -> None:
    state = _tree_state()
    assert cmp.arm_kind(state) == cmp.TREE and cmp.arm_kind(_graph_state()) == cmp.GRAPH
    tree = cmp.summarize(state)
    assert tree["iterations"] == {"cycles": 3, "accepted": 2, "cycles_to_best_gate": 3,
                                  "fit_items_seen": 5}
    assert tree["cost"]["total_usd"] == 1.5 and tree["cost"]["readout_usd"] == 0.4
    assert tree["cost"]["learning_usd"] == pytest.approx(1.1)
    assert tree["cost"]["serving_per_1k_decisions_usd"] == 2.4
    assert tree["calls"] == {"judge_or_router": 900, "drafter": 3, "gate_agent": 0,
                             "basis": "run ledger"}
    assert tree["validation"]["delta_macro_f1"] == pytest.approx(0.38)
    assert tree["flip_rate"]["system_decision_flip_rate"] == 0.05
    assert tree["policy"]["final_size"] == "3 leaves, depth 2" and tree["wall_s"] == 321.5


def test_graph_summary_prices_the_validation_leg_from_run_manifests(tmp_path: Path) -> None:
    graph = cmp.summarize_graph(_graph_state(), runs_root=_runs_root(tmp_path, ALL_RUNS))
    assert graph["iterations"] == {"cycles": 2, "accepted": 1, "cycles_to_best_gate": 1,
                                   "fit_items_seen": 4}
    assert graph["cost"]["readout_usd"] == pytest.approx(2.1)
    assert graph["cost"]["learning_usd"] == pytest.approx(1.9)
    assert graph["cost"]["serving_per_1k_decisions_usd"] == pytest.approx(1.2 / 20 * 1000)
    assert graph["calls"]["judge_or_router"] == 7 * 60 and graph["calls"]["basis"] == "run manifests"
    assert graph["calls"]["drafter"] == 2 and graph["calls"]["gate_agent"] == 1
    assert graph["wall_s"] == 630.0 and graph["policy"] == {
        "start": "v0.1", "final": "v0.3", "final_size": None, "fingerprint": None}


def test_graph_summary_without_run_folders_says_so_instead_of_guessing() -> None:
    graph = cmp.summarize_graph(_graph_state(), runs_root=None)
    assert graph["cost"]["serving_per_1k_decisions_usd"] is None
    assert graph["cost"]["learning_usd"] is None and "unavailable" in graph["cost"]["serving_basis"]
    # baseline 10x3, two train legs 2x3 each, two candidate legs 10x3, two validation legs 20x3
    assert graph["calls"]["judge_or_router"] == 30 + 6 + 30 + 6 + 30 + 60 + 60
    assert graph["calls"]["basis"].startswith("derived")


def test_unchanged_policy_serves_from_the_start_leg(tmp_path: Path) -> None:
    state = _graph_state()
    state["benchmark"]["final"] = state["benchmark"]["start"]
    graph = cmp.summarize_graph(state, runs_root=_runs_root(tmp_path, ALL_RUNS))
    assert graph["cost"]["readout_usd"] == pytest.approx(0.9)       # counted once
    assert graph["cost"]["serving_per_1k_decisions_usd"] == pytest.approx(0.9 / 20 * 1000)


def test_fair_live_comparison_reports_deltas(tmp_path: Path) -> None:
    tree = cmp.summarize_tree(_tree_state())
    graph = cmp.summarize_graph(_graph_state(), runs_root=_runs_root(tmp_path, ALL_RUNS))
    result = cmp.compare(tree, graph)
    assert result["comparable"] and result["measured"] and not result["warnings"]
    assert all(result["checks"].values())
    deltas = result["deltas_tree_minus_graph"]
    assert deltas["validation_final_macro_f1"] == pytest.approx(0.04)
    assert deltas["total_cost_usd"] == pytest.approx(-2.5)
    assert deltas["serving_per_1k_decisions_usd"] == pytest.approx(2.4 - 60.0)
    assert deltas["cycles_to_best_gate"] == 2 and deltas["model_calls"] == 900 - 420

    report = cmp.render_markdown(result)
    assert "NOT A MEASUREMENT" not in report
    assert "| System macro-F1, final policy | 0.8800 | 0.8400 |" in report
    assert "| Total spend | $1.5000 | $4.0000 |" in report
    assert "| Cycles to the best gate score | 3 | 1 |" in report
    assert "| t2 | 3 | 3 | 0.8800 | 0.9000 |" in report
    assert "Tree: system decision flip rate 0.0500 over 2 repeat(s)" in report
    assert "Graph: not measured." in report


@pytest.mark.parametrize(("mutate", "failed_check", "still_comparable"), [
    (lambda t, g: g["split_plan"].update(fingerprint="0" * 64), "same_split_plan", False),
    (lambda t, g: g["splits"].update(test_ids=GATE_IDS[:-1]), "same_gate_items", False),
    (lambda t, g: g.update(judge_models=["m1", "m2", "other"]), "same_models", False),
    (lambda t, g: g.update(benchmark=None), "both_have_validation", False),
    (lambda t, g: g.update(seed=7), "same_seed", True),
    (lambda t, g: g.update(drafter_model="other"), "same_drafter", True),
    (lambda t, g: t.update(status="stopped_budget"), "both_completed", True),
])
def test_unfair_comparisons_are_flagged(mutate, failed_check: str, still_comparable: bool) -> None:
    tree_state, graph_state = _tree_state(), copy.deepcopy(_graph_state())
    graph_state["split_plan"] = dict(graph_state["split_plan"])
    mutate(tree_state, graph_state)
    result = cmp.compare(cmp.summarize_tree(tree_state), cmp.summarize_graph(graph_state))
    assert result["checks"][failed_check] is False
    assert result["comparable"] is still_comparable
    assert result["warnings"]


def test_dry_or_simulated_arms_are_never_presented_as_measurements() -> None:
    tree_state = _tree_state()
    tree_state.update(dry_run=True, notes={"simulation": {"accuracy": 0.9}})
    result = cmp.compare(cmp.summarize_tree(tree_state), cmp.summarize_graph(_graph_state()))
    assert result["measured"] is False and result["checks"]["both_live"] is False
    report = cmp.render_markdown(result)
    assert report.count("NOT A MEASUREMENT") == 1 and "simulator" in report


def test_flip_rate_from_repeat_votes() -> None:
    def votes(overrides: dict[tuple[str, str], str]) -> list[dict[str, str]]:
        rows = []
        for i in range(10):
            for model in MODELS:
                label = overrides.get((f"img{i}", model), "gen_ai")
                rows.append({"image_id": f"img{i}", "labeler_id": model, "label": label})
        return rows

    base = votes({})
    one_judge = votes({("img0", "m1"): "not_gen_ai", ("img1", "m1"): "not_gen_ai"})
    majority = votes({("img0", "m1"): "not_gen_ai", ("img0", "m2"): "not_gen_ai"})
    result = cmp.flip_rate_from_votes([base, one_judge, majority])
    first, second = result["detail"]
    assert first["label_flip_rate_per_judge"] == {"m1": 0.2, "m2": 0.0, "m3": 0.0}
    assert first["system_decision_flip_rate"] == 0.0      # the majority held
    assert second["system_decision_flip_rate"] == 0.1     # img0 flipped
    assert result["system_decision_flip_rate"] == 0.05 and result["n"] == 10
    assert cmp.flip_rate_from_votes([base]) is None


def test_state_paths_resolve_by_id_or_path(tmp_path: Path) -> None:
    run = tmp_path / "data" / "tree-experiments" / "texp-9"
    run.mkdir(parents=True)
    (run / "experiment.json").write_text(json.dumps(_tree_state()))
    by_id = cmp.resolve_state_path("texp-9", repo_root=tmp_path, kind=cmp.TREE)
    assert by_id == run / "experiment.json"
    assert cmp.resolve_state_path(str(run), repo_root=tmp_path, kind=cmp.TREE) == by_id
    assert cmp.load_state(run)["experiment_id"] == "texp-1"
    graph = cmp.resolve_state_path("exp-9", repo_root=tmp_path, kind=cmp.GRAPH)
    assert graph == tmp_path / "data" / "experiments" / "exp-9" / "experiment.json"


def test_report_shows_coverage_and_accuracy_over_all_items(tmp_path: Path) -> None:
    graph_state = _graph_state()
    # Two judges tied on 6 of the 20 validation items: the system scored 14.
    graph_state["benchmark"]["final"]["metrics"]["system"].update(n=14, accuracy=0.9)
    tree = cmp.summarize_tree(_tree_state())
    graph = cmp.summarize_graph(graph_state, runs_root=_runs_root(tmp_path, ALL_RUNS))
    final = graph["validation"]["final"]
    assert final["system_coverage"] == pytest.approx(0.7)
    assert final["system_accuracy_all_items"] == pytest.approx(0.63)
    assert final["per_judge_accuracy"]["m1"] == pytest.approx(0.84)
    report = cmp.render_markdown(cmp.compare(tree, graph))
    assert "| System coverage, final policy (items with a majority) | 1.0000 | 0.7000 |" in report
    assert "no majority counts as wrong) | 0.9000 | 0.6300 |" in report
    assert "| Final accuracy, m1 |" in report and "scores 0.667" in report
