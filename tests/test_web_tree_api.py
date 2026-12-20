"""The read-only API for decision-tree runs.

The fixtures write the two file shapes the tree runner produces
(``rush-tree-experiment/1`` and ``rush-policy-tree/1``) by hand, so these tests
do not need the tree package.
"""
from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path

import pytest

from pipeline.web import handlers_tree
from pipeline.web._safety import APIError
from pipeline.web.server import create_server

FINGERPRINT = "f" * 64


def _metrics(macro_f1: float) -> dict:
    row = {
        "accuracy": macro_f1, "macro_f1": macro_f1, "macro_precision": macro_f1,
        "macro_recall": macro_f1, "macro_fpr": 0.1, "macro_fnr": 0.2, "n": 4, "n_abstained": 0,
        "per_class": {"gen_ai": {"recall": 0.9, "fpr": 0.1, "precision": 0.8, "f1": 0.85, "support": 2}},
    }
    return {"system": row, "openai/gpt-6-luna-low": row}


def _tree(version: str, nodes: list[dict]) -> dict:
    return {
        "schema": "rush-policy-tree/1", "version": version, "area": "Generative_AI",
        "classes": ["gen_ai", "not_gen_ai"], "nodes": nodes,
        "n_leaves": sum(1 for n in nodes if n["kind"] == "leaf"),
        "max_depth": max(n["node_id"].count(".") for n in nodes),
        "fingerprint": version * 8,
    }


def _write_tree_run(root: Path, run_id: str, *, area: str = "Generative_AI",
                    started: str = "2026-12-19T07:00:00Z", simulated: bool = False) -> Path:
    run = root / "data" / "tree-experiments" / run_id
    (run / "trees").mkdir(parents=True)
    t0 = _tree("t0", [{"kind": "leaf", "label": "gen_ai", "node_id": "r"}])
    t1 = _tree("t1", [
        {"kind": "question", "label": "gen_ai", "node_id": "r", "question": "Is the text garbled?",
         "question_id": "q_1", "default_branch": "no"},
        {"kind": "leaf", "label": "not_gen_ai", "node_id": "r.n"},
        {"kind": "leaf", "label": "gen_ai", "node_id": "r.y"},
    ])
    (run / "trees" / "t0.json").write_text(json.dumps(t0), encoding="utf-8")
    (run / "trees" / "t1.json").write_text(json.dumps(t1), encoding="utf-8")
    (run / "trees" / "k1.s0.candidate.json").write_text(json.dumps(t1), encoding="utf-8")
    (run / "trees" / "notes.json").write_text("{}", encoding="utf-8")
    state = {
        "schema": "rush-tree-experiment/1", "experiment_id": run_id, "area": area,
        "policy_kind": "tree", "status": "completed", "phase": "completed", "dry_run": simulated,
        "seed": 42, "k_max": 1, "judge_models": ["openai/gpt-6-luna-low"],
        "drafter_model": "openai/gpt-6.2-sol-medium", "started_at": started,
        "finished_at": started, "n_accepted": 1, "cost_usd_total": 1.25,
        "base_tree": {"version": "t0", "n_leaves": 1, "n_questions": 0, "max_depth": 0, "fingerprint": "a"},
        "current_tree": {"version": "t1", "n_leaves": 2, "n_questions": 1, "max_depth": 1, "fingerprint": "b"},
        "config": {"k_max": 1, "models": ["openai/gpt-6-luna-low"], "init_tree": "/Users/someone/seed.json",
                   "carry_over": 1, "refine_rounds": 2, "gate_objective": "recall_fpr",
                   "gate_rel_tol": 0.05, "gate_abs_tol": 0.0, "gate_min_items": 1,
                   "gate_basis": "all", "gate_recall_tol": 0.03, "gate_fpr_tol": 0.03,
                   "gate_flip_alpha": 0.1},
        "split_plan": {"area": area, "fingerprint": FINGERPRINT, "seed": 42, "fit_n": 4, "gate_n": 4,
                       "validation_n": 4, "fit_ids_sha256": "x"},
        "splits": {"pool_split": "dev_golden", "test_ids": ["a", "b", "c", "d"], "train_pool_n": 4,
                   "validation_locked": True, "validation_n": 4, "validation_split": "holdout"},
        "summary": {"gate_macro_f1_start": 0.5, "gate_macro_f1_final": 0.75},
        "benchmark": {"n": 4, "split": "holdout", "start": {"version": "t0", "metrics": _metrics(0.5)},
                      "final": {"version": "t1", "metrics": _metrics(0.75)}},
        "cycles": [
            {"k": 0, "status": "baseline", "metrics": {"test": _metrics(0.5)}},
            {"k": 1, "status": "accepted", "train_ids": ["secret_item_1"], "metrics": {"test": _metrics(0.75)},
             "splits": [{"leaf_id": "r", "status": "accepted", "new_version": "t1",
                         "example_ids": ["secret_item_2"],
                         "drafter": [{"model": "m", "error": "E" * 900, "n_calls": 1}]}]},
        ],
        "notes": {"manifest": "/Users/someone/private/manifest.jsonl", "manifest_rel": "~/private/manifest.jsonl",
                  **({"simulation": {"accuracy": 0.9, "warning": "simulated"}} if simulated else {})},
    }
    (run / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    return run


def _write_graph_run(root: Path, run_id: str, *, fingerprint: str | None, area: str = "Generative_AI") -> None:
    run = root / "data" / "experiments" / run_id
    run.mkdir(parents=True)
    state = {
        "experiment_id": run_id, "run_number": 3, "area": area, "seed": 42, "status": "completed",
        "dry_run": False, "judge_models": ["openai/gpt-6-luna-low"],
        "drafter_model": "openai/gpt-6.2-sol-medium", "cost_usd_total": 2.5,
        "base_version": "v0.1", "current_version": "v3.1",
        "cycles": [
            {"k": 0, "status": "baseline", "metrics": {"test": _metrics(0.6)}},
            {"k": 1, "status": "accepted", "metrics": {"test": _metrics(0.7)}},
            {"k": 2, "status": "skipped", "metrics": {"test": _metrics(0.7)}},
        ],
        "benchmark": {"n": 4, "split": "holdout", "start": {"version": "v0.1", "metrics": _metrics(0.6)},
                      "final": {"version": "v3.1", "metrics": _metrics(0.7)}},
    }
    if fingerprint:
        state["split_plan"] = {"fingerprint": fingerprint}
    (run / "experiment.json").write_text(json.dumps(state), encoding="utf-8")


def test_list_is_empty_without_the_folder(tmp_path: Path) -> None:
    status, body = handlers_tree.handle_list_tree_experiments(tmp_path)
    assert (status, body) == (200, {"experiments": []})


def test_list_is_newest_first_and_filters_by_area(tmp_path: Path) -> None:
    _write_tree_run(tmp_path, "texp-old", started="2026-12-19T07:00:00Z")
    _write_tree_run(tmp_path, "texp-new", started="2026-12-20T07:00:00Z", simulated=True)
    _write_tree_run(tmp_path, "texp-mnist", area="MNIST_Digits")
    # Folders that are not tree runs are skipped without an error.
    (tmp_path / "data" / "tree-experiments" / "texp-broken").mkdir()
    (tmp_path / "data" / "tree-experiments" / "texp-broken" / "experiment.json").write_text("{", encoding="utf-8")
    (tmp_path / "data" / "tree-experiments" / "notes").mkdir()

    _, body = handlers_tree.handle_list_tree_experiments(tmp_path, {"area": ["Generative_AI"]})
    rows = body["experiments"]
    assert [row["experiment_id"] for row in rows] == ["texp-new", "texp-old"]
    assert rows[0]["simulated"] is True and rows[0]["dry_run"] is True
    assert rows[1]["simulated"] is False
    assert rows[1]["final_tree"] == {"version": "t1", "n_leaves": 2, "n_questions": 1, "max_depth": 1}
    assert rows[1]["gate_macro_f1_final"] == 0.75
    assert rows[1]["split_plan_fingerprint"] == FINGERPRINT
    assert rows[1]["has_validation"] is True

    _, everything = handlers_tree.handle_list_tree_experiments(tmp_path)
    assert len(everything["experiments"]) == 3


def test_detail_returns_accepted_trees_and_hides_local_details(tmp_path: Path) -> None:
    _write_tree_run(tmp_path, "texp-one")
    status, body = handlers_tree.handle_get_tree_experiment(tmp_path, "texp-one")
    assert status == 200
    # Only accepted versions, in order. Candidate trees and stray files are left out.
    assert list(body["trees"]) == ["t0", "t1"]
    assert body["trees"]["t1"]["nodes"][0]["question"] == "Is the text garbled?"

    state = body["experiment"]
    text = json.dumps(body)
    assert "/Users/someone" not in text
    assert "secret_item" not in text
    assert "notes" not in state
    assert "init_tree" not in state["config"]
    assert "manifest" not in text
    assert state["config"]["gate_objective"] == "recall_fpr" and state["config"]["gate_min_items"] == 1
    assert state["config"]["carry_over"] == 1 and state["config"]["refine_rounds"] == 2
    assert state["config"]["gate_basis"] == "all"
    assert state["config"]["gate_recall_tol"] == 0.03 and state["config"]["gate_fpr_tol"] == 0.03
    assert state["config"]["gate_flip_alpha"] == 0.1
    assert "test_ids" not in state["splits"] and state["splits"]["gate_n"] == 4
    assert "fit_ids_sha256" not in state["split_plan"]
    assert state["simulated"] is False
    assert len(state["cycles"][1]["splits"][0]["drafter"][0]["error"]) == 240
    assert state["benchmark"]["final"]["metrics"]["system"]["macro_recall"] == 0.75


def test_detail_marks_a_simulated_run(tmp_path: Path) -> None:
    _write_tree_run(tmp_path, "texp-sim", simulated=True)
    _, body = handlers_tree.handle_get_tree_experiment(tmp_path, "texp-sim")
    assert body["experiment"]["simulated"] is True
    assert body["experiment"]["simulation"] == {"accuracy": 0.9, "warning": "simulated"}


def test_detail_pairs_graph_runs_on_the_same_split_plan(tmp_path: Path) -> None:
    _write_tree_run(tmp_path, "texp-one")
    _write_graph_run(tmp_path, "exp-same", fingerprint=FINGERPRINT)
    _write_graph_run(tmp_path, "exp-other-plan", fingerprint="0" * 64)
    _write_graph_run(tmp_path, "exp-no-plan", fingerprint=None)
    _write_graph_run(tmp_path, "exp-other-area", fingerprint=FINGERPRINT, area="MNIST_Digits")
    _write_graph_run(tmp_path, "_exp-hidden", fingerprint=FINGERPRINT)

    _, body = handlers_tree.handle_get_tree_experiment(tmp_path, "texp-one")
    graph = body["graph_runs"]
    assert [row["experiment_id"] for row in graph["matched"]] == ["exp-same"]
    assert graph["other_runs_in_area"] == 2
    row = graph["matched"][0]
    assert row["cycles"] == 2 and row["accepted"] == 1 and row["cycles_to_best_gate"] == 1
    assert row["validation"]["final"]["macro_f1"] == 0.7
    assert row["validation"]["final"]["per_class"]["gen_ai"]["recall"] == 0.9
    assert row["checks"] == {
        "same_seed": True, "same_models": True, "same_drafter": True,
        "both_completed": True, "both_live": True,
    }


@pytest.mark.parametrize("bad", ["", "exp-1", "texp-", "texp-../x", "texp-a/b", "texp-" + "a" * 90, "texp-a.b"])
def test_detail_rejects_ids_that_are_not_tree_runs(tmp_path: Path, bad: str) -> None:
    with pytest.raises(APIError) as excinfo:
        handlers_tree.handle_get_tree_experiment(tmp_path, bad)
    assert excinfo.value.status == 400


def test_detail_404s_for_an_unknown_run(tmp_path: Path) -> None:
    (tmp_path / "data" / "tree-experiments").mkdir(parents=True)
    with pytest.raises(APIError) as excinfo:
        handlers_tree.handle_get_tree_experiment(tmp_path, "texp-missing")
    assert excinfo.value.status == 404


@pytest.fixture
def web_server(tmp_path: Path):
    (tmp_path / "data" / "runs").mkdir(parents=True)
    _write_tree_run(tmp_path, "texp-http")
    server = create_server(host="127.0.0.1", port=0, repo_root=tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def _request(server, method: str, path: str) -> tuple[int, dict]:
    host, port = server.server_address
    conn = http.client.HTTPConnection(host, port, timeout=2)
    try:
        conn.request(method, path, body=b"{}" if method == "POST" else None,
                     headers={"Content-Type": "application/json"} if method == "POST" else {})
        response = conn.getresponse()
        raw = response.read()
        try:
            return response.status, (json.loads(raw) if raw else {})
        except json.JSONDecodeError:  # a static 404 is an HTML page
            return response.status, {}
    finally:
        conn.close()


def test_routes_are_served_and_read_only(web_server) -> None:
    status, body = _request(web_server, "GET", "/api/tree-experiments?area=Generative_AI")
    assert status == 200 and [row["experiment_id"] for row in body["experiments"]] == ["texp-http"]

    status, body = _request(web_server, "GET", "/api/tree-experiments/texp-http")
    assert status == 200 and list(body["trees"]) == ["t0", "t1"]

    status, _ = _request(web_server, "GET", "/api/tree-experiments/texp-missing")
    assert status == 404
    status, _ = _request(web_server, "GET", "/api/tree-experiments/texp-http/trees")
    assert status == 404
    # Nothing under this route accepts a write.
    status, _ = _request(web_server, "POST", "/api/tree-experiments")
    assert status in {404, 405}
    status, _ = _request(web_server, "POST", "/api/tree-experiments/texp-http")
    assert status in {404, 405}
    # The run folder itself is not a static path.
    status, _ = _request(web_server, "GET", "/data/tree-experiments/texp-http/experiment.json")
    assert status == 404
