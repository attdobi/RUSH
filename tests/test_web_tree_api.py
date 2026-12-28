"""The read-only API for decision-tree runs.

The fixtures write the two file shapes the tree runner produces
(``rush-tree-experiment/1`` and ``rush-policy-tree/1``) by hand, so these tests
do not need the tree package.
"""
from __future__ import annotations

import http.client
import json
import os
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
    (run / "trees" / "k1.json").write_text(json.dumps({**t1, "version": "k1"}), encoding="utf-8")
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
        "grown_tree": {"version": "k1", "n_leaves": 2, "n_questions": 1, "max_depth": 1, "fingerprint": "c"},
        "growth_stopped": "No leaf had enough mistakes left.",
        "pool": [{"question_id": "q_1", "question": "Is it round?", "step": 1, "status": "ranked", "tried": []}],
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
    assert rows[1]["grown_tree"] == {"version": "k1", "n_leaves": 2, "n_questions": 1, "max_depth": 1}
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
    # Kept versions first, then the working tree of each iteration that added a question.
    assert list(body["trees"]) == ["t0", "t1", "k1"]
    assert body["experiment"]["growth_stopped"] == "No leaf had enough mistakes left."
    assert [draft["question"] for draft in body["experiment"]["pool"]] == ["Is it round?"]
    assert body["experiment"]["grown_tree"]["version"] == "k1"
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


def test_detail_names_the_graph_that_a_tree_starts_from(tmp_path: Path) -> None:
    file = _write_tree_run(tmp_path, "texp-below") / "experiment.json"
    _, body = handlers_tree.handle_get_tree_experiment(tmp_path, "texp-below")
    assert "start_policy" not in body["experiment"]
    state = json.loads(file.read_text())
    start = {"record": "exp-20261223T060733-a7a071", "version": "v2.0", "rules": ["A digit with a loop is not a 1."]}
    state["notes"]["start_policy"] = {**start, "file": "/Users/someone/graph.json"}
    file.write_text(json.dumps(state))
    _, body = handlers_tree.handle_get_tree_experiment(tmp_path, "texp-below")
    assert body["experiment"]["start_policy"] == start and "/Users/someone" not in json.dumps(body)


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


def _image_row(image_id: str, answers: str, truth: str = "flag", missed: int = 0) -> dict:
    """One line of traces/gate-<version>.jsonl, with answers such as "yn"."""
    nodes = ["r"]
    for letter in answers:
        nodes.append(f"{nodes[-1]}.{letter}")
    return {
        "image_id": image_id, "model_id": "openai/gpt-6-luna-low", "truth": truth, "label": "flag",
        "leaf_id": nodes[-1], "n_defaulted": missed, "cost_usd": 0.1, "tree_fingerprint": "x",
        "path": [{"node_id": node, "question_id": "q", "answer": {"y": "yes", "n": "no"}[letter],
                  "branch_confidence": 0.9, "p_yes": 0.9, "error": "private words",
                  **({"reason": "It closes at the top."} if node == "r" else {})}
                 for node, letter in zip(nodes, answers)],
    }


def test_images_are_served_with_their_path_through_the_tree(tmp_path: Path) -> None:
    run = _write_tree_run(tmp_path, "texp-paths", area="Flagged_Digits")
    folder = "data/images/mnist-classification/hidden-rule-simple"
    (tmp_path / folder).mkdir(parents=True)
    for name in ("hr1_validation_001", "hr1_validation_002", "hr1_final_001"):
        (tmp_path / folder / f"{name}.png").write_bytes(b"png")
    (run / "traces").mkdir()

    def write(name: str, *rows: dict) -> None:
        (run / "traces" / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    first, second = _image_row("hr1_validation_001", "yn"), _image_row("hr1_validation_002", "n", missed=1)
    write("gate-k4.jsonl", first)
    write("gate-t0.jsonl", first, second, _image_row("hr1_final_001", "y"), _image_row("hr1_validation_003", "y"))
    # A version whose images the site does not show, and records of another kind.
    write("gate-t1.jsonl", _image_row("golden_0001", "y"))
    write("validation-t0.jsonl", first)

    _, detail = handlers_tree.handle_get_tree_experiment(tmp_path, "texp-paths")
    assert detail["traced"] == ["t0", "k4"]
    status, body = handlers_tree.handle_get_tree_images(tmp_path, "texp-paths", "t0")
    assert status == 200 and body["version"] == "t0"
    # The final image has not been read yet, and the last one has no picture here.
    assert [row["id"] for row in body["images"]] == ["hr1_validation_001", "hr1_validation_002"]
    assert body["images"][0] == {
        "id": "hr1_validation_001", "src": f"{folder}/hr1_validation_001.png", "judge": "openai/gpt-6-luna-low",
        "truth": "flag", "label": "flag", "leaf": "r.y.n",
        "path": [{"node": "r", "answer": "yes", "p": 0.9, "reason": "It closes at the top."},
                 {"node": "r.y", "answer": "no", "p": 0.9, "reason": None}],
    }
    # A default branch led it to a prediction, but the run counts it as unanswered.
    assert body["images"][1]["label"] is None
    assert "private words" not in json.dumps(body)
    for version in ("t1", "t9", "../t0", "s0"):
        with pytest.raises(APIError) as excinfo:
            handlers_tree.handle_get_tree_images(tmp_path, "texp-paths", version)
        assert excinfo.value.status == 404


def test_a_few_images_stand_for_every_place_of_the_tree(tmp_path: Path) -> None:
    run = _write_tree_run(tmp_path, "texp-few", area="Flagged_Digits")
    folder = tmp_path / "data/images/mnist-classification/hidden-rule-simple"
    folder.mkdir(parents=True)
    names = [f"hr1_validation_{number:03d}" for number in range(40)]
    for name in names:
        (folder / f"{name}.png").write_bytes(b"png")
    (run / "traces").mkdir()
    rows = [_image_row(name, "y" if at < 30 else "n", truth="flag" if at else "pass") for at, name in enumerate(names)]
    (run / "traces/gate-t1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)), encoding="utf-8")

    _, body = handlers_tree.handle_get_tree_images(tmp_path, "texp-few", "t1", some=True)
    assert body["version"] == "t1" and (body["answers"], body["judges"]) == (40, 1)
    question, leaf = body["nodes"]["r"], body["nodes"]["r.y"]
    assert {side: (group["n"], group["wrong"], len(group["rows"])) for side, group in question.items()} == {"yes": (30, 1, 5), "no": (10, 0, 5)}
    assert leaf["wrong"]["n"] == 1 and leaf["right"]["n"] == 29
    # Taken at even distances in the order of the names, and an image shown twice is sent once.
    assert [body["rows"][at]["id"] for at in question["yes"]["rows"]] == [names[at] for at in (0, 6, 12, 18, 24)]
    assert question["yes"]["rows"][0] == leaf["wrong"]["rows"][0]
    assert len({row["id"] for row in body["rows"]}) == len(body["rows"])


def test_an_image_without_an_answer_stands_once_at_the_question_it_got(tmp_path: Path) -> None:
    run = _write_tree_run(tmp_path, "texp-lost", area="Flagged_Digits")
    folder = tmp_path / "data/images/mnist-classification/hidden-rule-simple"
    folder.mkdir(parents=True)
    names = [f"hr1_validation_{number:03d}" for number in range(2)]
    for name in names:
        (folder / f"{name}.png").write_bytes(b"png")
    (run / "traces").mkdir()
    lost, read = (_image_row(name, "y", truth="flag") for name in names)
    lost.update(leaf_id="r", label=None, path=[{**lost["path"][0], "answer": "unknown"}])
    (run / "traces/gate-t1.jsonl").write_text(json.dumps(lost) + "\n" + json.dumps(read) + "\n", encoding="utf-8")
    _, body = handlers_tree.handle_get_tree_images(tmp_path, "texp-lost", "t1", some=True)
    assert {side: (group["n"], group["wrong"]) for side, group in body["nodes"]["r"].items()} == {
        "unknown": (1, 1), "yes": (1, 0)}


def test_a_learned_question_names_the_images_behind_it(tmp_path: Path) -> None:
    run = _write_tree_run(tmp_path, "texp-behind", area="Flagged_Digits")
    folder = tmp_path / "data/images/mnist-classification/hidden-rule-simple"
    folder.mkdir(parents=True)
    for name in ("hr1_training_001", "hr1_training_002", "hr1_validation_001"):
        (folder / f"{name}.png").write_bytes(b"png")
    tree = json.loads((run / "trees/t1.json").read_text(encoding="utf-8"))
    tree["nodes"][0]["provenance"] = {"cycle": 1}
    (run / "trees/t1.json").write_text(json.dumps(tree), encoding="utf-8")
    state = json.loads((run / "experiment.json").read_text(encoding="utf-8"))
    state["cycles"][1]["splits"] = [{
        "leaf_id": "r", "status": "accepted", "leaf_label": "flag",
        "chosen": {"question_id": "q_1", "yes_label": "flag", "no_label": "pass"},
        "gate": {"flips": {"good": 9, "bad": 1, "readings": 3, "good_ids": ["hr1_validation_001", "hr1_final_001"], "bad_ids": []}}}]
    (run / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    (run / "agents").mkdir()

    def wrote(name: str, question: str, *images: str) -> None:
        examples = [{"image_id": image, "truth": "flag", "notes": "private words"} for image in images]
        (run / "agents" / name).write_text(json.dumps({"raw_response": json.dumps({"question": question}), "messages": [
            {"role": "system", "content": "x"},
            {"role": "user", "content": [{"type": "text", "text": json.dumps({"examples": examples})}, {"type": "image"}]}]}), encoding="utf-8")

    wrote("k1-draft-a.json", "Another question?", "hr1_training_002")
    wrote("k1-draft-b.json", "Is the text garbled?", "hr1_training_001", "hr1_training_009")
    (run / "agents/k1-broken.json").write_text("{", encoding="utf-8")

    status, body = handlers_tree.handle_get_learned_images(tmp_path, "texp-behind")
    source = "data/images/mnist-classification/hidden-rule-simple"
    # Of two drafts of a step, the one that wrote this question. An image without a picture here is named as such.
    assert status == 200 and body["learned"] == {"r": {
        "k": 1, "written": None, "was": "flag", "says": ["pass"], "readings": 3,
        "from": [{"id": "hr1_training_001", "src": f"{source}/hr1_training_001.png", "truth": "flag"},
                 {"id": "hr1_training_009", "src": None, "truth": "flag"}],
        # The run counted nine, and only what the site shows is listed.
        "right": {"n": 9, "images": [{"id": "hr1_validation_001", "src": f"{source}/hr1_validation_001.png"}]},
        "wrong": {"n": 1, "images": []}}}
    assert "private words" not in json.dumps(body)

    # A question that waited in the pool since step 1, was written for another place, and came in with step 4
    # above the one that the step had chosen.
    tree["nodes"][0]["provenance"] = {"cycle": 4}
    (run / "trees/t1.json").write_text(json.dumps(tree), encoding="utf-8")
    state["pool"] = [{"question_id": "q_1", "step": 1, "leaf_id": "r.y", "label": "pass"}]
    split = state["cycles"][1].pop("splits")[0]
    split.update(chosen={"question_id": "q_2", "yes_label": "flag", "no_label": "pass"}, from_pool={"question_id": "q_2", "step": 4, "after": {"question_id": "q_1"}})
    state["cycles"].append({"k": 4, "status": "accepted", "splits": [split]})
    (run / "experiment.json").write_text(json.dumps(state), encoding="utf-8")
    handlers_tree._learned.cache_clear()
    _, body = handlers_tree.handle_get_learned_images(tmp_path, "texp-behind")
    found = body["learned"]["r"]
    assert (found["k"], found["written"]) == (4, {"k": 1, "label": "pass"})
    assert [image["id"] for image in found["from"]] == ["hr1_training_001", "hr1_training_009"]


def test_a_question_that_no_step_of_the_run_kept_has_nothing_behind_it(tmp_path: Path) -> None:
    _write_tree_run(tmp_path, "texp-given")     # Its questions carry no step, as in a tree that a run was given.
    assert handlers_tree.handle_get_learned_images(tmp_path, "texp-given") == (200, {"learned": {}})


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
    server.answers.seconds = 0  # The tests change a record and look again at once.
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def _request(server, method: str, path: str, **body: str) -> tuple[int, dict]:
    host, port = server.server_address
    conn = http.client.HTTPConnection(host, port, timeout=2)
    try:
        conn.request(method, path, body=json.dumps(body) if method == "POST" else None,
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
    assert status == 200 and list(body["trees"]) == ["t0", "t1", "k1"]

    status, _ = _request(web_server, "GET", "/api/tree-experiments/texp-missing")
    assert status == 404
    status, _ = _request(web_server, "GET", "/api/tree-experiments/texp-http/trees")
    assert status == 404
    status, body = _request(web_server, "GET", "/api/tree-experiments/texp-http/images/t0")
    assert status == 404 and "no image paths" in json.dumps(body)
    assert _request(web_server, "GET", "/api/tree-experiments/texp-http/images/t0?some=1")[0] == 404
    assert _request(web_server, "GET", "/api/tree-experiments/texp-http/images") == (200, {"learned": {}})
    # The images behind a run of a graph, and behind the rules of a policy.
    for path in ("images", "images/1/x"):
        assert _request(web_server, "GET", f"/api/experiments/exp-20261223T000001-abcdef/{path}")[0] == 404
    status, body = _request(web_server, "GET", "/api/policy/images?area=Generative_AI&version=v0.0")
    assert status == 200 and body == {"run": None, "rules": {}}
    # Nothing under this route accepts a write, with or without the launch code.
    for path in ("/api/tree-experiments", "/api/tree-experiments/texp-http"):
        assert _request(web_server, "POST", path)[0] == 403
        assert _request(web_server, "POST", path, launch_pin=os.environ["RUSH_LAUNCH_CODE"])[0] == 404
    # The run folder itself is not a static path.
    status, _ = _request(web_server, "GET", "/data/tree-experiments/texp-http/experiment.json")
    assert status == 404


def _forest_record(forest_id: str, area: str = "MNIST_Digits") -> dict:
    tree = {"schema": "rush-policy-tree/1", "area": area, "classes": ["0", "1"], "version": "t2",
            "n_leaves": 2, "max_depth": 1, "meta": {},
            "nodes": [{"node_id": "r", "kind": "question", "label": "0", "question": "Is there a loop?",
                       "question_id": "q1", "default_branch": "no"},
                      {"node_id": "r.n", "kind": "leaf", "label": "1"},
                      {"node_id": "r.y", "kind": "leaf", "label": "0"}]}
    scores = {"validation": {"n_samples": 100, "accuracy": 0.9, "recall": 0.9, "fpr": 0.1, "secret": 1}}
    return {
        "schema": "rush.tree_forest.v1", "forest_id": forest_id, "status": "completed", "live": True,
        "area": area, "classes": ["0", "1"], "models": ["m1", "m2"],
        "split_plan": "/home/someone/RUSH/data/split-plans/plan.json",
        "tree_args": ["--split-plan", "/home/someone/RUSH/data/split-plans/plan.json"],
        "started_at": "2026-12-20T21:00:00Z", "runs": [{"tree": "t1", "status": "completed", "cost_usd": 1.2,
                                                         "drafter_quality": {"x": 1}}],
        "questions": [{"question_id": "q1", "question": "Is there a loop?", "rule": "R1", "sign": 1}],
        "trees": {"t1": {"tree": tree, "scores": scores}, "t2": {"tree": tree, "scores": scores}},
        "best_single_by_validation_accuracy": "t1",
        "convergence": {"n_trees": 2, "mean_rule_jaccard": 1.0, "pairs": [{"a": "t1", "b": "t2", "rule_jaccard": 1.0}]},
        "merges": {"fit": {"tree": tree, "scores": scores,
                           "gate_vs_best": {"pass": True, "flips": {"good": 3, "bad": 0, "sign_p": 0.12,
                                                                    "good_ids": ["a", "b", "c"]}}},
                   "llm": {"model": "m", "usage": [{"input_tokens": 5}], "error": None, "tree": tree,
                           "rationale": "merged", "scores": scores, "gate_vs_best": {"pass": False}}},
    }


def test_forest_endpoints_list_and_serve_an_allowlisted_record(tmp_path: Path) -> None:
    from pipeline.web import handlers_tree as ht

    root = tmp_path / "data" / "tree-forests"
    for fid, area in (("fexp-20261220T210000-aaaaaa", "MNIST_Digits"), ("fexp-20261219T210000-bbbbbb", "Generative_AI")):
        (root / fid).mkdir(parents=True)
        (root / fid / "forest.json").write_text(json.dumps(_forest_record(fid, area)), encoding="utf-8")
    (root / "not-a-forest").mkdir()

    status, body = ht.handle_list_tree_forests(tmp_path, {"area": ["MNIST_Digits"]})
    assert status == 200 and [f["forest_id"] for f in body["forests"]] == ["fexp-20261220T210000-aaaaaa"]
    row = body["forests"][0]
    assert row["n_trees"] == 2 and row["merged"] == ["fit", "llm"] and row["best_single"] == "t1"

    status, body = ht.handle_get_tree_forest(tmp_path, "fexp-20261220T210000-aaaaaa")
    forest = body["forest"]
    text = json.dumps(forest)
    assert "tree_args" not in forest and "/home/" not in text and "someone" not in text
    assert forest["split_plan"] == "plan.json"
    assert "drafter_quality" not in forest["runs"][0] and "usage" not in forest["merges"]["llm"]
    assert "good_ids" not in text and forest["merges"]["fit"]["gate_vs_best"]["flips"] == {"good": 3, "bad": 0, "sign_p": 0.12}
    assert "secret" not in forest["trees"]["t1"]["scores"]["validation"]
    assert forest["trees"]["t1"]["tree"]["nodes"][0]["question"] == "Is there a loop?"
    assert forest["questions"][0]["rule"] == "R1"

    for bad in ("../x", "texp-20261220T210000-aaaaaa", "fexp-"):
        with pytest.raises(APIError):
            ht.handle_get_tree_forest(tmp_path, bad)
    with pytest.raises(APIError) as excinfo:
        ht.handle_get_tree_forest(tmp_path, "fexp-20991231T000000-cccccc")
    assert excinfo.value.status == 404
