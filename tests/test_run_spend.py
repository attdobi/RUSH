"""The spend block splits a run's cost by step, stage, agent and model."""
import json

import pytest

from pipeline.experiment.spend import Spend, graph_passes, rebuild_spend

LUNA, HAIKU, ASTRA = ("openai/gpt-6-luna-low", "anthropic/claude-haiku-5-5-low",
                      "openai/gpt-6.3-astra-medium")


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def _jsonl(path, rows):
    _write(path, "".join(json.dumps(row) + "\n" for row in rows))


def _finished_pass(runs, run_id, **usd):
    _write(runs / run_id / "run_manifest.json", {"finished_at": "2026-12-22T00:00:00Z", "cost": {
        "per_model": {model: {"physical_requests": 4, "images": 40, "total_input_tokens": 100,
                              "total_cached_input_tokens": 10, "total_output_tokens": 20,
                              "total_cost_usd": cost} for model, cost in usd.items()}}})


def _by(block, *keys):
    out = {}
    for row in block["rows"]:
        key = tuple(row[k] for k in keys)
        out[key] = round(out.get(key, 0) + row["cost_usd"], 9)
    return out


def test_graph_run_splits_every_pass_and_agent(tmp_path):
    runs, folder = tmp_path / "runs", tmp_path / "exp"
    for n, run_id in enumerate(("base", "train", "screen", "cand", "again"), 1):
        _finished_pass(runs, run_id, **{LUNA: n / 100, HAIKU: n / 1000})
    _jsonl(folder / "costs.jsonl", [
        {"image_id": "k1-drafter-0", "model_id": ASTRA, "cost_usd": .1, "input_tokens": 7},
        {"image_id": "k1-drafter-1", "model_id": ASTRA, "cost_usd": .2, "input_tokens": 8},
        {"image_id": "k1-gate-0", "model_id": ASTRA, "cost_usd": .05},
    ])
    _write(folder / "experiment.json", {"cost_usd_total": .515, "cycles": [
        {"k": 0, "test_run_id": "base"},
        # A proposal ID looks like a run ID and is not a paid pass.
        {"k": 1, "train_run_id": "train", "candidate_run_id": "cand", "proposal_id": "p",
         "draft_screen": {"screens": [{"run_id": "screen"}]},
         "gate_reask": {"runs": [{"run_id": "again"}]}}]})
    block = rebuild_spend(folder, runs)
    assert block["schema"] == 1 and block["total_usd"] == .515 and block["unattributed_usd"] == 0
    assert _by(block, "step", "stage", "role") == {
        (0, "start", "judge"): .011, (1, "training", "judge"): .022,
        (1, "training", "drafter"): .3, (1, "draft_check", "judge"): .033,
        (1, "validation", "judge"): .044, (1, "validation", "gate_reviewer"): .05,
        (1, "recheck", "judge"): .055}
    assert _by(block, "model_id") == {(LUNA,): .15, (HAIKU,): .015, (ASTRA,): .35}
    drafts = next(row for row in block["rows"] if row["role"] == "drafter")
    assert (drafts["calls"], drafts["input_tokens"]) == (2, 15)


def test_interrupted_pass_counts_what_was_billed(tmp_path):
    runs, folder = tmp_path / "runs", tmp_path / "exp"
    _write(runs / "died" / "run_manifest.json", {"finished_at": None})
    _jsonl(runs / "died" / "costs.jsonl", [
        {"model_id": LUNA, "batch_id": "died:0", "cost_usd": .01, "output_tokens": 5},
        {"model_id": LUNA, "batch_id": "died:0", "cost_usd": .01, "output_tokens": 5},
        {"model_id": LUNA, "batch_id": "died:1", "cost_usd": None}])
    # Killed before the pass was added to the run's own total.
    _write(folder / "experiment.json", {"cost_usd_total": 0.0, "cycles": [], "passes": [
        {"run_id": "died", "step": 0, "stage": "start"}]})
    block = rebuild_spend(folder, runs)
    assert block["total_usd"] == .02 and block["unattributed_usd"] == 0
    assert block["rows"][0]["calls"] == 2 and block["rows"][0]["output_tokens"] == 10


def test_spend_that_cannot_be_split_is_reported(tmp_path):
    _write(tmp_path / "exp" / "experiment.json", {"cost_usd_total": .4, "cycles": [
        {"k": 0, "test_run_id": "gone"}]})
    block = rebuild_spend(tmp_path / "exp", tmp_path / "runs")
    assert block["rows"] == [] and block["total_usd"] == block["unattributed_usd"] == .4


def test_noted_pass_keeps_its_stage():
    state = {"passes": [{"run_id": "a", "step": 2, "stage": "recheck"}],
             "cycles": [{"k": 3, "candidate_run_id": "a"}]}
    assert graph_passes(state) == [("a", 2, "recheck")]


def test_pass_cut_short_is_found_in_the_request_log():
    state = {"cycles": [{"k": 0, "test_run_id": "a"}, {"k": 3, "train_run_id": "b"}],
             "judge_requests": [{"run_id": "a", "label": "baseline"},
                                {"run_id": "c", "label": "k3 draft screen 1 (interrupted)"},
                                {"run_id": "d", "label": "Stopped cycle"}]}
    assert graph_passes(state) == [("a", 0, "start"), ("b", 3, "training"),
                                   ("c", 3, "draft_check"), ("d", 3, "validation")]


def test_older_tree_log_finds_rechecks_from_repeated_questions(tmp_path):
    def call(phase, k, image, question, cost, **extra):
        return {"role": "router", "phase": phase, "k": k, "image_id": image, "error": None,
                "model_id": "decisions/gpt-6-luna", "question_ids": [question],
                "cost_usd": cost, **extra}
    _jsonl(tmp_path / "calls.jsonl", [
        call("gate", 0, "a", "root", .01), call("fit", 1, "t", "root", .02),
        {"role": "drafter", "phase": "drafter", "k": 1, "model_id": ASTRA, "n_calls": 2,
         "cost_usd": .3},
        call("candidates", 1, "t", "q1", .03),
        # A failed first call is retried. That is not a recheck.
        call("gate", 1, "a", "q1", .0, error="timeout"), call("gate", 1, "a", "q1", .04),
        call("gate", 1, "a", "root", .05), call("gate", 1, "a", "q1", .06)])
    _write(tmp_path / "experiment.json", {"policy_kind": "tree", "cost_usd_total": .51})
    block = rebuild_spend(tmp_path, tmp_path)
    assert _by(block, "step", "stage", "role") == {
        (0, "start", "router"): .01, (1, "training", "router"): .02,
        (1, "training", "drafter"): .3, (1, "draft_check", "router"): .03,
        (1, "validation", "router"): .04, (1, "recheck", "router"): .11}
    assert block["unattributed_usd"] == 0


def test_forest_adds_trees_readout_and_merge(tmp_path):
    tree = tmp_path / "trees" / "f-t1"
    _jsonl(tree / "calls.jsonl", [{"phase": "gate", "k": 0, "role": "router", "model_id": "r",
                                  "image_id": "a", "question_ids": ["q"], "cost_usd": .1}])
    _write(tree / "experiment.json", {"policy_kind": "tree", "cost_usd_total": .1})
    _jsonl(tmp_path / "calls.jsonl", [{"phase": "forest_readout", "role": "router", "k": None,
                                      "model_id": "r", "cost_usd": .2}])
    _write(tmp_path / "forest.json", {
        "runs": [{"experiment_id": "f-t1"}], "cost_usd_total": .65,
        "merges": {"llm": {"model": ASTRA, "cost_usd": .3, "usage": [{"input_tokens": 9}]}}})
    block = rebuild_spend(tmp_path, tmp_path)
    assert _by(block, "stage", "role") == {
        ("start", "router"): .1, ("final", "router"): .2, ("final", "merge"): .3}
    assert block["unattributed_usd"] == .05     # A tree that was set aside.


def test_the_drafter_is_named_with_the_effort_it_was_sent(tmp_path):
    asked = {"cost_usd": .1, "reasoning_effort": "high"}
    _jsonl(tmp_path / "graph/costs.jsonl", [
        {"image_id": "k1-drafter-0", "model_id": ASTRA, **asked},
        {"image_id": "k2-drafter-0", "model_id": "openai/gpt-5.5", **asked}])
    _write(tmp_path / "graph/experiment.json", {"cost_usd_total": .2, "cycles": []})
    _jsonl(tmp_path / "tree/calls.jsonl", [
        {"role": "drafter", "phase": "drafter", "k": 1, "model_id": ASTRA, **asked}])
    _write(tmp_path / "tree/experiment.json", {"policy_kind": "tree", "cost_usd_total": .1})
    high = "openai/gpt-6.3-astra-high"
    assert _by(rebuild_spend(tmp_path / "graph", tmp_path), "model_id") == {
        (high,): .1, ("openai/gpt-5.5",): .1}
    assert _by(rebuild_spend(tmp_path / "tree", tmp_path), "model_id") == {(high,): .1}


def test_unknown_names_are_refused():
    with pytest.raises(ValueError):
        Spend().add(step=0, stage="gate", role="judge", model_id=LUNA)


def test_site_splits_older_records_and_keeps_recorded_ones(tmp_path):
    from pipeline.web import handlers_experiment, handlers_tree

    runs, data = tmp_path / "data" / "runs", tmp_path / "data"
    graph = data / "experiments" / "exp-20261220T000000-aaaaaa" / "experiment.json"
    tree = data / "tree-experiments" / "texp-20261220T000000-aaaaaa"
    _finished_pass(runs, "base", **{LUNA: .02})
    record = {"experiment_id": graph.parent.name, "status": "completed", "cost_usd_total": .03,
              "cycles": [{"k": 0, "test_run_id": "base"}]}
    _write(graph, record)
    _write(tree / "experiment.json", {"schema": "rush-tree-experiment/1", "policy_kind": "tree",
                                      "experiment_id": tree.name, "cost_usd_total": .01})
    _jsonl(tree / "calls.jsonl", [{"phase": "gate", "k": 0, "model_id": LUNA, "cost_usd": .01,
                                   "image_id": "private-image", "question_ids": ["q"]}])

    def shown(handler, name, key=None):
        body = handler(tmp_path, name)[1]
        return (body[key] if key else body)["spend"]

    block = shown(handlers_experiment.handle_get_experiment, graph.parent.name)
    assert (block["total_usd"], block["unattributed_usd"]) == (.03, .01)
    assert _by(block, "role", "model_id") == {("judge", LUNA): .02}
    block = shown(handlers_tree.handle_get_tree_experiment, tree.name, "experiment")
    assert _by(block, "role") == {("router",): .01} and "private-image" not in json.dumps(block)
    assert "spend" not in json.loads(graph.read_text())

    _write(graph, {**record, "spend": {"schema": 1, "total_usd": 9, "unattributed_usd": 0, "rows": []}})
    assert shown(handlers_experiment.handle_get_experiment, graph.parent.name)["total_usd"] == 9
