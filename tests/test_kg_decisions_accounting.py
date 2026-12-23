"""Synthetic KG routes and labels only, with no manifest or provider access."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from pipeline.policy_graph import subgraph as sg
from pipeline.tree.answers import FakeRouter
from scripts import run_kg_subgraph as kg


class _Router(FakeRouter):
    def __init__(self, mode, model):
        super().__init__(model, strategy=lambda *_: 0.01)
        self.mode = mode

    def ask(self, image, questions):
        call = super().ask(image, questions)
        call.source = "live"
        call.cost_usd, call.input_tokens = 0.000000125, 1
        if self.mode == "partial":
            qid = call.question_ids[0]
            call.answers[qid] = "unknown"
            call.probabilities[qid] = None
            call.question_errors = {qid: "refusal"}
        if self.mode in {"unpriced", "billing"} and image.image_id == "1":
            call.cost_usd = call.input_tokens = None
            if self.mode == "billing":
                call.error = "provider_error:billing_refusal"
                call.probabilities = dict.fromkeys(call.question_ids)
        return call


def _run(tmp_path, monkeypatch, mode, model="decisions/gpt-6-luna", cap="2"):
    chunks = {node: f"<!-- {node}.md -->\n{node}\n" for node in ("root", "a", "b")}
    routing = sg.Routing("Generative_AI", "v0.1", ("root",), {"a": "A?", "b": "B?"})
    policy = kg.Policy("v0.1", "".join(chunks.values()), chunks, sg.node_meta(chunks), [], routing)
    records = []
    for i in ("0", "1", "2"):
        path = tmp_path / i
        path.touch()
        records.append(SimpleNamespace(sample_id=i, sha256=i, repo_rel_path=path))
    truth = {r.sample_id: "gen_ai" for r in records}
    monkeypatch.setattr(kg, "load_policy", lambda *_: policy)
    monkeypatch.setattr(kg, "genai_manifest_default", lambda: tmp_path / "unused")
    monkeypatch.setattr(kg, "load_records", lambda *_: records)
    monkeypatch.setattr(kg, "load_split_plan", lambda *_: {"fit_ids": list(truth)})
    monkeypatch.setattr(kg.exp, "load_truth_labels", lambda *a, **kw: truth)
    router = _Router(mode, model)
    clients = []

    def client_for(judge):
        clients.append(judge)
        return kg.SimulatedJudge(judge, truth, ("gen_ai", "not_gen_ai"))

    code = kg.main(["--split-plan", "synthetic", "--role", "fit", "--out", str(tmp_path),
                    "--live", "--allow-spend", "--max-cost-usd", cap, "--concurrency", "1",
                    "--router", model, "--judges", "synthetic", "--arms", "subgraph"],
                   router=router, client_for=client_for)
    routes = [json.loads(line) for line in (tmp_path / "routing.jsonl").read_text().splitlines()]
    return code, json.loads((tmp_path / "summary.json").read_text()), routes, router, clients


def test_unknown_nodes_are_kept_and_partial_coverage_reported(tmp_path, monkeypatch):
    code, summary, routes, router, clients = _run(tmp_path, monkeypatch, "partial")
    assert code == 0 and summary["status"] == "partial"
    assert router.n_calls == 3 and clients == ["synthetic"]
    assert summary["router"]["refusals"] == summary["router"]["question_errors"] == 3
    assert summary["router"]["errors"] == 0
    assert summary["spend_usd"] == summary["router"]["cost_usd"] == 0.000000375
    assert summary["arms"][0]["n_answered"] == 3
    for row in routes:
        assert row["question_errors"] == {"a": "refusal"}
        assert row["probabilities"] == {"a": None, "b": 0.01}
        assert row["selected"] == ["root", "a"]


@pytest.mark.parametrize("model", ["decisions/gpt-6-luna", "decisions/gemini-decision-2"])
@pytest.mark.parametrize("mode,status", [("unpriced", "stopped_router_errors"),
                                         ("billing", "stopped_billing")])
def test_unknown_or_billing_stops_before_more_routes_or_labels(
        tmp_path, monkeypatch, mode, status, model):
    code, summary, routes, router, clients = _run(tmp_path, monkeypatch, mode, model)
    assert code == 4 and summary["status"] == status
    assert router.n_calls == 2 and not clients
    assert routes[2]["error"].startswith("skipped:")
    assert summary["known_spend_usd"] == 0.000000125
    assert summary["spend_usd"] is summary["router"]["cost_usd"] is None
    assert summary["router"]["unknown_cost_calls"] == 1
    assert summary["router"]["unpriced_calls"] == int(mode == "unpriced")
    assert summary["n_requested"] == 3 and summary["n_images"] == 2
    assert summary["arms"][0]["n_answered"] == 0
    assert summary["arms"][0]["total_cost_per_1k_usd"] is None


def test_cap_keeps_precise_spend_and_omits_unsent_calls_from_cost_rates(tmp_path, monkeypatch):
    code, summary, _, router, clients = _run(tmp_path, monkeypatch, "ok", cap="0.000000125")
    assert code == 3 and summary["stopped_by_cap"]
    assert router.n_calls == 1 and not clients
    assert summary["spend_usd"] == 0.000000125
    assert summary["router"]["cost_per_1k_usd"] == 0.000125
    assert summary["arms"][0]["judge_cost_per_1k_usd"] is None


def test_estimate_distinguishes_unpriced_router_from_free_calls():
    policy = SimpleNamespace(markdown="Synthetic")
    unknown = kg.estimate(policy, 5, [], [], "other/router")["assumed_usd"]
    assert unknown["router"] is unknown["total"] is None
    model = "decisions/gemini-decision-2"
    priced = kg.estimate(policy, 5, [], [], model)["assumed_usd"]
    assert priced["router"] == priced["total"] == 0.0009
    assert kg.simulated_router({}, model_id=model).model_id == model
