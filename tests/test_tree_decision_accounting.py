"""Offline Decisions accounting in tree dispatch and resumable forest readouts."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from pipeline.tree.answers import FakeRouter, ImageRef
from pipeline.tree.model import UNKNOWN, YES
from tests.test_tree_crank import GOOD, NOISE, _crank, _world
from tests.test_tree_forest import _script, _tree

MODEL = "decisions/gpt-6-luna"
CHARGE = 0.000000125


class _Reply(FakeRouter):
    """Mock the result after a live provider reply, including its usage."""

    def __init__(self, outcome, model=MODEL):
        super().__init__(model, strategy=lambda *_: YES)
        self.outcome = outcome

    def ask(self, image, questions):
        call = super().ask(image, questions)
        call.source = "live"
        call.cost_usd, call.input_tokens = CHARGE, 1
        if self.outcome in {"refusal", "partial"}:
            failed = call.question_ids if self.outcome == "refusal" else call.question_ids[-1:]
            call.question_errors = dict.fromkeys(failed, "refusal")
            call.answers.update(dict.fromkeys(failed, UNKNOWN))
            if len(failed) == len(questions):
                call.error = "no_usable_answers"
        if self.outcome == "safety":
            call.error = "safety_block:image_safety"
            call.answers = dict.fromkeys(call.question_ids, UNKNOWN)
        if self.outcome in {"unpriced", "safety"}:
            call.cost_usd = call.input_tokens = None
        return call


def _run(tmp_path, routers, *, cap=1, gate_n=10):
    plan, truth, images = _world(gate_n=gate_n)
    tree = _tree(GOOD).split_leaf("r.n", question=NOISE, yes_label="gen_ai", no_label="not_gen_ai")
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, init_tree=tree,
                   k_max=0, ask_scope="tree", concurrency=1, max_cost_usd=cap,
                   routers=routers, models=[r.model_id for r in routers])
    return crank.run()


def test_partial_refusal_and_sub_microdollar_spend_are_counted(tmp_path):
    state = _run(tmp_path, [_Reply("partial")], cap=0.0000005)
    assert state["status"] == "stopped_budget"
    ledger = state["ledger_total"]
    assert ledger["router_calls"] == 4
    assert ledger["cost_usd"] == state["cost_usd_total"] == 4 * CHARGE
    assert ledger["gate"]["question_errors"] == ledger["refusals"] == 4
    assert ledger["errors"] == ledger["unpriced_calls"] == 0
    calls = (tmp_path / "run" / "calls.jsonl").read_text().splitlines()
    for line in calls:
        row = json.loads(line)
        assert row["question_errors"] == {row["question_ids"][1]: "refusal"}
        assert row["error"] is None


@pytest.mark.parametrize("model", [MODEL, "decisions/gemini-decision-2"])
def test_unpriced_response_stops_dispatch_including_the_final_batch(tmp_path, model):
    for n in (1, 10):
        state = _run(tmp_path / str(n), [_Reply("unpriced", model)], gate_n=n)
        assert state["status"] == "stopped_router_errors"
        assert state["ledger_total"]["unpriced_calls"] == 1
        assert state["ledger_total"]["router_calls"] == 1
        assert state["benchmark"] is None


def test_unpriced_dispatch_drains_other_lanes(tmp_path):
    state = _run(tmp_path, [_Reply("unpriced"), _Reply("ok", "decisions/gemini-decision-2")],
                 gate_n=1)
    assert state["status"] == "stopped_router_errors"
    assert state["ledger_total"]["router_calls"] == 2
    assert state["cost_usd_total"] == CHARGE


def test_unpriced_reply_drained_after_cap_still_stops_the_forest(tmp_path, monkeypatch):
    from pipeline.tree import crank

    def drained(jobs, **kwargs):
        kwargs["before_submit"]()
        for index, (router, image, questions) in enumerate(jobs):
            yield index, router.ask(image, questions)
        raise crank.BudgetExceeded("cap reached while the second reply was in flight")

    monkeypatch.setattr(crank, "ask_stream", drained)
    state = _run(tmp_path, [_Reply("ok"), _Reply("unpriced", "decisions/gemini-decision-2")],
                 gate_n=1, cap=CHARGE)
    assert state["status"] == "stopped_router_errors"
    assert state["cost_usd_total"] == CHARGE


def test_explicit_safety_blocks_do_not_trigger_regrowth(tmp_path):
    router = _Reply("safety", "decisions/gemini-decision-2")
    state = _run(tmp_path, [router])
    assert state["status"] == "completed"
    assert state["ledger_total"]["safety_blocks"] == router.n_calls == 10
    assert state["ledger_total"]["unpriced_calls"] == 0


def _readout(tmp_path, monkeypatch, router, n=1, *, seed_dirs=()):
    rtf = _script()
    monkeypatch.setattr(rtf.rte, "build_router", lambda _: router)
    images = {str(i): ImageRef(str(i)) for i in range(n)}
    setup = {"models": [router.model_id], "images": images,
             "plan": {"fit_ids": list(images), "gate_ids": [], "validation_ids": []}}
    return rtf.readout(setup, {"a": _tree(GOOD), "b": _tree(NOISE)}, list(seed_dirs), tmp_path,
                       live=True, targs=SimpleNamespace(concurrency=1), budget=1)


@pytest.mark.parametrize("outcome,refusals", [("partial", 1), ("refusal", 2), ("safety", 0)])
def test_forest_retains_terminal_errors_across_resume_and_seeding(
        tmp_path, monkeypatch, outcome, refusals):
    router = _Reply(outcome)
    store, read = _readout(tmp_path, monkeypatch, router)
    assert read["calls"] == read["failed_calls_left"] == 1
    assert read["refusals"] == read["question_errors"] == refusals
    assert read["safety_blocks"] == int(outcome == "safety")
    assert read["errors"] == int(outcome != "partial")
    assert read["unpriced_calls"] == 0
    assert sum(not row.error for row in store.rows()) == int(outcome == "partial")
    log = json.loads((tmp_path / "calls.jsonl").read_text())
    assert len(log["question_errors"]) == refusals
    for out in (tmp_path, tmp_path / "seeded"):
        _, resumed = _readout(out, monkeypatch, router, seed_dirs=[tmp_path])
        assert resumed["calls"] == 0 and resumed["failed_calls_left"] == 1
    assert router.n_calls == 1


def test_forest_spend_and_errors_carry_across_blocks_and_resume(tmp_path, monkeypatch):
    rtf = _script()
    router = _Reply("partial")
    _readout(tmp_path, monkeypatch, router, n=41)
    _, read = _readout(tmp_path, monkeypatch, router, n=42)
    assert read["calls"] == 1 and read["failed_calls_left"] == 42
    paid = rtf._ledger(tmp_path)
    assert paid["readout_usd"] == pytest.approx(42 * CHARGE, abs=1e-14)
    assert rtf._error_totals([], paid)["refusals"] == 42


@pytest.mark.parametrize("where", ["tree", "readout"])
def test_unpriced_forest_call_blocks_paid_resume(tmp_path, monkeypatch, where):
    rtf = _script()
    out = tmp_path / "forest"
    if where == "readout":
        _, read = _readout(out, monkeypatch, _Reply("unpriced"), n=3)
        assert read["calls"] == read["unpriced_calls"] == 1
        assert read["stopped_status"] == "stopped_router_errors"
    else:
        tree = out / "trees" / "forest-t1"
        tree.mkdir(parents=True)
        (tree / "experiment.json").write_text(json.dumps(
            {"status": "stopped_router_errors", "ledger_total": {"unpriced_calls": 1}}))
    monkeypatch.setattr(rtf, "_tree_args", lambda _: SimpleNamespace(
        live=True, allow_spend=True, mode="tree"))
    monkeypatch.setattr(rtf, "grow", lambda *_a, **_kw: pytest.fail("unpriced resume"))
    assert rtf.main(["--forest-root", str(tmp_path), "--forest-id", out.name,
                     "--max-cost-usd", "10"]) == 4
    assert not (out / "forest.json").exists()


def test_a_defaulted_answer_cannot_get_credit_or_outvote_the_judge():
    from pipeline.scoring.tasks import GENAI_BINARY
    from pipeline.tree import forest, growth

    # The default "no" path happens to match the truth. The other judge
    # explicitly says yes. Only that judge should count in the panel vote.
    truth = {"a": "not_gen_ai"}
    tree = _tree(GOOD)
    qid = next(iter(tree.questions()))
    answers = {("a", "first"): {qid: UNKNOWN}, ("a", "second"): {qid: YES}}
    decisions = forest.decide(tree, ["a"], ["first", "second"], truth, answers)
    votes = growth.votes_from_decisions(decisions)
    assert decisions[("a", "first")].label == truth["a"]
    assert votes[0]["label"] == GENAI_BINARY.abstain
    score = forest.score(decisions, truth, task=GENAI_BINARY)
    assert score["accuracy"] == score["accuracy_by_judge"]["first"] == 0
    assert score["coverage"] == .5 and score["unanswered"] == 1
    assert score["fpr"] == 1
