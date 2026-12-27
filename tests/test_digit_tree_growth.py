"""End-to-end tree decisions from a controlled, offline ten-way task."""
from collections import Counter
from dataclasses import replace
import json

import pytest

from pipeline.experiment import judge_pass
from pipeline.scoring.tasks import MNIST_MULTICLASS
from pipeline.tree import trace
from pipeline.tree.answers import Answer, FakeRouter, Question
from pipeline.tree.model import DecisionTree
from scripts import run_tree_experiment as cli
from tests.test_tree_crank import _crank, _scripted_drafter, _world

DIGITS = tuple("0123456789")
ROUTERS = ["decisions/gpt-6-luna", "decisions/gemini-decision-2"]
JUDGE = "anthropic/claude-haiku-5-5-low"
QWEN = "local/qwen4-35b-a3b-low"
QUESTION = "Does the ink form a closed loop?"


def _study(tmp_path, strategy, models=ROUTERS, n=100, **settings):
    plan, truth, images = _world(classes=DIGITS, dev=max(30, n // 5), fit_n=n, gate_n=n,
                                 validation_n=20, area="MNIST_Digits")
    plan["development_only"] = True
    for sealed in plan["validation_ids"]:
        del truth[sealed], images[sealed]

    def respond(model, image, q):
        # Synthetic answers only. A protected image lookup would fail.
        return strategy(model, truth[image.image_id], q)

    return _crank(tmp_path, plan=plan, truth=truth, images=images,
                  routers=[FakeRouter(m, strategy=respond) for m in models],
                  drafter=_scripted_drafter(QUESTION), task=MNIST_MULTICLASS,
                  init_tree=cli.simple_mnist_tree(), models=models, candidates=1,
                  k_max=1, batch_n=n, min_leaf=3, drafter_feedback="on",
                  examples_mode="contrast", **settings)


def planted(model, label, question):
    """Reads every 0 as a 1. The scripted question tells the two apart."""
    if question.options:
        assert question.options == DIGITS
        return "1" if label == "0" else label
    assert question.text == QUESTION
    return label == "0"


def refuse(crank, image_ids, times=99):
    """The first router refuses the digit question on some images."""
    router, asked = crank.routers[0], Counter()
    answer = router.ask

    def ask(image, questions):
        call = answer(image, questions)
        if questions[0].options and image.image_id in image_ids:
            asked[image.image_id] += 1
            if asked[image.image_id] <= times:
                qid = questions[0].question_id
                return replace(call, answers={qid: "unknown"}, error="no_usable_answers",
                               question_errors={qid: "refusal"})
        return call

    router.ask = ask
    return asked


@pytest.mark.parametrize("scope", ["path", "tree"])
def test_direct_digit_root_can_learn_a_binary_correction(tmp_path, scope):
    crank = _study(tmp_path, planted, ask_scope=scope, gate_reask=2)
    result = crank.run()
    assert result["status"] == "completed", result.get("error")
    assert result["benchmark"] is None and crank.ledger["validation"]["calls"] == 0
    baseline, final = result["cycles"]
    assert baseline["validation_panel"]["correct"] == 90
    assert baseline["validation_panel"]["recall"] == pytest.approx(.9)
    assert result["n_accepted"] == 1 and crank.tree.n_leaves == 11
    assert final["validation_panel"] == dict(correct=100, n=100, recall=1.0, fpr=0.0, undecided=0)
    assert final["splits"][0]["gate_reask"]["repeats"] == 2
    assert not set(crank.gate_ids).intersection(final["splits"][0]["example_ids"])
    tree = DecisionTree.load(tmp_path / "run/tree.final.json")
    assert tree.node("r.1").question == QUESTION
    calls = [json.loads(line) for line in (tmp_path / "run/calls.jsonl").read_text().splitlines()]
    digit_id = tree.node("r").question_id
    direct = [c for c in calls if digit_id in c.get("question_ids", [])]
    assert all(c["question_ids"] == [digit_id] for c in direct)
    # Gate + training + two independent flip rechecks, once per router.
    assert len(direct) == (100 + 100 + 2 * 10) * 2


def test_panel_tie_does_not_improve_the_denominator(tmp_path):
    def disagree(model, label, q):
        return ("1" if model == ROUTERS[0] and label == "0" else label) if q.options else False

    state = _study(tmp_path, disagree).run()
    assert state["status"] == "completed"
    score = state["cycles"][0]["validation_panel"]
    assert (score["correct"], score["n"], score["undecided"]) == (90, 100, 10)
    assert score["recall"] == pytest.approx(.9)
    assert state["cycles"][1]["validation_panel"] == score


def test_a_refused_digit_is_asked_once_more(tmp_path):
    crank = _study(tmp_path, planted, models=ROUTERS[:1])
    cached, refused = [i for i in crank.gate_ids if crank.truth[i] == "5"][:2]
    image = crank.images[cached]
    crank.store.put(Answer(cached, image.key, crank.tree.node("r").question_id,
                           ROUTERS[0], "yes", source="dryrun"))
    asked = refuse(crank, {refused}, times=1)
    state = crank.run()
    assert state["status"] == "completed" and asked == {refused: 2}
    assert state["cycles"][-1]["validation_panel"]["correct"] == 100


def test_a_digit_without_an_answer_counts_as_wrong_and_growth_goes_on(tmp_path):
    crank = _study(tmp_path, planted, models=ROUTERS[:1])
    lost = {*[i for i in crank.gate_ids if crank.truth[i] == "5"][:2], crank.fit_pool[0]}
    asked = refuse(crank, lost)
    state = crank.run()
    assert state["status"] == "completed" and state["n_accepted"] == 1
    assert asked == dict.fromkeys(lost, 2)
    first, last = (c["validation_panel"] for c in state["cycles"])
    assert (first["correct"], first["undecided"], first["n"]) == (88, 2, 100)
    assert (last["correct"], last["undecided"], last["n"]) == (98, 2, 100)
    # No leaf holds the undecided training digit. The root counts it once.
    grown = state["cycles"][1]
    assert sum(leaf["n_samples"] for leaf in grown["leaves"]) == 99
    root = next(n for n in grown["nodes"] if n["node_id"] == "r")
    assert (root["n_samples"], root["decisions"]["n_decided"]) == (100, 99)
    rows = trace.load_traces(tmp_path / "run" / state["traces"][-1]["file"])
    unread = [r for r in rows if r["image_id"] in lost]
    assert [(r["leaf_id"], r["correct"], trace.hard_label(r), trace.confidence_of(r),
             r["path"][0]["error"]) for r in unread] == [("r", False, None, None, "refusal")] * 2
    summary = state["traces"][-1]["aggregate"]["models"][ROUTERS[0]]
    assert summary["unanswered"] == 2 and summary["hard"]["accuracy"] == pytest.approx(.98)
    assert sum(summary["nodes"][0]["choices"].values()) == 98


def test_too_many_digits_without_an_answer_stop_the_run(tmp_path):
    crank = _study(tmp_path, planted)
    asked = refuse(crank, set(crank.gate_ids[:4]))
    state = crank.run()
    assert state["status"] == "stopped_router_errors" and not state["cycles"]
    assert "4 of 100 images" in state["error"] and set(asked.values()) == {2}


def test_trace_preserves_choice_mass_then_binary_probability():
    tree = cli.simple_mnist_tree().split_leaf("r.1", question=QUESTION, yes_label="0", no_label="1")
    root, binary = tree.node("r").question_id, tree.node("r.1").question_id
    dist = {"0": .3, "1": .4, **{digit: .0375 for digit in DIGITS[2:]}}
    rows = {root: Answer("sample", "key", root, ROUTERS[0], "1", .4,
                         distribution=dist, provider_choice="1", confidence=.65)}
    partial = trace.item_trace(tree, rows, image_id="sample", model_id=ROUTERS[0])
    assert not partial["soft"]["complete"]
    rows[binary] = Answer("sample", "key", binary, ROUTERS[0], "yes", .75)
    detail = trace.item_trace(tree, rows, image_id="sample", model_id=ROUTERS[0])
    assert detail["path_confidence"] == .3
    assert not detail["path"][0]["inconsistent"]
    assert detail["soft"]["complete"] and detail["soft"]["label_probs"]["0"] == .6
    counts = trace.aggregate([detail], DIGITS)["models"][ROUTERS[0]]["nodes"][0]
    assert counts["choices"]["1"] == 1 and "yes" not in counts


def test_live_preflight_limits_the_router_and_seed(tmp_path):
    flags = ["--area", "MNIST_Digits", "--models", ",".join(ROUTERS), "--split-plan", "unused",
             "--live", "--allow-spend", "--max-cost-usd", "1"]
    args = cli.parse_args(flags)
    root, kind = cli.starting_tree(args)
    assert kind == "simple_prompt" and args.batch_n == 40
    cfg = cli.build_config(args, seed=42, models=ROUTERS, live=True)
    cfg.max_leaves = 9
    with pytest.raises(ValueError, match="ten leaves"):
        cfg.validate_start(MNIST_MULTICLASS, root)
    # The limits are for growth. A final reading takes a finished tree of any size.
    cfg.k_max = 0
    cfg.validate_start(MNIST_MULTICLASS, root)
    # A chat judge brings its digits along. The tree never asks it to choose one.
    judge = [*flags, "--models", JUDGE]
    for refused in (judge, [*judge, "--question-shape", "judge"], [*judge, "--question-shape", "branch"]):
        with pytest.raises(ValueError, match="--root-answers"):
            cli.starting_tree(cli.parse_args(refused))
    brought = cli.parse_args([*judge, "--question-shape", "judge", "--root-answers", "votes"])
    assert cli.starting_tree(brought)[1] == "simple_prompt"
    path = tmp_path / "input.json"
    root.split_leaf("r.0", question=QUESTION, yes_label="0", no_label="1").save(path)
    with pytest.raises(ValueError, match="complete MNIST"):
        cli.starting_tree(cli.parse_args([*flags, "--init-tree", str(path)]))


def _judged(tmp_path, lost=(), shape="judge", judge=JUDGE, cut=(), **settings):
    """A judge read every 0 as a 1 in all three of its own passes, and one 2 as a 3 only once.

    It gave no answer for ``lost``, and the ones for ``cut`` reached the limit on their length."""
    crank = _study(tmp_path, planted, models=[judge], n=300, question_shape=shape, sum_readings=True,
                   training_screen="on", **settings)
    ids = [*crank.fit_pool, *crank.gate_ids]
    once = next(i for i in crank.gate_ids if crank.truth[i] == "2")

    def votes(reading):
        return {(i, judge): ("unknown", None, None) if i in cut else (
                    "3" if i == once and reading == 0 else "1" if crank.truth[i] == "0"
                    else crank.truth[i], .9, f"stroke seen in {i}")
                for i in ids if i not in lost}

    crank._root_answers = votes(0)
    crank._first_answers = {store: votes(n + 1) for n, store in enumerate(crank._further)}
    return crank, crank.run()


def test_a_chat_judge_starts_from_its_own_digits_and_reads_the_questions_in_tens(tmp_path):
    crank, state = _judged(tmp_path)
    assert state["status"] == "completed" and state["n_accepted"] == 1, state.get("error")
    assert crank.tree.node("r.1").question == QUESTION
    assert [c["validation_panel"]["correct"] for c in state["cycles"]] == [269, 299]
    rows = [json.loads(line) for line in (tmp_path / "run/answers.jsonl").read_text().splitlines()]
    root = crank.tree.node("r").question_id
    # The first step is the judge's own answer, with its reason, at no cost.
    first = [r for r in rows if r["question_id"] == root]
    assert len(first) == 600 and {r["source"] for r in first} == {"judge_votes"}
    assert first[0]["reason"].startswith("stroke seen") and not any(r["cost_usd"] for r in first)
    # Only images that the judge read as a 1 get the question, in requests of ten.
    asked = {r["image_id"]: r for r in rows if r["question_id"] != root}
    assert {crank.truth[i] for i in asked} == {"0", "1"}
    assert {r["n_images_in_call"] for r in asked.values()} == {10}
    calls = [json.loads(line) for line in (tmp_path / "run/calls.jsonl").read_text().splitlines()]
    assert not any(root in c.get("question_ids", []) for c in calls)
    walk = trace.load_traces(tmp_path / "run" / state["traces"][-1]["file"])
    zero = next(r for r in walk if r["truth"] == "0")
    assert [s["branch"] for s in zero["path"]] == ["1", "yes"] and zero["label"] == "0"
    assert zero["path"][0]["branch_confidence"] == .9 and zero["path"][0]["reason"]


def test_a_question_can_go_to_ten_images_of_its_own_branch(tmp_path):
    """Haiku reads a mix of all digits far worse than ten digits that it took for the same one."""
    crank, state = _judged(tmp_path, shape="branch")
    assert state["status"] == "completed" and state["n_accepted"] == 1, state.get("error")
    assert [c["validation_panel"]["correct"] for c in state["cycles"]] == [269, 299]
    (question,) = (n.question_id for n in crank.tree.nodes.values() if n.question == QUESTION)
    ((judge, branch, asked), sent), = crank._company.items()
    assert (judge, branch, asked) == (JUDGE, "r.1", question)
    # Nobody but the images that the judge read as a 1 is in these requests.
    assert {crank.truth[i] for request in sent.values() for i in request} == {"0", "1"}
    here = [i for i in crank.gate_ids if crank.truth[i] in "01"]
    requests = judge_pass.requests_of(here)
    assert len(requests) == 6 and {sent[i] for i in here} == set(map(tuple, requests))
    # They are the draws of the chance test, and no request had to carry fillers.
    assert sorted(crank._draws(crank.base_tree, crank.tree, crank.gate_ids)) == sorted(requests)
    rows = [json.loads(line) for line in (tmp_path / "run/answers.jsonl").read_text().splitlines()]
    calls = {r["call_id"] for r in rows if r["question_id"] == question and r["image_id"] in here}
    assert len(calls) == 6


def test_a_further_reading_sends_the_same_ten_images(tmp_path):
    crank, _ = _judged(tmp_path, shape="branch")
    (at,) = crank._company
    here = [i for i in crank.gate_ids if crank.truth[i] in "01"]
    late = next(i for i in crank.gate_ids if crank.truth[i] == "5")
    question = Question(at[2], QUESTION)
    (_, group, _), = crank._calls_for(crank.routers[0], question, [crank.images[here[0]]], "r.1")
    assert [i.image_id for i in group.images] == [here[0]] and here[0] in {i.image_id for i in group.sent}
    assert [i.image_id for i in group.sent] == list(crank._company[at][here[0]]) and len(group.fillers) == 9
    # One that a further reading brings to the branch gets nine that were there, of its own set.
    (_, group, _), = crank._calls_for(crank.routers[0], question, [crank.images[late]], "r.1")
    assert [i.image_id for i in group.images] == [late] and len(group.sent) == 10
    assert {i.image_id for i in group.fillers} < set(here)


@pytest.mark.parametrize("judge", [JUDGE, QWEN])
def test_with_one_image_per_request_every_image_counts_by_itself(tmp_path, monkeypatch, judge):
    """A model on our own card gets the same request as a hosted judge."""
    sent, ask = [], FakeRouter.ask_group
    monkeypatch.setattr(FakeRouter, "ask_group", lambda self, group, question: (
        sent.append(group), ask(self, group, question))[1])
    crank, state = _judged(tmp_path, shape="alone", judge=judge, short_answers=True)
    # The picture stands before the question.
    assert {(len(group.sent), group.pictures_first, group.label_only) for group in sent} == {(1, True, True)}
    assert state["status"] == "completed" and state["n_accepted"] == 1, state.get("error")
    assert [c["validation_panel"]["correct"] for c in state["cycles"]] == [269, 299]
    root = crank.tree.node("r").question_id
    rows = [json.loads(line) for line in (tmp_path / "run/answers.jsonl").read_text().splitlines()]
    asked = [r for r in rows if r["question_id"] != root]
    assert len({r["call_id"] for r in asked}) == len(asked) > 100
    here = [i for i in crank.gate_ids if crank.truth[i] in "01"]
    assert sorted(crank._draws(crank.base_tree, crank.tree, crank.gate_ids)) == sorted([i] for i in here)


def test_every_answer_can_be_yes_or_no_alone(tmp_path, monkeypatch):
    """Haiku says yes too often once it has to give a reason, so the checks can ask like the trials do."""
    sent, ask = [], FakeRouter.ask_group
    monkeypatch.setattr(FakeRouter, "ask_group", lambda self, group, question: (
        sent.append(group.label_only), ask(self, group, question))[1])
    for short in (False, True):
        sent.clear()
        crank, state = _judged(tmp_path / str(short), shape="branch", short_answers=short)
        assert state["n_accepted"] == 1 and state["config"]["short_answers"] is short, state.get("error")
        assert len(sent) > 10 and set(sent) == {short}
    with pytest.raises(ValueError, match="short_answers"):
        replace(crank.config, question_shape="single").validate()


@pytest.mark.parametrize("options", [{}, {"min_mistakes": 2, "carry_over": 0}])
def test_a_digit_the_judge_never_gave_stays_undecided(tmp_path, options):
    probe = _study(tmp_path / "probe", planted, models=[JUDGE], n=300)
    lost = {next(i for i in probe.gate_ids if probe.truth[i] == "5"), probe.fit_pool[0]}
    _, state = _judged(tmp_path, lost, **options)
    assert state["status"] == "completed", state.get("error")
    assert [(c["validation_panel"]["correct"], c["validation_panel"]["undecided"])
            for c in state["cycles"]] == [(268, 1), (298, 1)]


def test_any_number_of_digits_may_be_cut_off_and_only_a_few_may_be_lost(tmp_path):
    """Those that were cut off count as wrong, as they do when a graph grows."""
    probe = _study(tmp_path / "probe", planted, models=[QWEN], n=300)
    fives = [i for i in (*probe.fit_pool, *probe.gate_ids) if probe.truth[i] == "5"]
    at_the_gate = len(set(fives) & set(probe.gate_ids))
    assert at_the_gate > 6
    settings = dict(judge=QWEN, shape="alone", short_answers=True, min_mistakes=2, carry_over=0)
    crank, state = _judged(tmp_path / "cut", cut=fives, **settings)
    assert state["status"] == "completed", state.get("error")
    assert [(c["validation_panel"]["correct"], c["validation_panel"]["undecided"]) for c in state["cycles"]] == [
        (269 - at_the_gate, at_the_gate), (299 - at_the_gate, at_the_gate)]
    # Nobody asks for them again, and they come to no question.
    rows = [json.loads(line) for line in (tmp_path / "cut/run/answers.jsonl").read_text().splitlines()]
    assert {r["source"] for r in rows if r["image_id"] in fives} == {"judge_votes"}
    _, state = _judged(tmp_path / "lost", fives, **settings)
    assert state["status"] == "stopped_router_errors" and not state["cycles"]
