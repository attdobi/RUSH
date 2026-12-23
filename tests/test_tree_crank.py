"""The tree growth loop, end to end, with offline routers and drafters.

Nothing here calls a model: routers are ``FakeRouter`` instances with planted
strategies and the drafter is a scripted callable.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from pipeline.experiment.split_plan import build_split_plan
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS
from pipeline.tree import crank as tc
from pipeline.tree.answers import FakeRouter, ImageRef, Question, RouterCall
from pipeline.tree.drafter import fake_question_drafter
from pipeline.tree.model import NO, YES, DecisionTree, question_id
from pipeline.tree.simulate import simulated_strategy, yes_classes

MODELS = ["m1", "m2", "m3"]
GOOD = "Is any visible text garbled?"
NOISE = "Is the image wider than it is tall?"


@dataclass(frozen=True)
class Rec:
    sample_id: str
    split: str
    sme_label: str
    sha256: str = ""


def _world(classes=("gen_ai", "not_gen_ai"), dev: int = 30, locked: int = 15,
           gate_n: int = 20, fit_n: int = 30, validation_n: int = 20, area="Generative_AI"):
    records = []
    for label in classes:
        records += [Rec(f"dev_{label}_{i:03d}", "dev_golden", label) for i in range(dev)]
        records += [Rec(f"lock_{label}_{i:03d}", "holdout", label) for i in range(locked)]
    plan = build_split_plan(records, area=area, seed=7, gate_n=gate_n, fit_n=fit_n,
                            validation_n=validation_n)
    truth = {r.sample_id: r.sme_label for r in records}
    images = {r.sample_id: ImageRef(image_id=r.sample_id, sha256=f"sha-{r.sample_id}")
              for r in records}
    return plan, truth, images


def _oracle(truth: dict[str, str]):
    """GOOD is answered from the label; anything else is a label-blind hash."""
    good = question_id(GOOD)

    def _strategy(model_id: str, image: ImageRef, question: Question) -> str:
        if question.question_id == good:
            return YES if truth[image.image_id] == "gen_ai" else NO
        digest = hashlib.sha256(
            f"{model_id}|{image.key}|{question.question_id}".encode()).digest()
        return YES if digest[0] % 2 else NO

    return _strategy


def _scripted_drafter(*questions: str):
    calls: list[list[dict[str, Any]]] = []

    def _chat(messages: list[dict[str, Any]], **_: Any) -> str:
        calls.append(messages)
        return json.dumps({"candidates": [{"question": q, "rationale": "scripted"}
                                          for q in questions]})

    _chat.calls = calls  # type: ignore[attr-defined]
    return _chat


def _crank(tmp_path: Path, *, plan, truth, images, routers=None, drafter=None,
           task=GENAI_BINARY, init_tree=None, second_reader=None, **config) -> tc.TreeCrank:
    params = dict(area=plan["area"], models=list(MODELS), seed=7, k_max=3, batch_n=10,
                  candidates=2, min_leaf=2, concurrency=2, permutations=100)
    params.update(config)
    cfg = tc.TreeConfig(**params)
    routers = routers or [FakeRouter(m, strategy=_oracle(truth)) for m in cfg.models]
    return tc.TreeCrank(
        config=cfg, plan=plan, truth=truth, images=images, task=task, routers=routers,
        drafter_chat=drafter or _scripted_drafter(NOISE, GOOD), out_dir=tmp_path / "run",
        init_tree=init_tree, second_reader=second_reader, log=lambda _text: None,
    )


def _system_f1(metrics: dict[str, Any]) -> float:
    return metrics["system"]["macro_f1"]


# ---------------------------------------------------------------------------


def test_crank_accepts_the_informative_split_and_scores_validation(tmp_path: Path) -> None:
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, validation_final=True)
    state = crank.run()

    assert state["status"] == "completed" and state["policy_kind"] == "tree"
    assert state["n_accepted"] == 1 and crank.tree.n_leaves == 2
    assert crank.tree.node("r").question == GOOD          # the noise question lost on gain
    first = state["cycles"][1]["splits"][0]
    assert first["status"] == "accepted" and first["chosen"]["question"] == GOOD
    assert {c["question"] for c in first["candidates"]} == {GOOD, NOISE}
    assert first["gate"]["decided_by"] == "metric_rule" and first["gate"]["metric_pass"]
    assert state["cycles"][2]["status"] == "no_split_candidate"  # leaves are pure: nothing to do

    assert _system_f1(state["cycles"][0]["metrics"]["test"]) < 1.0
    assert _system_f1(state["cycles"][-1]["metrics"]["test"]) == 1.0
    bench = state["benchmark"]
    assert bench["n"] == 20 and bench["split"] == "holdout"
    assert _system_f1(bench["start"]["metrics"]) < _system_f1(bench["final"]["metrics"]) == 1.0
    assert bench["final"]["decision_cost"]["answers_per_decision"] == 1.0
    assert [row["version"] for row in bench["trajectory"]] == ["t0", "t1"]
    assert all(row["extra_router_calls"] == 0 for row in bench["trajectory"])

    out = tmp_path / "run"
    assert json.loads((out / "experiment.json").read_text())["summary"]["n_accepted"] == 1
    assert DecisionTree.load(out / "tree.final.json").fingerprint() == crank.tree.fingerprint()
    assert GOOD in (out / "policy" / "Generative_AI.tree.md").read_text()
    assert (out / "trees" / "t0.json").is_file() and (out / "trees" / "t1.json").is_file()


def test_validation_items_never_reach_growth(tmp_path: Path) -> None:
    """The leak check: no validation item in the growth answer log, and no
    gate or validation item in anything the drafter was shown."""
    plan, truth, images = _world()
    drafter = _scripted_drafter(NOISE, GOOD)
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter,
                   validation_final=True)
    crank.run()
    out = tmp_path / "run"
    validation, gate, fit = (set(plan[f"{r}_ids"]) for r in ("validation", "gate", "fit"))

    growth_rows = [json.loads(line) for line in (out / "answers.jsonl").read_text().splitlines()]
    assert growth_rows and not {r["image_id"] for r in growth_rows} & validation
    assert {r["phase"] for r in growth_rows} <= {"fit", "candidates", "gate"}
    val_rows = [json.loads(line)
                for line in (out / "answers.validation.jsonl").read_text().splitlines()]
    assert {r["image_id"] for r in val_rows} <= validation
    assert {r["phase"] for r in val_rows} == {"validation"}

    shown = json.dumps(drafter.calls)  # type: ignore[attr-defined]
    assert not [i for i in validation | gate if i in shown]
    assert any(i in shown for i in fit)
    for cycle in crank.state["cycles"][1:]:
        assert set(cycle["train_ids"]) <= fit


def test_validation_is_locked_until_growth_ends(tmp_path: Path) -> None:
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images)
    tree = DecisionTree.stump(area="Generative_AI", classes=GENAI_BINARY.classes,
                              label="gen_ai").split_leaf(
        "r", question=GOOD, yes_label="gen_ai", no_label="not_gen_ai")
    one_validation_item = plan["validation_ids"][:1]
    with pytest.raises(tc.ValidationLocked):
        crank._ensure_routed(tree, [*plan["fit_ids"][:2], *one_validation_item], phase="fit", k=1)
    with pytest.raises(tc.ValidationLocked):
        crank._ensure_routed(tree, one_validation_item, phase="validation", k=None)
    with pytest.raises(tc.ValidationLocked):
        crank._ask_question(Question(question_id(GOOD), GOOD),
                            [(one_validation_item[0], "m1")], "r", phase="candidates", k=1)
    assert all(r.n_calls == 0 for r in crank.routers)


def test_label_blind_answers_never_grow_the_tree(tmp_path: Path) -> None:
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, k_max=2,
                   routers=[FakeRouter(m) for m in MODELS], drafter=fake_question_drafter(),
                   validation_final=True)
    state = crank.run()
    assert state["status"] == "completed" and state["n_accepted"] == 0
    assert crank.tree.fingerprint() == crank.base_tree.fingerprint()
    assert all(s["status"] in {"no_valid_split", "skipped"}
               for c in state["cycles"][1:] for s in c["splits"])
    assert state["benchmark"]["final"] == state["benchmark"]["start"]


def test_no_answer_is_bought_twice(tmp_path: Path) -> None:
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, validation_final=True,
                   gate_reask=0)
    state = crank.run()
    asked = sum(r.n_questions for r in crank.routers)
    assert asked == len(crank.store) + len(crank.validation_store)
    assert not list((tmp_path / "run").glob("answers.gate-reask.*"))
    ledger = state["ledger_total"]
    assert ledger["router_calls"] == sum(r.n_calls for r in crank.routers)
    assert ledger["drafter_calls"] == 1  # one drafter call per split attempt, one attempt
    calls = [json.loads(line) for line in (tmp_path / "run" / "calls.jsonl").read_text().splitlines()]
    assert sum(1 for c in calls if c["role"] == "router") == ledger["router_calls"]


def test_path_scope_asks_less_than_tree_scope(tmp_path: Path) -> None:
    plan, truth, images = _world()
    seed_tree = DecisionTree.stump(
        area="Generative_AI", classes=GENAI_BINARY.classes, label="not_gen_ai"
    ).split_leaf("r", question=GOOD, yes_label="gen_ai", no_label="not_gen_ai").split_leaf(
        "r.n", question=NOISE, yes_label="not_gen_ai", no_label="not_gen_ai")
    counts = {}
    for scope in ("path", "tree"):
        crank = _crank(tmp_path / scope, plan=plan, truth=truth, images=images, k_max=1,
                       init_tree=seed_tree, ask_scope=scope, validation_final=True,
                       drafter=_scripted_drafter())
        state = crank.run()
        final = state["benchmark"]["final"]
        counts[scope] = (state["ledger_total"]["validation"]["calls"],
                         state["ledger_total"]["validation"]["questions"],
                         final["decision_cost"]["answers_per_decision"])
        assert _system_f1(final["metrics"]) == 1.0
    n_pairs = len(plan["validation_ids"]) * len(MODELS)
    assert counts["tree"][0] == n_pairs and counts["tree"][1] == 2 * n_pairs
    assert counts["path"][1] == n_pairs + n_pairs // 2      # half stop after the first answer
    assert counts["path"][2] == 1.5 and counts["tree"][2] == 2.0


class _PricedRouter(FakeRouter):
    def ask(self, image: ImageRef, questions) -> RouterCall:
        call = super().ask(image, questions)
        call.cost_usd, call.input_tokens, call.output_tokens = 0.01, 500, 20
        return call


def test_budget_cap_stops_the_run_and_keeps_the_artifacts(tmp_path: Path) -> None:
    plan, truth, images = _world()
    routers = [_PricedRouter(m, strategy=_oracle(truth)) for m in MODELS]
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, routers=routers,
                   max_cost_usd=0.50, concurrency=1, validation_final=True)
    state = crank.run()
    assert state["status"] == "stopped_budget" and "cap" in state["error"]
    # Checked before every chunk of 8 calls, so the overshoot is under one chunk.
    assert 0.50 <= state["cost_usd_total"] < 0.50 + 8 * 0.01
    assert state["benchmark"] is None                       # never reached validation
    assert (tmp_path / "run" / "tree.final.json").is_file()
    assert state["ledger_total"]["cost_usd"] == state["cost_usd_total"]


def test_flip_readout_counts_changed_outcomes(tmp_path: Path) -> None:
    plan, truth, images = _world()
    unstable = set(plan["validation_ids"][:4])
    seen: dict[tuple[str, str, str], int] = {}
    oracle = _oracle(truth)

    def _flaky(model_id: str, image: ImageRef, question: Question) -> str:
        key = (model_id, image.key, question.question_id)
        seen[key] = seen.get(key, 0) + 1
        answer = oracle(model_id, image, question)
        if model_id == "m1" and image.image_id in unstable and seen[key] > 1:
            return NO if answer == YES else YES     # m1 changes its mind on a re-ask
        return answer

    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, validation_final=True,
                   flip_repeats=2, routers=[FakeRouter(m, strategy=_flaky) for m in MODELS])
    flip = crank.run()["flip_rate"]
    assert flip["role"] == "validation" and flip["n"] == 20 and len(flip["repeats"]) == 2
    for repeat in flip["repeats"]:
        assert repeat["n_answers_compared"] == 60
        assert repeat["answer_flip_rate"] == pytest.approx(4 / 60, abs=1e-4)
        assert repeat["decision_flip_rate_per_router"] == {"m1": 0.2, "m2": 0.0, "m3": 0.0}
        assert repeat["system_decision_flip_rate"] == 0.0   # two stable routers outvote m1
    assert (tmp_path / "run" / "answers.repeat2.jsonl").is_file()


def test_flip_readout_can_use_a_seeded_subset_of_the_gate(tmp_path: Path) -> None:
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, flip_repeats=1, flip_n=6)
    flip = crank.run()["flip_rate"]
    assert flip["role"] == "gate" and flip["n"] == 6
    assert flip["repeats"][0]["system_decision_flip_rate"] == 0.0


def test_multiclass_growth_keeps_earlier_versions_as_prefixes(tmp_path: Path) -> None:
    classes = MNIST_MULTICLASS.classes
    plan, truth, images = _world(classes=classes, dev=16, locked=6, gate_n=50, fit_n=100,
                                 validation_n=40, area="MNIST_Digits")
    strategy = simulated_strategy(truth, classes, accuracy=1.0, seed=7)
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, task=MNIST_MULTICLASS,
                   routers=[FakeRouter(m, strategy=strategy) for m in MODELS],
                   drafter=fake_question_drafter(), k_max=6, batch_n=25, candidates=3,
                   validation_final=True)
    state = crank.run()
    assert state["status"] == "completed" and state["n_accepted"] >= 3
    gate_curve = [_system_f1(c["metrics"]["test"]) for c in state["cycles"]]
    assert gate_curve[-1] > gate_curve[0]

    versions = [tree for _, tree in crank.versions]
    assert len(versions) == state["n_accepted"] + 1
    for earlier, later in zip(versions, versions[1:]):
        assert later.n_leaves == earlier.n_leaves + 1
        for node in earlier.question_nodes():      # no accepted question is ever rewritten
            assert later.node(node.node_id).question_id == node.question_id
    trajectory = state["benchmark"]["trajectory"]
    assert [row["n_leaves"] for row in trajectory] == [t.n_leaves for t in versions]
    assert all(row["extra_router_calls"] == 0 for row in trajectory)
    assert trajectory[-1]["system_macro_f1"] > trajectory[0]["system_macro_f1"]


def test_simulated_questions_split_the_classes_in_half() -> None:
    classes = MNIST_MULTICLASS.classes
    subset = yes_classes("q_abc", classes, seed=1)
    assert len(subset) == 5 and subset == yes_classes("q_abc", classes, seed=1)
    assert subset != yes_classes("q_xyz", classes, seed=1)
    with pytest.raises(ValueError):
        simulated_strategy({}, classes, accuracy=0.3)
    noisy = simulated_strategy({"a": "3"}, classes, accuracy=0.5, seed=1)
    image, question = ImageRef("a"), Question("q_abc", "?")
    assert noisy("m1", image, question) == noisy("m1", image, question)


def test_constructor_and_config_reject_bad_setups(tmp_path: Path) -> None:
    plan, truth, images = _world()
    with pytest.raises(ValueError, match="routers must match"):
        _crank(tmp_path, plan=plan, truth=truth, images=images, routers=[FakeRouter("other")])
    mnist_tree = DecisionTree.stump(area="MNIST_Digits", classes=MNIST_MULTICLASS.classes,
                                    label="0")
    with pytest.raises(ValueError, match="classes"):
        _crank(tmp_path, plan=plan, truth=truth, images=images, init_tree=mnist_tree)
    short = {k: v for k, v in truth.items() if k != plan["gate_ids"][0]}
    with pytest.raises(ValueError, match="lack a label"):
        _crank(tmp_path, plan=plan, truth=short, images=images)
    leaky = dict(plan, validation_ids=[*plan["validation_ids"], plan["fit_ids"][0]])
    leaky.pop("fingerprint")
    with pytest.raises(ValueError, match="leaks"):
        _crank(tmp_path, plan=leaky, truth=truth, images=images)
    for bad in ({"models": []}, {"models": ["m1", "m1"]}, {"k_max": -1}, {"candidates": 99},
                {"criterion": "variance"}, {"gate_mode": "agent"}, {"ask_scope": "all"},
                {"chance_alpha": 1.0}, {"epsilon": -0.1}, {"flip_n": 0}, {"max_cost_usd": -1}):
        with pytest.raises(ValueError):
            tc.TreeConfig(**{"area": "Generative_AI", "models": ["m1"], "seed": 1, **bad}).validate()


def test_document_readout_is_booked_as_judge_calls_not_router_calls(tmp_path: Path) -> None:
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, validation_final=True)
    with pytest.raises(RuntimeError):
        crank.record_document_readout({"calls": 1})
    state = crank.run()
    router_calls = state["ledger_total"]["router_calls"]
    crank.record_document_readout({
        "mode": "document", "version": "t1", "calls": 60, "errored_calls": 2, "cost_usd": 0.75,
        "metrics": {"system": {"macro_f1": 0.9}}, "cost_per_1k_decisions_usd": 37.5,
    })
    saved = json.loads((tmp_path / "run" / "experiment.json").read_text())
    assert saved["benchmark"]["document"]["metrics"]["system"]["macro_f1"] == 0.9
    assert saved["ledger_total"]["router_calls"] == router_calls
    assert saved["ledger_total"]["document_calls"] == 60
    assert saved["ledger_total"]["document"]["errors"] == 2
    assert saved["cost_usd_total"] == saved["summary"]["cost_usd_total"] == 0.75


def test_every_run_writes_decision_traces_and_their_aggregate(tmp_path: Path) -> None:
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, validation_final=True)
    state = crank.run()
    run = tmp_path / "run"
    final = crank.tree.version
    files = sorted(p.name for p in (run / "traces").iterdir())
    assert files == sorted({"gate-t0.jsonl", f"gate-{final}.jsonl",
                            "validation-t0.jsonl", f"validation-{final}.jsonl"})
    rows = [json.loads(line) for line in
            (run / "traces" / f"validation-{final}.jsonl").read_text().splitlines()]
    assert len(rows) == len(plan["validation_ids"]) * len(MODELS)
    first = rows[0]
    assert first["role"] == "validation" and first["tree_version"] == final
    assert first["path"][0]["question"] == GOOD and first["truth"] in ("gen_ai", "not_gen_ai")
    index = {(e["role"], e["version"]) for e in state["traces"]}
    assert ("validation", final) in index and ("gate", "t0") in index
    digest = state["benchmark"]["final"]["confidence"]
    assert set(digest) == set(MODELS) and digest["m1"]["hard_accuracy"] == 1.0


def test_k_max_zero_scores_a_finished_tree_with_another_router(tmp_path: Path) -> None:
    plan, truth, images = _world()
    grown = _crank(tmp_path / "grow", plan=plan, truth=truth, images=images)
    grown.run()
    tree = grown.tree
    assert tree.n_leaves == 2

    def _sure(model_id: str, image: ImageRef, question: Question) -> float:
        return 0.9 if truth[image.image_id] == "gen_ai" else 0.2

    crank = _crank(tmp_path / "score", plan=plan, truth=truth, images=images,
                   init_tree=tree, k_max=0, models=["decisions/gpt-6-luna"],
                   ask_scope="tree", validation_final=True,
                   routers=[FakeRouter("decisions/gpt-6-luna", strategy=_sure)],
                   drafter=_scripted_drafter())
    state = crank.run()
    assert state["status"] == "completed" and state["n_accepted"] == 0
    assert len(state["cycles"]) == 1 and crank.tree.fingerprint() == tree.fingerprint()
    digest = state["benchmark"]["final"]["confidence"]["decisions/gpt-6-luna"]
    assert digest["hard_accuracy"] == 1.0 and digest["soft_complete_share"] == 1.0
    assert digest["mean_confidence"] == pytest.approx(0.85)
    with pytest.raises(ValueError, match="k_max must be >= 0"):
        tc.TreeConfig(area="Generative_AI", models=["m1"], seed=1, k_max=-1).validate()


class _BrokenLiveRouter:
    """Every live call fails after the request went out: no usage, no cost."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.n_calls = 0

    def ask(self, image: ImageRef, questions):
        self.n_calls += 1
        return RouterCall(
            model_id=self.model_id, image_id=image.image_id, image_key=image.key,
            question_ids=[q.question_id for q in questions],
            answers={q.question_id: "unknown" for q in questions},
            error="provider_error:ValueError:boom", source="live",
        )


def test_a_router_that_only_fails_unpriced_stops_the_run(tmp_path: Path) -> None:
    plan, truth, images = _world()
    tree = DecisionTree.stump(area="Generative_AI", classes=("gen_ai", "not_gen_ai"),
                              label="gen_ai").split_leaf(
        "r", question=GOOD, yes_label="gen_ai", no_label="not_gen_ai", version="t1")
    router = _BrokenLiveRouter("decisions/gpt-6-luna")
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, init_tree=tree, k_max=0,
                   models=["decisions/gpt-6-luna"], ask_scope="tree", concurrency=1,
                   validation_final=True, routers=[router], drafter=_scripted_drafter())
    state = crank.run()
    assert state["status"] == "stopped_router_errors"
    assert "may still have been billed" in state["error"]
    # One chunk (concurrency x 8) went out, then the check stopped the run.
    assert router.n_calls == 8 and state["benchmark"] is None


NEAR = "Are there sharp highlights in both eyes?"


def _weak_oracle(truth: dict[str, str]):
    """NEAR tracks the label on about three images in four; the rest is noise."""
    near = question_id(NEAR)
    base = _oracle(truth)

    def _strategy(model_id: str, image: ImageRef, question: Question) -> str:
        if question.question_id == near:
            right = YES if truth[image.image_id] == "gen_ai" else NO
            wrong = NO if right == YES else YES
            digest = hashlib.sha256(f"near|{image.key}".encode()).digest()
            return wrong if digest[0] % 4 == 0 else right
        return base(model_id, image, question)

    return _strategy


def _drafter_sequence(*rounds: tuple[str, ...]):
    """Call n returns ``rounds[n]`` (the last one repeats)."""
    state = {"n": 0}

    def _chat(messages: list[dict[str, Any]], **_: Any) -> str:
        _chat.seen.append(messages)
        questions = rounds[min(state["n"], len(rounds) - 1)]
        state["n"] += 1
        return json.dumps({"candidates": [{"question": q, "rationale": "scripted"}
                                          for q in questions]})

    _chat.seen = []
    return _chat


@pytest.mark.parametrize("carry_over", [1, 0])
def test_a_near_miss_is_asked_again_on_more_fit_items(tmp_path: Path, carry_over: int) -> None:
    plan, truth, images = _world()
    # min_gain 0.99 rejects every question, so the cycle 1 near miss is the
    # best rejected one; cycle 2 must ask it again on the new fit items.
    drafter_chat = _drafter_sequence((NEAR, NOISE), (NOISE + " Really?",))
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, k_max=2, min_gain=0.99,
                   routers=[FakeRouter(m, strategy=_weak_oracle(truth)) for m in MODELS],
                   drafter=drafter_chat, carry_over=carry_over)
    state = crank.run()
    # The second attempt's drafter is told what was already asked at the leaf.
    payload = drafter_chat.seen[-1][1]["content"]
    payload = payload if isinstance(payload, str) else payload[0]["text"]
    assert NEAR in json.loads(payload)["questions_already_tried_at_this_leaf"]
    first, second = (c["splits"][0] for c in state["cycles"][1:3])
    assert first["status"] == "no_valid_split" and second["status"] == "no_valid_split"
    assert first["carried_questions"] == []
    if carry_over:
        assert first["carry_next"] == [NEAR]
        assert second["carried_questions"] == [NEAR]
        near_rows = [row for row in second["candidates"] if row["question"] == NEAR]
        assert len(near_rows) == 1 and near_rows[0]["carried"] is True
        assert near_rows[0]["n"] == second["n_samples"] > first["n_samples"]
    else:
        assert first["carry_next"] == [] and second["carried_questions"] == []
        assert all(row["question"] != NEAR for row in second["candidates"])


def test_carry_over_must_not_be_negative(tmp_path: Path) -> None:
    plan, truth, images = _world()
    with pytest.raises(ValueError, match="carry_over"):
        _crank(tmp_path, plan=plan, truth=truth, images=images, carry_over=-1).run()


@pytest.mark.parametrize("objective", ["recall_fpr", "macro_f1"])
def test_the_gate_records_recall_fpr_and_what_was_learned(tmp_path: Path, objective: str) -> None:
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, k_max=1,
                   gate_objective=objective)
    state = crank.run()
    split = state["cycles"][1]["splits"][0]
    gate = split["gate"]
    assert split["status"] == "accepted" and gate["objective"] == objective
    assert gate["scorer"] == "system" and gate["rel_tol"] == 0.0 and gate["abs_tol"] == 0.0
    assert gate["recall_tol"] == gate["fpr_tol"] == 0.03
    assert gate["recall_after"] == 1.0 and gate["fpr_after"] == 0.0
    if objective == "recall_fpr":
        assert gate["metric"] == "gate_system_recall_fpr"
        assert gate["rule"]["pass"] is True and gate["rule"]["anchor"]["ok"] is True
        assert gate["basis"] == "all" and gate["comparison"]["n_common"] == len(plan["gate_ids"])
    else:
        assert gate["metric"] == tc.GATE_METRIC and gate["rule"] is None
        assert gate["basis"] == "common"
    assert split["learned"] == [{
        "kind": "question", "question": GOOD, "question_id": question_id(GOOD),
        "leaf_id": "r", "yes_label": "gen_ai", "no_label": "not_gen_ai", "accepted": True,
    }]


def test_gate_objective_is_checked(tmp_path: Path) -> None:
    plan, truth, images = _world()
    with pytest.raises(ValueError, match="gate_objective"):
        _crank(tmp_path, plan=plan, truth=truth, images=images, gate_objective="f2").run()
    with pytest.raises(ValueError, match="gate_basis"):
        _crank(tmp_path, plan=plan, truth=truth, images=images, gate_basis="some").run()


def test_gate_reasks_only_flipped_images_and_takes_the_majority(tmp_path: Path) -> None:
    """2026-12-20: the gate images a split flipped are read twice more under
    both trees; each router's answer is its majority over the three readings.
    The re-asks are the only answers bought twice."""
    plan, truth, images = _world()
    good = question_id(GOOD)
    oracle = _oracle(truth)
    gate = set(plan["gate_ids"])
    seen: dict[tuple[str, str, str], int] = {}

    def _first_read_off(model_id: str, image: ImageRef, question: Question) -> str:
        # m1 misreads four gen_ai gate images on GOOD the first time only.
        key = (model_id, image.key, question.question_id)
        seen[key] = seen.get(key, 0) + 1
        answer = oracle(model_id, image, question)
        wobbly = sorted(i for i in gate if truth[i] == "gen_ai")[:4]
        if (model_id == "m1" and question.question_id == good and image.image_id in wobbly
                and seen[key] == 1):
            return NO
        return answer

    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, k_max=1,
                   routers=[FakeRouter(m, strategy=_first_read_off) for m in MODELS])
    state = crank.run()
    split = state["cycles"][1]["splits"][0]
    reask = split["gate_reask"]
    flips = split["gate"]["flips"]
    assert reask["repeats"] == 2 and len(reask["ids"]) == reask["first_reading"]["good"]
    assert set(reask["ids"]) <= gate
    # After the majority over three readings nothing hinges on m1's misreads.
    assert flips["good"] == reask["after_reask"]["good"] == len(reask["ids"])
    assert split["gate"]["reask"] == 2 and split["status"] == "accepted"
    out = tmp_path / "run"
    assert sorted(p.name for p in out.glob("answers.gate-reask.*")) == [
        "answers.gate-reask.k1.s0.r2.jsonl", "answers.gate-reask.k1.s0.r3.jsonl"]
    reasked = sum(len(tc.AnswerStore(p)) for p in out.glob("answers.gate-reask.*"))
    assert reasked > 0
    assert sum(r.n_questions for r in crank.routers) == len(crank.store) + reasked
