"""Gradient-boosted question trees: the math, the model and the run loop.

Nothing here calls a model: routers are ``FakeRouter`` instances (hash
answers, or the weak-signal simulator) and drafters are scripted.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from pipeline.experiment.split_plan import build_split_plan
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS
from pipeline.tree import boost, drafter_quality
from pipeline.tree.answers import FakeRouter, ImageRef
from pipeline.tree.boost_crank import BoostConfig, BoostCrank
from pipeline.tree.crank import ValidationLocked
from pipeline.tree.model import NO, YES, DecisionTree, question_id
from pipeline.tree.simulate import weak_signal_strategy

POS, NEG = "gen_ai", "not_gen_ai"
CLASSES = (POS, NEG)


# ---------------------------------------------------------------------------
# Math


def test_newton_gain_and_leaf_weight_by_hand() -> None:
    # Left: G=-3, H=1.5; right: G=2, H=1; lambda 1.
    gain = boost.newton_gain(-3, 1.5, 2, 1, reg_lambda=1.0)
    by_hand = 0.5 * (9 / 2.5 + 4 / 2 - 1 / 3.5)
    assert gain == pytest.approx(by_hand)
    assert boost.newton_gain(-3, 1.5, 2, 1, reg_lambda=1.0, gamma=0.5) == pytest.approx(by_hand - 0.5)
    assert boost.leaf_weight(-3, 1.5, reg_lambda=1.0, learning_rate=0.5) == pytest.approx(0.6)


def test_gradients_weight_negatives_by_fp_cost() -> None:
    margins = {("a", "m"): 0.0, ("b", "m"): 0.0}
    truth = {"a": POS, "b": NEG}
    g = boost.gradients(margins, truth, positive_class=POS, fp_cost=2.0)
    assert g[("a", "m")] == pytest.approx((-0.5, 0.25))
    assert g[("b", "m")] == pytest.approx((1.0, 0.5))
    assert boost.sigmoid(0) == 0.5 and boost.sigmoid(-800) == pytest.approx(0.0)


def _perfect_world(n: int = 20):
    """Question Q answers yes exactly for positives; others are noise."""
    pairs = [(f"i{j}", m) for j in range(n) for m in ("m1", "m2")]
    truth = {f"i{j}": (POS if j % 2 == 0 else NEG) for j in range(n)}
    q = "Is any text garbled?"
    answers = {question_id(q): {p: (YES if truth[p[0]] == POS else NO) for p in pairs}}
    noise = "Is the sky visible?"
    answers[question_id(noise)] = {p: (YES if int(p[0][1:]) % 3 == 0 else NO) for p in pairs}
    margins = {p: 0.0 for p in pairs}
    grads = boost.gradients(margins, truth, positive_class=POS)
    return pairs, truth, q, noise, answers, grads


def test_evaluate_question_guards() -> None:
    pairs, truth, q, noise, answers, grads = _perfect_world()
    good = boost.evaluate_question(q, pairs, answers[question_id(q)], grads, n_models=2,
                                   alpha=0.05, n_candidates=2, n_permutations=100)
    assert good.valid and good.w_yes > 0 > good.w_no and good.p_value < 0.025
    bad = boost.evaluate_question(noise, pairs, answers[question_id(noise)], grads,
                                  n_models=2, alpha=0.05, n_candidates=2, n_permutations=100)
    assert not bad.valid
    tiny = boost.evaluate_question(q, pairs[:4], answers[question_id(q)], grads, n_models=2,
                                   min_leaf=3)
    assert not tiny.valid and "min_leaf" in tiny.reject_reason
    heavy = boost.evaluate_question(q, pairs, answers[question_id(q)], grads, n_models=2,
                                    min_child_weight=100.0)
    assert not heavy.valid and "min_child_weight" in heavy.reject_reason


def test_grow_round_picks_the_informative_root() -> None:
    pairs, truth, q, noise, answers, grads = _perfect_world()
    rnd, rec = boost.grow_round(
        [(noise, ""), (q, "")], pairs, answers, grads, area="Generative_AI",
        classes=CLASSES, positive_class=POS, n_models=2,
        settings=boost.GrowSettings(max_depth=2, n_permutations=100), seed=1, version="b1")
    assert rec["status"] == "grown" and rnd is not None
    assert rnd.tree.node("r").question == q
    # The children are pure, so no second question can gain: still a stump.
    assert set(rnd.weights) == {"r.y", "r.n"}
    assert rnd.weights["r.y"] > 0 > rnd.weights["r.n"]


# ---------------------------------------------------------------------------
# The model


def _seed_tree() -> DecisionTree:
    t = DecisionTree.stump(area="Generative_AI", classes=CLASSES, label=NEG)
    return t.split_leaf("r", question="Is any text garbled?", yes_label=POS, no_label=NEG)


def test_seed_model_decides_like_the_seed_tree_and_round_trips(tmp_path: Path) -> None:
    tree = _seed_tree()
    model = boost.BoostedTrees.from_seed_tree(tree, positive_class=POS)
    qid = tree.node("r").question_id
    for answer in (YES, NO, "unknown"):
        assert model.decide({qid: answer}).label == tree.decide({qid: answer}).label
    d = model.decide({qid: YES})
    assert d.margin == 1.0 and d.probability == pytest.approx(1 / (1 + math.exp(-1)))
    path = model.save(tmp_path / "m.json")
    again = boost.BoostedTrees.load(path)
    assert again.fingerprint() == model.fingerprint()
    assert "Rule 1 (seed)" in model.render_markdown()
    empty = boost.BoostedTrees.from_seed_tree(
        DecisionTree.stump(area="Generative_AI", classes=CLASSES, label=NEG), positive_class=POS)
    assert empty.n_rounds == 0 and empty.decide({}).label == NEG
    with pytest.raises(ValueError):
        boost.BoostedTrees(area="MNIST_Digits", classes=MNIST_MULTICLASS.classes,
                           positive_class="1")


def test_parse_boost_candidates_rejects_repeats_and_label_questions() -> None:
    model = boost.BoostedTrees.from_seed_tree(_seed_tree(), positive_class=POS)
    raw = json.dumps({"candidates": [
        {"question": "Is any text garbled?"},                     # already a rule
        {"question": "Is this image AI-generated?"},              # the label itself
        {"question": "Do reflections in the eyes differ"},        # ok, gets a ?
        {"question": "Is item dev_golden_0001 blurry?"},          # names an item
    ]})
    ok, rejected = boost.parse_boost_candidates(raw, model=model, max_candidates=3,
                                                forbidden_terms=["dev_golden_0001"])
    assert ok == [("Do reflections in the eyes differ?", "")]
    assert len(rejected) == 3


# ---------------------------------------------------------------------------
# The run loop


@dataclass(frozen=True)
class Rec:
    sample_id: str
    split: str
    sme_label: str
    sha256: str = ""


def _world(dev: int = 90, locked: int = 30, gate_n: int = 60, fit_n: int = 100,
           validation_n: int = 40):
    records = []
    for label in CLASSES:
        records += [Rec(f"dev_{label}_{i:03d}", "dev_golden", label) for i in range(dev)]
        records += [Rec(f"lock_{label}_{i:03d}", "holdout", label) for i in range(locked)]
    plan = build_split_plan(records, area="Generative_AI", seed=7, gate_n=gate_n, fit_n=fit_n,
                            validation_n=validation_n)
    truth = {r.sample_id: r.sme_label for r in records}
    images = {r.sample_id: ImageRef(image_id=r.sample_id, sha256=f"sha-{r.sample_id}")
              for r in records}
    return plan, truth, images


def _counting_drafter(per_call: int = 3):
    counter = itertools.count(1)
    calls: list[Any] = []

    def _chat(messages: list[dict[str, Any]], **_: Any) -> str:
        calls.append(messages)
        return json.dumps({"candidates": [
            {"question": f"Is visual cue number {next(counter)} present?", "rationale": "sim"}
            for _ in range(per_call)]})

    _chat.calls = calls  # type: ignore[attr-defined]
    return _chat


def _boost(tmp_path: Path, *, plan, truth, images, strategy=None, drafter=None,
           init_tree=None, **config) -> BoostCrank:
    params = dict(area="Generative_AI", models=["m1", "m2"], seed=7, k_max=4, batch_n=100,
                  candidates=4, min_leaf=3, concurrency=2, permutations=100)
    params.update(config)
    cfg = BoostConfig(**params)
    routers = [FakeRouter(m, strategy=strategy) for m in cfg.models]
    return BoostCrank(config=cfg, plan=plan, truth=truth, images=images, task=GENAI_BINARY,
                      routers=routers, drafter_chat=drafter or _counting_drafter(),
                      out_dir=tmp_path / "run", init_tree=init_tree, log=lambda _t: None)


def test_boost_run_grows_on_weak_cues_and_locks_the_benchmark(tmp_path: Path) -> None:
    plan, truth, images = _world()
    strategy = weak_signal_strategy(truth, POS, max_strength=0.7, router_noise=0.05, seed=3)
    drafter = _counting_drafter()
    crank = _boost(tmp_path, plan=plan, truth=truth, images=images, strategy=strategy,
                   drafter=drafter, validation_final=True, init_tree=_seed_tree(),
                   boost_gate="soft")
    # Nothing may ask about a benchmark item while growing.
    with pytest.raises(ValidationLocked):
        crank._ask_all([("q_x", "x?")], plan["validation_ids"][:1], phase="fit", k=1)
    state = crank.run()
    assert state["status"] == "completed", state.get("error")
    assert state["policy_kind"] == "boosted_trees"
    assert state["n_accepted"] >= 1
    accepted = [c for c in state["cycles"][1:] if c["status"] == "accepted"]
    first = accepted[0]["round"]
    assert first["loss_after"] < first["loss_before"]
    assert first["gate"]["objective"] == "recall_fpr" and first["gate"]["metric_pass"]
    assert len(first["hard"]) == 10 and len(first["easy"]) <= 5
    # The drafter saw training images only.
    sent = json.dumps(drafter.calls)
    assert not any(i in sent for i in plan["gate_ids"])
    assert not any(i in sent for i in plan["validation_ids"])
    bench = state["benchmark"]
    assert bench["final"]["n_rounds"] == crank.model.n_rounds
    assert [t["version"] for t in bench["trajectory"]][0] == "b0"
    out = tmp_path / "run"
    assert (out / "boost.final.json").exists()
    assert (out / "policy" / "Generative_AI.boost.md").read_text().startswith("# Generative_AI")
    trace_files = {e["file"] for e in state["traces"]}
    assert any(f.startswith("traces/boost-validation-") for f in trace_files)
    row = json.loads((out / sorted(trace_files)[0]).read_text().splitlines()[0])
    assert {"margin", "p_positive", "rules", "truth", "label"} <= set(row)


def test_boost_dry_run_with_label_blind_answers_adds_nothing(tmp_path: Path) -> None:
    plan, truth, images = _world()
    from pipeline.tree.boost import fake_boost_drafter

    crank = _boost(tmp_path, plan=plan, truth=truth, images=images,
                   drafter=fake_boost_drafter(), k_max=2)
    state = crank.run()
    assert state["status"] == "completed"
    assert state["n_accepted"] == 0 and crank.model.n_rounds == 0
    assert all(c["status"] in {"skipped", "no_split_candidate"} for c in state["cycles"][1:])


def test_boost_config_validation() -> None:
    base = dict(area="Generative_AI", models=["m1"], seed=1)
    for bad in ({"learning_rate": 0}, {"boost_depth": 3}, {"flip_repeats": 1},
                {"seed_weight": 0}, {"hard_n": 0}):
        with pytest.raises(ValueError):
            BoostConfig(**base, **bad).validate()
    BoostConfig(**base).validate()


def test_hard_gate_is_the_default_and_soft_allows_only_one_rate_worse() -> None:
    """Attila, 2026-12-20 14:08 UTC: "Hard gate for sure. Only allow regression in
    one dimension" (tree and graph). Soft stays an option and obeys the same
    one-dimension rule."""
    from pipeline.experiment import soft_gate

    assert BoostConfig(area="Generative_AI", models=["m1"], seed=1).boost_gate == "hard"
    loss = {"pass": True, "loss_before": 0.6, "loss_after": 0.5, "n_better": 9,
            "n_worse": 1, "sign_p": 0.01}
    rule = {"recall_ok": True, "fpr_ok": True, "anchor": {"ok": True}}
    flips = {"good": 3, "bad": 1}
    one_worse = {"recall_before": 0.60, "recall_after": 0.62, "fpr_before": 0.10,
                 "fpr_after": 0.12, "flips": flips}
    ok, rec = soft_gate.combine_with_guardrails(dict(loss), rule, one_worse)
    assert ok and rec["one_rate_worse_at_most"]
    both_worse = {"recall_before": 0.60, "recall_after": 0.59, "fpr_before": 0.10,
                  "fpr_after": 0.11, "flips": flips}
    ok, rec = soft_gate.combine_with_guardrails(dict(loss), rule, both_worse)
    assert not ok and not rec["one_rate_worse_at_most"]
    assert "only one may get worse" in rec["reason"]


# ---------------------------------------------------------------------------
# Drafter fixes (plan step G, docs/drafter-acceptance-review.md)


def test_boost_screen_counts_and_format_guard() -> None:
    pairs, truth, q, noise, answers, grads = _perfect_world()
    ev = boost.evaluate_question(q, pairs, answers[question_id(q)], grads, n_models=2,
                                 truth=truth)
    assert sum(ev.counts_yes.values()) == ev.n_yes and ev.counts_yes.get(POS)
    # The screen refuses a question with too few yes answers before the chance test.
    few = boost.evaluate_question(q, pairs, answers[question_id(q)], grads, n_models=2,
                                  screen_min_yes=10_000)
    assert not few.valid and few.reject_reason.startswith("screen:")
    model = boost.BoostedTrees.from_seed_tree(_seed_tree(), positive_class=POS)
    raw = json.dumps({"candidates": [{"question": "Are the image's width and height equal?"},
                                     {"question": "Do the eye reflections differ?"}]})
    kept, rejected = boost.parse_boost_candidates(raw, model=model, max_candidates=3,
                                                  reject_format_cues=True)
    assert [k for k, _ in kept] == ["Do the eye reflections differ?"]
    assert "image file" in rejected[0]["reason"]
    kept_all, _ = boost.parse_boost_candidates(raw, model=model, max_candidates=3)
    assert len(kept_all) == 2   # off by default


def test_contrast_items_pair_the_other_class_at_a_similar_score() -> None:
    truth = {"a1": POS, "a2": POS, "r1": NEG, "r2": NEG, "r3": NEG}
    margins = {("a1", "m"): -2.0, ("a2", "m"): 1.5, ("r1", "m"): -1.9, ("r2", "m"): 0.0,
               ("r3", "m"): 1.0}
    grads = boost.gradients(margins, truth, positive_class=POS)
    hard = boost.hard_items(grads, truth, margins, n=1)
    assert hard[0]["image_id"] == "a1"
    partners = boost.contrast_items(grads, truth, margins, hard, n=5)
    assert len(partners) == 1 and partners[0]["image_id"] == "r1"
    assert partners[0]["pair"] == 1 and partners[0]["partner_of"] == "a1"


def test_boost_feedback_packet_and_hit_rate(tmp_path: Path) -> None:
    plan, truth, images = _world()
    strategy = weak_signal_strategy(truth, POS, max_strength=0.7, router_noise=0.05, seed=3)
    drafter = _counting_drafter()
    crank = _boost(tmp_path, plan=plan, truth=truth, images=images, strategy=strategy,
                   drafter=drafter, init_tree=_seed_tree(), k_max=2, drafter_feedback="on",
                   examples_mode="contrast", screen_min_yes=10, screen_min_agreement=0.7)
    state = crank.run()
    assert state["status"] == "completed", state.get("error")
    first, second = (json.loads(c[1]["content"]) for c in drafter.calls[:2])
    assert "gate_context" in first and first["gate_context"]["validation_images"] == 60
    assert "tried_questions" not in first        # nothing measured yet
    rows = second["tried_questions"]
    assert rows and all("separation" in r and "router_agreement" in r for r in rows)
    assert drafter.calls[0][0]["content"].endswith(drafter_quality.DRAFTER_FEEDBACK_GUIDANCE)
    assert first.get("contrast_pairs")
    dq = state["drafter_quality"]
    assert dq["n_candidates"] >= 4 and dq["hit_rate"] is not None
    cycle = state["cycles"][1]
    assert all("quality" in c for c in cycle["round"]["growth"]["candidates"])
