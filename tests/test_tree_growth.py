"""Split scoring, the split guards and leaf selection (no model calls)."""
from __future__ import annotations

import random

import pytest

from pipeline import experiment as exp
from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.tree import growth
from pipeline.tree.model import NO, UNKNOWN, YES, DecisionTree, question_id

CLASSES = ("gen_ai", "not_gen_ai")
MODELS = ["m1", "m2", "m3"]
Q = "Is any visible text garbled?"


def _truth(n_per_class: int = 10) -> dict[str, str]:
    truth = {f"g{i:02d}": "gen_ai" for i in range(n_per_class)}
    truth.update({f"n{i:02d}": "not_gen_ai" for i in range(n_per_class)})
    return truth


def _perfect(samples: list[growth.Sample]) -> dict[tuple[str, str], str]:
    return {s.pair: (YES if s.truth == "gen_ai" else NO) for s in samples}


def _evaluate(answers, samples, **kwargs) -> growth.SplitEval:
    params = dict(leaf_id="r", classes=CLASSES, leaf_label="not_gen_ai", n_models=len(MODELS),
                  min_leaf=3, min_gain=0.01, alpha=0.05, n_candidates=3, seed=7)
    params.update(kwargs)
    return growth.evaluate_split(Q, samples, answers, **params)


def test_impurity_measures() -> None:
    assert growth.gini({"a": 5, "b": 5}) == pytest.approx(0.5)
    assert growth.gini({"a": 10}) == 0.0 and growth.gini({}) == 0.0
    assert growth.entropy({"a": 5, "b": 5}) == pytest.approx(1.0)
    assert growth.entropy({"a": 4, "b": 0}) == 0.0
    with pytest.raises(ValueError):
        growth.impurity({"a": 1}, "variance")


def test_majority_label_ties_prefer_the_current_label() -> None:
    assert growth.majority_label({"a": 3, "b": 1}, classes=("a", "b")) == "a"
    assert growth.majority_label({"a": 2, "b": 2}, classes=("a", "b"), prefer="b") == "b"
    assert growth.majority_label({"a": 2, "b": 2}, classes=("a", "b")) == "a"
    assert growth.majority_label({}, classes=("a", "b"), prefer="b") == "b"


def test_perfect_question_is_a_valid_split() -> None:
    samples = growth.make_samples(_truth(), MODELS, _truth())
    result = _evaluate(_perfect(samples), samples)
    assert result.valid and result.reject_reason is None
    assert result.gain == pytest.approx(0.5) and result.impurity_after == 0.0
    assert (result.yes_label, result.no_label) == ("gen_ai", "not_gen_ai")
    assert result.errors_before == 30 and result.errors_after == 0
    assert result.router_agreement == 1.0
    assert result.p_value is not None and result.p_value <= result.alpha


def test_chance_guard_rejects_a_split_that_luck_explains() -> None:
    """A 11/9 versus 9/11 split has positive gain, different child labels and
    big enough children. Only the permutation test stands between it and the
    tree, and it must say no."""
    truth = _truth(20)
    samples = growth.make_samples(truth, MODELS, truth)
    yes_images = {f"g{i:02d}" for i in range(11)} | {f"n{i:02d}" for i in range(9)}
    weak = {s.pair: (YES if s.image_id in yes_images else NO) for s in samples}

    unguarded = _evaluate(weak, samples, min_gain=0.0, alpha=0.0)
    assert unguarded.valid and unguarded.gain > 0 and unguarded.p_value is None
    assert (unguarded.yes_label, unguarded.no_label) == ("gen_ai", "not_gen_ai")

    guarded = _evaluate(weak, samples, min_gain=0.0, alpha=0.05)
    assert not guarded.valid and "chance guard" in guarded.reject_reason
    assert guarded.p_value > guarded.alpha == pytest.approx(0.05 / 3, abs=1e-6)
    # Same inputs, same verdict: the test is seeded.
    assert _evaluate(weak, samples, min_gain=0.0, alpha=0.05).p_value == guarded.p_value


def test_min_leaf_and_label_change_guards() -> None:
    truth = _truth()
    samples = growth.make_samples(truth, MODELS, truth)
    lopsided = {s.pair: (YES if s.image_id == "g00" else NO) for s in samples}
    small = _evaluate(lopsided, samples)
    assert not small.valid and "min_leaf" in small.reject_reason

    # A split that separates nothing the leaf label cares about.
    skew = {f"g{i:02d}": "gen_ai" for i in range(16)}
    skew.update({f"n{i:02d}": "not_gen_ai" for i in range(4)})
    skew_samples = growth.make_samples(skew, MODELS, skew)
    answers = {s.pair: (YES if int(s.image_id[1:]) % 2 else NO) for s in skew_samples}
    same = growth.evaluate_split(
        Q, skew_samples, answers, leaf_id="r", classes=CLASSES, leaf_label="gen_ai",
        n_models=3, min_leaf=3, min_gain=0.0, alpha=0.0,
    )
    assert not same.valid


def test_unknown_answers_follow_the_majority_branch() -> None:
    truth = _truth()
    samples = growth.make_samples(truth, MODELS, truth)
    answers = _perfect(samples)
    dropped = [s.pair for s in samples if s.image_id in {"n00", "n01"}]
    for pair in dropped:
        answers[pair] = UNKNOWN
    extra_yes = [s.pair for s in samples if s.image_id == "n02"]
    for pair in extra_yes:
        answers[pair] = YES
    result = _evaluate(answers, samples, alpha=0.0)
    assert result.n_unknown == 6 and result.default_branch == YES
    assert result.n_yes == 30 + 3 + 6
    nothing = _evaluate({}, samples, alpha=0.0)
    assert not nothing.valid and nothing.reject_reason == "no usable answers"


def test_inconsistent_routers_score_worse() -> None:
    truth = _truth()
    samples = growth.make_samples(truth, MODELS, truth)
    noisy = _perfect(samples)
    for s in samples:
        if s.model_id == "m3":
            noisy[s.pair] = YES if noisy[s.pair] == NO else NO
    clean, mixed = _evaluate(_perfect(samples), samples), _evaluate(noisy, samples, alpha=0.0)
    assert mixed.gain < clean.gain and mixed.router_agreement == 0.0


def test_permutation_shuffles_whole_images() -> None:
    truth = _truth()
    samples = growth.make_samples(truth, MODELS, truth)
    answers = _perfect(samples)
    p = growth.permutation_p_value(
        samples, answers, criterion="gini", observed_gain=0.5, n_permutations=100,
        rng=random.Random(1),
    )
    assert p == pytest.approx(1 / 101)  # nothing random reaches a perfect split


def test_permutation_keeps_router_membership_fixed() -> None:
    # Router m1 sees 20 extra AI images that m2 does not, and m1 says yes to
    # everything while m2 says no. The question says nothing about the image,
    # yet pooled it "separates" the classes because membership differs. A
    # shuffle across all images would call that rare; within routers it is
    # exactly what chance gives.
    truth = {f"s{i:02d}": ("gen_ai" if i % 2 else "not_gen_ai") for i in range(40)}
    truth.update({f"x{i:02d}": "gen_ai" for i in range(20)})
    samples = [growth.Sample(i, m, truth[i]) for i in sorted(truth) if i.startswith("s")
               for m in ("m1", "m2")]
    samples += [growth.Sample(i, "m1", truth[i]) for i in sorted(truth) if i.startswith("x")]
    answers = {s.pair: (YES if s.model_id == "m1" else NO) for s in samples}
    ev = growth.evaluate_split(Q, samples, answers, leaf_id="r", classes=CLASSES,
                               leaf_label="not_gen_ai", n_models=2, min_leaf=3,
                               min_gain=0.01, alpha=0.05, n_candidates=3, seed=7)
    assert ev.gain > 0.01
    assert ev.p_value == 1.0 and not ev.valid and "chance guard" in ev.reject_reason


def test_carried_question_is_retested_on_new_samples_only() -> None:
    truth = _truth()
    samples = growth.make_samples(truth, MODELS, truth)
    answers = _perfect(samples)
    ev = _evaluate(answers, samples, test_members=[])
    assert not ev.valid and "no samples left" in ev.reject_reason
    fresh = [s for s in samples if s.image_id.endswith(("5", "6", "7", "8", "9"))]
    ev = _evaluate(answers, samples, test_members=fresh)
    assert ev.valid and ev.extra["n_test"] == len(fresh) and ev.extra["test_gain"] == 0.5
    # On new samples where the answer is noise, the old fit does not carry it.
    noisy = {**answers, **{s.pair: (YES if int(s.image_id[1:]) % 2 else NO) for s in fresh}}
    assert not _evaluate(noisy, samples, test_members=fresh).valid


def test_choose_best_prefers_gain_then_is_stable() -> None:
    truth = _truth()
    samples = growth.make_samples(truth, MODELS, truth)
    perfect = _evaluate(_perfect(samples), samples)
    weaker_answers = _perfect(samples)
    for s in samples:
        if s.image_id in {"g00", "g01", "g02"}:
            weaker_answers[s.pair] = NO
    weaker = growth.evaluate_split(
        "Does a hand show six fingers?", samples, weaker_answers, leaf_id="r",
        classes=CLASSES, leaf_label="not_gen_ai", n_models=3, alpha=0.0,
    )
    assert growth.choose_best([weaker, perfect]) is perfect
    assert growth.choose_best([]) is None


def test_select_leaf_picks_most_errors_and_honors_skips() -> None:
    tree = DecisionTree.stump(area="Generative_AI", classes=CLASSES, label="not_gen_ai")
    truth = _truth()
    samples = growth.make_samples(truth, MODELS, truth)
    by_leaf = growth.group_by_leaf(samples, growth.route(tree, samples, {}))
    pick = lambda **kw: growth.select_leaf(  # noqa: E731
        tree, by_leaf, n_models=3, min_leaf=3, max_depth=4, **kw)
    assert pick() == "r"
    assert pick(skip={"r": len(by_leaf["r"])}) is None          # nothing new since the failure
    assert pick(skip={"r": len(by_leaf["r"]) - 9}) == "r"        # 3 new images arrived
    assert growth.select_leaf(tree, by_leaf, n_models=3, min_leaf=3, max_depth=0) is None
    assert growth.select_leaf(tree, by_leaf, n_models=3, min_leaf=11, max_depth=4) is None

    grown = tree.split_leaf("r", question=Q, yes_label="gen_ai", no_label="not_gen_ai")
    answers = {s.pair: {question_id(Q): (YES if s.truth == "gen_ai" else NO)} for s in samples}
    pure = growth.group_by_leaf(samples, growth.route(grown, samples, answers))
    assert growth.select_leaf(grown, pure, n_models=3, min_leaf=3, max_depth=4) is None


def test_apply_split_and_votes_feed_the_shared_metric_code() -> None:
    tree = DecisionTree.stump(area="Generative_AI", classes=CLASSES, label="not_gen_ai")
    truth = _truth()
    samples = growth.make_samples(truth, MODELS, truth)
    chosen = _evaluate(_perfect(samples), samples)
    grown = growth.apply_split(tree, chosen, version="t1", provenance={"cycle": 1})
    assert grown.version == "t1" and grown.node("r").provenance["cycle"] == 1
    assert grown.node("r.y").stats["class_counts"] == {"gen_ai": 30}

    answers = {s.pair: {chosen.question_id: _perfect(samples)[s.pair]} for s in samples}
    before = growth.votes_from_decisions(growth.route(tree, samples, answers))
    after = growth.votes_from_decisions(growth.route(grown, samples, answers))
    metrics = exp.panel_metrics(after, truth, task=GENAI_BINARY)
    assert metrics[exp.SYSTEM_SCORER]["macro_f1"] == 1.0 and set(metrics) == {*MODELS, "system"}
    gate = exp.gate_comparison(before, after, truth, task=GENAI_BINARY)
    assert exp.metric_passes(gate["value_before"], gate["value_after"], epsilon=0.0)
    report = growth.leaf_report(grown, growth.group_by_leaf(samples, growth.route(
        grown, samples, answers)), n_models=3)
    assert [row["errors"] for row in report] == [0.0, 0.0]
