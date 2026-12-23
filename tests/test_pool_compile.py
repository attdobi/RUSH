"""Compiling a tree from a pool of answered questions (:mod:`pipeline.tree.pool`)."""
from __future__ import annotations

import random

import pytest

from pipeline.tree import growth, pool
from pipeline.tree.model import NO, YES, DecisionTree, question_id

READER = "reader"
DIGIT_QUESTION = "Review the image and return the digit in the image (0-9)."
DIGITS = [str(n) for n in range(10)]


def _stump(label: str = "a") -> DecisionTree:
    return DecisionTree.stump(area="demo", classes=["a", "b"], label=label)


def _samples(truth: dict[str, str]) -> list[growth.Sample]:
    return growth.make_samples(truth, [READER], truth)


def _answers(by_question: dict[str, dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    for text, rows in by_question.items():
        for image_id, answer in rows.items():
            out.setdefault((image_id, READER), {})[question_id(text)] = answer
    return out


def _ids(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{k:03d}" for k in range(n)]


def test_a_split_is_scored_on_the_right_answers_too() -> None:
    """Two questions catch the same ten mistakes. One also says yes on 30
    images the leaf already labels correctly, the other on two. Counting only
    the mistakes cannot tell them apart. Counting every image can."""
    good, bad = _ids("a", 90), _ids("b", 10)
    truth = {**dict.fromkeys(good, "a"), **dict.fromkeys(bad, "b")}
    sharp = {i: YES if i in bad or i in good[:2] else NO for i in truth}
    blunt = {i: YES if i in bad or i in good[:30] else NO for i in truth}
    answers = _answers({"Is it sharp?": sharp, "Is it blunt?": blunt})

    compiled = pool.compile_pool(_stump(), _samples(truth), answers,
                                 ["Is it blunt?", "Is it sharp?"], min_leaf=5, max_splits=1)

    assert [step.split.question for step in compiled.steps] == ["Is it sharp?"]
    assert compiled.steps[0].split.yes_label == "b"
    assert compiled.units == [[0]]
    assert pool.wrong(compiled.start, _samples(truth), answers) == 10
    assert pool.wrong(compiled.tree, _samples(truth), answers) == 2


def test_the_next_split_is_the_one_that_helps_the_whole_set_most() -> None:
    """A clean split of a small branch loses to a fair split of a large one."""
    truth, first = {}, {}
    for digit, n, wrong_n in (("1", 400, 100), ("2", 40, 20)):
        for k, image_id in enumerate(_ids(f"d{digit}_", n)):
            truth[image_id] = digit if k >= wrong_n else "7"
            first[image_id] = digit
    cue = {i: YES if truth[i] == "7" and (i.startswith("d2") or int(i[-3:]) < 80) else NO
           for i in truth}
    start = DecisionTree.digit_root(area="demo", classes=DIGITS, question=DIGIT_QUESTION)
    root = start.node("r").question_id
    answers = _answers({"Does it have a bar?": cue})
    for image_id, digit in first.items():
        answers[(image_id, READER)][root] = digit

    compiled = pool.compile_pool(start, _samples(truth), answers, ["Does it have a bar?"],
                                 min_leaf=5)

    assert [step.split.leaf_id for step in compiled.steps] == ["r.1", "r.2"]
    assert compiled.steps[0].split.gain < compiled.steps[1].split.gain
    assert compiled.steps[0].drop > compiled.steps[1].drop
    assert compiled.units == [[0], [1]]
    assert compiled.tree_after(1).n_questions == 2


def test_an_image_without_a_first_answer_is_left_out() -> None:
    start = DecisionTree.digit_root(area="demo", classes=DIGITS, question=DIGIT_QUESTION)
    truth = {"x1": "1", "x2": "2"}
    answers = {("x1", READER): {start.node("r").question_id: "1"}}

    compiled = pool.compile_pool(start, _samples(truth), answers, ["Is it tall?"])

    assert (compiled.n_samples, compiled.unplaced, compiled.steps) == (1, 1, [])
    assert pool.wrong(start, _samples(truth), answers) == 1


def test_a_split_that_moves_no_label_joins_the_first_one_below_it_that_does() -> None:
    """60 of a and 40 of b. The first question leaves a majority of a on both
    sides. The second was asked only below it, and it moves a label there."""
    truth = {**dict.fromkeys(_ids("a", 60), "a"), **dict.fromkeys(_ids("b", 40), "b")}
    a, b = _ids("a", 60), _ids("b", 40)
    left = set(a[:20]) | set(b[:2])
    first = {i: YES if i in left else NO for i in truth}
    second = {i: YES if i in set(b[2:36]) | set(a[20:23]) else NO for i in truth if i not in left}
    answers, samples = _answers({"Is it left?": first, "Is it dotted?": second}), _samples(truth)

    compiled = pool.compile_pool(_stump(), samples, answers, ["Is it left?", "Is it dotted?"],
                                 min_leaf=5)

    assert [(s.split.leaf_id, s.split.question, s.changes_labels) for s in compiled.steps] == [
        ("r", "Is it left?", False), ("r.n", "Is it dotted?", True)]
    assert compiled.units == [[0, 1]]
    assert [step.unit for step in compiled.steps] == [0, 0]
    assert compiled.tree_after(0).fingerprint() == compiled.start.fingerprint()
    tree = compiled.tree_after(1)
    assert tree.n_questions == 2
    assert growth.without_idle(tree, compiled.start).fingerprint() == tree.fingerprint()
    assert pool.wrong(compiled.start, samples, answers) == 40
    assert pool.wrong(tree, samples, answers) == 3 + 4 + 2


def test_a_waiting_split_with_nothing_below_it_is_not_kept() -> None:
    truth = {**dict.fromkeys(_ids("a", 60), "a"), **dict.fromkeys(_ids("b", 40), "b")}
    a, b = _ids("a", 60), _ids("b", 40)
    first = {i: YES if i in set(a[:20]) | set(b[:2]) else NO for i in truth}
    answers = _answers({"Is it left?": first})

    compiled = pool.compile_pool(_stump(), _samples(truth), answers, ["Is it left?"], min_leaf=5)

    assert len(compiled.steps) == 1 and not compiled.steps[0].changes_labels
    assert compiled.steps[0].unit is None and compiled.units == []
    assert compiled.tree.fingerprint() == compiled.start.fingerprint()


def test_the_compile_keeps_count_the_way_the_tree_decides() -> None:
    rng = random.Random(7)
    truth = {i: rng.choice("ab") for i in _ids("x", 400)}
    texts = [f"Question {n}?" for n in range(6)]
    by_question = {}
    for n, text in enumerate(texts):
        by_question[text] = {
            i: rng.choice([YES, NO, "unknown"] if n == 0 else [YES, NO])
            if rng.random() < 0.5 else (YES if truth[i] == "b" else NO) for i in truth}
    answers, samples = _answers(by_question), _samples(truth)

    compiled = pool.compile_pool(_stump(), samples, answers, texts, min_leaf=10)

    assert compiled.steps
    tree = compiled.tree
    by_leaf = growth.group_by_leaf(samples, growth.route(tree, samples, answers))
    for leaf in tree.leaves():
        counts = leaf.stats.get("class_counts")
        if counts is not None:
            found = {label: sum(1 for s in by_leaf.get(leaf.node_id, []) if s.truth == label)
                     for label in counts}
            assert found == counts
    again = pool.compile_pool(_stump(), samples, answers, list(reversed(texts)), min_leaf=10)
    assert again.tree.fingerprint() == tree.fingerprint()
    assert compiled.to_dict()["schema"] == pool.SCHEMA


def test_a_question_is_tried_only_where_it_was_answered() -> None:
    good, bad = _ids("a", 90), _ids("b", 10)
    truth = {**dict.fromkeys(good, "a"), **dict.fromkeys(bad, "b")}
    asked = {i: YES for i in bad} | {i: NO for i in good[:60]}
    answers, samples = _answers({"Is it sharp?": asked}), _samples(truth)

    strict = pool.compile_pool(_stump(), samples, answers, ["Is it sharp?"], min_leaf=5)
    loose = pool.compile_pool(_stump(), samples, answers, ["Is it sharp?"], min_leaf=5,
                              min_coverage=0.7)

    assert strict.steps == []
    assert [step.split.default_branch for step in loose.steps] == [NO]
    # The 30 images without an answer were sent down the default branch. The
    # gate gives them no label until they are asked.
    assert pool.wrong(loose.tree, samples, answers) == 30


def _noisy_case(seed: int, n: int = 600) -> tuple[dict[str, str], dict, list[str]]:
    rng = random.Random(seed)
    truth = {i: "b" if rng.random() < 0.2 else "a" for i in _ids("x", n)}
    real = {i: (YES if truth[i] == "b" else NO) if rng.random() < 0.9 else rng.choice([YES, NO])
            for i in truth}
    by_question = {"Is it real?": real}
    for k in range(12):
        by_question[f"Is it noise {k}?"] = {i: rng.choice([YES, NO]) for i in truth}
    return truth, _answers(by_question), list(by_question)


def test_cross_validation_keeps_the_real_question_and_drops_the_noise() -> None:
    truth, answers, texts = _noisy_case(3)
    samples = _samples(truth)
    requests = [sorted(truth)[k:k + 10] for k in range(0, len(truth), 10)]

    report = pool.cross_validate(_stump(), samples, answers, texts, requests=requests,
                                 min_leaf=10, max_splits=8)
    noise = pool.cross_validate(_stump(), samples, answers, texts[1:], requests=requests,
                                min_leaf=10, max_splits=8)

    assert report["best_units"] == 1
    assert report["wrong_by_units"][1] < report["wrong_by_units"][0] / 2
    assert noise["best_units"] == 0
    assert sum(map(len, requests)) == report["n_samples"]


def test_the_gate_tests_units_in_order_and_stops_at_the_first_that_fails() -> None:
    truth, answers, texts = _noisy_case(5)
    compiled = pool.compile_pool(_stump(), _samples(truth), answers, texts, min_leaf=10,
                                 max_splits=6)
    assert len(compiled.units) >= 2
    assert compiled.steps[compiled.units[0][-1]].split.question == "Is it real?"

    fresh_truth, fresh_answers, _ = _noisy_case(11)
    fresh = _samples(fresh_truth)
    requests = [sorted(fresh_truth)[k:k + 10] for k in range(0, len(fresh_truth), 10)]
    result = pool.gate_in_sequence(compiled, fresh, fresh_answers, requests=requests)

    assert result["kept"] == 1
    assert [test["passes"] for test in result["tests"]] == [True, False]
    assert result["tests"][0]["better"] > result["tests"][0]["worse"]
    twice = pool.gate_in_sequence(compiled, fresh, [fresh_answers, fresh_answers],
                                  requests=requests)
    assert twice["tests"][0]["gain"] == 2 * result["tests"][0]["gain"]


def test_bad_options_are_refused() -> None:
    with pytest.raises(ValueError):
        pool.compile_pool(_stump(), [], {}, [], criterion="luck")
    with pytest.raises(ValueError):
        pool.compile_pool(_stump(), [], {}, [], min_coverage=0)
    compiled = pool.compile_pool(_stump(), [], {}, [])
    with pytest.raises(ValueError):
        compiled.tree_after(1)
