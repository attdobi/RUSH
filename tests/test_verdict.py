"""The winner rule for graph, tree and simple question."""
import pytest

from pipeline.experiment import verdict as v

AI, REAL = "gen_ai", "not_gen_ai"


def make(n=500, fixed_pos=0, broken_pos=0, fixed_neg=0, broken_neg=0, wrong_pos=100, wrong_neg=20):
    """Answers of two policies on n AI and n real images, with exact changes."""
    truth = {f"a{i}": AI for i in range(n)} | {f"r{i}": REAL for i in range(n)}
    before = {i: t for i, t in truth.items()}
    for i in range(wrong_pos):
        before[f"a{i}"] = REAL
    for i in range(wrong_neg):
        before[f"r{i}"] = AI
    after = dict(before)
    for i in range(fixed_pos):
        after[f"a{i}"] = AI
    for i in range(broken_pos):
        after[f"a{n - 1 - i}"] = REAL
    for i in range(fixed_neg):
        after[f"r{i}"] = REAL
    for i in range(broken_neg):
        after[f"r{n - 1 - i}"] = AI
    return truth, before, after


def one(**changes):
    row = v.compare(*make(**changes), positive=AI)
    return v.decide({"x": row})["x"]


def test_exact_p():
    assert v.exact_p(0, 0) == 1
    assert v.exact_p(5, 0) == pytest.approx(0.0625)
    assert v.exact_p(0, 6) == pytest.approx(0.03125)
    assert v.exact_p(4, 4) == 1


def test_counts_and_rates():
    row = one(fixed_pos=40, broken_pos=5, fixed_neg=3, broken_neg=1)
    assert (row["fixed"], row["broken"]) == (43, 6)
    assert row["right_after"] - row["right_before"] == 37
    assert row["recall"]["change"] == pytest.approx(.07)
    assert row["fpr"]["change"] == pytest.approx(-.004)
    assert row["verdict"] == v.BETTER


def test_swapping_the_policies_swaps_the_verdict():
    truth, before, after = make(fixed_pos=40, broken_pos=5, fixed_neg=3, broken_neg=1)
    back = v.decide({"x": v.compare(truth, after, before, positive=AI)})["x"]
    assert back["verdict"] == v.WORSE


def test_flagging_more_is_not_a_win():
    """Recall up 16 points and false alarms up 5: right more often, but no winner."""
    row = one(fixed_pos=80, broken_neg=25)
    assert row["p"] < .001 and row["fpr"]["high"] > .03
    assert row["verdict"] == v.NO_ANSWER


def test_small_changes_give_no_answer():
    assert one(fixed_pos=6, broken_pos=3)["verdict"] == v.NO_ANSWER
    assert one()["verdict"] == v.NO_ANSWER


def test_missing_answers_count_as_wrong():
    truth, before, after = make()
    after["r400"] = None
    del after["a400"]
    row = v.compare(truth, before, after, positive=AI)
    assert row["broken"] == 2 and row["missing_after"] == 2
    assert row["fpr"]["change"] == pytest.approx(.002)


def test_rejects_answers_from_another_set():
    truth, before, after = make()
    with pytest.raises(ValueError):
        v.compare(truth, before, {**after, "other": AI}, positive=AI)
    with pytest.raises(ValueError):
        v.compare({"a": AI}, {}, {}, positive=AI)


def test_holm():
    assert v.holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])
    assert v.holm([]) == []
    rows = {name: {"p": p, "fixed": 9, "broken": 1, "recall": {"low": 0, "high": .1},
                   "fpr": {"low": -.1, "high": 0}} for name, p in (("a", .02), ("b", .03), ("c", .9))}
    assert [r["verdict"] for r in v.decide(rows).values()] == [v.NO_ANSWER] * 3


def test_interval_has_width_without_changes():
    change, low, high = v.paired_interval(0, 0, 500)
    assert change == 0 and -.03 < low < 0 < high < .03
