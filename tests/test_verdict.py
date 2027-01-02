"""The winner rule for graph, tree and simple question."""
from math import comb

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
    truth, before, after = make(**changes)
    return v.decide({"x": v.compare(truth, [before], [after], positive=AI)})["x"]


def test_flip_p_is_the_sign_test_for_single_readings():
    def sign_test(up, down):
        n = up + down
        return min(1, 2 * sum(comb(n, i) for i in range(min(up, down) + 1)) / 2**n)

    for up, down in ((0, 0), (5, 0), (0, 6), (4, 4), (27, 46), (300, 240)):
        assert v.flip_p([1] * up + [-1] * down + [0] * 9) == pytest.approx(sign_test(up, down))


def test_flip_p_weighs_an_image_by_how_far_it_moved():
    # Of the 8 ways to set the signs of 5, 1 and 1, only the two extremes reach 7.
    assert v.flip_p([5, 1, 1]) == pytest.approx(2 / 8)
    # 3 is reached or passed by every way to set these signs.
    assert v.flip_p([5, -1, -1]) == 1


def test_counts_and_rates():
    row = one(fixed_pos=40, broken_pos=5, fixed_neg=3, broken_neg=1)
    assert (row["fixed"], row["broken"]) == (43, 6)
    assert row["right_after"] - row["right_before"] == 37
    assert row["recall"]["change"] == pytest.approx(.07)
    assert row["fpr"]["change"] == pytest.approx(-.004)
    # 37 more right answers of 1,000.
    assert row["accuracy"]["change"] == .037 and .02 < row["accuracy"]["low"] < .037 < row["accuracy"]["high"] < .055
    assert row["verdict"] == v.BETTER


def test_swapping_the_policies_swaps_the_verdict():
    truth, before, after = make(fixed_pos=40, broken_pos=5, fixed_neg=3, broken_neg=1)
    back = v.decide({"x": v.compare(truth, [after], [before], positive=AI)})["x"]
    assert back["verdict"] == v.WORSE


def test_flagging_more_is_not_a_win():
    """Recall up 16 points and false alarms up 5: right more often, but no winner."""
    row = one(fixed_pos=80, broken_neg=25)
    assert row["p"] < .001 and row["fpr"]["high"] > .03
    assert row["verdict"] == v.NO_ANSWER


def both_ways(**changes):
    """The verdict of the new policy against the old one, and of the old one against the new one."""
    truth, before, after = make(**changes)
    rows = v.decide({"x": v.compare(truth, [before], [after], positive=AI)})
    back = v.decide({"x": v.compare(truth, [after], [before], positive=AI)})
    return rows["x"], back["x"]


def test_a_sure_gain_with_a_slip_inside_the_tolerance_is_named_and_not_proven():
    """Recall up 6 points. False alarms up 2, but the interval reaches past 3."""
    row, back = both_ways(fixed_pos=30, broken_neg=10)
    assert row["fpr"]["change"] == pytest.approx(.02) and row["fpr"]["high"] > .03
    assert row["recall"]["p_adjusted"] <= .05 and row["verdict"] == v.MAYBE_BETTER
    assert row["why"].startswith("recall is better, and FPR stayed")
    assert back["verdict"] == v.MAYBE_WORSE and "the other policy has the better recall" in back["why"]
    # The same the other way round: fewer false alarms, and recall down 2 points.
    row, back = both_ways(fixed_neg=20, broken_pos=10)
    assert row["verdict"] == v.MAYBE_BETTER and row["why"].startswith("FPR is better, and recall stayed")
    assert back["verdict"] == v.MAYBE_WORSE


def test_a_trade_inside_the_tolerance_favours_nobody():
    for row in both_ways(fixed_pos=14, broken_neg=13):
        assert max(row[rate]["p_adjusted"] for rate in v.RATES) <= .05
        assert row["verdict"] == v.NO_ANSWER and row["why"].startswith("a trade")


def test_the_middle_result_needs_a_rate_that_is_sure_and_a_tolerance():
    # A slip of exactly 0.03 is past the tolerance.
    assert one(fixed_pos=40, broken_neg=15)["verdict"] == v.NO_ANSWER
    # Seven images could be chance: the test corrects for both rates.
    row = one(fixed_pos=7, broken_neg=1)
    assert row["recall"]["p"] == pytest.approx(2 / 2**7) and row["recall"]["p_adjusted"] <= .05
    row = one(fixed_pos=6, broken_neg=1)
    assert row["recall"]["p"] < .05 < row["recall"]["p_adjusted"] and row["verdict"] == v.NO_ANSWER
    # In the hidden-rule test only the p value counts.
    truth, before, after = make(fixed_pos=30, broken_neg=20)
    row = v.compare(truth, [before], [after], positive=AI)
    assert v.decide({"x": row}, max_loss=1)["x"]["verdict"] == v.NO_ANSWER


def test_small_changes_give_no_answer():
    assert one(fixed_pos=6, broken_pos=3)["verdict"] == v.NO_ANSWER
    assert one()["verdict"] == v.NO_ANSWER


def test_missing_answers_count_as_wrong():
    truth, before, after = make()
    after["r400"] = None
    del after["a400"]
    row = v.compare(truth, [before], [after], positive=AI)
    assert row["broken"] == 2 and row["missing_after"] == 2
    assert row["fpr"]["change"] == pytest.approx(.002)


def test_rejects_what_cannot_be_compared():
    truth, before, after = make()
    for wrong in (dict(after=[{**after, "other": AI}]), dict(after=[after, after]), dict(before=[]),
                  dict(truth={"a": AI}, before=[{}], after=[{}]), dict(truth={})):
        with pytest.raises(ValueError):
            v.compare(**{**dict(truth=truth, before=[before], after=[after], positive=AI), **wrong})


def test_more_readings_tell_a_lasting_change_from_chance():
    """40 images waver in both policies. The new one also gets 12 images right that were always wrong."""
    truth, before, after = make(wrong_pos=52, fixed_pos=12)
    # Images 12 to 51 waver: right in half of the readings, each with its own turn.
    def readings(answers):
        return [{**answers, **{f"a{i}": AI if (i + turn) % 2 else REAL for i in range(12, 52)}}
                for turn in range(4)]

    row = v.compare(truth, readings(before), readings(after), positive=AI)
    assert (row["readings"], row["fixed"], row["broken"], row["gain"]) == (4, 12, 0, 12)
    assert row["right_after"] - row["right_before"] == 12 and row["p"] < .001
    assert row["recall"]["change"] == pytest.approx(12 / 500)
    # The number of readings is never taken for a number of images.
    once = v.compare(truth, readings(before)[:1], readings(after)[:1], positive=AI)
    assert once["p"] == pytest.approx(row["p"]) and once["recall"] == row["recall"]


def test_images_of_one_request_are_one_draw():
    """30 images fixed and 10 broken look sure if each stands alone, and not if they moved by tens."""
    truth, before, after = make(fixed_pos=30, broken_pos=10)
    names = sorted(truth, key=lambda i: (i[0], int(i[1:])))
    tens = [names[i:i + 10] for i in range(0, len(names), 10)]
    alone = v.compare(truth, [before], [after], positive=AI)
    asked = v.compare(truth, [before], [after], positive=AI, requests=tens)
    assert alone["p"] < .01 and asked["p"] == pytest.approx(10 / 16)
    assert (alone["requests"], asked["requests"]) == (1000, 100) and asked["gain"] == alone["gain"] == 20
    assert asked["recall"]["change"] == alone["recall"]["change"]
    assert asked["recall"]["low"] < 0 < alone["recall"]["low"]
    # Spread over the requests, the same changes are as sure as before.
    spread = [names[i::100] for i in range(100)]
    asked = v.compare(truth, [before], [after], positive=AI, requests=spread)
    assert asked["p"] < .01
    for wrong in (tens[1:], tens + [["a0"]]):
        with pytest.raises(ValueError, match="exactly one request"):
            v.compare(truth, [before], [after], positive=AI, requests=wrong)


def test_digits_have_counts_and_no_rates():
    row = v.compare({"a": "3", "b": "5"}, [{"a": "3"}], [{"a": "3", "b": "5"}], positive=None)
    assert row["fixed"] == 1 and row["missing_before"] == 1 and "recall" not in row
    assert row["accuracy"]["change"] == .5 and row["accuracy"]["low"] < .5 < row["accuracy"]["high"]


def test_digits_are_decided_on_right_answers():
    truth = {f"d{i}": "3" for i in range(20)}
    right, wrong = dict(truth), dict.fromkeys(truth, "5")
    rows = v.decide({name: v.compare(truth, [before], [after], positive=None) for name, before, after in (
        ("up", wrong, right), ("down", right, wrong), ("same", right, right),
        ("one image", {**right, "d0": "5"}, right))})
    assert [r["verdict"] for r in rows.values()] == [v.BETTER, v.WORSE, v.NO_ANSWER, v.NO_ANSWER]
    # Corrected for the size of the family, as for yes/no questions.
    assert rows["up"]["p_adjusted"] == pytest.approx(4 * rows["up"]["p"])


def test_a_policy_that_learned_nothing_counts_in_its_family():
    truth = {f"d{i}": "3" for i in range(40)}
    before = {i: "3" if n > 14 else "5" for n, i in enumerate(truth) if n}      # One is missing, 14 are wrong.
    after = before | {f"d{i}": "3" for i in range(2, 15)} | {f"d{i}": "5" for i in range(15, 19)}
    row = v.compare(truth, [before], [after], positive=None)
    same = v.unchanged(row)
    assert (row["fixed"], row["broken"], same["missing_after"]) == (13, 4, 1)
    assert same == v.compare(truth, [before], [before], positive=None)
    # Alone it would pass. The second comparison was planned as well, so the p value doubles.
    assert v.decide({"tree": row})["tree"]["verdict"] == v.BETTER
    both = v.decide({"tree": row, "graph": same})
    assert {arm: one["verdict"] for arm, one in both.items()} == {"tree": v.NO_ANSWER, "graph": v.NO_ANSWER}
    assert both["tree"]["p_adjusted"] == pytest.approx(2 * row["p"]) and both["graph"]["p_adjusted"] == 1


def test_holm():
    assert v.holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])
    assert v.holm([]) == []
    rows = {name: {"p": p, "gain": 8, "recall": {"change": .05, "low": 0, "high": .1, "p": p},
                   "fpr": {"change": 0, "low": -.1, "high": 0, "p": 1}}
            for name, p in (("a", .02), ("b", .03), ("c", .9))}
    assert [r["verdict"] for r in v.decide(rows).values()] == [v.NO_ANSWER] * 3


def test_interval_has_width_without_changes():
    change, low, high = v.paired_interval([[0]] * 500)
    assert change == 0 and -.03 < low < 0 < high < .03


def test_interval_for_images_that_stand_alone_is_agresti_and_mins():
    up, down, n = 27, 9, 400
    change, low, high = v.paired_interval([[1]] * up + [[-1]] * down + [[0]] * (n - up - down))
    b, c, total = up + .5, down + .5, n + 2
    half = 1.959964 * (b + c - (b - c) ** 2 / total) ** .5 / total
    assert change == pytest.approx(18 / 400)
    assert (low, high) == (pytest.approx((b - c) / total - half), pytest.approx((b - c) / total + half))
