"""Learning where a cheap reader can be trusted (:mod:`pipeline.tree.second_look`)."""
from __future__ import annotations

import json
import random

from pipeline.tree import second_look as sl
from pipeline.tree.second_look import LOOK, TRUST, Reading

LABELS = [str(n) for n in range(10)]


def _other(rng: random.Random, label: str) -> str:
    return rng.choice([other for other in LABELS if other != label])


def _case(seed: int, n: int = 1500, strong: float = 0.97):
    """A cheap reader that is unsure on hard images, a second cheap reader, and
    a strong reader who was paid only for the images that looked doubtful."""
    rng = random.Random(seed)
    truth, first, second, looker = {}, {}, {}, {}
    for k in range(n):
        image_id = f"img{k:04d}"
        label = truth[image_id] = rng.choice(LABELS)
        hard = rng.random() < 0.15
        ok = rng.random() < (0.70 if hard else 0.995)
        score = rng.uniform(0.55, 0.88) if hard else rng.uniform(0.80, 0.99)
        first[image_id] = Reading(label if ok else _other(rng, label), round(score, 2))
        agrees = rng.random() < (0.9 if ok else 0.25)
        second[image_id] = Reading(first[image_id].label if agrees
                                   else _other(rng, first[image_id].label), 0.9)
        if score <= 0.9 or not agrees:
            looker[image_id] = Reading(label if rng.random() < strong else _other(rng, label))
    return truth, first, second, looker


def test_the_right_answers_teach_where_to_trust_the_first_reader() -> None:
    truth, first, second, looker = _case(1)

    policy = sl.learn(truth, first, second, {"strong": looker}, min_leaf=20, max_depth=3)

    assert policy.looker == "strong"
    actions = {row["action"] for row in policy.leaves}
    assert actions == {TRUST, LOOK}
    assert policy.training["right"] > policy.training["first_right"]
    assert sum(row["n"] for row in policy.leaves) == policy.training["n"] == len(truth)
    assert policy.training["looked"] < len(truth) / 3
    # Every question is one that stored readings answer.
    asked = set(policy.tree.questions().values())
    assert asked <= {sl.AGREEMENT, *(sl.score_question("first reader", level)
                                     for level in sl.LEVELS)}

    fresh_truth, fresh_first, fresh_second, fresh_looker = _case(2)
    requests = [sorted(fresh_truth)[k:k + 10] for k in range(0, len(fresh_truth), 10)]
    result = sl.score(policy, fresh_truth, fresh_first, fresh_second, fresh_looker,
                      requests=requests)

    assert result["right"] > result["first_right"] + 20
    assert result["p"] < 0.001
    assert result["not_read"] == 0
    assert result["looked"] < len(fresh_truth) / 3
    assert result["right_of_looked"] > result["first_right_of_looked"]


def test_a_cheaper_looker_wins_when_it_is_only_a_little_behind() -> None:
    truth, first, second, looker = _case(1)
    options = dict(min_leaf=20, max_depth=3)
    alone = sl.learn(truth, first, second, {"cheap": looker}, **options)
    sent = sorted(i for i, row in sl.decide(alone, first, second, looker).items()
                  if row["source"] == LOOK)
    wrong = [i for i in sent if looker[i].label != truth[i]]
    right = [i for i in sent if looker[i].label == truth[i] and first[i].label != truth[i]]
    dear = {**looker, **{i: Reading(truth[i]) for i in wrong[:2]}}
    worse = {**looker, **{i: Reading(first[i].label) for i in right[:40]}}

    best = sl.learn(truth, first, second, {"cheap": looker, "dear": dear}, **options)
    near = sl.learn(truth, first, second, {"cheap": looker, "dear": dear}, within=2, **options)
    far = sl.learn(truth, first, second, {"cheap": worse, "dear": dear}, within=2, **options)

    gains = best.training["gain_by_looker"]
    assert gains["dear"] - gains["cheap"] == 2
    assert (best.looker, near.looker, far.looker) == ("dear", "cheap", "dear")
    assert near.training["right"] == near.training["first_right"] + gains["cheap"]


def test_a_looker_that_reads_no_better_is_not_used() -> None:
    truth, first, second, _ = _case(3)
    rng = random.Random(4)
    weak = {i: Reading(truth[i] if rng.random() < 0.05 else _other(rng, truth[i])) for i in truth}

    policy = sl.learn(truth, first, second, {"weak": weak}, min_leaf=20)

    assert policy.looker is None
    assert policy.tree.n_leaves == 1 and policy.tree.node("r").label == TRUST
    decided = sl.decide(policy, first, second, weak)
    assert all(row["source"] == TRUST and row["label"] == first[i].label
               for i, row in decided.items())


def test_a_leaf_goes_to_a_looker_only_if_the_looker_read_it() -> None:
    truth, first, second, looker = _case(5)
    few = dict(list(looker.items())[: len(looker) // 2])

    policy = sl.learn(truth, first, second, {"half": few, "strong": looker}, min_leaf=20)

    assert policy.looker == "strong"
    for row in policy.leaves:
        counts = row["lookers"]["half"]
        assert counts["read"] <= row["n"]
    alone = sl.learn(truth, first, second, {"half": few}, min_leaf=20)
    assert alone.looker is None


def test_the_cheaper_looker_wins_a_tie_and_a_policy_survives_being_stored() -> None:
    truth, first, second, looker = _case(6)

    policy = sl.learn(truth, first, second, {"cheap": looker, "dear": dict(looker)}, min_leaf=20)
    stored = sl.Policy.from_dict(json.loads(json.dumps(policy.to_dict())))

    assert policy.looker == "cheap"
    assert stored.to_dict() == policy.to_dict()
    assert sl.decide(stored, first, second, looker) == sl.decide(policy, first, second, looker)


def test_an_image_the_looker_has_no_answer_for_keeps_the_first_answer() -> None:
    truth, first, second, looker = _case(7)
    policy = sl.learn(truth, first, second, {"strong": looker}, min_leaf=20)

    decided = sl.decide(policy, first, second, {})

    assert {row["source"] for row in decided.values()} == {TRUST, "not read"}
    assert all(row["label"] == first[i].label for i, row in decided.items())
    result = sl.score(policy, truth, first, second, None)
    assert result["right"] == result["first_right"] and result["p"] == 1.0
    assert result["not_read"] == result["looked"] > 0


def test_a_request_that_failed_for_the_looker_is_not_an_answer() -> None:
    truth, first, second, looker = _case(7)
    policy = sl.learn(truth, first, second, {"strong": looker}, min_leaf=20)
    failed = sorted(looker)[::3]
    cut = {i: Reading("abstain") if i in set(failed) else r for i, r in looker.items()}

    decided = sl.decide(policy, first, second, cut)

    # A failed request is the worker's abstain: the image has not been read, so
    # the first reader's answer stands there, as for an image with no vote.
    without = sl.decide(policy, first, second, {i: r for i, r in looker.items()
                                                if i not in set(failed)})
    assert decided == without
    assert all(decided[i]["source"] != LOOK for i in failed)
    assert not any(row["label"] == "abstain" for row in decided.values())
    # Learning does not count them against the looker either.
    same = sl.learn(truth, first, second, {"strong": without_abstain(cut)}, min_leaf=20)
    assert sl.learn(truth, first, second, {"strong": cut}, min_leaf=20).to_dict() == same.to_dict()


def without_abstain(reader: dict[str, Reading]) -> dict[str, Reading]:
    return {i: r for i, r in reader.items() if r.label != "abstain"}


def test_cross_validation_scores_every_image_once() -> None:
    truth, first, second, looker = _case(8)
    requests = [sorted(truth)[k:k + 10] for k in range(0, len(truth), 10)]

    report = sl.cross_validate(truth, first, second, {"strong": looker}, requests=requests,
                               min_leaf=20)

    assert report["n"] == len(truth)
    assert report["lookers"] == ["strong"] * 5
    assert report["right"] > report["first_right"]
    assert report["first_right"] == sum(first[i].label == truth[i] for i in truth)


def test_a_panel_takes_the_majority_and_stored_votes_become_readings() -> None:
    a = {"x": Reading("1"), "y": Reading("2"), "z": Reading("3")}
    b = {"x": Reading("1"), "y": Reading("5"), "z": Reading("4")}
    c = {"x": Reading("7"), "y": Reading("5")}

    assert sl.panel(a, b, c) == {"x": Reading("1"), "y": Reading("5")}
    assert sl.panel(a, b)["z"] == Reading("3")

    votes = [{"image_id": "x", "model_id": "m", "label": "4", "confidence": 0.8},
             {"image_id": "x", "model_id": "m", "label": "9", "confidence": 0.9},
             {"image_id": "y", "model_id": "other", "label": "1", "confidence": "high"},
             {"image_id": "z", "model_id": "m", "label": None}]
    assert sl.readings_from_votes(votes, "m") == {"x": Reading("4", 0.8)}
    assert sl.readings_from_votes(votes)["y"] == Reading("1", None)


def test_a_missing_score_or_second_reading_is_an_unknown_answer() -> None:
    first = {"x": Reading("1", None), "y": Reading("2", 0.9)}
    second = {"y": Reading("2", 0.4)}

    texts, answers = sl.stored_answers(first, second, levels=[0.8], second_levels=[0.5])

    assert len(texts) == 3
    assert set(answers[("x", sl.STORED)].values()) == {"unknown"}
    assert list(answers[("y", sl.STORED)].values()) == ["yes", "yes", "no"]


def test_a_yes_or_no_area_gets_its_two_rates() -> None:
    truth = {"a": "yes", "b": "yes", "c": "no", "d": "no", "e": "no"}
    first = {"a": Reading("yes", 0.9), "b": Reading("no", 0.6), "c": Reading("yes", 0.6),
             "d": Reading("no", 0.9), "e": Reading("no", 0.9)}
    looker = {i: Reading(label) for i, label in truth.items()}
    policy = sl.learn(truth, first, None, {"strong": looker}, levels=[0.8], min_leaf=1)

    result = sl.score(policy, truth, first, None, looker, positive="yes")

    assert policy.looker == "strong"
    assert result["first_rates"] == {"recall": 0.5, "fpr": round(1 / 3, 6),
                                     "positives": 2, "negatives": 3}
    assert result["rates"] == {"recall": 1.0, "fpr": 0.0, "positives": 2, "negatives": 3}
    assert "rates" not in sl.score(policy, truth, first, None, looker)


def test_the_tree_can_ask_which_answer_the_first_reader_gave() -> None:
    # The first reader is always right when it says no, and half wrong when it
    # says yes, whatever its score. Only the answer itself tells the two apart.
    truth, first, looker = {}, {}, {}
    for k in range(200):
        image_id = f"img-{k:03d}"
        said_yes = k % 2 == 0
        truth[image_id] = "no" if not said_yes or k % 4 == 0 else "yes"
        first[image_id] = Reading("yes" if said_yes else "no", 0.9)
        looker[image_id] = Reading(truth[image_id])

    blind = sl.learn(truth, first, None, {"strong": looker}, levels=[0.8])
    seeing = sl.learn(truth, first, None, {"strong": looker}, levels=[0.8],
                      answer_labels=("yes", "no"))

    assert blind.training["looked"] == 200
    assert seeing.training["looked"] == 100 and seeing.training["right"] == 200
    again = sl.Policy.from_dict(seeing.to_dict())
    assert again.answer_labels == ("yes", "no")
    decided = sl.decide(again, first, None, looker)
    assert {row["source"] for i, row in decided.items() if first[i].label == "no"} == {TRUST}
    assert {row["source"] for i, row in decided.items() if first[i].label == "yes"} == {LOOK}


def test_several_readings_are_summed_into_one_test() -> None:
    truth = {f"img-{k:02d}": "1" for k in range(40)}
    looker = {i: Reading("1") for i in truth}

    def reading(wrong: range) -> dict[str, Reading]:
        return {i: Reading("7", 0.6) if k in wrong else Reading("1", 0.9)
                for k, i in enumerate(sorted(truth))}

    one, two = reading(range(0, 4)), reading(range(2, 6))
    policy = sl.learn(truth, one, None, {"strong": looker}, levels=[0.8], min_leaf=2)
    requests = [sorted(truth)[k:k + 10] for k in range(0, 40, 10)]

    summed = sl.score_summed(policy, truth, [(one, None, looker), (two, None, looker)],
                             requests=requests)

    assert (summed["readings"], summed["n"]) == (2, 80)
    assert (summed["first_right"], summed["right"]) == (72, 80)
    assert (summed["better"], summed["worse"]) == (6, 0)
    alone = sl.score(policy, truth, one, None, looker, requests=requests)
    assert (alone["better"], alone["p"]) == (4, 0.5)
    assert summed["p"] == 0.5


def test_the_doubtful_images_are_picked_without_a_true_label() -> None:
    first = {f"img-{k:02d}": Reading("1", 0.9 if k >= 10 else 0.6) for k in range(40)}
    first["img-39"] = Reading("1", None)
    second = {i: Reading("7" if i in ("img-20", "img-21") else "1") for i in first}
    del second["img-22"]

    chosen = sl.doubtful(first, second, level=0.86, controls=5, seed=1)

    assert chosen["doubtful"] == [*(f"img-{k:02d}" for k in range(10)),
                                  "img-20", "img-21", "img-22", "img-39"]
    assert len(chosen["controls"]) == 5 and not set(chosen["controls"]) & set(chosen["doubtful"])
    assert chosen == sl.doubtful(first, second, level=0.86, controls=5, seed=1)
    assert chosen["controls"] != sl.doubtful(first, second, controls=5, seed=2)["controls"]
    assert len(sl.doubtful(first, None, controls=100)["controls"]) == 29


def test_several_cheap_readers_count_as_one_that_answers_only_where_they_agree() -> None:
    first = {f"img-{k}": Reading("3", 0.95) for k in range(4)}
    one = {"img-0": Reading("3", 0.9), "img-1": Reading("3", 0.9), "img-2": Reading("8", 0.9),
           "img-3": Reading("3", None)}
    two = {"img-0": Reading("3", 0.7), "img-1": Reading("5", 0.8), "img-2": Reading("8", 0.6),
           "img-3": Reading("3", 0.9), "img-9": Reading("1", 0.9)}

    both = sl.agreed(one, two)

    assert both == {"img-0": Reading("3", 0.7), "img-1": Reading(sl.DIFFER, 0.8),
                    "img-2": Reading("8", 0.6), "img-3": Reading("3", None)}
    # Only an image on which every reader gives the first reader's answer agrees with it.
    _, answers = sl.stored_answers(first, both, levels=(0.5,), second_levels=(0.75,))
    agrees = {i: row[sl.question_id(sl.AGREEMENT)] for (i, _), row in answers.items()}
    assert agrees == {"img-0": "yes", "img-1": "no", "img-2": "no", "img-3": "yes"}
    scored = {i: row[sl.question_id(sl.score_question("second reader", 0.75))]
              for (i, _), row in answers.items()}
    assert scored == {"img-0": "no", "img-1": "yes", "img-2": "no", "img-3": "unknown"}
    assert sl.doubtful(first, both, controls=0)["doubtful"] == ["img-1", "img-2"]
