"""A better model decides only where the first reader is unsure. No model is called."""
from __future__ import annotations

import pytest

from pipeline.scoring.tasks import task_for_area
from scripts import ask_where_unsure as unsure

TASK = task_for_area("Generative_AI")
AI, REAL = "gen_ai", "not_gen_ai"
# The first reader is right where it is sure. In between it takes three of four AI images for real ones.
SCORES = {"a": 0.02, "b": 0.1, "c": 0.2, "d": 0.3, "e": 0.3, "f": 0.4, "g": 0.9, "h": 0.98}
TRUTH = {"a": REAL, "b": REAL, "c": AI, "d": AI, "e": REAL, "f": AI, "g": AI, "h": AI}
SECOND = {**TRUTH, "a": AI, "h": REAL}      # Wrong on two images that the first one gets right.


def test_the_limits_have_the_most_right_answers_for_what_they_ask():
    found = unsure.learn_limits([SCORES], SECOND, TRUTH, TASK, 0.5)
    assert found == {"limits": (0.15, 0.35), "right": 8, "asked": 3 / 8, "learned_on": 8}
    # With one image in eight nothing is as good as moving the line, and that asks nobody.
    assert unsure.learn_limits([SCORES], SECOND, TRUTH, TASK, 0.125) == {
        "limits": (0.15, 0.15), "right": 7, "asked": 0, "learned_on": 8}
    # Two readings count together, and the shares are the same.
    assert unsure.learn_limits([SCORES, SCORES], SECOND, TRUTH, TASK, 0.5) == found


def test_the_second_model_decides_only_in_between():
    assert unsure.decide(SCORES, SECOND, (0.15, 0.35), TASK) == TRUTH
    assert unsure.decide(SCORES, SECOND, (0.0, 1.0), TASK) == SECOND
    # An image in between that the second model left out stays unanswered.
    assert "d" not in unsure.decide(SCORES, {"c": AI}, (0.15, 0.35), TASK)


def test_the_pair_is_held_against_the_second_model_and_named_policies():
    first, second = "anthropic/claude-sonnet-5-6-low", "anthropic/claude-opus-5-6-low"

    def votes(model, scores):
        return [{"image_id": i, "labeler_id": model, "label": AI if s > 0.5 else REAL, "confidence": max(s, 1 - s)}
                for i, s in scores.items()]

    reading = {"primary_reader": first, "runs": [
        {"policy": "simple question", "readers": [second], "ids": ["r1"]},
        {"policy": "simple question", "readers": [first], "ids": ["r2"]},
        {"policy": "simple question, second reading", "readers": [first], "ids": ["r3"]},
        {"policy": "graph", "readers": [first], "ids": ["r4"]}]}
    held = {"r1": votes(second, {i: 0.9 if label == AI else 0.1 for i, label in SECOND.items()}),
            "r2": votes(first, SCORES), "r3": votes(first, SCORES), "r4": votes(first, dict.fromkeys(TRUTH, 0.9))}
    found = unsure.evaluate(reading, TRUTH, (0.15, 0.35), TASK, policy="simple question", second_model=second,
                            votes=held, others={"tree": [TRUTH]}, against=["tree"])
    assert found["asked"] == 3 / 8
    assert [found["results"][name]["right"] for name in (unsure.UNSURE, unsure.ALONE, "tree")] == [8, 6, 8]
    assert set(found["against"]) == {unsure.ALONE, "tree"}
    # With the graph's rules the first reader is sure of everything, so nobody is asked.
    assert unsure.evaluate(reading, TRUTH, (0.15, 0.35), TASK, policy="graph", second_model=second,
                           votes=held, others={})["asked"] == 0


def test_limits_are_given_or_learned(tmp_path):
    with pytest.raises(SystemExit):
        unsure.main(["--plan", str(tmp_path / "plan.json")])
    with pytest.raises(SystemExit):
        unsure.main(["--plan", str(tmp_path / "plan.json"), "--limits", "0.1", "0.4", "--first", "x", "--second", "y"])
