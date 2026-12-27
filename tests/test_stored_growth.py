"""The growth loop's checks on a graph that was written by hand, one step after the other. No paid calls.

On 26 December 2026 Luna in the Decisions API read four versions of such a graph on the same practice images
(``HANDOFF.md``, "A graph of example pictures against a simpler choice"). The first two show example pictures,
the third adds a written rule and the fourth an exception to it. Only the counts are here: how many answers each
step set right, and how many it broke. Which images shared a request is not on record, so each one is evidence by
itself here. In a run whose requests hold several images a request counts once, which is stricter.
"""
import pytest

from pipeline import experiment as exp
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS

DIGITS = MNIST_MULTICLASS.classes
OF_EACH = 130
# Mistakes by digit, from 0 to 9.
WRONG = {"plain": (12, 1, 3, 10, 0, 12, 6, 14, 27, 16), "Confidence": (8, 1, 3, 4, 0, 7, 5, 8, 16, 8),
         "V1": (8, 1, 11, 5, 1, 7, 6, 9, 13, 5), "V2": (7, 1, 11, 4, 0, 8, 0, 8, 12, 6),
         "V3": (7, 1, 13, 3, 2, 6, 0, 9, 11, 6), "V4": (20, 1, 25, 5, 3, 9, 0, 11, 14, 4)}
# What the second version set right of the first one's mistakes, and what it broke.
STEPS = {("plain", "V1"): ((5, 0, 1, 6, 0, 5, 0, 7, 14, 11), (1, 0, 9, 1, 1, 0, 0, 2, 0, 0)),
         ("Confidence", "V1"): ((5, 0, 1, 0, 0, 0, 0, 1, 3, 3), (5, 0, 9, 1, 1, 0, 1, 2, 0, 0)),
         ("V1", "V2"): ((3, 0, 2, 1, 1, 0, 6, 2, 2, 0), (2, 0, 2, 0, 0, 1, 0, 1, 1, 1)),
         ("V2", "V3"): ((3, 0, 2, 1, 0, 2, 0, 2, 2, 0), (3, 0, 4, 0, 2, 0, 0, 3, 1, 0)),
         ("V3", "V4"): ((0, 0, 1, 1, 0, 0, 0, 1, 2, 2), (13, 0, 13, 3, 1, 3, 0, 3, 5, 0))}


def _votes(answers):
    return [dict(image_id=i, model_id="reader", label=label) for i, label in answers.items()]


def _change(task, of_each, wrong, fixed, broken):
    """A comparison of two versions on ``of_each`` images of every label, with exactly these changes."""
    truth, before, after = {}, {}, {}
    for n, label in enumerate(task.classes):
        other = task.classes[(n + 1) % len(task.classes)]
        for i in range(of_each):
            name, was_wrong = f"{label}-{i}", i < wrong[n]
            is_wrong = i >= fixed[n] if was_wrong else i < wrong[n] + broken[n]
            truth[name], before[name], after[name] = label, other if was_wrong else label, other if is_wrong else label
    return exp.gate_comparison(_votes(before), _votes(after), truth, task=task, basis="all")


def _gate(comparison):
    """The check on validation images, with the limits of a growth run."""
    return exp.recall_fpr_rule(comparison, recall_tol=.03, fpr_tol=.03, min_items=1, flip_alpha=.1)


@pytest.mark.parametrize("before, after", STEPS)
def test_the_counts_of_every_step_add_up(before, after):
    fixed, broken = STEPS[before, after]
    assert [w - f + b for w, f, b in zip(WRONG[before], fixed, broken, strict=True)] == list(WRONG[after])


@pytest.mark.parametrize("before, after, kept", [
    ("plain", "V1", True),          # Example pictures help a lot ...
    ("Confidence", "V1", False),    # ... but the graph's are no better than its surest mistakes.
    ("V1", "V2", True),
    ("V2", "V3", False),            # The written rule adds nothing,
    ("V3", "V4", False)])           # and its exception breaks 41 answers to set 7 right.
def test_the_loop_keeps_only_the_steps_that_helped(before, after, kept):
    fixed, broken = STEPS[before, after]
    comparison = _change(MNIST_MULTICLASS, OF_EACH, WRONG[before], fixed, broken)
    flips = comparison["flips"]
    assert (flips["good"], flips["bad"]) == (sum(fixed), sum(broken))
    assert _gate(comparison)["pass"] is kept
    # The check on training images before it decides the same way.
    assert exp.screen_draft_rule(comparison, chance_level=.1)["pass"] is kept


def test_the_harmful_exception_is_found_by_its_changed_answers_and_not_by_the_limit_on_recall():
    rule = _gate(_change(MNIST_MULTICLASS, OF_EACH, WRONG["V3"], *STEPS["V3", "V4"]))
    # 34 more mistakes in 1,300 digits are 2.6 points of recall. A limit of 3 points alone would let them through.
    assert rule["recall_after"] - rule["recall_before"] == pytest.approx(-34 / 1300, abs=1e-5)
    assert rule["recall_ok"] and not rule["pass"]


# Photos: 300 made by AI and 300 real ones. (AI photos caught, false alarms) of each version, then how many answers
# it set right and broke against the simple question. How these split between AI and real photos was not kept.
PLAIN = (217, 48)
PHOTOS = {"V1": ((223, 88), 42, 76), "V2": ((246, 110), 54, 87), "V3": ((221, 116), 40, 104), "V4": ((241, 121), 48, 97)}


@pytest.mark.parametrize("version", PHOTOS)
def test_no_version_for_photos_gets_past_the_limit_on_false_alarms(version):
    (caught, alarms), fixed, broken = PHOTOS[version]
    more_caught, more_alarms = caught - PLAIN[0], alarms - PLAIN[1]
    assert fixed - broken == more_caught - more_alarms
    # Whether it lost no AI photo or as many as possible, the answer is the same.
    for lost in (0, broken - more_alarms):
        by_label = {"gen_ai": (300 - PLAIN[0], lost + more_caught, lost),
                    "not_gen_ai": (PLAIN[1], broken - lost - more_alarms, broken - lost)}
        rule = _gate(_change(GENAI_BINARY, 300, *zip(*(by_label[label] for label in GENAI_BINARY.classes))))
        assert [rule["recall_after"], rule["fpr_after"]] == pytest.approx([caught / 300, alarms / 300], abs=1e-5)
        assert rule["fpr_after"] - rule["fpr_before"] > .13 and not rule["pass"]
