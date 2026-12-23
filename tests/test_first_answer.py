"""A tree question that the judge's first answer has settled: how sure it was."""
import pytest

from pipeline.tree import first_answer
from pipeline.tree.answers import Answer
from pipeline.tree.model import NO, UNKNOWN, YES, question_id

SIXTY, SEVENTY, EIGHTY, NINETY = map(question_id, first_answer.QUESTIONS)


def _first(answer, probability):
    return Answer(image_id="a", image_key="sha-a", question_id="q_root", model_id="m1", answer=answer,
                  probability=probability, cost_usd=.01, recorded_at="2026-12-23T00:00:00Z", n_images_in_call=1)


@pytest.mark.parametrize("answer, probability, says", [
    (YES, .85, YES), (YES, .75, NO),
    (NO, .15, YES), (NO, .25, NO),      # the chance of yes, so the judge was 85 and 75% sure of no
    (NO, 1 - .8, YES), (YES, .8, YES),  # exactly 80%
    ("7", .92, YES), ("7", .41, NO),    # a digit comes with its own chance
    (YES, None, UNKNOWN), (UNKNOWN, .9, UNKNOWN),
])
def test_the_judge_was_as_sure_as_its_first_answer_says(answer, probability, says):
    row = first_answer.answer(_first(answer, probability), EIGHTY)
    assert row.answer == says and row.question_id == EIGHTY
    # Nobody was asked, so it costs nothing and stays in the request of the first answer.
    assert (row.cost_usd, row.phase, row.source, row.n_images_in_call) == (0.0, "root", "first answer", 1)


def test_each_question_has_its_own_number():
    said = [first_answer.answer(_first(NO, .25), qid).answer for qid in (SIXTY, SEVENTY, EIGHTY, NINETY)]
    assert said == [YES, YES, NO, NO]
    assert first_answer.is_settled(EIGHTY) and not first_answer.is_settled(question_id("Is there a hand?"))
