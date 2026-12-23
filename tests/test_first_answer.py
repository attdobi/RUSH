"""Tree questions that recorded answers have settled: how sure a judge was."""
import pytest

from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS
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
    row = first_answer.OWN.answer(_first(answer, probability), EIGHTY)
    assert row.answer == says and row.question_id == EIGHTY
    # Nobody was asked, so it costs nothing and stays in the request of the first answer.
    assert (row.cost_usd, row.phase, row.source, row.n_images_in_call) == (0.0, "root", "first answer", 1)


def test_each_question_has_its_own_number():
    said = [first_answer.OWN.answer(_first(NO, .25), qid).answer for qid in (SIXTY, SEVENTY, EIGHTY, NINETY)]
    assert said == [YES, YES, NO, NO]
    assert EIGHTY in first_answer.OWN and question_id("Is there a hand?") not in first_answer.OWN


OPUS = "anthropic/claude-opus-5-6-low"


def test_a_second_reader_is_asked_how_sure_it_is_of_each_label():
    second = first_answer.SecondReader(OPUS, GENAI_BINARY, {
        "a": (YES, .55, "a cue"), "b": (NO, .35, None), "c": (YES, None, None)})
    assert list(second.questions) == [
        *(f"Is Claude Opus 5.6 at least {sure}% sure that the image is gen_ai?" for sure in (50, 60, 70, 80, 90)),
        *(f"Is Claude Opus 5.6 at least {sure}% sure that the image is not_gen_ai?" for sure in (60, 70, 80, 90))]
    # Without an answer, or without a confidence, nothing is known.
    assert [[second.says(i, *asked) for i in "abcd"] for asked in (("gen_ai", 50), ("not_gen_ai", 60))] == [
        [YES, NO, UNKNOWN, UNKNOWN], [NO, YES, UNKNOWN, UNKNOWN]]
    with pytest.raises(ValueError, match="yes/no tasks"):
        first_answer.SecondReader(OPUS, MNIST_MULTICLASS, {})


def test_each_judge_settles_the_questions_about_itself():
    second = first_answer.SecondReader(OPUS, GENAI_BINARY, {"a": (NO, .1, None)})
    settled, (fifty, *_) = first_answer.Settled(second), map(question_id, second.questions)
    rows = [settled.answer(_first(YES, .95), qid) for qid in (NINETY, fifty)]
    assert [(r.answer, r.source, r.cost_usd, r.phase) for r in rows] == [
        (YES, "first answer", 0.0, "root"), (NO, "second reader", 0.0, "root")]
    # The row belongs to the judge that walks the tree, whoever settled it.
    assert {r.model_id for r in rows} == {"m1"} and fifty not in first_answer.OWN
    assert settled.questions_about_second == tuple(second.questions)


@pytest.mark.parametrize("model_id, name", [
    (OPUS, "Claude Opus 5.6"), ("openai/gpt-6-luna-low", "GPT 6 Luna"),
    ("google/gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite"), ("anthropic/claude-haiku-5-5-low", "Claude Haiku 5.5")])
def test_a_reader_goes_by_the_name_people_use(model_id, name):
    assert first_answer.spoken_name(model_id) == name
    assert first_answer.is_about_a_second_reader(f"Is {name} at least 50% sure that the image is gen_ai?")
    assert not first_answer.is_about_a_second_reader(first_answer.QUESTIONS[0])
