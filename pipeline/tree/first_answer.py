"""A question of the tree that the judge's first answer has settled already: how sure it was.

Trees on tables split on numbers. A tree of questions to a judge has one number that costs no new
call, the confidence of its first answer. A judge may see enough and still draw the line between two
labels in the wrong place. Its mistakes are then the answers it is least sure of, and this question
finds them. The graph says the same in a rule (``pipeline.experiment.rule_pool.by_count``).
"""
from __future__ import annotations

import re

from pipeline.experiment.rule_pool import SURE
from pipeline.tree.answers import Answer
from pipeline.tree.model import NO, UNKNOWN, YES, question_id

_TEXT = "Was the judge at least {}% sure of its first answer?"
QUESTIONS = tuple(_TEXT.format(sure) for sure in SURE)
_BY_ID = {question_id(text): sure for text, sure in zip(QUESTIONS, SURE)}


def is_settled(qid: str) -> bool:
    """Whether the first answer settles this question, so that nobody has to be asked."""
    return qid in _BY_ID


def answer(first: Answer, qid: str) -> Answer:
    """What ``first``, the judge's answer to the starting question, says about its own confidence.

    ``probability`` is the one of yes, or of the digit that the judge chose. An answer without
    a confidence stays unknown.
    """
    chosen = first.probability
    if chosen is not None and first.answer == NO:
        chosen = 1 - chosen
    says = UNKNOWN if chosen is None or first.answer == UNKNOWN else YES if round(100 * chosen) >= _BY_ID[qid] else NO
    return Answer(image_id=first.image_id, image_key=first.image_key, question_id=qid, model_id=first.model_id,
                  answer=says, source="first answer", phase="root", cost_usd=0.0, recorded_at=first.recorded_at,
                  n_images_in_call=first.n_images_in_call)
