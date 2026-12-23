"""Questions of the tree that recorded answers have settled already: how sure a judge was.

Trees on tables split on numbers. A tree of questions to a judge has one number that costs no new
call, the confidence of its first answer. A judge may see enough and still draw the line between two
labels in the wrong place. Its mistakes are then the answers it is least sure of, and this question
finds them. The graph says the same in a rule (``pipeline.experiment.rule_pool.by_count``).

A second reader gives more such numbers. It is another judge that has answered the starting question
for the same images. A yes/no tree may then ask how sure that one is, and needs its answer only where
such a question stands on the path. A paper of March 2026 grows trees for AI images over the scores of
several detectors in the same way (arXiv 2603.28508).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import re

from pipeline.experiment.rule_pool import SURE
from pipeline.scoring.tasks import ScoringTask
from pipeline.tree.answers import Answer
from pipeline.tree.model import NO, UNKNOWN, YES, question_id

_OWN = "Was the judge at least {}% sure of its first answer?"
_SECOND = "Is {} at least {}% sure that the image is {}?"
QUESTIONS = tuple(_OWN.format(sure) for sure in SURE)
_ABOUT_SECOND = re.compile("^{}$".format(_SECOND.replace("?", r"\?").format(".+", r"\d+", ".+")))
_EFFORT = re.compile(r"-(none|minimal|low|medium|high|xhigh|max)$")


def is_about_a_second_reader(question: str) -> bool:
    """Whether only the recorded answers of another judge can settle this question."""
    return bool(_ABOUT_SECOND.match(question))


def spoken_name(model_id: str) -> str:
    """``anthropic/claude-opus-5-6-low`` as people say it, Claude Opus 5.6."""
    words = re.sub(r"(?<=\d)-(?=\d)", ".", _EFFORT.sub("", model_id.split("/")[-1])).split("-")
    return " ".join(word.upper() if word == "gpt" else word.capitalize() for word in words)


@dataclass(frozen=True)
class SecondReader:
    """Another judge's answers to the starting question.

    ``answers`` holds yes or no, the probability of yes and the reason for each image, as
    :func:`pipeline.tree.judge_votes.root_answers` returns them.
    """

    model_id: str
    task: ScoringTask
    answers: Mapping[str, tuple[str, float | None, str | None]] = field(repr=False)

    def __post_init__(self) -> None:
        if self.task.positive_class is None:
            raise ValueError("a second reader is for yes/no tasks")

    @property
    def questions(self) -> dict[str, tuple[str, int]]:
        """Each question about how sure it is, with the label and the number. The first is what it says."""
        positive = self.task.positive_class
        return {_SECOND.format(spoken_name(self.model_id), sure, label): (label, sure)
                for label in sorted(self.task.classes, key=lambda label: label != positive)
                for sure in ((50, *SURE) if label == positive else SURE)}

    def says(self, image_id: str, label: str, sure: int) -> str:
        """Unknown without an answer, or without a confidence."""
        p_yes = self.answers.get(image_id, (UNKNOWN, None, None))[1]
        if p_yes is None:
            return UNKNOWN
        return YES if round(100 * (p_yes if label == self.task.positive_class else 1 - p_yes)) >= sure else NO


class Settled:
    """The questions of one run that nobody has to be asked."""

    def __init__(self, second: SecondReader | None = None) -> None:
        self.second = second
        self._own = {question_id(text): sure for text, sure in zip(QUESTIONS, SURE)}
        about_second = second.questions if second else {}
        self._about_second = {question_id(text): said for text, said in about_second.items()}
        self.questions_about_second = tuple(about_second)

    def __contains__(self, qid: str) -> bool:
        return qid in self._own or qid in self._about_second

    def answer(self, first: Answer, qid: str) -> Answer:
        """What the recorded answers say. ``first`` is the judge's own answer to the starting question.

        Its ``probability`` is the one of yes, or of the digit that the judge chose. An answer without
        a confidence stays unknown.
        """
        if qid in self._about_second:
            says = self.second.says(first.image_id, *self._about_second[qid])
            source = "second reader"
        else:
            chosen = first.probability
            if chosen is not None and first.answer == NO:
                chosen = 1 - chosen
            says = (UNKNOWN if chosen is None or first.answer == UNKNOWN
                    else YES if round(100 * chosen) >= self._own[qid] else NO)
            source = "first answer"
        return Answer(image_id=first.image_id, image_key=first.image_key, question_id=qid, model_id=first.model_id,
                      answer=says, source=source, phase="root", cost_usd=0.0, recorded_at=first.recorded_at,
                      n_images_in_call=first.n_images_in_call)


# How sure the judge itself was. Every tree knows these questions.
OWN = Settled()
