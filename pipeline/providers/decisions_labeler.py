"""A Decisions model as the judge that a knowledge graph grows with.

Such a model gives a probability for every label and no reason. The label is its answer, and the
confidence is the probability of that label. It also answers the yes/no questions of a tree, one image per
question, behind the labeled pictures that go along with the image.

A run asks in one of two forms and keeps to it, because the answers can differ between them.
Changing it on the way would look like the work of a rule.

* One image per request, for every service. First the example pictures of the rules, then the image, then
  the question with the rules. Without example pictures that is the request that
  ``scripts/run_zero_shot_baseline.py --policy-dir`` sends.
* Several images per request, for OpenAI's service. The rules and the example pictures stand once in front, and
  each image has a question of its own. The part in front is kept from one request to the next. The guide says
  that independent questions go into one request. It does not say that the images there leave each other's
  answers alone, so chance is counted by the request, as with every other judge.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import time
from typing import Any

from pipeline.labeling.image_prep import PreparedImage, prepare_example, prepare_image_for_labeling
from pipeline.providers import kg_label
from pipeline.providers.base import (
    ClientConfig, LabelClient, LabelRequest, LabelResponse, abstain_response, provider_error_text,
)
from pipeline.providers.batch_results import image_alias, share, validate_group
from pipeline.providers.decisions import (
    INPUT_TEXT, NO, YES, DecisionQuestion, DecisionResult, DecisionsClient, Part, safety_code, takes_several_images,
    zero_shot_question,
)
from pipeline.providers.ontology import QUESTION_AREA
from pipeline.providers.retries import wait_for_credit
from pipeline.scoring.tasks import ScoringTask, task_for_area

BEFORE_EXAMPLES = "Examples that people have labeled:"
AFTER_EXAMPLES = "Now the image to classify:"


def _picture(image: PreparedImage) -> tuple[bytes, str]:
    return image.bytes_, image.mime_type


def _examples(first: LabelRequest, task: ScoringTask | None) -> list[Part]:
    """The labeled pictures of a policy, each under its correct answer in the words of the question.

    Without a task it is a tree's question, and the pictures have the labels of the area.
    """
    if not first.examples:
        return []
    parts: list[Part] = [BEFORE_EXAMPLES]
    for label, path in first.examples:
        if task is None or task.positive_class is None:
            caption = kg_label.example_caption(label, first.area)
        else:
            caption = kg_label.example_caption(YES if label == task.positive_class else NO, "Tree_Question")
        parts += [caption, _picture(prepare_example(path, max_size=first.max_image_size,
                                                    jpeg_quality=first.jpeg_quality))]
    return [*parts, AFTER_EXAMPLES]


class DecisionsLabeler(LabelClient):
    """Labels images with ``decisions/...`` under the brief judge prompts."""

    provider_id = "decisions"

    def __init__(self, model_id: str, *, client: Any | None = None) -> None:
        self.api = DecisionsClient(model_id, client=client)
        super().__init__(config=ClientConfig(model_name=self.api.spec["model"]))

    def label(self, request: LabelRequest) -> LabelResponse:
        return self.batch_label([request])[0]

    def batch_label(self, requests: list[LabelRequest]) -> list[LabelResponse]:
        if not requests:
            return []
        first = requests[0]
        # An image that stands in front of the question is alone in its request.
        alone = first.pictures_first or not takes_several_images(self.api.api)
        if alone and len(requests) > 1:
            return [self.label(request) for request in requests]
        validate_group(requests)
        if first.prompt_version not in (kg_label.BRIEF, kg_label.LABEL_ONLY):
            raise ValueError(f"{first.model_id} answers the brief judge prompts, not {first.prompt_version}")
        if first.area == QUESTION_AREA:     # It stands in the place of the policy.
            task, rules = None, []
            question = DecisionQuestion("answer", "yes_no", kg_label.question_for_each(first.policy_markdown, 1))
        else:
            task, rules = task_for_area(first.area), kg_label.learned_rules(first.policy_markdown, first.area)
            question = zero_shot_question(task.classes, task.positive_class)
        images = [prepare_image_for_labeling(r.image_path, max_size=r.max_image_size, jpeg_quality=r.jpeg_quality)
                  for r in requests]
        examples = _examples(first, task)
        text = kg_label.task_with_rules(question.instructions, rules)
        # Requests under the same policy begin alike. OpenAI keeps that part for all that come with this key.
        key = "rush:" + hashlib.sha256(f"{first.area}\n{first.policy_markdown}".encode()).hexdigest()[:32]
        if alone:
            questions = [replace(question, instructions=text)]
            payload = self.api.build_request([INPUT_TEXT, *examples], questions, image=_picture(images[0]),
                                             cache_key=key if examples else None)
        else:
            text, rules_text = kg_label.around_photos(text, first.area)
            questions = [replace(question, name=image_alias(n), instructions=text) for n in range(1, len(images) + 1)]
            shared = [INPUT_TEXT, *([rules_text] if rules_text else []), *examples]
            payload = self.api.build_request(shared, questions, own=[_picture(image) for image in images],
                                             cache_key=key if len(shared) > 1 else None)
        attempts, start = {"n": 0}, time.monotonic()
        try:
            results = wait_for_credit(lambda: self.api.ask_all(payload, questions, attempts), label="decisions")
        except Exception as exc:  # noqa: BLE001 - every image then counts as unanswered
            blocked = safety_code(exc)
            raw = {"batch_parse_failure": "blocked", "block_reason": blocked.upper()} if blocked else {}
            return [abstain_response(
                image_id=request.image_id, model_id=request.model_id, prepared=image,
                error="parse_failed" if blocked else provider_error_text(exc),
                latency_ms=int((time.monotonic() - start) * 1000), attempts=max(1, attempts["n"]),
                raw_payload={**raw, "request_image_count": len(requests)}) for request, image in zip(requests, images)]
        return [self._response(request, image, result, task, n, len(requests))
                for n, (request, image, result) in enumerate(zip(requests, images, results, strict=True))]

    @staticmethod
    def _response(request: LabelRequest, image: PreparedImage, result: DecisionResult, task: ScoringTask | None,
                  n: int, size: int) -> LabelResponse:
        """The answer to one question. The request's tokens and cost are shared among its images."""
        usage = dict(
            input_tokens=share(result.input_tokens, n, size), output_tokens=None,
            cached_input_tokens=share(result.cached_tokens, n, size),
            cache_creation_input_tokens=share(result.cache_write_tokens, n, size),
            request_input_tokens=result.input_tokens,
            cost_usd=None if result.cost_usd is None else result.cost_usd / size)
        raw = {"request_image_count": size}
        if result.error or result.top is None:
            return abstain_response(
                image_id=request.image_id, model_id=request.model_id, error="parse_failed",
                latency_ms=result.latency_ms, attempts=result.attempts, prepared=image,
                raw_payload={**raw, "batch_parse_failure": result.error}, usage=usage)
        names = {}
        if task is not None and task.positive_class is not None:
            (negative,) = (c for c in task.classes if c != task.positive_class)
            names = {YES: task.positive_class, NO: negative}
        probabilities = {names.get(answer, answer): p for answer, p in result.probabilities.items()}
        label = names.get(result.top, result.top)
        return LabelResponse(
            image_id=request.image_id, model_id=request.model_id, label=label, l2_label="", justification="",
            confidence=probabilities[label], probabilities=probabilities, difficulty=None, is_boundary=None,
            raw_provider_payload=raw, error=None, latency_ms=result.latency_ms, attempts=result.attempts,
            prepared_image_sha256=image.sha256, prepared_image_width=image.width, prepared_image_height=image.height,
            prepared_image_mime_type=image.mime_type, prepared_image_byte_size=image.byte_size, **usage)


__all__ = ["DecisionsLabeler"]
