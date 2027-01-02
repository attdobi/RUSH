"""Routers and the answer log for decision-tree policies.

A *router* answers a question about one image. The digit root asks one
choice question through the same interface as the direct baseline. Other
nodes ask yes/no questions. The tree (:mod:`pipeline.tree.model`) then
turns the answers into a label in code.

Four router backends share one contract (:class:`Router`):

* :class:`RegistryRouter` — any vision model in ``MODEL_REGISTRY`` (OpenAI,
  Anthropic, Gemini, local). It reuses the labeling client's own request
  builder, token caps, reasoning settings and image prep, and swaps only the
  prompt, so a router call and a knowledge-graph judge call differ in the
  policy text and nothing else. That is what makes the cost comparison fair.
* :class:`DecisionsRouter` — OpenAI's Decisions API (``POST /v1/decisions``,
  ``predicate`` questions, model ``gpt-6-luna``). The December runs used
  this router on both GenAI and MNIST.
* :class:`GeminiDecisionsRouter` — Google's Decisions API (``POST
  /v1beta/decisions``, ``noul`` yes/no questions, model ``gemini-decision-2``,
  added 2026-12-21). Same idea as OpenAI's: a probability of "yes" per
  question, no written output, input-only billing. Posted with httpx because
  the installed google-genai SDK (1.x) has no ``decisions`` resource.
* :class:`FakeRouter` — offline and deterministic, for dry runs and tests.

On a provider failure the router returns ``unknown`` answers with ``error``
set. A Decisions reply may also fail on individual questions. In that case
``question_errors`` records why each affected answer is unknown, even when
other answers in the same call are usable.

:class:`AnswerStore` is the append-only answer log and the cache. Its key is
``(image key, question id, model id)`` where the image key is the manifest's
sha256 (falling back to the sample id) and the question id is a hash of the
question text. Growing the tree therefore re-asks nothing it already knows,
and a frozen tree can be replayed from the log at zero cost.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Protocol, Sequence

from pipeline.providers.batch_results import NO_USABLE_ANSWER
from pipeline.providers.decisions import (
    DecisionQuestion, DecisionsClient, _distribution, is_decision_model, zero_shot_question,
)
from pipeline.providers.registry import on_our_own_card
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS
from pipeline.tree.model import NO, UNKNOWN, YES, normalize_answer

_DIGIT = zero_shot_question(MNIST_MULTICLASS.classes, None)
_PHOTO = zero_shot_question(GENAI_BINARY.classes, GENAI_BINARY.positive_class)

DECISIONS_PREFIX = "decisions/"
# https://developers.openai.com/api/docs/guides/decisions and
# https://developers.openai.com/api/docs/pricing (December 2026).
# Standard short-context Luna rates per 1M input tokens are $0.10 uncached,
# $0.01 cached and $0.125 for a 30-minute write. Both cache counts are
# included in usage.input_tokens. Decisions output is free.
DECISIONS_MODELS: dict[str, dict[str, Any]] = {
    "decisions/gpt-6-luna": {
        "provider": "openai",
        "provider_model_name": "gpt-6-luna",
        "input_per_mtok": 0.10,
        "cached_input_multiplier": 0.10,
        "cache_write_multiplier": 1.25,
        "max_questions": 400,
        # answers[].probability is read as P(yes): at or above the threshold
        # routes "yes".
        "probability": "P(yes)",
    },
    # https://aistudio.google.com/docs/decisions-api and the model page
    # (checked 2026-12-21): gemini-decision-2 takes text, images, audio,
    # video and PDF; 1 to 1,000 questions per request; each ``noul`` answer
    # is a calibrated probability of yes over the full 0 to 1 range plus a
    # separate ``confidence``; zero output tokens; paid tier $0.10 per 1M
    # input tokens. No context caching and no Batch API, so the image is
    # billed in full on every call.
    "decisions/gemini-decision-2": {
        "provider": "gemini",
        "provider_model_name": "gemini-decision-2",
        "input_per_mtok": 0.10,
        "cached_input_multiplier": 1.0,  # the API has no caching
        "cache_write_multiplier": 1.0,
        "max_questions": 1000,
        # answers[key].noul is P(yes), the same meaning as the OpenAI entry;
        # answers[key].confidence (the model's own certainty) is not stored.
        "probability": "P(yes)",
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/decisions",
        # Image "resolution" (low / medium / high / ultra_high). None sends no
        # field, so the API's default applies; usage records the tokens billed.
        "image_resolution": None,
    },
}
# A predicate's probability at or above this routes "yes".
DECISIONS_YES_THRESHOLD = 0.5


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Value types


@dataclass(frozen=True)
class Question:
    question_id: str
    text: str
    options: tuple[str, ...] = ()


def _digit_only(questions: Sequence[Question]) -> bool:
    """The baseline must be the only question in its request."""
    if not any(q.options for q in questions):
        return False
    if len(questions) != 1:
        raise ValueError("Ask the digit choice alone")
    q = questions[0]
    if q.options != _DIGIT.options or q.text != _DIGIT.instructions:
        raise ValueError("Expected the direct digit question with options 0 to 9")
    return True


def _direct_question(questions: Sequence[Question]) -> DecisionQuestion | None:
    """The simple question of an area, asked alone. A Decisions model gets the baseline's request.

    Until 23 December 2026 the photos' question had the opening sentence of the tree's own
    questions. With it Luna got 816 of 1,000 photos right, with the baseline's 856.
    """
    if _digit_only(questions):
        return _DIGIT
    return _PHOTO if [q.text for q in questions] == [_PHOTO.instructions] else None


def _named(questions: Sequence[Question]) -> dict[str, str]:
    """The name of each question in a Decisions request, with its id in the tree."""
    if direct := _direct_question(questions):
        return {direct.name: questions[0].question_id}
    return {q.question_id: q.question_id for q in questions}


@dataclass(frozen=True)
class ImageRef:
    """One item to route. ``key`` is the cache identity (sha256 when known)."""

    image_id: str
    path: Path | None = None
    sha256: str = ""
    max_image_size: tuple[int, int] = (1024, 1024)

    @property
    def key(self) -> str:
        return self.sha256 or self.image_id


@dataclass(frozen=True)
class ImageGroup:
    """Images that share one request, and are sent in the order ``sent``.

    ``fillers`` are the ones that complete the request. Their answers are not kept.
    ``label_only`` leaves out the score and the reason. ``pictures_first`` puts the question
    after the images. ``pictures`` are labeled training images that go along, each with its label.
    """

    images: tuple[ImageRef, ...]
    fillers: tuple[ImageRef, ...] = ()
    order: tuple[ImageRef, ...] = ()
    label_only: bool = False
    pictures_first: bool = False
    pictures: tuple[tuple[str, Path], ...] = ()

    @property
    def sent(self) -> tuple[ImageRef, ...]:
        return self.order or (*self.images, *self.fillers)

    @property
    def key(self) -> str:
        return "|".join(image.key for image in self.sent)

    def for_the_unread(self, errors: Mapping[str, str]) -> ImageGroup | None:
        """The same request for the images whose answer could not be read. The other answers stand."""
        unread = tuple(i for i in self.images if errors.get(i.image_id) in NO_USABLE_ANSWER)
        return replace(self, images=unread, order=self.sent, fillers=tuple(
            i for i in self.sent if i not in unread)) if unread else None


@dataclass
class Answer:
    """One logged answer row (see the module docstring for the cache key)."""

    image_id: str
    image_key: str
    question_id: str
    model_id: str
    answer: str                      # yes | no | digit | unknown
    probability: float | None = None  # P(yes) or P(selected digit)
    error: str | None = None
    source: str = "live"             # live | dryrun
    call_id: str = ""
    n_questions_in_call: int = 1
    # Call-level usage split evenly over the questions asked in that call.
    input_tokens: float | None = None
    output_tokens: float | None = None
    cost_usd: float | None = None
    latency_ms: int | None = None
    phase: str = ""
    k: int | None = None
    recorded_at: str = ""
    distribution: dict[str, float] | None = None
    confidence: float | None = None
    provider_choice: str | None = None
    # The judge's own short reason, and how many images shared the request.
    reason: str | None = None
    n_images_in_call: int = 1

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        if self.distribution is None:  # Preserve the binary log format.
            for field_name in ("distribution", "confidence", "provider_choice"):
                del row[field_name]
        if self.reason is None and self.n_images_in_call == 1:
            del row["reason"], row["n_images_in_call"]
        return row


@dataclass
class RouterCall:
    """The outcome of one provider request (one image, 1..n questions).

    A request for several images has one question. ``members`` then holds one
    call per image with its answer and its share of the usage, and
    ``question_errors`` names the images without an answer.
    """

    model_id: str
    image_id: str
    image_key: str
    question_ids: list[str]
    answers: dict[str, str]                     # question_id -> yes/no/digit/unknown
    probabilities: dict[str, float | None] = field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: int = 0
    attempts: int = 1
    error: str | None = None
    source: str = "live"
    call_id: str = ""
    # Individual Decisions errors are independent of request-level failures.
    question_errors: dict[str, str] = field(default_factory=dict)
    # A key in distributions marks a choice answer, including dry-run
    # choices with no scores. Confidence is separate from P(selected digit).
    distributions: dict[str, dict[str, float]] = field(default_factory=dict)
    confidences: dict[str, float | None] = field(default_factory=dict)
    provider_choices: dict[str, str | None] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    members: list[RouterCall] = field(default_factory=list)
    group: ImageGroup | None = None

    @property
    def n_answers(self) -> int:
        return len(self.members) or len(self.question_ids)


class Router(Protocol):
    """Answers questions about one image. Must not raise on provider
    failures — return ``unknown`` answers with ``error`` set instead."""

    model_id: str

    def ask(self, image: ImageRef, questions: Sequence[Question]) -> RouterCall:
        ...


def _unknown_call(
    model_id: str, image: ImageRef, questions: Sequence[Question], *, error: str,
    latency_ms: int = 0, attempts: int = 1, source: str = "live",
) -> RouterCall:
    return RouterCall(
        model_id=model_id,
        image_id=image.image_id,
        image_key=image.key,
        question_ids=[q.question_id for q in questions],
        answers={q.question_id: UNKNOWN for q in questions},
        probabilities={q.question_id: None for q in questions},
        latency_ms=latency_ms,
        attempts=attempts,
        error=error,
        source=source,
    )


def _group_call(group: ImageGroup, members: Sequence[RouterCall], *,
                billed_failures: Sequence[Any] = (), latency_ms: int = 0) -> RouterCall:
    """One request for several images, from the call of every image in it.

    Usage adds up over all of them, over fillers and over the replies that a
    second try replaced. A request fails when no image got an answer.
    """
    first = members[0]
    paid = [*members, *billed_failures]

    def total(name: str) -> Any:
        values = [getattr(row, name) for row in paid if getattr(row, name) is not None]
        return sum(values) if values else None

    asked = {image.key for image in group.images}
    kept = [member for member in members if member.image_key in asked]
    for member in kept:
        member.group = group
    return RouterCall(
        model_id=first.model_id, image_id=first.image_id, image_key=first.image_key,
        question_ids=list(first.question_ids), answers={}, members=list(kept), group=group,
        input_tokens=total("input_tokens"), output_tokens=total("output_tokens"),
        cached_input_tokens=total("cached_input_tokens"),
        cache_creation_input_tokens=total("cache_creation_input_tokens"),
        cost_usd=total("cost_usd"), latency_ms=latency_ms or max(m.latency_ms for m in members),
        attempts=max(m.attempts for m in members), source=first.source,
        error=first.error if all(m.error for m in members) else None,
        question_errors={m.image_id: m.error for m in kept if m.error})


# ---------------------------------------------------------------------------
# The answer log / cache


class AnswerStore:
    """Append-only answer log keyed by (image key, question id, model id).

    With ``path`` set every :meth:`put` appends one JSON line, and an existing
    file is loaded on construction (last row wins), so a crashed run resumes
    without re-paying and a finished run can be replayed offline.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._rows: dict[tuple[str, str, str], Answer] = {}
        self._tries: Counter[tuple[str, str, str]] = Counter()
        self._by_item: dict[tuple[str, str], dict[str, str]] = {}
        self._lock = threading.Lock()
        if self.path is not None and self.path.exists():
            self._load(self.path)

    def _load(self, path: Path) -> None:
        """Index every row. A process killed mid-write leaves a torn last
        line: it is cut off the file (decided and cut from one read), and
        that answer is asked again. A file whose last row lacks its newline
        gets one, so the next append starts a line of its own."""
        data = path.read_bytes()
        lines = [ln for ln in data.decode("utf-8").splitlines() if ln.strip()]
        for n, line in enumerate(lines, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if n != len(lines):
                    raise
                cut = data.rstrip(b"\n").rfind(b"\n") + 1
                with path.open("r+b") as fh:
                    fh.truncate(cut)
                return
            self._index(Answer(**row))
        if data and not data.endswith(b"\n"):
            with path.open("ab") as fh:
                fh.write(b"\n")

    def _index(self, answer: Answer) -> None:
        key = (answer.image_key, answer.question_id, answer.model_id)
        self._rows[key] = answer
        self._tries[key] += 1
        self._by_item.setdefault((answer.image_key, answer.model_id), {})[
            answer.question_id
        ] = answer.answer

    def __len__(self) -> int:
        return len(self._rows)

    def get(self, image_key: str, question_id: str, model_id: str) -> Answer | None:
        return self._rows.get((image_key, question_id, model_id))

    def has(self, image_key: str, question_id: str, model_id: str) -> bool:
        return (image_key, question_id, model_id) in self._rows

    def tries(self, image_key: str, question_id: str, model_id: str) -> int:
        """How many answers were logged for one question, failed ones included."""
        return self._tries[image_key, question_id, model_id]

    def answers_for(self, image_key: str, model_id: str) -> dict[str, str]:
        """``{question_id: yes/no/digit/unknown}`` for one (image, router) pair."""
        return self._by_item.get((image_key, model_id), {})

    def put(self, answer: Answer) -> None:
        with self._lock:
            self._index(answer)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(answer.to_dict(), sort_keys=True) + "\n")

    def put_call(self, call: RouterCall, *, phase: str = "", k: int | None = None) -> list[Answer]:
        """Log every answer of one router call, splitting its usage evenly."""
        n = max(1, len(call.question_ids))

        def _share(value: float | int | None) -> float | None:
            return None if value is None else float(value) / n

        rows: list[Answer] = []
        for qid in call.question_ids:
            raw = call.answers.get(qid)
            distribution = call.distributions.get(qid)
            if distribution is None:
                answer = normalize_answer(raw)
            else:
                # In particular "0" and "1" must never become "no" and "yes".
                answer = raw if raw in _DIGIT.options else UNKNOWN
            row = Answer(
                image_id=call.image_id,
                image_key=call.image_key,
                question_id=qid,
                model_id=call.model_id,
                answer=answer,
                distribution=distribution,
                confidence=call.confidences.get(qid),
                provider_choice=call.provider_choices.get(qid),
                probability=call.probabilities.get(qid),
                error=call.question_errors.get(qid, call.error),
                source=call.source,
                call_id=call.call_id,
                n_questions_in_call=n,
                reason=call.reasons.get(qid),
                n_images_in_call=(len(call.group.images) + len(call.group.fillers)
                                  if call.group else 1),
                input_tokens=_share(call.input_tokens),
                output_tokens=_share(call.output_tokens),
                cost_usd=_share(call.cost_usd),
                latency_ms=call.latency_ms,
                phase=phase,
                k=k,
                recorded_at=_utcnow_iso(),
            )
            self.put(row)
            rows.append(row)
        return rows

    def rows(self) -> list[Answer]:
        return list(self._rows.values())


# ---------------------------------------------------------------------------
# The router prompt (shared by every LLM backend)

ROUTER_SYSTEM_PROMPT: str = (
    "You are RUSH's decision-tree router.\n"
    "\n"
    "You are shown ONE image and a short list of yes/no questions about what "
    "is directly observable in it. The questions are listed below the "
    "[POLICY DOCUMENT] marker, one per line, each with a name. Answer every "
    "question on its own, strictly from the visible evidence. Do not guess "
    "what the answers will be used for, do not let one answer influence "
    "another, and do not rely on filenames or metadata.\n"
    "\n"
    "OUTPUT FORMAT — STRICT.\n"
    "Return EXACTLY one JSON object, no prose and no markdown fences:\n"
    "  {\"answers\": [{\"name\": \"<question name>\", \"answer\": \"yes\" | "
    "\"no\", \"probability\": <number in [0, 1]>}]}\n"
    "Include one entry per question, in the order asked, with the name copied "
    "exactly. `probability` is your probability that the correct answer is "
    "YES (so a confident no is near 0).\n"
    "\n"
    "ALWAYS COMMIT.\n"
    "Every answer is yes or no. If the evidence is weak or the image is "
    "degraded, still pick the more defensible answer and carry the doubt in "
    "`probability`. Never answer unknown, maybe, or n/a."
)

ROUTER_USER_INSTRUCTIONS: str = (
    "Answer each yes/no question below about this image.\n"
    "\n"
    "Return ONE JSON object with an `answers` array as specified in the "
    "system prompt: one entry per question with its exact name, `answer` "
    "(yes or no) and `probability` (your probability of yes). Do NOT include "
    "any text outside the JSON object."
)

ROUTER_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "answer": {"type": "string", "enum": [YES, NO]},
                    "probability": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["name", "answer", "probability"],
                "property_ordering": ["name", "answer", "probability"],
            },
        }
    },
    "required": ["answers"],
    "property_ordering": ["answers"],
}

DECISIONS_INPUT_TEXT: str = (
    "Inspect the image. Judge each question only from what is directly "
    "observable in it."
)


def render_questions_block(questions: Sequence[Question]) -> str:
    """The questions as the router sees them (stands where the policy bundle
    stands in a knowledge-graph judge call)."""
    lines = ["QUESTIONS"]
    for q in questions:
        lines.append(f"- name: {q.question_id}\n  question: {q.text}")
    return "\n".join(lines)


def router_ontology(max_image_size: tuple[int, int] = (1024, 1024)) -> Any:
    """An ``Ontology`` carrying the router prompt + schema, so the labeling
    clients' request builders can be reused unchanged."""
    from pipeline.providers.ontology import Ontology

    return Ontology(
        area="Tree_Router",
        l1_classes=(YES, NO),
        label_enum=(YES, NO),
        scoring_task="tree_router",
        l2_semantics="",
        boundary_semantics="",
        require_boundary_between=False,
        system_prompt=ROUTER_SYSTEM_PROMPT,
        user_instructions=ROUTER_USER_INSTRUCTIONS,
        response_keys=("answers",),
        response_schema=ROUTER_RESPONSE_SCHEMA,
        max_image_size=max_image_size,
    )


def parse_router_answers(
    payload: Any, questions: Sequence[Question]
) -> tuple[dict[str, str], dict[str, float | None]]:
    """Map a router's JSON onto the asked question ids.

    Accepts ``{"answers": [{"name", "answer", "probability"}]}`` (the
    contract), a bare list of such entries, or ``{"<name>": "yes"}``. An
    entry that is missing or unreadable becomes ``unknown``. When exactly one
    question was asked, a single unnamed entry is taken as its answer.
    """
    wanted = [q.question_id for q in questions]
    answers: dict[str, str] = {qid: UNKNOWN for qid in wanted}
    probabilities: dict[str, float | None] = {qid: None for qid in wanted}

    def _prob(value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return None

    entries: Any = payload
    if isinstance(payload, dict):
        entries = payload.get("answers", payload)
    if isinstance(entries, dict):
        for qid in wanted:
            if qid in entries:
                value = entries[qid]
                if isinstance(value, dict):
                    answers[qid] = normalize_answer(value.get("answer"))
                    probabilities[qid] = _prob(value.get("probability"))
                else:
                    answers[qid] = normalize_answer(value)
        if len(wanted) == 1 and answers[wanted[0]] == UNKNOWN and "answer" in entries:
            answers[wanted[0]] = normalize_answer(entries.get("answer"))
            probabilities[wanted[0]] = _prob(entries.get("probability"))
        return answers, probabilities
    if isinstance(entries, list):
        named = [e for e in entries if isinstance(e, dict)]
        for entry in named:
            name = str(entry.get("name") or entry.get("id") or "").strip()
            if name in answers:
                answers[name] = normalize_answer(entry.get("answer"))
                probabilities[name] = _prob(entry.get("probability"))
        if len(wanted) == 1 and answers[wanted[0]] == UNKNOWN and len(named) == 1:
            answers[wanted[0]] = normalize_answer(named[0].get("answer"))
            probabilities[wanted[0]] = _prob(named[0].get("probability"))
    return answers, probabilities


# ---------------------------------------------------------------------------
# Backends


class FakeRouter:
    """Offline router. Default answers are a hash of (model, image, question)
    — unrelated to any label, so a dry run exercises the loop shape and every
    gate skips. Tests pass ``strategy`` to plant a real signal."""

    def __init__(
        self,
        model_id: str,
        *,
        strategy: Callable[[str, ImageRef, Question], str | bool | float] | None = None,
    ) -> None:
        self.model_id = model_id
        self.strategy = strategy
        self.n_calls = 0
        self.n_questions = 0

    def ask(self, image: ImageRef, questions: Sequence[Question]) -> RouterCall:
        choice = _digit_only(questions)
        self.n_calls += 1
        self.n_questions += len(questions)
        answers: dict[str, str] = {}
        probabilities: dict[str, float | None] = {}
        for q in questions:
            probabilities[q.question_id] = None
            if self.strategy is not None:
                raw = self.strategy(self.model_id, image, q)
                if choice:
                    if raw not in q.options:
                        raise ValueError("Fake digit choice must be a digit string")
                    answers[q.question_id] = raw
                    continue
                if isinstance(raw, float):
                    # A strategy may return P(yes) instead of an answer.
                    probabilities[q.question_id] = max(0.0, min(1.0, raw))
                    raw = YES if raw >= DECISIONS_YES_THRESHOLD else NO
                answers[q.question_id] = normalize_answer(raw)
            else:
                digest = hashlib.sha256(
                    f"{self.model_id}|{image.key}|{q.question_id}".encode("utf-8")
                ).hexdigest()
                if choice:
                    answers[q.question_id] = q.options[int(digest, 16) % len(q.options)]
                else:
                    answers[q.question_id] = YES if int(digest[:2], 16) % 2 == 0 else NO
        return RouterCall(
            model_id=self.model_id,
            image_id=image.image_id,
            image_key=image.key,
            question_ids=[q.question_id for q in questions],
            answers=answers,
            probabilities=probabilities,
            distributions={questions[0].question_id: {}} if choice else {},
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            source="dryrun",
        )

    def ask_group(self, group: ImageGroup, question: Question) -> RouterCall:
        return _group_call(group, [self.ask(image, [question]) for image in group.sent])


class RegistryRouter:
    """A registry vision model answering tree questions.

    Builds the model's own labeling client (``build_client``) and reuses its
    message builder, API-parameter builder, retry predicates and usage
    extractors with the router ontology — the only difference from a
    knowledge-graph judge call is the prompt.

    A Decisions model has the client of :mod:`pipeline.providers.decisions_labeler`. It answers
    :meth:`ask_group` and nothing else here: one image, before it the labeled pictures if some go along,
    and after it the question. That is the request it gets for a graph, with the question in the policy's place.
    """

    def __init__(self, model_id: str, *, client: Any | None = None) -> None:
        from pipeline.providers.registry import MODEL_REGISTRY, build_client

        if model_id not in MODEL_REGISTRY and not is_decision_model(model_id):
            raise KeyError(f"unknown model_id: {model_id}")
        self.model_id = model_id
        self.provider = "decisions" if is_decision_model(model_id) else MODEL_REGISTRY[model_id].provider
        self._label_client = build_client(model_id, client=client)

    # -- provider-shaped request/response plumbing --------------------------

    def _request(self, prepared: Any, block: str, ontology: Any) -> tuple[Callable[[], Any], str]:
        lc = self._label_client
        if self.provider in {"openai", "local"}:
            messages = lc._build_messages(  # noqa: SLF001 - deliberate reuse
                prepared=prepared, policy_markdown=block, ontology=ontology
            )
            params = lc._build_api_params(messages=messages)  # noqa: SLF001
            return (lambda: lc._ensure_client().chat.completions.create(**params),  # noqa: SLF001
                    "openai.chat.completions")
        if self.provider == "anthropic":
            messages = lc._build_messages(  # noqa: SLF001
                prepared=prepared, policy_markdown=block, ontology=ontology
            )
            params = lc._build_api_params(messages=messages, ontology=ontology)  # noqa: SLF001
            return (lambda: lc._ensure_client().messages.create(**params),  # noqa: SLF001
                    "anthropic.messages")
        if self.provider == "gemini":
            contents = lc._build_contents(  # noqa: SLF001
                prepared=prepared, policy_markdown=block, ontology=ontology
            )
            params = lc._build_api_params(contents=contents, ontology=ontology)  # noqa: SLF001
            return (lambda: lc._ensure_client().models.generate_content(**params),  # noqa: SLF001
                    "gemini.generate_content")
        raise ValueError(f"unsupported router provider: {self.provider}")

    def _usage(self, response: Any) -> tuple[int | None, int | None, int | None, int | None]:
        lc = self._label_client
        input_tokens, output_tokens = lc._extract_usage_tokens(response)  # noqa: SLF001
        if self.provider == "anthropic":
            cached, written = lc._extract_cache_tokens(response)  # noqa: SLF001
        elif self.provider == "gemini":
            cached, written = lc._extract_cached_tokens(response), None  # noqa: SLF001
        else:
            cached = lc._extract_cached_tokens(response)  # noqa: SLF001
            written = lc._extract_cached_tokens(response, "cache_write_tokens")  # noqa: SLF001
        return input_tokens, output_tokens, cached, written

    def ask(self, image: ImageRef, questions: Sequence[Question]) -> RouterCall:
        from pipeline.labeling.image_prep import prepare_image_for_labeling
        from pipeline.providers.base import parse_label_json
        from pipeline.providers.openai_client import bare_word
        from pipeline.providers.pricing import compute_call_cost
        from pipeline.providers.retries import retry_call

        if not questions:
            raise ValueError("ask() needs at least one question")
        if _digit_only(questions):
            raise ValueError("The digit root requires a Decisions router")
        if image.path is None:
            return _unknown_call(self.model_id, image, questions, error="no_image_path")
        attempts = {"n": 0}
        start = time.monotonic()
        try:
            prepared = prepare_image_for_labeling(image.path, max_size=image.max_image_size)
            do_call, label = self._request(
                prepared, render_questions_block(questions),
                router_ontology(image.max_image_size),
            )

            def _counted() -> Any:
                attempts["n"] += 1
                return do_call()

            response = retry_call(
                _counted,
                is_retryable=self._label_client._is_retryable,  # noqa: SLF001
                extract_retry_after=self._label_client._retry_after,  # noqa: SLF001
                label=label,
            )
        except BaseException as exc:  # noqa: BLE001 - a router never raises
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            return _unknown_call(
                self.model_id, image, questions,
                error=provider_error_text(exc),
                latency_ms=int((time.monotonic() - start) * 1000),
                attempts=max(1, attempts["n"]),
            )
        elapsed = int((time.monotonic() - start) * 1000)
        input_tokens, output_tokens, cached, written = self._usage(response)
        cost = compute_call_cost(
            self.model_id, input_tokens, output_tokens, image_count=1,
            cached_input_tokens=cached, cache_creation_input_tokens=written,
        )
        error: str | None = None
        parsed: Any = None
        if self.provider == "gemini":
            parsed = self._label_client._extract_parsed_json(response)  # noqa: SLF001
        if parsed is None:
            said = self._label_client._extract_text(response)  # noqa: SLF001
            try:
                parsed = parse_label_json(said)
            except ValueError:
                word = bare_word(said, (YES, NO)) if len(questions) == 1 and on_our_own_card(self.model_id) else None
                parsed, error = ({"answer": word}, None) if word else ({}, "parse_failed")
        answers, probabilities = parse_router_answers(parsed, questions)
        if error is None and all(a == UNKNOWN for a in answers.values()):
            error = "no_usable_answers"
        return RouterCall(
            model_id=self.model_id,
            image_id=image.image_id,
            image_key=image.key,
            question_ids=[q.question_id for q in questions],
            answers=answers,
            probabilities=probabilities,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached,
            cache_creation_input_tokens=written,
            cost_usd=cost,
            latency_ms=elapsed,
            attempts=max(1, attempts["n"]),
            error=error,
        )

    def ask_group(self, group: ImageGroup, question: Question) -> RouterCall:
        """The judge answers one yes/no question for several images in one request.

        The request is the one judges get for a policy (``kg-brief-v1``), with the
        question in the policy's place: an answer, a confidence and a short
        reason per image, or the answer alone. Luna reads an image worse when it comes alone.
        """
        from pipeline.providers.base import LabelRequest
        from pipeline.providers.batch_results import ask_again, ran_too_long, refused
        from pipeline.providers.kg_label import BRIEF, LABEL_ONLY
        from pipeline.providers.ontology import QUESTION_AREA

        if question.options:
            raise ValueError("The digit root requires a Decisions router")
        images = group.sent
        start = time.monotonic()
        try:
            requests = [LabelRequest(
                image_path=image.path, image_id=image.image_id, policy_markdown=question.text,
                policy_graph_version="question", model_id=self.model_id,
                prompt_version=LABEL_ONLY if group.label_only else BRIEF, area=QUESTION_AREA,
                pictures_first=group.pictures_first, examples=group.pictures, max_image_size=image.max_image_size)
                for image in images]
            client = self._label_client
            responses, replaced = ask_again(client, requests, client.batch_label(requests))
        except Exception as exc:  # noqa: BLE001 - a router never raises
            return _group_call(group, [_unknown_call(self.model_id, image, [question],
                                                     error=provider_error_text(exc))
                                       for image in images],
                               latency_ms=int((time.monotonic() - start) * 1000))
        qid = question.question_id
        members = []
        for image, got in zip(images, responses, strict=True):
            answer = got.label if got.error is None and got.label in (YES, NO) else UNKNOWN
            sure = got.confidence if answer != UNKNOWN else None
            said = got.justification if answer != UNKNOWN else (got.raw_provider_payload or {}).get("own_reply")
            members.append(RouterCall(
                model_id=self.model_id, image_id=image.image_id, image_key=image.key,
                question_ids=[qid], answers={qid: answer},
                probabilities={qid: None if sure is None
                               else round(sure if answer == YES else 1 - sure, 6)},
                reasons={qid: said} if answer != UNKNOWN or said else {},
                input_tokens=got.input_tokens, output_tokens=got.output_tokens,
                cached_input_tokens=got.cached_input_tokens,
                cache_creation_input_tokens=got.cache_creation_input_tokens,
                cost_usd=got.cost_usd, latency_ms=got.latency_ms, attempts=max(1, got.attempts),
                # Neither of these two is asked again.
                error=None if answer != UNKNOWN else "refusal" if refused(got)
                else "ran_too_long" if ran_too_long(got) else got.error or "no_usable_answers"))
        return _group_call(group, members, billed_failures=replaced,
                           latency_ms=int((time.monotonic() - start) * 1000))


DECISIONS_TIMEOUT_S = 120.0
DECISIONS_SDK_RETRIES = 2


def _decision_field(obj: Any, name: str) -> Any:
    """Accept a JSON object or a typed SDK response."""
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _valid_probability(value: Any) -> bool:
    # The closed interval excludes NaN and both infinities. A JSON boolean
    # is an int in Python but cannot stand for a model probability.
    return type(value) in (int, float) and 0 <= value <= 1


def _decision_tokens(value: Any) -> int:
    """Keep missing, negative and malformed usage out of the spend ledger."""
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("invalid Decisions token count")
    return value


def _validate_decision_questions(questions: Sequence[Question], limit: int) -> None:
    if not questions:
        raise ValueError("ask() needs at least one question")
    if len(questions) > limit:
        raise ValueError(f"Decisions accepts at most {limit} questions per request")
    if len({q.question_id for q in questions}) != len(questions):
        raise ValueError("Decisions question ids must be unique within a request")


def _decision_answers(questions: Sequence[Question], replies: Any, *, kind: str,
                      threshold: float) -> tuple[dict[str, str], dict[str, float | None],
                                                 dict[str, str]]:
    """Match provider answers by name and preserve failures on their own questions."""
    named = _named(questions)
    answers = dict.fromkeys(named.values(), UNKNOWN)
    probabilities: dict[str, float | None] = dict.fromkeys(answers)
    errors: dict[str, str] = {}
    # OpenAI returns a list of named replies. Gemini returns a keyed object.
    if kind == "predicate":
        entries = replies if isinstance(replies, (list, tuple)) else ()
        by_name: dict[str, Any] = {}
        for entry in entries:
            name = _decision_field(entry, "name")
            if isinstance(name, str) and name in named:
                # A repeated name is ambiguous regardless of response order.
                by_name[name] = None if name in by_name else entry
        field_name = "probability"
    else:
        by_name = replies if isinstance(replies, dict) else {}
        field_name = "noul"
    for name, qid in named.items():
        if name not in by_name:
            errors[qid] = "missing_answer"
            continue
        entry = by_name[name]
        answer_type = _decision_field(entry, "type")
        if answer_type == "refusal":
            errors[qid] = "refusal"
            continue
        value = _decision_field(entry, field_name)
        if answer_type != kind or not _valid_probability(value):
            errors[qid] = "invalid_answer"
            continue
        probabilities[qid] = float(value)
        answers[qid] = YES if value >= threshold else NO
    return answers, probabilities, errors


def valid_digit_answer(row: Answer | None, *, require_live: bool = False) -> bool:
    """Validate a cached digit before it can route an item or enter a score."""
    if (row is None or row.error or row.answer not in _DIGIT.options
            or type(row.n_questions_in_call) is not int or row.n_questions_in_call != 1):
        return False
    if row.source == "judge_votes":
        # A judge's own answer to the starting question, from an ordinary pass.
        return True
    if row.source == "dryrun":
        return not require_live
    if (row.source != "live" or row.model_id not in DECISIONS_MODELS
            or not isinstance(row.distribution, dict)
            or not _valid_probability(row.probability)
            or (row.confidence is not None and not _valid_probability(row.confidence))):
        return False
    scores = _distribution(row.distribution, _DIGIT.options)
    if scores is None or scores[row.answer] != row.probability:
        return False
    if row.provider_choice is not None:
        return row.provider_choice == row.answer
    return all(p < row.probability for digit, p in scores.items() if digit != row.answer)


def _digit_call(client: DecisionsClient, image: ImageRef, qid: str, body: Any, *,
                latency_ms: int, attempts: int = 1) -> RouterCall:
    """Same parser, choice rule and billing as the baseline, tree transport guards.

    Keep the wire name 'digit' independent of the tree's content-based ID.
    The parser accepts a unique maximum only if the API omitted its choice.
    """
    result = client._parse(body, _DIGIT)
    tokens, cached, written = client._usage(body)
    answer = result.top or UNKNOWN
    return RouterCall(
        model_id=client.api, image_id=image.image_id, image_key=image.key,
        question_ids=[qid], answers={qid: answer},
        probabilities={qid: result.probabilities.get(answer)},
        distributions={qid: result.probabilities}, confidences={qid: result.confidence},
        provider_choices={qid: result.provider_choice},
        input_tokens=tokens, output_tokens=0, cached_input_tokens=cached,
        cache_creation_input_tokens=written, cost_usd=client.cost_for(tokens, cached, written),
        latency_ms=latency_ms, attempts=attempts,
        error="no_usable_answers" if result.error else None,
        question_errors={qid: result.error} if result.error else {},
    )


class DecisionsRouter:
    """OpenAI Decisions API router for a choice or a list of predicates.

    The image is a base64 data URL in a shared ``input_image`` part. Each
    question has a unique ``name`` and its own ``instructions``. Inspect the
    type of every answer before reading its probability. A refusal can
    accompany valid answers in a successful HTTP response. The simple question
    of an area goes out as in the direct baseline (:func:`_direct_question`).
    """

    provider = "openai"

    def __init__(self, model_id: str = "decisions/gpt-6-luna", *, client: Any | None = None,
                 threshold: float = DECISIONS_YES_THRESHOLD) -> None:
        spec = DECISIONS_MODELS.get(model_id)
        if spec is None or spec.get("provider") != self.provider:
            known = sorted(m for m, v in DECISIONS_MODELS.items() if v.get("provider") == self.provider)
            raise KeyError(f"unknown OpenAI Decisions router {model_id!r}; known: {known}")
        if not _valid_probability(threshold):
            raise ValueError("Decisions threshold must be a number between 0 and 1")
        self.model_id = model_id
        self.spec = spec
        self.threshold = float(threshold)
        self._direct_client = DecisionsClient(model_id)  # serialization and parsing only
        self._client = client
        self._client_lock = threading.Lock()

    def _ensure_client(self) -> Any:
        # Built once under a lock: with many calls in flight, a client built
        # twice could be replaced (and closed) under a request. No loop of
        # ours retries this call, so the SDK keeps its own retries, but with
        # a 120 s timeout instead of its 10 minute default, so one stuck call
        # holds a lane for minutes, not half an hour.
        with self._client_lock:
            if self._client is None:
                from openai import OpenAI  # type: ignore[import-not-found]

                from pipeline.providers import auth

                self._client = OpenAI(api_key=auth.get_secret(auth.OPENAI_API_KEY_VAR),
                                      timeout=DECISIONS_TIMEOUT_S,
                                      max_retries=DECISIONS_SDK_RETRIES)
            return self._client

    def build_payload(self, data_url: str, questions: Sequence[Question]) -> dict[str, Any]:
        if direct := _direct_question(questions):
            header, data = data_url.split(",", 1)
            mime = header.removeprefix("data:").removesuffix(";base64")
            return self._direct_client.build_payload(base64.b64decode(data), mime, direct)
        return {
            "model": self.spec["provider_model_name"],
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": DECISIONS_INPUT_TEXT},
                        {"type": "input_image", "image_url": data_url},
                    ],
                }
            ],
            "questions": [
                {"type": "predicate", "name": q.question_id, "instructions": q.text}
                for q in questions
            ],
        }

    def _create(self, payload: dict[str, Any]) -> Any:
        client = self._ensure_client()
        resource = getattr(client, "decisions", None)
        if resource is not None and hasattr(resource, "create"):
            return resource.create(**payload)
        # SDKs without a typed resource (openai 1.x, checked on 1.109.1): the
        # generic POST. ``cast_to=object`` returns the parsed JSON body; a
        # bare ``dict`` made the SDK raise AFTER the request was sent and
        # billed, so the call was logged as an unknown answer costing $0.
        return client.post("/decisions", body=payload, cast_to=object)

    def cost_for(self, input_tokens: int | None, cached_tokens: int | None,
                 cache_write_tokens: int | None = None) -> float | None:
        """Input-only billing. Cached reads and cache writes are both part of
        ``input_tokens`` and are re-priced with the spec's multipliers."""
        if input_tokens is None:
            return None
        total = int(input_tokens)
        cached = min(max(0, int(cached_tokens or 0)), total)
        written = min(max(0, int(cache_write_tokens or 0)), total - cached)
        weighted = (
            (total - cached - written)
            + cached * self.spec["cached_input_multiplier"]
            + written * self.spec.get("cache_write_multiplier", 1.0)
        )
        return self.spec["input_per_mtok"] * weighted / 1_000_000

    def ask(self, image: ImageRef, questions: Sequence[Question]) -> RouterCall:
        from pipeline.labeling.image_prep import prepare_image_for_labeling

        _validate_decision_questions(questions, int(self.spec["max_questions"]))
        choice = _digit_only(questions)
        if image.path is None:
            return _unknown_call(self.model_id, image, questions, error="no_image_path")
        start = time.monotonic()
        try:
            prepared = prepare_image_for_labeling(image.path, max_size=image.max_image_size)
            response = self._create(self.build_payload(prepared.to_data_url(), questions))
        except BaseException as exc:  # noqa: BLE001 - a router never raises
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            return _unknown_call(
                self.model_id, image, questions,
                error=provider_error_text(exc),
                latency_ms=int((time.monotonic() - start) * 1000),
            )
        elapsed = int((time.monotonic() - start) * 1000)
        if choice:
            return _digit_call(self._direct_client, image, questions[0].question_id, response,
                               latency_ms=elapsed)
        answers, probabilities, errors = _decision_answers(
            questions, _decision_field(response, "answers"), kind="predicate", threshold=self.threshold)
        usage = _decision_field(response, "usage")
        input_tokens = _decision_field(usage, "input_tokens")
        details = _decision_field(usage, "input_tokens_details")
        cached = _decision_field(details, "cached_tokens")
        written = _decision_field(details, "cache_write_tokens")
        try:
            input_tokens = _decision_tokens(input_tokens)
            cached = None if cached is None else _decision_tokens(cached)
            written = None if written is None else _decision_tokens(written)
            if not input_tokens or (cached or 0) + (written or 0) > input_tokens:
                raise ValueError("inconsistent Decisions usage")
        except ValueError:
            input_tokens, cached, written = None, None, None
        return RouterCall(
            model_id=self.model_id,
            image_id=image.image_id,
            image_key=image.key,
            question_ids=[q.question_id for q in questions],
            answers=answers,
            probabilities=probabilities,
            question_errors=errors,
            input_tokens=input_tokens,
            output_tokens=0,
            cached_input_tokens=cached,
            cache_creation_input_tokens=written,
            cost_usd=self.cost_for(input_tokens, cached, written),
            latency_ms=elapsed,
            error=None if any(a != UNKNOWN for a in answers.values()) else "no_usable_answers",
        )


class GeminiDecisionsError(Exception):
    """A non-2xx reply from Google's Decisions endpoint.

    ``status_code`` and ``code`` hold the HTTP status, ``status`` Google's
    status name when the body has one (``RESOURCE_EXHAUSTED``,
    ``PERMISSION_DENIED``), and ``body``/``details`` the parsed JSON: the
    attributes :func:`provider_error_text`, ``is_billing_refusal`` and the
    Gemini client's retry helpers read. ``error_code`` is the Decisions API's
    own string code (``safety`` and the like) when it sends one.
    """

    def __init__(self, status_code: int, body: Any, text: str,
                 headers: Mapping[str, str] | None = None) -> None:
        self.status_code = int(status_code)
        self.code = int(status_code)
        self.body = body if isinstance(body, dict) else None
        self.details = self.body
        self.headers = {str(k).lower(): str(v) for k, v in dict(headers or {}).items()}
        err = self.body.get("error") if isinstance(self.body, dict) else None
        err = err if isinstance(err, dict) else {}
        raw_code = err.get("code")
        self.error_code = raw_code if isinstance(raw_code, str) else ""
        self.status = str(err.get("status") or "") or None
        message = err.get("message") or text
        super().__init__(
            f"HTTP {self.status_code} {self.status or self.error_code}: {message}"[:600])

    @property
    def retry_after(self) -> float | None:
        try:
            value = self.headers.get("retry-after")
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None


# The Decisions API answers a safety block with HTTP 400 and one of these codes.
GEMINI_DECISIONS_SAFETY_CODES = frozenset({
    "safety", "prohibited_content", "blocklist", "image_safety", "content_blocked",
})


class GeminiDecisionsRouter:
    """Google Decisions API router: each tree question is one ``noul`` question.

    Request (REST, snake_case): ``input`` is a text block and one ``image``
    block (base64 ``data`` + ``mime_type``); ``questions`` is a map keyed by
    the tree's question id (``q_<12 hex>``, inside the API's
    ``[A-Za-z0-9_-]{1,64}`` rule). Reply: ``answers`` is a map under the same
    keys, ``{"type": "noul", "noul": P(yes), "confidence": c}``, and
    ``usage.total_input_tokens`` is the billed input. Replies are matched by
    key. The router makes no assumption about response order. The simple question
    of an area goes out as in the direct baseline (:func:`_direct_question`).

    Errors come back as a call with ``error`` set by
    :func:`provider_error_text` (HTTP status and Google status name up front),
    which :class:`ProviderGuard` reads: 429 pauses and re-asks, 5xx and
    transport errors count as an outage, 401/402/403, PERMISSION_DENIED and
    billing text stop the run. A safety block is ``safety_block:<code>``.
    Like the OpenAI router's SDK, the call itself is retried at most
    ``DECISIONS_SDK_RETRIES`` times before the guard sees it.
    """

    provider = "gemini"

    def __init__(self, model_id: str = "decisions/gemini-decision-2", *,
                 client: Any | None = None, threshold: float = DECISIONS_YES_THRESHOLD,
                 api_key: str | None = None) -> None:
        spec = DECISIONS_MODELS.get(model_id)
        if spec is None or spec.get("provider") != "gemini":
            known = sorted(m for m, v in DECISIONS_MODELS.items() if v.get("provider") == "gemini")
            raise KeyError(f"unknown Gemini Decisions router {model_id!r}; known: {known}")
        if not _valid_probability(threshold):
            raise ValueError("Decisions threshold must be a number between 0 and 1")
        self.model_id = model_id
        self.spec = spec
        self.threshold = float(threshold)
        self._direct_client = DecisionsClient(model_id)  # serialization and parsing only
        self._client = client
        self._api_key = api_key
        self._client_lock = threading.Lock()

    def _ensure_client(self) -> Any:
        # One shared client, built once under a lock (many calls in flight),
        # with the same bounded timeout as the OpenAI Decisions router.
        with self._client_lock:
            if self._client is None:
                import httpx

                self._client = httpx.Client(timeout=DECISIONS_TIMEOUT_S)
            if self._api_key is None:
                from pipeline.providers import auth

                self._api_key = auth.get_secret(auth.GEMINI_API_KEY_VAR)
            return self._client

    def build_payload(self, image_b64: str, mime_type: str,
                      questions: Sequence[Question]) -> dict[str, Any]:
        if direct := _direct_question(questions):
            return self._direct_client.build_payload(
                base64.b64decode(image_b64), mime_type, direct)
        image_block: dict[str, Any] = {"type": "image", "data": image_b64,
                                       "mime_type": mime_type}
        if self.spec.get("image_resolution"):
            image_block["resolution"] = self.spec["image_resolution"]
        return {
            "model": self.spec["provider_model_name"],
            "input": [{"type": "text", "text": DECISIONS_INPUT_TEXT}, image_block],
            "questions": {
                q.question_id: {"type": "noul", "instructions": q.text} for q in questions
            },
        }

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        client = self._ensure_client()
        headers = {"Content-Type": "application/json", "x-goog-api-key": str(self._api_key or "")}
        response = client.post(self.spec["endpoint"], json=payload, headers=headers)
        status = int(getattr(response, "status_code", 0) or 0)
        try:
            body = response.json()
        except Exception:  # noqa: BLE001 - an HTML error page or an empty body
            body = None
        if not 200 <= status < 300:
            raise GeminiDecisionsError(status, body, str(getattr(response, "text", ""))[:300],
                                       getattr(response, "headers", None))
        # A 2xx reply with an unreadable body may already be billed. Treat it
        # as missing answers and usage, so the spend guard stops, without a retry.
        return body if isinstance(body, dict) else {}

    def cost_for(self, input_tokens: int | None) -> float | None:
        """Input-only billing, no cache discount (the API has no caching)."""
        if input_tokens is None:
            return None
        return self.spec["input_per_mtok"] * int(input_tokens) / 1_000_000

    def ask(self, image: ImageRef, questions: Sequence[Question]) -> RouterCall:
        from pipeline.labeling.image_prep import prepare_image_for_labeling
        from pipeline.providers.gemini_client import GeminiClient
        from pipeline.providers.retries import RetryPolicy, retry_call

        _validate_decision_questions(questions, int(self.spec["max_questions"]))
        choice = _digit_only(questions)
        if image.path is None:
            return _unknown_call(self.model_id, image, questions, error="no_image_path")
        attempts = {"n": 0}
        start = time.monotonic()
        try:
            prepared = prepare_image_for_labeling(image.path, max_size=image.max_image_size)
            payload = self.build_payload(
                base64.b64encode(prepared.bytes_).decode("ascii"), prepared.mime_type, questions)

            def _counted() -> dict[str, Any]:
                attempts["n"] += 1
                return self._post(payload)

            def _retryable(exc: BaseException) -> bool:
                if (isinstance(exc, GeminiDecisionsError)
                        and exc.error_code in GEMINI_DECISIONS_SAFETY_CODES):
                    return False
                return GeminiClient._is_retryable(exc)  # noqa: SLF001

            body = retry_call(
                _counted,
                is_retryable=_retryable,
                extract_retry_after=GeminiClient._retry_after,  # noqa: SLF001
                policy=RetryPolicy(max_attempts=1 + DECISIONS_SDK_RETRIES, cap_delay_s=20.0),
                label="gemini.decisions",
            )
        except BaseException as exc:  # noqa: BLE001 - a router never raises
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            safety = (isinstance(exc, GeminiDecisionsError)
                      and exc.error_code in GEMINI_DECISIONS_SAFETY_CODES)
            return _unknown_call(
                self.model_id, image, questions,
                error=f"safety_block:{exc.error_code}" if safety else provider_error_text(exc),
                latency_ms=int((time.monotonic() - start) * 1000),
                attempts=max(1, attempts["n"]),
            )
        elapsed = int((time.monotonic() - start) * 1000)
        if choice:
            return _digit_call(self._direct_client, image, questions[0].question_id, body,
                               latency_ms=elapsed, attempts=max(1, attempts["n"]))
        answers, probabilities, errors = _decision_answers(
            questions, body.get("answers"), kind="noul", threshold=self.threshold)
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        try:
            input_tokens = _decision_tokens(usage.get("total_input_tokens")) or None
        except ValueError:
            input_tokens = None
        return RouterCall(
            model_id=self.model_id,
            image_id=image.image_id,
            image_key=image.key,
            question_ids=[q.question_id for q in questions],
            answers=answers,
            probabilities=probabilities,
            question_errors=errors,
            input_tokens=input_tokens,
            output_tokens=0,
            cached_input_tokens=0 if input_tokens is not None else None,
            cost_usd=self.cost_for(input_tokens),
            latency_ms=elapsed,
            attempts=max(1, attempts["n"]),
            error=None if any(a != UNKNOWN for a in answers.values()) else "no_usable_answers",
        )


def build_router(model_id: str, *, client: Any | None = None) -> Router:
    """Live router for ``model_id``. The hosted Decisions APIs have routers of their own.

    A Decisions model on a server of our own is asked like a judge from the registry
    (:meth:`RegistryRouter.ask_group`), so it reads a tree only in the shape "alone".
    """
    if model_id.startswith(DECISIONS_PREFIX) and not on_our_own_card(model_id):
        if (DECISIONS_MODELS.get(model_id) or {}).get("provider") == "gemini":
            return GeminiDecisionsRouter(model_id, client=client)
        return DecisionsRouter(model_id, client=client)
    return RegistryRouter(model_id, client=client)


def known_router_ids() -> list[str]:
    from pipeline.providers.registry import MODEL_REGISTRY

    return sorted(MODEL_REGISTRY) + sorted(DECISIONS_MODELS)


# ---------------------------------------------------------------------------
# Dispatch


# A local model, whether it chats or only decides, sits on a GPU card of our own
# (LM Studio) and answers one request at a time, unless its server takes more
# (``registry.local_at_once``). So each local model id is its own lane. Hosted
# routers share one lane of ``concurrency`` workers. Same rule as the labeling
# runner; without it a slow local model would hold every worker and hosted
# calls would queue behind the GPU.
def router_lane(router: Router) -> str | None:
    """Lane key of a router: its model id for a local model, None for hosted."""
    model_id = str(getattr(router, "model_id", "") or "")
    if getattr(router, "provider", None) == "local" or on_our_own_card(model_id):
        return model_id
    return None


class RouterRateLimited(RuntimeError):
    """A judge kept failing on rate limits after every pause; the run stops
    rather than store more unknown answers."""


class RouterUnavailable(RouterRateLimited):
    """A judge kept failing with provider errors (5xx, timeouts, lost
    connections) after every pause; the run stops."""


class RouterBilling(RuntimeError):
    """A provider refused a call for billing, credit or permission reasons;
    the run stops at once (no pause can fix it)."""


# A judge whose last RATE_LIMIT_STREAK calls sent since the last pause all
# failed on a rate limit (each call already retried by its provider) pauses
# every new call for the next of these waits. Past the last wait the run
# stops. RATE_LIMIT_RESET_AFTER answered calls in a row give the pauses back.
RATE_LIMIT_STREAK = 5
RATE_LIMIT_PAUSES_S: tuple[float, ...] = (30.0, 60.0, 120.0)
RATE_LIMIT_RESET_AFTER = 200
# A call that failed on a rate limit is asked again up to this many times.
RATE_LIMIT_RETRIES = 5
# So is a request whose reply gave some image no usable answer. An image without an answer
# counts as wrong, whatever the question is worth.
UNREAD_RETRIES = 3


def unread_retries(model_id: str) -> int:
    """How many more requests such an image gets, each with a second try of its own (``batch_results.ask_again``).

    None for a model on a card of our own: the second try is the only one there, with every method (``given_up``).
    """
    return 0 if on_our_own_card(model_id) else UNREAD_RETRIES


# Billing, credit and permission refusals. OpenAI's out-of-credit error
# comes as a 429 with type insufficient_quota, so these are read first.
_BILLING_TEXT = re.compile(
    r"insufficient_quota|billing_not_active|billing_disabled|billing account|"
    r"requires billing|credit.balance|no credits|out of credits?|payment required|\b402\b|"
    r"permission_denied|\b403\b|api key not valid|api_key_invalid|invalid_api_key|"
    r"incorrect api key|billing_refusal",
    re.IGNORECASE)
_RATE_LIMIT_TEXT = re.compile(
    r"\b429\b|rate.?limit|too many requests|resource.?exhausted|quota", re.IGNORECASE)
# A provider that is down, overloaded or unreachable (each call already
# retried by its client). Model output problems (parse_failed,
# no_usable_answers) are not provider failures.
_UNAVAILABLE_TEXT = re.compile(
    r"\b50[0-4]\b|\b529\b|unavailable|overloaded|internal server error|internal_error|"
    r"timed? ?out|timeout|deadline|connection|connecterror|readerror|writeerror|"
    r"remoteprotocolerror|server disconnected|bad gateway",
    re.IGNORECASE)


def provider_error_text(exc: BaseException) -> str:
    """A provider exception as a call's error: its class, the first 160
    characters, and up front any code, type or status it carries plus
    ``billing_refusal`` when its full text reads as one. OpenAI's
    out-of-credit 429 names ``insufficient_quota`` only past the first 160
    characters, where a cut text would read as a plain rate limit."""
    full = str(exc)
    tags = [str(v) for v in (getattr(exc, attr, None) for attr in ("code", "type", "status"))
            if v not in (None, "")]
    from pipeline.providers.base import is_billing_refusal  # the graph arm's reading

    if is_billing_refusal(exc) or _BILLING_TEXT.search(full):
        tags.append("billing_refusal")
    head = f"[{','.join(tags)}]" if tags else ""
    return f"provider_error:{type(exc).__name__}:{head}{full[:160]}"


def is_billing_error(error: str | None) -> bool:
    """Whether a call's error reads as a billing, credit or permission refusal."""
    return bool(error) and bool(_BILLING_TEXT.search(str(error)))


def is_rate_limited(error: str | None) -> bool:
    """Whether a call's error reads as a provider rate limit (and not billing)."""
    return (bool(error) and not is_billing_error(error)
            and bool(_RATE_LIMIT_TEXT.search(str(error))))


def is_unavailable(error: str | None) -> bool:
    """Whether a call's error reads as a provider down, overloaded or
    unreachable (and not a rate limit or billing)."""
    return (bool(error) and str(error).startswith("provider_error")
            and not is_billing_error(error) and not is_rate_limited(error)
            and bool(_UNAVAILABLE_TEXT.search(str(error))))


TRANSIENT = ("rate_limited", "unavailable")


class ProviderGuard:
    """Watches router calls for billing refusals, rate limits and provider
    outages.

    Use ``stamp()`` when a call is sent and ``note(call, stamp)`` when it comes
    back; ``check()`` before every send. A billing refusal stops at once. A
    judge whose last ``RATE_LIMIT_STREAK`` calls sent since the last pause all
    failed on a rate limit or an outage (5xx, timeout, lost connection) pauses
    new calls (``RATE_LIMIT_PAUSES_S``); calls in flight when a pause began do
    not count after it. Past the last pause it stops (``RouterRateLimited``,
    or ``RouterUnavailable`` when the last failures were outages).
    ``RATE_LIMIT_RESET_AFTER`` answered calls in a row give the pauses back,
    so a later, separate outage starts afresh.
    """

    def __init__(self, *, log: Callable[[str], None] | None = None,
                 sleep: Callable[[float], None] | None = None) -> None:
        self.pauses_s = tuple(RATE_LIMIT_PAUSES_S)
        self.log = log or (lambda text: None)
        self.sleep = sleep or time.sleep
        self.epoch = 0
        self.pauses_used = 0
        self.pauses_total = 0
        self.streak: dict[str, int] = {}
        self.answered_in_a_row = 0
        self.billing: str | None = None
        self.rate_limited_calls = 0
        self.unavailable_calls = 0
        self.last_kind: dict[str, str] = {}

    def stamp(self) -> int:
        return self.epoch

    def note(self, call: RouterCall, stamp: int) -> str:
        """``billing``, ``rate_limited``, ``unavailable``, ``error`` or ``ok``.
        Rate limits and outages are the ``TRANSIENT`` kinds: re-asked."""
        if is_billing_error(call.error):
            if self.billing is None:
                self.billing = f"{call.model_id}: {str(call.error)[:300]}"
            return "billing"
        kind = ("rate_limited" if is_rate_limited(call.error)
                else "unavailable" if is_unavailable(call.error) else None)
        if kind is not None:
            if kind == "rate_limited":
                self.rate_limited_calls += 1
            else:
                self.unavailable_calls += 1
            self.answered_in_a_row = 0
            if stamp == self.epoch:
                self.streak[call.model_id] = self.streak.get(call.model_id, 0) + 1
                self.last_kind[call.model_id] = kind
            return kind
        if call.error:
            return "error"
        self.streak[call.model_id] = 0
        self.answered_in_a_row += 1
        if self.pauses_used and self.answered_in_a_row >= RATE_LIMIT_RESET_AFTER:
            self.pauses_used = 0
        return "ok"

    def check(self) -> None:
        if self.billing is not None:
            raise RouterBilling(f"billing or permission refusal from {self.billing}; "
                                "stopping at once")
        limited = sorted(m for m, n in self.streak.items() if n >= RATE_LIMIT_STREAK)
        if not limited:
            return
        if self.pauses_used >= len(self.pauses_s):
            if all(self.last_kind.get(m) == "unavailable" for m in limited):
                raise RouterUnavailable(
                    f"{', '.join(limited)} kept failing with provider errors (unavailable, "
                    f"timeouts or lost connections) after {self.pauses_used} pause(s); "
                    "stopping before the next call")
            raise RouterRateLimited(
                f"{', '.join(limited)} kept failing on rate limits after "
                f"{self.pauses_used} pause(s); stopping before the next call")
        wait_s = self.pauses_s[self.pauses_used]
        self.pauses_used += 1
        self.pauses_total += 1
        self.log(f"rate limited or unavailable ({', '.join(limited)}): pausing new calls "
                 f"{wait_s:.0f} s "
                 f"(pause {self.pauses_used} of {len(self.pauses_s)})")
        self.sleep(wait_s)
        self.epoch += 1
        self.streak = {}


def lane_limit(router: Router, concurrency: int) -> int:
    """Calls one router may have in flight: ``concurrency`` for a hosted
    judge, ``registry.local_at_once`` at most for a local model."""
    from pipeline.providers.registry import local_at_once

    most = max(1, int(concurrency))
    return most if router_lane(router) is None else min(most, local_at_once())


def ask_stream(
    jobs: Sequence[tuple[Router, ImageRef | ImageGroup, Sequence[Question]]],
    *,
    concurrency: int = 4,
    before_submit: Callable[[], None] | None = None,
    max_lead: int | None = None,
    on_submit: Callable[[int], None] | None = None,
) -> Iterator[tuple[int, RouterCall]]:
    """Run router jobs in a rolling pool and yield ``(job index, call)`` as
    each call comes back.

    Every judge has its own lane: a hosted model keeps up to ``concurrency``
    calls in flight and a local model ``registry.local_at_once``, so a
    fast judge never waits behind a slow one. A lane submits its next job as
    soon as one of its calls returns; nothing waits for a whole block.

    A job with an :class:`ImageGroup` is one request for all of its images.

    ``jobs`` may be a list the caller appends to while it handles a yielded
    call (the next question on an image's path, say); new jobs are picked up
    before the next submit.

    ``before_submit`` runs before every submit (a budget check): when it
    raises, nothing more is submitted, the calls already in flight are still
    yielded (they may be billed), and then the exception is raised. The
    caller records each yielded call before the next submit, so the check
    sees the spend so far. A router that raises is handled the same way.
    ``on_submit(index)`` runs right after each job is sent.

    By default a fast judge runs ahead of a slow one. ``max_lead`` keeps the
    lanes in step: a lane sends a job only while it has sent fewer than
    ``max_lead`` more than every lane that still has jobs waiting, so a stop
    part way (a cap) leaves the judges with the same images answered. The
    total time is the slow judge's either way.
    """
    queues: dict[str, deque[int]] = {}
    sent: dict[str, int] = {}
    limits: dict[str, int] = {}
    inflight: dict[str, int] = {}
    cursor = 0

    def _take_new() -> None:
        nonlocal cursor
        while cursor < len(jobs):
            router = jobs[cursor][0]
            lane = str(router.model_id)
            if lane not in queues:
                queues[lane] = deque()
                limits[lane] = lane_limit(router, concurrency)
                inflight[lane] = 0
                sent[lane] = 0
            queues[lane].append(cursor)
            cursor += 1

    def _run(index: int) -> RouterCall:
        router, image, questions = jobs[index]
        call = (router.ask_group(image, *questions) if isinstance(image, ImageGroup)
                else router.ask(image, list(questions)))
        call.call_id = call.call_id or hashlib.sha256(
            f"{router.model_id}|{image.key}|{'|'.join(q.question_id for q in questions)}|"
            f"{time.time_ns()}|{index}".encode("utf-8")
        ).hexdigest()[:16]
        for member in call.members:
            member.call_id = call.call_id
        return call

    _take_new()
    if not queues:
        return
    futures: dict[Future[RouterCall], tuple[str, int]] = {}
    failure: BaseException | None = None
    # Threads are started only as needed; the lane limits decide what is in
    # flight. Room for the judges known now (at least four).
    workers = max(1, int(concurrency)) * max(4, len(queues)) + len(queues)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tree-router") as pool:

        def _in_step(lane: str) -> bool:
            if max_lead is None:
                return True
            others = [sent[o] for o, q in queues.items() if o != lane and q]
            return not others or sent[lane] < min(others) + max(1, int(max_lead))

        def _fill() -> None:
            nonlocal failure
            _take_new()
            # Round-robin over the lanes, one submit at a time. Without
            # max_lead a faster judge still sends more over time.
            while failure is None:
                moved = False
                for lane, queue in queues.items():
                    if not queue or inflight[lane] >= limits[lane] or not _in_step(lane):
                        continue
                    if before_submit is not None:
                        try:
                            before_submit()
                        except BaseException as exc:  # noqa: BLE001 - re-raised below
                            failure = exc
                            return
                    index = queue.popleft()
                    inflight[lane] += 1
                    sent[lane] += 1
                    futures[pool.submit(_run, index)] = (lane, index)
                    if on_submit is not None:
                        on_submit(index)
                    moved = True
                if not moved:
                    return

        _fill()
        while futures:
            done, _ = wait(list(futures), return_when=FIRST_COMPLETED)
            for future in done:
                lane, index = futures.pop(future)
                inflight[lane] -= 1
                try:
                    call = future.result()
                except BaseException as exc:  # noqa: BLE001 - re-raised below
                    if failure is None:
                        failure = exc
                    continue
                yield index, call
            _fill()
    if failure is not None:
        raise failure


def ask_many(
    jobs: Sequence[tuple[Router, ImageRef, Sequence[Question]]],
    *,
    concurrency: int = 4,
) -> list[RouterCall]:
    """Run router jobs (see ``ask_stream``); results come back in job order.

    Each hosted judge keeps up to ``concurrency`` calls in flight, each local
    model ``registry.local_at_once``, all lanes side by side.
    """
    results: list[RouterCall | None] = [None] * len(jobs)
    for index, call in ask_stream(jobs, concurrency=concurrency):
        results[index] = call
    return [call for call in results if call is not None]


def answers_by_pair(
    store: AnswerStore, images: Iterable[ImageRef], model_ids: Iterable[str]
) -> dict[tuple[str, str], Mapping[str, str]]:
    """``{(image_id, model_id): {question_id: answer}}`` view of the store."""
    models = list(model_ids)
    return {
        (image.image_id, model_id): store.answers_for(image.key, model_id)
        for image in images
        for model_id in models
    }


__all__ = [
    "Answer",
    "AnswerStore",
    "DECISIONS_MODELS",
    "DECISIONS_PREFIX",
    "DECISIONS_YES_THRESHOLD",
    "DecisionsRouter",
    "GEMINI_DECISIONS_SAFETY_CODES",
    "GeminiDecisionsError",
    "GeminiDecisionsRouter",
    "FakeRouter",
    "ImageGroup",
    "ImageRef",
    "Question",
    "RegistryRouter",
    "Router",
    "RouterCall",
    "ROUTER_RESPONSE_SCHEMA",
    "ROUTER_SYSTEM_PROMPT",
    "ROUTER_USER_INSTRUCTIONS",
    "answers_by_pair",
    "ProviderGuard",
    "RouterBilling",
    "RouterRateLimited",
    "RouterUnavailable",
    "TRANSIENT",
    "ask_many",
    "is_billing_error",
    "is_rate_limited",
    "is_unavailable",
    "provider_error_text",
    "ask_stream",
    "build_router",
    "known_router_ids",
    "parse_router_answers",
    "render_questions_block",
    "lane_limit",
    "router_lane",
    "router_ontology",
    "valid_digit_answer",
]
