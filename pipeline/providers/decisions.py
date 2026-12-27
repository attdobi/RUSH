"""Calls to the Decisions APIs.

A Decisions API takes an image and a set of typed questions and returns a
probability for each answer instead of written text. Two services offer one:

* OpenAI ``POST /v1/decisions`` (model ``gpt-6-luna``, the only model as of
  2026-12-21): ``predicate`` questions return ``probability`` (P(true));
  ``choice`` questions take ``choices: [{value, description}]`` and return
  ``choice``, ``probabilities: [{value, probability}]`` and ``confidence``.
  Shared input is cached by default; cache writes are charged.
* Google ``POST /v1beta/decisions`` (model ``gemini-decision-2``): ``noul``
  questions return ``noul`` (P(yes)) and ``confidence`` = max(p, 1 - p);
  ``choice`` questions take ``criteria: {option: description}`` and return
  ``choice``, ``probabilities: {option: p}`` and ``confidence`` (the winning
  probability). No caching. Options are evaluated in UTF-8 byte order.

Both bill input only, at $0.10 per 1M tokens (checked 2026-12-21:
developers.openai.com/api/docs/guides/decisions,
aistudio.google.com/docs/decisions-api).

An open model on a server of our own that speaks OpenAI's format answers in the
same way, at no price: ``decisions/local/<name>`` (:data:`LOCAL_URL_VAR`).

The tree routers in :mod:`pipeline.tree.answers` walk a tree's yes/no
questions. :meth:`DecisionsClient.ask` asks ONE question about one image, which
is the "out of the box" baseline the tree and the knowledge graph have to beat.
It never raises on a provider failure: it returns a :class:`DecisionResult` with
``error`` set, and ``billing`` True when the provider refused for money or access
(the caller stops at once). :mod:`pipeline.providers.decisions_labeler` lets such
a model be the judge that a knowledge graph grows with. It builds its requests
with :meth:`DecisionsClient.build_request`.
"""
from __future__ import annotations

import base64
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from pipeline.providers.base import is_billing_refusal
from pipeline.providers.kg_label import GENAI_QUESTION, MNIST_QUESTION
from pipeline.providers.retries import OwnServer, RetryPolicy, retry_call

# Prices and endpoints. A cache multiplier is an assumption where the
# provider's page gives no rate (same as RUSH's chat pricing for OpenAI).
DECISIONS_APIS: dict[str, dict[str, Any]] = {
    "decisions/gpt-6-luna": {
        "provider": "openai",
        "model": "gpt-6-luna",
        "input_per_mtok": 0.10,
        "cached_input_multiplier": 0.10,
        "cache_write_multiplier": 1.25,
        # A question can hold an image of its own, so one request can ask about many images.
        # Google: "Media can't go inside instructions".
        "pictures_in_questions": True,
    },
    "decisions/gemini-decision-2": {
        "provider": "gemini",
        "model": "gemini-decision-2",
        "input_per_mtok": 0.10,
        "cached_input_multiplier": 1.0,
        "cache_write_multiplier": 1.0,
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/decisions",
    },
}
# An open model, by the name it has on a server of our own. The server speaks OpenAI's format, as LM Studio
# does (lmstudio.ai/docs/developer/openai-compat/decisions). The variable holds one address for all of
# these models, or one for each graphics card: ``name=http://127.0.0.1:8001/v1,name=http://127.0.0.1:8002/v1``.
LOCAL_PREFIX = "decisions/local/"
LOCAL_URL_VAR = "RUSH_LOCAL_DECISIONS_URL"
DEFAULT_LOCAL_URL = "http://127.0.0.1:1234/v1"
MOST_QUESTIONS = 400  # In one request to OpenAI. Google takes 1,000.
TIMEOUT_S = 120.0
RETRIES = 6  # After the first attempt. They bridge about 20 seconds without a connection.
INPUT_TEXT = "Look at the image and answer the question."
YES, NO = "yes", "no"
# Why a reply holds no usable answer to a question (``DecisionResult.error``).
NO_ANSWER = ("refusal", "missing_answer", "duplicate_answer", "invalid_answers", "invalid_answer_type",
             "invalid_choice", "invalid_confidence", "invalid_probability", "invalid_probabilities",
             "ambiguous_choice")
# A part of a request: words, or a picture with its media type.
Part = str | tuple[bytes, str]


def is_decision_model(model_id: str) -> bool:
    """Whether this model gives a probability for each answer, and no words."""
    return model_id in DECISIONS_APIS or (model_id.startswith(LOCAL_PREFIX) and model_id != LOCAL_PREFIX)


def gives_reasons(models: Iterable[str]) -> bool:
    """Whether one of these judges explains its answers. Decisions models do not."""
    return any(not is_decision_model(name) for model in models if (name := model.strip()))


def spec_of(api: str) -> dict[str, Any]:
    """What is known about a Decisions model. One on a server of our own costs nothing."""
    if api in DECISIONS_APIS:
        return DECISIONS_APIS[api]
    if not is_decision_model(api):
        raise KeyError(f"unknown Decisions API {api!r}; known: {sorted(DECISIONS_APIS)} and {LOCAL_PREFIX}<name>")
    return {"provider": "openai", "model": api.removeprefix(LOCAL_PREFIX), "input_per_mtok": 0.0,
            "cached_input_multiplier": 1.0, "cache_write_multiplier": 1.0}


def takes_several_images(api: str) -> bool:
    """Whether one request can ask about several images, each in a question of its own."""
    return bool(spec_of(api).get("pictures_in_questions"))


def local_url(name: str) -> str:
    """The address of the server with this open model."""
    said = os.environ.get(LOCAL_URL_VAR, "").strip() or DEFAULT_LOCAL_URL
    if "=" not in said.partition("://")[0]:
        return said
    urls = {key.strip(): url.strip() for key, _, url in (one.partition("=") for one in said.split(","))}
    if not urls.get(name):
        raise KeyError(f"{LOCAL_URL_VAR} names no address for {name!r}")
    return urls[name]


@dataclass(frozen=True)
class DecisionQuestion:
    """One question. ``kind`` is ``yes_no`` or ``choice``; a choice lists
    ``(value, description)`` pairs."""

    name: str
    kind: str
    instructions: str
    choices: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("yes_no", "choice"):
            raise ValueError(f"unknown question kind {self.kind!r}")
        if self.kind == "choice" and len(self.choices) < 2:
            raise ValueError("a choice question needs at least two choices")
        if self.kind == "choice":
            if any(not isinstance(v, str) or not v.strip() for v in self.options):
                raise ValueError("choice values must be nonempty strings")
            if len(set(self.options)) != len(self.options):
                raise ValueError("choice values must be unique")

    @property
    def options(self) -> tuple[str, ...]:
        return (YES, NO) if self.kind == "yes_no" else tuple(v for v, _ in self.choices)


@dataclass
class DecisionResult:
    """Probabilities over the question's options (yes/no or the choices)."""

    api: str
    probabilities: dict[str, float] = field(default_factory=dict)
    top: str | None = None
    confidence: float | None = None
    input_tokens: int | None = None
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: int = 0
    attempts: int = 1
    error: str | None = None
    billing: bool = False
    # Keep the API's explicit choice separate from the prediction used for scoring.
    # In particular, a malformed distribution can still carry a choice for audit.
    provider_choice: str | None = None
    confidence_source: str | None = None  # "provider" or "derived" from P(yes)


class DecisionsHTTPError(Exception):
    """A non-2xx reply from Google's endpoint. Carries the HTTP status as
    ``status_code``/``code``, Google's status name as ``status`` and the JSON
    body as ``body``/``details`` (what ``is_billing_refusal`` and the Gemini
    client's retry helpers read)."""

    def __init__(self, status_code: int, body: Any, text: str,
                 headers: Mapping[str, str] | None = None) -> None:
        self.status_code = int(status_code)
        self.code = int(status_code)
        self.body = body if isinstance(body, dict) else None
        self.details = self.body
        self.headers = {str(k).lower(): str(v) for k, v in dict(headers or {}).items()}
        err = self.body.get("error") if isinstance(self.body, dict) else None
        err = err if isinstance(err, dict) else {}
        self.error_code = err.get("code") if isinstance(err.get("code"), str) else ""
        self.status = str(err.get("status") or "") or None
        super().__init__(f"HTTP {self.status_code} {self.status or self.error_code}: "
                         f"{err.get('message') or text}"[:600])

    @property
    def retry_after(self) -> float | None:
        try:
            value = self.headers.get("retry-after")
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _probability(value: Any) -> float | None:
    """Accept finite JSON numbers in [0, 1]. Booleans are not probabilities."""
    if type(value) in (int, float) and 0 <= value <= 1:
        return float(value)
    return None


def _distribution(raw: Any, options: tuple[str, ...]) -> dict[str, float] | None:
    """Validate every requested option, preserving the provider's rounded values."""
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, (list, tuple)):
        items = ((_field(x, "value"), _field(x, "probability")) for x in raw)
    else:
        return None
    probs: dict[str, float] = {}
    for value, score in items:
        p = _probability(score)
        if not isinstance(value, str) or value not in options or value in probs or p is None:
            return None
        probs[value] = p
    if len(probs) != len(options):
        return None
    # A reported probability can be rounded to two decimals. Do not renormalize.
    tolerance = min(0.05, len(probs) * 0.005) + 1e-9
    if not math.isclose(math.fsum(probs.values()), 1.0, abs_tol=tolerance):
        return None
    return probs


class DecisionsClient:
    """Asks questions about images through a Decisions API."""

    def __init__(self, api: str, *, client: Any | None = None, api_key: str | None = None,
                 sleep: Any = time.sleep) -> None:
        self.api = api
        self.spec = spec_of(api)
        self.provider = self.spec["provider"]
        self.local = api.startswith(LOCAL_PREFIX)
        self._url = local_url(self.spec["model"]) if self.local else None
        self._client = client
        self._api_key = api_key
        self._lock = threading.Lock()
        self._sleep = sleep
        self._server = OwnServer()

    # -- clients ----------------------------------------------------------
    def _ensure_client(self) -> Any:
        with self._lock:
            if self._client is None:
                from pipeline.providers import auth

                if self.local:
                    import httpx
                    from openai import OpenAI  # type: ignore[import-not-found]

                    from pipeline.providers.registry import local_request_timeout_s

                    # A server of our own never gets the key of a paid service (see ``auth``).
                    self._client = OpenAI(
                        api_key=(auth.get_secret(auth.LOCAL_API_KEY_VAR, required=False)
                                 or auth.LOCAL_API_KEY_PLACEHOLDER),
                        base_url=self._url, max_retries=0,
                        timeout=httpx.Timeout(local_request_timeout_s(), connect=OwnServer.CONNECT_S))
                elif self.provider == "openai":
                    from openai import OpenAI  # type: ignore[import-not-found]

                    self._client = OpenAI(api_key=auth.get_secret(auth.OPENAI_API_KEY_VAR),
                                          timeout=TIMEOUT_S, max_retries=RETRIES)
                else:
                    import httpx

                    self._client = httpx.Client(timeout=TIMEOUT_S)
            if self.provider == "gemini" and self._api_key is None:
                from pipeline.providers import auth

                self._api_key = auth.get_secret(auth.GEMINI_API_KEY_VAR)
            return self._client

    # -- payloads ---------------------------------------------------------
    def build_payload(self, data: bytes, mime_type: str, question: DecisionQuestion) -> dict[str, Any]:
        return self.build_request([INPUT_TEXT], [question], image=(data, mime_type))

    def build_request(self, shared: Sequence[Part], questions: Sequence[DecisionQuestion], *,
                      image: tuple[bytes, str] | None = None, own: Sequence[tuple[bytes, str]] = (),
                      cache_key: str | None = None) -> dict[str, Any]:
        """One request: what comes first in every request of a run, then the image, then the questions.

        ``own`` gives each question an image of its own instead, in front of its words.
        ``cache_key`` has OpenAI keep ``shared`` from one request to the next, and nothing behind it.
        """
        if not 1 <= len(questions) <= MOST_QUESTIONS:
            raise ValueError(f"one request holds 1 to {MOST_QUESTIONS} questions, not {len(questions)}")
        if own and not self.spec.get("pictures_in_questions"):
            raise ValueError(f"{self.api} takes no image inside a question")
        # Google joins neighboring texts without a space, so they go out as one.
        parts: list[Part] = []
        for part in shared:
            if parts and isinstance(part, str) and isinstance(parts[-1], str):
                parts[-1] += "\n\n" + part
            else:
                parts.append(part)
        blocks = [self._block(part) for part in [*parts, *([image] if image else [])]]
        if self.provider == "gemini":
            return {"model": self.spec["model"], "input": blocks,
                    "questions": {q.name: self._question(q) for q in questions}}
        asked = [self._question(q) for q in questions]
        for question, picture in zip(asked, own, strict=True) if own else ():
            question["instructions"] = [self._block(picture), self._block(question["instructions"])]
        payload = {"model": self.spec["model"], "input": [{"role": "user", "content": blocks}], "questions": asked}
        if cache_key and not self.local:
            # Without a mark OpenAI keeps the input up to its end. With another image behind the same examples,
            # every request would then be charged as new, at 1.25 times the price.
            # https://developers.openai.com/api/docs/guides/prompt-caching
            blocks[len(parts) - 1]["prompt_cache_breakpoint"] = {"mode": "explicit"}
            payload.update(prompt_cache_key=cache_key, prompt_cache_options={"mode": "explicit"})
        return payload

    def _block(self, part: Part) -> dict[str, Any]:
        openai = self.provider == "openai"
        if isinstance(part, str):
            return {"type": "input_text" if openai else "text", "text": part}
        data, mime_type = part
        b64 = base64.b64encode(data).decode("ascii")
        return ({"type": "input_image", "image_url": f"data:{mime_type};base64,{b64}"} if openai
                else {"type": "image", "data": b64, "mime_type": mime_type})

    def _question(self, question: DecisionQuestion) -> dict[str, Any]:
        if self.provider == "openai":
            if question.kind == "yes_no":
                return {"type": "predicate", "name": question.name, "instructions": question.instructions}
            return {"type": "choice", "name": question.name, "instructions": question.instructions,
                    "choices": [{"value": v, "description": d} for v, d in question.choices]}
        if question.kind == "yes_no":
            return {"type": "noul", "instructions": question.instructions}
        return {"type": "choice", "instructions": question.instructions, "criteria": dict(question.choices)}

    # -- transport --------------------------------------------------------
    def _send(self, payload: dict[str, Any]) -> Any:
        client = self._ensure_client()
        if self.provider == "openai":
            resource = getattr(client, "decisions", None)
            if resource is not None and hasattr(resource, "create"):
                return resource.create(**payload)
            return client.post("/decisions", body=payload, cast_to=object)
        response = client.post(self.spec["endpoint"], json=payload, headers={
            "Content-Type": "application/json", "x-goog-api-key": str(self._api_key or "")})
        status = int(getattr(response, "status_code", 0) or 0)
        try:
            body = response.json()
        except Exception:  # noqa: BLE001 - an HTML error page or an empty body
            body = None
        if not 200 <= status < 300:
            raise DecisionsHTTPError(status, body, str(getattr(response, "text", ""))[:300],
                                     getattr(response, "headers", None))
        if not isinstance(body, dict):
            raise DecisionsHTTPError(502, None, "reply is not a JSON object")
        return body

    def _send_with_retries(self, payload: dict[str, Any], attempts: dict[str, int]) -> Any:
        if self.provider == "openai" and not self.local:  # the SDK retries (max_retries=RETRIES)
            attempts["n"] += 1
            return self._send(payload)
        from pipeline.providers.gemini_client import GeminiClient

        def _counted() -> Any:
            attempts["n"] += 1
            return self._send(payload)

        if self.local:
            return self._server.call(_counted, is_retryable=_worth_another_try, sleep=self._sleep,
                                     label="local.decisions")
        return retry_call(_counted, is_retryable=GeminiClient._is_retryable,  # noqa: SLF001
                          extract_retry_after=GeminiClient._retry_after,  # noqa: SLF001
                          policy=RetryPolicy(max_attempts=1 + RETRIES, cap_delay_s=20.0),
                          sleep=self._sleep, label="gemini.decisions")

    # -- reading ----------------------------------------------------------
    def _parse(self, body: Any, question: DecisionQuestion) -> DecisionResult:
        answers = _field(body, "answers")
        if answers is None:
            return DecisionResult(self.api, error="missing_answer")
        if self.provider == "openai":
            if not isinstance(answers, (list, tuple)):
                return DecisionResult(self.api, error="invalid_answers")
            matches = [item for item in answers if _field(item, "name") == question.name]
            if len(matches) > 1:
                return DecisionResult(self.api, error="duplicate_answer")
            entry = matches[0] if matches else None
        else:
            if not isinstance(answers, dict):
                return DecisionResult(self.api, error="invalid_answers")
            entry = answers.get(question.name)
        if entry is None:
            return DecisionResult(self.api, error="missing_answer")
        kind = _field(entry, "type")
        if kind == "refusal":
            return DecisionResult(self.api, error="refusal")
        choice = _field(entry, "choice") if kind == "choice" else None
        if choice is not None and choice not in question.options:
            return DecisionResult(self.api, error="invalid_choice")
        raw_confidence = _field(entry, "confidence")
        conf = _probability(raw_confidence)
        if raw_confidence is not None and conf is None:
            return DecisionResult(self.api, provider_choice=choice, error="invalid_confidence")
        if question.kind == "yes_no":
            expected = "predicate" if self.provider == "openai" else "noul"
            if kind != expected:
                return DecisionResult(self.api, error="invalid_answer_type")
            p = _probability(_field(entry, "probability" if expected == "predicate" else "noul"))
            if p is None:
                return DecisionResult(self.api, error="invalid_probability")
            return DecisionResult(
                self.api, probabilities={YES: p, NO: 1.0 - p}, top=YES if p >= 0.5 else NO,
                confidence=conf if conf is not None else max(p, 1.0 - p),
                confidence_source="provider" if conf is not None else "derived",
            )
        if kind != "choice":
            return DecisionResult(self.api, error="invalid_answer_type")
        probs = _distribution(_field(entry, "probabilities"), question.options)
        if probs is None:
            return DecisionResult(self.api, provider_choice=choice, error="invalid_probabilities")
        # The service can choose between options whose displayed scores tie.
        # Never use the JSON key order as a tie breaker.
        top = choice
        if top is None:
            best = max(probs.values())
            if list(probs.values()).count(best) != 1:
                return DecisionResult(self.api, error="ambiguous_choice")
            top = max(probs, key=probs.__getitem__)
        return DecisionResult(
            self.api, probabilities=probs, provider_choice=choice, top=top,
            confidence=conf, confidence_source="provider" if conf is not None else None,
        )

    def _usage(self, body: Any) -> tuple[int | None, int | None, int | None]:
        usage = _field(body, "usage")
        if usage is None:
            return None, None, None
        if self.provider == "openai":
            details = _field(usage, "input_tokens_details")
            tokens = _field(usage, "input_tokens")
            cached = _field(details, "cached_tokens")
            written = _field(details, "cache_write_tokens")
        else:
            tokens = _field(usage, "total_input_tokens")
            cached = written = 0
        # Missing or inconsistent usage is unpriced. Do not truncate fractions
        # or let a negative count reduce the ledger.
        if any(type(n) is not int or not 0 <= n < 2**63 for n in (tokens, cached, written) if n is not None):
            return None, None, None
        if not tokens or (cached or 0) + (written or 0) > tokens:
            return None, None, None
        return tokens, cached, written

    def cost_for(self, tokens: int | None, cached: int | None, written: int | None) -> float | None:
        if not self.spec["input_per_mtok"]:
            return 0.0
        if tokens is None:
            return None
        total = int(tokens)
        c = min(max(0, int(cached or 0)), total)
        w = min(max(0, int(written or 0)), total - c)
        weighted = ((total - c - w) + c * self.spec["cached_input_multiplier"]
                    + w * self.spec["cache_write_multiplier"])
        return self.spec["input_per_mtok"] * weighted / 1_000_000

    def ask_all(self, payload: dict[str, Any], questions: Sequence[DecisionQuestion],
                attempts: dict[str, int]) -> list[DecisionResult]:
        """The answer to every question of one request, in their order. Raises when no reply came.

        Each result carries the tokens, the cost and the time of the whole request. ``attempts["n"]``
        counts the tries, also those of a request that ends in an error.
        """
        start = time.monotonic()
        body = self._send_with_retries(payload, attempts)
        latency_ms = int((time.monotonic() - start) * 1000)
        tokens, cached, written = self._usage(body)
        results = [self._parse(body, question) for question in questions]
        for result in results:
            result.input_tokens, result.cached_tokens, result.cache_write_tokens = tokens, cached, written
            result.cost_usd = self.cost_for(tokens, cached, written)
            result.latency_ms, result.attempts = latency_ms, max(1, attempts["n"])
        return results

    def ask(self, image_path: Path, question: DecisionQuestion, *,
            max_image_size: tuple[int, int] = (1024, 1024)) -> DecisionResult:
        from pipeline.labeling.image_prep import prepare_image_for_labeling

        attempts = {"n": 0}
        start = time.monotonic()
        try:
            prepared = prepare_image_for_labeling(image_path, max_size=max_image_size)
            payload = self.build_payload(prepared.bytes_, prepared.mime_type, question)
            (result,) = self.ask_all(payload, [question], attempts)
        except BaseException as exc:  # noqa: BLE001 - a call never raises
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            billing = is_billing_refusal(exc)
            if blocked := safety_code(exc):
                error = f"safety_block:{blocked}"
            else:
                error = (f"provider_error:{type(exc).__name__}:"
                         f"{'billing_refusal:' if billing else ''}{str(exc)[:200]}")
            return DecisionResult(api=self.api, latency_ms=int((time.monotonic() - start) * 1000),
                                  attempts=max(1, attempts["n"]), error=error, billing=billing)
        result.latency_ms = int((time.monotonic() - start) * 1000)
        return result


# Google answers a safety block with HTTP 400 and one of these codes.
SAFETY_CODES = frozenset({"safety", "prohibited_content", "blocklist", "image_safety",
                          "content_blocked"})


def safety_code(exc: BaseException) -> str | None:
    """Google's name for the reason when a safety filter refused the request."""
    code = exc.error_code if isinstance(exc, DecisionsHTTPError) else None
    return code if code in SAFETY_CODES else None


def _worth_another_try(exc: BaseException) -> bool:
    """A server of our own that is just starting, or busy. One that was too slow would be so again."""
    from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

    return (isinstance(exc, (APIConnectionError, InternalServerError, RateLimitError))
            and not isinstance(exc, APITimeoutError))


def zero_shot_question(area_classes: Sequence[str], positive_class: str | None) -> DecisionQuestion:
    """The question the judges get before any rule, word for word: one yes/no
    question for a binary area, one choice over the classes otherwise (MNIST digits)."""
    if positive_class == "flag":
        from pipeline.experiment.start_flag import QUESTION

        return DecisionQuestion(name="is_flagged", kind="yes_no", instructions=QUESTION)
    if positive_class is not None:
        return DecisionQuestion(name="is_ai_generated", kind="yes_no", instructions=GENAI_QUESTION)
    names = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
             "6": "six", "7": "seven", "8": "eight", "9": "nine"}
    return DecisionQuestion(
        name="digit", kind="choice", instructions=MNIST_QUESTION,
        choices=tuple((c, f"The digit {c} ({names.get(c, c)})") for c in area_classes))


__all__ = [
    "DECISIONS_APIS",
    "DecisionQuestion",
    "DecisionResult",
    "DecisionsClient",
    "DecisionsHTTPError",
    "INPUT_TEXT",
    "LOCAL_PREFIX",
    "LOCAL_URL_VAR",
    "NO_ANSWER",
    "SAFETY_CODES",
    "gives_reasons",
    "is_decision_model",
    "safety_code",
    "spec_of",
    "takes_several_images",
    "zero_shot_question",
]
