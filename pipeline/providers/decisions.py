"""One-question calls to the Decisions APIs, for zero-shot baselines.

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

The tree routers in :mod:`pipeline.tree.answers` walk a tree's yes/no
questions; this module asks ONE question with no policy, tree or examples,
which is the "out of the box" baseline the tree and the knowledge graph have
to beat. A call never raises on a provider failure: it returns a
:class:`DecisionResult` with ``error`` set, and ``billing`` True when the
provider refused for money or access (the caller stops at once).
"""
from __future__ import annotations

import base64
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.providers.base import is_billing_refusal
from pipeline.providers.kg_label import GENAI_QUESTION, MNIST_QUESTION

# Prices and endpoints. A cache multiplier is an assumption where the
# provider's page gives no rate (same as RUSH's chat pricing for OpenAI).
# A picture with a longest edge below ``min_image_edge`` is enlarged first. Luna
# reads digits best at 56 pixels here, larger ones worse (docs/image-size.md).
DECISIONS_APIS: dict[str, dict[str, Any]] = {
    "decisions/gpt-6-luna": {
        "provider": "openai",
        "model": "gpt-6-luna",
        "input_per_mtok": 0.10,
        "cached_input_multiplier": 0.10,
        "cache_write_multiplier": 1.25,
        "min_image_edge": 56,
    },
    "decisions/gemini-decision-2": {
        "provider": "gemini",
        "model": "gemini-decision-2",
        "input_per_mtok": 0.10,
        "cached_input_multiplier": 1.0,
        "cache_write_multiplier": 1.0,
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/decisions",
        "min_image_edge": 0,
    },
}
TIMEOUT_S = 120.0
RETRIES = 6  # After the first attempt. They bridge about 20 seconds without a connection.
INPUT_TEXT = "Look at the image and answer the question."
YES, NO = "yes", "no"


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
    """Asks one question about one image through a Decisions API."""

    def __init__(self, api: str, *, client: Any | None = None, api_key: str | None = None,
                 sleep: Any = time.sleep) -> None:
        if api not in DECISIONS_APIS:
            raise KeyError(f"unknown Decisions API {api!r}; known: {sorted(DECISIONS_APIS)}")
        self.api = api
        self.spec = DECISIONS_APIS[api]
        self.provider = self.spec["provider"]
        self._client = client
        self._api_key = api_key
        self._lock = threading.Lock()
        self._sleep = sleep

    # -- clients ----------------------------------------------------------
    def _ensure_client(self) -> Any:
        with self._lock:
            if self._client is None:
                from pipeline.providers import auth

                if self.provider == "openai":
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
        b64 = base64.b64encode(data).decode("ascii")
        if self.provider == "openai":
            if question.kind == "yes_no":
                q: dict[str, Any] = {"type": "predicate", "name": question.name,
                                     "instructions": question.instructions}
            else:
                q = {"type": "choice", "name": question.name,
                     "instructions": question.instructions,
                     "choices": [{"value": v, "description": d} for v, d in question.choices]}
            return {
                "model": self.spec["model"],
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": INPUT_TEXT},
                    {"type": "input_image", "image_url": f"data:{mime_type};base64,{b64}"},
                ]}],
                "questions": [q],
            }
        if question.kind == "yes_no":
            gq: dict[str, Any] = {"type": "noul", "instructions": question.instructions}
        else:
            gq = {"type": "choice", "instructions": question.instructions,
                  "criteria": {v: d for v, d in question.choices}}
        return {
            "model": self.spec["model"],
            "input": [{"type": "text", "text": INPUT_TEXT},
                      {"type": "image", "data": b64, "mime_type": mime_type}],
            "questions": {question.name: gq},
        }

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
        if self.provider == "openai":  # the SDK retries (max_retries=RETRIES)
            attempts["n"] += 1
            return self._send(payload)
        from pipeline.providers.gemini_client import GeminiClient
        from pipeline.providers.retries import RetryPolicy, retry_call

        def _counted() -> Any:
            attempts["n"] += 1
            return self._send(payload)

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
        if tokens is None:
            return None
        total = int(tokens)
        c = min(max(0, int(cached or 0)), total)
        w = min(max(0, int(written or 0)), total - c)
        weighted = ((total - c - w) + c * self.spec["cached_input_multiplier"]
                    + w * self.spec["cache_write_multiplier"])
        return self.spec["input_per_mtok"] * weighted / 1_000_000

    def ask(self, image_path: Path, question: DecisionQuestion, *,
            max_image_size: tuple[int, int] = (1024, 1024)) -> DecisionResult:
        from pipeline.labeling.image_prep import prepare_image_for_labeling

        attempts = {"n": 0}
        start = time.monotonic()
        try:
            prepared = prepare_image_for_labeling(image_path, max_size=max_image_size,
                                                  min_edge=self.spec["min_image_edge"])
            payload = self.build_payload(prepared.bytes_, prepared.mime_type, question)
            body = self._send_with_retries(payload, attempts)
        except BaseException as exc:  # noqa: BLE001 - a call never raises
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            billing = is_billing_refusal(exc)
            if isinstance(exc, DecisionsHTTPError) and exc.error_code in SAFETY_CODES:
                error = f"safety_block:{exc.error_code}"
            else:
                error = (f"provider_error:{type(exc).__name__}:"
                         f"{'billing_refusal:' if billing else ''}{str(exc)[:200]}")
            return DecisionResult(api=self.api, latency_ms=int((time.monotonic() - start) * 1000),
                                  attempts=max(1, attempts["n"]), error=error, billing=billing)
        result = self._parse(body, question)
        tokens, cached, written = self._usage(body)
        result.input_tokens, result.cached_tokens, result.cache_write_tokens = tokens, cached, written
        result.cost_usd = self.cost_for(tokens, cached, written)
        result.latency_ms = int((time.monotonic() - start) * 1000)
        result.attempts = max(1, attempts["n"])
        return result


# Google answers a safety block with HTTP 400 and one of these codes.
SAFETY_CODES = frozenset({"safety", "prohibited_content", "blocklist", "image_safety",
                          "content_blocked"})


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
    "SAFETY_CODES",
    "zero_shot_question",
]
