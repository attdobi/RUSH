"""Provider-agnostic types for LLM labeling.

This module defines the in-process contracts that flow between the runner
(X2) and provider clients (X1). The data classes here are intentionally
plain dataclasses — no Pydantic — so they're cheap to construct in tight
loops and trivial to serialize for persistence.

Three things every concrete client owes us:

1. Subclass :class:`LabelClient` and implement :meth:`LabelClient.label`.
2. Route every image through
   :func:`pipeline.labeling.image_prep.prepare_image_for_labeling` and
   propagate the resulting metadata into the :class:`LabelResponse` so X2
   can persist it per vote.
3. Strip image bytes from any persisted ``raw_provider_payload`` (use
   :func:`strip_image_bytes`); we never want base64 blobs landing in JSONL.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

# Sentinel used in place of base64 image content in persisted payloads.
IMAGE_OMITTED_SENTINEL: Final[str] = "<image-bytes-omitted>"

# Heuristic: any string that looks like a long base64 blob. We don't want to
# false-positive on short identifiers, but we also don't want to miss image
# payloads that providers nest under arbitrary keys. 256 chars is comfortably
# below even the smallest 1024² JPEG (~30 KB base64).
_BASE64ISH_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9+/=_\-\s]{256,}$")
_DATA_URL_RE: Final[re.Pattern[str]] = re.compile(r"^data:image/[^;]+;base64,", re.IGNORECASE)


class ProviderError(RuntimeError):
    """Permanent (non-retryable) provider failure.

    Raised by clients when they decide an error is terminal. Messages must
    NEVER include API keys or full base64 image bytes.
    """


class ProviderRateLimitError(ProviderError):
    """Retryable rate-limit / 429 error.

    The optional ``retry_after_s`` mirrors the provider's ``Retry-After``
    header in seconds; the retry helper honors it when present.
    """

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s: float | None = retry_after_s


# A refusal for money or access (out of credit, billing off, a bad key) will
# not go away on a quick retry and must stop a paid run: Attila asked to hear
# straight away if a provider's billing fails. Marked in a judge's error text
# so a driver can see it in the stored votes.
BILLING_REFUSAL_MARK: Final = "billing_refusal"
# Prepaid credit is used up. An account that tops itself up has credit again
# within minutes, so ``retries.wait_for_credit`` waits for that before the run
# stops. OpenAI and Gemini send this as a 429, which alone reads as a rate limit.
_OUT_OF_CREDIT: Final = (
    "insufficient_quota", "credit_balance_exhausted", "no credits remaining",
    "credit balance is too low", "prepayment credits are depleted",
)
_BILLING_CODES: Final = frozenset({
    "insufficient_quota", "credit_balance_exhausted", "billing_not_active",
    "billing_hard_limit_reached", "invalid_api_key", "account_deactivated",
})
_BILLING_TEXT: Final = (
    *_OUT_OF_CREDIT, "billing_not_active", "billing_hard_limit_reached",
    "billing account", "billing is disabled",
    "billing has not been enabled", "api key not valid", "invalid_api_key",
    "incorrect api key",
)
_BILLING_STATUS_NAMES: Final = ("permission_denied", "unauthenticated")


def _codes(exc: BaseException) -> list[str]:
    """The codes, types and status names on an SDK's error and in its body."""
    codes: list[str] = []
    for attr in ("code", "type", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, str):
            codes.append(value.lower())
    body = getattr(exc, "body", None)
    if body is None:
        body = getattr(exc, "details", None)  # google-genai keeps the JSON here
    if isinstance(body, dict):
        err = body.get("error") if isinstance(body.get("error"), dict) else body
        for key in ("code", "type", "status"):
            value = err.get(key) if isinstance(err, dict) else None
            if isinstance(value, str):
                codes.append(value.lower())
    return codes


def is_out_of_credit(exc: BaseException) -> bool:
    """True when the account has no prepaid credit left. A bad key or a set limit is something else."""
    said = [str(exc).lower(), *_codes(exc)]
    return any(sign in text for text in said for sign in _OUT_OF_CREDIT)


def is_billing_refusal(exc: BaseException) -> bool:
    """True when ``exc`` is a provider refusing for money or access.

    Reads the structured code first (OpenAI sends ``insufficient_quota`` as a
    429, so the status alone would read as a rate limit), then HTTP 401, 402
    and 403, then the error text. A plain 429 is never a billing refusal here,
    even when its text mentions quota: Gemini words its rate limits that way.
    """
    codes = _codes(exc)
    if any(c in _BILLING_CODES for c in codes) or is_out_of_credit(exc):
        return True
    status = (getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
              or getattr(exc, "code", None))
    if isinstance(status, int) and status in (401, 402, 403):
        return True
    if any(name in c for c in codes for name in _BILLING_STATUS_NAMES):
        return True
    text = str(exc).lower()
    return status != 429 and any(t in text for t in _BILLING_TEXT)


def provider_error_text(exc: BaseException) -> str:
    """``provider_error:<Type>``, the HTTP status when there is one, and the billing
    mark for a billing refusal. Some SDKs raise one type for a rate limit and a bad request."""
    status = (getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
              or getattr(exc, "code", None))
    parts = ["provider_error", type(exc).__name__,
             *([str(status)] if isinstance(status, int) else []),
             *([BILLING_REFUSAL_MARK] if is_billing_refusal(exc) else [])]
    return ":".join(parts)


@dataclass(frozen=True)
class LabelRequest:
    """Single (image, model, policy) labeling request.

    See ``docs/EXECUTION-PLAN-bulk-labeling-v1.md`` §3.1 for field semantics.
    """

    image_path: Path
    image_id: str
    policy_markdown: str
    policy_graph_version: str
    prompt_version: str
    model_id: str
    # Per-project demo area selecting the ontology (prompt + schema + scoring).
    # Defaults to the GenAI baseline so existing callers/tests are unchanged;
    # the runner threads the real area (e.g. "MNIST_Digits") from the run's
    # policy version. See :mod:`pipeline.providers.ontology` /
    # :mod:`pipeline.web.demo_area`.
    area: str = "Generative_AI"
    # Optional override for downsampler knobs — defaults match the spec.
    max_image_size: tuple[int, int] = (1024, 1024)
    jpeg_quality: int = 85
    # Labeled training images that a policy or a tree's question comes with: the
    # correct answer and the file. They are shown first and never labeled.
    examples: tuple[tuple[str, Path], ...] = ()
    # The question stands after the pictures, not before them.
    pictures_first: bool = False


@dataclass
class LabelResponse:
    """Single labeling result.

    Mirrors ``docs/EXECUTION-PLAN-bulk-labeling-v1.md`` §3.2. Persisted by
    X2 after schema validation. ``raw_provider_payload`` MUST already have
    image bytes stripped via :func:`strip_image_bytes` before construction.
    """

    image_id: str
    model_id: str
    label: str
    l2_label: str
    justification: str
    confidence: float | None
    difficulty: str | None  # None when the prompt asks only for a label.
    is_boundary: bool | None
    raw_provider_payload: dict[str, Any]
    error: str | None
    latency_ms: int
    attempts: int
    # Prepared-image audit fields — set by every provider client from the
    # PreparedImage returned by image_prep.prepare_image_for_labeling().
    prepared_image_sha256: str = ""
    prepared_image_width: int = 0
    prepared_image_height: int = 0
    prepared_image_mime_type: str = ""
    prepared_image_byte_size: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    # The part of output_tokens that went into hidden thinking, if the provider says so.
    reasoning_tokens: int | None = None
    # Prompt-cache telemetry. Provider semantics differ and pricing.py owns
    # the math: OpenAI/Gemini report cached tokens INSIDE input_tokens;
    # Anthropic reports cache reads/writes SEPARATELY from input_tokens.
    cached_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cost_usd: float | None = None
    # Policy-grounded provenance (v2 prompt): which policy nodes the
    # labeler invoked and the exact policy clauses it leaned on. Empty
    # defaults preserve backwards compatibility for callers/tests built
    # against the old six-field schema.
    is_boundary_between: list[str] = field(default_factory=list)
    policy_citations: list[str] = field(default_factory=list)
    policy_quotes: list[str] = field(default_factory=list)
    justification_too_long: bool = False
    # When one provider request covers many images this selects the billing
    # tier. The item-level input_tokens field is only its allocated share.
    request_input_tokens: int | None = None
    # What a Decisions model gives for every label, in place of a reason.
    probabilities: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serializable shape for downstream persistence."""
        d = asdict(self)
        # ``raw_provider_payload`` should already be sanitized; do a final
        # defensive pass so we never leak image bytes even if a provider
        # forgets.
        d["raw_provider_payload"] = strip_image_bytes(d.get("raw_provider_payload", {}))
        return d


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def strip_image_bytes(value: Any) -> Any:
    """Recursively replace base64-ish strings in ``value`` with a sentinel.

    Used to sanitize ``raw_provider_payload`` before persistence. Handles:

    * Top-level / nested ``data:image/...;base64,...`` URLs.
    * Bare base64 blobs nested under provider-specific keys (OpenAI's
      ``image_url.url``, Anthropic's ``source.data``, Gemini's
      ``inline_data.data``).
    * Arbitrary dicts/lists/tuples — recursion is structural, not key-based.

    Non-JSON-y values (numbers, bools, ``None``) pass through unchanged.
    """
    if isinstance(value, dict):
        return {k: strip_image_bytes(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strip_image_bytes(v) for v in value]
    if isinstance(value, tuple):
        return tuple(strip_image_bytes(v) for v in value)
    if isinstance(value, str):
        if _DATA_URL_RE.match(value):
            return IMAGE_OMITTED_SENTINEL
        # Bare base64 blob heuristic: long, alphabet-restricted string.
        if _BASE64ISH_RE.match(value):
            return IMAGE_OMITTED_SENTINEL
        return value
    return value


def parse_label_json(text: str) -> dict[str, Any]:
    """Best-effort parse of a six-field LLM label JSON object.

    Tolerates leading/trailing prose and ```json fences (some models add
    them despite instructions). Raises :class:`ValueError` if no JSON
    object can be located.
    """
    if not text:
        raise ValueError("empty response")

    stripped = text.strip()
    # Strip ```json fences if present.
    if stripped.startswith("```"):
        # Drop opening fence (with optional language tag) and closing fence.
        stripped = re.sub(r"^```[a-zA-Z0-9]*\s*", "", stripped)
        if stripped.endswith("```"):
            stripped = stripped[:-3].rstrip()

    # Fast path: the whole thing is valid JSON.
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Slow path: find the first balanced {...} block.
    depth = 0
    start = -1
    for i, ch in enumerate(stripped):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidate = stripped[start : i + 1]
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    start = -1  # keep scanning
                    continue
    raise ValueError("no JSON object found in response")


def _coerce_float(value: Any, *, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _coerce_str_list(
    value: Any, *, cap: int | None = None, max_chars: int | None = None
) -> list[str]:
    """Best-effort coerce a value to ``list[str]``.

    Accepts a list, a single string (wrapped), or anything stringifiable. Drops
    empties and de-dupes while preserving order. Truncates to ``cap`` entries
    and each entry to ``max_chars`` characters when supplied. Used for the v2
    ``policy_citations`` / ``policy_quotes`` fields so partial provider output
    still round-trips cleanly.
    """
    items: list[str] = []
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            items.append(cleaned)
    elif isinstance(value, list):
        for entry in value:
            text = str(entry).strip() if entry is not None else ""
            if text and text not in items:
                items.append(text)
    elif value is None:
        return []
    else:
        text = str(value).strip()
        if text:
            items.append(text)
    if max_chars is not None and max_chars > 0:
        items = [text[:max_chars] for text in items]
    if cap is not None and cap >= 0:
        return items[:cap]
    return items


def _coerce_string_list(value: Any) -> list[str]:
    """Coerce a provider field into a list of non-empty strings."""
    if value is None:
        return []
    raw_items = value if isinstance(value, list) else [value]
    out: list[str] = []
    for item in raw_items:
        text = str(item).strip() if item is not None else ""
        if text:
            out.append(text)
    return out


def coerce_label_fields(
    parsed: dict[str, Any], ontology: Any | None = None
) -> dict[str, Any]:
    """Normalize a parsed label dict to the canonical label fields.

    Missing fields fall back to safe defaults (``label="abstain"``,
    ``confidence=None`` for unknown confidence, etc.). Numeric confidence is
    clamped to ``[0, 1]``; missing/malformed confidence remains ``None`` so
    downstream scoring can treat it as unknown rather than zero-confidence.

    v2 (policy-grounded prompt) adds three derived fields:
      * ``policy_citations``: list of policy node ids the labeler invoked.
      * ``policy_quotes``: list of verbatim policy snippets the labeler cited.
      * ``justification_too_long``: True when the justification exceeds the
        soft upper bound from :mod:`pipeline.providers._prompts` (the prompt
        asks for ≤~350 tokens; runaway output triggers this flag). Callers
        should still validate against ``schemas/llm-output.schema.json``
        before persistence; the flag is informational only.

    Ontology-aware callers can pass ``ontology`` to validate
    ``is_boundary_between`` against the area's L1 classes. ``None`` preserves
    the historical GenAI behavior: no boundary pair is required.
    """
    from pipeline.providers._prompts import (
        MAX_JUSTIFICATION_CHARS,
        MAX_POLICY_QUOTE_CHARS,
        MAX_POLICY_QUOTES,
    )

    label = str(parsed.get("label", "abstain")).strip().lower()
    l2_label = str(parsed.get("l2_label", "")).strip()
    justification = str(parsed.get("justification", "")).strip()
    raw_confidence = _coerce_optional_float(parsed.get("confidence"))
    confidence = None if raw_confidence is None else max(0.0, min(1.0, raw_confidence))
    difficulty = str(parsed.get("difficulty", "medium")).strip().lower()
    if difficulty not in {"high", "medium", "low"}:
        difficulty = "medium"
    is_boundary = _coerce_bool(parsed.get("is_boundary"), default=False)
    is_boundary_between = _coerce_string_list(parsed.get("is_boundary_between"))
    l1_classes = tuple(
        getattr(ontology, "l1_classes", ("gen_ai", "not_gen_ai"))
        if ontology is not None
        else ("gen_ai", "not_gen_ai")
    )
    require_boundary_between = bool(
        getattr(ontology, "require_boundary_between", False)
        if ontology is not None
        else False
    )
    boundary_between_invalid = False
    if not is_boundary:
        is_boundary_between = []
    elif require_boundary_between:
        allowed = set(l1_classes)
        boundary_between_invalid = (
            len(is_boundary_between) != 2
            or len(set(is_boundary_between)) != 2
            or any(item not in allowed for item in is_boundary_between)
        )
    policy_citations = _coerce_str_list(parsed.get("policy_citations"))
    policy_quotes = _coerce_str_list(
        parsed.get("policy_quotes"), cap=MAX_POLICY_QUOTES,
        max_chars=MAX_POLICY_QUOTE_CHARS,
    )
    justification_too_long = len(justification) > MAX_JUSTIFICATION_CHARS
    return {
        "label": label,
        "l2_label": l2_label,
        "justification": justification,
        "confidence": confidence,
        "difficulty": difficulty,
        "is_boundary": is_boundary,
        "is_boundary_between": is_boundary_between,
        "boundary_between_invalid": boundary_between_invalid,
        "policy_citations": policy_citations,
        "policy_quotes": policy_quotes,
        "justification_too_long": justification_too_long,
    }


def abstain_response(
    *,
    image_id: str,
    model_id: str,
    error: str,
    latency_ms: int,
    attempts: int,
    prepared: Any | None = None,
    raw_payload: dict[str, Any] | None = None,
    justification: str = "Provider call failed; no label produced.",
    usage: dict[str, Any] | None = None,
) -> LabelResponse:
    """Construct a safe abstain :class:`LabelResponse` for failure paths.

    ``prepared`` may be a :class:`PreparedImage`-like object exposing the
    audit fields (``sha256``, ``width``, ``height``, ``mime_type``,
    ``byte_size``). When ``None``, audit fields are left at their zero
    defaults.

    ``usage`` carries what a call that DID reach the provider was billed
    (``input_tokens``, ``output_tokens``, ``cached_input_tokens``,
    ``cache_creation_input_tokens``, ``request_input_tokens``,
    ``cost_usd``), so a reply that could not be parsed still lands in the
    cost ledger.
    """
    payload = strip_image_bytes(raw_payload or {})
    sha = getattr(prepared, "sha256", "") or ""
    width = int(getattr(prepared, "width", 0) or 0)
    height = int(getattr(prepared, "height", 0) or 0)
    mime = getattr(prepared, "mime_type", "") or ""
    byte_size = int(getattr(prepared, "byte_size", 0) or 0)
    return LabelResponse(
        image_id=image_id,
        model_id=model_id,
        label="abstain",
        l2_label="",
        justification=justification,
        confidence=None,
        difficulty="high",
        is_boundary=False,
        is_boundary_between=[],
        raw_provider_payload=payload,
        error=error,
        latency_ms=latency_ms,
        attempts=attempts,
        prepared_image_sha256=sha,
        prepared_image_width=width,
        prepared_image_height=height,
        prepared_image_mime_type=mime,
        prepared_image_byte_size=byte_size,
        **_usage_fields(usage),
    )


_USAGE_FIELDS = (
    "input_tokens", "output_tokens", "cached_input_tokens",
    "cache_creation_input_tokens", "request_input_tokens", "cost_usd",
)


def _usage_fields(usage: dict[str, Any] | None) -> dict[str, Any]:
    return {k: usage[k] for k in _USAGE_FIELDS if usage and usage.get(k) is not None}


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClientConfig:
    """Per-client configuration knobs surfaced to all subclasses."""

    model_name: str
    extra_params: dict[str, Any] = field(default_factory=dict)
    request_timeout_s: float = 120.0


class LabelClient(ABC):
    """Abstract base for every provider client.

    Concrete subclasses set ``provider_id`` and implement :meth:`label`.
    They must:

    * Call :func:`pipeline.labeling.image_prep.prepare_image_for_labeling`
      for every request and propagate the metadata into
      :class:`LabelResponse`.
    * Use :func:`pipeline.providers.retries.retry_call` for transient
      errors (429/5xx), with provider-appropriate ``is_retryable`` and
      ``extract_retry_after`` predicates.
    * Sanitize ``raw_provider_payload`` via :func:`strip_image_bytes`
      before constructing the response.
    """

    provider_id: str = "unknown"

    def __init__(self, *, config: ClientConfig) -> None:
        self.config = config

    @abstractmethod
    def label(self, request: LabelRequest) -> LabelResponse:
        """Run a single labeling request end-to-end."""

    def batch_label(self, requests: list[LabelRequest]) -> list[LabelResponse]:
        """Run a logical batch of labeling requests.

        Providers with a true multi-image endpoint should override this method
        and perform one provider call. The default preserves compatibility for
        single-image providers while still treating the group as one logical
        batch: requests are dispatched sequentially and responses are returned
        in input order. Runner-level concurrency remains the only default
        source of provider parallelism.
        """
        if not requests:
            return []
        return [self.label(request) for request in requests]


__all__ = [
    "IMAGE_OMITTED_SENTINEL",
    "ProviderError",
    "ProviderRateLimitError",
    "LabelRequest",
    "LabelResponse",
    "ClientConfig",
    "LabelClient",
    "strip_image_bytes",
    "parse_label_json",
    "coerce_label_fields",
    "abstain_response",
]
