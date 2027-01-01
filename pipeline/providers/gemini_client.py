"""Google Gemini multimodal labeler.

Uses the ``google-genai`` SDK's ``models.generate_content`` API. We feed
in two parts:

* an inline image part (``inline_data`` with the prepared JPEG bytes), and
* a text part (system prompt + user instructions + policy markdown).

We ask for ``application/json`` output via ``GenerationConfig`` so the
response text can be JSON-parsed deterministically.

Image bytes come exclusively from
:func:`pipeline.labeling.image_prep.prepare_image_for_labeling`.
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

from pipeline.labeling.image_prep import (
    PreparedImage,
    prepare_example,
    prepare_image_for_labeling,
)
from pipeline.providers import auth, connections
from pipeline.providers._config import LABELING_VISIBLE_OUTPUT_TOKENS, resolve_temperature
from pipeline.providers._prompts import (
    LABELING_RESPONSE_SCHEMA,
    LABELING_SYSTEM_PROMPT,
    LABELING_USER_INSTRUCTIONS,
)
from pipeline.providers import kg_label
from pipeline.providers.batch_results import (
    batch_caption, batch_prompt, batch_results, example_pieces, in_order, validate_group,
)
from pipeline.providers.base import (
    ClientConfig,
    LabelClient,
    LabelRequest,
    LabelResponse,
    ProviderError,
    ProviderRateLimitError,
    abstain_response,
    coerce_label_fields,
    is_billing_refusal,
    parse_label_json,
    provider_error_text,
    strip_image_bytes,
)
from pipeline.providers.ontology import GENAI_ONTOLOGY, Ontology, get_ontology
from pipeline.providers.pricing import BATCH_FACTOR, compute_call_cost
from pipeline.providers.retries import DEFAULT_POLICY, RetryPolicy, retry_call

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = LABELING_SYSTEM_PROMPT
DEFAULT_USER_PROMPT = LABELING_USER_INSTRUCTIONS
USER_INSTRUCTIONS = DEFAULT_USER_PROMPT
# Ceiling for a batch's scaled output cap (same as the OpenAI batch path).
BATCH_OUTPUT_CEILING = 32_000
# The flex tier answers at half price, mostly within 15 minutes. When it has no room, it says so with a 503, and
# that can last. https://aistudio.google.com/docs/flex-inference
FLEX, FLEX_TIMEOUT_S = "flex", 900.0
TIER_HEADER = "x-gemini-service-tier"
FLEX_PATIENCE = RetryPolicy(max_attempts=7, base_delay_s=10.0, cap_delay_s=120.0)
# A model that is not on this tier can answer at the usual price. More such answers than this number, or this share,
# are no exception, and the run asks no further.
FEW, FEW_SHARE = 20, 0.05


@dataclass(frozen=True)
class GeminiClientConfig(ClientConfig):
    """Gemini-specific config."""

    api_key_env_var: str = auth.GEMINI_API_KEY_VAR
    response_mime_type: str = "application/json"
    thinking_budget_tokens: int | None = None
    max_output_tokens: int | None = LABELING_VISIBLE_OUTPUT_TOKENS


def _retry_delay_from_details(details: Any) -> float | None:
    """Seconds from a google.rpc.RetryInfo ``retryDelay`` such as ``"37s"``."""
    stack = [details]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            value = node.get("retryDelay")
            if isinstance(value, str) and value.endswith("s"):
                try:
                    return max(0.0, float(value[:-1]))
                except ValueError:
                    pass
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None


class NotAtHalfPrice(ProviderError):
    """Google keeps answering at the usual price, although the requests ask for half price."""


def _tier_into_header(answer: Any) -> None:
    """Google names the tier of an answer in a header or beside its token counts.

    The SDK drops fields it doesn't know, and before version 3.8 it doesn't know this one. So it is read here first.
    """
    answer.read()
    try:
        tier = answer.json()["usageMetadata"]["serviceTier"]
    except (ValueError, KeyError, TypeError):
        return
    answer.headers.setdefault(TIER_HEADER, str(tier))


class Flex:
    """Half price for the requests of one run that can wait. With every answer Google names the tier it came from.

    ``record`` is what the manifest of the run says about this. It counts on while the run lasts.
    """

    def __init__(self) -> None:
        self.record: dict[str, Any] = {"tier": FLEX, "answered_on": {}}
        self._tiers: Counter[str] = Counter()
        self._lock = threading.Lock()

    def check(self) -> None:
        """Before every request."""
        with self._lock:
            answers = self._tiers.total()
            if answers - self._tiers[FLEX] > max(FEW, FEW_SHARE * answers):
                raise NotAtHalfPrice(f"answered on: {dict(self._tiers)}")

    def took(self, response: Any) -> bool:
        """Count an answer. True if it came at half price."""
        headers = getattr(getattr(response, "sdk_http_response", None), "headers", None) or {}
        tier = str(headers.get(TIER_HEADER) or "not named").lower()
        with self._lock:
            self._tiers[tier] += 1
            self.record["answered_on"] = dict(self._tiers)
        return tier == FLEX


class GeminiClient(LabelClient):
    """Vision-capable Gemini client.

    SDK is imported lazily so this module is safe to import without
    ``google-genai`` installed. Tests inject a fake ``client``.
    """

    provider_id = "gemini"

    def __init__(
        self,
        *,
        config: GeminiClientConfig,
        client: Any | None = None,
        flex: Flex | None = None,
    ) -> None:
        super().__init__(config=config)
        self.config: GeminiClientConfig = config
        self._client = client
        self._flex = flex
        # One client per GeminiClient, built once even when several worker
        # threads make their first call together: without the lock each built
        # its own, and a replaced one could be closed by its finalizer while
        # its request was under way ("the client has been closed").
        self._client_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is not None:
                return self._client
            try:
                from google import genai  # type: ignore[import-not-found]
                from google.genai import types  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover
                raise ProviderError("google-genai SDK not installed") from exc
            api_key = auth.get_secret(self.config.api_key_env_var)
            # The SDK takes its timeout in milliseconds. Without it a stalled
            # connection could hang a run (OpenAI and Anthropic already pass
            # request_timeout_s).
            timeout_ms = int(float(self.config.request_timeout_s) * 1000)
            hooks = {"event_hooks": {"response": [_tier_into_header]}} if self._flex else {}
            self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
                timeout=timeout_ms, client_args={"limits": connections.limits(), **hooks}))
            return self._client

    def _build_contents(
        self,
        *,
        prepared: PreparedImage,
        policy_markdown: str,
        ontology: Ontology = GENAI_ONTOLOGY,
    ) -> list[dict[str, Any]]:
        text = (
            f"{ontology.system_prompt}\n\n"
            f"{ontology.user_instructions}\n\n"
            f"[POLICY DOCUMENT]\n{policy_markdown}\n"
        )
        # Gemini's implicit prompt caching is a PREFIX match: the shared
        # system+instructions+policy text (identical for every image in a
        # pass) must come before the per-image bytes or nothing can ever hit.
        # With text first, repeat calls bill the cached prefix at a steep
        # discount automatically (usage_metadata.cached_content_token_count
        # reports the hit; no explicit CachedContent lifecycle needed).
        return [
            {
                "role": "user",
                "parts": [
                    {"text": text},
                    {
                        "inline_data": {
                            "mime_type": prepared.mime_type,
                            "data": prepared.to_base64(),
                        }
                    },
                ],
            }
        ]

    def _build_api_params(
        self,
        *,
        contents: list[dict[str, Any]],
        ontology: Ontology = GENAI_ONTOLOGY,
    ) -> dict[str, Any]:
        config: dict[str, Any] = {
            "response_mime_type": self.config.response_mime_type,
            "response_schema": ontology.schema_copy(),
        }
        temperature = resolve_temperature(self.config.model_name)
        if temperature is not None:
            config["temperature"] = temperature
        if self.config.thinking_budget_tokens is not None:
            config["thinking_config"] = {
                "thinking_budget": int(self.config.thinking_budget_tokens),
            }
        if self.config.max_output_tokens is not None:
            config["max_output_tokens"] = int(self.config.max_output_tokens)
        for k, v in self.config.extra_params.items():
            if k == "temperature" or (temperature is None and k in {"top_p", "top_k"}):
                continue
            config.setdefault(k, v)
        return {
            "model": self.config.model_name,
            "contents": contents,
            "config": config,
        }

    @staticmethod
    def _is_retryable(exc: BaseException) -> bool:
        if is_billing_refusal(exc):
            return False
        if isinstance(exc, ProviderRateLimitError):
            return True
        # google-genai raises ``google.genai.errors.APIError`` with a code.
        code = (
            getattr(exc, "code", None)
            or getattr(exc, "status_code", None)
            or getattr(exc, "http_status", None)
        )
        if isinstance(code, int) and (code == 429 or code >= 500):
            return True
        # Connection / timeout style names, including httpx's transport
        # errors (ConnectError, ReadError, WriteError, RemoteProtocolError),
        # which the SDK lets through unwrapped.
        name = type(exc).__name__.lower()
        if any(t in name for t in ("timeout", "connect", "unavailable", "readerror",
                                   "writeerror", "protocolerror")):
            return True
        return False

    @staticmethod
    def _retry_after(exc: BaseException) -> float | None:
        if isinstance(exc, ProviderRateLimitError):
            return exc.retry_after_s
        # google-genai surfaces details on ``response`` / ``response_json``.
        for attr in ("retry_after", "retry_after_s"):
            val = getattr(exc, attr, None)
            if val is not None:
                try:
                    return float(val)
                except (TypeError, ValueError):
                    continue
        # Gemini states its wait in the error body: RetryInfo.retryDelay, "37s".
        delay = _retry_delay_from_details(getattr(exc, "details", None))
        if delay is not None:
            return delay
        response = getattr(exc, "response", None)
        if response is not None:
            headers = getattr(response, "headers", None)
            if headers is not None:
                try:
                    val = headers.get("retry-after") or headers.get("Retry-After")
                except Exception:  # pragma: no cover
                    val = None
                if val is not None:
                    try:
                        return float(val)
                    except (TypeError, ValueError):
                        return None
        return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def label(self, request: LabelRequest) -> LabelResponse:
        if request.prompt_version in kg_label.VERSIONS:
            return self.batch_label([request])[0]
        prepared = prepare_image_for_labeling(
            request.image_path,
            max_size=request.max_image_size,
            jpeg_quality=request.jpeg_quality,
        )
        ontology = get_ontology(request.area)
        contents = self._build_contents(
            prepared=prepared,
            policy_markdown=request.policy_markdown,
            ontology=ontology,
        )
        api_params = self._build_api_params(contents=contents, ontology=ontology)

        attempts_holder = {"n": 0}

        def _do_call() -> Any:
            attempts_holder["n"] += 1
            client = self._ensure_client()
            return client.models.generate_content(**api_params)

        start = time.monotonic()
        try:
            response = retry_call(
                _do_call,
                is_retryable=self._is_retryable,
                extract_retry_after=self._retry_after,
                label="gemini.generate_content",
            )
        except BaseException as exc:  # noqa: BLE001
            elapsed = int((time.monotonic() - start) * 1000)
            return abstain_response(
                image_id=request.image_id,
                model_id=request.model_id,
                error=provider_error_text(exc),
                latency_ms=elapsed,
                attempts=attempts_holder["n"],
                prepared=prepared,
                raw_payload={
                    "request_model": api_params.get("model"),
                    "contents": strip_image_bytes(api_params.get("contents")),
                },
                justification=(
                    "Gemini provider error; abstaining without label so "
                    "downstream consensus can ignore this vote."
                ),
            )

        elapsed = int((time.monotonic() - start) * 1000)
        text = self._extract_text(response)
        raw_payload = self._serialize_response(response, api_params)
        input_tokens, output_tokens = self._extract_usage_tokens(response)
        cached_tokens = self._extract_cached_tokens(response)
        if input_tokens is None and output_tokens is None:
            logger.info("usage_unknown for %s", request.model_id)
        cost_usd = compute_call_cost(
            request.model_id,
            input_tokens,
            output_tokens,
            image_count=1,
            cached_input_tokens=cached_tokens,
        )

        parsed = self._extract_parsed_json(response)
        if parsed is None:
            try:
                parsed = parse_label_json(text)
            except ValueError:
                return abstain_response(
                    image_id=request.image_id,
                    model_id=request.model_id,
                    error="parse_failed",
                    latency_ms=elapsed,
                    attempts=attempts_holder["n"],
                    prepared=prepared,
                    raw_payload=raw_payload,
                    justification=(
                        "Gemini returned non-JSON content; abstaining to keep "
                        "the vote out of consensus until the prompt is fixed."
                    ),
                    usage={
                        "input_tokens": input_tokens, "output_tokens": output_tokens,
                        "cached_input_tokens": cached_tokens, "cost_usd": cost_usd,
                    },
                )

        fields = coerce_label_fields(parsed, ontology)
        return LabelResponse(
            image_id=request.image_id,
            model_id=request.model_id,
            label=fields["label"],
            l2_label=fields["l2_label"],
            justification=fields["justification"] or "no justification provided",
            confidence=fields["confidence"],
            difficulty=fields["difficulty"],
            is_boundary=fields["is_boundary"],
            raw_provider_payload=raw_payload,
            error=None,
            latency_ms=elapsed,
            attempts=attempts_holder["n"],
            prepared_image_sha256=prepared.sha256,
            prepared_image_width=prepared.width,
            prepared_image_height=prepared.height,
            prepared_image_mime_type=prepared.mime_type,
            prepared_image_byte_size=prepared.byte_size,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_tokens,
            cost_usd=cost_usd,
            is_boundary_between=fields["is_boundary_between"],
            policy_citations=fields["policy_citations"],
            policy_quotes=fields["policy_quotes"],
            justification_too_long=fields["justification_too_long"],
        )

    def batch_label(self, requests: list[LabelRequest]) -> list[LabelResponse]:
        """Label several images in one Gemini request (2026-12-20).

        Until now Gemini had no batch path, so ``--batch-size`` reached only
        the OpenAI judges and every Gemini image was its own call. Here the
        shared prompt (system, instructions, policy) is sent once, first, so
        the implicit prefix cache still applies, followed by each image with
        its id; the reply is one JSON object with an ``items`` array. Usage
        and cost are split evenly over the images, as in the OpenAI batch.
        """
        if not requests:
            return []
        compact = requests[0].prompt_version in kg_label.VERSIONS
        if len(requests) == 1 and not compact:
            return [self.label(requests[0])]

        validate_group(requests)
        prepared_images = [
            prepare_image_for_labeling(
                request.image_path,
                max_size=request.max_image_size,
                jpeg_quality=request.jpeg_quality,
            )
            for request in requests
        ]
        ontology = get_ontology(requests[0].area)
        first = requests[0]
        system_prompt, user_text = batch_prompt(ontology, first.policy_markdown, first.prompt_version,
                                                images=len(requests), examples=bool(first.examples))

        def words(part: str) -> dict[str, Any]:
            return {"text": part}

        def shown(prepared: PreparedImage) -> dict[str, Any]:
            return {"inline_data": {"mime_type": prepared.mime_type, "data": prepared.to_base64()}}

        # Where the picture comes first, the fixed instruction stands in front of it as the system text, as at the
        # other providers. In the usual order it opens the text that all requests share and that Google keeps.
        parts: list[dict[str, Any]] = in_order(
            first, words, user_text if first.pictures_first else f"{system_prompt}\n\n{user_text}",
            example_pieces(first, words, lambda r: shown(prepare_example(
                r.image_path, max_size=r.max_image_size, jpeg_quality=r.jpeg_quality))),
            [piece for idx, prepared in enumerate(prepared_images, start=1)
             for piece in (words(batch_caption(idx)), shown(prepared))])
        contents = [{"role": "user", "parts": parts}]
        api_params = self._build_api_params(contents=contents, ontology=ontology)
        if first.pictures_first:
            api_params["config"]["system_instruction"] = system_prompt
        item_schema = ontology.schema_copy()
        item_schema.setdefault("properties", {})["image_id"] = {"type": "string"}
        item_schema["properties"]["label"]["enum"] = list(ontology.l1_classes)
        if "property_ordering" in item_schema:
            item_schema["property_ordering"] = ["image_id", *item_schema["property_ordering"]]
        required = list(item_schema.get("required") or [])
        if "image_id" not in required:
            item_schema["required"] = ["image_id", *required]
        if compact:
            kg_label.restrict_schema(item_schema, requests[0].prompt_version)
        api_params["config"]["response_schema"] = {
            "type": "object",
            "properties": {"items": {"type": "array", "items": item_schema}},
            "required": ["items"],
        }
        # The per-image output cap is sized for one JSON object; a batch
        # returns one per image.
        cap = api_params["config"].get("max_output_tokens")
        if isinstance(cap, int) and cap > 0:
            api_params["config"]["max_output_tokens"] = min(
                cap * len(requests), BATCH_OUTPUT_CEILING
            )
        if self._flex:
            api_params["config"]["service_tier"] = FLEX

        attempts_holder = {"n": 0}

        def _do_call() -> Any:
            if self._flex:
                self._flex.check()
            attempts_holder["n"] += 1
            client = self._ensure_client()
            return client.models.generate_content(**api_params)

        start = time.monotonic()
        try:
            response = retry_call(
                _do_call,
                is_retryable=self._is_retryable,
                extract_retry_after=self._retry_after,
                policy=FLEX_PATIENCE if self._flex else DEFAULT_POLICY,
                label="gemini.generate_content.batch",
            )
        except BaseException as exc:  # noqa: BLE001
            elapsed = int((time.monotonic() - start) * 1000)
            return [
                abstain_response(
                    image_id=request.image_id,
                    model_id=request.model_id,
                    error=provider_error_text(exc),
                    latency_ms=elapsed,
                    attempts=attempts_holder["n"],
                    prepared=prepared,
                    raw_payload={
                        "request_model": api_params.get("model"),
                        "request_image_count": len(requests),
                    },
                    justification=(
                        "Gemini batch provider error; abstaining without label "
                        "so downstream consensus can ignore this vote."
                    ),
                )
                for request, prepared in zip(requests, prepared_images, strict=True)
            ]

        elapsed = int((time.monotonic() - start) * 1000)
        complete = not compact or kg_label.finished(response, "candidates")
        text_out = self._extract_text(response) if complete else ""
        raw_payload = self._serialize_response(response, api_params)
        input_tokens, output_tokens = self._extract_usage_tokens(response)
        cached_tokens = self._extract_cached_tokens(response)
        if input_tokens is None and output_tokens is None:
            logger.info("usage_unknown for %s batch_size=%s", requests[0].model_id,
                        len(requests))
        # Prefer the exact JSON when available so duplicate keys are detectable.
        parsed = self._extract_parsed_json(response) if complete and not (compact and text_out) else None
        if parsed is None and complete:
            try:
                parsed = kg_label.parse(text_out) if compact else parse_label_json(text_out)
            except (ValueError, TypeError):
                parsed = None
        if compact and parsed and set(parsed) != {"items"}:
            parsed = None
        items = parsed.get("items") if isinstance(parsed, dict) else None
        if not isinstance(items, list):
            raw_payload.update(self._failure(response, self._extract_text(response)))
        return batch_results(requests, prepared_images, ontology, items, raw_payload,
                             elapsed=elapsed, attempts=attempts_holder["n"],
                             inputs=input_tokens, outputs=output_tokens, cached=cached_tokens,
                             **({"price_factor": BATCH_FACTOR} if self._flex and self._flex.took(response) else {}))

    # ------------------------------------------------------------------
    # Response helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_cached_tokens(response: Any) -> int | None:
        """Implicit-cache hit size from usage_metadata (None when absent).

        Gemini's ``prompt_token_count`` INCLUDES cached tokens; the cached
        share is billed at a discount, so pricing needs it split out.
        """
        usage = getattr(response, "usage_metadata", None)
        if usage is None and isinstance(response, dict):
            usage = response.get("usage_metadata") or response.get("usage")
        if usage is None:
            return None
        for name in ("cached_content_token_count", "cached_tokens"):
            value = getattr(usage, name, None)
            if value is None and isinstance(usage, dict):
                value = usage.get(name)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _extract_usage_tokens(response: Any) -> tuple[int | None, int | None]:
        usage = getattr(response, "usage_metadata", None)
        if usage is None and isinstance(response, dict):
            usage = response.get("usage_metadata") or response.get("usage")
        if usage is None:
            return None, None

        def get_field(*names: str) -> int | None:
            for name in names:
                value = getattr(usage, name, None)
                if value is None and isinstance(usage, dict):
                    value = usage.get(name)
                if value is None:
                    continue
                try:
                    return int(value)
                except (TypeError, ValueError):
                    continue
            return None

        # generateContent splits paid output into candidate and thought tokens.
        output = get_field("candidates_token_count", "output_token_count", "completion_tokens")
        thoughts = get_field("thoughts_token_count")
        if thoughts is not None:
            output = (output or 0) + thoughts
        return get_field("prompt_token_count", "input_token_count", "prompt_tokens"), output

    @staticmethod
    def _failure(response: Any, text: str) -> dict[str, str]:
        """Why a reply has no answers: our category, and Gemini's own code for a block.

        Gemini refuses a whole request when its filters object to one image.
        The reply then has no candidates, and ``prompt_feedback`` names the
        reason. These filters can't be turned off.
        """
        def get(obj: Any, key: str) -> Any:
            return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

        candidates = get(response, "candidates") or []
        code = get(get(response, "prompt_feedback"), "block_reason") or (
            get(candidates[0], "finish_reason") if candidates else None)
        code = str(getattr(code, "value", code) or "").upper()
        if code == "MAX_TOKENS":
            return {"batch_parse_failure": "max_tokens"}
        if code not in ("", "STOP") or not candidates and not text:
            return {"batch_parse_failure": "blocked", "block_reason": code or "NOT_GIVEN"}
        return {"batch_parse_failure": "invalid_json" if text else "empty_text"}

    @staticmethod
    def _extract_parsed_json(response: Any) -> dict[str, Any] | None:
        """Return SDK-parsed structured output when google-genai provides it."""
        parsed = getattr(response, "parsed", None)
        if parsed is None and isinstance(response, dict):
            parsed = response.get("parsed")
        if parsed is None:
            return None
        if isinstance(parsed, dict):
            return parsed
        if hasattr(parsed, "model_dump"):
            try:
                dumped = parsed.model_dump()
            except Exception:  # pragma: no cover
                return None
            return dumped if isinstance(dumped, dict) else None
        return None

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Pull the assistant text from a Gemini generate_content response."""
        # Preferred: SDK exposes a top-level ``text`` accessor.
        text = getattr(response, "text", None)
        if isinstance(text, str) and text:
            return text
        # Fallback: walk candidates -> content.parts[].text.
        candidates = getattr(response, "candidates", None) or (
            response.get("candidates") if isinstance(response, dict) else None
        )
        if not candidates:
            return ""
        first = candidates[0]
        content = getattr(first, "content", None) or (
            first.get("content") if isinstance(first, dict) else None
        )
        if content is None:
            return ""
        parts = getattr(content, "parts", None) or (
            content.get("parts") if isinstance(content, dict) else None
        )
        if not parts:
            return ""
        out: list[str] = []
        for part in parts:
            ptext = getattr(part, "text", None) or (
                part.get("text") if isinstance(part, dict) else None
            )
            if ptext:
                out.append(ptext)
        return "".join(out)

    @staticmethod
    def _serialize_response(response: Any, api_params: dict[str, Any]) -> dict[str, Any]:
        body: Any
        if hasattr(response, "model_dump"):
            try:
                body = response.model_dump()
            except Exception:  # pragma: no cover
                body = {"_repr": repr(response)}
        elif hasattr(response, "to_json_dict"):
            try:
                body = response.to_json_dict()
            except Exception:  # pragma: no cover
                body = {"_repr": repr(response)}
        elif isinstance(response, dict):
            body = response
        else:
            body = {"_repr": repr(response)}
        return {
            "provider": "gemini",
            "request_model": api_params.get("model"),
            "request_params": {
                "config": api_params.get("config"),
            },
            "response": strip_image_bytes(body),
        }


__all__ = [
    "GeminiClient",
    "GeminiClientConfig",
    "DEFAULT_SYSTEM_PROMPT",
    "DEFAULT_USER_PROMPT",
    "USER_INSTRUCTIONS",
]
