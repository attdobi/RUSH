"""Anthropic Claude vision labeler.

Uses the ``anthropic`` SDK Messages API with a single user message
containing an ``image`` block (base64 source) and a ``text`` block. The
prompt instructs Claude to emit the shared policy-grounded JSON object every
provider returns; we parse the assistant's text reply.

Image bytes come exclusively from
:func:`pipeline.labeling.image_prep.prepare_image_for_labeling`. The
client never touches raw on-disk image bytes.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pipeline.labeling.image_prep import (
    PreparedImage,
    prepare_example,
    prepare_image_for_labeling,
)
from pipeline.providers import anthropic_files, auth, connections
from pipeline.providers._config import LABELING_VISIBLE_OUTPUT_TOKENS, resolve_temperature
from pipeline.providers._prompts import (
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
from pipeline.providers.retries import retry_call

logger = logging.getLogger(__name__)

# What Claude keeps of a request for the next five minutes. Each use adds five more.
FIVE_MINUTES = {"type": "ephemeral"}

DEFAULT_SYSTEM_PROMPT = LABELING_SYSTEM_PROMPT
DEFAULT_USER_PROMPT = LABELING_USER_INSTRUCTIONS
USER_INSTRUCTIONS = DEFAULT_USER_PROMPT


def _marks_allowed() -> bool:
    return os.environ.get("RUSH_ANTHROPIC_PROMPT_CACHE", "on") == "on"


def _haiku_format(ontology: Ontology, *, grouped: bool) -> dict[str, Any]:
    """Translate the active rubric to Claude's constrained JSON subset.

    The canonical schema also contains Gemini ordering, length hints and
    legacy labels. Only the current task's classes are valid votes.
    """
    def field(spec):
        result = {"type": spec["type"]}
        if "enum" in spec:
            result["enum"] = spec["enum"]
        if "items" in spec:
            result["items"] = field(spec["items"])
        return result

    spec = ontology.schema_copy()
    props = {"image_id": {"type": "string"}} if grouped else {}
    props.update({key: field(spec["properties"][key]) for key in ontology.response_keys})
    props["label"]["enum"] = list(ontology.l1_classes)
    schema = {"type": "object", "properties": props, "additionalProperties": False,
              "required": (["image_id"] if grouped else []) + list(spec["required"])}
    if grouped:
        schema = {"type": "object", "additionalProperties": False, "required": ["items"],
                  "properties": {"items": {"type": "array", "items": schema}}}
    return {"type": "json_schema", "schema": schema}


def _haiku_batch_items(response: Any, text: str, *, compact: bool = False) -> tuple[list | None, str | None]:
    """Require a complete response. Never salvage a fragment of an interrupted turn."""
    stop = response.get("stop_reason") if isinstance(response, dict) else getattr(response, "stop_reason", None)
    if stop in ("max_tokens", "refusal", "model_context_window_exceeded"):
        return None, stop
    if stop not in (None, "end_turn"):
        return None, "unexpected_stop"
    if not text.strip():
        return None, "empty_text"
    try:
        body = kg_label.parse(text) if compact else json.loads(text)
    except ValueError:
        return None, "invalid_json"
    if not isinstance(body, dict) or not isinstance(body.get("items"), list):
        return None, "wrong_envelope"
    return body["items"], None


@dataclass(frozen=True)
class AnthropicClientConfig(ClientConfig):
    """Anthropic-specific config."""

    api_key_env_var: str = auth.ANTHROPIC_API_KEY_VAR
    max_tokens: int = LABELING_VISIBLE_OUTPUT_TOKENS
    thinking_budget_tokens: int | None = None
    # Claude 5-generation models replaced the legacy budget-based extended
    # thinking (thinking.type="enabled" + budget_tokens) with ADAPTIVE
    # thinking: thinking.type="adaptive" + output_config.effort. Setting this
    # selects the new scheme; thinking_budget_tokens then only sizes the
    # max_tokens headroom and is NOT sent to the API.
    thinking_effort: str | None = None


class AnthropicClient(LabelClient):
    """Vision-capable Claude client.

    SDK is imported lazily so this module can be imported in environments
    without ``anthropic`` installed. Tests inject a fake ``client``.
    """

    provider_id = "anthropic"

    def __init__(
        self,
        *,
        config: AnthropicClientConfig,
        client: Any | None = None,
    ) -> None:
        super().__init__(config=config)
        self.config: AnthropicClientConfig = config
        self._client = client
        # Built once even when worker threads make their first calls together.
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
            return self._build_client()

    def _build_client(self) -> Any:
        try:
            from anthropic import Anthropic, DefaultHttpxClient  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover
            raise ProviderError("anthropic SDK not installed") from exc
        api_key = auth.get_secret(self.config.api_key_env_var)
        # RUSH's retry loop is the only one (see the OpenAI client).
        self._client = Anthropic(api_key=api_key, timeout=self.config.request_timeout_s, max_retries=0,
                                 http_client=DefaultHttpxClient(limits=connections.limits()))
        return self._client

    @staticmethod
    def _policy_block(text: str, mark: Mapping[str, str] = FIVE_MINUTES) -> dict[str, Any]:
        block: dict[str, Any] = {"type": "text", "text": text}
        if _marks_allowed():
            block["cache_control"] = dict(mark)
        return block

    def _build_messages(
        self,
        *,
        prepared: PreparedImage,
        policy_markdown: str,
        ontology: Ontology = GENAI_ONTOLOGY,
    ) -> list[dict[str, Any]]:
        user_text = (
            f"{ontology.user_instructions}\n\n"
            f"[POLICY DOCUMENT]\n{policy_markdown}\n"
        )
        # Prompt caching is a PREFIX match, so the shared bytes must come
        # before the per-image bytes: text (instructions + policy, identical
        # for every image in a pass) first, image last. The ephemeral
        # cache_control breakpoint caches system + this text block; each
        # subsequent call in the pass re-reads it at ~0.1x input price
        # instead of re-paying the full ~5-7k-token policy per image.
        # Claude keeps nothing shorter than 512 tokens (Haiku 5.5, Sonnet 5.6,
        # Opus 5.6). A shorter start is billed as usual, which is harmless.
        return [
            {
                "role": "user",
                "content": [
                    self._policy_block(user_text),
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": prepared.mime_type,
                            "data": prepared.to_base64(),
                        },
                    },
                ],
            }
        ]

    def _build_api_params(
        self,
        *,
        messages: list[dict[str, Any]],
        ontology: Ontology = GENAI_ONTOLOGY,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.config.model_name,
            "max_tokens": self.config.max_tokens,
            "system": ontology.system_prompt,
            "messages": messages,
        }
        temperature = resolve_temperature(self.config.model_name)
        if self.config.thinking_effort:
            # Claude 5 generation: adaptive thinking + effort. The legacy
            # "enabled"+budget_tokens config is a 400 on these models.
            params["thinking"] = {"type": "adaptive"}
            params["output_config"] = {"effort": str(self.config.thinking_effort)}
            # Do not send sampling controls with adaptive thinking.
        elif self.config.thinking_budget_tokens is not None and self.config.thinking_budget_tokens > 0:
            params["thinking"] = {
                "type": "enabled",
                "budget_tokens": int(self.config.thinking_budget_tokens),
            }
            # Anthropic requires temperature=1 when extended thinking is enabled.
            params["temperature"] = 1
        elif temperature is not None:
            params["temperature"] = temperature
        for k, v in self.config.extra_params.items():
            if k == "temperature":
                continue
            params.setdefault(k, v)
        return params

    @staticmethod
    def _is_retryable(exc: BaseException) -> bool:
        if is_billing_refusal(exc):
            return False
        try:
            from anthropic import (  # type: ignore[import-not-found]
                APIConnectionError,
                APITimeoutError,
                InternalServerError,
                RateLimitError,
            )
        except ImportError:  # pragma: no cover
            APIConnectionError = APITimeoutError = InternalServerError = RateLimitError = ()  # type: ignore[assignment]
        if isinstance(exc, ProviderRateLimitError):
            return True
        if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)):
            return True
        status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
        if isinstance(status, int) and (status == 429 or status >= 500):
            return True
        return False

    @staticmethod
    def _retry_after(exc: BaseException) -> float | None:
        if isinstance(exc, ProviderRateLimitError):
            return exc.retry_after_s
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

    def batch_label(self, requests: list[LabelRequest]) -> list[LabelResponse]:
        """One Messages request with the policy once, then ID/image pairs."""
        if not requests:
            return []
        compact = requests[0].prompt_version in kg_label.VERSIONS
        if len(requests) == 1 and not compact:
            return [self.label(requests[0])]
        validate_group(requests)
        first = requests[0]
        ontology = get_ontology(first.area)
        uploads = anthropic_files.in_use() if compact else None
        prepared, pictures = [], []
        for i, r in enumerate(requests, 1):
            image, source = self._picture(r, uploads)
            prepared.append(image)
            pictures += [{"type": "text", "text": batch_caption(i)}, {"type": "image", "source": source}]
        system, text = batch_prompt(ontology, first.policy_markdown, first.prompt_version, images=len(requests),
                                    examples=bool(first.examples))

        def words(part: str) -> dict[str, Any]:
            return {"type": "text", "text": part}

        # One lifetime for every mark of a request: a shorter one may not stand before a longer one.
        # An hour is for photos that will be read again.
        an_hour = uploads is not None and anthropic_files.read_again()
        mark = anthropic_files.CACHE if an_hour else FIVE_MINUTES
        with_file_id = anthropic_files.for_examples() if first.examples else None
        examples = example_pieces(first, words, lambda r: {
            "type": "image", "source": self._picture(r, with_file_id, prepare_example)[1]})
        if examples:
            examples[-2]["cache_control"] = dict(mark)
        before, after = kg_label.around_photos(text, first.area)
        order = kg_label.one_image_order(first.area) if len(requests) == 1 else None
        if an_hour and not (order and after):
            # Behind rules of its own a photo would be stored anew for every draft, and never read again.
            pictures[-1]["cache_control"] = dict(mark)
        if first.pictures_first or uploads is None or order:
            # Keep the instructions and policy before the variable image IDs.
            blocks = in_order(first, words if first.pictures_first else lambda part: self._policy_block(part, mark),
                              text, examples, pictures)
        else:
            # What changes from run to run comes last, so that the photos stay in the cache.
            blocks = [*(words(part) for part in (before,) if part), *examples, *pictures,
                      *(words(part) for part in (after,) if part)]
        start = blocks[:blocks.index(pictures[0]) + 1]
        if _marks_allowed() and not any("cache_control" in block for block in start):
            # The system text, Haiku's output format and all that stands before the first picture are the same in
            # every request. For Haiku's simple question that is 610 of 750 tokens, enough for Claude to keep.
            pictures[0]["cache_control"] = dict(mark)
        params = self._build_api_params(messages=[{"role": "user", "content": blocks}], ontology=ontology)
        params["system"] = system
        params["max_tokens"] = min(32_000, self.config.max_tokens * len(requests))
        structured = self.config.model_name == "claude-haiku-5-5"
        if structured:
            params["output_config"] = {**params.get("output_config", {}),
                                       "format": _haiku_format(ontology, grouped=True)}
            if compact:
                schema = params["output_config"]["format"]["schema"]
                kg_label.restrict_schema(schema["properties"]["items"]["items"], first.prompt_version)
        attempts = 0

        def send():
            nonlocal attempts
            attempts += 1
            return self._ensure_client().messages.create(**params)

        start = time.monotonic()
        try:
            response = retry_call(send, is_retryable=self._is_retryable,
                                  extract_retry_after=self._retry_after, label="anthropic.messages.batch")
        except Exception as exc:
            elapsed = int((time.monotonic() - start) * 1000)
            return [abstain_response(
                image_id=r.image_id, model_id=r.model_id, error=provider_error_text(exc),
                latency_ms=elapsed, attempts=attempts, prepared=image,
                raw_payload={"request_model": params["model"], "request_image_count": len(requests)},
                justification="Anthropic could not complete the batch.")
                for r, image in zip(requests, prepared, strict=True)]
        elapsed = int((time.monotonic() - start) * 1000)
        inputs, outputs = self._extract_usage_tokens(response)
        cached, written = self._extract_cache_tokens(response)
        raw = self._serialize_response(response, params)
        text = self._extract_text(response)
        if structured:
            items, reason = _haiku_batch_items(response, text, compact=compact)
            if reason:
                raw["batch_parse_failure"] = reason
        else:
            try:
                parsed = kg_label.parse(text) if compact else parse_label_json(text)
                items = parsed.get("items") if isinstance(parsed, dict) else None
            except (ValueError, TypeError):
                items = None
        return batch_results(requests, prepared, ontology, items, raw,
                             elapsed=elapsed, attempts=attempts, inputs=inputs, outputs=outputs,
                             cached=cached, written=written,
                             **({"write_factor": anthropic_files.CACHE_WRITE_FACTOR} if an_hour else {}),
                             **({"price_factor": BATCH_FACTOR} if self._was_in_a_batch(response) else {}))

    def _picture(self, request: LabelRequest, uploads: anthropic_files.Uploads | None,
                 prepare: Callable[..., PreparedImage] = prepare_image_for_labeling,
                 ) -> tuple[PreparedImage, dict[str, Any]]:
        """One picture as it is sent: its file id if it was uploaded, else its bytes."""
        shape = dict(max_size=request.max_image_size, jpeg_quality=request.jpeg_quality)
        if uploads and (known := uploads.find(request.image_path, anthropic_files.settings(**shape))):
            file_id, image = known
            return image, {"type": "file", "file_id": file_id}
        image = prepare(request.image_path, **shape)
        return image, {"type": "base64", "media_type": image.mime_type, "data": image.to_base64()}

    def label(self, request: LabelRequest) -> LabelResponse:
        if request.prompt_version in kg_label.VERSIONS:
            return self.batch_label([request])[0]
        prepared = prepare_image_for_labeling(
            request.image_path,
            max_size=request.max_image_size,
            jpeg_quality=request.jpeg_quality,
        )
        ontology = get_ontology(request.area)
        messages = self._build_messages(
            prepared=prepared,
            policy_markdown=request.policy_markdown,
            ontology=ontology,
        )
        api_params = self._build_api_params(messages=messages, ontology=ontology)

        if self.config.model_name == "claude-haiku-5-5":
            api_params["output_config"] = {**api_params.get("output_config", {}),
                                           "format": _haiku_format(ontology, grouped=False)}

        attempts_holder = {"n": 0}

        def _do_call() -> Any:
            attempts_holder["n"] += 1
            client = self._ensure_client()
            return client.messages.create(**api_params)

        start = time.monotonic()
        try:
            response = retry_call(
                _do_call,
                is_retryable=self._is_retryable,
                extract_retry_after=self._retry_after,
                label="anthropic.messages",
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
                    "messages": strip_image_bytes(api_params.get("messages")),
                },
                justification=(
                    "Anthropic provider error; abstaining without label so "
                    "downstream consensus can ignore this vote."
                ),
            )

        elapsed = int((time.monotonic() - start) * 1000)
        text = self._extract_text(response)
        raw_payload = self._serialize_response(response, api_params)
        input_tokens, output_tokens = self._extract_usage_tokens(response)
        cache_read_tokens, cache_write_tokens = self._extract_cache_tokens(response)
        if input_tokens is None and output_tokens is None:
            logger.info("usage_unknown for %s", request.model_id)
        cost_usd = compute_call_cost(
            request.model_id,
            input_tokens,
            output_tokens,
            image_count=1,
            cached_input_tokens=cache_read_tokens,
            cache_creation_input_tokens=cache_write_tokens,
        )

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
                    "Anthropic returned non-JSON content; abstaining to keep "
                    "the vote out of consensus until the prompt is fixed."
                ),
                usage={
                    "input_tokens": input_tokens, "output_tokens": output_tokens,
                    "cached_input_tokens": cache_read_tokens,
                    "cache_creation_input_tokens": cache_write_tokens, "cost_usd": cost_usd,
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
            cached_input_tokens=cache_read_tokens,
            cache_creation_input_tokens=cache_write_tokens,
            cost_usd=cost_usd,
            is_boundary_between=fields["is_boundary_between"],
            policy_citations=fields["policy_citations"],
            policy_quotes=fields["policy_quotes"],
            justification_too_long=fields["justification_too_long"],
        )

    # ------------------------------------------------------------------
    # Response helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_usage_tokens(response: Any) -> tuple[int | None, int | None]:
        usage = getattr(response, "usage", None)
        if usage is None and isinstance(response, dict):
            usage = response.get("usage")
        if usage is None:
            return None, None
        input_raw = getattr(usage, "input_tokens", None)
        output_raw = getattr(usage, "output_tokens", None)
        if isinstance(usage, dict):
            input_raw = usage.get("input_tokens", input_raw)
            output_raw = usage.get("output_tokens", output_raw)
        try:
            input_tokens = int(input_raw) if input_raw is not None else None
        except (TypeError, ValueError):
            input_tokens = None
        try:
            output_tokens = int(output_raw) if output_raw is not None else None
        except (TypeError, ValueError):
            output_tokens = None
        return input_tokens, output_tokens

    @staticmethod
    def _extract_cache_tokens(response: Any) -> tuple[int | None, int | None]:
        """(cache_read_input_tokens, cache_creation_input_tokens) from usage.

        Anthropic reports cached tokens SEPARATELY from ``input_tokens``
        (which is the uncached remainder only) — both must reach the pricing
        layer or the ledger drops the cached-token charges entirely.
        """
        usage = getattr(response, "usage", None)
        if usage is None and isinstance(response, dict):
            usage = response.get("usage")
        if usage is None:
            return None, None

        def _field(name: str) -> int | None:
            raw = getattr(usage, name, None)
            if isinstance(usage, dict):
                raw = usage.get(name, raw)
            try:
                return int(raw) if raw is not None else None
            except (TypeError, ValueError):
                return None

        return _field("cache_read_input_tokens"), _field("cache_creation_input_tokens")

    @staticmethod
    def _was_in_a_batch(response: Any) -> bool:
        """Whether this answer came at half price (``anthropic_batches``)."""
        usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
        tier = usage.get("service_tier") if isinstance(usage, dict) else getattr(usage, "service_tier", None)
        return tier == "batch"

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Concatenate text blocks from a Claude messages response."""
        content = getattr(response, "content", None)
        if content is None and isinstance(response, dict):
            content = response.get("content")
        if not content:
            return ""
        parts: list[str] = []
        for block in content:
            btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
            if btype == "text":
                text = getattr(block, "text", None) or (block.get("text") if isinstance(block, dict) else None)
                if text:
                    parts.append(text)
        return "".join(parts)

    @staticmethod
    def _serialize_response(response: Any, api_params: dict[str, Any]) -> dict[str, Any]:
        body: Any
        if hasattr(response, "model_dump"):
            try:
                body = response.model_dump()
            except Exception:  # pragma: no cover
                body = {"_repr": repr(response)}
        elif isinstance(response, dict):
            body = response
        else:
            body = {"_repr": repr(response)}
        return {
            "provider": "anthropic",
            "request_model": api_params.get("model"),
            "request_params": {
                k: v for k, v in api_params.items() if k not in {"messages", "system"}
            },
            "response": strip_image_bytes(body),
        }


__all__ = [
    "AnthropicClient",
    "AnthropicClientConfig",
    "DEFAULT_SYSTEM_PROMPT",
    "DEFAULT_USER_PROMPT",
    "USER_INSTRUCTIONS",
]
