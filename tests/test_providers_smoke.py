"""Offline smoke tests for ``pipeline.providers`` + ``pipeline.labeling``.

No network, no real LLM SDKs imported. Each provider client is exercised
through a recording fake transport that mimics the SDK's response shape.

Coverage targets (per docs/EXECUTION-PLAN-bulk-labeling-v1.md and Pista's
image_prep correction):

* ``image_prep.prepare_image_for_labeling`` downsamples >1024 px images,
  re-encodes JPEG quality 85, computes a stable sha256, and exposes
  metadata without leaking bytes.
* ``base.parse_label_json`` tolerates fences/narrative; rejects nonsense.
* ``base.strip_image_bytes`` scrubs both ``data:image/...`` URLs and bare
  base64 blobs out of nested dicts/lists/tuples.
* ``base.coerce_label_fields`` clamps + defaults sanely.
* ``base.abstain_response`` carries prepared-image metadata even on the
  failure path.
* Each provider client (OpenAI, Anthropic, Gemini):
    - calls ``prepare_image_for_labeling`` (no original-byte access);
    - sends the prepared base64 JPEG (sha256 round-trips);
    - OpenAI passes ``detail: "high"`` explicitly;
    - populates the prepared_image_* audit fields on ``LabelResponse``;
    - scrubs image bytes out of the persisted ``raw_provider_payload``;
    - returns an abstain response (not raises) on provider failures.
* ``retries.retry_call`` retries retryables, gives up after max_attempts,
  honors ``Retry-After`` extraction.
* ``auth.get_secret`` raises ``MissingSecretError`` without leaking the
  secret value (and without logging anything).
* ``registry.build_client`` builds the correct subclass per ``model_id``.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from pipeline.labeling.image_prep import (
    JPEG_QUALITY,
    MAX_LONGEST_EDGE_PX,
    OUTPUT_MIME_TYPE,
    PreparedImage,
    prepare_image,
    prepare_image_bytes,
    prepare_image_for_labeling,
)
from pipeline.providers import build_client
from pipeline.providers.anthropic_client import (
    DEFAULT_SYSTEM_PROMPT as ANTHROPIC_SYSTEM_PROMPT,
    DEFAULT_USER_PROMPT as ANTHROPIC_USER_PROMPT,
    AnthropicClient,
    AnthropicClientConfig,
)
from pipeline.providers.auth import (
    OPENAI_API_KEY_VAR,
    MissingSecretError,
    get_secret,
    reset_for_tests,
)
from pipeline.providers.base import (
    IMAGE_OMITTED_SENTINEL,
    ClientConfig,
    LabelClient,
    LabelRequest,
    LabelResponse,
    ProviderError,
    ProviderRateLimitError,
    abstain_response,
    coerce_label_fields,
    parse_label_json,
    strip_image_bytes,
)
from pipeline.providers._prompts import (
    LABELING_RESPONSE_KEYS,
    LABELING_SYSTEM_PROMPT,
    LABELING_USER_INSTRUCTIONS,
)
from pipeline.providers.gemini_client import (
    DEFAULT_SYSTEM_PROMPT as GEMINI_SYSTEM_PROMPT,
    DEFAULT_USER_PROMPT as GEMINI_USER_PROMPT,
    GeminiClient,
    GeminiClientConfig,
)
from pipeline.providers.openai_client import (
    DEFAULT_SYSTEM_PROMPT as OPENAI_SYSTEM_PROMPT,
    DEFAULT_USER_PROMPT as OPENAI_USER_PROMPT,
    OpenAIClient,
    OpenAIClientConfig,
)
from pipeline.providers.registry import MODEL_REGISTRY, build_client, list_models
from pipeline.providers.retries import RetryPolicy, retry_call


# --------------------------------------------------------------------------- #
# Fixtures                                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture()
def big_image_path(tmp_path: Path) -> Path:
    """A 2048x1536 PNG to verify downsampling actually shrinks the image."""
    img = Image.new("RGB", (2048, 1536), color=(200, 50, 50))
    # Add a vertical stripe so re-encoding has some content to chew on.
    for x in range(0, 2048, 128):
        for y in range(1536):
            img.putpixel((x, y), (10, 10, 10))
    out = tmp_path / "big.png"
    img.save(out, format="PNG")
    return out


@pytest.fixture()
def label_request(big_image_path: Path) -> LabelRequest:
    return LabelRequest(
        image_path=big_image_path,
        image_id="img-001",
        policy_markdown="# Cold-start GenAI policy\nViolation if AI-generated.",
        policy_graph_version="v0.1",
        prompt_version="2026-05-10",
        model_id="openai/gpt-5.5",
    )


VALID_JSON_RESPONSE = (
    '{"label":"gen_ai","l2_label":"GA.visual_artifacts.anatomy.hands",'
    '"justification":"Six fingers on left hand violates anatomy policy.",'
    '"confidence":0.81,"difficulty":"high","is_boundary":true}'
)


# --------------------------------------------------------------------------- #
# image_prep                                                                  #
# --------------------------------------------------------------------------- #


class TestImagePrep:
    def test_downsamples_to_max_longest_edge(self, big_image_path: Path) -> None:
        prepared = prepare_image_for_labeling(big_image_path)
        assert max(prepared.width, prepared.height) == MAX_LONGEST_EDGE_PX
        ratio_in = 2048 / 1536
        ratio_out = prepared.width / prepared.height
        assert abs(ratio_in - ratio_out) < 0.01

    def test_output_is_jpeg_quality_85(self, big_image_path: Path) -> None:
        prepared = prepare_image_for_labeling(big_image_path)
        assert prepared.mime_type == OUTPUT_MIME_TYPE == "image/jpeg"
        with Image.open(io.BytesIO(prepared.bytes_)) as img:
            assert img.format == "JPEG"
            assert img.size == (prepared.width, prepared.height)

    def test_sha256_matches_bytes(self, big_image_path: Path) -> None:
        prepared = prepare_image_for_labeling(big_image_path)
        assert prepared.sha256 == hashlib.sha256(prepared.bytes_).hexdigest()
        assert prepared.byte_size == len(prepared.bytes_)

    def test_deterministic_across_calls(self, big_image_path: Path) -> None:
        a = prepare_image_for_labeling(big_image_path)
        b = prepare_image_for_labeling(big_image_path)
        assert a.sha256 == b.sha256
        assert a.bytes_ == b.bytes_

    def test_metadata_omits_bytes(self, big_image_path: Path) -> None:
        meta = prepare_image_for_labeling(big_image_path).metadata()
        assert "bytes_" not in meta
        for required in ("sha256", "width", "height", "byte_size", "mime_type"):
            assert required in meta

    def test_data_url_round_trips(self, big_image_path: Path) -> None:
        prepared = prepare_image_for_labeling(big_image_path)
        url = prepared.to_data_url()
        assert url.startswith("data:image/jpeg;base64,")
        body = url.split(",", 1)[1]
        assert base64.b64decode(body) == prepared.bytes_

    def test_rejects_empty_bytes(self) -> None:
        with pytest.raises(ValueError):
            prepare_image_bytes(b"")

    def test_rejects_missing_path(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            prepare_image_for_labeling(tmp_path / "nope.png")

    def test_jpeg_quality_constant_is_85(self) -> None:
        assert JPEG_QUALITY == 85

    def test_max_longest_edge_is_1024(self) -> None:
        assert MAX_LONGEST_EDGE_PX == 1024

    def test_legacy_prepare_image_alias_still_works(
        self, big_image_path: Path
    ) -> None:
        # ``prepare_image`` is the older name kept for back-compat with any
        # code that imported it before Pista's correction.
        prepared = prepare_image(big_image_path)
        assert isinstance(prepared, PreparedImage)
        assert prepared.mime_type == "image/jpeg"


# --------------------------------------------------------------------------- #
# base.parse_label_json / coerce_label_fields / strip_image_bytes             #
# --------------------------------------------------------------------------- #


class TestParseLabelJson:
    def test_happy_path(self) -> None:
        obj = parse_label_json(VALID_JSON_RESPONSE)
        assert obj["label"] == "gen_ai"
        assert obj["confidence"] == pytest.approx(0.81)

    def test_strips_code_fences(self) -> None:
        wrapped = f"```json\n{VALID_JSON_RESPONSE}\n```"
        assert parse_label_json(wrapped)["label"] == "gen_ai"

    def test_extracts_object_from_narrative(self) -> None:
        wrapped = f"Sure thing!\n{VALID_JSON_RESPONSE}\n--end--"
        assert parse_label_json(wrapped)["label"] == "gen_ai"

    def test_rejects_empty(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            parse_label_json("")

    def test_rejects_no_object(self) -> None:
        with pytest.raises(ValueError, match="no JSON"):
            parse_label_json("not json at all")


class TestCoerceLabelFields:
    def test_normalizes_case_and_clamps_confidence(self) -> None:
        out = coerce_label_fields(
            {
                "label": " GEN_AI ",
                "l2_label": " ga.something ",
                "justification": " short ",
                "confidence": "1.5",
                "difficulty": "EXTREME",
                "is_boundary": "true",
            }
        )
        assert out["label"] == "gen_ai"
        assert out["l2_label"] == "ga.something"
        assert out["confidence"] == 1.0
        assert out["difficulty"] == "medium"  # invalid -> default
        assert out["is_boundary"] is True

    def test_missing_fields_defaults(self) -> None:
        out = coerce_label_fields({})
        assert out["label"] == "abstain"
        assert out["confidence"] is None
        assert out["difficulty"] == "medium"
        assert out["is_boundary"] is False


class TestStripImageBytes:
    def test_replaces_data_url(self) -> None:
        scrubbed = strip_image_bytes(
            {"image_url": {"url": "data:image/jpeg;base64,YWJj"}}
        )
        assert scrubbed["image_url"]["url"] == IMAGE_OMITTED_SENTINEL

    def test_replaces_long_base64_blob(self) -> None:
        blob = base64.b64encode(b"x" * 2048).decode("ascii")
        scrubbed = strip_image_bytes({"source": {"data": blob}})
        assert scrubbed["source"]["data"] == IMAGE_OMITTED_SENTINEL

    def test_recurses_through_lists_and_tuples(self) -> None:
        url = "data:image/png;base64,QUJD"
        scrubbed = strip_image_bytes(["a", url, ("b", url)])
        assert scrubbed[1] == IMAGE_OMITTED_SENTINEL
        assert scrubbed[2][1] == IMAGE_OMITTED_SENTINEL

    def test_passthrough_for_short_strings(self) -> None:
        assert strip_image_bytes("hello") == "hello"
        assert strip_image_bytes({"k": 42, "ok": True}) == {"k": 42, "ok": True}


# --------------------------------------------------------------------------- #
# Auth                                                                        #
# --------------------------------------------------------------------------- #


class TestAuth:
    def test_missing_secret_raises_without_value(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        reset_for_tests()
        monkeypatch.delenv(OPENAI_API_KEY_VAR, raising=False)
        monkeypatch.setenv("RUSH_DOTENV_PATH", "/nonexistent/.env")
        with caplog.at_level(logging.DEBUG):
            with pytest.raises(MissingSecretError) as exc_info:
                get_secret(OPENAI_API_KEY_VAR)
        msg = str(exc_info.value)
        assert OPENAI_API_KEY_VAR in msg
        # Crude leak check: no '=' -> no "VAR=value" leakage.
        assert "=" not in msg
        # And we must not have logged anything about secrets.
        assert not [r for r in caplog.records if "API_KEY" in r.getMessage()]

    def test_returns_value_when_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reset_for_tests()
        monkeypatch.setenv(OPENAI_API_KEY_VAR, "sk-test-not-a-real-key")
        monkeypatch.setenv("RUSH_DOTENV_PATH", "/nonexistent/.env")
        assert get_secret(OPENAI_API_KEY_VAR) == "sk-test-not-a-real-key"

    def test_returns_none_when_not_required(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reset_for_tests()
        monkeypatch.delenv(OPENAI_API_KEY_VAR, raising=False)
        monkeypatch.setenv("RUSH_DOTENV_PATH", "/nonexistent/.env")
        assert get_secret(OPENAI_API_KEY_VAR, required=False) is None


# --------------------------------------------------------------------------- #
# Retries                                                                     #
# --------------------------------------------------------------------------- #


class _Boom(Exception):
    pass


class _Final(Exception):
    pass


class TestRetries:
    def test_retries_until_success(self) -> None:
        calls = {"n": 0}
        sleeps: list[float] = []

        def fn() -> str:
            calls["n"] += 1
            if calls["n"] < 3:
                raise _Boom()
            return "ok"

        result = retry_call(
            fn,
            is_retryable=lambda e: isinstance(e, _Boom),
            policy=RetryPolicy(max_attempts=5, base_delay_s=0.01, jitter_s=0),
            sleep=sleeps.append,
        )
        assert result == "ok"
        assert calls["n"] == 3
        assert len(sleeps) == 2

    def test_non_retryable_raises_immediately(self) -> None:
        calls = {"n": 0}

        def fn() -> None:
            calls["n"] += 1
            raise _Final()

        with pytest.raises(_Final):
            retry_call(
                fn,
                is_retryable=lambda e: isinstance(e, _Boom),
                policy=RetryPolicy(max_attempts=4, base_delay_s=0.01, jitter_s=0),
                sleep=lambda _s: None,
            )
        assert calls["n"] == 1

    def test_gives_up_after_max_attempts(self) -> None:
        calls = {"n": 0}

        def fn() -> None:
            calls["n"] += 1
            raise _Boom()

        with pytest.raises(_Boom):
            retry_call(
                fn,
                is_retryable=lambda e: isinstance(e, _Boom),
                policy=RetryPolicy(max_attempts=3, base_delay_s=0.01, jitter_s=0),
                sleep=lambda _s: None,
            )
        assert calls["n"] == 3

    def test_honors_retry_after(self) -> None:
        sleeps: list[float] = []
        calls = {"n": 0}

        def fn() -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                raise _Boom()
            return "ok"

        retry_call(
            fn,
            is_retryable=lambda e: True,
            extract_retry_after=lambda e: 7.5,
            policy=RetryPolicy(max_attempts=3, base_delay_s=0.01, jitter_s=0),
            sleep=sleeps.append,
        )
        assert sleeps == [7.5]


# --------------------------------------------------------------------------- #
# Provider client fakes                                                       #
# --------------------------------------------------------------------------- #


def _fake_openai_response(text: str = VALID_JSON_RESPONSE) -> SimpleNamespace:
    msg = SimpleNamespace(content=text)
    choice = SimpleNamespace(finish_reason="stop", message=msg)
    return SimpleNamespace(
        id="resp_123",
        model="gpt-5.5",
        choices=[choice],
        usage=SimpleNamespace(
            prompt_tokens=200, completion_tokens=80, total_tokens=280
        ),
        # No model_dump on purpose — test the repr-fallback path.
    )


class _RecordingOpenAIClient:
    """Stand-in for ``openai.OpenAI`` chat.completions.create."""

    def __init__(
        self,
        response: Any,
        *,
        raise_first_n: int = 0,
        exc_factory: Any = None,
    ) -> None:
        self._response = response
        self._raise_first_n = raise_first_n
        self._exc_factory = exc_factory or (lambda: _FakeOpenAIRateLimit())
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Completions:
            def create(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                if outer._raise_first_n > 0:
                    outer._raise_first_n -= 1
                    raise outer._exc_factory()
                return outer._response

        class _Chat:
            def __init__(self) -> None:
                self.completions = _Completions()

        self.chat = _Chat()


class _FakeOpenAIRateLimit(Exception):
    """Mimics openai.RateLimitError by class name + status_code+headers."""

    status_code = 429

    def __init__(self) -> None:
        super().__init__("rate limited")
        self.response = SimpleNamespace(headers={"retry-after": "0.01"})


_FakeOpenAIRateLimit.__name__ = "RateLimitError"


def _fake_anthropic_response(text: str = VALID_JSON_RESPONSE) -> SimpleNamespace:
    block = SimpleNamespace(type="text", text=text)
    return SimpleNamespace(
        id="msg_123",
        model="claude-opus-4-6",
        stop_reason="end_turn",
        content=[block],
        usage=SimpleNamespace(input_tokens=300, output_tokens=70),
    )


class _RecordingAnthropicClient:
    def __init__(self, response: Any, *, raise_first_n: int = 0) -> None:
        self._response = response
        self._raise_first_n = raise_first_n
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Messages:
            def create(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                if outer._raise_first_n > 0:
                    outer._raise_first_n -= 1
                    raise RuntimeError("transient anthropic blip")
                return outer._response

        self.messages = _Messages()


def _fake_gemini_response(text: str = VALID_JSON_RESPONSE) -> SimpleNamespace:
    part = SimpleNamespace(text=text)
    cand = SimpleNamespace(
        content=SimpleNamespace(parts=[part]),
        finish_reason="STOP",
    )
    return SimpleNamespace(
        text=text,
        candidates=[cand],
        usage_metadata=SimpleNamespace(
            prompt_token_count=250,
            candidates_token_count=70,
            total_token_count=320,
        ),
    )


class _RecordingGeminiClient:
    def __init__(self, response: Any) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Models:
            def generate_content(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                return outer._response

        self.models = _Models()


# --------------------------------------------------------------------------- #
# OpenAI client                                                               #
# --------------------------------------------------------------------------- #


class TestOpenAIClient:
    def test_builds_messages_with_high_detail_image(
        self, label_request: LabelRequest
    ) -> None:
        fake = _RecordingOpenAIClient(_fake_openai_response())
        config = OpenAIClientConfig(
            model_name="gpt-5.5",
            reasoning_effort="xhigh",
            max_completion_tokens=1024,
        )
        client = OpenAIClient(config=config, client=fake)
        resp = client.label(label_request)

        assert isinstance(resp, LabelResponse)
        assert resp.error is None
        assert resp.label == "gen_ai"
        assert resp.prepared_image_sha256
        assert resp.prepared_image_mime_type == "image/jpeg"
        assert resp.prepared_image_byte_size > 0
        assert max(resp.prepared_image_width, resp.prepared_image_height) <= MAX_LONGEST_EDGE_PX
        assert resp.attempts == 1
        assert resp.latency_ms >= 0

        # Wire shape assertions.
        assert len(fake.calls) == 1
        kwargs = fake.calls[0]
        assert kwargs["model"] == "gpt-5.5"
        assert kwargs["response_format"] == {"type": "json_object"}
        assert kwargs["reasoning_effort"] == "xhigh"
        assert "reasoning" not in kwargs
        # GPT-5 family: no temperature in the standard shape.
        assert "temperature" not in kwargs
        assert kwargs["max_completion_tokens"] == 1024

        messages = kwargs["messages"]
        assert messages[0]["role"] == "system"
        user = messages[1]
        assert user["role"] == "user"
        # First content block: text. Second: image_url with detail=high.
        assert user["content"][0]["type"] == "text"
        assert "POLICY DOCUMENT" in user["content"][0]["text"]
        image_block = user["content"][1]
        assert image_block["type"] == "image_url"
        assert image_block["image_url"]["detail"] == "high"
        url = image_block["image_url"]["url"]
        assert url.startswith("data:image/jpeg;base64,")
        body = url.split(",", 1)[1]
        decoded = base64.b64decode(body)
        # Sha256 of the bytes that went on the wire matches the audit field.
        assert hashlib.sha256(decoded).hexdigest() == resp.prepared_image_sha256

    def test_invalid_reasoning_effort_raises_provider_error(self) -> None:
        client = OpenAIClient(
            config=OpenAIClientConfig(model_name="gpt-5.5", reasoning_effort="ultra"),
            client=object(),
        )

        with pytest.raises(ProviderError):
            client._build_api_params(messages=[])

    def test_default_response_format_is_json_object(self) -> None:
        # Hosted OpenAI/compat behavior must remain exactly json_object.
        client = OpenAIClient(
            config=OpenAIClientConfig(model_name="gpt-5.5"),
            client=object(),
        )
        params = client._build_api_params(messages=[])
        assert params["response_format"] == {"type": "json_object"}

    def test_config_honors_non_json_object_response_format(self) -> None:
        client = OpenAIClient(
            config=OpenAIClientConfig(
                model_name="local-model",
                response_format={"type": "text"},
            ),
            client=object(),
        )
        params = client._build_api_params(messages=[])
        assert params["response_format"] == {"type": "text"}

    def test_none_response_format_omits_param(self) -> None:
        client = OpenAIClient(
            config=OpenAIClientConfig(
                model_name="gpt-5.5", response_format=None
            ),
            client=object(),
        )
        params = client._build_api_params(messages=[])
        assert "response_format" not in params

    @pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high", "xhigh"])
    def test_cheap_reasoning_efforts_accepted(self, effort: str) -> None:
        client = OpenAIClient(
            config=OpenAIClientConfig(model_name="gpt-5.4-mini", reasoning_effort=effort),
            client=object(),
        )
        params = client._build_api_params(messages=[])
        assert params["reasoning_effort"] == effort

    def test_raw_payload_omits_image_messages(
        self, label_request: LabelRequest
    ) -> None:
        fake = _RecordingOpenAIClient(_fake_openai_response())
        config = OpenAIClientConfig(model_name="gpt-5.5")
        client = OpenAIClient(config=config, client=fake)
        resp = client.label(label_request)
        # The persisted payload deliberately drops messages (they're huge);
        # only the request_params dict is kept, plus the response body.
        rp = resp.raw_provider_payload
        assert rp["provider"] == "openai"
        assert "messages" not in rp.get("request_params", {})
        # to_dict() runs another defensive scrub.
        d = resp.to_dict()
        assert "data:image/jpeg;base64," not in repr(d)

    def test_retries_then_succeeds(self, label_request: LabelRequest) -> None:
        fake = _RecordingOpenAIClient(
            _fake_openai_response(),
            raise_first_n=2,
        )
        config = OpenAIClientConfig(model_name="gpt-5.5")
        client = OpenAIClient(config=config, client=fake)
        # Patch the module-level retry_call so it doesn't sleep for real.
        # The client uses default RetryPolicy; speed it up via monkeypatch
        # of time.sleep at the retries module level.
        import pipeline.providers.retries as retries_mod

        orig_sleep = retries_mod.time.sleep
        retries_mod.time.sleep = lambda _s: None  # type: ignore[assignment]
        try:
            resp = client.label(label_request)
        finally:
            retries_mod.time.sleep = orig_sleep  # type: ignore[assignment]

        assert resp.error is None
        assert resp.label == "gen_ai"
        assert resp.attempts == 3

    def test_provider_failure_returns_abstain(
        self, label_request: LabelRequest
    ) -> None:
        # Always raise -> retries exhausted -> abstain (NOT raise).
        class _Permanent(Exception):
            status_code = 400

        fake = _RecordingOpenAIClient(
            _fake_openai_response(),
            raise_first_n=99,
            exc_factory=_Permanent,
        )
        config = OpenAIClientConfig(model_name="gpt-5.5")
        client = OpenAIClient(config=config, client=fake)
        resp = client.label(label_request)
        assert resp.label == "abstain"
        assert resp.error and "provider_error" in resp.error
        # Audit metadata MUST still be populated even on the failure path.
        assert resp.prepared_image_sha256
        assert resp.prepared_image_byte_size > 0


# --------------------------------------------------------------------------- #
# Anthropic client                                                            #
# --------------------------------------------------------------------------- #


class TestAnthropicClient:
    def test_builds_image_block_and_metadata(
        self, label_request: LabelRequest
    ) -> None:
        fake = _RecordingAnthropicClient(_fake_anthropic_response())
        config = AnthropicClientConfig(
            model_name="claude-opus-4-6",
            max_tokens=800,
        )
        client = AnthropicClient(config=config, client=fake)
        resp = client.label(label_request)
        assert resp.error is None
        assert resp.label == "gen_ai"
        assert resp.prepared_image_sha256
        assert resp.prepared_image_mime_type == "image/jpeg"

        kw = fake.calls[0]
        assert kw["model"] == "claude-opus-4-6"
        assert kw["max_tokens"] == 800
        msg = kw["messages"][0]
        assert msg["role"] == "user"
        # Inspect the user content for an image block + decode the base64.
        image_blocks = [
            b
            for b in msg["content"]
            if isinstance(b, dict) and b.get("type") == "image"
        ]
        assert image_blocks, "expected at least one image block"
        src = image_blocks[0]["source"]
        assert src["type"] == "base64"
        assert src["media_type"] == "image/jpeg"
        decoded = base64.b64decode(src["data"])
        assert hashlib.sha256(decoded).hexdigest() == resp.prepared_image_sha256

    def test_thinking_budget_enables_extended_thinking(self) -> None:
        client = AnthropicClient(
            config=AnthropicClientConfig(
                model_name="claude-opus-4-6",
                max_tokens=33000,
                thinking_budget_tokens=32000,
            ),
            client=object(),
        )

        params = client._build_api_params(messages=[])

        assert params["thinking"] == {"type": "enabled", "budget_tokens": 32000}
        assert params["temperature"] == 1

    def test_raw_payload_scrubs_image_data(
        self, label_request: LabelRequest
    ) -> None:
        fake = _RecordingAnthropicClient(_fake_anthropic_response())
        config = AnthropicClientConfig(model_name="claude-opus-4-6")
        client = AnthropicClient(config=config, client=fake)
        resp = client.label(label_request)
        # No raw base64 data URL or huge blob should survive into the
        # persisted payload (or its serialized form).
        d = resp.to_dict()
        assert "data:image/jpeg;base64," not in repr(d)
        # And bytes_/data fields, if present, are sanitized.
        text_repr = repr(d)
        # The prepared image's first base64 chars should NOT show up anywhere.
        # We can't easily extract them here, but check that the sentinel is
        # the only image-shaped value remaining.
        assert IMAGE_OMITTED_SENTINEL in text_repr or "data" not in text_repr

    def test_provider_failure_returns_abstain(
        self, label_request: LabelRequest
    ) -> None:
        fake = _RecordingAnthropicClient(
            _fake_anthropic_response(),
            raise_first_n=99,
        )
        config = AnthropicClientConfig(model_name="claude-opus-4-6")
        client = AnthropicClient(config=config, client=fake)
        # Speed up retries.
        import pipeline.providers.retries as retries_mod

        orig_sleep = retries_mod.time.sleep
        retries_mod.time.sleep = lambda _s: None  # type: ignore[assignment]
        try:
            resp = client.label(label_request)
        finally:
            retries_mod.time.sleep = orig_sleep  # type: ignore[assignment]
        assert resp.label == "abstain"
        assert resp.prepared_image_sha256


# --------------------------------------------------------------------------- #
# Gemini client                                                               #
# --------------------------------------------------------------------------- #


class TestGeminiClient:
    def test_builds_inline_data_image_part(
        self, label_request: LabelRequest
    ) -> None:
        fake = _RecordingGeminiClient(_fake_gemini_response())
        config = GeminiClientConfig(model_name="gemini-3.1-pro-preview")
        client = GeminiClient(config=config, client=fake)
        resp = client.label(label_request)
        assert resp.error is None
        assert resp.label == "gen_ai"
        assert resp.prepared_image_sha256
        assert resp.prepared_image_mime_type == "image/jpeg"

        kw = fake.calls[0]
        assert kw["model"] == "gemini-3.1-pro-preview"
        # Walk the contents and find the inline_data block.
        contents = kw["contents"]
        # Contents may be a list of dicts with parts.
        parts: list[dict[str, Any]] = []
        for entry in contents:
            if isinstance(entry, dict) and "parts" in entry:
                parts.extend(p for p in entry["parts"] if isinstance(p, dict))
        inline = [p for p in parts if "inline_data" in p]
        assert inline, "expected at least one inline_data part"
        idata = inline[0]["inline_data"]
        assert idata["mime_type"] == "image/jpeg"
        decoded = base64.b64decode(idata["data"])
        assert hashlib.sha256(decoded).hexdigest() == resp.prepared_image_sha256

    def test_thinking_budget_and_output_cap_are_added_to_generation_config(self) -> None:
        client = GeminiClient(
            config=GeminiClientConfig(
                model_name="gemini-3.1-pro-preview",
                thinking_budget_tokens=-1,
                max_output_tokens=2000,
            ),
            client=object(),
        )

        params = client._build_api_params(contents=[])

        assert params["config"]["thinking_config"] == {"thinking_budget": -1}
        assert params["config"]["max_output_tokens"] == 2000

    def test_json_schema_is_added_to_generation_config(self) -> None:
        client = GeminiClient(
            config=GeminiClientConfig(model_name="gemini-3.1-pro-preview"),
            client=object(),
        )

        params = client._build_api_params(contents=[])
        schema = params["config"]["response_schema"]

        assert params["config"]["response_mime_type"] == "application/json"
        assert schema["type"] == "object"
        assert schema["required"] == list(LABELING_RESPONSE_KEYS)
        assert schema["property_ordering"] == list(LABELING_RESPONSE_KEYS)
        assert schema["properties"]["label"]["enum"] == [
            "gen_ai",
            "not_gen_ai",
            "violative",
            "non_violative",
        ]

    def test_raw_payload_scrubs_inline_data(
        self, label_request: LabelRequest
    ) -> None:
        fake = _RecordingGeminiClient(_fake_gemini_response())
        config = GeminiClientConfig(model_name="gemini-3.1-pro-preview")
        client = GeminiClient(config=config, client=fake)
        resp = client.label(label_request)
        d = resp.to_dict()
        assert "data:image/jpeg;base64," not in repr(d)


# --------------------------------------------------------------------------- #
# Registry                                                                    #
# --------------------------------------------------------------------------- #


class TestRegistry:
    def test_all_specs_have_known_provider(self) -> None:
        for spec in MODEL_REGISTRY.values():
            assert spec.provider in {"openai", "anthropic", "gemini", "local"}
            assert spec.phase in {1, 2}

    def test_cheap_and_local_specs_registered(self) -> None:
        for model_id in (
            "openai/gpt-5.4-mini-low",
            "anthropic/claude-sonnet-4-6",
            "google/gemini-3.5-flash",
            "google/gemini-3-flash-preview",
            "google/gemini-3.1-flash-lite",
            "local/qwen3.6-27b",
            "local/qwen3.6-27b-low",
            "local/qwen3.6-35b-a3b",
            "local/gemma-4-26b-a4b-qat",
        ):
            assert model_id in MODEL_REGISTRY

    def test_new_models_registered(self) -> None:
        # gpt-5.5-low (HIGH tier, phase 1), sonnet-5 + haiku-4-5 variants (phase 2).
        assert MODEL_REGISTRY["openai/gpt-5.5-low"].phase == 1
        assert MODEL_REGISTRY["openai/gpt-5.5-low"].provider_model_name == "gpt-5.5"
        for model_id in (
            "anthropic/claude-sonnet-5-low",
            "anthropic/claude-sonnet-5-medium",
            "anthropic/claude-haiku-4-5-low",
            "anthropic/claude-haiku-4-5-medium",
        ):
            assert MODEL_REGISTRY[model_id].provider == "anthropic"

    def test_gpt55_low_reasoning_config(self) -> None:
        client = build_client(
            "openai/gpt-5.5-low",
            client=_RecordingOpenAIClient(_fake_openai_response()),
        )
        assert isinstance(client, OpenAIClient)
        assert client.config.reasoning_effort == "low"
        assert client.config.max_completion_tokens == 2000

    def test_new_anthropic_models_visible_cap_and_no_extended_thinking(self) -> None:
        for model_id in ("anthropic/claude-sonnet-5-low", "anthropic/claude-haiku-4-5-low"):
            client = build_client(
                model_id,
                client=_RecordingAnthropicClient(_fake_anthropic_response()),
            )
            assert isinstance(client, AnthropicClient)
            # Visible output capped at the shared 1000 budget; no extended think.
            assert client.config.max_tokens == 1000
            assert client.config.thinking_budget_tokens is None

        # haiku-4-5 (pre-Claude-5 gen) keeps LEGACY extended thinking: the
        # combined max_tokens cap MUST exceed the budget or the API 400s every
        # call (this exact bug killed a live cascade tier-2 run). Combined =
        # thinking budget + the shared 1000-token visible cap.
        client = build_client(
            "anthropic/claude-haiku-4-5-medium",
            client=_RecordingAnthropicClient(_fake_anthropic_response()),
        )
        assert isinstance(client, AnthropicClient)
        assert client.config.thinking_budget_tokens == 4000
        assert client.config.thinking_effort is None
        assert client.config.max_tokens == 5000

        # sonnet-5 (Claude 5 gen) uses ADAPTIVE thinking: effort is sent, the
        # legacy budget is NOT (it only sizes max_tokens headroom).
        client = build_client(
            "anthropic/claude-sonnet-5-medium",
            client=_RecordingAnthropicClient(_fake_anthropic_response()),
        )
        assert isinstance(client, AnthropicClient)
        assert client.config.thinking_effort == "medium"
        assert client.config.thinking_budget_tokens is None
        assert client.config.max_tokens == 5000

    def test_anthropic_extended_thinking_max_tokens_always_exceeds_budget(self) -> None:
        # Registry-wide invariant: every anthropic thinking entry must produce
        # a max_tokens cap that exceeds its declared thinking budget (legacy
        # scheme 400s otherwise; adaptive needs the headroom for thinking).
        for model_id, spec in MODEL_REGISTRY.items():
            if spec.provider != "anthropic" or not spec.params.get("thinking_budget_tokens"):
                continue
            client = build_client(
                model_id,
                client=_RecordingAnthropicClient(_fake_anthropic_response()),
            )
            assert client.config.max_tokens > int(spec.params["thinking_budget_tokens"]), model_id
            if client.config.thinking_effort is None:
                assert client.config.max_tokens > client.config.thinking_budget_tokens, model_id

    def test_build_client_local_routes_to_openai_with_base_url(self) -> None:
        from pipeline.providers.registry import local_base_url

        for model_id, vendor in (
            ("local/qwen3.6-27b", "qwen/qwen3.6-27b"),
            ("local/qwen3.6-27b-low", "qwen/qwen3.6-27b"),
            ("local/qwen3.6-35b-a3b", "qwen/qwen3.6-35b-a3b"),
            ("local/gemma-4-26b-a4b-qat", "google/gemma-4-26b-a4b-qat"),
        ):
            client = build_client(
                model_id,
                client=_RecordingOpenAIClient(_fake_openai_response()),
            )
            assert isinstance(client, OpenAIClient)
            assert client.config.model_name == vendor
            assert client.config.base_url == local_base_url()
            # LM Studio rejects json_object; local path must wire text mode
            # and _build_api_params must emit it on the wire.
            assert client.config.response_format == {"type": "text"}
            params = client._build_api_params(messages=[])
            assert params["response_format"] == {"type": "text"}

    def test_qwen_local_reasoning_controls(self) -> None:
        off = build_client(
            "local/qwen3.6-27b",
            client=_RecordingOpenAIClient(_fake_openai_response()),
        )
        low = build_client(
            "local/qwen3.6-27b-low",
            client=_RecordingOpenAIClient(_fake_openai_response()),
        )
        moe = build_client(
            "local/qwen3.6-35b-a3b",
            client=_RecordingOpenAIClient(_fake_openai_response()),
        )

        assert off.config.reasoning_effort == "none"
        assert off._build_api_params(messages=[])["reasoning_effort"] == "none"
        assert low.config.reasoning_effort == "low"
        assert moe.config.reasoning_effort == "none"

    def test_local_reasoning_toggle_overrides_qwen_and_gemma(self) -> None:
        qwen_off = build_client(
            "local/qwen3.6-27b",
            client=_RecordingOpenAIClient(_fake_openai_response()),
            local_reasoning_on=False,
        )
        qwen_on = build_client(
            "local/qwen3.6-27b",
            client=_RecordingOpenAIClient(_fake_openai_response()),
            local_reasoning_on=True,
        )
        gemma_off = build_client(
            "local/gemma-4-26b-a4b-qat",
            client=_RecordingOpenAIClient(_fake_openai_response()),
            local_reasoning_on=False,
        )
        gemma_on = build_client(
            "local/gemma-4-26b-a4b-qat",
            client=_RecordingOpenAIClient(_fake_openai_response()),
            local_reasoning_on=True,
        )

        qwen_off_params = qwen_off._build_api_params(messages=[])
        qwen_on_params = qwen_on._build_api_params(messages=[])
        gemma_off_params = gemma_off._build_api_params(messages=[])
        gemma_on_params = gemma_on._build_api_params(messages=[])

        assert qwen_off_params["reasoning_effort"] == "none"
        assert qwen_off_params["max_completion_tokens"] == 4000
        assert qwen_on_params["reasoning_effort"] == "low"
        assert qwen_on_params["max_completion_tokens"] == 6000
        assert gemma_off_params["reasoning_effort"] == "none"
        assert gemma_off_params["max_completion_tokens"] == 4000
        assert gemma_on_params["reasoning_effort"] == "medium"
        assert gemma_on_params["max_completion_tokens"] == 6000

    def test_local_reasoning_takes_an_explicit_effort(self) -> None:
        """The speed test sets Inkling to none, minimal or low by name."""
        for effort, budget in (("none", 4000), ("minimal", 4000), ("low", 6000)):
            client = build_client(
                "local/inkling-2-mini",
                client=_RecordingOpenAIClient(_fake_openai_response()),
                local_reasoning_on=effort,
            )
            params = client._build_api_params(messages=[])
            assert params["reasoning_effort"] == effort
            assert params["max_completion_tokens"] == budget
        with pytest.raises(ValueError):
            build_client(
                "local/inkling-2-mini",
                client=_RecordingOpenAIClient(_fake_openai_response()),
                local_reasoning_on="maximum",
            )

    def test_local_endpoint_never_receives_the_hosted_openai_key(self, monkeypatch) -> None:
        """A local server is another address, often over plain http. The
        OpenAI key must not be sent to it as the bearer token."""
        import openai

        from pipeline.providers import auth as _auth
        from pipeline.providers.openai_client import OpenAIClientConfig

        seen: list[dict[str, Any]] = []

        class _FakeSDK:
            def __init__(self, **kwargs: Any) -> None:
                seen.append(kwargs)

        monkeypatch.setattr(openai, "OpenAI", _FakeSDK)
        monkeypatch.setattr(_auth, "_loaded", True)  # keep any real .env out of the test
        monkeypatch.setenv("OPENAI_API_KEY", "sk-hosted-secret")
        monkeypatch.setenv("RUSH_LOCAL_BASE_URL", "http://workstation.example:1234/v1")
        monkeypatch.delenv("RUSH_LOCAL_API_KEY", raising=False)

        client = build_client("local/qwen3.8-27b")
        assert client.config.api_key_env_var == _auth.LOCAL_API_KEY_VAR
        client._ensure_client()
        assert seen[-1]["base_url"] == "http://workstation.example:1234/v1"
        assert seen[-1]["api_key"] == _auth.LOCAL_API_KEY_PLACEHOLDER

        # A token set for the local server is used, and only that one.
        monkeypatch.setenv("RUSH_LOCAL_API_KEY", "lm-studio-token")
        build_client("local/gemma-4-26b-a4b-qat")._ensure_client()
        assert seen[-1]["api_key"] == "lm-studio-token"

        # Even a config that names the OpenAI variable cannot leak it to a base_url.
        monkeypatch.delenv("RUSH_LOCAL_API_KEY", raising=False)
        OpenAIClient(config=OpenAIClientConfig(
            model_name="any", base_url="http://workstation.example:1234/v1",
        ))._ensure_client()
        assert seen[-1]["api_key"] == _auth.LOCAL_API_KEY_PLACEHOLDER
        assert all(kwargs["api_key"] != "sk-hosted-secret" for kwargs in seen)

        # The hosted path is unchanged: it still gets the OpenAI key and no base_url.
        build_client("openai/gpt-6-luna-low")._ensure_client()
        assert seen[-1]["api_key"] == "sk-hosted-secret" and "base_url" not in seen[-1]

    def test_local_calls_get_a_long_limit_and_no_retry_after_a_timeout(self, monkeypatch) -> None:
        """A slow local model needs minutes per image. Its call gets a longer
        limit than a hosted one, the SDK adds no silent retries, and a timed
        out local call is not repeated (measured: 6 retries x 2 min = 37 min
        per image with the old settings)."""
        import httpx
        import openai

        from pipeline.providers import registry as _registry

        seen: list[dict[str, Any]] = []

        class _FakeSDK:
            def __init__(self, **kwargs: Any) -> None:
                seen.append(kwargs)

        monkeypatch.setattr(openai, "OpenAI", _FakeSDK)
        monkeypatch.delenv("RUSH_LOCAL_TIMEOUT_S", raising=False)
        local = build_client("local/inkling-2-mini")
        assert local.config.request_timeout_s == _registry.DEFAULT_LOCAL_TIMEOUT_S == 600.0
        local._ensure_client()
        # A machine that is switched off is found out within seconds.
        assert seen[-1]["timeout"] == httpx.Timeout(600.0, connect=10.0) and seen[-1]["max_retries"] == 0

        monkeypatch.setenv("RUSH_LOCAL_TIMEOUT_S", "900")
        assert build_client("local/qwen3.8-27b").config.request_timeout_s == 900.0
        for bad in ("zero", "0", "-5"):
            monkeypatch.setenv("RUSH_LOCAL_TIMEOUT_S", bad)
            assert _registry.local_request_timeout_s() == 600.0

        hosted = build_client("openai/gpt-6-luna-low")
        assert hosted.config.request_timeout_s == 120.0

        request = httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
        timeout = openai.APITimeoutError(request=request)
        assert local._is_retryable(timeout) is False
        assert hosted._is_retryable(timeout) is True
        # A refused connection (server restarting) is still retried locally.
        assert local._is_retryable(openai.APIConnectionError(request=request)) is True

    def test_a_hanging_haiku_request_is_given_up_early_and_sent_again(self) -> None:
        import anthropic
        import httpx

        haiku = build_client("anthropic/claude-haiku-5-5-low")
        assert haiku.config.request_timeout_s == 45.0 and "request_timeout_s" not in haiku.config.extra_params
        assert build_client("anthropic/claude-sonnet-5-5-medium").config.request_timeout_s == 120.0
        timeout = anthropic.APITimeoutError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
        assert haiku._is_retryable(timeout) is True

    def test_local_base_url_env_override(self, monkeypatch) -> None:
        from pipeline.providers import registry as _registry

        monkeypatch.setenv("RUSH_LOCAL_BASE_URL", "http://example:9999/v1")
        assert _registry.local_base_url() == "http://example:9999/v1"

    def test_sonnet_spec_has_no_extended_thinking(self) -> None:
        client = build_client(
            "anthropic/claude-sonnet-4-6",
            client=_RecordingAnthropicClient(_fake_anthropic_response()),
        )
        assert isinstance(client, AnthropicClient)
        assert client.config.thinking_budget_tokens is None

    def test_mini_low_reasoning_config(self) -> None:
        client = build_client(
            "openai/gpt-5.4-mini-low",
            client=_RecordingOpenAIClient(_fake_openai_response()),
        )
        assert isinstance(client, OpenAIClient)
        assert client.config.reasoning_effort == "low"

    def test_list_models_filter_by_phase(self) -> None:
        cold = list_models(phase=1)
        assert cold and all(s.phase == 1 for s in cold)

    def test_build_client_returns_correct_subclass(self) -> None:
        # Pre-build fake transports so no SDK is touched.
        c1 = build_client(
            "openai/gpt-5.5",
            client=_RecordingOpenAIClient(_fake_openai_response()),
        )
        c2 = build_client(
            "anthropic/claude-opus-4-6",
            client=_RecordingAnthropicClient(_fake_anthropic_response()),
        )
        c3 = build_client(
            "google/gemini-3.1-pro-preview",
            client=_RecordingGeminiClient(_fake_gemini_response()),
        )
        assert isinstance(c1, OpenAIClient)
        assert isinstance(c2, AnthropicClient)
        assert isinstance(c3, GeminiClient)

    def test_registry_runtime_defaults_and_overrides(self) -> None:
        openai = build_client(
            "openai/gpt-5.5",
            client=_RecordingOpenAIClient(_fake_openai_response()),
        )
        assert isinstance(openai, OpenAIClient)
        assert openai.config.reasoning_effort == "xhigh"

        openai_override = build_client(
            "openai/gpt-5.5",
            client=_RecordingOpenAIClient(_fake_openai_response()),
            reasoning_effort="high",
        )
        assert isinstance(openai_override, OpenAIClient)
        assert openai_override.config.reasoning_effort == "high"

        anthropic = build_client(
            "anthropic/claude-opus-4-7",
            client=_RecordingAnthropicClient(_fake_anthropic_response()),
        )
        assert isinstance(anthropic, AnthropicClient)
        assert anthropic.config.thinking_budget_tokens is None
        assert anthropic.config.thinking_effort == "high"
        assert anthropic.config.max_tokens == 33000

        gemini = build_client(
            "google/gemini-3.1-pro-preview",
            client=_RecordingGeminiClient(_fake_gemini_response()),
        )
        assert isinstance(gemini, GeminiClient)
        assert gemini.config.thinking_budget_tokens == 8000
        # Visible output cap set to the shared 1000 budget; thinking pool
        # (8000) is separate and unchanged, so reasoning still has room.
        assert gemini.config.max_output_tokens == 1000

    @pytest.mark.parametrize(
        ("model_id", "vendor_model"),
        [
            ("openai/gpt-5.5-medium", "gpt-5.5"),
            ("openai/gpt-5.4-mini-medium", "gpt-5.4-mini"),
        ],
    )
    def test_openai_medium_reasoning_variants_build_client_config(
        self,
        model_id: str,
        vendor_model: str,
    ) -> None:
        client = build_client(
            model_id,
            client=_RecordingOpenAIClient(_fake_openai_response()),
        )

        assert isinstance(client, OpenAIClient)
        assert client.config.model_name == vendor_model
        assert client.config.reasoning_effort == "medium"
        assert client.config.max_completion_tokens == 2000

    @pytest.mark.parametrize(
        ("model_id", "vendor_model", "reasoning_effort", "max_completion_tokens"),
        [
            # Combined (reasoning+visible) budget lowered from 10000 to a sane
            # bound = reasoning headroom + visible output. High/xhigh -> 4000.
            ("openai/gpt-5.5-xhigh", "gpt-5.5", "xhigh", 4000),
            ("openai/gpt-5.5-high", "gpt-5.5", "high", 4000),
            ("openai/gpt-5.5-low", "gpt-5.5", "low", 2000),
            ("openai/gpt-5.4-mini-xhigh", "gpt-5.4-mini", "xhigh", 4000),
            ("openai/gpt-5.4-mini-high", "gpt-5.4-mini", "high", 4000),
            ("openai/gpt-5.4-mini-low", "gpt-5.4-mini", "low", 2000),
        ],
    )
    def test_openai_reasoning_variants_build_client_config(
        self,
        model_id: str,
        vendor_model: str,
        reasoning_effort: str,
        max_completion_tokens: int,
    ) -> None:
        client = build_client(
            model_id,
            client=_RecordingOpenAIClient(_fake_openai_response()),
        )

        assert isinstance(client, OpenAIClient)
        assert client.config.model_name == vendor_model
        assert client.config.reasoning_effort == reasoning_effort
        assert client.config.max_completion_tokens == max_completion_tokens

    def test_build_client_unknown_model_raises(self) -> None:
        with pytest.raises(KeyError):
            build_client("nope/nope")


# --------------------------------------------------------------------------- #
# Cross-provider invariants (the X1↔X2 contract)                              #
# --------------------------------------------------------------------------- #


class TestProviderInvariants:

    def test_provider_prompt_aliases_use_shared_policy_grounded_prompt(self) -> None:
        assert OPENAI_SYSTEM_PROMPT == LABELING_SYSTEM_PROMPT
        assert ANTHROPIC_SYSTEM_PROMPT == LABELING_SYSTEM_PROMPT
        assert GEMINI_SYSTEM_PROMPT == LABELING_SYSTEM_PROMPT
        assert OPENAI_USER_PROMPT == LABELING_USER_INSTRUCTIONS
        assert ANTHROPIC_USER_PROMPT == LABELING_USER_INSTRUCTIONS
        assert GEMINI_USER_PROMPT == LABELING_USER_INSTRUCTIONS
        assert "policy_citations" in LABELING_SYSTEM_PROMPT
        assert "policy_quotes" in LABELING_SYSTEM_PROMPT

    @pytest.mark.parametrize(
        "make_client",
        [
            lambda: OpenAIClient(
                config=OpenAIClientConfig(model_name="gpt-5.5"),
                client=_RecordingOpenAIClient(_fake_openai_response()),
            ),
            lambda: AnthropicClient(
                config=AnthropicClientConfig(model_name="claude-opus-4-6"),
                client=_RecordingAnthropicClient(_fake_anthropic_response()),
            ),
            lambda: GeminiClient(
                config=GeminiClientConfig(model_name="gemini-3.1-pro-preview"),
                client=_RecordingGeminiClient(_fake_gemini_response()),
            ),
        ],
        ids=["openai", "anthropic", "gemini"],
    )
    def test_every_client_populates_prepared_image_metadata(
        self,
        make_client: Any,
        label_request: LabelRequest,
    ) -> None:
        client = make_client()
        resp = client.label(label_request)
        # The X2 contract: every label record has these audit fields set.
        assert resp.prepared_image_sha256, f"{type(client).__name__} missing sha256"
        assert resp.prepared_image_width > 0
        assert resp.prepared_image_height > 0
        assert resp.prepared_image_byte_size > 0
        assert resp.prepared_image_mime_type == "image/jpeg"


class TestGeminiChatTransport:
    """Text-only Gemini chat path for drafter/gate agents (r56 — Attila:
    gemini-3.1-flash as a gate option)."""

    def test_registry_dispatches_gemini_chat_lazily(self) -> None:
        # Construction must never authenticate or touch the network — the
        # SDK client is built lazily on the first call.
        from pipeline.providers.registry import get_chat_callable

        chat = get_chat_callable("google/gemini-3.5-flash")
        assert callable(chat)

    def test_message_mapping_and_usage_sink(self, monkeypatch: Any) -> None:
        from pipeline.providers import gemini_chat

        recorded: dict[str, Any] = {}

        class _FakeModels:
            def generate_content(self, **kwargs: Any):
                recorded.update(kwargs)
                return {
                    "candidates": [
                        {"content": {"parts": [{"text": '{"decision":"accept"}'}]}}
                    ],
                    "usage_metadata": {
                        "prompt_token_count": 120,
                        "candidates_token_count": 30,
                        "cached_content_token_count": 40,
                    },
                }

        class _FakeClient:
            models = _FakeModels()

        # Intercept BOTH the secret lookup and the SDK client so the lazy
        # auth path can never reach the network.
        monkeypatch.setattr(gemini_chat.auth, "get_secret", lambda var: "test-key")
        import google.genai as genai_module

        monkeypatch.setattr(genai_module, "Client", lambda **kw: _FakeClient())

        sink: list[dict[str, Any]] = []
        chat = gemini_chat.policy_chat_callable(
            "google/gemini-3.5-flash", usage_sink=sink
        )
        out = chat([
            {"role": "system", "content": "You are the gate."},
            {"role": "user", "content": "verdict?"},
        ])
        assert out == '{"decision":"accept"}'
        assert recorded["model"] == "gemini-3.5-flash"
        assert recorded["config"]["system_instruction"] == "You are the gate."
        assert recorded["contents"] == [
            {"role": "user", "parts": [{"text": "verdict?"}]}
        ]
        assert sink == [{
            "model_id": "google/gemini-3.5-flash",
            "input_tokens": 120,
            "output_tokens": 30,
            "cached_input_tokens": 40,
        }]

    def test_spec_for_rejects_non_gemini(self) -> None:
        from pipeline.providers.gemini_chat import _spec_for

        with pytest.raises(ValueError):
            _spec_for("local/qwen2.5-vl-7b")
        with pytest.raises(KeyError):
            _spec_for("google/not-a-model")

    def test_gate_validator_accepts_google_models(self) -> None:
        from pipeline.web._safety import validate_experiment_payload
        from tests.test_web_server import _experiment_payload

        request = validate_experiment_payload(
            _experiment_payload(gate_model="google/gemini-3.5-flash")
        )
        assert request["gate_model"] == "google/gemini-3.5-flash"


@pytest.mark.parametrize("model,effort", [
    ("claude-haiku-5-5", "low"),
    ("claude-sonnet-5-5", "medium"),
    ("claude-opus-5-5", "medium"),
    ("claude-sonnet-5-6", "low"),
    ("claude-opus-5-6", "low"),
    ("claude-fable-5-2", "high"),
])
def test_adaptive_benchmark_requests(model, effort, label_request):
    from dataclasses import replace

    model_id = f"anthropic/{model}-{effort}"
    fake = _RecordingAnthropicClient(_fake_anthropic_response())
    result = build_client(model_id, client=fake).label(replace(label_request, model_id=model_id))
    assert result.error is None
    request = fake.calls[0]
    assert request["model"] == model
    assert request["thinking"] == {"type": "adaptive"}
    if model == "claude-haiku-5-5":
        assert request["output_config"]["effort"] == effort
        fmt = request["output_config"]["format"]
        assert fmt["type"] == "json_schema"
        assert fmt["schema"]["properties"]["label"]["enum"] == ["gen_ai", "not_gen_ai"]
        assert "image_id" not in fmt["schema"]["properties"]
    else:
        assert request["output_config"] == {"effort": effort}
    assert "temperature" not in request


@pytest.mark.parametrize("name,lm_studio_id,effort", [
    ("qwen3.8-27b", "qwen/qwen3.8-27b", "none"),
    ("qwen4-35b-a3b", "qwen/qwen4-35b-a3b", "none"),
    # Inkling cannot switch reasoning fully off; it starts at its low end.
    ("inkling-2-mini", "thinkingmachines/inkling-2-mini", "low"),
])
def test_local_benchmarks_use_lm_studio(name, lm_studio_id, effort, label_request):
    from dataclasses import replace

    model_id = f"local/{name}"
    fake = _RecordingOpenAIClient(_fake_openai_response())
    result = build_client(model_id, client=fake).label(replace(label_request, model_id=model_id))
    assert result.error is None and result.cost_usd == 0
    request = fake.calls[0]
    assert request["model"] == lm_studio_id
    assert request["response_format"] == {"type": "text"}
    assert request["reasoning_effort"] == effort


@pytest.mark.parametrize("name", ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash"])
def test_gemini_benchmarks_include_thought_tokens(name, label_request):
    from dataclasses import replace

    model_id = f"google/{name}"
    answer = _fake_gemini_response()
    answer.usage_metadata.thoughts_token_count = 40
    fake = _RecordingGeminiClient(answer)
    result = build_client(model_id, client=fake).label(replace(label_request, model_id=model_id))
    assert result.error is None
    assert fake.calls[0]["model"] == name
    assert {"temperature", "top_p", "top_k"}.isdisjoint(fake.calls[0]["config"])
    assert result.output_tokens == 110


def test_luna_keeps_context_tier_and_cache_writes_in_batch(label_request):
    from dataclasses import replace

    model_id = "openai/gpt-6-luna-low"
    items = [{**json.loads(VALID_JSON_RESPONSE), "image_id": key} for key in ("img001", "img002")]
    answer = _fake_openai_response(json.dumps({"items": items}))
    answer.usage.prompt_tokens = 300001
    answer.usage.prompt_tokens_details = SimpleNamespace(cached_tokens=5000, cache_write_tokens=1001)
    fake = _RecordingOpenAIClient(answer)
    batch = [replace(label_request, model_id=model_id, image_id=str(i)) for i in range(2)]
    result = build_client(model_id, client=fake).batch_label(batch)
    assert fake.calls[0]["model"] == "gpt-6-luna"
    assert fake.calls[0]["reasoning_effort"] == "low"
    assert [r.image_id for r in result] == ["0", "1"] and all(r.error is None for r in result)
    assert all(item.request_input_tokens == 300001 for item in result)
    assert sum(item.cache_creation_input_tokens for item in result) == 1001
    assert sum(item.input_tokens for item in result) == 300001
    expected = (294000 * .20 + 5000 * .02 + 1001 * .25 + 80 * .75) / 1e6
    assert sum(item.cost_usd for item in result) == pytest.approx(expected)


def test_a_cut_off_reply_keeps_its_billed_usage(label_request):
    """A reply that spent the whole output cap on reasoning has no JSON, but
    it was billed: the abstains carry the usage so the runner can book it."""
    from dataclasses import replace

    model_id = "openai/gpt-6-luna-low"
    cut = _fake_openai_response("")
    cut.usage.prompt_tokens, cut.usage.completion_tokens = 8000, 2000
    cut.usage.prompt_tokens_details = SimpleNamespace(cached_tokens=0, cache_write_tokens=8000)
    batch = [replace(label_request, model_id=model_id, image_id=str(i)) for i in range(4)]
    fake = _RecordingOpenAIClient(cut)
    result = build_client(model_id, client=fake).batch_label(batch)
    # The per-image cap (2,000 for Luna) is scaled with the batch.
    assert fake.calls[0]["max_completion_tokens"] == 8000
    assert {item.error for item in result} == {"parse_failed"}
    assert sum(item.input_tokens for item in result) == 8000
    assert sum(item.output_tokens for item in result) == 2000
    assert all(item.request_input_tokens == 8000 for item in result)
    expected = (8000 * 0.10 * 1.25 + 2000 * 0.50) / 1e6
    assert sum(item.cost_usd for item in result) == pytest.approx(expected)

    single = _fake_openai_response("")
    single.usage.prompt_tokens, single.usage.completion_tokens = 2000, 2000
    one = build_client(model_id, client=_RecordingOpenAIClient(single)).label(
        replace(label_request, model_id=model_id))
    assert one.error == "parse_failed" and one.output_tokens == 2000
    assert one.cost_usd == pytest.approx((2000 * 0.10 + 2000 * 0.50) / 1e6)


@pytest.mark.parametrize("name,effort", [
    ("gpt-6.1-terra", "low"),
    ("gpt-6.2-sol", "medium"),
    ("gpt-6.3-astra", "medium"),
])
def test_gpt6_tiers_send_an_explicit_effort(name, effort, label_request):
    from dataclasses import replace

    model_id = f"openai/{name}-{effort}"
    fake = _RecordingOpenAIClient(_fake_openai_response())
    result = build_client(model_id, client=fake).label(replace(label_request, model_id=model_id))
    assert result.error is None
    request = fake.calls[0]
    assert request["model"] == name
    # Sol and Astra reject "none", so no GPT-6 entry may fall back to it.
    assert request["reasoning_effort"] == effort
    assert "temperature" not in request


@pytest.mark.parametrize("name,level,cap", [
    ("gemini-helium", "low", 32768),
    ("gemini-4-neon", "medium", 32768),
    ("gemini-4-carbon", "medium", 32768),
    ("gemini-3.8-flash", "low", 4000),
])
def test_gemini_4_requests_leave_room_for_thinking(name, level, cap, label_request):
    from dataclasses import replace

    from pipeline.providers import gemini_chat

    model_id = f"google/{name}-{level}"
    fake = _RecordingGeminiClient(_fake_gemini_response())
    result = build_client(model_id, client=fake).label(replace(label_request, model_id=model_id))
    assert result.error is None
    assert fake.calls[0]["model"] == name
    config = fake.calls[0]["config"]
    # A level replaces the token budget. Thinking counts toward the cap on
    # Gemini 4 and Helium, so those entries carry Google's 32,768 minimum.
    assert config["thinking_config"] == {"thinking_level": level.upper()}
    assert config["max_output_tokens"] == cap
    assert {"temperature", "top_p", "top_k"}.isdisjoint(config)
    # The drafter and gate transport never gets less room than the judge.
    assert gemini_chat._spec_for(model_id) == (name, max(cap, 8000))


def test_gemini_batch_is_one_call_with_an_items_array(label_request):
    """Gemini had no batch path, so --batch-size never reached it (2026-12-20)."""
    from dataclasses import replace

    model_id = "google/gemini-3.1-flash-lite"
    one = json.loads(VALID_JSON_RESPONSE)
    items = [{**one, "image_id": "img002", "label": "not_gen_ai"}, {**one, "image_id": "img001"}]
    answer = _fake_gemini_response(json.dumps({"items": items}))
    answer.usage_metadata.cached_content_token_count = 100
    fake = _RecordingGeminiClient(answer)
    batch = [replace(label_request, model_id=model_id, image_id=i) for i in ("a", "b")]
    result = build_client(model_id, client=fake).batch_label(batch)
    assert len(fake.calls) == 1
    parts = fake.calls[0]["contents"][0]["parts"]
    assert "BATCH MODE" in parts[0]["text"] and "[POLICY DOCUMENT]" in parts[0]["text"]
    assert [p.get("text") for p in parts[1::2]] == ["IMAGE 1 image_id=img001", "IMAGE 2 image_id=img002"]
    schema = fake.calls[0]["config"]["response_schema"]
    assert schema["properties"]["items"]["items"]["required"][0] == "image_id"
    assert [r.image_id for r in result] == ["a", "b"] and {r.error for r in result} == {None}
    assert [r.label for r in result] == ["gen_ai", "not_gen_ai"]
    assert sum(r.input_tokens for r in result) == 250
    assert all(r.request_input_tokens == 250 for r in result)
    assert sum(r.cost_usd for r in result) > 0


def test_gemini_batch_without_items_abstains_but_keeps_usage(label_request):
    from dataclasses import replace

    model_id = "google/gemini-3.1-flash-lite"
    fake = _RecordingGeminiClient(_fake_gemini_response(""))
    batch = [replace(label_request, model_id=model_id, image_id=str(i)) for i in range(3)]
    result = build_client(model_id, client=fake).batch_label(batch)
    assert {r.error for r in result} == {"parse_failed"}
    assert sum(r.input_tokens for r in result) == 250
