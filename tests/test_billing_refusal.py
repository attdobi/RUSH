"""Billing and access refusals stop a paid run instead of being retried or stored
as ordinary abstentions (Attila, 20 December 2026: tell him straight away if a
provider's billing fails). An account that is only out of prepaid credit gets time
to top itself up first. No live calls."""
from __future__ import annotations

import json
import threading

import httpx
import pytest

from pipeline.experiment import judge_pass
from pipeline.policy_diff import _call_chat_with_retries
from pipeline.providers import retries
from pipeline.providers.base import (
    BILLING_REFUSAL_MARK, is_billing_refusal, is_out_of_credit, provider_error_text,
)
from pipeline.providers.gemini_client import GeminiClient
from pipeline.providers.openai_client import OpenAIClient, OpenAIClientConfig


def _err(message: str = "", **attrs) -> Exception:
    exc = Exception(message)
    for key, value in attrs.items():
        setattr(exc, key, value)
    return exc


def _openai_error(status: int, code: str, message: str):
    import openai

    cls = {429: openai.RateLimitError, 401: openai.AuthenticationError}[status]
    request = httpx.Request("POST", "https://api.openai.example/v1/chat/completions")
    return cls(message, response=httpx.Response(status, request=request),
               body={"code": code, "message": message})


@pytest.mark.parametrize("exc", [
    _openai_error(429, "insufficient_quota",
                  "You exceeded your current quota, please check your plan and billing details."),
    # OpenAI's wording on 23 December 2026.
    _openai_error(429, "credit_balance_exhausted", "You have no credits remaining. Add credits to "
                  "continue using the API at https://platform.openai.com/settings/organization/billing/."),
    _openai_error(401, "invalid_api_key", "Incorrect API key provided."),
    _err("403 PERMISSION_DENIED. Billing is disabled for this project.", code=403,
         status="PERMISSION_DENIED"),
    _err("400 INVALID_ARGUMENT. API key not valid. Please pass a valid API key.", code=400,
         status="INVALID_ARGUMENT"),
    _err("Your credit balance is too low to access the Anthropic API.", status_code=400),
    # Gemini prepaid credit used up arrives as a 429 RESOURCE_EXHAUSTED.
    _err("429 RESOURCE_EXHAUSTED. Your prepayment credits are depleted. Please go to AI "
         "Studio to manage your project and billing.", code=429, status="RESOURCE_EXHAUSTED"),
])
def test_billing_refusals_are_recognised(exc):
    assert is_billing_refusal(exc)
    assert provider_error_text(exc).endswith(":" + BILLING_REFUSAL_MARK)


@pytest.mark.parametrize("exc", [
    _openai_error(429, "rate_limit_exceeded", "Rate limit reached for requests."),
    # Gemini words an ordinary rate limit with "quota" and "billing details".
    _err("429 RESOURCE_EXHAUSTED. You exceeded your current quota, please check your plan "
         "and billing details.", code=429, status="RESOURCE_EXHAUSTED"),
    _err("503 UNAVAILABLE. The model is overloaded.", code=503, status="UNAVAILABLE"),
    httpx.ConnectError("refused"),
    ValueError("bad json"),
])
def test_rate_limits_and_outages_are_not_billing(exc):
    assert not is_billing_refusal(exc)
    assert BILLING_REFUSAL_MARK not in provider_error_text(exc)


def test_out_of_credit_is_not_retried_but_a_rate_limit_is():
    client = OpenAIClient(config=OpenAIClientConfig(model_name="gpt-6-luna"), client=object())
    assert not client._is_retryable(_openai_error(429, "insufficient_quota", "quota"))  # noqa: SLF001
    assert client._is_retryable(_openai_error(429, "rate_limit_exceeded", "slow down"))  # noqa: SLF001
    gemini_billing = _err("403 PERMISSION_DENIED billing", code=403, status="PERMISSION_DENIED")
    assert not GeminiClient._is_retryable(gemini_billing)  # noqa: SLF001
    assert GeminiClient._is_retryable(_err("429", code=429, status="RESOURCE_EXHAUSTED"))  # noqa: SLF001


NO_CREDIT = _openai_error(429, "credit_balance_exhausted", "You have no credits remaining.")


def _account(refusals: int, exc: Exception = NO_CREDIT):
    """A call that is refused this often before it answers."""
    asked = []

    def call(*_, **__):
        asked.append(1)
        if len(asked) <= refusals:
            raise exc
        return "answer"
    return call, asked


def test_a_request_waits_while_the_account_is_topped_up(monkeypatch):
    monkeypatch.setattr(retries, "CREDIT_WAIT_S", 1800)
    pauses: list[float] = []
    call, asked = _account(12)
    one_try = retries.RetryPolicy(max_attempts=1)
    assert retries.retry_call(call, is_retryable=lambda _: False, policy=one_try, sleep=pauses.append) == "answer"
    assert len(asked) == 13 and pauses == [retries.CREDIT_PAUSE_S] * 12
    # After half an hour the owner has to act, and the run stops as before.
    call, asked = _account(10_000)
    pauses.clear()
    with pytest.raises(type(NO_CREDIT)) as caught:
        retries.retry_call(call, is_retryable=lambda _: False, sleep=pauses.append)
    assert is_billing_refusal(caught.value) and sum(pauses) == 1800


def test_only_missing_credit_is_waited_for(monkeypatch):
    monkeypatch.setattr(retries, "CREDIT_WAIT_S", 1800)
    for exc in (_openai_error(401, "invalid_api_key", "Incorrect API key provided."),
                _err("Billing hard limit has been reached", code="billing_hard_limit_reached")):
        call, asked = _account(1, exc)
        assert is_billing_refusal(exc) and not is_out_of_credit(exc)
        with pytest.raises(type(exc)):
            retries.wait_for_credit(call, sleep=lambda _: pytest.fail("waited"))
        assert len(asked) == 1


def test_a_writer_waits_as_well_until_its_run_is_stopped(monkeypatch):
    monkeypatch.setattr(retries, "CREDIT_WAIT_S", 1800)
    monkeypatch.setattr(retries, "CREDIT_PAUSE_S", .001)
    ask = dict(messages=[], model_id="openai/gpt-6.3-astra-medium", reasoning_effort="high", retries=0)
    call, asked = _account(5)
    assert _call_chat_with_retries(call, **ask) == "answer" and len(asked) == 6

    call, asked = _account(10_000)
    monkeypatch.setattr(retries, "stopping", threading.Event())
    retries.stopping.set()
    with pytest.raises(type(NO_CREDIT)):
        _call_chat_with_retries(call, **ask)
    assert len(asked) == 1


def test_billing_refusals_are_found_in_the_stored_votes(tmp_path):
    votes = tmp_path / "label_votes.jsonl"
    rows = [
        {"model_id": "google/gemini-3.1-flash-lite", "error": None},
        {"model_id": "openai/gpt-6-luna-low", "error": "provider_error:RateLimitError"},
        {"model_id": "openai/gpt-6-luna-low",
         "error": f"provider_error:RateLimitError:{BILLING_REFUSAL_MARK}"},
    ]
    votes.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    found = judge_pass.billing_refusals(tmp_path)
    assert found == [f"openai/gpt-6-luna-low: provider_error:RateLimitError:{BILLING_REFUSAL_MARK}"]
    assert judge_pass.billing_refusals(tmp_path / "missing") == []


def test_agent_billing_refusal_becomes_a_run_stop():
    from scripts import run_experiment as driver

    with pytest.raises(driver.BillingRefused) as caught:
        driver._raise_if_billing(_openai_error(429, "insufficient_quota", "quota"), "k1 drafter")  # noqa: SLF001
    assert isinstance(caught.value, driver.ExperimentStopped)
    driver._raise_if_billing(ValueError("bad draft"), "k1 drafter")  # noqa: SLF001 - no raise


def test_gemini_retry_delay_is_read_from_the_error_body():
    from google.genai import errors

    exc = errors.ClientError(429, {"error": {
        "code": 429, "message": "Resource exhausted", "status": "RESOURCE_EXHAUSTED",
        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}],
    }})
    assert GeminiClient._retry_after(exc) == 37.0  # noqa: SLF001
    assert GeminiClient._is_retryable(exc)  # noqa: SLF001
    assert not is_billing_refusal(exc)


@pytest.mark.parametrize("output", ["", '{"run_id":"test","fatal_error":"coverage"}'])
@pytest.mark.parametrize("refused", [False, True])
def test_interrupted_child_preserves_cost_identity_and_prioritizes_refusal(
    tmp_path, monkeypatch, output, refused,
):
    from io import StringIO
    from types import SimpleNamespace
    from scripts import run_experiment as driver

    if refused:
        (tmp_path / "errors.jsonl").write_text(json.dumps({
            "stage": "provider_call", "reason": "provider_error:RateLimitError:" + BILLING_REFUSAL_MARK,
            "model_id": "judge",
        }) + "\n")
    monkeypatch.setattr(driver, "_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(driver, "mint_run_id", lambda: "test")
    monkeypatch.setattr(driver, "_STOP_REQUESTED", False)
    proc = SimpleNamespace(stdout=StringIO(output), stderr=StringIO(),
                           wait=lambda timeout: 2, returncode=2)
    monkeypatch.setattr(driver, "subprocess", SimpleNamespace(Popen=lambda *a, **kw: proc, PIPE=-1))
    with pytest.raises(driver.BillingRefused if refused else driver.LabelPassFailed) as caught:
        driver._run_child(
            models=["judge"], area="MNIST_Digits", sample_ids=["x"], manifest=tmp_path / "unused",
            concurrency=1, batch_size=10, live=False, policy_version="v0.1", label="synthetic",
        )
    assert caught.value.run_id == "test"
