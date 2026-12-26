"""Exponential backoff with ``Retry-After`` honor for provider clients.

Hard rules (per docs/EXECUTION-PLAN-bulk-labeling-v1.md §5.5 & §5.7):

* Exponential backoff: base 1s, jitter, cap 60s, max 6 attempts.
* Honor ``Retry-After`` headers when the provider exposes them.
* No tight loops — every retry path goes through ``time.sleep``.
* An account without credit is asked again every ``CREDIT_PAUSE_S`` seconds
  until it is topped up (:func:`wait_for_credit`). Refused requests cost nothing.

The :func:`retry_call` helper is intentionally tiny and dependency-free so
clients can wrap their SDK calls without pulling in tenacity / urllib3
behavior we don't control.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from pipeline.providers.base import is_out_of_credit

logger = logging.getLogger(__name__)

# Accounts top themselves up in small steps, and many requests at once can use
# up a step before the next one lands. After this long the owner has to act.
CREDIT_PAUSE_S = 20.0
CREDIT_WAIT_S = 30 * 60.0
# Set by a run that is being stopped, so that nothing in it waits any longer.
stopping = threading.Event()

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    """Backoff knobs for :func:`retry_call`."""

    max_attempts: int = 6
    base_delay_s: float = 1.0
    cap_delay_s: float = 60.0
    jitter_s: float = 0.5

    def delay_for_attempt(self, attempt_idx: int) -> float:
        """Compute delay before the *next* attempt (0-indexed)."""
        # 0-indexed attempt: 0 -> base, 1 -> 2*base, 2 -> 4*base ...
        exp = self.base_delay_s * (2 ** max(0, attempt_idx))
        jitter = random.uniform(0.0, self.jitter_s)
        return min(self.cap_delay_s, exp) + jitter


DEFAULT_POLICY: RetryPolicy = RetryPolicy()


class _RetryableError(Exception):
    """Internal sentinel — callers raise their own provider exceptions."""


def _coerce_retry_after(value: object) -> float | None:
    """Best-effort parse of ``Retry-After`` header values (seconds only).

    HTTP date forms are intentionally ignored — providers we use return
    integer/float seconds. Returns ``None`` if the value isn't a positive
    number.
    """
    if value is None:
        return None
    try:
        secs = float(value)
    except (TypeError, ValueError):
        return None
    if secs <= 0:
        return None
    return secs


def wait_for_credit(fn: Callable[[], T], *, sleep: Callable[[float], object] = stopping.wait,
                    label: str = "provider_call") -> T:
    """Run ``fn``. While the account has no credit, ask again until it has."""
    waited = 0.0
    while True:
        try:
            return fn()
        except Exception as exc:
            if not is_out_of_credit(exc) or waited >= CREDIT_WAIT_S or stopping.is_set():
                raise
        logger.warning("%s: the account has no credit, asking again in %.0fs", label, CREDIT_PAUSE_S)
        sleep(CREDIT_PAUSE_S)
        waited += CREDIT_PAUSE_S


def retry_call(
    fn: Callable[[], T],
    *,
    is_retryable: Callable[[BaseException], bool],
    extract_retry_after: Callable[[BaseException], float | None] | None = None,
    policy: RetryPolicy = DEFAULT_POLICY,
    sleep: Callable[[float], object] = time.sleep,
    label: str = "provider_call",
) -> T:
    """Run ``fn`` with exponential backoff for retryable failures.

    Waiting for credit (:func:`wait_for_credit`) uses up no attempt.

    Args:
        fn: Zero-arg callable that performs the network call.
        is_retryable: Predicate over the raised exception. Return ``True``
            for transient errors (rate-limit, timeout, 5xx).
        extract_retry_after: Optional extractor that pulls a server-supplied
            wait-hint (in seconds) out of the exception. When this returns a
            positive float, it overrides the computed backoff for that step.
        policy: Backoff policy. Defaults to ``RetryPolicy()``.
        sleep: Injectable sleep — pass a no-op in tests to keep them fast.
        label: Free-form label for log lines (e.g. ``"openai.responses"``).

    Returns:
        Whatever ``fn`` returns on the first successful attempt.

    Raises:
        BaseException: The last exception raised by ``fn`` once attempts are
            exhausted, OR the first non-retryable exception.
    """
    last_exc: BaseException | None = None
    attempts = max(1, policy.max_attempts)
    for attempt in range(attempts):
        try:
            return wait_for_credit(fn, sleep=sleep, label=label)
        except BaseException as exc:  # noqa: BLE001 - we re-raise below
            last_exc = exc
            if not is_retryable(exc):
                raise
            if attempt + 1 >= attempts:
                # Out of attempts — surface the original exception.
                raise

            wait: float | None = None
            if extract_retry_after is not None:
                try:
                    wait = extract_retry_after(exc)
                except Exception:  # pragma: no cover - extractors must be cheap
                    wait = None
            if wait is None or wait <= 0:
                wait = policy.delay_for_attempt(attempt)

            wait = min(wait, policy.cap_delay_s + policy.jitter_s)
            # Log the *type* and label only — never the exception message,
            # which could carry headers or partial responses.
            logger.warning(
                "%s: retryable %s on attempt %d/%d; sleeping %.2fs",
                label,
                type(exc).__name__,
                attempt + 1,
                attempts,
                wait,
            )
            sleep(wait)

    # Defensive — loop should always return or raise.
    assert last_exc is not None  # pragma: no cover
    raise last_exc


class OwnServer:
    """Requests to one server of our own. It can be starting, busy or switched off.

    One that is starting or busy is asked again for about half a minute. A run must not wait that long at
    every image, so once a whole round of attempts has failed, each request gets one try. If no machine took the
    request at all, the next ones fail at once for a while. The first answer ends all that.
    """

    # A machine that is switched off does not answer at all.
    CONNECT_S = 10.0
    AWAY_S = 30.0

    def __init__(self) -> None:
        self._failed = False
        self._away: tuple[float, BaseException] | None = None

    def call(self, send: Callable[[], T], *, is_retryable: Callable[[BaseException], bool], **how: Any) -> T:
        """``send``, with the settings of :func:`retry_call`."""
        away = self._away
        if away and time.monotonic() < away[0]:
            # Without its earlier traceback, which would keep the images of that request in memory.
            raise away[1].with_traceback(None)
        try:
            reply = retry_call(send, is_retryable=is_retryable, **how,
                               policy=RetryPolicy(max_attempts=1) if self._failed else DEFAULT_POLICY)
        except Exception as exc:
            gone = _took_no_connection(exc)
            self._failed = gone or is_retryable(exc)
            self._away = (time.monotonic() + self.AWAY_S, exc) if gone else None
            raise
        self._failed, self._away = False, None
        return reply


def _took_no_connection(exc: BaseException) -> bool:
    """Whether nobody answered. A timeout after the connection stood means a slow model."""
    import httpx
    from openai import APIConnectionError, APITimeoutError

    return isinstance(exc, APIConnectionError) and (
        not isinstance(exc, APITimeoutError) or isinstance(exc.__cause__, httpx.ConnectTimeout))


__all__ = [
    "RetryPolicy",
    "DEFAULT_POLICY",
    "OwnServer",
    "retry_call",
    "wait_for_credit",
    "_coerce_retry_after",
]
