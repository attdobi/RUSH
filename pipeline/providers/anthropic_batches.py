"""Claude's answers at half price, for requests that can wait.

Anthropic answers a batch of requests at half price, most batches within an hour, and what is not answered
after a day costs nothing (https://platform.claude.com/docs/en/build-with-claude/batch-processing). A run that
wants this goes through its images twice, each time with the client that it always uses:

1. ``keeping`` stands in for Anthropic's SDK and only writes down what would be sent. Then :meth:`HalfPrice.send`
   sends it in parts, and :meth:`HalfPrice.wait` waits for the answers.
2. ``answering`` stands in and gives every request its answer. So the votes, the records and what happens after an
   unreadable answer are the same as in any other run.

What is sent has to be paid for. So every part has a note in ``folder`` from the moment it was sent until the run
has used its answers. If a run dies, the next one that wants the same part takes it over, and asks again only what
has no answer there. If a run is stopped, its parts are canceled: what was answered by then is paid and can be taken
over, and the rest costs nothing. A run whose account has no credit left ends in the same way.

This is not for growth, which needs an answer before the next question. It is not for requests with labeled
pictures in front either. Those are cheap because Claude finds the pictures in its cache, and in a batch it finds
them only sometimes (30 to 98%, says Anthropic).
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, NoReturn, TypeVar

import httpx

from pipeline.providers.anthropic_client import AnthropicClient
from pipeline.providers.base import ProviderError, is_billing_refusal
from pipeline.providers.retries import retry_call

# Anthropic takes 256 MB and 100,000 requests at once. 30 MB are about 150 photos. A home line sends them in a
# minute, and a part that has to be sent twice costs cents.
PART_BYTES, PART_REQUESTS = 30_000_000, 10_000
SEND_TIMEOUT_S = 900.0
LOOK_EVERY_S, TELL_EVERY_S = 60.0, 600.0
# Answers can be fetched for 29 days. A request is answered within a day after it was sent.
KEPT_S, ANSWERED_WITHIN_S = 28 * 86_400, 25 * 3600
# The runner asks once more after an unreadable answer, and that request was in no batch. More of them than this
# number, or this share, means that the requests are no longer the ones that were sent.
FEW, FEW_SHARE = 20, 0.05

T = TypeVar("T")


class Kept(Exception):
    """The request was written down, to be sent with the others."""


class NotAnswered(ProviderError):
    """The batch has no answer to this request. That costs nothing, and whoever reads can ask again."""


class RefusedForMoney(NotAnswered):
    """The account has no credit left. The answers that there are can be taken over."""


@dataclass
class Part:
    """Requests that were sent together, one per line of ``lines``."""

    lines: Path
    note: Path
    batch_id: str
    taken_over: bool = False
    fetched: bool = False


def _say(text: str) -> None:
    print(f"[half price] {text}", file=sys.stderr, flush=True)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _written(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True)


def _why(result: Any) -> str:
    """Why a request has no answer: ``expired``, ``canceled``, or the error in Anthropic's words."""
    error = getattr(getattr(result, "error", None), "error", None)
    return f"{error.type}: {error.message}" if error else getattr(result, "type", "missing")


def _is_running(process: int) -> bool:
    try:
        os.kill(process, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _call(send: Callable[[], T]) -> T:
    return retry_call(send, is_retryable=AnthropicClient._is_retryable,
                      extract_retry_after=AnthropicClient._retry_after, label="anthropic.batches")


class HalfPrice:
    """The requests of one run. Use it as a context: leaving it early cancels what is still open."""

    def __init__(self, sdk: Any, folder: Path) -> None:
        self.sdk, self.folder = sdk, folder
        self.keeping = SimpleNamespace(messages=SimpleNamespace(create=self._keep))
        self.answering = SimpleNamespace(messages=SimpleNamespace(create=self._answer))
        self.parts: list[Part] = []
        self.waited_s = 0.0
        self.outcomes: Counter[str] = Counter()
        self._drafts: list[Path] = []
        self._bytes = self._requests = self._not_in_a_batch = 0
        self._answers: defaultdict[str, deque[Any]] = defaultdict(deque)
        self._lock = threading.Lock()

    def __enter__(self) -> HalfPrice:
        self._scratch = tempfile.TemporaryDirectory()
        self.scratch = Path(self._scratch.name)
        return self

    def __exit__(self, early: type[BaseException] | None, *_: object) -> None:
        for part in self.parts:
            if early is None:
                part.note.unlink(missing_ok=True)
            elif not part.fetched:
                self._cancel(part)
        self._scratch.cleanup()

    def on_record(self) -> dict[str, Any]:
        """What the manifest of the run says about this."""
        return {"batches": [part.batch_id for part in self.parts], "waited_s": round(self.waited_s),
                "requests": sum(self.outcomes.values()), "answered": self.outcomes["succeeded"]}

    # ---- writing down and sending ------------------------------------------

    def _draft(self) -> Path:
        self._drafts.append(self.scratch / f"part-{len(self._drafts):04d}.jsonl")
        return self._drafts[-1]

    def _keep(self, **params: Any) -> NoReturn:
        line = _written(params)
        with self._lock:
            if not self._drafts or self._bytes + len(line) > PART_BYTES or self._requests == PART_REQUESTS:
                self._draft()
                self._bytes = self._requests = 0
            with self._drafts[-1].open("a", encoding="utf-8") as draft:
                draft.write(line + "\n")
            self._bytes += len(line)
            self._requests += 1
        raise Kept

    def send(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        for draft in self._drafts:
            self._add(draft)
        _say(f"{sum(len(draft.read_text(encoding='utf-8').splitlines()) for draft in self._drafts):,} requests, "
             f"batches: {len(self.parts)}")

    def _add(self, lines: Path) -> None:
        name = _hash(lines.read_text(encoding="utf-8"))[:16]
        self.parts.append(self._left_behind(name, lines) or self._sent(name, lines))

    def _sent(self, name: str, lines: Path) -> Part:
        requests = [{"custom_id": str(n), "params": json.loads(line)}
                    for n, line in enumerate(lines.read_text(encoding="utf-8").splitlines())]
        batch = _call(lambda: self.sdk.messages.batches.create(requests=requests, timeout=SEND_TIMEOUT_S))
        part = Part(lines, self._note(name), batch.id)
        part.note.write_text(json.dumps({"batch_id": batch.id, "requests": len(requests), "sent_at": time.time()})
                             + "\n", encoding="utf-8")
        return part

    def _note(self, name: str) -> Path:
        """The name says which requests were sent, and which process waits for them."""
        return self.folder / f"{name}.{os.getpid()}.{secrets.token_hex(4)}.json"

    def _left_behind(self, name: str, lines: Path) -> Part | None:
        """The same part, if a run that is gone had sent it and nobody has used the answers."""
        for path in sorted(self.folder.glob(f"{name}.*.json")):
            if _is_running(int(path.name.split(".")[1])):
                continue
            mine = self._note(name)
            try:
                path.rename(mine)
            except FileNotFoundError:
                continue    # Another run was faster.
            sent = json.loads(mine.read_text(encoding="utf-8"))
            if sent["sent_at"] > time.time() - KEPT_S:
                _say(f"took over a batch that was sent before: {sent['batch_id']}")
                return Part(lines, mine, sent["batch_id"], taken_over=True)
            mine.unlink()
        return None

    # ---- waiting for the answers -------------------------------------------

    def wait(self) -> None:
        """Until every part has ended. A line that is down for a while does no harm."""
        began = told = time.monotonic()
        while True:
            for part in self.parts:
                if not part.fetched and (results := self._results(part)) is not None:
                    self._take(part, results)
            now, ended = time.monotonic(), sum(part.fetched for part in self.parts)
            self.waited_s = now - began
            if ended == len(self.parts):
                break
            if now - told >= TELL_EVERY_S:
                told = now
                _say(f"{ended} of {len(self.parts)} batches after {self.waited_s / 60:.0f} minutes")
            time.sleep(LOOK_EVERY_S)
        _say(f"after {self.waited_s / 60:.0f} minutes: "
             + (", ".join(f"{n:,} {kind}" for kind, n in self.outcomes.most_common()) or "nothing to ask"))
        if refused := self.outcomes["refused for money"]:
            # The votes of half a run would be of no use. The next start takes the answers and asks for the rest.
            raise RefusedForMoney(f"{refused:,} requests were refused for money. The next run takes over the answers "
                                  "to the others")

    def _results(self, part: Part) -> dict[str, Any] | None:
        """What became of every request, once the batch has ended."""
        batches = self.sdk.messages.batches
        try:
            if batches.retrieve(part.batch_id).processing_status != "ended":
                return None
            return {line.custom_id: line.result for line in batches.results(part.batch_id)}
        except Exception as exc:
            if isinstance(exc, httpx.TransportError) or AnthropicClient._is_retryable(exc):
                return None
            raise

    def _take(self, part: Part, results: dict[str, Any]) -> None:
        part.fetched, again = True, []
        for n, line in enumerate(part.lines.read_text(encoding="utf-8").splitlines()):
            result = results.get(str(n))
            answered = getattr(result, "type", None) == "succeeded"
            if part.taken_over and not answered:
                again.append(line)
                continue
            why = _why(result)
            self.outcomes["refused for money" if is_billing_refusal(ProviderError(why)) else
                          getattr(result, "type", "missing")] += 1
            # Of two requests that are alike, the one with an answer comes first.
            answers = self._answers[_hash(line)]
            answers.appendleft(result.message) if answered else answers.append(NotAnswered(why))
        if again:
            draft = self._draft()
            draft.write_text("\n".join(again) + "\n", encoding="utf-8")
            self._add(draft)

    def _cancel(self, part: Part) -> None:
        try:
            self.sdk.messages.batches.cancel(part.batch_id)
            _say(f"canceled {part.batch_id}. What it had answered can be taken over")
        except Exception as exc:
            _say(f"{part.batch_id} could not be canceled ({type(exc).__name__}). It has to be paid, and its answers "
                 "can be taken over")

    # ---- giving the answers ------------------------------------------------

    def _answer(self, **params: Any) -> Any:
        with self._lock:
            answers = self._answers[_hash(_written(params))]
            if answers and isinstance(answers[0], NotAnswered):
                # It stays, because asking again brings nothing else.
                raise NotAnswered(str(answers[0]))
            if answers:
                return answers.popleft()
            self._not_in_a_batch += 1
            if self._not_in_a_batch > max(FEW, FEW_SHARE * self.outcomes.total()):
                raise NotAnswered("too many requests that were in no batch")
        return self.sdk.messages.create(**params)
