"""Answers that judges gave in an earlier run, used again in place of new calls.

Every arm of a study starts from the same question, and the first step of a study has the judges answer it
for all images. An arm that takes those answers over starts from the same numbers as the others, and the
same reading is not paid for twice. An image without a usable answer is asked as usual, unless it was
``given_up``.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
import json
from pathlib import Path
from typing import Any

from pipeline.providers.base import LabelResponse, abstain_response
from pipeline.providers.batch_results import NO_USABLE_ANSWER
from pipeline.providers.registry import on_our_own_card

# The image as the judge saw it. A stored answer keeps this, a new call would find the same.
_PREPARED = ("prepared_image_sha256", "prepared_image_width", "prepared_image_height",
             "prepared_image_mime_type", "prepared_image_byte_size")


CUT_OFF, UNREADABLE = "cut off at the limit (max_tokens)", "unreadable twice"


def given_up(*folders: Path) -> dict[tuple[str, str], str]:
    """``(model, image)`` for every answer in these runs that nobody asks for again, and why. Such an answer is wrong.

    Only for models on a card of our own. Their limit on the length is a choice between time and answers,
    so an answer that reached it gets no second try. A reply in which no answer can be read gets one, in
    the same run. More would favor the policy that confuses the model most. An answer that got lost on its
    way, as with a lost connection, is not among these: it is missing.
    """
    found: dict[tuple[str, str], str] = {}
    for path in (folder / "errors.jsonl" for folder in folders):
        for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
            row = json.loads(line)
            if not on_our_own_card(str(row.get("model_id"))):
                continue
            if (row.get("record") or {}).get("batch_parse_failure") == "max_tokens":
                found[row["model_id"], row["image_id"]] = CUT_OFF
            elif row.get("reason") in NO_USABLE_ANSWER:
                found.setdefault((row["model_id"], row["image_id"]), UNREADABLE)
    return found


def in_words(given_up: Mapping[tuple[str, str], str]) -> str:
    """How many answers were given up, by reason: "3 cut off at the limit (max_tokens), 1 unreadable twice"."""
    return ", ".join(f"{n} {why}" for why, n in sorted(Counter(given_up.values()).items()))


class StoredAnswers:
    """The usable answers in some vote files, by judge and image, and those ``given_up``. The first one counts."""

    def __init__(self, files: Iterable[Path], *, like: Mapping[str, Any], labels: Collection[str]) -> None:
        """``like`` is the manifest of the run that takes the answers over: the same question, asked the same way."""
        self._votes: dict[tuple[str, str], dict[str, Any]] = {}
        self._none: dict[tuple[str, str], tuple[str, str]] = {}
        self.runs: list[str] = []
        for path in files:
            run = json.loads((path.parent / "run_manifest.json").read_text(encoding="utf-8"))
            if other := [name for name, wanted in like.items() if run.get(name) != wanted]:
                raise ValueError(f"the answers in {path.parent.name} were given with another {', '.join(other)}")
            self.runs.append(run["run_id"])
            for line in path.read_text(encoding="utf-8").splitlines():
                vote = json.loads(line)
                if vote["label"] in labels:
                    self._votes.setdefault((vote["model_id"], vote["image_id"]), vote)
            for answer, why in given_up(path.parent).items():
                self._none.setdefault(answer, (run["run_id"], why))

    def of(self, model_id: str, image_id: str) -> tuple[LabelResponse, str] | None:
        """The answer, at no cost, and the run it was given in."""
        vote = self._votes.get((model_id, image_id))
        if vote is None and (model_id, image_id) in self._none:
            run, why = self._none[model_id, image_id]
            return abstain_response(image_id=image_id, model_id=model_id, error="parse_failed", latency_ms=0, attempts=1,
                                    raw_payload={"batch_parse_failure": "max_tokens"} if why == CUT_OFF else {}), run
        if vote is None:
            return None
        return LabelResponse(
            image_id=image_id, model_id=model_id, label=vote["label"], l2_label="",
            justification=vote.get("justification", ""), confidence=vote.get("confidence"),
            difficulty=None, is_boundary=None, raw_provider_payload={}, error=None, latency_ms=0, attempts=1,
            cost_usd=0.0, probabilities=vote.get("probabilities"), reasoning_tokens=vote.get("reasoning_tokens"),
            **{name: vote[name] for name in _PREPARED if name in vote}), vote["run_id"]
