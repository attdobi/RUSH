"""Answers that judges gave in an earlier run, used again in place of new calls.

Every arm of a study starts from the same question, and the first step of a study has the judges answer it
for all images. An arm that takes those answers over starts from the same numbers as the others, and the
same reading is not paid for twice. An image without a usable answer is asked as usual.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
import json
from pathlib import Path
from typing import Any

from pipeline.providers.base import LabelResponse

# The image as the judge saw it. A stored answer keeps this, a new call would find the same.
_PREPARED = ("prepared_image_sha256", "prepared_image_width", "prepared_image_height",
             "prepared_image_mime_type", "prepared_image_byte_size")


class StoredAnswers:
    """The usable answers in some vote files, by judge and image. The first one counts."""

    def __init__(self, files: Iterable[Path], *, like: Mapping[str, Any], labels: Collection[str]) -> None:
        """``like`` is the manifest of the run that takes the answers over: the same question, asked the same way."""
        self._votes: dict[tuple[str, str], dict[str, Any]] = {}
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

    def of(self, model_id: str, image_id: str) -> tuple[LabelResponse, str] | None:
        """The answer, at no cost, and the run it was given in."""
        vote = self._votes.get((model_id, image_id))
        if vote is None:
            return None
        return LabelResponse(
            image_id=image_id, model_id=model_id, label=vote["label"], l2_label="",
            justification=vote.get("justification", ""), confidence=vote.get("confidence"),
            difficulty=None, is_boundary=None, raw_provider_payload={}, error=None, latency_ms=0, attempts=1,
            cost_usd=0.0, probabilities=vote.get("probabilities"),
            **{name: vote[name] for name in _PREPARED if name in vote}), vote["run_id"]
