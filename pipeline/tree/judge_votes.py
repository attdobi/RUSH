"""Use the judges' recorded answers to the simple question in tree growth.

Two uses, both from the ``label_votes.jsonl`` files of ordinary judge passes:

* **Evidence for the drafter.** Each example the tree drafter sees carries the
  judges' label, confidence and short reason, as the graph drafter's do.
* **The tree's first answers.** A graph and a tree read by the same judge can
  start from the very same answers to the simple question. The tree then asks
  that judge only its follow-up questions.

Only passes on the simple question count (``kg-brief-v1`` under ``v0.0``).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
import re
from typing import Any

from pipeline.providers.kg_label import BRIEF
from pipeline.scoring import _common
from pipeline.scoring.tasks import ScoringTask
from pipeline.tree.model import NO, YES

# GenAI records leave out the area name.
_SIMPLE_VERSION = re.compile(r"(\w+\.)?v0\.0")
_DRY_RUN = "Deterministic dry-run response"
# A judge may leave a few images unanswered even when asked twice. More than
# this share means that a file is missing or belongs to other images.
MAX_MISSING_SHARE = 0.02


def read_votes(paths: Iterable[Path], *, live: bool) -> list[dict[str, Any]]:
    """Every vote in ``paths``. One vote per image and judge, or an error."""
    rows, seen = [], set()
    for path in paths:
        for vote in _common.load_label_votes(Path(path)):
            key = (str(vote.get("image_id") or ""), _common.labeler_id_for(vote))
            if (vote.get("prompt_version") != BRIEF
                    or not _SIMPLE_VERSION.fullmatch(str(vote.get("policy_graph_version") or ""))):
                raise ValueError(f"{Path(path).parent.name} did not answer the simple question")
            if live and str(vote.get("justification") or "").startswith(_DRY_RUN):
                raise ValueError(f"{Path(path).parent.name} is a rehearsal")
            if key in seen:
                raise ValueError("two answers from one judge for the same image")
            seen.add(key)
            rows.append(vote)
    return rows


def drafter_evidence(votes: Sequence[Mapping[str, Any]], fit_ids: Iterable[str]
                     ) -> dict[str, list[dict[str, Any]]]:
    """``{image_id: [{model, label, confidence, justification}]}``, training only.

    An image no judge answered is shown to the drafter without judges.
    """
    allowed = set(fit_ids)
    out: dict[str, list[dict[str, Any]]] = {}
    for vote in votes:
        image_id = str(vote["image_id"])
        if image_id not in allowed:
            raise ValueError("judge evidence may come from training images only")
        out.setdefault(image_id, []).append({
            "model": _common.labeler_id_for(vote), "label": vote.get("label"),
            "confidence": vote.get("confidence"),
            "justification": vote.get("justification") or ""})
    for rows in out.values():
        rows.sort(key=lambda row: row["model"])
    missing = allowed - set(out)
    if len(missing) > MAX_MISSING_SHARE * len(allowed):
        raise ValueError(f"{len(missing)} training image(s) have no judge evidence")
    return out


def root_answers(votes: Sequence[Mapping[str, Any]], *, image_ids: Iterable[str],
                 models: Sequence[str], task: ScoringTask,
                 max_missing: float = MAX_MISSING_SHARE) -> dict[tuple[str, str], tuple[str, float | None]]:
    """``{(image_id, judge): (yes or no, P(yes))}`` for the simple yes/no question.

    A judge reports confidence in the label it chose, so P(yes) is that
    confidence for a yes and one minus it for a no. For a missing answer the
    tree asks that judge the question itself, up to a share of ``max_missing``.
    """
    if task.positive_class is None or len(task.classes) != 2:
        raise ValueError("first answers from judge votes need a yes/no task")
    out: dict[tuple[str, str], tuple[str, float | None]] = {}
    for vote in votes:
        label, model = vote.get("label"), _common.labeler_id_for(vote)
        if label not in task.classes or model not in models:
            continue
        yes = label == task.positive_class
        confidence = _common.optional_confidence(vote.get("confidence"))
        if confidence is not None and not 0 <= confidence <= 1:
            confidence = None
        out[str(vote["image_id"]), model] = (
            YES if yes else NO,
            None if confidence is None else round(confidence if yes else 1 - confidence, 6))
    wanted = {(i, m) for i in image_ids for m in models}
    missing = wanted - set(out)
    if len(missing) > max_missing * len(wanted):
        raise ValueError(f"{len(missing)} image(s) lack a first answer from the judge votes")
    return {key: out[key] for key in wanted if key in out}


__all__ = ["drafter_evidence", "read_votes", "root_answers"]
