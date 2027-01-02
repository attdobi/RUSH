"""Use the judges' recorded first answers in tree growth.

Three uses, all from the ``label_votes.jsonl`` files of ordinary judge passes:

* **Evidence for the drafter.** Each example the tree drafter sees carries the
  judges' label, confidence and short reason, as the graph drafter's do. A
  Decisions model gives a probability for every label in place of a reason.
* **The tree's first answers.** A graph and a tree read by the same judge can
  start from the very same answers to the simple question. The tree then asks
  that judge only its follow-up questions.
* **A second reader.** Another judge's answers, for questions about how sure
  that one is (``pipeline.tree.first_answer``).

Only passes on the simple question count (``kg-brief-v1`` under ``v0.0``). A tree
that grows below a finished graph names the graph's version, and then only passes
with that graph's rules count.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
import json
from pathlib import Path
import re
from typing import Any

from pipeline.experiment import probabilities_shown
from pipeline.providers.kg_label import BRIEF
from pipeline.scoring import _common
from pipeline.scoring.tasks import ScoringTask
from pipeline.stored_answers import given_up
from pipeline.tree.first_answer import SecondReader
from pipeline.tree.model import NO, UNKNOWN, YES

SIMPLE = "v0.0"
_DRY_RUN = "Deterministic dry-run response"
# A judge may leave a few images unanswered even when asked twice. More than
# this share means that a file is missing or belongs to other images.
MAX_MISSING_SHARE = 0.02
# Answer, probability, and the judge's short reason.
FirstAnswer = tuple[str, float | None, str | None]


def read_votes(paths: Iterable[Path], *, live: bool, version: str = SIMPLE) -> list[dict[str, Any]]:
    """Every vote in ``paths``. One vote per image and judge, or an error."""
    rows, seen = [], set()
    # GenAI records leave out the area name.
    wanted = re.compile(rf"(\w+\.)?{re.escape(version)}")
    for path in paths:
        # A judge that gives no reasons leaves no trace of a rehearsal in its votes.
        manifest = Path(path).with_name("run_manifest.json")
        rehearsed = manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("dry_run")
        for vote in _common.load_label_votes(Path(path)):
            key = (str(vote.get("image_id") or ""), _common.labeler_id_for(vote))
            if (vote.get("prompt_version") != BRIEF
                    or not wanted.fullmatch(str(vote.get("policy_graph_version") or ""))):
                raise ValueError(f"{Path(path).parent.name} did not answer the simple question" + (
                    "" if version == SIMPLE else f" with the rules of {version}"))
            if live and (rehearsed or str(vote.get("justification") or "").startswith(_DRY_RUN)):
                raise ValueError(f"{Path(path).parent.name} is a rehearsal")
            if key in seen:
                raise ValueError("two answers from one judge for the same image")
            seen.add(key)
            rows.append(vote)
    return rows


def cut_digits(paths: Iterable[Path], task: ScoringTask) -> set[tuple[str, str]]:
    """``(judge, image)`` for the digits in these passes that were ``given_up``. They are wrong and not missing.

    So any number of them may be, as when a graph grows. On a yes/no task they stay missing.
    """
    return set(given_up(*(Path(path).parent for path in paths))) if task.positive_class is None else set()


def drafter_evidence(votes: Sequence[Mapping[str, Any]], fit_ids: Iterable[str],
                     cut: Collection[tuple[str, str]] = ()) -> dict[str, list[dict[str, Any]]]:
    """``{image_id: [{model, label, confidence, justification}]}``, training only.

    A Decisions model has ``probabilities`` in place of the ``justification``. An image no judge
    answered is shown to the drafter without judges. ``cut``: see :func:`cut_digits`.
    """
    allowed = set(fit_ids)
    out: dict[str, list[dict[str, Any]]] = {}
    for vote in votes:
        image_id = str(vote["image_id"])
        if image_id not in allowed:
            raise ValueError("judge evidence may come from training images only")
        out.setdefault(image_id, []).append({
            "model": _common.labeler_id_for(vote), "label": vote.get("label"),
            **(probabilities_shown(vote) if vote.get("probabilities") else
               {"confidence": vote.get("confidence"), "justification": vote.get("justification") or ""})})
    for rows in out.values():
        rows.sort(key=lambda row: row["model"])
    missing = allowed - set(out) - {image_id for _, image_id in cut}
    if len(missing) > MAX_MISSING_SHARE * len(allowed):
        raise ValueError(f"{len(missing)} training image(s) have no judge evidence")
    return out


def root_answers(votes: Sequence[Mapping[str, Any]], *, image_ids: Iterable[str],
                 models: Sequence[str], task: ScoringTask, max_missing: float = MAX_MISSING_SHARE,
                 cut: Collection[tuple[str, str]] = ()) -> dict[tuple[str, str], FirstAnswer]:
    """``{(image_id, judge): (answer, probability, reason)}`` for the simple question.

    The answer is the digit, or yes or no. A judge reports confidence in the
    label it chose. That is the probability of its digit and of its yes. For a
    no, P(yes) is one minus it. Up to a share of ``max_missing`` may lack an
    answer: the tree then asks a yes/no question itself, and leaves a digit
    undecided. One in ``cut`` (:func:`cut_digits`) has the answer unknown.
    """
    out: dict[tuple[str, str], FirstAnswer] = {
        (image_id, model): (UNKNOWN, None, None) for model, image_id in cut}
    for vote in votes:
        label, model = vote.get("label"), _common.labeler_id_for(vote)
        if label not in task.classes or model not in models:
            continue
        probability = _common.optional_confidence(vote.get("confidence"))
        if probability is not None and not 0 <= probability <= 1:
            probability = None
        answer = str(label)
        if task.positive_class is not None:
            answer = YES if label == task.positive_class else NO
            if answer == NO and probability is not None:
                probability = 1 - probability
        out[str(vote["image_id"]), model] = (
            answer, None if probability is None else round(probability, 6),
            vote.get("justification") or None)
    wanted = {(i, m) for i in image_ids for m in models}
    missing = wanted - set(out)
    if len(missing) > max_missing * len(wanted):
        raise ValueError(f"{len(missing)} image(s) lack a first answer from the judge votes")
    return {key: out[key] for key in wanted if key in out}


def second_reader(votes: Sequence[Mapping[str, Any]], *, image_ids: Iterable[str],
                  task: ScoringTask) -> SecondReader:
    """The one judge behind ``votes``, with its answers to the simple question for ``image_ids``."""
    models = {_common.labeler_id_for(vote) for vote in votes}
    if len(models) != 1:
        raise ValueError(f"a tree has one second reader, not {len(models)}")
    answers = root_answers(votes, image_ids=image_ids, models=sorted(models), task=task)
    return SecondReader(models.pop(), task, {image_id: said for (image_id, _), said in answers.items()})


__all__ = ["FirstAnswer", "cut_digits", "drafter_evidence", "read_votes", "root_answers", "second_reader"]
