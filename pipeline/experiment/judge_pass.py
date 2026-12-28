"""Have judges answer a list of images under one policy, and ask again for what they left out."""
from __future__ import annotations

import json
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pipeline import experiment as exp
from pipeline.experiment.spend import Spend, judge_rows
from pipeline.io_paths import mint_run_id
from pipeline.manifest import SampleRecord
from pipeline.providers import pricing
from pipeline.providers.base import BILLING_REFUSAL_MARK
from pipeline.providers.kg_label import BRIEF
from pipeline.runner import _chunked, _mixed_order
from pipeline.scoring import _common
from pipeline.scoring.tasks import ScoringTask
from pipeline.stored_answers import given_up, in_words

SCRIPT = "scripts/run_bulk_labeling.py"
PER_REQUEST = 10
# How many requests a run keeps open for one model, by provider. Luna needs 10
# seconds for ten photos, so with 8 the photo graph alone would take six hours.
# More than 24 fills the upload line of a home connection (ten photos are 1.5 MB).
# A study whose pictures are small or uploaded once can set a number of its own.
AT_ONCE = {"openai": 24, "anthropic": 24, "decisions": 16}
# The pauses before a paid reading that lost its connection, or met a busy
# provider, goes on. The clients' own retries cover half a minute.
PAUSES_S = (30, 120)
# Among the ``paid`` options of :func:`ask`: Claude's answers in batches (``anthropic_batches``).
HALF_PRICE = "--half-price"
# How the labeling script ends if a provider refused such a batch for money. It then has no votes yet.
REFUSED_FOR_MONEY = 3


def at_once(models: Iterable[str]) -> int:
    """The open requests for each of these models. The most careful provider sets it for all."""
    return min(AT_ONCE.get(model.partition("/")[0], 8) for model in models)


def half_price_usd(models: Iterable[str], images: int) -> float:
    """What these judges may cost for one reading in batches. All readings go out at once, so none has shown the price.

    A photo or a digit with its question comes to about 1,000 tokens, and an answer to 60 or 70.
    """
    rates = [pricing.PRICING[model] for model in models]
    return pricing.BATCH_FACTOR * images / 1e6 * sum(
        1100 * rate["input_per_mtok"] + 100 * rate["output_per_mtok"] for rate in rates)


@dataclass
class JudgePass:
    run_ids: list[str] = field(default_factory=list)
    votes: list[dict[str, Any]] = field(default_factory=list)
    spend: Spend = field(default_factory=Spend)
    missing: dict[str, list[str]] = field(default_factory=dict)


class Listed:
    """These images for ``--sample-ids``. A long list goes into a file: Linux takes 128 KB for one argument.

    The file is gone once nothing holds this object any more.
    """

    def __init__(self, ids: Iterable[str]):
        self.argument = ",".join(ids)
        if len(self.argument) > 100_000:
            self._file = tempfile.NamedTemporaryFile("w", suffix=".ids", encoding="utf-8")
            self._file.write(self.argument)
            self._file.flush()
            self.argument = "@" + self._file.name


def wait(seconds: float, stopped: Callable[[], bool]) -> None:
    """A pause that ends as soon as the run is stopped."""
    until = time.monotonic() + seconds
    while not stopped() and (left := until - time.monotonic()) > 0:
        time.sleep(min(1.0, left))


def billing_refusals(folder: Path) -> list[str]:
    """``model_id: error`` for every answer in a run that a provider refused for money or access."""
    found: list[str] = []
    for name in ("label_votes.jsonl", "errors.jsonl"):
        path = folder / name
        for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
            if BILLING_REFUSAL_MARK not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            error = str(row.get("error") or row.get("reason") or "")
            if BILLING_REFUSAL_MARK in error:
                found.append(f"{row.get('model_id')}: {error}"[:200])
    return found


def must_answer_most(lost: Mapping[tuple[str, str], str], images: int) -> None:
    """Without an answer for more than half of a whole reading, the limit is too low or the server is at fault.

    The images are not that hard. A reading of a few images proves nothing. ``lost`` is what ``given_up`` returns.
    """
    for model, n in Counter(model for model, _ in lost).items():
        if 2 * n > images and n > exp.allowed_unanswered(images):
            raise ValueError(f"{model} gave no answer for {n} of {images} images: "
                             + in_words({key: why for key, why in lost.items() if key[0] == model}))


def vote_files(root: Path, run_ids: Sequence[str]) -> list[Path]:
    """A pass in which every call failed leaves no file."""
    paths = [root / "data" / "runs" / run_id / "label_votes.jsonl" for run_id in run_ids]
    return [path for path in paths if path.is_file()]


def requests(records: Sequence[SampleRecord], per_request: int = PER_REQUEST) -> list[list[str]]:
    """The images that share a request when judges read these records in one pass."""
    return [[r.sample_id for r in group] for group in _chunked(_mixed_order(list(records)), per_request)]


def requests_of(ids: Iterable[str], per_request: int = PER_REQUEST) -> list[list[str]]:
    """The same for images known by id alone. Their order in a pass depends on nothing else."""
    return requests([SimpleNamespace(sample_id=i) for i in ids], per_request)


def ask(call: Callable[[list[str]], Any], root: Path, *, area: str, task: ScoringTask,
        models: Sequence[str], ids: Sequence[str], manifest: Path, version: str = "v0.0",
        folder: Path | None = None, concurrency: int = 8, per_request: int = PER_REQUEST, stage: str = "start",
        paid: Sequence[str] = (), into: JudgePass | None = None, parts: Path | None = None,
        stopped: Callable[[], bool] = lambda: False) -> JudgePass:
    """``call`` runs one worker. ``missing`` lists the images each judge still has no label for.

    A few missing answers are asked for once more. More than a judge may leave
    out (``exp.allowed_unanswered``) mean a lost connection or a busy provider:
    the next try comes after a pause, and there is a second one (``PAUSES_S``).
    Nothing is asked again after a refusal for money, or when a judge was paid
    and gave no usable answer at all. That would only cost money. A few missing
    answers are never worth another batch: they are asked for at the usual price.
    An answer that was ``given_up`` is wrong and not missing.

    ``folder`` holds a policy that is not one of the saved versions. ``version``
    is then only its name. ``into`` is filled as the pass goes on, so that a
    caller whose ``call`` raises still knows what was paid. ``parts`` is a
    file with labeled pictures and lines for each image (``pipeline/experiment/look_again.py``).
    """
    out = JudgePass() if into is None else into
    policy = (["--policy-version", version] if folder is None else
              ["--policy-dir", str(folder), "--policy-graph-version-label", f"{area}.{version}"])
    todo = [(list(models), list(ids))]
    for tries, pause in enumerate((*PAUSES_S, None), 1):
        charged, refused = set(), False
        for readers, images in todo:
            run_id, listed = mint_run_id(), Listed(images)
            run = root / "data" / "runs" / run_id
            out.run_ids.append(run_id)
            try:
                code = call([SCRIPT, "--area", area, "--models", ",".join(readers),
                             *policy, "--manifest", str(manifest),
                             "--sample-ids", listed.argument, "--prompt-version", BRIEF,
                             "--batch-size", str(per_request), "--concurrency", str(concurrency),
                             *(["--parts", str(parts)] if parts else []),
                             "--run-id", run_id, *paid])
            finally:
                for row in judge_rows(run):
                    out.spend.add(step=0, stage=stage, role="judge", **row)
                    if row.get("cost_usd"):
                        charged.add(row["model_id"])
            for path in vote_files(root, [run_id]):
                out.votes += exp.load_votes(path.parent)
            refused = refused or code == REFUSED_FOR_MONEY or bool(billing_refusals(run))
        answered = {(_common.labeler_id_for(v), str(v["image_id"])) for v in out.votes
                    if v.get("label") in task.classes}
        lost = {key: why for key, why in given_up(*(root / "data" / "runs" / r for r in out.run_ids)).items()
                if key not in answered}
        must_answer_most(lost, len(ids))
        done = answered | lost.keys()
        out.missing = {m: left for m in models if (left := [i for i in ids if (m, i) not in done])}
        many = too_many(out.missing, ids)
        if (not out.missing or refused or pause is None or (tries > 1 and not many)
                or any(m in charged and len(left) == len(ids) for m, left in out.missing.items())):
            break
        if many:
            print(f"[judges] {sum(map(len, out.missing.values()))} answers are missing. "
                  f"Asking again in {pause} seconds.", flush=True)
            wait(pause, stopped)
        else:
            paid = [option for option in paid if option != HALF_PRICE]
        todo = [([m], left) for m, left in out.missing.items()]
    if lost:
        print(f"[judges] {len(lost)} answers count as wrong and are not asked for again: {in_words(lost)}.", flush=True)
    return out


def too_many(missing: Mapping[str, Sequence[str]], ids: Sequence[str]) -> bool:
    """Whether a judge left out all images, or more than a reading can do without."""
    limit = min(exp.allowed_unanswered(len(ids)), len(ids) - 1)
    return any(len(left) > limit for left in missing.values())
