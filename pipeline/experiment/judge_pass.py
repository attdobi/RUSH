"""Have judges answer a list of images under one policy, and ask once more for what they left out."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pipeline import experiment as exp
from pipeline.experiment.spend import Spend, judge_rows
from pipeline.io_paths import mint_run_id
from pipeline.manifest import SampleRecord
from pipeline.providers.kg_label import BRIEF
from pipeline.runner import _chunked, _mixed_order
from pipeline.scoring import _common
from pipeline.scoring.tasks import ScoringTask

SCRIPT = "scripts/run_bulk_labeling.py"
PER_REQUEST = 10


@dataclass
class JudgePass:
    run_ids: list[str] = field(default_factory=list)
    votes: list[dict[str, Any]] = field(default_factory=list)
    spend: Spend = field(default_factory=Spend)
    missing: dict[str, list[str]] = field(default_factory=dict)


def vote_files(root: Path, run_ids: Sequence[str]) -> list[Path]:
    """A pass in which every call failed leaves no file."""
    paths = [root / "data" / "runs" / run_id / "label_votes.jsonl" for run_id in run_ids]
    return [path for path in paths if path.is_file()]


def requests(records: Sequence[SampleRecord]) -> list[list[str]]:
    """The images that share a request when judges read these records in one pass."""
    return [[r.sample_id for r in group] for group in _chunked(_mixed_order(list(records)), PER_REQUEST)]


def requests_of(ids: Iterable[str]) -> list[list[str]]:
    """The same for images known by id alone. Their order in a pass depends on nothing else."""
    return requests([SimpleNamespace(sample_id=i) for i in ids])


def ask(call: Callable[[list[str]], Any], root: Path, *, area: str, task: ScoringTask,
        models: Sequence[str], ids: Sequence[str], manifest: Path, version: str = "v0.0",
        folder: Path | None = None, concurrency: int = 8, stage: str = "start",
        paid: Sequence[str] = (), into: JudgePass | None = None) -> JudgePass:
    """``call`` runs one worker. ``missing`` lists the images each judge still has no label for.

    ``folder`` holds a policy that is not one of the saved versions. ``version``
    is then only its name. A judge that answered nothing at all is not asked
    again. Something is wrong with it, and a second try would only cost money.
    ``into`` is filled as the pass goes on, so that a caller whose ``call``
    raises still knows what was paid.
    """
    out = JudgePass() if into is None else into
    policy = (["--policy-version", version] if folder is None else
              ["--policy-dir", str(folder), "--policy-graph-version-label", f"{area}.{version}"])
    todo = [(list(models), list(ids))]
    for _ in range(2):
        for readers, images in todo:
            run_id = mint_run_id()
            out.run_ids.append(run_id)
            try:
                call([SCRIPT, "--area", area, "--models", ",".join(readers),
                      *policy, "--manifest", str(manifest),
                      "--sample-ids", ",".join(images), "--prompt-version", BRIEF,
                      "--batch-size", str(PER_REQUEST), "--concurrency", str(concurrency),
                      "--run-id", run_id, *paid])
            finally:
                for row in judge_rows(root / "data" / "runs" / run_id):
                    out.spend.add(step=0, stage=stage, role="judge", **row)
            for path in vote_files(root, [run_id]):
                out.votes += exp.load_votes(path.parent)
        answered = {(_common.labeler_id_for(v), str(v["image_id"])) for v in out.votes
                    if v.get("label") in task.classes}
        out.missing = {m: left for m in models if (left := [i for i in ids if (m, i) not in answered])}
        if not out.missing or any(len(left) == len(ids) for left in out.missing.values()):
            break
        todo = [([m], left) for m, left in out.missing.items()]
    return out
