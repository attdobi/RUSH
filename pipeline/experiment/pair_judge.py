"""One judge that reads images in doubt between two labels, for a run that has a record.

Each image goes out behind the labeled pictures of its second look. What a graph has learned goes along as lines. The
labeling script asks for these, one run for each reading. A tree asks one question at a time, and that happens here.
The requests are the same but for the text. A graph and a tree are read like this while they grow
(``scripts/run_pair_growth.py``) and on the final images (``scripts/run_pair_final.py``).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
import subprocess
import sys
from typing import Any, Protocol

from pipeline.experiment import judge_pass, look_again
from pipeline.experiment.look_again import Part
from pipeline.experiment.pair_growth import Answers, Case, Form, Graph, Said
from pipeline.manifest import SampleRecord
from pipeline.providers.batch_results import NO_USABLE_ANSWER
from pipeline.providers.ontology import get_ontology
from pipeline.providers.registry import on_our_own_card
from pipeline.scoring.tasks import task_for_area
from pipeline.tree.answers import (
    RATE_LIMIT_RETRIES, TRANSIENT, FakeRouter, ImageGroup, ImageRef, ProviderGuard, Question, RegistryRouter,
    RouterCall, ask_stream,
)
from pipeline.tree.model import BRANCHES, question_id

# Replies without an answer. They are wrong, and nobody asks again. Any other error means that the reply got lost.
GIVEN_UP = ("ran_too_long", "refusal", *NO_USABLE_ANSWER)


class Stopped(Exception):
    """Why a run ends before its time: ``canceled`` or ``cost_cap``."""


class Record(Protocol):
    """What the judge needs of a run's record."""

    folder: Path
    paid: float

    def reading(self, run_id: str, stage: str, k: int) -> None:
        """The labeling script is about to start this run."""

    def answered(self, call: RouterCall, stage: str, k: int) -> None:
        """The judge has answered one question."""


def said_in(vote: Mapping[str, Any]) -> Said:
    """What a row of the labeling script says."""
    return Said(vote.get("label"), vote.get("justification") or "", vote.get("confidence"))


def image_ref(record: SampleRecord, area: str) -> ImageRef:
    return ImageRef(record.sample_id, record.absolute_path, record.sha256, get_ontology(area).max_image_size)


class PairJudge:
    record: Record      # The run sets it before it asks anything.

    def __init__(self, name: str, root: Path, *, area: str, manifest: Path, records: Mapping[str, SampleRecord],
                 concurrency: int, live: bool, max_cost_usd: float) -> None:
        self.name, self.root, self.area, self.manifest, self.records = name, root, area, manifest, records
        self.concurrency, self.live, self.max_cost_usd = concurrency, live, max_cost_usd
        self.task, self.stopping, self.readings = task_for_area(area), False, 0
        self.child: subprocess.Popen | None = None

    def show(self, parts: Path, images: Iterable[str]) -> None:
        """The labeled pictures of the second look, from its file. They go along with every text."""
        self.shown, self.files = look_again.listed(parts), look_again.read(parts, self.records.values(), images)

    # ---- stopping ----------------------------------------------------------

    def stop(self, *_: object) -> None:
        self.stopping = True
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()

    def check(self, free: bool = False) -> None:
        """Nobody is asked after a stop. What costs money also ends at the limit."""
        if self.stopping:
            raise Stopped("canceled")
        if not free and self.record.paid >= self.max_cost_usd:
            raise Stopped("cost_cap")

    def _may_ask(self) -> None:
        self.check(free=on_our_own_card(self.name))

    # ---- asking ------------------------------------------------------------

    def ask(self, form: Form, stage: str, k: int, asked: Sequence[tuple[Case, tuple[str, ...]]]) -> Answers:
        """What it says about these images, each with its pictures and texts."""
        if not asked:
            return {}
        if not isinstance(form, Graph):
            return self._question(stage, k, asked)
        return self.read([case.image for case, _ in asked], stage, k, {
            case.image: Part(self.shown[case.image].pictures, texts) for case, texts in asked})

    def read(self, images: Sequence[str], stage: str, k: int = 0, parts: Mapping[str, Part] | None = None) -> Answers:
        """A run of the labeling script: the simple question about each image, behind its part if there are any."""
        got, path = judge_pass.JudgePass(), None
        if parts is not None:
            self.readings += 1
            path = self.record.folder / f"parts-{self.readings}.jsonl"
            look_again.write(path, parts)

        def call(argv: list[str]) -> int:
            self._may_ask()
            self.record.reading(got.run_ids[-1], stage, k)
            self.child = subprocess.Popen([sys.executable, "-u", *argv], cwd=str(self.root))
            if self.stopping:
                self.child.terminate()
            return self.child.wait()

        judge_pass.ask(call, self.root, area=self.area, task=self.task, models=[self.name], ids=images,
                       manifest=self.manifest, concurrency=self.concurrency, per_request=1, stage=stage,
                       paid=["--live", "--allow-spend"] if self.live else [], into=got, parts=path,
                       stopped=lambda: self.stopping)
        self._must_have_answered(images, got.missing.get(self.name, ()))
        votes = look_again.votes([self.root / "data" / "runs" / run for run in got.run_ids], self.task.classes)
        return {image: said_in(votes.get(image, {})) for image in images}

    def _question(self, stage: str, k: int, asked: Sequence[tuple[Case, tuple[str, ...]]]) -> Answers:
        """One yes/no question about each image."""
        router = RegistryRouter(self.name) if self.live else FakeRouter(self.name)
        guard = ProviderGuard(log=lambda text: print(f"[judge] {text}", flush=True),
                              sleep=lambda seconds: judge_pass.wait(seconds, lambda: self.stopping))
        jobs = [(router, ImageGroup((image_ref(self.records[case.image], self.area),), pictures_first=True,
                                    pictures=self.files[case.image].pictures), [Question(question_id(text), text)])
                for case, (text,) in asked]
        said, given_up, missing, tries, stamps = {}, {}, [], {}, {}

        def before() -> None:
            self._may_ask()
            guard.check()

        def sent(at: int) -> None:
            stamps[at] = guard.stamp()

        for at, call in ask_stream(jobs, concurrency=self.concurrency, before_submit=before, on_submit=sent):
            (member,), (qid,) = call.members, call.question_ids
            self.record.answered(call, stage, k)
            if guard.note(call, stamps[at]) in TRANSIENT and tries.get(at, 0) < RATE_LIMIT_RETRIES:
                tries[len(jobs)] = tries.get(at, 0) + 1
                jobs.append(jobs[at])
                continue
            answer = member.answers.get(qid)
            said[member.image_id] = Said(answer if answer in BRANCHES else None, member.reasons.get(qid) or "")
            if member.error in GIVEN_UP:
                given_up[self.name, member.image_id] = member.error
            elif answer not in BRANCHES:
                missing.append(member.image_id)
        self._must_have_answered([case.image for case, _ in asked], missing)
        judge_pass.must_answer_most(given_up, len(asked))
        return said

    def _must_have_answered(self, images: Sequence[str], missing: Sequence[str]) -> None:
        """A few answers that got lost count as wrong. More of them mean that something is broken."""
        self._may_ask()
        if judge_pass.too_many({self.name: missing}, images):
            raise RuntimeError(f"{self.name} left out {len(missing)} of {len(images)} images.")
