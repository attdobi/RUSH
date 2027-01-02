#!/usr/bin/env python3
"""Grow a graph or a tree for all pairs of labels at once, on top of a second look.

A judge has answered the simple question about every training and validation image. It has also looked twice at the
images in doubt between two labels (``look_again.py``). Both are earlier steps of the study, so this script takes over
their answers and asks nobody again. From there it goes on in rounds (``pair_growth.py``):

1. A writer gets the mistakes of one half of the training images, pair by pair, and writes three texts for each place:
   lines for a graph, yes/no questions for a tree. It gets only those whose right label is one of the two.
2. The judge reads the other half with them. For each place the best text is chosen, or none.
3. The judge reads the validation images with all chosen texts together. They stay if recall and false alarms are
   better by more than chance, else none does.
4. The next round starts from the new answers, and the halves change their parts.

``--max-cost-usd`` can't be passed. Before each request, also a repeated one, the writer sets aside what it can cost at
most. If that is more than what is left, the growth ends with what it has kept, and the run counts as completed.

A graph is read by ``run_bulk_labeling.py``, one run for each reading. A tree is read here, one question at a time. The
requests are the same but for the text: the question, the labeled pictures of the second look, and the image. The
record is ``data/experiments/exp-*`` for a graph and ``data/tree-experiments/texp-*`` for a tree.

    python scripts/run_pair_growth.py --form graph --area MNIST_Digits --split-plan PLAN --manifest MANIFEST \\
        --models local/qwen4-35b-a3b --first-answers data/runs/... --looked-again data/runs/... \\
        --look-alikes data/studies/.../look-alikes.jsonl --parts data/studies/.../parts-hard.jsonl     # offline
    ... --live --allow-spend --max-cost-usd 5
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from functools import partial
import itertools
import json
from pathlib import Path
import signal
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment import judge_pass, look_again, pair_growth, pair_writer  # noqa: E402
from pipeline.experiment.pair_growth import Case, Graph, Sheet, Tree  # noqa: E402
from pipeline.experiment.pair_judge import PairJudge, Stopped, image_ref, said_in  # noqa: E402
from pipeline.experiment.pair_records import GraphRecord, Scores, TreeRecord  # noqa: E402
from pipeline.experiment.split_plan import load_split_plan, plan_summary  # noqa: E402
from pipeline.manifest import load_records  # noqa: E402
from pipeline.providers.kg_label import MNIST_QUESTION  # noqa: E402
from pipeline.providers.registry import own_card_on_record  # noqa: E402
from pipeline.scoring.tasks import task_for_area  # noqa: E402
from pipeline.tree.crank import mint_tree_experiment_id  # noqa: E402
from pipeline.tree.question_pool import half_to_look_at  # noqa: E402

FORMS = {"graph": Graph, "tree": Tree}


def rehearsal(messages: Sequence[Mapping[str, Any]], **_: Any) -> str:
    """Three texts for a run without models. They say nothing about the images."""
    first, second = json.loads(messages[1]["content"][0]["text"])["in_doubt_between"]
    question, turn = "yes/no questions" in messages[0]["content"], next(_TURNS)
    return json.dumps({"texts": [{
        "text": f"Is mark {turn}.{n} there?" if question else f"Rehearsal {turn}.{n}: a {first} is not a {second}.",
        "why": "This is a rehearsal."} for n in range(1, pair_growth.TEXTS + 1)]})


_TURNS = itertools.count(1)


class Growth:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args, self.live, self.form = args, args.live and args.allow_spend, FORMS[args.form]()
        plan = load_split_plan(args.split_plan)
        if plan["area"] != args.area or args.area != "MNIST_Digits":
            raise ValueError("Only digits can grow for all pairs. The lookup that finds the doubts compares pixels.")
        (judge,), self.task = args.models.split(","), task_for_area(args.area)
        self.records = {record.sample_id: record for record in load_records(args.manifest)}
        self.truth = exp.load_truth_labels(args.manifest, task=self.task)
        votes = [look_again.votes(runs, self.task.classes) for runs in (args.first_answers, args.looked_again)]
        alike = look_again.read_alikes(args.look_alikes)
        half = half_to_look_at(plan["fit_ids"], per_request=1)
        self.halves = [self._cases(alike, images, votes[1]) for images in (half, {*plan["fit_ids"]} - half)]
        self.checks = self._cases(alike, plan["gate_ids"], votes[1])
        in_doubt = [case.image for case in (*self.halves[0], *self.halves[1], *self.checks)]
        self.judge = PairJudge(judge, ROOT, area=args.area, manifest=args.manifest, records=self.records,
                               concurrency=args.concurrency, live=self.live, max_cost_usd=args.max_cost_usd)
        self.judge.show(args.parts, in_doubt)
        lost = [image for image in in_doubt if image not in votes[1]]
        if len(lost) > exp.allowed_unanswered(len(in_doubt)):
            raise ValueError(f"The second look has no answer for {len(lost)} of {len(in_doubt)} images in doubt.")
        self.scores = Scores(judge, self.task, {image: self.truth[image] for image in plan["gate_ids"]},
                             {image: said_in(vote) for image, vote in votes[0].items()})
        self.writer = pair_writer.Writer(
            args.area, self.form, {image: self.records[image].absolute_path for image in in_doubt}, model=args.writer,
            chat=None if self.live else rehearsal)
        self.record = self.judge.record = self._record(plan)

    def _cases(self, alike: Mapping[str, look_again.Alike], images: Iterable[str],
               second: Mapping[str, Mapping[str, Any]]) -> list[Case]:
        cases = []
        for pair, some in look_again.in_doubt(alike, images).items():
            for image in some:
                said, why, sure = said_in(second.get(image, {}))
                cases.append(Case(image, self.truth[image], pair, said, self.form.place(pair, said), why, sure))
        return cases

    def _record(self, plan: Mapping[str, Any]) -> GraphRecord | TreeRecord:
        args = self.args
        about = {
            "area": args.area, "seed": args.seed, "drafter_model": args.writer, "max_cost_usd": args.max_cost_usd,
            "dry_run": not self.live, "split_plan": plan_summary(plan), **own_card_on_record([self.judge.name]),
            "notes": {"first_answers": [run.name for run in args.first_answers],
                      "looked_again": [run.name for run in args.looked_again]}}
        if isinstance(self.form, Tree):
            return TreeRecord(
                ROOT, args.experiment_id or mint_tree_experiment_id(), self.scores, question=MNIST_QUESTION,
                images={image: image_ref(self.records[image], args.area) for image in plan["gate_ids"]},
                pairs={case.image: case.pair for case in self.checks}, **about)
        training = sorted((*self.halves[0], *self.halves[1]), key=lambda case: (case.truth, case.image))
        files, hard = {case.image: self.records[case.image].repo_rel_path for case in training}, {}
        for case in training:
            if case.truth in case.pair.split("|"):
                hard.setdefault(case.pair, []).append((case.truth, files[case.image]))
        return GraphRecord(ROOT, args.experiment_id or exp.mint_experiment_id(), self.scores, manifest=args.manifest,
                           hard=hard, files=files,
                           run_number=exp.next_run_number(ROOT, args.area, also_count=args.count_runs_in), **about)

    # ---- asking ------------------------------------------------------------

    def write(self, k: int, sheets: list[Sheet]) -> dict[str, list[str]]:
        """The texts for each place. Without a single usable reply the writer is asked again, after a pause.

        At the limit the places that are left get no text, and the round goes on with the others. It is the last one.
        """
        if self.writer.purse.empty or not self.writer.can_ask(sheets[0], self.args.max_cost_usd - self.record.paid):
            raise pair_writer.LimitReached
        texts: dict[str, list[str]] = {}

        def done(sheet: Sheet, reply: pair_writer.Reply) -> None:
            self.record.written(k + 1, sheet, reply)
            if reply.texts:
                texts[sheet.place] = [one.text for one in reply.texts]
            else:
                print(f"[grow] no text for {sheet.place.strip()}: {reply.error}", flush=True)

        self.record.open(k + 1, f"step {k + 1}: writing for {len(sheets)} places")
        for pause in (*judge_pass.PAUSES_S, None):
            self.writer.all(sheets, done, partial(self.judge.check, free=True),
                            left=self.args.max_cost_usd - self.record.paid)
            if texts:
                print(f"[grow] step {k + 1}: {sum(map(len, texts.values()))} texts for {len(texts)} places", flush=True)
                return texts
            if self.writer.purse.empty:
                raise pair_writer.LimitReached
            if pause is None:
                raise RuntimeError("The writer gave no usable text for any place.")
            judge_pass.wait(pause, lambda: self.judge.stopping)

    def ask(self, stage: str, k: int, asked: Sequence[tuple[Case, tuple[str, ...]]]) -> pair_growth.Answers:
        self.record.save(phase=f"step {k + 1}: {stage}, {len(asked)} images")
        return self.judge.ask(self.form, stage, k + 1, asked)

    # ---- the whole run -----------------------------------------------------

    def run(self) -> int:
        status, reason, stopped = "stopped", None, "step_failed"
        try:
            reason = self._grow()
            status, stopped = "completed", None
        except Stopped as exc:
            stopped = str(exc)
        finally:
            self.record.end(status, reason, stopped=stopped)
            print(json.dumps({"kind": self.args.form, "experiment_id": self.record.folder.name, "status": status,
                              "stop_reason": stopped, "cost_usd_total": self.record.paid}), flush=True)
        return int(status != "completed")

    def _grow(self) -> str:
        """The rounds, and why there are no more."""
        self.record.simple_question()
        look = self.scores.decide((), self.checks)
        self.record.second_look(self.checks, look)
        print(f"[grow] the second look: {look['reason']}", flush=True)
        if not look["pass"]:
            return "The second look did not pass on the validation images, so nothing grows on top of it."
        done, at_limit = 0, True
        with suppress(pair_writer.LimitReached):
            for one in pair_growth.grow(self.form, self.halves, self.checks, write=self.write, ask=self.ask,
                                        decide=self.scores.decide, seed=str(self.args.seed)):
                self.record.round(one, self.form)
                done, came_of_it = one.k, one.rule["reason"] if one.rule else "no text helped"
                print(f"[grow] step {one.k + 1}: {came_of_it}", flush=True)
            at_limit = self.writer.purse.empty
        if at_limit:
            return (f"After round {done} another request to the writer could have gone beyond its limit of "
                    f"${self.args.max_cost_usd:.2f}.")
        return (f"All {done} rounds are done." if done == pair_growth.ROUNDS else
                f"No pair of labels had enough mistakes left that words can repair, after round {done}.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--form", choices=FORMS, required=True)
    parser.add_argument("--area", required=True)
    parser.add_argument("--split-plan", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--models", required=True, help="The one judge that learns.")
    parser.add_argument("--first-answers", type=Path, nargs="+", required=True, metavar="RUN",
                        help="The runs in which it answered the simple question.")
    parser.add_argument("--looked-again", type=Path, nargs="+", required=True, metavar="RUN",
                        help="The runs in which it read the images in doubt again.")
    parser.add_argument("--look-alikes", type=Path, required=True, help="Which images are in doubt, and between what.")
    parser.add_argument("--parts", type=Path, required=True, help="The labeled pictures of the second look.")
    parser.add_argument("--writer", default=pair_writer.MODEL)
    parser.add_argument("--experiment-id")
    parser.add_argument("--count-runs-in", type=Path, action="append", default=[],
                        help="Another checkout whose graph versions keep their numbers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-cost-usd", type=float, default=5.0)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--allow-spend", action="store_true")
    args = parser.parse_args(argv)
    if args.live and not args.allow_spend:
        print("[grow] refusing --live without --allow-spend", file=sys.stderr)
        return 2
    try:
        growth = Growth(args)
    except (OSError, ValueError) as exc:
        print(f"[grow] nothing was started: {exc}", file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, growth.judge.stop)
    signal.signal(signal.SIGINT, growth.judge.stop)
    return growth.run()


if __name__ == "__main__":
    raise SystemExit(main())
