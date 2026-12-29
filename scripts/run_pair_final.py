#!/usr/bin/env python3
"""Read the final images once, for a graph and a tree that have grown for pairs of labels.

Growth picks its texts on the validation images, so a score there flatters them. Here the judge answers images that no
run has learned from. Every policy starts from the same first answers and differs only for the images in doubt between
two labels (``pipeline/experiment/look_again.py``). These are the policies, in this order:

1. the simple question
2. two answers without a second request: the label of the most similar labeled image, and the first answer unless the
   seven most similar ones all have another label
3. a second look, once in each of ``--ways``
4. the second look that the graph and the tree grew on (``--grew-on``), overruled where it was wrong more often than
   right in training. That is a tree without questions, and nobody is asked
5. the graph and the tree: that second look with their lines and questions

A second look by itself repairs mistakes, because it finds similar labeled images well. So the graph and the tree are
compared with the simple question, and also with the second look alone (``against_second_look``). Only what goes beyond
that comes from their words. A tree also gives other labels where the judge is mostly wrong, and what goes beyond that
comes from its questions (``against_overruled``). The vote of the most similar images costs no request, so what has
learned has to beat that, too (``against_vote``). Level 0 is the second look behind the most similar images, before
anything was learned. It stands beside what comes after it (``against_level_0``) and beside what needs less than it
(``level_0_against``).

A graph or tree that kept no words is not read: its answers are those of the second look alone. Its comparison with that
look and with level 0 still counts when these are corrected for several tests, because both were planned before anything
grew. Otherwise the other form would pass at half of its p value. The record is ``data/final-readings/<id>/final.json``,
as for any final reading (``run_final_reading.py``), with every answer in ``answers.json``.

    python scripts/run_pair_final.py --area MNIST_Digits --split-plan FINAL-PLAN --manifest MANIFEST \\
        --models local/qwen4-35b-a3b --policy graph=exp-... --policy tree=texp-... --memory PLAN \\
        --look-alikes data/studies/.../look-alikes.jsonl --looked-again data/runs/...              # offline
    ... --live --allow-spend --max-cost-usd 1
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import signal
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment import final_reading as final, grown_graph, look_again, look_results  # noqa: E402
from pipeline.experiment.pair_growth import Answers, Case, Form, Graph, Tree, mostly_wrong  # noqa: E402
from pipeline.experiment.pair_judge import PairJudge, Stopped, said_in  # noqa: E402
from pipeline.experiment.pair_records import GROWS, START, graph_of, tree_of  # noqa: E402
from pipeline.experiment.spend import Spend, judge_rows, tree_spend  # noqa: E402
from pipeline.experiment.split_plan import load_split_plan  # noqa: E402
from pipeline.manifest import load_records  # noqa: E402
from pipeline.policy_diff import _version_dir  # noqa: E402
from pipeline.providers.registry import own_card_on_record  # noqa: E402
from pipeline.scoring.tasks import task_for_area  # noqa: E402
from pipeline.tree.answers import RouterCall  # noqa: E402
from pipeline.tree.crank import router_call_record, tree_experiments_root  # noqa: E402
from pipeline.tree.model import DecisionTree  # noqa: E402
from scripts.run_final_reading import SCHEMA, already_read  # noqa: E402

# What the site calls each way of a second look, and what stands beside them.
LOOKS = look_results.NAMES
LOOKUP, VOTE = LOOKS[look_results.LOOKUP], LOOKS[look_results.VOTE]
LEVEL_0, OVERRULED = "nearest", "{}, overruled where it was mostly wrong"


def load_policy(name: str, record: str, plan: Mapping[str, Any]) -> tuple[Form, dict[str, Any]]:
    """What a growth run has learned, and what the record says about it."""
    in_tree = record.startswith("texp-")
    folder = (tree_experiments_root if in_tree else exp.experiments_root)(ROOT) / record
    state = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    grown_graph.must_have_ended(record, state, plan["area"])
    if state.get("grows") != GROWS:
        raise ValueError(f"{record} has not grown for pairs of labels")
    grown_graph.must_not_know(record, state, plan)
    if in_tree:
        tree = DecisionTree.load(folder / "tree.final.json")
        form, version, learned = (found := tree_of(tree)), tree.version, len(found.learned)
    else:
        version = state["current_version"]
        form = Graph() if version == START else graph_of(_version_dir(ROOT, version, plan["area"]))
        learned = sum(map(len, form.learned.values()))
    return form, {"name": name, "record": record, "kind": form.kind, "version": version, "learned": learned,
                  "fingerprint": hashlib.sha256(json.dumps(form.learned, sort_keys=True).encode()).hexdigest()}


class Reading:
    """The run, and its record as its judge needs it (``pair_judge.Record``)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args, self.task = args, task_for_area(args.area)
        self.records = {record.sample_id: record for record in load_records(args.manifest)}
        self.plan = load_split_plan(args.split_plan, list(self.records.values()))
        if self.plan["area"] != args.area or self.plan.get("gate_role") != "final" or args.area != "MNIST_Digits":
            raise ValueError(f"{args.split_plan.name} is not a final plan for digits")
        self.ids = sorted(self.plan["gate_ids"])
        self.truth = exp.load_truth_labels(args.manifest, task=self.task, restrict_ids=self.ids)
        self.ways = [*dict.fromkeys([*args.ways.split(","), args.grew_on])]
        if unknown := {*self.ways} - ({*look_again.WAYS} - {"told"}):
            raise ValueError(f"no final reading looks again this way: {', '.join(sorted(unknown))}")
        self.forms = [load_policy(*item.split("=", 1), self.plan) for item in args.policy]
        self.policies = [about for _, about in self.forms]
        self.memory = load_split_plan(args.memory)["fit_ids"]
        trained = {*self.plan["fit_ids"]}
        # Hard cases come from the training images in doubt, never from the validation images. So do the counts of
        # where the judge is mostly wrong.
        self.alike = {image: one for image, one in look_again.read_alikes(args.look_alikes).items() if image in trained}
        truth = exp.load_truth_labels(args.manifest, task=self.task, restrict_ids=self.alike)
        again = look_again.votes(args.looked_again, self.task.classes)
        self.other = mostly_wrong(
            Case(image, truth[image], pair, said_in(again.get(image, {})).answer, None)
            for pair, some in look_again.in_doubt(self.alike, self.alike).items() for image in some)
        (judge,) = args.models.split(",")
        self.judge = PairJudge(judge, ROOT, area=args.area, manifest=args.manifest, records=self.records,
                               concurrency=args.concurrency, live=args.live, max_cost_usd=args.max_cost_usd)
        self.judge.record = self
        self.said: dict[str, dict[str, str]] = {}
        self.folder = args.out_dir / (args.reading_id or final.mint_reading_id())
        self.state: dict[str, Any] = {
            "schema": SCHEMA, "reading_id": self.folder.name, "area": args.area, "live": args.live, "grows": GROWS,
            "status": "running", "stop_reason": None, "started_at": exp.utcnow_iso(), "finished_at": None,
            "primary_reader": judge, "primary_readings": 1, "best_start": None, "per_request": 1,
            **own_card_on_record([judge]), "cap_usd": args.max_cost_usd, "cost_usd_total": 0.0,
            "split_fingerprint": self.plan["fingerprint"],
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "policies": self.policies, "written": {}, "cutoff": None, "runs": [],
            "in_doubt": None, "out_of_reach": None}

    # ---- the record --------------------------------------------------------

    @property
    def paid(self) -> float:
        return self.state["cost_usd_total"]

    def reading(self, run_id: str, stage: str, k: int) -> None:
        self.state["runs"][-1]["ids"].append(run_id)
        self.save()

    def answered(self, call: RouterCall, stage: str, k: int) -> None:
        with (self.folder / "calls.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(router_call_record(call, phase="gate", k=k, stage=stage), sort_keys=True) + "\n")

    def begin(self, policy: str, kind: str = "judges") -> None:
        self.state["runs"].append({"policy": policy, "kind": kind, "readers": [self.judge.name], "ids": []})
        print(f"[final] {policy}", flush=True)
        self.save()

    def save(self) -> None:
        spend = Spend()
        for run in self.state["runs"]:
            for run_id in run["ids"]:
                for row in judge_rows(ROOT / "data" / "runs" / run_id):
                    spend.add(step=0, stage="final", role="judge", **row)
        spend.merge(tree_spend(self.folder, {}))
        self.state.update(spend=spend.block(), cost_usd_total=round(spend.split_usd, 6))
        self._write("final.json", json.dumps(self.state, indent=1))

    def _write(self, name: str, text: str) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        draft = self.folder / f"{name}.tmp"
        draft.write_text(text + "\n", encoding="utf-8")
        draft.replace(self.folder / name)

    def note(self, policy: str, answers: Mapping[str, str]) -> None:
        """The answers of one policy to all images, and how it does beside the others so far."""
        self.said[policy] = dict(answers)
        self.state.update(final.summarize(
            self.truth, [(name, self.judge.name, said) for name, said in self.said.items()], task=self.task,
            primary=self.judge.name, grew={one["name"]: one["learned"] > 0 for one in self.policies}))
        level_0, base = LOOKS[LEVEL_0], LOOKS[self.args.grew_on]
        grown = [one["name"] for one in self.policies]
        # Both forms count in the two main comparisons, whatever they kept.
        same = {one["name"]: self.said[base] for one in self.policies if not one["learned"] and base in self.said}
        both = same | self.said
        for name, said, pairs in (
                ("against_second_look", both, {arm: (base, arm) for arm in grown}),
                ("against_overruled", self.said, {arm: (OVERRULED.format(base), arm) for arm in grown}),
                ("against_vote", self.said, {arm: (VOTE, arm) for arm in dict.fromkeys((LOOKS["hard"], base, *grown))}),
                ("against_level_0", both,
                 {arm: (level_0, arm) for arm in (LOOKS["hard"], base, *grown) if arm != level_0}),
                ("level_0_against", self.said, {other: (other, level_0) for other in (
                    LOOKUP, VOTE, LOOKS["named"], LOOKS["random"])})):
            if found := final.verdicts(self.truth, said, pairs, self.task):
                self.state[name] = found
        self.save()

    # ---- the readings ------------------------------------------------------

    def _read_all(self) -> None:
        self.begin(final.SIMPLE)
        first = _usable(self.judge.read(self.ids, "final"))
        self.note(final.SIMPLE, first)
        # An image without a first answer stays wrong, but for the two that can do without one.
        alike = look_again.look_alikes({image: first.get(image, "") for image in self.ids}, self.memory, self.records)
        self.note(LOOKUP, {image: one.near[0][0] for image, one in alike.items()})
        self.note(VOTE, {image: one.vote for image, one in alike.items() if one.vote})
        doubts = {image: pair for pair, some in look_again.in_doubt(alike, first).items() for image in some}
        self.state.update(in_doubt=len(doubts), out_of_reach=sum(
            self.truth[image] not in pair.split("|") for image, pair in doubts.items()))
        sure = {image: label for image, label in first.items() if image not in doubts}
        base: Answers = {}
        for way in self.ways if doubts else ():
            self.begin(LOOKS[way])
            again = self.judge.read(sorted(doubts), "final", parts=look_again.pick(
                way, alike={**self.alike, **alike}, records=self.records, again=doubts, learn_from=self.alike,
                memory=self.memory, seed=self.plan["fingerprint"]))
            self.note(LOOKS[way], sure | _usable(again))
            if way == self.args.grew_on:
                base = again
                self.judge.show(self.folder / f"parts-{self.judge.readings}.jsonl", doubts)
                self.note(OVERRULED.format(LOOKS[way]), sure | {
                    image: self.other.get(Tree.place(pair, said), said) for image, pair in doubts.items()
                    if (said := base[image].answer)})
        for form, about in self.forms:
            if doubts and about["learned"]:
                self.begin(about["name"], "judges" if form.kind == "graph" else "questions")
                cases = form.read([Case(image, self.truth[image], pair, said, form.place(pair, said), why)
                                   for image, pair in doubts.items() for said, why, _ in [base[image]]],
                                  lambda stage, k, asked, form=form: self.judge.ask(form, stage, k, asked), "final")
                self.note(about["name"], sure | {case.image: case.said for case in cases if case.said})
        self._write("answers.json", json.dumps({
            "schema": "rush.final-answers/1", "images": self.ids, "truth": [self.truth[i] for i in self.ids],
            "columns": [{"policy": policy, "reader": self.judge.name, "reading": 1,
                         "answers": [said.get(i) for i in self.ids]} for policy, said in self.said.items()]}))

    def run(self) -> int:
        self.save()
        status, reason = "stopped", "step_failed"
        try:
            self._read_all()
            status, reason = "completed", None
        except Stopped as exc:
            reason = str(exc)
        finally:
            self.state.update(status=status, stop_reason=reason, finished_at=exp.utcnow_iso())
            self.save()
        print(json.dumps({"kind": "final_reading", **{key: self.state[key] for key in (
            "reading_id", "status", "stop_reason", "cost_usd_total")}}), flush=True)
        return int(self.state["status"] != "completed")


def _usable(answers: Answers) -> dict[str, str]:
    """An image without a usable answer is left out, and counts as wrong."""
    return {image: one.answer for image, one in answers.items() if one.answer}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--area", required=True)
    parser.add_argument("--split-plan", type=Path, required=True, help="A plan whose gate role is final.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--models", required=True, help="The judge that the graph and the tree learned from.")
    parser.add_argument("--policy", action="append", default=[], metavar="NAME=RUN",
                        help="A finished growth run: graph=exp-... or tree=texp-...")
    parser.add_argument("--memory", type=Path, required=True,
                        help="The plan whose labeled training images the answers are compared with.")
    parser.add_argument("--look-alikes", type=Path, required=True,
                        help="Which training images are in doubt, from the study in which the policies grew.")
    parser.add_argument("--looked-again", type=Path, nargs="+", required=True, metavar="RUN",
                        help="The runs in which the judge read them again, the way of --grew-on.")
    parser.add_argument("--ways", default="named,random,nearest,more,hard", help="The second looks to read.")
    parser.add_argument("--grew-on", choices=look_again.WAYS, default="hard", help="The one that the policies grew on.")
    parser.add_argument("--reading-id")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "final-readings")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-cost-usd", type=float, default=1.0)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--allow-spend", action="store_true")
    args = parser.parse_args(argv)
    args.answers_from = None    # Every reading of pairs asks for all answers itself.
    if args.live != args.allow_spend:
        print("[final] --live and --allow-spend go together", file=sys.stderr)
        return 2
    try:
        reading = Reading(args)
        if args.live and (done := already_read(args.out_dir, reading)):
            raise ValueError(f"{done} already read these images with these policies")
    except (KeyError, OSError, ValueError) as exc:
        print(f"[final] nothing was started: {exc}", file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, reading.judge.stop)
    signal.signal(signal.SIGINT, reading.judge.stop)
    return reading.run()


if __name__ == "__main__":
    raise SystemExit(main())
