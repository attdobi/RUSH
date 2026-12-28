#!/usr/bin/env python3
"""Read the final images once: the simple question, the final graph and the final tree.

Growth picks its rules on the validation images, so a score there flatters the
result. This script takes finished growth runs and has every reader answer the
images of a ``final`` split plan, which no run has used. It then decides
whether the graph or the tree won, by the rule in ``docs/graph-vs-tree-rule.md``.

The readings, in this order, each an ordinary run with its own record:

1. The judges answer the simple question twice. The second reading shows how
   much answers move by chance, and gives the tree its first answers.
2. The judges answer with the graph's rules.
3. The judges walk the tree. Only its follow-up questions are asked.
4. The Decisions models do the same three, one call per image.

One reader is primary: only its answers decide who won. A judge changes some
answers from one reading to the next, so with ``--readings N`` the primary
reader repeats steps 1 to 3 on its own until it has read everything N times.
Each image then counts by how often it was right, and the images of one request
count together. In the hidden-rule test it also reads the true rule
(``--true-rule``), which shows what a perfectly written rule could reach.

With ``--side-by-side`` every judge and every Decisions model takes these steps
on its own, all at the same time. So the slowest judge no longer holds up the
primary one. If one of them breaks off, the others finish.

A gain can also come from any added rule, or from any second look at an image.
With ``--controls`` the primary reader reads both: the simple question with a
neutral rule, and a tree that asks the simple question again wherever the grown
tree asks something. The graph has to beat the first and the tree the second.
Two more controls cost nothing and are always there: a lower cutoff for the
simple question (``--tune-votes``), and one yes in its two readings.

A graph may show labeled pictures. Those help a judge even when nobody grew a graph
to choose them. With ``--picture-controls N`` the primary reader also sees as many
pictures as the graph has, without a rule: its own surest mistakes on the training
images, and N sets drawn by chance with the graph's labels. The graph has to beat both.

An arm that kept no rule is not read. Images a judge left unanswered are asked
once more, and count as wrong after that. The record,
``data/final-readings/<id>/final.json``, is rewritten after every reading, so a
stopped run keeps what it has. A completed one also has ``answers.json``: every
reader's answer to every image, one column per reading.

``--go-on-from`` takes over what a stopped reading of the same policies had finished.
Those answers were paid for once and stand. Only the rest is read. ``--answers-from``
takes over from a completed reading of the same images what this one needs as well:
the simple question, and every policy that is in both.

A tree may ask how sure a second reader was. That judge then answers the simple
question once, before the others start, and nothing else.

    python scripts/run_final_reading.py --area Generative_AI --split-plan GenAI-1000.final.json \\
        --manifest GenAI-1000.manifest.jsonl --policy graph=exp-... --policy tree=texp-... \\
        --tune-votes data/runs/<training pass>/label_votes.jsonl          # offline rehearsal
    ... --live --allow-spend --max-cost-usd 5
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment import final_reading as final  # noqa: E402
from pipeline.experiment import grown_graph, judge_pass, rule_pool, rule_writer, start_flag  # noqa: E402
from pipeline.experiment.spend import Spend, direct_model, direct_runs, direct_spend, tree_spend  # noqa: E402
from pipeline.experiment.split_plan import load_split_plan, plan_summary  # noqa: E402
from pipeline.experiment.verdict import MAX_LOSS  # noqa: E402
from pipeline.manifest import load_policy_markdown, load_records  # noqa: E402
from pipeline.policy_diff import _version_dir  # noqa: E402
from pipeline.providers import anthropic_files, decisions, kg_label  # noqa: E402
from pipeline.providers.registry import limit_on_record, on_our_own_card  # noqa: E402
from pipeline.runner import reads_alone  # noqa: E402
from pipeline.scoring import _common  # noqa: E402
from pipeline.scoring.tasks import task_for_area  # noqa: E402
from pipeline.stored_answers import given_up  # noqa: E402
from pipeline.tree import first_answer  # noqa: E402
from pipeline.tree.crank import (  # noqa: E402
    BY_BRANCH, QUESTION_SHAPES, mint_tree_experiment_id, tree_experiments_root,
)
from pipeline.tree.judge_votes import read_votes  # noqa: E402
from pipeline.tree.model import BRANCHES, ROOT_ID, DecisionTree, child_id  # noqa: E402
from pipeline.tree.trace import load_traces  # noqa: E402
from pipeline.web.demo_area import FLAG_POLICY_AREA  # noqa: E402
from pipeline.web.study import LUNA, PANEL  # noqa: E402
from scripts import upload_photos  # noqa: E402

SCHEMA = "rush.final-reading/1"
TAG = "[final]"
DECISIONS = ("decisions/gpt-6-luna", "decisions/gemini-decision-2")
# What one judge may cost per 1,000 images before a reading has shown it.
FIRST_PASS_USD = 0.5
# The exit code of a direct reading that ended because a call was lost.
DIRECT_LOST_CALL = 5


class Stopped(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_policy(name: str, record: str, plan: dict) -> dict:
    """A growth run that has ended: what it learned and where the readers find it."""
    area = plan["area"]
    if record.startswith("texp-"):
        folder = tree_experiments_root(ROOT) / record
        state, tree = _read(folder / "experiment.json"), DecisionTree.load(folder / "tree.final.json")
        grown_graph.must_suit_every_image(record, state)
        # The reader gets each question the way it did while the tree grew.
        config = state.get("config") or {}
        out = {"kind": "tree", "path": folder / "tree.final.json", "version": tree.version,
               "learned": tree.n_questions - 1, "fingerprint": tree.fingerprint(),
               "question_shape": config.get("question_shape", QUESTION_SHAPES[0]),
               "short_answers": bool(config.get("short_answers"))}
        if start := state.get("notes", {}).get("start_policy"):
            out["start_policy"] = start["record"]
        if second := state.get("notes", {}).get("second_reader"):
            out["second_reader"] = second["model"]
        grown_graph.must_have_ended(record, state, area)
    else:
        graph = grown_graph.load(ROOT, record, area)
        state = graph.state
        shown = [" ".join(example) for example in graph.examples]
        out = {"kind": "graph", "path": graph.folder, "version": graph.version,
               "learned": len(graph.rules),
               "fingerprint": hashlib.sha256("\n".join([*graph.rules, *shown]).encode()).hexdigest()}
        if shown:
            out["example_pictures"] = len(shown)
        if by := state.get("sure_by"):
            out["sure_by"] = by
    if state["status"] != "completed":
        # What it had kept by then stands. The record says that growth ended early.
        out["stopped_in_step"] = len(state["cycles"]) - 1
    # The plan keeps its training and final images apart, so a run that trained
    # on the same images has not trained on these.
    grown, reads = state["split_plan"], plan_summary(plan)
    if (grown["fit_ids_sha256"] != reads["fit_ids_sha256"]
            or grown["gate_ids_sha256"] == reads["gate_ids_sha256"]):
        raise ValueError(f"{record} was not grown on this plan's training images, "
                         "or it chose its rules on the final images")
    return {"name": name, "record": record, **out}


def _asked_all(folder: Path) -> bool:
    """Whether a direct reading got to every image. It may have left some unanswered."""
    record = folder / "run.json"
    return record.is_file() and _read(record)["status"] in ("finished", "incomplete")


def _final_traces(folder: Path) -> list[Path]:
    """How each final image went down the tree."""
    traces = _read(folder / "experiment.json").get("traces") or []
    return [folder / t["file"] for t in traces if t["role"] == "gate"]


class Reading:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args, self.live, self.area = args, args.live, args.area
        self.task = task_for_area(args.area)
        records = load_records(args.manifest)
        self.plan = load_split_plan(args.split_plan, records)
        if self.plan["area"] != args.area or self.plan.get("gate_role") != "final":
            raise ValueError(f"{args.split_plan.name} is not a final plan for {args.area}")
        self.ids = sorted(self.plan["gate_ids"])
        self.truth = exp.load_truth_labels(args.manifest, task=self.task, restrict_ids=self.ids)
        self.judges = [m for m in args.judges.split(",") if m]
        self.apis = [m for m in args.apis.split(",") if m]
        if args.primary not in (*self.judges, *self.apis):
            args.primary = None    # Then there is no verdict, and every model has its own comparisons.
        if args.true_rule and args.area != start_flag.AREA:
            raise ValueError("only the hidden-rule test has a true rule")
        if args.controls and self.task.positive_class is None:
            raise ValueError("the controls are for yes/no tasks")
        if (args.readings > 1 or args.true_rule or args.controls) and args.primary not in self.judges:
            raise ValueError("the primary reader must be one of the judges")
        claude = [judge.startswith("anthropic/") for judge in self.judges]
        if args.half_price and not (any(claude) and (args.side_by_side or all(claude))):
            raise ValueError("only Claude answers in batches. Beside other judges --half-price needs --side-by-side")
        self.policies = [load_policy(*item.split("=", 1), self.plan) for item in args.policy]
        ours = [m for m in (*self.judges, *self.apis) if m.startswith(decisions.LOCAL_PREFIX)]
        if set(ours) & set(self.apis) or (ours and any(p["kind"] == "tree" for p in self.policies)):
            raise ValueError(f"{', '.join(ours)}: a Decisions model on a server of our own reads as one of the "
                             "--judges, and only graphs so far")
        seconds = sorted({p["second_reader"] for p in self.policies if "second_reader" in p})
        if len(seconds) > 1 or set(seconds) & set(self.judges):
            raise ValueError("all trees need the same second reader, and it is none of the judges")
        self.second = seconds[0] if seconds else None
        self.second_votes: list[Path] = []
        if args.best_start is not None and args.best_start not in {*self.judges, *seconds} - {args.primary}:
            raise ValueError("--best-start names one of the other judges")
        # A model on a card of our own reads one image at a time whatever --per-request says, and so does Google's
        # Decisions model.
        final_images = set(self.ids)
        self.requests = dict.fromkeys(
            [m for m in (*self.judges, *seconds) if not reads_alone(m)],
            judge_pass.requests([r for r in records if r.sample_id in final_images], args.per_request))
        graph = next((p["record"] for p in self.policies if p["name"] == final.GRAPH), None)
        for policy in self.policies:
            if policy.get("start_policy", graph) != graph:
                raise ValueError(f"{policy['record']} starts from the answers of {policy['start_policy']}, "
                                 "so that has to be the graph of this reading")
        self.asks_after = self._labels_with_questions()
        self.scores = self._tuning_scores()
        self.picture_sets = self._picture_sets() if args.picture_controls else {}
        self.files = {r.sample_id: r.repo_rel_path for r in records} if self.picture_sets else {}
        self.readings: list[tuple[str, str, dict[str, str]]] = []
        self.children: list[subprocess.Popen] = []
        self.stopping = False
        self.lock = threading.RLock()    # For the record and the spending, with readers side by side.
        # What one judge costs on these images: the dearest pass so far, per judge.
        self.judge_usd: float | None = None
        # Readings that were sent at the start because they are answered in batches, by policy and readers.
        self.ahead: dict[tuple[str, ...], deque[Future]] = defaultdict(deque)
        # The votes of each of the primary reader's readings of the simple question.
        self.simple_votes: list[list[dict]] = []
        # What the primary reader read in other requests, by policy.
        self.own_requests: dict[str, list[list[str]]] = {}
        self.spend = Spend()
        reading_id = args.reading_id or final.mint_reading_id()
        self.folder = args.out_dir / reading_id
        self.state = {
            "schema": SCHEMA, "reading_id": reading_id, "area": self.area, "live": self.live,
            "status": "running", "stop_reason": None, "started_at": _now(), "finished_at": None,
            "primary_reader": args.primary, "primary_readings": args.readings,
            "best_start": args.best_start, "per_request": args.per_request,
            **({"second_reader": self.second} if self.second else {}),
            **anthropic_files.on_record(), **kg_label.order_on_record(), **limit_on_record(self.judges),
            "cap_usd": args.max_cost_usd, "cost_usd_total": 0.0,
            "split_fingerprint": self.plan["fingerprint"],
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "policies": [{k: v for k, v in p.items() if k != "path"} for p in self.policies],
            # Policies written by hand for this reading, with their words.
            "written": {}, "cutoff": None, "runs": [],
            # Labeled training pictures that stand beside the graph's, every set of them.
            **({"picture_sets": {name: [[{"label": label, "image_id": i} for label, i in one] for one in sets]
                                 for name, sets in self.picture_sets.items()}} if self.picture_sets else {}),
        }
        self.finished: dict[tuple[str, str], deque[dict]] = defaultdict(deque)
        for earlier, note in ((args.go_on_from, "went_on_from"), (args.answers_from, "answers_from")):
            if earlier:
                self._take_over(_read(args.out_dir / earlier / "final.json"), whole=note == "answers_from")
                self.state[note] = earlier

    def _tuning_scores(self) -> dict[str, float] | None:
        """The primary reader's scores on training images, for the cutoff control."""
        if not self.args.tune_votes or self.task.positive_class is None:
            return None
        votes = read_votes(self.args.tune_votes, live=self.live)
        scores = final.judge_scores(votes, self.task, self.args.primary)
        if not scores or set(scores) - set(self.plan["fit_ids"]):
            raise ValueError("the cutoff may only be tuned on this plan's training images")
        return scores

    def _picture_sets(self) -> dict[str, list[tuple[tuple[str, str], ...]]]:
        """As many labeled training pictures as the graph shows, chosen without growing anything.

        The surest mistakes come from the primary reader's answers to the simple question. How sure it was
        is measured as it was while the graph grew.
        """
        graph = next((p for p in self.policies if p["name"] == final.GRAPH and "example_pictures" in p), None)
        if graph is None or self.args.primary not in self.judges or not self.args.tune_votes:
            raise ValueError("--picture-controls needs a graph that shows labeled pictures, the primary reader "
                             "among the judges, and its --tune-votes")
        shown = kg_label.example_pictures(load_policy_markdown(graph["path"]))
        truth = exp.load_truth_labels(self.args.manifest, task=self.task, restrict_ids=self.plan["fit_ids"])
        by = graph.get("sure_by", rule_pool.CONFIDENCE)
        said = {str(vote["image_id"]): (vote["label"], rule_pool.sureness(vote, by))
                for vote in read_votes(self.args.tune_votes, live=self.live)
                if _common.labeler_id_for(vote) == self.args.primary and vote.get("label") in self.task.classes}
        if set(said) - set(truth):
            raise ValueError("the pictures may only come from this plan's training images")
        surest = rule_pool.surest_mistakes(said, truth, len(shown))
        if len(surest) < len(shown):
            raise ValueError(f"the graph shows {len(shown)} pictures, but the primary reader's --tune-votes hold "
                             f"only {len(surest)} mistakes")
        return {final.SUREST: [surest], final.BY_CHANCE: [
            rule_pool.drawn_like(shown, truth, seed=f"{self.plan['fingerprint']}:{n}")
            for n in range(self.args.picture_controls)]}

    def _labels_with_questions(self) -> list[str]:
        """The digits after which the grown tree asks something, if it starts from the simple question."""
        for policy in self.policies:
            if policy["name"] == final.TREE and "start_policy" not in policy and self.task.positive_class is None:
                tree = DecisionTree.load(policy["path"])
                return [label for label in self.task.classes if not tree.node(child_id(ROOT_ID, label)).is_leaf]
        return []

    # ---- running and paying ------------------------------------------------

    def stop(self, *_: object) -> None:
        self.stopping = True
        for child in list(self.children):
            if child.poll() is None:
                child.terminate()

    def _call(self, argv: list[str], *, once: bool = False) -> int:
        """Run one child. ``once``: nobody reads these photos again, so they need no place in the cache."""
        if self.stopping:
            raise Stopped("canceled")
        child = subprocess.Popen([sys.executable, "-u", *argv], cwd=str(ROOT), text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 env={**os.environ, anthropic_files.ONCE_VAR: "1" if once else ""})
        self.children.append(child)
        if self.stopping:
            child.terminate()
        for line in child.stdout:
            print(line, end="", flush=True)
        code = child.wait()
        self.children.remove(child)
        if self.stopping:
            raise Stopped("canceled")
        return code

    def _left(self, need: float = 0.0) -> float:
        if not self.live:
            return 0.0
        left = self.args.max_cost_usd - self.spend.split_usd
        if left <= need:
            raise Stopped("cost_cap")
        return left

    def _at_once(self, readers: list[str]) -> int:
        return self.args.concurrency or judge_pass.at_once(readers)

    def _paid(self, *flags: str) -> list[str]:
        return ["--live", "--allow-spend", *flags] if self.live else []

    @contextmanager
    def _counting(self, spend_of: Callable[[], Spend]) -> Iterator[None]:
        """A reading that ends halfway has cost money too. Its answers are not used."""
        try:
            yield
        except Exception:
            with self.lock:
                self.spend.merge(spend_of().block())
            raise

    def _done(self, policy: str, kind: str, ids: list[str], spend: Spend,
              answers: dict[str, dict[str, str]] | None, readers: list[str], **note: str) -> None:
        """Without ``answers`` the reading broke off. It stays on the record with its cost."""
        with self.lock:
            self.spend.merge(spend.block())
            self.state["runs"].append({"policy": policy, "kind": kind, "readers": readers, "ids": ids,
                                       "cost_usd": round(spend.split_usd, 6), **note,
                                       **({"broke_off": True} if answers is None else {})})
            if answers is not None:
                self.readings += [(policy, reader, answers.get(reader, {})) for reader in readers]
            self.write()

    # ---- what an earlier reading had finished ------------------------------

    def _answers_of(self, kind: str, ids: list[str]) -> dict[str, dict[str, str]]:
        """Every reader's labels from finished runs of one kind."""
        if kind == "judges":
            return final.judge_answers((vote for path in judge_pass.vote_files(ROOT, ids)
                                        for vote in exp.load_votes(path.parent)), self.task)
        if kind == "tree":
            return final.tree_answers(
                (row for key in ids for path in _final_traces(tree_experiments_root(ROOT) / key)
                 for row in load_traces(path)), self.task)
        return final.direct_answers(
            (json.loads(line) for key in ids
             for line in (ROOT / "data" / "zero-shot" / key / "calls.jsonl").read_text(
                 encoding="utf-8").splitlines()), self.task)

    def _take_over(self, old: dict, *, whole: bool) -> None:
        """The readings that stand, in their order, by policy and reader.

        A reader that left out more images than a finished reading may starts that part again.
        ``whole``: ``old`` is a completed reading, and the simple question and every policy that is
        in both count. Otherwise it is a stopped one, and its policies have to be the same.
        """
        def asked(state: dict) -> list:
            return [state.get(key) for key in ("area", "live", "split_fingerprint", "manifest_sha256",
                                               "primary_reader")] + [
                state.get("per_request", judge_pass.PER_REQUEST), state.get("one_image_order"),
                state.get("max_tokens")]

        def policies(state: dict) -> dict[str, tuple[str, str]]:
            return {p["name"]: (p["record"], p["fingerprint"]) for p in state["policies"]}

        theirs, mine = policies(old), policies(self.state)
        if whole != (old["status"] == "completed") or asked(old) != asked(self.state) or not (whole or (
                theirs == mine and old.get("picture_sets") == self.state.get("picture_sets"))):
            raise ValueError(f"{old['reading_id']} is not a {'completed' if whole else 'stopped'} reading of "
                             f"these {'images' if whole else 'policies on these images'}, asked the same way")
        both = {final.SIMPLE, final.SIMPLE_AGAIN, *(name for name in mine if theirs.get(name) == mine[name])}
        for run in old["runs"]:
            if run.get("broke_off") or (whole and run["policy"] not in both):
                continue
            answers = self._answers_of(run["kind"], run["ids"])
            lost = given_up(*(ROOT / "data" / "runs" / key for key in run["ids"]))
            for reader in run["readers"]:
                left_out = [i for i in self.ids if i not in answers.get(reader, {}) and (reader, i) not in lost]
                parts = self.finished[run["policy"], reader]
                # A stopped reading may itself have taken these over.
                if not judge_pass.too_many({reader: left_out}, self.ids) and all(
                        run["ids"] != other["ids"] for other in parts):
                    parts.append({**run, "taken_from": old["reading_id"]})

    def _taken_over(self, policy: str, kind: str, readers: list[str]) -> list[str] | None:
        """The finished runs with the next reading of this policy, if all these readers have one."""
        with self.lock:
            waiting = [self.finished.get((policy, reader)) for reader in readers]
            if not all(waiting):
                return None
            runs = [parts.popleft() for parts in waiting]
        ids = list(dict.fromkeys(key for run in runs for key in run["ids"]))
        self._done(policy, kind, ids, Spend(), self._answers_of(kind, ids), readers,
                   taken_from=runs[0]["taken_from"])
        return ids

    # ---- one method per kind of reading ------------------------------------

    def _in_batches(self, policy: str, readers: list[str]) -> bool:
        """Whether these readers answer at half price. Labeled pictures cost less at the usual price, from the cache."""
        return self.args.half_price and all(reader.startswith("anthropic/") for reader in readers) and not (
            policy in self.picture_sets or any(
                p["name"] == policy and "example_pictures" in p for p in self.policies))

    def judges_read(self, policy: str, readers: list[str], version: str,
                    folder: Path | None = None, *, once: bool = False) -> list[Path]:
        """These judges on all images, then again on what a judge left out."""
        if waiting := self.ahead.get((policy, *readers)):
            return waiting.popleft().result()
        return self._judges_answer(policy, readers, version, folder, once=once)

    def _judges_answer(self, policy: str, readers: list[str], version: str,
                       folder: Path | None = None, *, once: bool = False) -> list[Path]:
        if ids := self._taken_over(policy, "judges", readers):
            return judge_pass.vote_files(ROOT, ids)
        guess = 0.0 if all(map(on_our_own_card, readers)) else FIRST_PASS_USD * len(self.ids) / 1000
        self._left(need=len(readers) * (guess if self.judge_usd is None else self.judge_usd))
        got = judge_pass.JudgePass()
        with self._counting(lambda: got.spend):
            judge_pass.ask(partial(self._call, once=True) if once else self._call, ROOT, area=self.area,
                           task=self.task, models=readers, ids=self.ids, manifest=self.args.manifest, version=version,
                           folder=folder, concurrency=self._at_once(readers),
                           per_request=self.args.per_request, stage="final",
                           paid=self._paid(*[judge_pass.HALF_PRICE] * self._in_batches(policy, readers)),
                           into=got, stopped=lambda: self.stopping)
        self.judge_usd = max(self.judge_usd or 0.0, got.spend.split_usd / len(readers))
        self._done(policy, "judges", got.run_ids, got.spend,
                   final.judge_answers(got.votes, self.task), readers)
        if judge_pass.too_many(got.missing, self.ids):
            raise Stopped("a judge left out too many images")
        return judge_pass.vote_files(ROOT, got.run_ids)

    def _note_requests(self, policy: dict, readers: list[str], ids: list[str]) -> None:
        """The images that the primary reader last saw together, if the tree sends requests of its own."""
        primary = self.args.primary
        if (policy["question_shape"] in BY_BRANCH and primary in readers and primary in self.requests
                and policy["name"] not in self.own_requests):
            rows = (json.loads(line) for key in ids for line in (
                tree_experiments_root(ROOT) / key / "answers.jsonl").read_text(encoding="utf-8").splitlines())
            self.own_requests[policy["name"]] = final.tree_requests(
                (r for r in rows if r["model_id"] == primary), self.requests[primary])

    def walk_tree(self, policy: dict, readers: list[str], first_answers: list[Path]) -> None:
        if ids := self._taken_over(policy["name"], "tree", readers):
            self._note_requests(policy, readers, ids)
            return
        key = mint_tree_experiment_id()
        argv = [str(Path(__file__).with_name("run_tree_experiment.py")), "--area", self.area,
                "--models", ",".join(readers), "--split-plan", str(self.args.split_plan),
                "--manifest", str(self.args.manifest), "--init-tree", str(policy["path"]),
                "--k-max", "0", "--experiment-id", key, "--question-shape", policy["question_shape"],
                "--concurrency", str(self._at_once(readers))]
        if policy["short_answers"]:
            argv.append("--short-answers")
        if "start_policy" in policy:
            argv += ["--start-policy", policy["start_policy"]]
        for path in first_answers:
            argv += ["--root-answers", str(path)]
        for path in self.second_votes if "second_reader" in policy else ():
            argv += ["--second-reader-votes", str(path)]
        folder = tree_experiments_root(ROOT) / key

        def paid_for() -> Spend:
            spend = Spend()
            for row in tree_spend(folder)["rows"]:
                spend.add(**{**row, "step": 0, "stage": "final"})
            return spend

        with self._counting(paid_for):
            code = self._call(argv + self._paid("--max-cost-usd", f"{self._left():.4f}"))
        if not (folder / "experiment.json").is_file():
            raise Stopped("step_failed")
        state = _read(folder / "experiment.json")
        self._note_requests(policy, readers, [key])
        self._done(policy["name"], "tree", [key], paid_for(), self._answers_of("tree", [key]), readers)
        if code or state["status"] != "completed":
            raise Stopped(state["status"] if state["status"].startswith("stopped") else "step_failed")

    # ---- policies written by hand, for the primary reader only -------------

    def _rule(self, name: str, version: str, rule: str) -> dict:
        """One rule in the form of a rule that a graph has learned."""
        base = _version_dir(ROOT, "v0.0", self.area)
        files, _, _ = rule_writer.RuleWriter(self.area).parse(json.dumps({
            "summary": "Written by hand for the final reading.", "title": "Written rule",
            "rule": rule, "favors": rule_writer.SEVERAL}), base_dir=base)
        folder = exp.materialize_candidate(base_dir=base, out_dir=self.folder / version,
                                           files=files, removed=[])
        self.state["written"][name] = rule
        return {"name": name, "kind": "graph", "version": version, "folder": folder}

    def _asked_again(self, grown: dict) -> dict:
        """The start of the grown tree. On each branch it has split, the question comes once more.

        A split on how sure the first answer was asks nobody, so the control has it too. Where the
        grown tree needs a second reader, the control asks the same judge again.
        """
        tree = DecisionTree.load(grown["path"])
        root, positive = tree.node(ROOT_ID), self.task.positive_class
        (negative,) = (c for c in self.task.classes if c != positive)
        question = f"Look at the image once more. {root.question}"
        control = DecisionTree.stump(area=self.area, classes=self.task.classes, label=positive).split_leaf(
            ROOT_ID, question=root.question, yes_label=positive, no_label=negative)
        places = [leaf.node_id for leaf in control.leaves()]
        while places:
            node = tree.node(places.pop())
            if node.is_leaf:
                continue
            asked, labels = question, (positive, negative)
            if str(node.question_id) in first_answer.OWN:
                below = [tree.node(child_id(node.node_id, branch)) for branch in BRANCHES]
                asked, labels = str(node.question), tuple(str(child.label) for child in below)
                places += [child.node_id for child in below]
            control = control.split_leaf(node.node_id, question=asked, yes_label=labels[0], no_label=labels[1])
        path = self.folder / "asked-again.json"
        control.save(path)
        self.state["written"][final.ASKED_AGAIN] = question
        same = ("question_shape", "short_answers", "start_policy")
        return {"name": final.ASKED_AGAIN, "kind": "tree", "path": path,
                **{key: grown[key] for key in same if key in grown}}

    def _pictures_alone(self) -> list[dict]:
        """Every set of ``picture_sets`` in the form of a rule that a graph has learned by example."""
        base, out = _version_dir(ROOT, "v0.0", self.area), []
        for name, sets in self.picture_sets.items():
            for shown in sets:
                version = f"pictures-{len(out)}"
                files, removed, _ = rule_writer.RuleWriter(self.area).place(
                    {"summary": "Labeled pictures without a rule, for the final reading.", "title": "Labeled pictures",
                     "rule": kg_label.BY_EXAMPLE, "favors": rule_writer.SEVERAL},
                    base_dir=base, examples=[(label, self.files[i]) for label, i in shown])
                folder = exp.materialize_candidate(base_dir=base, out_dir=self.folder / version,
                                                   files=files, removed=removed)
                out.append({"name": name, "kind": "graph", "version": version, "folder": folder,
                            "example_pictures": len(shown)})
        return out

    def _written(self, grown: list[dict]) -> list[dict]:
        out = self._pictures_alone()
        if self.args.true_rule:
            out.append(self._rule(final.TRUE_RULE, "true-rule",
                                  start_flag.TRUE_RULES[self.args.true_rule]))
        if self.args.controls:
            for policy in grown:
                if policy["name"] == final.GRAPH:
                    out.append(self._rule(final.NEUTRAL, "neutral-rule", final.NEUTRAL_RULE))
                elif policy["name"] == final.TREE:
                    out.append(self._asked_again(policy))
        return out

    def apis_read(self, policy: str, folder: Path | None, apis: list[str]) -> None:
        """These Decisions models, one after the other. Whoever loses a call starts again after a pause."""
        waiting = [api for api in apis if not self._taken_over(policy, "direct", [api])]
        for pause in (*judge_pass.PAUSES_S, None):
            if not waiting:
                return
            code, runs = self._apis_answer(folder, waiting)
            for api, run in runs.items():
                answers = self._answers_of("direct", [run.name]) if _asked_all(run) else None
                self._done(policy, "direct", [run.name], direct_spend([run], stage="final"), answers, [api])
                if answers is None:
                    continue
                waiting.remove(api)
                if judge_pass.too_many({api: [i for i in self.ids if i not in answers[api]]}, self.ids):
                    raise Stopped("a Decisions model left out too many images")
            if waiting and (code != DIRECT_LOST_CALL or pause is None):
                raise Stopped("step_failed")
            if waiting:
                print(f"{TAG} a Decisions model lost a call. Asking again in {pause} seconds.", flush=True)
                judge_pass.wait(pause, stopped=lambda: self.stopping)

    def _apis_answer(self, folder: Path | None, apis: list[str]) -> tuple[int, dict[str, Path]]:
        """The exit code, and every model's run. A model that was not asked has none."""
        out = ROOT / "data" / "zero-shot"
        before = {p.name for p in out.glob("zs-*")}
        argv = [str(Path(__file__).with_name("run_zero_shot_baseline.py")), "--area", self.area,
                "--split-plan", str(self.args.split_plan), "--manifest", str(self.args.manifest),
                "--apis", ",".join(apis), "--sets", "validation", "--out-dir", str(out)]
        if folder is not None:
            argv += ["--policy-dir", str(folder)]

        def written() -> dict[str, Path]:
            """The other Decisions model may read at the same time."""
            runs = {direct_model(path): path for path in direct_runs(out, before=before, truth=self.truth)}
            return {api: runs[api] for api in apis if api in runs}

        with self._counting(lambda: direct_spend(written().values(), stage="final")):
            code = self._call(argv + (self._paid("--max-cost-usd", f"{self._left():.4f}")
                                      or ["--dry-run"]))
        return code, written()

    # ---- the record --------------------------------------------------------

    def write(self) -> None:
        tuned = []
        if self.scores is not None:
            self.state["cutoff"] = final.tune_cutoff(
                self.scores, exp.load_truth_labels(self.args.manifest, task=self.task,
                                                   restrict_ids=self.plan["fit_ids"]), self.task)
            tuned = [final.at_cutoff(final.judge_scores(votes, self.task, self.args.primary),
                                     self.state["cutoff"]["cutoff"], self.task)
                     for votes in self.simple_votes]
        self.state.update(final.summarize(
            self.truth, self.readings, task=self.task, primary=self.args.primary, tuned=tuned,
            grew={p["name"]: p["learned"] > 0 for p in self.policies}, requests=self.requests,
            # The hidden-rule test asks only whether anything was learned.
            max_loss=1.0 if self.area == FLAG_POLICY_AREA else MAX_LOSS,
            best_start=self.args.best_start, own_requests=self.own_requests, asks_after=self.asks_after,
            draws=self.args.picture_controls or 1))
        self.state["cost_usd_total"] = round(self.spend.split_usd, 6)
        self.state["spend"] = self.spend.block()
        self._save("final.json", json.dumps(self.state, indent=1))

    def _save(self, name: str, text: str) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        draft = self.folder / f"{name}.tmp"
        draft.write_text(text + "\n", encoding="utf-8")
        draft.replace(self.folder / name)

    def write_answers(self) -> None:
        """Lets the site show which images a policy fixed or broke."""
        columns, count = [], Counter()
        for policy, reader, answers in self.readings:
            count[policy, reader] += 1
            columns.append({"policy": policy, "reader": reader, "reading": count[policy, reader],
                            "answers": [answers.get(i) for i in self.ids]})
        self._save("answers.json", json.dumps({
            "schema": "rush.final-answers/1", "images": self.ids,
            "truth": [self.truth[i] for i in self.ids], "columns": columns}))

    def _who_reads(self, readers: list[str], grown: list[dict], written: list[dict]) -> list[tuple[dict, list[str]]]:
        return [*((p, readers) for p in grown), *((p, [self.args.primary]) for p in written)]

    def _judge_round(self, readers: list[str], grown: list[dict], written: list[dict]) -> None:
        """The simple question twice, then every grown policy and every written one.

        A tree starts from the second reading, or from the answers of the graph below which it grew.
        """
        first = self.judges_read(final.SIMPLE, readers, "v0.0")
        if self.args.primary in readers:
            self.simple_votes.append([v for path in first for v in exp.load_votes(path.parent)])
        read = {final.SIMPLE_AGAIN: self.judges_read(final.SIMPLE_AGAIN, readers, "v0.0")}
        for policy, who in self._who_reads(readers, grown, written):
            if policy["kind"] == "graph":
                read[policy["name"]] = self.judges_read(
                    policy["name"], who, policy["version"], policy.get("folder"))
            else:
                self.walk_tree(policy, who, read[final.GRAPH if "start_policy" in policy else final.SIMPLE_AGAIN])

    def _all_rounds(self, readers: list[str], grown: list[dict], written: list[dict]) -> None:
        """One round for these judges, and the further ones if the primary reader is among them."""
        primary = self.args.primary in readers
        rounds = [(readers, grown, written if primary else [])]
        if primary:
            # Only the policies that get a verdict are read again.
            again = [p for p in grown if p["name"] in (final.GRAPH, final.TREE)]
            rounds += [([self.args.primary], again, written)] * (self.args.readings - 1)
        ahead = self._to_send_at_once(rounds)
        with ThreadPoolExecutor(len(ahead) or 1) as pool:
            for one in ahead:
                self.ahead[one[0], *one[1]].append(pool.submit(self._judges_answer, *one))
            for one in rounds:
                self._judge_round(*one)

    def _to_send_at_once(self, rounds: list[tuple[list[str], list[dict], list[dict]]]
                           ) -> list[tuple[str, list[str], str, Path | None]]:
        """The readings in batches. Each can take an hour, so all of them are sent at the start.

        Then none has shown what one costs, so all together have to fit under the cap by a careful guess.
        """
        out = []
        for one in rounds:
            out += [(final.SIMPLE, one[0], "v0.0", None), (final.SIMPLE_AGAIN, one[0], "v0.0", None),
                    *((p["name"], who, p["version"], p.get("folder"))
                      for p, who in self._who_reads(*one) if p["kind"] == "graph")]
        out = [one for one in out if self._in_batches(one[0], one[1])]
        need = 0.0
        for (policy, *readers), n in Counter((one[0], *one[1]) for one in out).items():
            finished = min(len(self.finished.get((policy, reader), ())) for reader in readers)
            need += max(0, n - finished) * judge_pass.half_price_usd(readers, len(self.ids))
        if need:
            self._left(need=need)
        return out

    def _apis_round(self, apis: list[str], grown: list[dict]) -> None:
        self.apis_read(final.SIMPLE, None, apis)
        for policy in grown:
            if policy["kind"] == "graph":
                # Asked this way, a request has no place for example pictures. As one of the judges
                # a Decisions model sees those, too.
                if "example_pictures" not in policy:
                    self.apis_read(policy["name"], policy["path"], apis)
            elif not {"start_policy", "second_reader"} & policy.keys():
                self.walk_tree(policy, apis, [])

    def _read_all(self) -> None:
        # The graphs come first, because a tree may start from their answers.
        grown = sorted((p for p in self.policies if p["learned"]), key=lambda p: p["kind"] != "graph")
        written = self._written(grown) if self.judges else []
        for policy in (*grown, *written) if self.live else ():
            if "example_pictures" in policy:
                # Growth has uploaded the graph's. That may be days ago, and an upload lasts two.
                upload_photos.examples((ROOT / name for _, name in kg_label.example_pictures(
                    load_policy_markdown(policy.get("folder") or policy["path"]))), self.area)
        if self.second:
            self.second_votes = self.judges_read(final.SIMPLE, [self.second], "v0.0", once=True)

        def apart(models: list[str]) -> list[list[str]]:
            """Who reads together. An empty group reads nothing."""
            return [[model] for model in models] if self.args.side_by_side else [models] * bool(models)

        parts = [partial(self._all_rounds, readers, grown, written) for readers in apart(self.judges)]
        parts += [partial(self._apis_round, apis, grown) for apis in apart(self.apis)]
        if not self.args.side_by_side:
            for part in parts:
                part()
            return
        with ThreadPoolExecutor(len(parts)) as pool:
            running = [pool.submit(part) for part in parts]
        for part in running:
            part.result()    # Raises what broke one of them off, once all have ended.

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.write()
        try:
            self._read_all()
            self.write_answers()
            self.state["status"] = "completed"
        except Stopped as exc:
            self.state.update(status="stopped", stop_reason=str(exc))
        except Exception:
            self.state.update(status="stopped", stop_reason="step_failed")
            raise
        finally:
            self.state["finished_at"] = _now()
            self.write()
        print(json.dumps({"kind": "final_reading", "reading_id": self.state["reading_id"],
                          "status": self.state["status"], "stop_reason": self.state["stop_reason"],
                          "cost_usd_total": self.state["cost_usd_total"]}))
        return 0 if self.state["status"] == "completed" else 1


def already_read(folder: Path, reading: Reading) -> str | None:
    """The images are final only once. A finished reading of the same policies stands.

    Other labeled pictures may join it later, if they come with ``--answers-from`` that reading.
    """
    records = sorted(p["record"] for p in reading.policies)
    for path in sorted(folder.glob("final-*/final.json")):
        old = _read(path)
        if (old["live"] and old["status"] == "completed"
                and old["split_fingerprint"] == reading.plan["fingerprint"]
                and sorted(p["record"] for p in old["policies"]) == records
                and (old.get("picture_sets") == reading.state.get("picture_sets")
                     or reading.args.answers_from != old["reading_id"])):
            return old["reading_id"]
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--area", required=True)
    ap.add_argument("--split-plan", required=True, type=Path, help="A plan whose gate role is final.")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--policy", action="append", default=[], metavar="NAME=RUN",
                    help="A finished growth run. graph=exp-... and tree=texp-... get the verdict. "
                         "Any other name is a secondary result. Repeatable.")
    ap.add_argument("--tune-votes", action="append", default=[], type=Path,
                    help="The primary reader's votes on the training images under the simple "
                         "question, for the cutoff control and for --picture-controls. Repeatable.")
    ap.add_argument("--primary", default=LUNA,
                    help="The one reader whose verdict counts. If it does not read, nobody gets a verdict.")
    ap.add_argument("--readings", type=int, default=1, metavar="N",
                    help="How often the primary reader reads the simple question, the graph, the "
                         "tree and the policies written by hand (default 1). Everything else is "
                         "read once.")
    ap.add_argument("--true-rule", choices=sorted(start_flag.TRUE_RULES), default=None,
                    help="The hidden-rule test: the primary reader also reads this rule.")
    ap.add_argument("--controls", action="store_true",
                    help="Yes/no tasks: the primary reader also reads a neutral rule and a tree that "
                         "only repeats the simple question. A grown policy should beat its own.")
    ap.add_argument("--picture-controls", type=int, default=0, metavar="N",
                    help="The primary reader also sees as many labeled training pictures as the graph shows, "
                         "without a rule: its surest mistakes in --tune-votes, and N sets drawn by chance. "
                         "One set can be lucky, so take several.")
    ap.add_argument("--best-start", metavar="JUDGE", default=None,
                    help="The judge that did best on the simple question alone on the validation "
                         "images. The graph and the tree are also compared with its simple question. It is "
                         "one of the judges or the second reader of a tree.")
    ap.add_argument("--judges", default=",".join(PANEL))
    ap.add_argument("--apis", default=",".join(DECISIONS))
    ap.add_argument("--side-by-side", action="store_true",
                    help="Every judge reads on its own, and so does every Decisions model, all at once.")
    ap.add_argument("--half-price", action="store_true",
                    help="Claude judges answer the simple question, and every graph without labeled pictures, in "
                         "batches. That costs half and takes up to an hour, rarely a day. Trees and other judges "
                         "are read as usual.")
    ap.add_argument("--per-request", type=int, default=judge_pass.PER_REQUEST, metavar="N",
                    help="Images per request when a judge answers the simple question or a graph "
                         "(default %(default)s). It has to be the number the policies grew with. A tree's "
                         "questions keep the shape of their growth run.")
    ap.add_argument("--go-on-from", metavar="READING",
                    help="A stopped reading of the same policies on the same images. What it finished "
                         "is taken over, and only the rest is read and paid for.")
    ap.add_argument("--answers-from", metavar="READING",
                    help="A completed reading of the same images with the same primary reader. What it read of "
                         "the simple question, and of every policy that is in both, is taken over.")
    ap.add_argument("--concurrency", type=int,
                    help="Open requests per model. By default the number each provider can take.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "final-readings")
    ap.add_argument("--reading-id", help="The name of this reading's folder. By default a new one.")
    ap.add_argument("--max-cost-usd", type=float, default=None)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--allow-spend", action="store_true")
    args = ap.parse_args(argv)
    if args.readings < 1 or args.picture_controls < 0:
        ap.error("--readings must be 1 or more, and --picture-controls not below 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.live != args.allow_spend or (args.live and not (args.max_cost_usd or 0) > 0):
        print(f"{TAG} --live, --allow-spend and --max-cost-usd go together", file=sys.stderr)
        return 2
    try:
        reading = Reading(args)
        if args.live and (done := already_read(args.out_dir, reading)):
            raise ValueError(f"{done} already read these images with these policies")
    except (ValueError, KeyError, OSError) as exc:
        print(f"{TAG} nothing was started: {exc}", file=sys.stderr)
        return 2
    return reading.run()


if __name__ == "__main__":
    raise SystemExit(main())
