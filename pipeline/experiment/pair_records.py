"""The records of a graph and a tree that grow for all pairs of labels at once, in the form that the site reads.

Step 0 is the simple question and step 1 the second look. Both are the same for a graph and a tree, and their answers
come from earlier steps of the study. Every round of growth after that is one more step (``pair_growth.py``). For each
step that it keeps, a graph writes a folder in ``policy-graph`` and a tree writes itself and the path of every
validation image. What a run cost is read from its logs, so a run that was killed loses nothing.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
import json
import os
from pathlib import Path
import re
import threading
from typing import Any

from pipeline import experiment as exp
from pipeline.experiment import pair_writer
from pipeline.experiment.pair_growth import (
    CHECK, ROUNDS, TRAINING, VALIDATION, Case, Draft, Graph, Round, Said, Sheet, Tree, in_doubt_question,
)
from pipeline.experiment.spend import graph_spend, tree_spend
from pipeline.experiment.start_digits import ROOT, _node
from pipeline.providers.kg_label import BY_EXAMPLE, with_examples
from pipeline.providers.pricing import compute_call_cost
from pipeline.scoring.cost_ledger import build_cost_row
from pipeline.scoring.run_scoring import run_scoring
from pipeline.scoring.tasks import ScoringTask
from pipeline.tree import trace
from pipeline.tree.answers import Answer, AnswerStore, ImageRef, RouterCall
from pipeline.tree.crank import router_call_record, tree_experiments_root
from pipeline.tree.model import BRANCHES, NO, ROOT_ID, UNKNOWN, YES, DecisionTree, child_id, question_id

TOKENS = ("input_tokens", "cached_input_tokens", "cache_creation_input_tokens", "output_tokens")
GROWS = "pairs"     # What the state says under ``grows``. Such a graph is read with a second look, never as a whole.
START = "v0.0"
# What a tree's answers and calls say they were asked for, by stage. The site and the spending know these names.
PHASES = {CHECK: "candidates", VALIDATION: "gate", TRAINING: "fit"}
ALPHA = 0.05
SECOND_LOOK = "An image in doubt between two labels is read again, next to labeled pictures of both."


def said(cases: Iterable[Case]) -> dict[str, Said]:
    return {case.image: Said(case.said, case.why, case.sure) for case in cases}


class Scores:
    """How a judge does on all validation images. An image without a usable answer counts as wrong."""

    def __init__(self, judge: str, task: ScoringTask, truth: Mapping[str, str], first: Mapping[str, Said]) -> None:
        """``first`` holds the answers to the simple question. The cases of a step stand in for them."""
        self.judge, self.task, self.truth, self.first = judge, task, dict(truth), first

    def said(self, cases: Iterable[Case] = ()) -> dict[str, Said]:
        """The answer to every validation image, with these cases."""
        return {image: self.first.get(image, Said(None)) for image in self.truth} | said(cases)

    def _votes(self, cases: Iterable[Case]) -> list[dict[str, Any]]:
        return [{"image_id": image, "model_id": self.judge, "label": one.answer or self.task.abstain}
                for image, one in self.said(cases).items()]

    def _compare(self, before: Iterable[Case], after: Iterable[Case]) -> dict[str, Any]:
        return exp.gate_comparison(self._votes(before), self._votes(after), self.truth, task=self.task, basis="all")

    def decide(self, before: Sequence[Case], after: Sequence[Case]) -> dict[str, Any]:
        """The rule of every growth run. The simple question is the start that no step may fall behind."""
        comparison = self._compare(before, after)
        return {**exp.recall_fpr_rule(comparison, flip_alpha=ALPHA, anchor=self._compare((), after)),
                "comparison": comparison}

    def metrics(self, cases: Sequence[Case]) -> dict[str, Any]:
        return exp.panel_metrics(self._votes(cases), self.truth, task=self.task)

    def panel(self, cases: Sequence[Case]) -> dict[str, Any]:
        now = self._compare(cases, cases)
        return {"n": len(self.truth), "undecided": len(self.truth) - now["n_after"], "recall": now["recall_after"],
                "fpr": now["fpr_after"],
                "correct": sum(vote["label"] == self.truth[vote["image_id"]] for vote in self._votes(cases))}


def _gate(rule: Mapping[str, Any]) -> dict[str, Any]:
    comparison = rule["comparison"]
    return {"decision": "accept" if rule["pass"] else "skip", "metric_pass": rule["pass"], "decided_by": "metric_rule",
            "mode": "metric", "scorer": exp.SYSTEM_SCORER, "basis": "all", "rationale": rule["reason"],
            **{key: rule[key] for key in ("objective", "flip_alpha", "recall_tol", "fpr_tol", "recall_before",
                                          "recall_after", "fpr_before", "fpr_after")},
            **{key: comparison[key] for key in ("value_before", "value_after", "flips")},
            "comparison": comparison, "rule": {key: value for key, value in rule.items() if key != "comparison"}}


def _left(cases: Sequence[Case]) -> dict[str, int]:
    """Of these images in doubt, how many are still wrong, and how many of those a text can repair."""
    return {"images": len(cases), "wrong": sum(not case.right for case in cases),
            "in_reach": sum(case.in_reach for case in cases)}


def _labels(pair: str) -> tuple[str, str]:
    first, second = pair.split("|")
    return first, second


class Record:
    """``experiment.json`` of one run. ``state`` is what it says, and :meth:`save` writes it."""

    texts: str      # What the site calls the number of texts of a round.

    def __init__(self, folder: Path, scores: Scores, **about: Any) -> None:
        self.folder, self.scores, self.lock = folder, scores, threading.RLock()
        self.why: dict[tuple[str, str], str] = {}       # The writer's reason for a text at a place.
        self.state: dict[str, Any] = {
            "experiment_id": folder.name, "grows": GROWS, "status": "running", "phase": "started", "dry_run": False,
            "started_at": exp.utcnow_iso(), "finished_at": None, "judge_models": [scores.judge], "k_max": 1 + ROUNDS,
            "drafter_effort": pair_writer.EFFORT, "gate_objective": "recall_fpr", "gate_basis": "all",
            "gate_flip_alpha": ALPHA, "gate_recall_tol": exp.DEFAULT_GATE_RECALL_TOL,
            "gate_fpr_tol": exp.DEFAULT_GATE_FPR_TOL, "pool": [], "cycles": [], **about}
        self.folder.mkdir(parents=True)

    def spend(self) -> dict[str, Any]:
        raise NotImplementedError

    def save(self, **known: Any) -> None:
        with self.lock:
            self.state.update(known, updated_at=exp.utcnow_iso(), spend=self.spend())
            self.state["cost_usd_total"] = self.state["spend"]["total_usd"]
            draft = self.folder / "experiment.json.tmp"
            draft.write_text(json.dumps(self.state, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(draft, self.folder / "experiment.json")

    def log(self, name: str, *rows: Mapping[str, Any]) -> None:
        with self.lock, (self.folder / name).open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(row, sort_keys=True) + "\n" for row in rows)

    @property
    def paid(self) -> float:
        return self.state["cost_usd_total"]

    def open(self, k: int, phase: str) -> None:
        self.state["cycles"].append({"k": k, "status": "open", "started_at": exp.utcnow_iso()})
        self._before = self.paid if k else 0.0
        self.save(phase=phase)

    def _close(self, status: str, cases: Sequence[Case], *, tried: Sequence[Case] | None = None, **more: Any
               ) -> None:
        self.save()
        self.state["cycles"][-1].update(
            status=status, closed_at=exp.utcnow_iso(), cost_usd=round(self.paid - self._before, 6),
            validation_panel=self.scores.panel(cases), **({"in_doubt": _left(cases)} if cases else {}),
            metrics={"test": self.scores.metrics(cases),
                     **({} if tried is None else {"test_candidate": self.scores.metrics(tried)})}, **more)
        self.save()

    def simple_question(self, **more: Any) -> None:
        """Step 0."""
        self.open(0, "the simple question")
        self._close("baseline", (), kind="baseline", **more)

    def written(self, k: int, sheet: Sheet, reply: pair_writer.Reply) -> None:
        """What the writer got and gave for one place, and what that cost. Several can come in at the same time."""
        with self.lock:
            self._written(k, sheet, reply)

    def _written(self, k: int, sheet: Sheet, reply: pair_writer.Reply) -> None:
        pool = self.state["cycles"][-1].setdefault("pool", {self.texts: 0, "sheets": []})
        (first, second), n = _labels(sheet.pair), len(pool["sheets"]) + 1
        (self.folder / "agents").mkdir(exist_ok=True)
        (self.folder / "agents" / f"k{k}-writer-{n}.json").write_text(json.dumps({
            "k": k, "place": sheet.place, "messages": reply.messages, "raw_response": reply.raw, "error": reply.error,
            "examples": [{"image_id": case.image, "truth": case.truth, "said": case.said}
                         for case in (*sheet.wrong, *sheet.right)]}, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        self.why.update({(sheet.place, one.text): one.why for one in reply.texts})
        self._book(k, n, reply)
        pool[self.texts] += len(reply.texts)
        pool["sheets"].append({
            "writer": n, "place": sheet.place, "label": first, "true": second, "error": reply.error,
            "n_mistakes": sheet.mistakes, "wrong_ids": [case.image for case in sheet.wrong],
            "right_ids": [case.image for case in sheet.right], "texts": [one.text for one in reply.texts]})
        self.save()

    def _book(self, k: int, n: int, reply: pair_writer.Reply) -> None:
        raise NotImplementedError

    @staticmethod
    def _drafts(one: Round) -> Iterator[tuple[str, int, Draft, str]]:
        """Every text of a round with its place, its number there, and what came of it."""
        for place, some in one.drafts.items():
            for n, draft in enumerate(some, 1):
                yield place, n, draft, ("ranked" if draft is not one.chosen.get(place) else
                                        "kept" if one.kept else "refused at validation")

    def end(self, status: str, reason: str | None = None, *, stopped: str | None = None) -> None:
        """``reason`` says why the growth ended early, ``stopped`` why the run did."""
        if (cycle := self.state["cycles"][-1])["status"] == "open":
            cycle.update(status="stopped", closed_at=exp.utcnow_iso())
        kept = sum(cycle["status"] == "accepted" for cycle in self.state["cycles"])
        self.save(status=status, finished_at=exp.utcnow_iso(), stop_reason=stopped, growth_stopped=reason,
                  phase=f"{status}: {kept} of {len(self.state['cycles']) - 1} steps kept")


# ---- a graph ---------------------------------------------------------------


_RULE = "\n## Decision rule\n\n"


def pair_id(pair: str) -> str:
    return "MD.boundary.{}_vs_{}".format(*_labels(pair))


def graph_files(labels: Iterable[str], learned: Mapping[str, Sequence[str]],
                hard: Mapping[str, Sequence[tuple[str, str]]]) -> dict[str, str]:
    """The files of a graph version.

    It has a node for every label, one for every pair with the labeled pictures that the judge finds hard (``hard``, the
    label and the file), and one for every line.
    """
    def rule(text: str) -> str:
        return f"{_RULE}{text}\n"

    files = {"MD.root.md": ROOT}
    for label in labels:
        files[f"MD.digit.{label}.md"] = _node(f"MD.digit.{label}", f"Digit {label}", "digit_class", "MD.root",
                                              [("subtype_of", "MD.root")])
    for pair in sorted({*hard, *learned}):
        key, title = pair_id(pair), " or ".join(_labels(pair))
        node = _node(key, title, "boundary", "MD.root", [
            ("boundary_with", f"MD.digit.{label}") for label in _labels(pair)])
        files[f"{key}.md"] = with_examples(node, hard.get(pair, ())) + rule(BY_EXAMPLE)
        for n, text in enumerate(learned.get(pair, ()), 1):
            line = _node(f"{key}.line_{n}", f"{title}, line {n}", "clarification", key, [("clarifies", key)])
            files[f"{key}.line_{n}.md"] = line + rule(text)
    return files


def _added(nodes: Iterable[str]) -> list[dict[str, str]]:
    return [{"path": f"{node}.md", "change": "added"} for node in nodes]


def _links(files: Mapping[str, str], version: str) -> list[dict[str, Any]]:
    """``edges.json``: the links that the files of the nodes name."""
    links = []
    for name, text in files.items():
        header = text.split("\n---\n", 1)[0]
        for line in header.splitlines():
            if line.startswith("  - {type: "):
                kind, _, target = line.removeprefix("  - {type: ").removesuffix("}").partition(", to: ")
                links.append({"source_node_id": name.removesuffix(".md"), "target_node_id": target, "edge_type": kind,
                              "confidence": None, "provenance": "draft_frontmatter", "version": version})
    return links


def graph_of(folder: Path) -> Graph:
    """The lines of a graph version, read from the files that :func:`graph_files` wrote."""
    found: dict[str, dict[int, str]] = {}
    for path in folder.glob("*.md"):
        if line := re.fullmatch(r"MD\.boundary\.(.+)_vs_(.+)\.line_(\d+)\.md", path.name):
            text = path.read_text(encoding="utf-8").partition(_RULE)[2].strip()
            found.setdefault(f"{line[1]}|{line[2]}", {})[int(line[3])] = text
    return Graph({pair: [text for _, text in sorted(lines.items())] for pair, lines in sorted(found.items())})


class GraphRecord(Record):
    texts = "n_rules"

    def __init__(self, root: Path, key: str, scores: Scores, *, area: str, manifest: Path,
                 hard: Mapping[str, Sequence[tuple[str, str]]], files: Mapping[str, str], run_number: int,
                 **about: Any) -> None:
        """``files`` holds the paths of the training images in doubt, as the manifest has them."""
        self.root, self.area, self.manifest, self.hard, self.files = root, area, manifest, hard, files
        super().__init__(exp.experiments_root(root) / key, scores, area=area, run_number=run_number, base_version=START,
                         base_generator=f"{area}.{START}", current_version=START, cold_start=True, passes=[],
                         gate_mode="metric_only", test_n=len(scores.truth), **about)

    def spend(self) -> dict[str, Any]:
        return graph_spend(self.folder, self.root / "data" / "runs", {**self.state, "cost_usd_total": None})

    def reading(self, run_id: str, stage: str, k: int) -> None:
        self.state["passes"].append({"run_id": run_id, "step": k, "stage": stage})
        self.save()

    def _book(self, k: int, n: int, reply: pair_writer.Reply) -> None:
        self.log("costs.jsonl", *({**build_cost_row(
            run_id=self.folder.name, batch_index=k, image_id=f"k{k}-drafter-{n}{at:02d}",
            model_id=row["model_id"], recorded_at=exp.utcnow_iso(), image_count=0,
            **{key: row.get(key) for key in TOKENS}),
            "reasoning_effort": row.get("reasoning_effort")} for at, row in enumerate(reply.usage)))

    def _keep(self, k: int, learned: Mapping[str, Sequence[str]]) -> dict[str, str]:
        version = f"v{self.state['run_number']}.{k}"
        folder = self.root / "policy-graph" / self.area / version
        folder.mkdir(parents=True)
        files = graph_files(self.scores.task.classes, learned, self.hard)
        for name, text in files.items():
            (folder / name).write_text(text, encoding="utf-8")
        (folder / "edges.json").write_text(
            json.dumps(_links(files, f"{self.area}.{START}"), indent=2) + "\n", encoding="utf-8")
        before, self.state["current_version"] = self.state["current_version"], version
        return {"new_version": version, "generator_before": f"{self.area}.{before}",
                "generator_after": f"{self.area}.{version}"}

    def _answers(self, name: str, said: Mapping[str, Said]) -> str:
        """The answers as they stand, in a folder like that of a labeling run, where the site opens them one by one.

        Nobody was asked for it, so it has no cost, and no manifest that would list it as a run.
        """
        run_id = f"{self.folder.name}-{name}"
        folder = self.root / "data" / "runs" / run_id
        folder.mkdir(parents=True)
        with (folder / "label_votes.jsonl").open("w", encoding="utf-8") as fh:
            fh.writelines(json.dumps({
                "run_id": run_id, "image_id": image, "model_id": self.scores.judge, "labeler_id": self.scores.judge,
                "label": one.answer, "confidence": one.sure, "justification": one.why}) + "\n"
                for image, one in said.items() if one.answer)
        run_scoring(run_id, self.root, manifest=self.manifest, task=self.scores.task, policy_graph_version=self.area)
        return run_id

    def simple_question(self) -> None:
        super().simple_question(test_run_id=self._answers("k0", self.scores.said()))

    def second_look(self, cases: Sequence[Case], rule: Mapping[str, Any]) -> None:
        """Step 1. Its nodes are the pairs with their hard cases. They have no words yet."""
        self.open(1, "the second look")
        self._close("accepted" if rule["pass"] else "skipped", cases, gate=_gate(rule), note=SECOND_LOOK,
                    candidate_run_id=self._answers("k1", self.scores.said(cases)),
                    edit_summary=_added(map(pair_id, sorted(self.hard))), **(self._keep(1, {}) if rule["pass"] else {}))

    def _shown(self, cases: Iterable[Case], node: str) -> list[dict[str, Any]]:
        """Training images that the writer of a node saw."""
        return [{"image_id": case.image, "repo_rel_path": self.files[case.image], "sme_truth": case.truth,
                 "written_for": node,
                 "votes": [{"model": self.scores.judge, "label": case.said, "confidence": case.sure}]}
                for case in cases]

    def round(self, one: Round, form: Graph) -> None:
        """A step after the second one, once the round is over."""
        k, learned, lines = one.k + 1, [], {
            place: f"{pair_id(place)}.line_{len(form.told(place)) + (not one.kept)}" for place in one.chosen}
        for place, n, draft, status in self._drafts(one):
            (first, second), checked = _labels(place), draft is one.chosen.get(place)
            title = f"{first} or {second}"
            self.state["pool"].append({
                "rule_id": f"k{k}-{first}{second}-{n}", "step": k, "writer": n, "label": first, "true": second,
                "title": title, "rule": draft.text, "summary": self.why.get((place, draft.text), ""),
                "favors": "several", "status": status, "tried": [{"step": k, "outcome": status}] * checked,
                "trial": {"step": k, "n_images": len(draft.after), "fixed": draft.fixed, "broke": draft.broken,
                          "net": draft.net}})
            if checked:
                learned.append({"accepted": one.kept, "change": "added", "kind": "node", "title": title,
                                "rule": draft.text, "node_id": lines[place], "between": [first, second]})
        wrote = [(sheet, lines[sheet.place]) for sheet in one.sheets if sheet.place in lines]
        self._close(
            "accepted" if one.kept else "skipped", one.checks, tried=one.tried, learned=learned,
            train_ids=[case.image for case in one.writing], n_misaligned=sum(not case.right for case in one.writing),
            train_run_id=self._answers(f"k{k}-training", said(one.writing)),
            anchors=[row for sheet, node in wrote for row in self._shown(sheet.wrong, node)],
            aligned_anchors=[row for sheet, node in wrote for row in self._shown(sheet.right, node)],
            **({"gate": _gate(one.rule), "edit_summary": _added(lines.values()),
                "candidate_run_id": self._answers(f"k{k}", self.scores.said(one.tried))} if one.rule else
               {"note": "No text helped on the training images."}),
            **(self._keep(k, form.learned) if one.kept else {}))


# ---- a tree ----------------------------------------------------------------


def _counts(cases: Iterable[Case]) -> dict[str, int]:
    return dict(sorted(Counter(case.truth for case in cases).items()))


def _flips(flips: Mapping[str, Any], images: Container[str]) -> dict[str, Any]:
    """What a round turned right and wrong, of these images alone."""
    ids = {way: [image for image in flips[f"{way}_ids"] if image in images] for way in ("good", "bad")}
    return {**{way: len(some) for way, some in ids.items()}, **{f"{way}_ids": some for way, some in ids.items()}}


def _size(tree: DecisionTree, form: Tree) -> dict[str, Any]:
    """The size of a tree. Whether an image is in doubt between two labels is no question that anybody is asked."""
    return {"version": tree.version, "fingerprint": tree.fingerprint(), "n_leaves": tree.n_leaves,
            "n_questions": 1 + len(form.learned),
            "max_depth": 1 + max((1 + len(place.rpartition(" ")[2]) for place in form.learned), default=0)}


def tree_of(tree: DecisionTree) -> Tree:
    """The learned questions of a tree version, by their places."""
    return Tree({node.provenance["place"]: (node.question, *(
        tree.node(child_id(node.node_id, answer)).label for answer in BRANCHES))
        for node in tree.question_nodes() if "place" in node.provenance})


class TreeRecord(Record):
    texts = "n_questions"

    def __init__(self, root: Path, key: str, scores: Scores, *, area: str, question: str,
                 images: Mapping[str, ImageRef], pairs: Mapping[str, str], **about: Any) -> None:
        """``images`` are the validation images and ``pairs`` the two labels of those in doubt."""
        self.area, self.question, self.images, self.pairs = area, question, images, pairs
        self.learned_in: dict[str, int] = {}    # The step that added the question of a place.
        self.checks: Sequence[Case] = ()        # The validation images in doubt as they stand.
        super().__init__(
            tree_experiments_root(root) / key, scores, area=area, schema="rush-tree-experiment/1", policy_kind="tree",
            gate_mode="metric", traces=[], ledger_total={}, n_accepted=0, **about)
        self.store = AnswerStore(self.folder / "answers.jsonl")
        self.state["config"] = {
            "area": area, "ask_scope": "path", "models": [scores.judge], **{
                key: self.state[key] for key in ("dry_run", "seed", "k_max", "drafter_model", "max_cost_usd",
                                                 "gate_mode", "gate_objective", "gate_basis", "gate_flip_alpha",
                                                 "gate_recall_tol", "gate_fpr_tol")}}
        self.state["splits"] = {"test_ids": sorted(scores.truth), "pool_split": "dev_golden", "validation_locked": True}

    def spend(self) -> dict[str, Any]:
        return tree_spend(self.folder, {**self.state, "cost_usd_total": None})

    def answered(self, call: RouterCall, stage: str, k: int) -> None:
        for member in call.members:
            self.store.put_call(member, phase=PHASES[stage], k=k)
        self.log("calls.jsonl", router_call_record(call, phase=PHASES[stage], k=k, stage=stage))

    def _book(self, k: int, n: int, reply: pair_writer.Reply) -> None:
        self.log("calls.jsonl", *({
            "role": "drafter", "phase": "drafter", "stage": "training", "k": k, "tag": f"k{k}-writer-{n}", "n_calls": 1,
            **{key: row.get(key) for key in ("model_id", "reasoning_effort", *TOKENS)},
            "cost_usd": compute_call_cost(row["model_id"], image_count=0, **{key: row.get(key) for key in TOKENS}),
            "error": None, "recorded_at": exp.utcnow_iso()} for row in reply.usage))

    def _put(self, image: str, question: str | None, answer: str, source: str, sure: float | None,
             reason: str | None = None) -> None:
        self.store.put(Answer(
            image_id=image, image_key=self.images[image].key, question_id=str(question), model_id=self.scores.judge,
            answer=answer, probability=sure, reason=reason, source=source, phase="root", cost_usd=0.0,
            recorded_at=exp.utcnow_iso()))

    def _root_answers(self, tree: DecisionTree, cases: Iterable[Case] = ()) -> None:
        for image, one in self.scores.said(cases).items():
            self._put(image, tree.node(ROOT_ID).question_id, one.answer or UNKNOWN, "judge_votes", one.sure,
                      one.why or None)

    def policy(self, form: Tree, version: str = "t0") -> DecisionTree:
        """The tree, whose root also says that there is a second look."""
        tree = form.policy(area=self.area, classes=self.scores.task.classes,
                           question=f"{self.question} {SECOND_LOOK}", version=version)
        for node in tree.question_nodes():
            if (place := node.provenance.get("place")) in self.learned_in:
                node.provenance["cycle"] = self.learned_in[place]
        return tree

    def _keep(self, tree: DecisionTree, form: Tree) -> None:
        """Write a version with the path of every validation image. All its answers are there, so nobody is asked."""
        judge, root = self.scores.judge, str(tree.node(ROOT_ID).question_id)
        in_doubt = {question_id(in_doubt_question(pair)): pair for pair in {at.split(" ")[0] for at in form.learned}}
        for image, ref in self.images.items():
            if (known := self.store.answers_for(ref.key, judge))[root] == UNKNOWN:
                continue
            while (node := tree.next_question(known)) and node.question_id in in_doubt:
                here = self.pairs.get(image) == in_doubt[node.question_id]
                self._put(image, node.question_id, YES if here else NO, "look-alike", float(here))
        rows = trace.build_traces(tree, self.store, self.images, self.images, [self.scores.judge], self.scores.truth,
                                  role="gate")
        name = f"traces/gate-{tree.version}.jsonl"
        trace.write_traces(self.folder / name, rows)
        self.state["traces"].append({"role": "gate", "version": tree.version, "file": name, "n": len(rows),
                                     "aggregate": trace.aggregate(rows, self.scores.task.classes)})
        tree.save(self.folder / "trees" / f"{tree.version}.json")
        tree.save(self.folder / "tree.final.json")
        self.state["current_tree"] = self.state["grown_tree"] = _size(tree, form)

    def simple_question(self) -> None:
        tree = DecisionTree.digit_root(area=self.area, classes=self.scores.task.classes, question=self.question)
        self._root_answers(tree)
        self._keep(tree, Tree())
        self.state["base_tree"] = self.state["current_tree"]
        super().simple_question()

    def second_look(self, cases: Sequence[Case], rule: Mapping[str, Any]) -> None:
        """Step 1. The tree still has one question. Its answers now include the second look."""
        self.open(1, "the second look")
        self.checks = cases
        if rule["pass"]:
            tree = self.policy(Tree(), "t1")
            self._root_answers(tree, cases)
            self._keep(tree, Tree())
        self._close("accepted" if rule["pass"] else "skipped", cases, gate=_gate(rule), splits=[],
                    note=SECOND_LOOK, tree_before="t0", tree_after=self.state["current_tree"]["version"])

    def round(self, one: Round, form: Tree) -> None:
        """A step after the second one, once the round is over."""
        k, before = one.k + 1, self.state["current_tree"]["version"]
        labels = {sheet.place: sheet.wrong[0].said for sheet in one.sheets}
        # Where each place is in the tree. One without a new question gets any, only to find it.
        placed = {**form.learned, **{place: (best.text, *best.gives) for place, best in one.chosen.items()}}
        placed.update({place: (place, label, label) for place, label in labels.items() if place not in placed})
        at = {node.provenance["place"]: node.node_id for node in self.policy(Tree(placed)).question_nodes()
              if "place" in node.provenance}
        for sheet in self.state["cycles"][-1].get("pool", {}).get("sheets", ()):
            sheet.update(leaf_id=at[sheet["place"]], question_ids=[question_id(text) for text in sheet["texts"]])
        here = {place: {case.image for case in self.checks if case.place == place} for place in one.chosen}
        if one.kept:
            self.learned_in.update(dict.fromkeys(one.chosen, k))
            self._keep(self.policy(form, f"t{int(before[1:]) + 1}"), form)
            self.checks, self.state["n_accepted"] = one.checks, len(form.learned)
        version, splits = self.state["current_tree"]["version"], []
        for place, _, draft, status in self._drafts(one):
            leaf, said, checked = at[place], labels[place], draft is one.chosen.get(place)
            asked = {"question": draft.text, "question_id": question_id(draft.text)}
            counts = {f"{answer}_class_counts": _counts(
                case for case in draft.after if case.place == f"{place}{answer[0]}") for answer in (YES, NO)}
            self.state["pool"].append({
                **asked, **counts, "step": k, "leaf_id": leaf, "label": said, "gain": draft.net, "net": draft.net,
                "true": next(label for label in _labels(place.split(" ")[0]) if label != said), "status": status,
                "rationale": self.why.get((place, draft.text), ""),
                "tried": [{"leaf_id": leaf, "step": k, "outcome": status}] * checked})
            if checked:
                gives = dict(zip(("yes_label", "no_label"), draft.gives))
                splits.append({
                    "leaf_id": leaf, "leaf_label": said, "depth": leaf.count("."), "n_samples": len(draft.after),
                    "class_counts": _counts(draft.after), "status": "accepted" if one.kept else "skipped",
                    # The images decided on all places together. The flips are those of this question.
                    "gate": {**_gate(one.rule), "flips": _flips(one.rule["comparison"]["flips"], here[place])},
                    "chosen": {**asked, **gives, "gain": draft.net},
                    "from_pool": {"question_id": asked["question_id"], "step": k, "written_for": leaf,
                                  "net": draft.net, "gain": draft.net},
                    "learned": [{"accepted": one.kept, "kind": "question", "leaf_id": leaf, **asked, **gives}],
                    "candidates": [], **({"new_version": version} if one.kept else {})})
        self._close("accepted" if one.kept else "skipped", one.checks, tried=one.tried, splits=splits,
                    tree_before=before, tree_after=version,
                    **({} if one.rule else {"note": "No question helped on the training images."}))

    def end(self, status: str, reason: str | None = None, *, stopped: str | None = None) -> None:
        kept = [cycle for cycle in self.state["cycles"] if cycle["status"] in ("baseline", "accepted")]
        system = [kept[at]["metrics"]["test"][exp.SYSTEM_SCORER] for at in (0, -1)]
        self.state["summary"] = {
            "policy_kind": "tree", "base_tree": self.state["base_tree"], "final_tree": self.state["current_tree"],
            "n_cycles": len(self.state["cycles"]) - 1, "n_split_attempts": len(self.state["pool"]),
            **{f"gate_{name}_{when}": row[name] for name in ("accuracy", "macro_f1")
               for when, row in zip(("start", "final"), system)}}
        super().end(status, reason, stopped=stopped)
