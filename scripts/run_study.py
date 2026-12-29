#!/usr/bin/env python3
"""Run one agreed study from ``scripts/studies.json``, step by step.

A study is a fixed list of runs that answer one question together. Each step
is an ordinary run with its own record. The study adds one record that ties
them together, ``data/studies/<id>/study.json``: which runs belong to it, what
each step cost by agent and model, and one results table in which every row is
a reader (a judge, the panel or a Decisions model) under one policy.

The kinds of step:

* ``judges``  judges answer the simple question on the training and validation images, as often as
              ``readings`` says
* ``graph``   a graph run. ``--k-max 0`` only scores the start
* ``tree``    a tree run. Like a graph with one image per request, it can ``start`` from the answers of
              an earlier step, so that nothing is asked and paid for twice
* ``direct``  the Decisions models answer the simple question
* ``final``   every reader answers the final images under each grown policy

All paid runs on this computer share one daily limit, and the study counts
toward it (``pipeline/experiment/daily_limit.py``). Each step may spend what is
left of the day when it starts. Studies of different areas can run at the same
time, so the runner adds up the day again every minute and stops its step when
the limit is reached. A step marked ``side_by_side`` runs at the same time as the
step before it. The first step that fails or stops ends the study, once the step
beside it is done, and finished steps keep their records.
``--resume`` goes on with a study that stopped or whose runner was killed:
finished steps stand, and the interrupted one starts again. Its first try stays
on the record with what it cost. A final reading takes over what its first try had
finished and reads only the rest.
A stop signal is passed on to the running steps, so Cancel works.
``--end-growth`` lets a study that was stopped while it grew go on without the rest of the growth:
what the graph and the tree have kept so far stands, and ``--resume`` starts the next step.

Every labeler labels every image: a step without ``models`` has the standard panel, and a paid
study in which a step leaves one of the three out does not start. The owner can decide otherwise.
Then the study says so under ``fewer_labelers``, and its record repeats it.

``learner`` is the model that a study is about. A final reading names it as its primary reader, so
only a study without one says it. If it is not one of the usual cheap models, the site lists the
study as a side test, unless it is part of an ``experiment``. In ``one method`` every model takes the
same frozen steps (docs/COORDINATION.md, "frozen-method"), and the site gives it a place of its own.

``max_usd`` is what the owner allows for the whole study, on top of the limit for the day. A step can have its own
``max_usd`` too, so that a graph and a tree may cost the same. A step that asks only models on our own cards costs
nothing, and no limit on money ends it.

``per_request`` is how many images a judge gets in one request, ten if a study does not say.
It holds for the simple question and for a graph, from the first reading to the final one.
With one image per request, ``order`` says how its parts follow each other, if not image,
question, rules (``kg_label.ORDER_VAR``). It holds for all readings of the study as well.
``at_once`` is how many requests each judge has open at a time. A model on a card of our own gets
one at a time without it, because its server may have no more room. ``max_tokens`` is how long an
answer of such a model may be, its thinking included.

A ``judges`` step with ``look_again`` asks a second time about the images whose first answer is in doubt between two
labels (``pipeline/experiment/look_again.py``). ``after`` names the step with the first answers, or several that have
them together, ``memory`` a plan whose labeled training images it compares them with, ``way`` says what goes along with
each, and ``words`` is what the way ``told`` says about each label. The training images learn from each other, one half
from the other. The validation images learn from all of them, and nothing learns from the validation images. In a
practice plan (``scripts/build_practice_plan.py``) both sets are training images, and each learns from the other.

A ``graph`` or ``tree`` step with ``grows_on`` grows for all pairs of labels at once, on top of such a second look
(``scripts/run_pair_growth.py``). ``grows_on`` names the step with that look. A ``final`` step with the same
``grows_on`` reads the final images with what has grown there, and with every second look alone
(``scripts/run_pair_final.py``).

A study with ``uploads`` sends its photos to Anthropic once (``scripts/upload_photos.py``).
Every step uploads the photos it needs first, so the final ones leave this computer last.
With ``example_uploads`` that holds for the example pictures of a graph alone.

A ``judges`` step with ``half_price`` has Claude answer in batches, all its readings at once
(``pipeline/providers/anthropic_batches.py``). That costs half and can take an hour, rarely a day.
A final step does the same for what it can with the option ``--half-price``.

    python scripts/run_study.py --study baseline --plans DIR            # offline rehearsal
    python scripts/run_study.py --study baseline --plans DIR --live --allow-spend
    python scripts/run_study.py --set-daily-limit 130 --only-today
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.code_version import code_commit  # noqa: E402
from pipeline.experiment import (  # noqa: E402
    daily_limit, final_reading, grown_graph, judge_pass, look_again, look_results,
)
from pipeline.experiment.spend import (  # noqa: E402
    Spend, direct_runs, direct_spend, judge_rows, rebuild_spend, spent_since,
)
from pipeline.experiment.split_plan import load_split_plan  # noqa: E402
from pipeline.manifest import load_records  # noqa: E402
from pipeline.providers import anthropic_files, kg_label, registry  # noqa: E402
from pipeline.scoring.tasks import task_for_area  # noqa: E402
from pipeline.tree.crank import mint_tree_experiment_id, tree_experiments_root  # noqa: E402
from pipeline.tree.question_pool import half_to_look_at  # noqa: E402
from pipeline.web import study as standard  # noqa: E402

SCHEMA = "rush.study/1"
STUDIES = Path(__file__).with_name("studies.json")
DECISIONS = ("decisions/gpt-6-luna", "decisions/gemini-decision-2")
# A step is not started with less than this left. It could not finish.
MIN_STEP_USD = 0.05
# How often the day's spending is added up while a step runs.
WATCH_S = 60.0
WATCH_TRIES = 10
SIMPLE = final_reading.SIMPLE
# Exit code of a direct reading that finished but left some images unanswered.
DIRECT_UNANSWERED = 6
# What a study repeats from its final reading. The rest is in the reading's own record.
FINAL_FIELDS = ("primary_reader", "best_start", "policies", "written", "verdicts", "cutoff",
                "against_best_start", "against_tuned_cutoff", "against_asked_twice",
                "against_control", "controls_against_simple",
                "against_surest_pictures", "against_random_pictures", "picture_sets",
                "in_doubt", "out_of_reach", "against_second_look", "against_overruled", "against_vote",
                "against_level_0", "level_0_against")
# These have one entry per reader. The study keeps the primary reader's here,
# and every other reader's comparisons under "other_comparisons".
PRIMARY_FIELDS = ("comparisons", "same_question_twice")


class StudyStopped(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, state: dict) -> None:
    """Whoever reads the record meanwhile sees the old one or the new one, never half of it."""
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    draft.replace(path)


def _has_runner(folder: Path) -> bool:
    """Whether the runner of a study is still there. A killed one leaves its process number behind."""
    try:
        os.kill(int((folder / "worker.pid").read_text(encoding="utf-8")), 0)
    except (OSError, ValueError):
        return False
    return True


def _note(record: dict, runs: list[dict], spend: dict) -> None:
    """Which runs a step made, and what they cost."""
    record.update(records=runs, cost_usd=spend["total_usd"], spend=spend)


def load_study(key: str, path: Path = STUDIES) -> dict:
    """The study with its settings. Growth steps have the same ones in every area.

    They stand under ``growth_options`` for all studies. A study that grows in another way has its own there,
    and then none of the usual ones hold.

    ``at_once`` is how many requests each of its judges, graph and tree steps keeps open. It
    follows from how long the provider takes for ten pictures of that area.
    """
    listed = _read(path)
    for study in listed["studies"]:
        if study["id"] == key:
            growth = study.get("growth_options", listed["growth_options"])
            for step in study["steps"]:
                if step["kind"] in ("graph", "tree") and "id" in step and "grows_on" not in step:
                    step["options"] = [*growth[step["kind"]], *step.get("options", [])]
                step.update({key: study[key] for key in ("at_once", "per_request") if key in study})
            return study
    raise KeyError(key)


def earlier_run(source: str) -> Path | None:
    """The record of a policy that grew in an earlier study. None if a step of this one is meant."""
    for prefix, folder in (("exp-", exp.experiments_root), ("texp-", tree_experiments_root)):
        if source.startswith(prefix):
            return folder(ROOT) / source / "experiment.json"
    return None


def earlier_step(name: str, *, live: bool) -> dict | None:
    """The record of a step that an earlier study has finished, by ``study/step`` as in ``studies.json``.

    The newest study with that step completed counts. None if a step of this study is meant.
    """
    key, _, wanted = name.rpartition("/")
    if not key:
        return None
    at, listed = next((i, s) for i, s in enumerate(load_study(key)["steps"]) if s.get("id") == wanted)
    for path in sorted((ROOT / "data" / "studies").glob("study-*/study.json"), reverse=True):
        state = _read(path)
        if state["study"] == key and state["live"] == live and len(state["steps"]) > at:
            step = state["steps"][at]
            if step["status"] == "completed" and all(step[k] == listed[k] for k in STEP_IDENTITY):
                return {**step, "study_id": state["study_id"]}
    raise ValueError(f"no study here has completed {name}")


def plan_files(folder: Path, step: dict) -> tuple[Path, Path]:
    """The step's plan and the manifest it names, both private and side by side."""
    plan = folder / step["plan"]
    doc = load_split_plan(plan)
    manifest = folder / str(doc["manifest"])
    if doc["area"] != step["area"] or not doc.get("development_only") or not manifest.is_file():
        raise ValueError(f"{plan.name} is not a development plan for {step['area']}")
    return plan, manifest


# ---- one command per kind of step ------------------------------------------


def _script(name: str) -> list[str]:
    return [sys.executable, "-u", str(Path(__file__).with_name(name))]


def learner(study: dict) -> str | None:
    """The model that learns in a growth study. Its final reading names it, or the study itself (``learner``)."""
    options = study["steps"][-1].get("options", [])
    return dict(zip(options, options[1:])).get("--primary", study.get("learner"))


def _names(steps: str | list[str]) -> list[str]:
    """One step's id, or several."""
    return [steps] if isinstance(steps, str) else steps


def _readers(step: dict) -> list[str]:
    return step.get("models") or list(standard.PANEL)


def _free(step: dict) -> bool:
    """Whether a step asks only models on our own cards."""
    return (step["kind"] == "judges" or step["kind"] == "final" and "grows_on" in step) and all(
        map(registry.on_our_own_card, _readers(step)))


def left_out(study: dict) -> list[str]:
    """The labelers of the standard panel that some step of the study does not ask."""
    asked = []
    for step in study["steps"]:
        options = step.get("options", [])
        named = dict(zip(options, options[1:])).get("--judges")
        if step["kind"] == "final" and named is not None:
            asked.append(named.split(","))
        elif step["kind"] not in ("final", "direct") or "grows_on" in step:
            asked.append(_readers(step))    # Every other final reading asks the whole panel.
    return [judge for judge in standard.PANEL if any(judge not in readers for readers in asked)]


def _at_once(step: dict) -> int:
    return step.get("at_once") or judge_pass.at_once(_readers(step))


def _per_request(step: dict) -> int:
    return step.get("per_request", judge_pass.PER_REQUEST)


def _paid(live: bool) -> list[str]:
    return ["--live", "--allow-spend"] if live else []


def _worker(name: str, step: dict, plan: Path, manifest: Path) -> list[str]:
    return [*_script(name), "--area", step["area"], "--split-plan", str(plan),
            "--manifest", str(manifest)]


def graph_command(step: dict, plan: Path, manifest: Path, *, key: str, budget: float, live: bool,
                  archives: list[Path], start: list[list[Path]] = ()) -> list[str]:
    """The site's standard graph settings. The step's own options come last and win."""
    argv = [*_worker("run_experiment.py", step, plan, manifest),
            "--models", ",".join(_readers(step)), "--seed", "42", "--policy-version", "v0.0",
            "--experiment-id", key, "--concurrency", str(_at_once(step)),
            "--max-cost-usd", f"{budget:.4f}"]
    options = {**standard.worker_options(20), "batch_size": _per_request(step)}
    if options["batch_size"] == 1:
        del options["gate_reask_original_groups"]    # An image that is read alone has no group to go back to.
    for name, value in options.items():
        argv.append("--" + name.replace("_", "-"))
        if value is not True:
            argv.append(str(value))
    for folder in archives:
        argv += ["--count-runs-in", str(folder)]
    for paths in start:
        argv += ["--start-answers", *map(str, paths)]
    return argv + step.get("options", []) + _paid(live)


def tree_command(step: dict, plan: Path, manifest: Path, *, key: str, budget: float, live: bool,
                 evidence: list[Path], start: list[Path], again: list[list[Path]] = (),
                 policy: str | None = None, second: list[Path] = ()) -> list[str]:
    argv = [*_worker("run_tree_experiment.py", step, plan, manifest),
            "--models", ",".join(_readers(step)), "--seed", "42", "--experiment-id", key,
            "--concurrency", str(_at_once(step)), "--per-request", str(_per_request(step)),
            "--max-cost-usd", f"{budget:.4f}"]
    for flag, paths in (("--judge-evidence", evidence), ("--root-answers", start),
                        ("--second-reader-votes", second)):
        for path in paths:
            argv += [flag, str(path)]
    for paths in again:
        argv += ["--root-answers-again", *map(str, paths)]
    if policy:
        argv += ["--start-policy", policy]
    return argv + step.get("options", []) + _paid(live)


def pairs_command(step: dict, plan: Path, manifest: Path, *, key: str, budget: float, live: bool, archives: list[Path],
                  folder: Path, look: dict, again: list[Path]) -> list[str]:
    """Growth for all pairs at once. ``folder`` belongs to the study with the second look, ``look`` is what that step
    has on record, and ``again`` are its runs."""
    argv = [*_worker("run_pair_growth.py", step, plan, manifest), "--form", step["kind"],
            "--models", ",".join(_readers(step)), "--experiment-id", key, "--concurrency", str(_at_once(step)),
            "--max-cost-usd", f"{budget:.4f}",
            "--look-alikes", str(folder / "look-alikes.jsonl"), "--parts", str(folder / look["parts"]),
            "--first-answers", *(str(ROOT / "data" / "runs" / run) for run in look["first_answers"]),
            "--looked-again", *map(str, again)]
    for other in archives:
        argv += ["--count-runs-in", str(other)]
    return argv + step.get("options", []) + _paid(live)


def pair_final_command(step: dict, plan: Path, manifest: Path, *, key: str, policies: dict[str, str], budget: float,
                       live: bool, folder: Path, look: dict, again: list[Path], memory: Path) -> list[str]:
    """The final images with what has grown for all pairs. ``folder``, ``look`` and ``again`` are as in
    :func:`pairs_command`."""
    argv = [*_worker("run_pair_final.py", step, plan, manifest), "--models", ",".join(_readers(step)),
            "--reading-id", key, "--concurrency", str(_at_once(step)), "--max-cost-usd", f"{budget:.4f}",
            "--look-alikes", str(folder / "look-alikes.jsonl"), "--looked-again", *map(str, again),
            "--memory", str(memory), "--grew-on", look["way"]]
    for name, run in policies.items():
        argv += ["--policy", f"{name}={run}"]
    return argv + step.get("options", []) + _paid(live)


def direct_command(step: dict, plan: Path, manifest: Path, *, budget: float, live: bool,
                   out_dir: Path) -> list[str]:
    argv = [*_worker("run_zero_shot_baseline.py", step, plan, manifest),
            "--apis", ",".join(DECISIONS), "--sets", "validation", "--out-dir", str(out_dir)]
    return argv + ([*_paid(live), "--max-cost-usd", f"{budget:.4f}"] if live else ["--dry-run"])


def final_command(step: dict, plan: Path, manifest: Path, *, key: str, policies: dict[str, str],
                  tune: list[Path], budget: float, live: bool, stopped: str | None = None,
                  answers_from: str | None = None) -> list[str]:
    argv = [*_worker("run_final_reading.py", step, plan, manifest), "--reading-id", key,
            "--per-request", str(_per_request(step))]
    if stopped:
        argv += ["--go-on-from", stopped]
    if answers_from:
        argv += ["--answers-from", answers_from]
    for name, run in policies.items():
        argv += ["--policy", f"{name}={run}"]
    for path in tune:
        argv += ["--tune-votes", str(path)]
    argv += step.get("options", [])
    return argv + ([*_paid(live), "--max-cost-usd", f"{budget:.4f}"] if live else [])


# ---- results ---------------------------------------------------------------


def _row(area: str, reader: str, rates: dict, *, truth: dict[str, str], n: int, right: int,
         unanswered: int, reading: int = 1, changed: int | None = None) -> dict:
    """An image without an answer is never right. In a graph run, a judge's rates leave it out.

    ``truth`` holds the labels of the images, for the 95% range of each rate.
    """
    return {"area": area, "policy": SIMPLE, "reader": reader, "reading": reading, "readings": 1,
            "n": n, "right": right, "recall": rates["recall"], "fpr": rates["fpr"],
            **final_reading.rate_ranges(rates, truth, task_for_area(area)),
            "changed": changed, "unanswered": unanswered, "images": "validation"}


def _right(metrics: dict) -> int:
    return round((metrics["accuracy"] or 0) * metrics["n"])


def graph_rows(state: dict, truth: dict[str, str]) -> list[dict]:
    """Every judge and the panel, for each reading of the starting question."""
    start, task, rows = state["cycles"][0], task_for_area(state["area"]), []
    n = start["validation_panel"]["n"]
    readings = [{"reading": 1, "metrics": start["metrics"]["test"],
                 "validation_panel": start["validation_panel"], "changed": {}},
                *(start.get("start_readings") or {}).get("readings", [])]
    for item in readings:
        for scorer, metrics in item["metrics"].items():
            panel = scorer == exp.SYSTEM_SCORER
            rates = item["validation_panel"] if panel else exp.gate_rates(metrics, task)
            right = item["validation_panel"]["correct"] if panel else _right(metrics)
            rows.append(_row(state["area"], "panel" if panel else scorer, rates, truth=truth, n=n,
                             right=right, unanswered=rates["undecided"] if panel else n - metrics["n"],
                             reading=item["reading"], changed=item["changed"].get(scorer)))
    return rows


def direct_rows(runs: list[dict], truth: dict[str, str]) -> list[dict]:
    """An image a model would not answer counts as wrong."""
    return [_row(run["area"], run["api"], block, truth=truth, n=block["n"], right=block["right"],
                 unanswered=block["unanswered"])
            for run in runs if (block := run["scores"].get("validation", {}).get("plain_rule"))]


def look_rows(step: dict, looks: look_results.Looks, ways: Iterable[str]) -> list[dict]:
    """These ways on all images of each role. An image that is not in doubt keeps its first answer."""
    rows = []
    for role, policy, said, truth in look_results.readings(looks, ways):
        found = final_reading.score(said, truth, task_for_area(step["area"]))
        rows.append({**_row(step["area"], _readers(step)[0], found, truth=truth, n=found["n"], right=found["right"],
                            unanswered=found["missing"]), "policy": policy, "images": role})
    return rows


# A row of the final reading keeps these as they are. ``readings`` says how many
# readings the numbers are the average of.
FINAL_ROW = ("reader", "n", "right", "recall", "fpr", "recall_range", "fpr_range", "readings",
             "same_every_time")


def final_rows(record: dict) -> list[dict]:
    """The second reading of the simple question is shown as such, not as a policy of its own."""
    rows = []
    for row in record["results"]:
        again = row["policy"] == final_reading.SIMPLE_AGAIN
        rows.append({"area": record["area"], "policy": SIMPLE if again else row["policy"],
                     "reading": 2 if again else 1, **{key: row[key] for key in FINAL_ROW},
                     "changed": (record["changed_on_second_reading"].get(row["reader"])
                                 if again else None),
                     "unanswered": row["missing"], "images": "final"})
    return rows


def _shape(state: dict) -> dict:
    """The size of a grown tree. The simple question is its first level.

    ``grown`` is the largest tree the run built. It includes the questions that
    the validation check refused in the end or never got to.
    """
    if "current_tree" not in state:
        return {}
    tree, largest = state["current_tree"], state.get("grown_tree") or state["current_tree"]
    asked = state["base_tree"]["n_questions"]
    return {"kept": tree["n_questions"] - asked, "depth": tree["max_depth"],
            "leaves": tree["n_leaves"], "stopped": state.get("growth_stopped"),
            "grown": {"kept": largest["n_questions"] - asked, "depth": largest["max_depth"]}}


def growth_block(state: dict, truth: dict[str, str]) -> dict:
    """What a run kept, and how its first and last policy did on the validation images.

    The gate chose the last policy on these images, so its score flatters it.
    """
    task = task_for_area(state["area"])
    kept = [c for c in state["cycles"] if c["status"] == "accepted"]

    def readers(cycle: dict) -> dict:
        rows, out = cycle["metrics"]["test"], {}
        for name, metrics in rows.items():
            block = {"n": metrics["n"], "right": _right(metrics), **exp.gate_rates(metrics, task)}
            if name == exp.SYSTEM_SCORER:
                if len(rows) == 2:
                    continue        # One reader is its own panel.
                if panel := cycle.get("validation_panel"):
                    block = {**panel, "right": panel["correct"]}
            out["panel" if name == exp.SYSTEM_SCORER else name] = {
                **{key: block[key] for key in ("n", "right", "recall", "fpr")},
                **final_reading.rate_ranges(block, truth, task)}
        return out

    return {"steps": len(state["cycles"]) - 1, "kept": len(kept), **_shape(state),
            "before": readers(state["cycles"][0]),
            "after": readers((kept or state["cycles"])[-1 if kept else 0])}


def _reader_of(folder: Path) -> str:
    """The model a call log belongs to."""
    with (folder / "calls.jsonl").open(encoding="utf-8") as calls:
        return json.loads(next(calls))["api"]


# ---- the study -------------------------------------------------------------


# What says that a stored step is the step the study still lists.
STEP_IDENTITY = ("title", "kind", "area", "plan")
# Where a step names another one whose answers it uses. ``study/step`` is a step of an earlier study.
USES_ANSWERS = ("start", "second_reader", "tune", "answers_from", "grows_on")


def side_by_side(jobs: list[Callable[[], object]]) -> list:
    """Run these at the same time. All of them end before the first error goes on."""
    if len(jobs) == 1:
        return [jobs[0]()]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        ran = [pool.submit(job) for job in jobs]
    return [one.result() for one in ran]


class Runner:
    def __init__(self, study: dict, *, plans: Path, live: bool, archives: list[Path] = (),
                 resume: str | None = None) -> None:
        self.study, self.plans, self.live, self.archives = study, plans, live, list(archives)
        self.children: set[subprocess.Popen] = set()
        self.lock = threading.RLock()
        self.stopping = self.at_limit = self.paying = False
        study_id = (resume
                    or f"study-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{secrets.token_hex(3)}")
        self.folder = ROOT / "data" / "studies" / study_id
        self.state = self._reopen() if resume else {
            "schema": SCHEMA, "study_id": study_id, "study": study["id"], "title": study["title"],
            "asks": study["asks"], "learner": learner(study), "live": live, "status": "running",
            "stop_reason": None,
            "started_at": _now(), "finished_at": None, "git_commit": code_commit(),
            **({"claude_photos": anthropic_files.BY_FILE_ID} if study.get("uploads") else {}),
            **({"claude_examples": anthropic_files.EXAMPLES_BY_FILE_ID} if study.get("example_uploads") else {}),
            **({"one_image_order": study["order"]} if "order" in study else {}),
            **{key: study[key] for key in ("fewer_labelers", "max_usd", "max_tokens") if key in study},
            "cap_usd": self._limit(), "cost_usd_total": 0.0, "results": [],
            "steps": [{**{key: s[key] for key in (*STEP_IDENTITY, "group", "side_by_side", "policy") if key in s},
                       "status": "waiting", "cost_usd": 0.0, "records": [], "spend": None}
                      for s in study["steps"]],
        }

    def _reopen(self) -> dict:
        """The record of a stopped study, ready to go on at the step that stopped.

        A runner that was killed could not close its record. Then the step it was
        in counts as the one that stopped.
        """
        state = _read(self.folder / "study.json")
        listed = [[s[k] for k in STEP_IDENTITY] for s in self.study["steps"]]
        killed = state["status"] == "running" and not _has_runner(self.folder)
        if (state["study"] != self.study["id"] or state["live"] != self.live
                or not (killed or state["status"] == "stopped")
                or [[s[k] for k in STEP_IDENTITY] for s in state["steps"]] != listed):
            raise ValueError(f"{state['study_id']} is not a stopped record of this study")
        if state.get("max_tokens") != self.study.get("max_tokens"):
            raise ValueError("the limit on the length of an answer (max_tokens) has changed since this study began")
        for index, step in enumerate(state["steps"]):
            if step["status"] not in ("stopped", "running"):
                continue
            if killed:
                self._count_killed(self.study["steps"][index], step)
            first = {k: step.pop(k) for k in ("started_at", "finished_at", "run_id") if k in step}
            step.setdefault("earlier_tries", []).append(
                {**first, "stop_reason": "worker_ended" if killed else state["stop_reason"],
                 **{k: step[k] for k in ("records", "cost_usd", "spend")}})
            step.update(status="waiting", records=[], cost_usd=0.0, spend=None)
            for result in ("growth", "final"):
                step.pop(result, None)
            state["results"] = [r for r in state["results"] if r.get("step") != index]
        state.setdefault("resumed", []).append({"at": _now(), "git_commit": code_commit()})
        state.update(status="running", stop_reason=None, finished_at=None,
                     cap_usd=self._limit())
        return state

    def _count_killed(self, step: dict, record: dict) -> None:
        """What a step had cost when its runner was killed. The logs of its runs know."""
        kind, data = step["kind"], ROOT / "data"
        if kind == "judges":
            spend = Spend()
            for run in record["records"]:
                for row in judge_rows(data / "runs" / run["id"]):
                    spend.add(step=0, stage="training", role="judge", **row)
            _note(record, record["records"], spend.block())
        elif kind == "direct":
            began = "zs-" + re.sub("[-:Z]", "", record["started_at"])
            self._note_direct(step, record, before={
                p.name for p in (data / "zero-shot").glob("zs-*") if p.name < began})
        elif key := record.get("run_id"):
            if state := self._ended(kind, key, "worker_ended"):
                _note(record, [{"kind": kind, "id": key}], state["spend"])

    def write(self) -> None:
        """Save the record. An earlier try of a step cost money too, so it counts."""
        with self.lock:
            total, tries = Spend(), []
            for step in self.state["steps"]:
                tries += [*step.get("earlier_tries", []), step]
            for one in tries:
                total.merge(one["spend"])
            self.state["cost_usd_total"] = round(sum(one["cost_usd"] for one in tries), 6)
            self.state["spend"] = total.block(self.state["cost_usd_total"])
            self.folder.mkdir(parents=True, exist_ok=True)
            _write(self.folder / "study.json", self.state)

    def _add_results(self, step: dict, rows: list[dict]) -> None:
        index = self.study["steps"].index(step)
        with self.lock:
            self.state["results"] += [
                {**row, "step": index, **{key: step[key] for key in ("group",) if key in step}} for row in rows]

    def _limit(self) -> float:
        return daily_limit.read(ROOT / "data")

    def _left(self) -> float:
        """What the next step may spend: the rest of the day, and of what this study may cost."""
        return min(self._limit() - self._spent_today(),
                   self.study.get("max_usd", float("inf")) - self.state["cost_usd_total"])

    def _spent_today(self) -> float:
        """Every paid call of the day, from any run. The day starts at this computer's midnight."""
        midnight = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
        return spent_since(ROOT / "data", midnight).split_usd

    def _watch(self, ended: threading.Event) -> None:
        """Stop a running step that costs money once the day's limit is reached, whichever run spent it.

        A log can be unreadable for a moment while another run writes it. If the day
        cannot be added up ``WATCH_TRIES`` times in a row, the step stops as well.
        """
        failed = 0
        while not ended.wait(WATCH_S):
            try:
                self.at_limit = self.at_limit or self.paying and self._spent_today() >= self._limit()
                failed = 0
            except Exception as exc:  # noqa: BLE001 - a thread that dies here would lift the limit
                failed += 1
                print(f"[study] the day's spending could not be read: {type(exc).__name__}: {exc}", flush=True)
            if self.at_limit or failed >= WATCH_TRIES:
                self._end_children()

    def stop(self, *_: object) -> None:
        self.stopping = True
        self._end_children()

    def _end_children(self) -> None:
        for child in list(self.children):
            if child.poll() is None:
                child.terminate()

    def _early(self) -> str:
        """Why a step ended early."""
        return "canceled" if self.stopping else "cost_cap" if self.at_limit else "step_failed"

    def _call(self, argv: list[str]) -> int:
        """Run one child. Its output goes on to this log as it arrives."""
        if self.stopping or self.at_limit:
            raise StudyStopped(self._early())
        child = subprocess.Popen(argv, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1, env={**os.environ, **self._photos(), **self._examples(),
                                                            **self._order(), **self._own_card()})
        self.children.add(child)
        if self.stopping or self.at_limit:
            self._end_children()
        for line in child.stdout:
            print(line, end="", flush=True)
        try:
            return child.wait()
        finally:
            self.children.discard(child)

    def _photos(self) -> dict[str, str]:
        """How the workers send photos to Anthropic: by file id, if this study uploads them."""
        index = ROOT / "data" / "uploads" / "anthropic.json"
        return {anthropic_files.FILES_VAR: str(index)} if self.study.get("uploads") else {}

    def _examples(self) -> dict[str, str]:
        """The same for the example pictures of a graph, which its own runs upload (``example_uploads``)."""
        index = ROOT / "data" / "uploads" / "anthropic-examples.json"
        return {anthropic_files.EXAMPLES_VAR: str(index)} if self.study.get("example_uploads") else {}

    def _order(self) -> dict[str, str]:
        """How requests with one image are laid out. A study that does not say has the usual order."""
        return {kg_label.ORDER_VAR: self.study.get("order", "")}

    def _own_card(self) -> dict[str, str]:
        """What a model on a card of our own is told: ``at_once`` and ``max_tokens``, if the study has them."""
        told = {"at_once": registry.LOCAL_AT_ONCE_VAR, "max_tokens": registry.LOCAL_MAX_TOKENS_VAR}
        return {var: str(self.study[key]) for key, var in told.items() if key in self.study}

    def _upload(self, step: dict) -> None:
        """The photos of this step, without those that are there already."""
        for index in self._photos().values() if self.live else ():
            plan, manifest = self._files(step)
            if self._call([*_script("upload_photos.py"), "--split-plan", str(plan), "--manifest",
                           str(manifest), "--index", index, "--live"]):
                raise StudyStopped(self._early())

    def _files(self, step: dict) -> tuple[Path, Path]:
        return plan_files(self.plans, step)

    def _truth(self, step: dict) -> dict[str, str]:
        """The labels of the images that decide in this step."""
        plan, manifest = self._files(step)
        return exp.load_truth_labels(manifest, task=task_for_area(step["area"]),
                                     restrict_ids=load_split_plan(plan)["gate_ids"])

    def check(self) -> None:
        """Every plan, manifest and image is in place before the first paid call.

        The manifest hash goes on the record. Together with the plan it says
        exactly which images were read.
        """
        for step, record in zip(self.study["steps"], self.state["steps"]):
            plan, manifest = self._files(step)
            doc = load_split_plan(plan)
            wanted = set(doc["fit_ids"]) | set(doc["gate_ids"])
            rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
            missing = [r["sample_id"] for r in rows if r["sample_id"] in wanted
                       and not (ROOT / r["repo_rel_path"]).is_file()]
            if missing:
                raise ValueError(f"{len(missing)} image(s) of {plan.name} are missing")
            images = {"split_fingerprint": doc["fingerprint"],
                      "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
            if record["status"] == "completed" and any(record[k] != v for k, v in images.items()):
                raise ValueError(f"{plan.name} has changed since this study began")
            record.update(images)
            for use in USES_ANSWERS:
                if earlier := earlier_step(step.get(use, ""), live=self.live):
                    # A final reading checks for itself that the images are the same.
                    if step["kind"] != "final" and any(earlier[k] != v for k, v in images.items()):
                        raise ValueError(f"{step[use]} answered about other images than {plan.name}")
                    record.setdefault("answers_of", {})[use] = f"{earlier['study_id']}: {earlier['title']}"
            if "policy" in step:
                grown_graph.load_start(ROOT, step["policy"], step["area"])
            if name := step.get("grows_on"):
                look, same = self._listed(name), ("area", "models", *["plan"] * (step["kind"] != "final"))
                if "look_again" not in look or any(step[k] != look[k] for k in same):
                    raise ValueError(f"{step['title']}: grows_on needs a second look of its judge at its images")
                if look["look_again"].get("words"):
                    raise ValueError(f"{step['title']}: it starts without words, and {name} has some, written by hand")
            if look := step.get("look_again"):
                for name in _names(look["after"]):
                    self._record_of(name)
                load_split_plan(self.plans / look["memory"])
                if any(one["look_again"][k] != look[k] for one in self.study["steps"] if "look_again" in one
                       for k in ("after", "memory")):
                    raise ValueError("every second look of a study has the same first answers and labeled images")
                if look["way"] not in look_again.WAYS or _per_request(step) != 1:
                    raise ValueError(f"{step['title']}: it needs one of the ways {', '.join(look_again.WAYS)} "
                                     "and one image per request")
                labels = task_for_area(step["area"]).classes if look["way"] == "told" else ()
                if {*look.get("words", ())} != {*labels}:
                    raise ValueError(f"{step['title']}: the way told, and no other, needs words for every label")
            if step.get("half_price") and any(not judge.startswith("anthropic/") for judge in _readers(step)):
                raise ValueError(f"{step['title']}: only Claude answers in batches")
            for source in step.get("policies", {}).values():
                if (path := earlier_run(source)) and not path.is_file():
                    raise ValueError(f"{source} is not here")
                if source.startswith("exp-") and "grows_on" not in step:
                    grown_graph.load(ROOT, source, step["area"])

    # ---- one method per kind of step ---------------------------------------

    def _listed(self, name: str) -> dict:
        """The step with this id as ``studies.json`` has it, or a step of an earlier study."""
        key, _, wanted = name.rpartition("/")
        return next(s for s in (load_study(key) if key else self.study)["steps"] if s.get("id") == wanted)

    def _record_of(self, name: str) -> dict:
        """The finished step another step builds on, by its id in ``studies.json``. See :func:`earlier_step`."""
        if earlier := earlier_step(name, live=self.live):
            return earlier
        at = next(i for i, s in enumerate(self.study["steps"]) if s.get("id") == name)
        return self.state["steps"][at]

    def _first_answers(self, name: str, images: str | None = None) -> list[list[Path]]:
        """What a judges' step recorded, by reading. ``images`` picks one set."""
        readings: dict[int, list[str]] = {}
        for record in self._record_of(name)["records"]:
            if images in (None, record["images"]):
                readings.setdefault(record["reading"], []).append(record["id"])
        return [judge_pass.vote_files(ROOT, runs) for _, runs in sorted(readings.items())]

    def _ended(self, kind: str, key: str, reason: str) -> dict | None:
        """The record of a graph, tree or final reading that has ended.

        A run that was killed could not close its record. That is done here, from its logs.
        """
        path = {"graph": exp.experiments_root(ROOT) / key / "experiment.json",
                "tree": tree_experiments_root(ROOT) / key / "experiment.json",
                "final": ROOT / "data" / "final-readings" / key / "final.json"}[kind]
        if not path.is_file():
            return None
        state = _read(path)
        if state["status"] == "running":
            if kind != "final":
                state["spend"] = rebuild_spend(path.parent, ROOT / "data" / "runs")
            state.update(status="stopped", stop_reason=reason, finished_at=_now(),
                         cost_usd_total=state["spend"]["total_usd"])
            _write(path, state)
        return state

    def _grown(self, step: dict, record: dict, key: str) -> dict | None:
        """The record of the graph or tree this step has grown, noted on the study's."""
        state = self._ended(step["kind"], key, self._early())
        if state is not None:
            _note(record, [{"kind": step["kind"], "id": key}], state["spend"])
            if state["cycles"] and "id" in step:
                record["growth"] = growth_block(state, self._truth(step))
            self._note_limit(state)
        return state

    def _note_limit(self, state: dict) -> None:
        """Whether this step stopped because it had spent all it may. A tree says so in its status."""
        self.at_limit = (self.at_limit or state.get("stop_reason") == "cost_cap"
                         or state.get("status") == "stopped_budget")

    def _judges(self, step: dict, budget: float, record: dict) -> int:
        """Judges answer the simple question on the training and the validation images.

        If the step names a ``policy``, a graph that grew in an earlier study, they answer with its rules.
        The two sets never share a run: the drafter may learn from one only. A second and third
        reading tell a change that repeats from chance. They wait for the first one, which fills
        the provider's cache. With ``half_price`` all of them are sent at once.
        """
        plan, manifest = self._files(step)
        doc, models, spend = load_split_plan(plan), _readers(step), Spend()
        images = {"training": sorted(doc["fit_ids"]), "validation": sorted(doc["gate_ids"])}
        parts = None
        if "look_again" in step:
            parts, images = self._look_again(step, images, doc, manifest, record)
        version = grown_graph.load_start(ROOT, step["policy"], step["area"]).version if "policy" in step else "v0.0"
        readings, in_batches = step.get("readings", 1), bool(step.get("half_price"))
        if in_batches and self.live and judge_pass.half_price_usd(
                models, readings * sum(map(len, images.values()))) > budget:
            raise StudyStopped("cost_cap")

        def read(reading: int, name: str, at_once: int) -> bool:
            got = judge_pass.JudgePass()

            def call(argv: list[str]) -> int:
                # On the record before it starts, in case this runner is killed.
                with self.lock:
                    record["records"].append({"kind": "judges", "id": got.run_ids[-1], "reading": reading,
                                              "images": name})
                    self.write()
                return self._call([sys.executable, "-u", *argv])

            try:
                judge_pass.ask(call, ROOT, area=step["area"], task=task_for_area(step["area"]),
                               models=models, ids=images[name], manifest=manifest, version=version,
                               concurrency=at_once, per_request=_per_request(step),
                               stage=name, into=got, parts=parts,
                               paid=[*_paid(self.live), *[judge_pass.HALF_PRICE] * (in_batches and self.live)],
                               stopped=lambda: self.stopping or self.at_limit)
            finally:
                with self.lock:
                    spend.merge(got.spend.block())
                    _note(record, record["records"], spend.block())
            return judge_pass.too_many(got.missing, images[name])

        for numbers in ([range(1, readings + 1)] if in_batches else [[1], range(2, readings + 1)]):
            passes = [(n, name) for n in numbers for name in images]
            share = max(1, 2 * _at_once(step) // max(1, len(passes)))
            if passes and any(side_by_side([partial(read, *one, share) for one in passes])):
                return 1
        if parts:
            self._note_looks(step)
        return 0

    def _note_looks(self, step: dict) -> None:
        """What the second looks have changed so far: rows of results for the site, and all counts in ``looks``.

        What needs no second look stands beside the first one of them.
        """
        looks, ways = look_results.read(self.state, ROOT / "data", self.plans), [step["look_again"]["way"]]
        if step == next(one for one in self.study["steps"] if "look_again" in one):
            ways = [look_results.FIRST, look_results.LOOKUP, look_results.VOTE, *ways]
        with self.lock:
            self.state["looks"] = look_results.in_short(look_results.compare(looks))
        self._add_results(step, look_rows(step, looks, ways))

    def _look_again(self, step: dict, images: dict[str, list[str]], plan: dict, manifest: Path, record: dict
                    ) -> tuple[Path, dict[str, list[str]]]:
        """A file with what goes along with each image in doubt, and these images in each set.

        They follow from the first answers alone, so a step that goes on after a stop shows the same ones.
        """
        look, (training, validation) = step["look_again"], images.values()
        runs = [path.parent for name in _names(look["after"]) for path in self._first_answers(name)[0]]
        said, wanted = look_again.answers(runs, task_for_area(step["area"]).classes), [*training, *validation]
        first = {image: said[image] for image in wanted if image in said}
        if (lost := len(wanted) - len(first)) > exp.allowed_unanswered(len(wanted)):
            raise ValueError(f"{step['title']}: {lost} of {len(wanted)} images have no first answer")
        records = {r.sample_id: r for r in load_records(manifest)}
        memory = load_split_plan(self.plans / look["memory"])["fit_ids"]
        alike, shown = look_again.look_alikes(first, memory, records), {}
        if plan.get("leak_checks", {}).get("practice_on_training_images"):
            learns = [(training, validation), (validation, training)]
        else:
            half = half_to_look_at(training, per_request=1)
            other = {*training} - half
            learns = [(half, other), (other, half), (validation, training)]
        for again, others in learns:
            shown |= look_again.pick(look["way"], alike=alike, records=records, again=again, learn_from=others,
                                     memory=memory, seed=plan["fingerprint"], words=look.get("words"))
        if not shown:
            raise ValueError(f"{step['title']}: no image is in doubt")
        path = self.folder / f"parts-{step['id']}.jsonl"
        look_again.write(path, shown)
        look_again.write_alikes(self.folder / "look-alikes.jsonl", alike)
        with self.lock:
            pairs = look_again.in_doubt(alike, first)
            record["look_again"] = {**look, "first_answers": [run.name for run in runs], "parts": path.name,
                                    "images": {pair: len(some) for pair, some in pairs.items()}}
        return path, {name: some for name, ids in images.items() if (some := [i for i in ids if i in shown])}

    def _looked(self, step: dict) -> dict:
        """What a step with ``grows_on`` needs of the second look: the folder of its study, its record and its runs."""
        look = self._record_of(step["grows_on"])
        return {"folder": self.folder.with_name(look.get("study_id", self.folder.name)), "look": look["look_again"],
                "again": [path.parent for path in self._first_answers(step["grows_on"])[0]]}

    def _pairs(self, step: dict, key: str, budget: float) -> list[str]:
        """The command that grows for all pairs."""
        return pairs_command(step, *self._files(step), key=key, budget=budget, live=self.live,
                             archives=self.archives, **self._looked(step))

    def _named(self, record: dict, key: str) -> str:
        """The run is on the record before it starts, so the site can follow it."""
        record["run_id"] = key
        self.write()
        return key

    def _graph(self, step: dict, budget: float, record: dict) -> int:
        key = self._named(record, exp.mint_experiment_id())
        start = self._first_answers(step["start"]) if "start" in step else []
        code = self._call(self._pairs(step, key, budget) if "grows_on" in step else graph_command(
            step, *self._files(step), key=key, budget=budget, live=self.live, archives=self.archives, start=start))
        state = self._grown(step, record, key)
        if state is None:
            return code or 1
        if state["cycles"] and "id" not in step:
            self._add_results(step, graph_rows(state, self._truth(step)))
        return code

    def _tree(self, step: dict, budget: float, record: dict) -> int:
        key = self._named(record, mint_tree_experiment_id())
        evidence = start = again = second = ()
        policy = None
        if name := step.get("start"):
            evidence, *_ = self._first_answers(name, "training")
            start, *again = self._first_answers(name)
            policy = self._record_of(name).get("policy")
        if name := step.get("second_reader"):
            second, *_ = self._first_answers(name)
        code = self._call(self._pairs(step, key, budget) if "grows_on" in step else tree_command(
            step, *self._files(step), key=key, budget=budget, live=self.live,
            evidence=evidence, start=start, again=again, policy=policy, second=second))
        return code if self._grown(step, record, key) else code or 1

    def _note_direct(self, step: dict, record: dict, before: set[str]) -> list[Path]:
        folders = direct_runs(ROOT / "data" / "zero-shot", before=before, truth=self._truth(step))
        _note(record, [{"kind": "direct", "id": p.name, "reader": _reader_of(p)} for p in folders],
              direct_spend(folders).block())
        return folders

    def _direct(self, step: dict, budget: float, record: dict) -> int:
        folder = ROOT / "data" / "zero-shot"
        before = {p.name for p in folder.glob("zs-*")}
        code = self._call(direct_command(step, *self._files(step), budget=budget,
                                         live=self.live, out_dir=folder))
        folders = self._note_direct(step, record, before)
        self._add_results(step, direct_rows(
            [_read(p / "run.json") for p in folders if (p / "run.json").is_file()], self._truth(step)))
        return 0 if code == DIRECT_UNANSWERED else code

    def _final(self, step: dict, budget: float, record: dict) -> int:
        key = self._named(record, final_reading.mint_reading_id())
        policies = {name: source if earlier_run(source) else self._record_of(source)["records"][0]["id"]
                    for name, source in step["policies"].items()}
        tries = [run["id"] for one in record.get("earlier_tries", []) for run in one["records"]]
        about = dict(key=key, policies=policies, budget=budget, live=self.live)
        code = self._call(pair_final_command(
            step, *self._files(step), **about, **(looked := self._looked(step)),
            memory=self.plans / looked["look"]["memory"]) if "grows_on" in step else final_command(
            step, *self._files(step), **about, stopped=tries[-1] if tries else None,
            tune=self._first_answers(step["tune"], "training")[0] if "tune" in step else [],
            answers_from=self._record_of(step["answers_from"])["records"][0]["id"] if "answers_from" in step else None))
        state = self._ended("final", key, self._early())
        if state is None:
            return code or 1
        _note(record, [{"kind": "final", "id": key}], state["spend"])
        primary = state["primary_reader"]
        # Without one it tests no learned rule for a judge, so no page may lead with it.
        record["final" if primary else "readers_final"] = {
            **{name: state.get(name) for name in FINAL_FIELDS},
            **{name: state[name].get(primary) for name in PRIMARY_FIELDS},
            "other_comparisons": {reader: rows for reader, rows in state["comparisons"].items()
                                  if reader != primary and rows}}
        self._add_results(step, final_rows(state))
        self._note_limit(state)
        return code

    # ---- the whole study ---------------------------------------------------

    def _groups(self) -> list[list[int]]:
        """The steps that run at the same time, in order."""
        groups: list[list[int]] = []
        for index, step in enumerate(self.study["steps"]):
            if groups and step.get("side_by_side"):
                groups[-1].append(index)
            else:
                groups.append([index])
        return groups

    def _step(self, index: int, budget: float) -> None:
        """One step from start to end. Whatever happens, its record says how it ended."""
        step, record, ending = self.study["steps"][index], self.state["steps"][index], "stopped"
        kinds = {"judges": self._judges, "graph": self._graph, "tree": self._tree,
                 "direct": self._direct, "final": self._final}
        record.update(status="running", started_at=_now())
        self.write()
        print(f"[study] {step['title']}", flush=True)
        try:
            self._upload(step)
            if kinds[step["kind"]](step, budget, record):
                raise StudyStopped(self._early())
            ending = "completed"
        finally:
            record.update(status=ending, finished_at=_now())
            self.write()

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.write()
        worker = self.folder / "worker.pid"
        worker.write_text(str(os.getpid()), encoding="utf-8")
        ended = threading.Event()
        if self.live:
            threading.Thread(target=self._watch, args=(ended,), daemon=True).start()
        try:
            for group in self._groups():
                left_over = [i for i in group if self.state["steps"][i]["status"] != "completed"]
                if not left_over:
                    continue
                steps, left = [self.study["steps"][i] for i in left_over], self._left()
                self.paying = not all(map(_free, steps))
                if self.live and left < MIN_STEP_USD and self.paying:
                    raise StudyStopped("cost_cap")
                side_by_side([partial(self._step, i, max(MIN_STEP_USD, min(left, step.get("max_usd", left))))
                              for i, step in zip(left_over, steps)])
            self.state["status"] = "completed"
        except StudyStopped as exc:
            self.state.update(status="stopped", stop_reason=str(exc))
        except Exception:
            self.state.update(status="stopped", stop_reason="step_failed")
            raise
        finally:
            ended.set()
            self.state["finished_at"] = _now()
            self.write()
            worker.unlink(missing_ok=True)
        print(json.dumps({"kind": "study", "study_id": self.state["study_id"],
                          "status": self.state["status"], "stop_reason": self.state["stop_reason"],
                          "cost_usd_total": self.state["cost_usd_total"]}))
        return 0 if self.state["status"] == "completed" else 1


def end_growth(study_id: str) -> int:
    """Count the growth steps a study was stopped in as done, with what each run had kept by then.

    A tree writes its last tree when its growth ends. One whose worker was stopped has none, so
    let a tree end by itself first.
    """
    path, ended = ROOT / "data" / "studies" / study_id / "study.json", []
    try:
        state = _read(path)
        steps = [s for s in state["steps"] if s["kind"] in ("graph", "tree") and s["status"] == "stopped"]
        if state["status"] != "stopped" or not steps:
            raise ValueError(f"{study_id} was not stopped while a graph or a tree grew")
        for step in steps:
            record = earlier_run(key := step["records"][0]["id"])
            run = _read(record)
            grown_graph.must_have_ended(key, run, step["area"])
            if step["kind"] == "tree" and not (record.parent / "tree.final.json").is_file():
                raise ValueError(f"{key} was stopped before it could write its last tree")
            ended.append((step, record, run))
    except (OSError, ValueError) as exc:
        print(f"[study] nothing was changed: {exc}", file=sys.stderr)
        return 2
    for step, record, run in ended:
        k = len(run["cycles"]) - 1
        run.setdefault("growth_stopped", f"Growth was ended by hand in iteration {k}, to go on with the study.")
        _write(record, run)
        step.update(status="completed", growth_ended={"at": _now(), "in_step": k})
        print(f"[study] {step['title']}: ended in iteration {k}. What it had kept stands.")
    _write(path, state)
    return 0


def set_daily_limit(usd: float, *, only_today: bool) -> int:
    today = date.today()
    try:
        daily_limit.save(ROOT / "data", usd, only_on=today if only_today else None)
    except ValueError as exc:
        print(f"[study] nothing was changed: {exc}", file=sys.stderr)
        return 2
    print(f"[study] All paid runs together may cost ${usd:g} a day, "
          + (f"on {today} only. After that it is ${daily_limit.NORMAL_USD:g} again."
             if only_today else "until this is changed."))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study")
    parser.add_argument("--plans", type=Path, default=standard.PLAN.parent,
                        help="Private folder with the frozen plans and their manifests.")
    parser.add_argument("--count-runs-in", type=Path, action="append", default=[])
    parser.add_argument("--resume", metavar="STUDY_ID",
                        help="Go on with a stopped record of this study.")
    parser.add_argument("--end-growth", metavar="STUDY_ID",
                        help="Only let a study that was stopped while it grew go on without the rest of "
                             "the growth. --resume then starts the next step.")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--allow-spend", action="store_true")
    parser.add_argument("--set-daily-limit", type=float, metavar="USD",
                        help="Only change what all paid runs may cost in a day, and start nothing.")
    parser.add_argument("--only-today", action="store_true",
                        help="With --set-daily-limit: tomorrow the normal limit is back.")
    args = parser.parse_args(argv)
    if args.set_daily_limit is not None:
        return set_daily_limit(args.set_daily_limit, only_today=args.only_today)
    if args.end_growth:
        return end_growth(args.end_growth)
    if not args.study:
        parser.error("name a --study")
    if args.live != args.allow_spend:
        print("[study] --live and --allow-spend go together", file=sys.stderr)
        return 2
    try:
        study = load_study(args.study)
        if args.live and study.get("waits_for"):
            raise ValueError(f"it waits for {study['waits_for']}")
        if args.live and not study.get("fewer_labelers") and (missing := left_out(study)):
            raise ValueError("every labeler labels every image, and it leaves out " + ", ".join(missing))
        runner = Runner(study, plans=args.plans, live=args.live,
                        archives=args.count_runs_in, resume=args.resume)
        runner.check()
    except (KeyError, ValueError, OSError) as exc:
        print(f"[study] nothing was started: {exc}", file=sys.stderr)
        return 2
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
