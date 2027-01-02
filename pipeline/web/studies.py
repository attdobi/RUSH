"""Agreed studies that start from the site. The server owns every setting."""
from __future__ import annotations

from collections.abc import Container
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import re
import threading
import time
from typing import Any

from pipeline import experiment as exp
from pipeline.experiment import daily_limit, verdict
from pipeline.experiment.spend import Spend, SpendCount
from pipeline.experiment.split_plan import load_split_plan
from pipeline.scoring._common import labeler_id_for
from pipeline.scoring.tasks import task_for_area

from . import run_registry, study as standard, study_images
from ._safety import APIError
from .run_spend import run_spend

_STUDY_ID = re.compile(r"study-\d{8}T\d{6}-[0-9a-f]{6}")
# The worker starts no step with less than this left for the day.
_MIN_LEFT_USD = 0.05
_RUN_FOLDERS = {"graph": ("experiments", "exp"), "tree": ("tree-experiments", "texp")}
_FIRST_RUN = datetime(2026, 1, 1, tzinfo=timezone.utc)
# The experiment in which every model takes the same frozen steps (docs/COORDINATION.md, "frozen-method").
ONE_METHOD = "one method"
# What a direct reading shows. Everything else in its files stays private.
_READING_FIELDS = (
    "run_id", "status", "started_at", "finished_at", "git_commit", "area", "api", "provider_model",
    "price_input_per_mtok_usd", "split_plan_fingerprint", "question", "input_text", "plain_rule",
    "calls", "unpriced_calls", "cost_usd", "known_cost_usd", "wall_s", "pricing_note",
)
_ANSWER_FIELDS = ("image_id", "truth", "confidence", "probabilities", "input_tokens", "cost_usd",
                  "latency_ms", "at")


def _agreed() -> dict[str, Any]:
    path = Path(run_registry.EXPERIMENT_DRIVER).with_name("studies.json")
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    return json.loads(path.read_text(encoding="utf-8"))


def definitions() -> list[dict[str, Any]]:
    return _agreed()["studies"]


def ready(study: dict[str, Any]) -> bool:
    """The private plans and manifests this study reads are on this computer."""
    folder = standard.PLAN.parent
    try:
        plans = [load_split_plan(folder / name) for name in {s["plan"] for s in study["steps"]}]
        return all(plan.get("development_only") is True and (folder / str(plan["manifest"])).is_file()
                   for plan in plans)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _learner(study: dict[str, Any]) -> str | None:
    """The model that learns in this study, as its final reading or the study itself names it."""
    options = next((step.get("options", []) for step in study["steps"] if step["kind"] == "final"), [])
    return dict(zip(options, options[1:])).get("--primary", study.get("learner"))


def _who_learned(state: dict[str, Any]) -> str | None:
    """The model that learned in this record. A study can name another learner later, so the record
    itself comes first: its own field, else the one model that answered the training images."""
    if state.get("learner"):
        return state["learner"]
    judges = {row["model_id"] for step in state["steps"] if step["kind"] == "judges"
              for row in (step.get("spend") or {}).get("rows", []) if row.get("role") == "judge"}
    if len(judges) == 1:
        return judges.pop()
    return next((_learner(study) for study in definitions() if study["id"] == state["study"]), None)


def _part_of(state: dict[str, Any]) -> str | None:
    """The larger experiment that this record is part of, as the list of studies names it. Whatever grew on a second look
    is part of the one method for every model, also in a study that the list does not have."""
    named = next((study.get("experiment") for study in definitions() if study["id"] == state.get("study")), None)
    grew = any("grows_on" in (step.get("answers_of") or {}) for step in state["steps"])
    return named or (ONE_METHOD if grew else None)


def _running(registry: Any) -> list[dict[str, Any]]:
    return [job for job in registry.list_jobs(running_only=True) if job["kind"] in ("study", "experiment")]


def _areas(study: dict[str, Any]) -> set[str]:
    return {step["area"] for step in study["steps"]}


def _in_the_way(study: dict[str, Any], jobs: list[dict[str, Any]]) -> bool:
    """Each area is a work stream of its own. Studies of two areas may run at the same time."""
    listed = {other["id"]: _areas(other) for other in definitions()}
    return any(job["kind"] != "study" or job.get("study") not in listed
               or listed[job["study"]] & _areas(study) for job in jobs)


def records(repo_root: Path, *, running: Container[str]) -> list[dict[str, Any]]:
    """Paid studies, newest first. Rehearsals stay out. ``running`` names the studies with a worker."""
    out = []
    for path in sorted((Path(repo_root) / "data/studies").glob("study-*/study.json"), reverse=True):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not _STUDY_ID.fullmatch(path.parent.name) or not state.get("live"):
            continue
        if state["status"] == "running" and state["study"] not in running:
            # The worker was killed before it could close its record.
            state.update(status="stopped", stop_reason="worker_ended")
            _follow(Path(repo_root), state)
            for step in state["steps"]:
                if step["status"] == "running":
                    step["status"] = "stopped"
                    # A step lists its run once it is done. Until then this is the one it was at.
                    grew = step.pop("progress", None) or {}
                    run = step.get("run_id") or grew.get("id")
                    if run and not step["records"]:
                        step["records"] = [{"kind": step["kind"], "id": run}]
        out.append(state)
    return out


def _resumable(study: dict[str, Any], found: list[dict[str, Any]]) -> str | None:
    """The study's newest record, if it stopped early."""
    newest = next((state for state in found if state["study"] == study["id"]), None)
    return newest["study_id"] if newest and newest["status"] == "stopped" else None


def _totals(*blocks: dict[str, Any], total_usd: float | None = None) -> dict[str, Any]:
    """One spend block with a row for each agent and model. The steps of single runs are left out."""
    spend = Spend()
    for block in blocks:
        for row in block["rows"]:
            spend.add(**{**row, "step": 0, "stage": "start"})
    return spend.block(total_usd)


class _Shared:
    """One count for all pages. While it is under way, they get the one before it."""

    def __init__(self, data: Path, start: datetime) -> None:
        self._count, self._lock = SpendCount(data, start), threading.Lock()
        self._block: dict[str, Any] | None = None
        self._at = 0.0

    def block(self, at_most_s: float) -> dict[str, Any]:
        def due() -> bool:
            return self._block is None or time.monotonic() - self._at >= at_most_s

        if due() and self._lock.acquire(blocking=self._block is None):
            try:
                if due():
                    self._block = _totals(self._count.now().block())
                    self._at = time.monotonic()
            finally:
                self._lock.release()
        return self._block


_counts: dict[tuple[Path, datetime], _Shared] = {}
_counts_lock = threading.Lock()


def _spent_since(data: Path, start: datetime, at_most_s: float) -> dict[str, Any]:
    data = data.resolve()
    with _counts_lock:
        if (data, start) not in _counts:
            for old in [key for key in _counts if start != _FIRST_RUN != key[1]]:
                del _counts[old]    # The day before.
            _counts[data, start] = _Shared(data, start)
        shared = _counts[data, start]
    return shared.block(at_most_s)


def today(repo_root: Path) -> dict[str, Any]:
    """What all paid runs on this computer cost since its midnight, and what they may cost in a day.

    The page that follows a study asks every few seconds, so this is counted once a minute.
    """
    midnight = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    spend = _spent_since(Path(repo_root) / "data", midnight, 60)
    limit = daily_limit.read(Path(repo_root) / "data")
    return {"spent_usd": spend["total_usd"], "limit_usd": limit, "spend": spend,
            "reached": limit - spend["total_usd"] < _MIN_LEFT_USD}


def refuse_past_limit(repo_root: Path) -> None:
    """Every start that spends money asks this first, a single run as much as a study."""
    if today(repo_root)["reached"]:
        raise APIError(409, "day_limit", "Today's spending limit is reached. It starts again at midnight.")


def all_time(repo_root: Path, web_root: Path) -> dict[str, Any]:
    """Everything on record for all datasets, counted at most every ten minutes.

    Older studies ran in other checkouts. Their totals come from the published list.
    """
    data = Path(repo_root) / "data"
    here = _spent_since(data, _FIRST_RUN, 600)
    published = _json(Path(web_root) / "study-runs.json")
    runs = [*published.get("runs", []), *(run for study in published.get("trees", []) for run in study["runs"])]
    elsewhere = [run["spend"] for run in runs
                 if not any((data / kind / run["experiment_id"]).is_dir() for kind in ("experiments", "tree-experiments"))]
    # The baseline runs of every model had a sender of their own. Their bill is in the list that the Run page shows.
    elsewhere += [part["spend"] for area in _json(Path(web_root) / "baseline-runs.json").get("areas", {}).values()
                  for part in area["sets"] if part.get("spend")]
    # The first runs recorded a total only, without the model behind each cent.
    unsplit = sum((run_spend(repo_root, path.parent, _json(path)) or {}).get("unattributed_usd", 0)
                  for pattern in ("experiments/exp-*/experiment.json", "tree-experiments/texp-*/experiment.json",
                                  "tree-forests/fexp-*/forest.json")
                  for path in data.glob(pattern))
    return {"spend": _totals(here, *elsewhere, total_usd=unsplit + sum(
        block["total_usd"] for block in (here, *elsewhere)))}


def _follow(repo_root: Path, state: dict[str, Any]) -> None:
    """Say how far a growing step is, and add what it has cost. The study counts a step once it is done."""
    for step in state["steps"]:
        if step["status"] != "running" or step["kind"] not in _RUN_FOLDERS:
            continue
        run = _progress(repo_root, step) or {}
        spend = run.pop("spend", None)
        # A run without iterations only reads the simple question, so nothing grows.
        step["progress"] = run if run.get("of") else None
        if spend and not step.get("cost_usd"):
            step.update(cost_usd=spend["total_usd"], spend=spend)
            state["cost_usd_total"] += spend["total_usd"]
            state["spend"] = _totals(state["spend"], spend, total_usd=state["cost_usd_total"])


def _progress(repo_root: Path, step: dict[str, Any]) -> dict[str, Any] | None:
    """How far the growth of a running step is. The study lists the run itself once it is done."""
    folder, prefix = _RUN_FOLDERS[step["kind"]]
    if step.get("run_id"):
        return _far(repo_root / "data" / folder / str(step["run_id"]) / "experiment.json", step)
    # Older studies did not name the run while it was going.
    since = re.sub(r"\D", "", step["started_at"])[:14]
    named = [(re.fullmatch(prefix + r"-(\d{8})T(\d{6})-[0-9a-f]+", path.name), path)
             for path in (repo_root / "data" / folder).glob(prefix + "-*")]
    started = [(match[1] + match[2], path) for match, path in named if match and match[1] + match[2] >= since]
    return _far(max(started)[1] / "experiment.json", step) if started else None


def _far(path: Path, step: dict[str, Any]) -> dict[str, Any] | None:
    run = _json(path)
    if not run.get("cycles") or run.get("area") != step["area"]:
        return None
    # Drafts and their checks come in while an iteration is still open.
    tries = sum(1 + len(draft.get("tried") or []) for draft in run.get("pool") or [])
    return {"id": run["experiment_id"], "done": max(cycle["k"] for cycle in run["cycles"]), "tries": tries,
            "of": run["k_max"], "depth": (run.get("current_tree") or {}).get("max_depth"),
            "learned": _kept_words(path, path.stat().st_mtime_ns), "spend": run.get("spend")}


@lru_cache(maxsize=64)
def _kept_words(path: Path, _mtime_ns: int) -> list[dict[str, Any]]:
    """What a run learned and kept, in its own words: a graph's rules or a tree's questions."""
    run = _json(path)
    if "current_tree" in run:
        return _questions(path.parent, run["current_tree"])
    # A rule can come with labeled pictures. The run keeps them with its drafts, one kept in a step.
    shown = {tried["step"]: rule["examples"] for rule in run.get("pool") or [] if rule.get("examples")
             for tried in rule["tried"] if tried["outcome"] == "kept"}
    out = {}
    for cycle in run.get("cycles") or []:
        for n, item in enumerate(cycle.get("learned") or []):
            if item.get("accepted") and item.get("rule"):
                pictures = shown.get(cycle["k"])
                # With ``--themes`` a kept rule can get a narrower text later. That one takes the place of the first.
                out[item.get("node_id") or (cycle["k"], n)] = {
                    "k": cycle["k"], "title": item.get("title"), "text": item["rule"], **({
                        "examples": study_images.with_sources(path.parents[3], run.get("area"), pictures)} if pictures else {}),
                    **({"between": [item["between"]]} if item.get("between") else {})}
    return list(out.values())


@lru_cache(maxsize=64)
def _second_look(path: Path, _mtime_ns: int) -> int | None:
    """How many validation images were right after the second look that a graph or a tree of pairs grew on. What it
    learned counts only beyond that, so the page says this number too."""
    run = _json(path)
    first = next((one for one in run.get("cycles") or [] if one.get("k") == 1 and one.get("status") == "accepted"), {})
    return (first.get("validation_panel") or {}).get("correct") if run.get("grows") == "pairs" else None


def _questions(folder: Path, tree: dict[str, Any]) -> list[dict[str, Any]]:
    """The questions a tree learned, oldest first. One question can sit in several of its branches. One that
    grew on a second look also names the two labels in doubt that it was written for."""
    found: dict[str, dict[str, Any]] = {}
    for node in _json(folder / "trees" / f"{tree.get('version')}.json").get("nodes", []):
        origin = node.get("provenance") or {}
        if node["kind"] == "question" and origin.get("cycle") is not None:
            one = found.setdefault(node["question"], {"k": origin["cycle"], "text": node["question"], "branches": 0})
            one["branches"] += 1
            pair = str(origin.get("place", "")).split(" ")[0].split("|")
            if len(pair) == 2 and pair not in one.setdefault("between", []):
                one["between"].append(pair)
    return sorted(found.values(), key=lambda item: item["k"])


@lru_cache(maxsize=64)
def _final_facts(path: Path, _mtime_ns: int) -> tuple[int | None, list[str]]:
    """How often the model that learns was to read each policy, and the tree runs that the reading made."""
    state = _json(path)
    return state.get("primary_readings"), [run for part in state.get("runs", []) if part["kind"] == "tree" for run in part["ids"]]


@lru_cache(maxsize=256)
def _batch_size(record: Path) -> int | None:
    return _json(record).get("batch_size")


def _images_per_request(repo_root: Path, state: dict[str, Any]) -> int | None:
    """How many images the judges got at once, by the first pass or graph run this study has on record."""
    records = {"judges": ("runs", "run_manifest.json"), "graph": ("experiments", "experiment.json")}
    found = (repo_root / "data" / records[item["kind"]][0] / item["id"] / records[item["kind"]][1]
             for step in state["steps"] for item in step["records"] if item["kind"] in records)
    return next((_batch_size(path) for path in found if path.is_file()), None)


def _mark_read_before(found: list[dict[str, Any]], used: dict[str, int]) -> None:
    """Two studies can share their final images. The later one says so, and which policies the
    earlier one had tested there: ``tested_before``. They count once. ``used`` names the plans with
    images that some other step had used, and how many: ``used_before``."""
    seen: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for state in reversed(found):
        for step in state["steps"]:
            if step["kind"] == "final" and step.get("plan") in used:
                step["used_before"] = used[step["plan"]]
            if step["kind"] == "final" and step["records"] and (images := step.get("split_fingerprint") or step.get("plan")):
                before = seen.setdefault(images, [])
                earlier = [one for study, one in before if study != state["study_id"]]
                step["read_before"] = bool(earlier)
                step["tested_before"] = [name for one in earlier for name in _tested_again(one.get("final") or {}, step.get("final") or {})]
                before.append((state["study_id"], step))


@lru_cache(maxsize=64)
def _in_halves(plan: Path, _mtime_ns: int) -> bool:
    return bool(_json(plan).get("leak_checks", {}).get("practice_on_training_images"))


def _mark_halves(found: list[dict[str, Any]]) -> None:
    """A practice plan has two halves of training images where others have training and validation images: ``halves``."""
    for step in (step for state in found for step in state["steps"] if step["kind"] == "judges" and step.get("plan")):
        plan = standard.PLAN.parent / step["plan"]
        if plan.is_file() and _in_halves(plan, plan.stat().st_mtime_ns):
            step["halves"] = True


def _tested_again(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """The policies of ``new`` that ``old`` had tested. If only the new one held them against the
    best model without any learning, the old one gets that comparison, marked as a later one."""
    names = {p["record"]: p["name"] for p in old.get("policies") or [] if p.get("record")}
    both = [(p["name"], names[p["record"]]) for p in new.get("policies") or [] if p.get("record") in names]
    if not old.get("best_start"):
        held = {was: rows for now, was in both if (rows := (new.get("against_best_start") or {}).get(now))}
        if held:
            old.update(best_start=new["best_start"], against_best_start=held, best_start_later=True,
                       best_start_readings=new.get("best_start_readings"))
    return [name for name, _ in both]


def _best_start_readings(state: dict[str, Any]) -> None:
    """How often the best model without any learning read the final images."""
    for index, step in enumerate(state["steps"]):
        if best := (step.get("final") or {}).get("best_start"):
            step["final"]["best_start_readings"] = next((row.get("readings") for row in state.get("results") or [] if (
                row.get("step"), row["reader"], row["policy"], row.get("reading")) == (index, best, "simple question", 1)), None)


def _count_both_forms(final: dict[str, Any]) -> None:
    """A graph and a tree are tested together, so both comparisons count in the correction, also that of a form that
    kept nothing. It answers like the similar digits it grew on. Readings until 28 December 2026 left it out, which
    gives the other form half of its p value (scripts/run_pair_final.py)."""
    learned = {one["name"]: one.get("learned") for one in final.get("policies") or []}
    for name in ("against_second_look", "against_level_0"):
        rows = final.get(name) or {}
        left_out = [arm for arm, kept in learned.items() if kept == 0 and arm not in rows]
        # With another second look among the rows, the two may have grown on that one.
        if left_out and rows and {*rows} <= {*learned}:
            same = verdict.unchanged(next(iter(rows.values())))
            final[name] = verdict.decide({**rows, **dict.fromkeys(left_out, same)})


def _explain_growth(repo_root: Path, steps: list[dict[str, Any]], remarks: dict[str, str]) -> None:
    """Add what each graph or tree learned, and the remark written about its run after it ended.
    The remark also stands beside the final reading of the same rule."""
    said: dict[Any, dict[str, str]] = {}
    for step in steps:
        about = said.setdefault((step.get("area"), step.get("group")), {})
        if step["kind"] in _RUN_FOLDERS:
            run = next((item["id"] for item in step["records"] if item["kind"] == step["kind"]), None)
            path = repo_root / "data" / _RUN_FOLDERS[step["kind"]][0] / str(run) / "experiment.json"
            growth = step.get("growth") or {}
            if growth.get("kept") and path.is_file():
                growth["learned"] = _kept_words(path, path.stat().st_mtime_ns)
                if looked := _second_look(path, path.stat().st_mtime_ns):
                    growth["second_look"] = looked
            if growth.get("grown"):
                growth["grown"]["questions"] = len(_questions(path.parent, _json(path).get("grown_tree") or {}))
            if run in remarks:
                about[step["kind"]] = remarks[run]
        if step["kind"] == "final" and step["records"]:
            _count_both_forms(step.get("final") or {})
            path = repo_root / "data/final-readings" / step["records"][-1]["id"] / "final.json"
            due, step["reads"] = _final_facts(path, path.stat().st_mtime_ns) if path.is_file() else (None, [])
            # One that stopped counts once the model that learns has read everything as often as agreed.
            if step.get("final") and step["status"] != "completed":
                step["final"]["readings_due"] = due
            if sets := (step.get("final") or {}).get("picture_sets"):
                step["final"]["picture_sets"] = {name: [study_images.with_sources(repo_root, step.get("area"), one) for one in found]
                                                 for name, found in sets.items()}
        if about and step["kind"] in (*_RUN_FOLDERS, "final"):
            step["remarks"] = about


def overview(repo_root: Path, registry: Any) -> dict[str, Any]:
    jobs = _running(registry)
    found = records(repo_root, running={job.get("study") for job in jobs})
    for state in found:
        state["learner"] = _who_learned(state)
        if part := _part_of(state):
            state["experiment"] = part
        state["per_request"] = _images_per_request(Path(repo_root), state)
        _best_start_readings(state)
        _explain_growth(Path(repo_root), state["steps"], _agreed().get("remarks", {}))
        if state["status"] == "running":
            _follow(Path(repo_root), state)
    _mark_read_before(found, _agreed().get("used_before", {}))
    _mark_halves(found)
    return {
        "running": bool(jobs),
        "day": today(repo_root),
        "studies": [{**{key: study.get(key) for key in (
                         "id", "title", "asks", "estimate_usd", "waits_for", "experiment")},
                     "learner": _learner(study),
                     "steps": [{key: step.get(key) for key in ("title", "group", "area", "kind")} for step in study["steps"]],
                     "ready": ready(study),
                     # One study at a time per area.
                     "blocked": _in_the_way(study, jobs),
                     "resume": _resumable(study, found)}
                    for study in definitions()],
        "records": found,
    }


@lru_cache(maxsize=4)
def _image_paths(manifest: Path, _mtime_ns: int) -> dict[str, str]:
    rows = map(json.loads, manifest.read_text(encoding="utf-8").splitlines())
    return {row["sample_id"]: row["repo_rel_path"] for row in rows}


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _manifest(step: dict[str, Any]) -> Path:
    plans = standard.PLAN.parent
    return plans / str(load_split_plan(plans / step["plan"])["manifest"])


def reading(repo_root: Path, token: str) -> dict[str, Any]:
    """One reading of a listed study, answer by answer. Benchmark images are never listed, and
    final ones only once their reading is complete."""
    listed = {item["id"]: (item["kind"], step) for state in records(repo_root, running=())
              for step in state["steps"] for part in (step, *step.get("earlier_tries", []))
              for item in part["records"]}
    kind, step = listed.get(token, ("", {}))
    read = {"direct": _direct, "graph": _graph, "judges": _judges, "final": _final}.get(kind)
    found = read and read(Path(repo_root), token, step)
    if not found:
        raise APIError(404, "not_found", "Unknown reading.")
    return found


def _graph(repo_root: Path, token: str, step: dict[str, Any]) -> dict[str, Any] | None:
    """A graph run's last reading. A run that stopped early has no scores, but the answers it
    paid for are on record."""
    passes = _json(repo_root / "data/experiments" / token / "experiment.json").get("passes")
    found = passes and _judges(repo_root, passes[-1]["run_id"], step)
    return found and {**found, "last_pass": {key: passes[-1].get(key) for key in ("step", "stage")}}


def _judges(repo_root: Path, token: str, step: dict[str, Any]) -> dict[str, Any] | None:
    """What each judge answered in one pass over the images, from its vote file."""
    folder = repo_root / "data/runs" / token
    if not (folder / "label_votes.jsonl").is_file():
        return None
    run, manifest = _json(folder / "run_manifest.json"), _manifest(step)
    truth = exp.load_truth_labels(manifest, task=task_for_area(step["area"]))
    paths = _image_paths(manifest, manifest.stat().st_mtime_ns)
    answers: dict[str, dict[str, Any]] = {}
    for vote in exp.load_votes(folder):
        image = vote["image_id"]
        row = answers.setdefault(image, {"image_id": image, "truth": truth.get(image),
                                         "repo_rel_path": paths.get(image), "judges": {}})
        row["judges"][labeler_id_for(vote)] = {
            key: vote.get(key) for key in ("label", "confidence", "justification")}
        if vote.get("probabilities"):  # What a Decisions model gives in place of a reason.
            row["judges"][labeler_id_for(vote)]["probabilities"] = vote["probabilities"]
    return {**{key: run.get(key) for key in ("status", "started_at", "finished_at")},
            "area": step["area"], "run_id": token,
            "judges": [model["model_id"] for model in run["models"]],
            "answers": sorted(answers.values(), key=lambda row: row["image_id"])}


def _final(repo_root: Path, token: str, step: dict[str, Any]) -> dict[str, Any] | None:
    """Every reader's answer to every final image. ``said`` follows ``columns``. A reader that
    read a policy several times has one column per reading."""
    folder = repo_root / "data/final-readings" / token
    run, saved = _json(folder / "final.json"), _json(folder / "answers.json")
    if run.get("status") != "completed" or not saved:
        return None
    manifest, columns = _manifest(step), saved["columns"]
    paths = _image_paths(manifest, manifest.stat().st_mtime_ns)
    return {**{key: run.get(key) for key in (
                "reading_id", "status", "started_at", "finished_at", "area", "primary_reader")},
            "columns": [{"policy": column["policy"], "reader": column["reader"], "reading": column.get("reading", 1)}
                        for column in columns],
            "answers": [{"image_id": image, "truth": truth, "repo_rel_path": paths.get(image),
                         "said": [column["answers"][at] for column in columns]}
                        for at, (image, truth) in enumerate(zip(saved["images"], saved["truth"]))]}


def _direct(repo_root: Path, token: str, _step: dict[str, Any]) -> dict[str, Any] | None:
    """A Decisions model's reading: its question, settings and answers. The call log is
    complete even when the reading was canceled before it could write its summary."""
    folder = repo_root / "data/zero-shot" / token
    if not (folder / "calls.jsonl").is_file():
        return None
    run = _json(folder / "run.json") or {"run_id": token, "status": "canceled"}
    manifest = standard.PLAN.parent / Path(str(run.get("manifest"))).name
    paths = _image_paths(manifest, manifest.stat().st_mtime_ns) if manifest.is_file() else {}
    answers = []
    for line in (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines():
        call = json.loads(line)
        if call["set"] == "validation":
            answers.append({**{key: call.get(key) for key in _ANSWER_FIELDS},
                            "answer": call["pred_plain_rule"], "error": call.get("error"),
                            "repo_rel_path": paths.get(call["image_id"])})
    return {**{key: run.get(key) for key in _READING_FIELDS},
            "scores": (run.get("scores") or {}).get("validation"),
            "answers": sorted(answers, key=lambda row: row["image_id"])}


def start(body: dict[str, Any], registry: Any) -> dict[str, Any]:
    """The request names a study and accepts that it costs money. With ``resume`` it also
    names the stopped record to go on with. Nothing else is read."""
    study = next((s for s in definitions() if s["id"] == body.get("study")), None)
    if study is None:
        raise APIError(400, "validation_error", "Unknown study.", details={"field": "study"})
    if body.get("allow_spend") is not True:
        raise APIError(402, "spend_not_allowed", "This study spends money. Confirm that first.",
                       details={"field": "allow_spend"})
    if study.get("waits_for"):
        raise APIError(409, "study_not_ready", f"This study waits for {study['waits_for']}.")
    if not ready(study):
        raise APIError(409, "study_not_ready", "The images for this study are not in place yet.")
    if _in_the_way(study, _running(registry)):
        raise APIError(409, "run_in_flight", "Another run on this dataset is not finished. Wait for it.")
    refuse_past_limit(registry.repo_root)
    resume = body.get("resume")
    if resume is not None and resume != _resumable(study, records(registry.repo_root, running=())):
        raise APIError(409, "not_resumable", "This run cannot go on. Start the study again instead.",
                       details={"field": "resume"})
    return registry.start_study_job(study, resume=resume)
