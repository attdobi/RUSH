#!/usr/bin/env python3
"""Run one agreed study from ``scripts/studies.json``, step by step, under one spend cap.

A study is a fixed list of runs that answer one question together. Each step
is an ordinary run with its own record. The study adds one record that ties
them together, ``data/studies/<id>/study.json``: which runs belong to it, what
each step cost by agent and model, and one results table in which every row is
a reader (a judge, the panel or a Decisions model) under one policy.

A step gets what is left of the cap. The first step that fails or stops ends
the study, and finished steps keep their records. ``--resume`` goes on with a
stopped study: finished steps stand, and the step that stopped starts again.
Its first try stays on the record with what it cost. A stop signal is passed
on to the running step, so Cancel works.

    python scripts/run_study.py --study baseline --plans DIR            # offline rehearsal
    python scripts/run_study.py --study baseline --plans DIR --live --allow-spend
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.code_version import code_commit  # noqa: E402
from pipeline.experiment.spend import Spend  # noqa: E402
from pipeline.experiment.split_plan import load_split_plan  # noqa: E402
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS  # noqa: E402
from pipeline.web import study as standard  # noqa: E402
from pipeline.web.demo_area import MNIST_POLICY_AREA  # noqa: E402

SCHEMA = "rush.study/1"
STUDIES = Path(__file__).with_name("studies.json")
DECISIONS = ("decisions/gpt-6-luna", "decisions/gemini-decision-2")
# A step is not started with less than this left. It could not finish.
MIN_STEP_USD = 0.05
SIMPLE = "simple question"
# Exit code of a direct reading that finished but left some images unanswered.
DIRECT_UNANSWERED = 6


class StudyStopped(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_study(key: str, path: Path = STUDIES) -> dict:
    for study in _read(path)["studies"]:
        if study["id"] == key:
            return study
    raise KeyError(key)


def plan_files(folder: Path, step: dict) -> tuple[Path, Path]:
    """The step's plan and the manifest it names, both private and side by side."""
    plan = folder / step["plan"]
    doc = load_split_plan(plan)
    manifest = folder / str(doc["manifest"])
    if doc["area"] != step["area"] or not doc.get("development_only") or not manifest.is_file():
        raise ValueError(f"{plan.name} is not a development plan for {step['area']}")
    return plan, manifest


def _task(area: str):
    return MNIST_MULTICLASS if area == MNIST_POLICY_AREA else GENAI_BINARY


# ---- one command per kind of step ------------------------------------------


def _script(name: str) -> list[str]:
    return [sys.executable, "-u", str(Path(__file__).with_name(name))]


def graph_command(step: dict, plan: Path, manifest: Path, *, budget: float, live: bool,
                  archives: list[Path]) -> list[str]:
    """The site's standard graph settings. A step only adds its schedule."""
    argv = [*_script("run_experiment.py"), "--area", step["area"],
            "--models", ",".join(standard.PANEL), "--manifest", str(manifest),
            "--split-plan", str(plan), "--seed", "42", "--policy-version", "v0.0",
            "--concurrency", "8", "--max-cost-usd", f"{budget:.4f}", *step.get("options", [])]
    for name, value in standard.worker_options(20).items():
        argv.append("--" + name.replace("_", "-"))
        if value is not True:
            argv.append(str(value))
    for folder in archives:
        argv += ["--count-runs-in", str(folder)]
    return argv + (["--live", "--allow-spend"] if live else [])


def direct_command(step: dict, plan: Path, manifest: Path, *, budget: float, live: bool,
                   out_dir: Path) -> list[str]:
    argv = [*_script("run_zero_shot_baseline.py"), "--area", step["area"],
            "--split-plan", str(plan), "--manifest", str(manifest),
            "--apis", ",".join(DECISIONS), "--sets", "validation", "--out-dir", str(out_dir)]
    return argv + (["--live", "--allow-spend", "--max-cost-usd", f"{budget:.4f}"]
                   if live else ["--dry-run"])


# ---- results ---------------------------------------------------------------


def _row(area: str, reader: str, rates: dict, *, n: int, right: int, unanswered: int,
         reading: int = 1, changed: int | None = None) -> dict:
    """An image without an answer is never right. A judge's rates leave it out."""
    return {"area": area, "policy": SIMPLE, "reader": reader, "reading": reading, "n": n,
            "right": right, "recall": rates["recall"], "fpr": rates["fpr"], "changed": changed,
            "unanswered": unanswered}


def graph_rows(state: dict) -> list[dict]:
    """Every judge and the panel, for each reading of the starting question."""
    start, task, rows = state["cycles"][0], _task(state["area"]), []
    n = start["validation_panel"]["n"]
    readings = [{"reading": 1, "metrics": start["metrics"]["test"],
                 "validation_panel": start["validation_panel"], "changed": {}},
                *(start.get("start_readings") or {}).get("readings", [])]
    for item in readings:
        for scorer, metrics in item["metrics"].items():
            panel = scorer == exp.SYSTEM_SCORER
            rates = item["validation_panel"] if panel else exp.gate_rates(metrics, task)
            right = (item["validation_panel"]["correct"] if panel
                     else round((metrics["accuracy"] or 0) * metrics["n"]))
            rows.append(_row(state["area"], "panel" if panel else scorer, rates, n=n, right=right,
                             unanswered=rates["undecided"] if panel else n - metrics["n"],
                             reading=item["reading"], changed=item["changed"].get(scorer)))
    return rows


def direct_rows(runs: list[dict]) -> list[dict]:
    """An image a model would not answer counts as wrong."""
    return [_row(run["area"], run["api"], block, n=block["n"], right=block["right"],
                 unanswered=block["unanswered"])
            for run in runs if (block := run["scores"].get("validation", {}).get("plain_rule"))]


def _readers(folder: Path) -> list[str]:
    """The model a call log belongs to. An empty log has none and nothing to show."""
    calls = (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(calls[0])["api"]] if calls else []


def direct_spend(folders: list[Path]) -> Spend:
    """From the call log, which is complete even when the step was canceled.

    The Decisions models are the readers here, so their role is router, as in a tree.
    """
    spend = Spend()
    for folder in folders:
        for line in (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines():
            call = json.loads(line)
            spend.add(step=0, stage="start", role="router", model_id=call["api"],
                      input_tokens=call.get("input_tokens"), cost_usd=call.get("cost_usd"),
                      cached_input_tokens=call.get("cached_tokens"))
    return spend


# ---- the study -------------------------------------------------------------


# What says that a stored step is the step the study still lists.
STEP_IDENTITY = ("title", "kind", "area", "plan")


class Runner:
    def __init__(self, study: dict, *, plans: Path, live: bool, archives: list[Path] = (),
                 resume: str | None = None) -> None:
        self.study, self.plans, self.live, self.archives = study, plans, live, list(archives)
        self.child: subprocess.Popen | None = None
        self.stopping = False
        study_id = (resume
                    or f"study-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{secrets.token_hex(3)}")
        self.folder = ROOT / "data" / "studies" / study_id
        self.state = self._reopen() if resume else {
            "schema": SCHEMA, "study_id": study_id, "study": study["id"], "title": study["title"],
            "asks": study["asks"], "live": live, "status": "running", "stop_reason": None,
            "started_at": _now(), "finished_at": None, "git_commit": code_commit(),
            "cap_usd": study["cap_usd"],
            "cost_usd_total": 0.0, "results": [],
            "steps": [{"title": s["title"], "kind": s["kind"], "area": s["area"],
                       "plan": s["plan"], "status": "waiting", "cost_usd": 0.0, "records": [],
                       "spend": None} for s in study["steps"]],
        }

    def _reopen(self) -> dict:
        """The record of a stopped study, ready to go on at the step that stopped."""
        state = _read(self.folder / "study.json")
        listed = [[s[k] for k in STEP_IDENTITY] for s in self.study["steps"]]
        if (state["study"] != self.study["id"] or state["live"] != self.live
                or state["status"] != "stopped"
                or [[s[k] for k in STEP_IDENTITY] for s in state["steps"]] != listed):
            raise ValueError(f"{state['study_id']} is not a stopped record of this study")
        for index, step in enumerate(state["steps"]):
            if step["status"] != "stopped":
                continue
            first = {k: step.pop(k) for k in ("started_at", "finished_at")}
            step.setdefault("earlier_tries", []).append(
                {**first, "stop_reason": state["stop_reason"],
                 **{k: step[k] for k in ("records", "cost_usd", "spend")}})
            step.update(status="waiting", records=[], cost_usd=0.0, spend=None)
            state["results"] = [r for r in state["results"] if r.get("step") != index]
        state.setdefault("resumed", []).append({"at": _now(), "git_commit": code_commit()})
        state.update(status="running", stop_reason=None, finished_at=None,
                     cap_usd=self.study["cap_usd"])
        return state

    def write(self) -> None:
        """Save the record. An earlier try of a step cost money too, so it counts."""
        total, tries = Spend(), []
        for step in self.state["steps"]:
            tries += [*step.get("earlier_tries", []), step]
        for one in tries:
            total.merge(one["spend"])
        self.state["cost_usd_total"] = round(sum(one["cost_usd"] for one in tries), 6)
        self.state["spend"] = total.block(self.state["cost_usd_total"])
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / "study.json"
        draft = path.with_suffix(".tmp")
        draft.write_text(json.dumps(self.state, indent=1) + "\n", encoding="utf-8")
        draft.replace(path)

    def stop(self, *_: object) -> None:
        self.stopping = True
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()

    def _call(self, argv: list[str]) -> tuple[int, str]:
        """Run one child. Its output goes on to this log as it arrives."""
        if self.stopping:
            raise StudyStopped("canceled")
        lines = []
        self.child = subprocess.Popen(argv, cwd=str(ROOT), stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in self.child.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        return self.child.wait(), lines[-1] if lines else ""

    def _files(self, step: dict) -> tuple[Path, Path]:
        return plan_files(self.plans, step)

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

    def _graph(self, step: dict, budget: float, record: dict) -> int:
        code, last = self._call(graph_command(step, *self._files(step), budget=budget,
                                              live=self.live, archives=self.archives))
        try:
            key = json.loads(last)["experiment_id"]
        except (ValueError, KeyError, TypeError):
            return code or 1
        state = _read(exp.state_path(ROOT, key))
        record["records"] = [{"kind": "graph", "id": key}]
        record["cost_usd"], record["spend"] = state["cost_usd_total"], state["spend"]
        if state["cycles"]:
            self.state["results"] += graph_rows(state)
        return code

    def _direct(self, step: dict, budget: float, record: dict) -> int:
        folder = ROOT / "data" / "zero-shot"
        before = {p.name for p in folder.glob("zs-*")}
        code, _ = self._call(direct_command(step, *self._files(step), budget=budget,
                                            live=self.live, out_dir=folder))
        folders = [p for p in sorted(folder.glob("zs-*"))
                   if p.name not in before and (p / "calls.jsonl").is_file()]
        spend = direct_spend(folders)
        record["records"] = [{"kind": "direct", "id": p.name, "reader": api} for p in folders
                             for api in _readers(p)]
        record["cost_usd"], record["spend"] = round(spend.split_usd, 6), spend.block()
        self.state["results"] += direct_rows(
            [_read(p / "run.json") for p in folders if (p / "run.json").is_file()])
        return 0 if code == DIRECT_UNANSWERED else code

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.write()
        record = None
        try:
            for index, step in enumerate(self.study["steps"]):
                if self.state["steps"][index]["status"] == "completed":
                    continue
                record = self.state["steps"][index]
                left = self.study["cap_usd"] - self.state["cost_usd_total"]
                if self.live and left < MIN_STEP_USD:
                    raise StudyStopped("cost_cap")
                record.update(status="running", started_at=_now())
                self.write()
                print(f"[study] {step['title']}", flush=True)
                rows = len(self.state["results"])
                code = {"graph": self._graph, "direct": self._direct}[step["kind"]](step, left, record)
                for row in self.state["results"][rows:]:
                    row["step"] = index
                if code:
                    raise StudyStopped("canceled" if self.stopping else "step_failed")
                record.update(status="completed", finished_at=_now())
                self.write()
            self.state["status"] = "completed"
        except StudyStopped as exc:
            self.state.update(status="stopped", stop_reason=str(exc))
        except Exception:
            self.state.update(status="stopped", stop_reason="step_failed")
            raise
        finally:
            if record and record["status"] == "running":
                record.update(status="stopped", finished_at=_now())
            self.state["finished_at"] = _now()
            self.write()
        print(json.dumps({"kind": "study", "study_id": self.state["study_id"],
                          "status": self.state["status"], "stop_reason": self.state["stop_reason"],
                          "cost_usd_total": self.state["cost_usd_total"]}))
        return 0 if self.state["status"] == "completed" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", required=True)
    parser.add_argument("--plans", type=Path, default=standard.PLAN.parent,
                        help="Private folder with the frozen plans and their manifests.")
    parser.add_argument("--count-runs-in", type=Path, action="append", default=[])
    parser.add_argument("--resume", metavar="STUDY_ID",
                        help="Go on with a stopped record of this study.")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--allow-spend", action="store_true")
    args = parser.parse_args(argv)
    if args.live != args.allow_spend:
        print("[study] --live and --allow-spend go together", file=sys.stderr)
        return 2
    try:
        runner = Runner(load_study(args.study), plans=args.plans, live=args.live,
                        archives=args.count_runs_in, resume=args.resume)
        runner.check()
    except (KeyError, ValueError, OSError) as exc:
        print(f"[study] nothing was started: {exc}", file=sys.stderr)
        return 2
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
