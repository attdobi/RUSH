"""One study is several ordinary runs under one limit and one record."""
from datetime import date, datetime, timedelta, timezone
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from pipeline.experiment import daily_limit, judge_pass, spend as spend_module, start_empty
from pipeline.experiment.rule_writer import RuleWriter
from pipeline.experiment.spend import Spend, SpendCount, direct_runs, spent_since
from pipeline.experiment.verdict import rate_range
from pipeline.providers import kg_label, registry
from pipeline.web import studies as web_studies
from pipeline.web.study import PANEL
from scripts import run_study

AREA = "MNIST_Digits"
EARLIER = "exp-20261223T000000-aaaaaa"


def _plan(folder: Path, root: Path) -> None:
    folder.mkdir()
    rows = [dict(sample_id=f"s{i}", repo_rel_path=f"s{i}.png", label=str(i),
                 truth_tier="gold_candidate") for i in range(3)]
    for row in rows:
        (root / row["repo_rel_path"]).write_bytes(b"x")
    (folder / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "p.json").write_text(json.dumps({
        "schema": "rush-split-plan/1", "area": AREA, "seed": 42, "development_only": True,
        "manifest": "m.jsonl", "validation_split": "validation", "fit_ids": ["s0"],
        "gate_ids": ["s1"], "validation_ids": ["s2"], "fingerprint": None}))


def _spent(usd):
    spend = Spend()
    spend.add(step=0, stage="start", role="judge", model_id=PANEL[0], cost_usd=usd)
    return spend


def _metrics(accuracy, recall, fpr):
    return dict(accuracy=accuracy, n=10, macro_recall=recall, macro_fpr=fpr)


def _stand_in(job, root):
    """Children are replaced by the records they would leave behind."""
    job.commands, job.codes, job.graph_cost, job.today = [], [0, 0], 2.5, 0.0
    # What the study itself cost is part of the day.
    job._spent_today = lambda: job.today + job.state["cost_usd_total"]

    def call(argv):
        job.commands.append(argv)
        no = sum(1 for _ in root.glob("data/*/*/"))
        if argv[2].endswith("run_experiment.py"):
            key = argv[argv.index("--experiment-id") + 1]
            spend = Spend()
            spend.add(step=0, stage="start", role="judge", model_id=PANEL[0], cost_usd=job.graph_cost)
            panel = dict(n=10, correct=9, undecided=1, recall=.9, fpr=.01)
            metrics = {PANEL[0]: _metrics(.8, .8, .02), "system": _metrics(1, 1, 0)}
            path = root / "data/experiments" / key / "experiment.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(
                area=AREA, status="completed", cost_usd_total=job.graph_cost, spend=spend.block(job.graph_cost),
                cycles=[dict(metrics=dict(test=metrics), validation_panel=panel,
                             start_readings=dict(readings=[dict(
                                 reading=2, metrics=metrics, validation_panel=panel,
                                 changed={PANEL[0]: 3, "system": 1})]))])))
            return job.codes[0]
        for api in run_study.DECISIONS:
            path = root / "data/zero-shot" / f"zs-{no}-{api[-1]}"
            path.mkdir(parents=True)
            (path / "calls.jsonl").write_text(json.dumps(
                dict(api=api, image_id="s1", truth="1", input_tokens=100, cached_tokens=None, cost_usd=.1)) + "\n")
            (path / "run.json").write_text(json.dumps(dict(
                run_id=path.name, area=AREA, api=api,
                scores=dict(validation=dict(plain_rule=dict(
                    n=10, right=7, unanswered=2, recall=.7, fpr=.03))))))
        return job.codes[1]

    job._call = call
    return job


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(run_study, "ROOT", tmp_path)
    monkeypatch.setenv("RUSH_CODE_COMMIT", "abc1234")
    monkeypatch.setattr(run_study.signal, "signal", lambda *_: None)
    _plan(tmp_path / "plans", tmp_path)
    daily_limit.save(tmp_path / "data", 4.0)
    study = dict(id="x", title="X", asks="?", steps=[
        dict(kind="graph", area=AREA, plan="p.json", title="judges", options=["--k-max", "0"]),
        dict(kind="direct", area=AREA, plan="p.json", title="decisions")])
    return _stand_in(run_study.Runner(study, plans=tmp_path / "plans", live=True), tmp_path)


RUN_FILES = {"graph": ("experiments", "experiment.json"), "final": ("final-readings", "final.json"),
             "tree": ("tree-experiments", "experiment.json")}


def _run_file(kind, argv):
    """Where a growth run or a final reading keeps its record. Its folder is made here."""
    folder, name = RUN_FILES[kind]
    key = argv[argv.index("--reading-id" if kind == "final" else "--experiment-id") + 1]
    path = run_study.ROOT / "data" / folder / key / name
    path.parent.mkdir(parents=True)
    return path


def _again(job, **change):
    """A new runner that goes on with the stopped record."""
    options = dict(plans=job.plans, live=True, resume=job.folder.name) | change
    return _stand_in(run_study.Runner(job.study, **options), run_study.ROOT)


def _record(job):
    return json.loads((job.folder / "study.json").read_text())


def test_steps_share_one_limit_one_record_and_one_table(runner):
    runner.check()
    assert runner.run() == 0
    state = _record(runner)
    assert state["status"] == "completed" and state["cost_usd_total"] == 2.7
    caps = [argv[argv.index("--max-cost-usd") + 1] for argv in runner.commands]
    assert caps == ["4.0000", "1.5000"]
    rows = {(r["reader"], r["reading"]): r for r in state["results"]}
    assert rows[PANEL[0], 1]["right"] == 8 and rows[PANEL[0], 2]["changed"] == 3
    # The panel counts ties as misses, unlike the per-run "system" score.
    assert rows["panel", 1]["right"] == 9 and rows["panel", 1]["recall"] == .9
    assert rows["decisions/gpt-6-luna", 1]["fpr"] == .03
    spend = {(r["role"], r["model_id"]): r["cost_usd"] for r in state["spend"]["rows"]}
    assert spend == {("judge", PANEL[0]): 2.5, ("router", "decisions/gpt-6-luna"): .1,
                     ("router", "decisions/gemini-decision-2"): .1}
    assert state["spend"]["unattributed_usd"] == 0
    assert all(len(s["manifest_sha256"]) == 64 for s in state["steps"])
    assert state["git_commit"] == "abc1234"
    assert {r["reader"] for r in state["steps"][1]["records"]} == set(run_study.DECISIONS)


@pytest.mark.parametrize("change,reason,started", [
    (dict(codes=[1, 0]), "step_failed", 1), (dict(graph_cost=3.99), "cost_cap", 1)])
def test_a_failed_step_or_a_spent_cap_ends_the_study(runner, change, reason, started):
    vars(runner).update(change)
    assert runner.run() == 1
    state = _record(runner)
    assert (state["status"], state["stop_reason"]) == ("stopped", reason)
    assert len(runner.commands) == started and state["steps"][1]["status"] == "waiting"
    assert state["cost_usd_total"] == runner.graph_cost


@pytest.mark.parametrize("kind, ending, reason", [
    ("graph", dict(status="stopped", stop_reason="cost_cap"), "cost_cap"),
    ("tree", dict(status="stopped_budget"), "cost_cap"), ("tree", dict(status="failed"), "step_failed"),
    ("final", dict(status="stopped", stop_reason="cost_cap"), "cost_cap")])
def test_a_step_that_ran_out_of_money_says_so(runner, monkeypatch, kind, ending, reason):
    """The site then shows the day's limit as the reason, and not a fault."""
    runner.study = {**runner.study, "steps": [
        {**step, "kind": kind, "policies": {}} for step in runner.study["steps"]]}
    ended = {**ending, "cycles": [], "spend": _spent(3.9).block(), "cost_usd_total": 3.9,
             "primary_reader": None, "comparisons": {}, "same_question_twice": {}, "results": []}
    monkeypatch.setattr(run_study, "_read", lambda _: ended)

    def call(argv):
        _run_file(kind, argv).write_text("{}")
        return 1

    runner._call = call
    assert runner.run() == 1 and runner.state["stop_reason"] == reason


def test_unanswered_images_do_not_fail_a_direct_reading(runner):
    runner.codes = [0, run_study.DIRECT_UNANSWERED]
    assert runner.run() == 0
    left_out = {(r["reader"], r["reading"]): r["unanswered"] for r in _record(runner)["results"]}
    assert left_out["decisions/gpt-6-luna", 1] == 2
    assert left_out[PANEL[0], 1] == 0 and left_out["panel", 2] == 1


def test_a_stopped_study_goes_on_at_the_step_that_stopped(runner):
    runner.check()
    runner.codes = [0, 1]
    assert runner.run() == 1
    before = _record(runner)
    second = _again(runner)
    second.check()
    assert second.run() == 0
    state = _record(runner)
    assert (state["study_id"], state["status"], state["stop_reason"]) == (
        before["study_id"], "completed", None)
    assert [len(state["resumed"]), state["resumed"][0]["git_commit"]] == [1, "abc1234"]
    # The judges' step stands. The other one had what was left after both tries.
    assert len(second.commands) == 1 and state["steps"][0] == before["steps"][0]
    assert second.commands[0][second.commands[0].index("--max-cost-usd") + 1] == "1.3000"
    first, = state["steps"][1]["earlier_tries"]
    assert first == {"stop_reason": "step_failed", **{key: before["steps"][1][key] for key in (
        "started_at", "finished_at", "records", "cost_usd", "spend")}}
    assert state["steps"][1]["records"] != first["records"]
    assert state["cost_usd_total"] == 2.9 == sum(r["cost_usd"] for r in state["spend"]["rows"])
    rows = [(r["step"], r["reader"], r["reading"]) for r in state["results"]]
    assert len(rows) == len(set(rows)) == 6


def test_a_final_reading_goes_on_from_its_first_try(runner):
    """What its first try had read is paid for, so the second one is told where that is."""
    runner.study["steps"] = [dict(kind="final", area=AREA, plan="p.json", title="a", policies={})]
    commands, endings = [], ["stopped", "stopped", "completed"]

    def call(argv):
        commands.append(argv)
        ending = endings.pop(0)
        _run_file("final", argv).write_text(json.dumps(dict(
            area=AREA, status=ending, stop_reason=None, cost_usd_total=.5, spend=_spent(.5).block(),
            primary_reader=PANEL[0], comparisons={}, same_question_twice={}, changed_on_second_reading={},
            results=[])))
        return ending == "stopped"

    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    for _ in range(3):
        job._spent_today, job._call = lambda: 0, call
        job.run()
        if endings:
            job = run_study.Runner(runner.study, plans=runner.plans, live=True, resume=job.folder.name)
    assert _record(job)["status"] == "completed" and _record(job)["cost_usd_total"] == 1.5
    ids = [argv[argv.index("--reading-id") + 1] for argv in commands]
    assert "--go-on-from" not in commands[0]
    assert [argv[argv.index("--go-on-from") + 1] for argv in commands[1:]] == ids[:2]


@pytest.mark.parametrize("primary, name, other", [(PANEL[0], "final", "readers_final"), (None, "readers_final", "final")])
def test_only_a_reading_with_a_verdict_can_lead_a_page(runner, primary, name, other):
    """The pages lead with the newest ``final``. Models that only read a tree test no learned rule for a judge."""
    luna = run_study.DECISIONS[0]
    runner.study["steps"] = [dict(kind="final", area=AREA, plan="p.json", title="a", policies={})]

    def call(argv):
        _run_file("final", argv).write_text(json.dumps(dict(
            area=AREA, status="completed", stop_reason=None, cost_usd_total=.5, spend=_spent(.5).block(),
            primary_reader=primary, comparisons={luna: {"tree against simple question": {"p": .5}}},
            same_question_twice={}, changed_on_second_reading={}, results=[])))
        return 0

    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    job._spent_today, job._call = lambda: 0, call
    assert job.run() == 0
    (step,) = _record(job)["steps"]
    assert other not in step and list(step[name]["other_comparisons"]) == [luna]


def test_a_study_says_how_many_images_share_a_request(monkeypatch, tmp_path):
    """The simple question, the graph and the final reading use one number. A tree's questions have a shape of
    their own, and the tree is told the number for what the first answers settle."""
    listed = {"growth_options": {"graph": [], "tree": []}, "studies": [
        {"id": name, **extra, "steps": [{"kind": kind, "area": AREA, "plan": "p.json"}
                                        for kind in ("judges", "graph", "tree", "final")]}
        for name, extra in (("ten", {}), ("one", {"per_request": 1}))]}
    (tmp_path / "studies.json").write_text(json.dumps(listed))
    files, common = (Path("p"), Path("m")), dict(budget=1, live=False)
    for name, n in (("ten", "10"), ("one", "1")):
        judges, graph, tree, last = run_study.load_study(name, tmp_path / "studies.json")["steps"]
        argv = run_study.graph_command(graph, *files, key="k", archives=[], **common)
        assert argv.count("--batch-size") == 1 and argv[argv.index("--batch-size") + 1] == n
        argv = run_study.final_command(last, *files, key="k", policies={}, tune=[], **common)
        assert argv[argv.index("--per-request") + 1] == n
        argv = run_study.tree_command(tree, *files, key="k", evidence=[], start=[], **common)
        assert argv[argv.index("--per-request") + 1] == n and "--question-shape" not in argv
        assert run_study._per_request(judges) == int(n)


def test_a_study_that_grows_in_another_way_has_growth_options_of_its_own(tmp_path):
    steps = [{"kind": kind, "id": kind, "area": AREA, "plan": "p.json", "options": ["--batch-n", "100"]}
             for kind in ("graph", "tree")]
    own = {"graph": ["--themes"], "tree": ["--question-shape", "alone"]}
    (tmp_path / "studies.json").write_text(json.dumps({
        "growth_options": {"graph": ["--writers", "12"], "tree": ["--writers", "12"]},
        "studies": [{"id": "usual", "steps": steps}, {"id": "own", "growth_options": own, "steps": steps}]}))
    options = {key: [step["options"] for step in run_study.load_study(key, tmp_path / "studies.json")["steps"]]
               for key in ("usual", "own")}
    assert options == {"usual": [["--writers", "12", "--batch-n", "100"]] * 2,
                       "own": [["--themes", "--batch-n", "100"], ["--question-shape", "alone", "--batch-n", "100"]]}


def test_rows_from_before_they_named_their_step_stand(runner):
    runner.codes = [0, 1]
    runner.run()
    state = _record(runner)
    state["results"] = [{k: v for k, v in r.items() if k != "step"}
                        for r in state["results"] if r["step"] == 0]
    (runner.folder / "study.json").write_text(json.dumps(state))
    assert _again(runner).run() == 0
    assert [r.get("step") for r in _record(runner)["results"]] == [None] * 4 + [1, 1]


def test_only_a_stopped_record_of_the_same_study_and_images_goes_on(runner, tmp_path):
    runner.check()
    assert runner.run() == 0
    with pytest.raises(ValueError, match="not a stopped record"):
        _again(runner)
    state = _record(runner)
    state["status"] = "stopped"
    (runner.folder / "study.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="not a stopped record"):
        _again(runner, live=False)
    with (tmp_path / "plans/m.jsonl").open("a") as manifest:
        manifest.write("\n".join([json.dumps(dict(sample_id="s9", repo_rel_path="s0.png"))]) + "\n")
    with pytest.raises(ValueError, match="has changed"):
        _again(runner).check()


def test_a_missing_image_is_found_before_any_call(runner, tmp_path):
    (tmp_path / "s1.png").unlink()
    with pytest.raises(ValueError, match="1 image"):
        runner.check()
    assert not runner.commands


def test_what_other_runs_cost_today_counts(runner):
    runner.today = 1.25
    assert runner.run() == 0
    caps = [argv[argv.index("--max-cost-usd") + 1] for argv in runner.commands]
    assert caps == ["2.7500", "0.2500"]


def test_a_study_can_have_a_limit_of_its_own(runner):
    """What the owner allows for one study holds, however much the day has left."""
    job = _stand_in(run_study.Runner({**runner.study, "max_usd": 2.6}, plans=runner.plans, live=True), run_study.ROOT)
    assert job.run() == 0
    assert [argv[argv.index("--max-cost-usd") + 1] for argv in job.commands] == ["2.6000", "0.1000"]
    assert _record(job)["max_usd"] == 2.6


def test_a_step_can_have_a_limit_of_its_own_and_the_study_can_leave_less(runner):
    study = {**runner.study, "max_usd": 3}
    for step in study["steps"]:
        step["max_usd"] = 2.55
    job = _stand_in(run_study.Runner(study, plans=runner.plans, live=True), run_study.ROOT)
    assert job.run() == 0
    assert [argv[argv.index("--max-cost-usd") + 1] for argv in job.commands] == ["2.5500", "0.5000"]


def test_a_step_on_our_own_card_goes_on_when_the_money_is_used_up(runner, monkeypatch):
    """The day's limit is about money, and this costs none."""
    monkeypatch.setattr(run_study, "WATCH_S", .01)
    ours, free = "local/qwen4-35b-a3b", dict(kind="judges", area=AREA, plan="p.json", title="free")
    study = {**runner.study, "steps": [free | dict(models=[ours]), free | dict(models=[ours, PANEL[0]])]}
    job, budgets = run_study.Runner(study, plans=runner.plans, live=True), []
    job._spent_today = lambda: 9.0

    def judges(step, budget, record):
        time.sleep(.1)      # Long enough for the watch to look at the day.
        budgets.append(budget)

    job._judges = judges
    assert job.run() == 1 and budgets == [run_study.MIN_STEP_USD]
    state = _record(job)
    assert state["stop_reason"] == "cost_cap" and [s["status"] for s in state["steps"]] == ["completed", "waiting"]


def test_the_limit_of_the_day_stops_a_step_that_runs(runner, monkeypatch):
    """Another study can use up what was left when this step began."""
    monkeypatch.setattr(run_study, "WATCH_S", .01)
    monkeypatch.setattr(run_study, "graph_command", lambda *_, **__: [
        sys.executable, "-c", "import time; print('on', flush=True); time.sleep(60)"])
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    spent = iter([1.0, 1.0, 3.99])
    job._spent_today = lambda: next(spent, 4.0)
    began = time.monotonic()
    assert job.run() == 1 and time.monotonic() - began < 30
    state = _record(job)
    assert (state["status"], state["stop_reason"]) == ("stopped", "cost_cap")
    assert [step["status"] for step in state["steps"]] == ["stopped", "waiting"]


@pytest.mark.parametrize("readings, reason", [
    ([1.0, 1.0, OSError("busy"), 4.0], "cost_cap"),     # one unreadable moment
    ([1.0, 1.0, OSError("gone")], "step_failed")])      # never readable again
def test_the_limit_of_the_day_survives_a_record_that_cannot_be_read(runner, monkeypatch, readings, reason):
    monkeypatch.setattr(run_study, "WATCH_S", .01)
    monkeypatch.setattr(run_study, "graph_command", lambda *_, **__: [
        sys.executable, "-c", "import time; print('on', flush=True); time.sleep(60)"])
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)

    def spent():
        value = readings.pop(0) if len(readings) > 1 else readings[0]
        if isinstance(value, Exception):
            raise value
        return value

    job._spent_today = spent
    began = time.monotonic()
    assert job.run() == 1 and time.monotonic() - began < 30
    assert _record(job)["stop_reason"] == reason


def test_a_study_that_has_used_up_the_day_asks_no_judge_again(runner, monkeypatch):
    runner.study["steps"] = [dict(kind="judges", area=AREA, plan="p.json", title="a", models=PANEL[:1])]
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    job.at_limit = True
    began = time.monotonic()
    assert job.run() == 1 and time.monotonic() - began < 5
    assert _record(job)["stop_reason"] == "cost_cap"


def test_a_direct_reading_of_another_area_is_not_mine(tmp_path):
    """Two areas can name their images alike, so the label has to fit too."""
    for name, call in (("zs-1", dict(image_id="a", truth="1")), ("zs-2", dict(image_id="mine", truth="1")),
                       ("zs-3", dict(image_id="mine", truth="1")), ("zs-4", None),
                       ("zs-5", dict(image_id="mine", truth="real"))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "calls.jsonl").write_text("" if call is None else json.dumps(call) + "\n")
    assert [p.name for p in direct_runs(tmp_path, before={"zs-2"}, truth={"mine": "1"})] == ["zs-3"]


def test_a_day_starts_at_midnight_on_this_computer(runner, monkeypatch):
    asked = []
    monkeypatch.setattr(run_study, "spent_since", lambda *args: asked.append(args) or _spent(1.5))
    assert run_study.Runner._spent_today(runner) == 1.5
    folder, start = asked[0]
    assert folder == run_study.ROOT / "data" and start.utcoffset() is not None
    assert (start.hour, start.minute) == (0, 0) and start <= datetime.now(timezone.utc)


def test_a_day_is_added_up_from_the_folders_of_its_runs(tmp_path):
    def save(path, *rows):
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    judge = dict(model_id=PANEL[0], batch_id="b", cost_usd=1.0)
    save(tmp_path / "runs/20261222T075959-aa/costs.jsonl", judge)
    save(tmp_path / "runs/20261222T080000-bb/costs.jsonl", judge)
    # A graph run's judge passes have folders of their own.
    save(tmp_path / "experiments/exp-20261222T090000-cc/costs.jsonl",
         dict(image_id="k1-drafter-1", model_id="d", cost_usd=.5), dict(image_id="i", cost_usd=9))
    save(tmp_path / "tree-experiments/texp-20261222T100000-dd/calls.jsonl",
         dict(phase="fit", k=1, model_id="r", cost_usd=.25))
    save(tmp_path / "zero-shot/zs-20261222T110000-ee/calls.jsonl", dict(api="z", cost_usd=.125))
    # A final reading asks the questions of a tree for pairs by itself.
    save(tmp_path / "final-readings/final-20261222T120000-ff/calls.jsonl",
         dict(phase="gate", stage="final", k=0, model_id="r", cost_usd=.0625))
    midnight = datetime(2026, 12, 22, tzinfo=timezone(timedelta(hours=-8)))
    spend = spent_since(tmp_path, midnight)
    assert spend.split_usd == 1.9375
    assert {row["role"] for row in spend.block()["rows"]} == {"judge", "drafter", "router"}


def test_a_count_that_is_kept_reads_only_what_is_new_and_agrees_with_a_whole_one(tmp_path, monkeypatch):
    midnight = datetime(2026, 12, 22, tzinfo=timezone.utc)
    tree, graph, judge, older = (tmp_path / name for name in (
        "tree-experiments/texp-20261222T100000-aa/calls.jsonl", "experiments/exp-20261222T100000-bb/costs.jsonl",
        "runs/20261222T100000-cc/costs.jsonl", "tree-experiments/texp-20261221T230000-dd/calls.jsonl"))

    def write(path, *rows, end="\n"):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as fh:
            fh.write("\n".join(json.dumps(row) for row in rows) + end)

    # An older log without a stage: the second question about the same image is a recheck.
    gate = dict(phase="gate", k=2, model_id="r", image_id="i", question_ids=["q"], cost_usd=.5)
    write(tree, gate)
    write(graph, dict(image_id="k1-drafter-1", model_id="d", cost_usd=.25))
    write(judge, dict(model_id="j", batch_id="b", cost_usd=1.0))
    write(older, dict(phase="fit", k=1, model_id="r", cost_usd=8, recorded_at="2026-12-21T23:59:59Z"))
    count = SpendCount(tmp_path, midnight)

    def agrees():
        assert (now := count.now().block()) == spent_since(tmp_path, midnight).block()
        return now["total_usd"]

    assert agrees() == 1.75 == agrees()
    write(tree, gate, dict(phase="fit", k=None, model_id="r", cost_usd=.125))
    write(judge, dict(model_id="j", batch_id="b", cost_usd=1.0))
    write(older, dict(phase="fit", k=1, model_id="r", cost_usd=2, recorded_at="2026-12-22T00:00:01Z"))
    assert agrees() == 5.375
    assert {row["stage"] for row in count.now().block()["rows"] if row["model_id"] == "r"} == {"validation", "recheck", "training"}
    # Half a line waits until the rest is there.
    line = json.dumps(dict(phase="fit", k=1, model_id="r", cost_usd=1))
    with tree.open("a") as fh:
        fh.write(line[:20])
    assert count.now().split_usd == 5.375
    with tree.open("a") as fh:
        fh.write(line[20:] + "\n")
    assert agrees() == 6.375
    # The pass has ended: its summary takes the place of the ledger.
    (judge.parent / "run_manifest.json").write_text(json.dumps(dict(
        finished_at="now", cost=dict(per_model={"j": dict(total_cost_usd=3.0, physical_requests=2)}))))
    assert agrees() == 7.375
    # What was read once is not read again.
    monkeypatch.setattr(spend_module, "judge_rows", None)
    read = []
    monkeypatch.setattr(spend_module._Log, "new_rows", lambda self, path: read.append(path) or iter(()))
    assert count.now().split_usd == 7.375 and not read


def test_a_run_over_midnight_counts_each_call_on_its_own_day(tmp_path):
    midnight = datetime(2026, 12, 22, tzinfo=timezone(timedelta(hours=-8)))
    tree = dict(phase="fit", k=1, model_id="r")
    logs = {"runs/20261222T075000-aa/costs.jsonl": dict(model_id=PANEL[0], batch_id="b"),
            "experiments/exp-20261222T010000-bb/costs.jsonl": dict(image_id="k1-drafter-1", model_id="d"),
            "tree-experiments/texp-20261222T020000-cc/calls.jsonl": tree,
            "tree-forests/fexp-20261222T020000-dd/trees/t1/calls.jsonl": tree,
            "zero-shot/zs-20261222T075900-ee/calls.jsonl": dict(api="z"),
            "final-readings/final-20261222T020000-ff/calls.jsonl": tree}
    for name, call in logs.items():
        path, at = tmp_path / name, "at" if "api" in call else "recorded_at"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps({**call, "cost_usd": usd, at: time}) + "\n" for usd, time in (
            (1.0, "2026-12-22T07:59:59Z"), (.25, "2026-12-22T08:00:00.5+00:00"))))
    assert spent_since(tmp_path, midnight).split_usd == .25 * len(logs)
    # A log that has not changed since midnight is not even read.
    for name in logs:
        os.utime(tmp_path / name, (0, midnight.timestamp() - 1))
    assert spent_since(tmp_path, midnight).split_usd == 0


def test_growth_steps_hand_their_answers_on(runner, tmp_path, monkeypatch):
    """The tree starts from the judges' answers, and the final reading gets both policies."""
    runner.study["steps"] = [
        dict(kind="judges", id="start", area=AREA, plan="p.json", title="a", models=PANEL[:1]),
        dict(kind="graph", id="graph", area=AREA, plan="p.json", title="b", options=["--draft-attempts", "3"]),
        dict(kind="tree", id="tree", area=AREA, plan="p.json", title="c", start="start", models=PANEL[:1]),
        dict(kind="final", area=AREA, plan="p.json", title="d", group="Rule 1", tune="start",
             policies={"graph": "graph", "tree": "tree", "earlier tree": "texp-1"}, options=["--readings", "5"])]
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    job._spent_today = lambda: 0
    commands = []

    def value(argv, flag):
        return [argv[i + 1] for i, x in enumerate(argv) if x == flag]

    def vote_file(run_id, image_id):
        path = tmp_path / "data/runs" / run_id / "label_votes.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(image_id=image_id, model_id=PANEL[0], labeler_id=PANEL[0],
                                        label="3")) + "\n")

    def cycle(k, status, right):
        return dict(k=k, status=status, test_run_id="graph-start", metrics=dict(
            test={PANEL[0]: _metrics(right, right, .1), "system": _metrics(right, right, .1)}))

    def call(argv):
        name = Path(argv[2]).name
        commands.append(argv)
        spend = _spent(.5).block()
        state = dict(area=AREA, status="completed", spend=spend, cost_usd_total=.5,
                     cycles=[cycle(0, "baseline", .5), cycle(1, "accepted", .7), cycle(2, "skipped", .7)])
        if name == "run_bulk_labeling.py":
            vote_file(value(argv, "--run-id")[0], value(argv, "--sample-ids")[0])
        elif name == "run_experiment.py":
            # The record names the run while it is still going.
            running, = [s for s in _record(job)["steps"] if s["status"] == "running"]
            assert running["run_id"] == value(argv, "--experiment-id")[0]
            path = tmp_path / "data/experiments" / running["run_id"] / "experiment.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(state))
        elif name == "run_tree_experiment.py":
            path = tmp_path / "data/tree-experiments" / value(argv, "--experiment-id")[0]
            path.mkdir(parents=True)
            (path / "experiment.json").write_text(json.dumps({
                **state, "base_tree": dict(n_questions=1, n_leaves=2, max_depth=1),
                "current_tree": dict(n_questions=3, n_leaves=4, max_depth=3),
                "grown_tree": dict(n_questions=5, n_leaves=6, max_depth=4),
                "growth_stopped": "All 2 iterations ran."}))
        else:
            path = _run_file("final", argv)
            row = dict(reader=PANEL[0], n=10, missing=1, recall=.6, fpr=.1, readings=5,
                       recall_range=[.3, .8], fpr_range=[0, .4], same_every_time=8)
            path.write_text(json.dumps(dict(
                area=AREA, status="completed", cost_usd_total=.5, spend=spend, primary_reader=PANEL[0], policies=[],
                verdicts={"graph against tree": {"verdict": "better"}}, cutoff=None,
                against_asked_twice={"graph": {"verdict": "no answer"}},
                same_question_twice={PANEL[0]: {"p": .4}},
                comparisons={PANEL[0]: {"graph against tree": {"fixed": 3}}, PANEL[1]: {},
                             run_study.DECISIONS[0]: {"tree against simple question": {"fixed": 1}}},
                changed_on_second_reading={PANEL[0]: 4}, results=[
                    {**row, "policy": "simple question", "right": 6},
                    {**row, "policy": "simple question, second reading", "right": 5},
                    {**row, "policy": "graph", "right": 9}])))
        return 0

    monkeypatch.setattr(job, "_call", call)
    with pytest.raises(ValueError, match="texp-1 is not here"):
        job.check()
    earlier = tmp_path / "data/tree-experiments/texp-1/experiment.json"
    earlier.parent.mkdir(parents=True)
    earlier.write_text("{}")
    job.check()
    assert job.run() == 0
    state, (*first, graph, tree, last) = _record(job), commands
    # Training and validation images are read in runs of their own.
    assert [value(argv, "--sample-ids") for argv in first] == [["s0"], ["s1"]] or [
        value(argv, "--sample-ids") for argv in first] == [["s1"], ["s0"]]
    runs = {r["images"]: r["id"] for r in state["steps"][0]["records"]}
    assert {Path(p).parent.name for p in value(tree, "--root-answers")} == set(runs.values())
    # The drafter hears about training images only.
    assert [Path(p).parent.name for p in value(tree, "--judge-evidence")] == [runs["training"]]
    assert value(last, "--policy") == [f"graph={state['steps'][1]['run_id']}",
                                       f"tree={state['steps'][2]['run_id']}", "earlier tree=texp-1"]
    assert [step["records"][0]["id"] for step in state["steps"][1:3]] == [
        step["run_id"] for step in state["steps"][1:3]]
    assert [Path(p).parent.name for p in value(last, "--tune-votes")] == [runs["training"]]
    # A step's own setting wins over the site's standard one.
    from scripts.run_experiment import parse_args
    assert parse_args(graph[3:]).draft_attempts == 3
    growth = state["steps"][1]["growth"]
    assert (growth["steps"], growth["kept"]) == (2, 1) and "depth" not in growth
    assert growth["before"][PANEL[0]]["right"] == 5 and growth["after"][PANEL[0]]["right"] == 7
    assert "panel" not in growth["after"]
    # A tree counts the questions it kept, and says how deep it got and why it ended.
    growth = state["steps"][2]["growth"]
    assert [growth[key] for key in ("kept", "depth", "leaves", "stopped", "grown")] == [
        2, 3, 4, "All 2 iterations ran.", {"kept": 4, "depth": 4}]
    assert state["steps"][3]["final"]["verdicts"]["graph against tree"]["verdict"] == "better"
    assert state["steps"][3]["final"]["comparisons"] == {"graph against tree": {"fixed": 3}}
    assert state["steps"][3]["final"]["other_comparisons"] == {
        run_study.DECISIONS[0]: {"tree against simple question": {"fixed": 1}}}
    assert state["steps"][3]["final"]["same_question_twice"] == {"p": .4}
    assert value(last, "--readings") == ["5"]
    assert state["steps"][3]["final"]["against_asked_twice"]["graph"]["verdict"] == "no answer"
    assert {(r["readings"], r["same_every_time"], *r["fpr_range"]) for r in state["results"]} == {(5, 8, 0, .4)}
    rows = [(r["policy"], r["reading"], r["changed"]) for r in state["results"]]
    assert rows == [("simple question", 1, None), ("simple question", 2, 4), ("graph", 1, None)]
    assert {(r["images"], r["group"], r["step"], r["unanswered"]) for r in state["results"]} == {
        ("final", "Rule 1", 3, 1)}


@pytest.mark.parametrize("kind, folder, flags", [
    ("tree", "tree-experiments", {"--root-answers-again": (2, 3)}),
    ("graph", "experiments", {"--start-answers": (1, 2, 3)})])
def test_what_grows_gets_the_answers_of_every_reading(runner, monkeypatch, kind, folder, flags):
    """One step reads the simple question three times. The tree or the graph gets each reading as its own set."""
    runner.study["steps"] = [
        dict(kind="judges", id="start", area=AREA, plan="p.json", title="a", models=PANEL[:1], readings=3),
        dict(kind=kind, area=AREA, plan="p.json", title="b", models=PANEL[:1], start="start")]
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    job._spent_today = lambda: 0
    asked, grown, lock = [], [], threading.Lock()

    def ask(run, root, *, ids, into, concurrency, **options):
        with lock:
            asked.append((*ids, concurrency))
            into.run_ids = [f"reading-{len(asked)}"]
        path = root / "data/runs" / into.run_ids[0] / "label_votes.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("{}\n")
        into.missing, into.spend = {PANEL[0]: []}, _spent(.5)
        run([])

    def grow(argv):
        if "--experiment-id" not in argv:
            return 0                    # A judges' reading.
        grown.append(argv)
        path = run_study.ROOT / "data" / folder / argv[argv.index("--experiment-id") + 1]
        path.mkdir(parents=True)
        (path / "experiment.json").write_text(json.dumps(dict(
            area=AREA, status="completed", spend=_spent(.25).block(), cost_usd_total=.25, cycles=[])))
        return 0

    monkeypatch.setattr(run_study.judge_pass, "ask", ask)
    monkeypatch.setattr(job, "_call", grow)
    assert job.run() == 0
    # The first reading of both sets, then the others. They share the open requests of two runs.
    assert sorted(asked[:2]) == [("s0", 24), ("s1", 24)]
    assert sorted(asked[2:]) == [("s0", 12)] * 2 + [("s1", 12)] * 2
    first = _record(job)["steps"][0]
    where = {(r["reading"], r["images"]): r["id"] for r in first["records"]}
    assert set(where) == {(n, name) for n in (1, 2, 3) for name in ("training", "validation")}
    assert first["cost_usd"] == 3 and _record(job)["cost_usd_total"] == 3.25
    assert {(r["stage"], r["cost_usd"]) for r in first["spend"]["rows"]} == {("start", 3)}
    (argv,) = grown
    for flag, readings in flags.items():
        at = [i for i, x in enumerate(argv) if x == flag]
        assert [{Path(p).parent.name for p in argv[i + 1:i + 3]} for i in at] == [
            {where[n, "training"], where[n, "validation"]} for n in readings]
    if kind == "tree":
        assert Path(argv[argv.index("--judge-evidence") + 1]).parent.name == where[1, "training"]


def test_a_tree_can_start_from_a_graph_that_grew_earlier(runner, tmp_path, monkeypatch):
    runner.study["steps"] = [
        dict(kind="judges", id="start", area=AREA, plan="p.json", title="a", models=PANEL[:1], policy=EARLIER),
        dict(kind="tree", id="tree", area=AREA, plan="p.json", title="b", models=PANEL[:1], start="start")]
    record = tmp_path / "data/experiments" / EARLIER / "experiment.json"
    record.parent.mkdir(parents=True)

    def grown(**state):
        record.write_text(json.dumps(dict(area=AREA, status="completed", current_version="v1.1") | state))

    graphs = tmp_path / "policy-graph" / AREA
    empty = Path(run_study.__file__).parents[1] / "policy-graph" / AREA / "v0.0"
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    job._spent_today, commands = (lambda: 0), []
    # The graph has ended, its version is saved, and it has learned something. Else no call is made.
    grown()
    with pytest.raises(FileNotFoundError, match="v1.1"):
        job.check()
    shutil.copytree(empty, graphs / "v1.1")
    with pytest.raises(ValueError, match="kept no rule"):
        job.check()
    files, _, _ = RuleWriter(AREA).parse(json.dumps(dict(
        summary="Eights.", title="Eights", rule="Favor 8 for two loops.", favors="8")), base_dir=graphs / "v1.1")
    for name, text in files.items():
        (graphs / "v1.1" / name).write_text(text)
    grown(status="running")
    with pytest.raises(ValueError, match="not a finished run"):
        job.check()
    grown()
    job.check()

    def call(argv):
        commands.append(argv)
        if argv[2].endswith("run_tree_experiment.py"):
            _run_file("tree", argv).write_text(json.dumps(dict(
                area=AREA, status="completed", spend=_spent(.25).block(), cost_usd_total=.25, cycles=[])))
        else:
            path = tmp_path / "data/runs" / argv[argv.index("--run-id") + 1] / "label_votes.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(image_id=argv[argv.index("--sample-ids") + 1], model_id=PANEL[0],
                                            labeler_id=PANEL[0], label="3")) + "\n")
        return 0

    monkeypatch.setattr(job, "_call", call)
    assert job.run() == 0
    *judges, tree = commands
    assert [c[c.index("--policy-version") + 1] for c in judges] == ["v1.1"] * 2
    assert tree[tree.index("--start-policy") + 1] == EARLIER
    assert [step.get("policy") for step in _record(job)["steps"]] == [EARLIER, None]


def test_a_study_can_use_the_answers_of_earlier_ones(runner, tmp_path, monkeypatch):
    """A tree starts from one judge's answers and may use a second one's. Both have been paid for before."""
    def step(kind, name, **more):
        return dict(kind=kind, id=name, area=AREA, plan="p.json", title=name, **more)

    grown = dict(policies={"tree": "tree"}, tune="start")
    studies = {name: dict(id=name, title=name, asks="?", steps=steps) for name, steps in dict(
        first=[step("judges", "start", models=PANEL[:1], readings=2),
               step("tree", "tree", models=PANEL[:1], start="start"), step("final", "final", **grown)],
        second=[step("judges", "again", models=PANEL[1:2])],
        both=[step("tree", "tree", models=PANEL[:1], start="first/start", second_reader="second/again"),
              step("final", "final", **grown | dict(tune="first/start", answers_from="first/final"))]).items()}
    monkeypatch.setattr(run_study, "load_study", studies.__getitem__)
    commands = []

    def ask(run, root, *, ids, into, **options):
        into.run_ids = [f"{options['models'][0].split('/')[0]}-{ids[0]}-{len(list(root.glob('data/runs/*')))}"]
        path = root / "data/runs" / into.run_ids[0] / "label_votes.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("{}\n")
        into.missing, into.spend = {options["models"][0]: []}, _spent(.5)
        run([])

    def call(argv):
        if len(argv) < 3:
            return 0                    # A judges' reading.
        kind = "tree" if argv[2].endswith("run_tree_experiment.py") else "final"
        commands.append(argv)
        _run_file(kind, argv).write_text(json.dumps(dict(
            area=AREA, status="completed", spend=_spent(.25).block(), cost_usd_total=.25, cycles=[], results=[],
            primary_reader=PANEL[0], policies=[], cutoff=None, verdicts={}, comparisons={},
            same_question_twice={}, changed_on_second_reading={})))
        return 0

    monkeypatch.setattr(run_study.judge_pass, "ask", ask)

    def job(name, **options):
        made = run_study.Runner(studies[name], plans=runner.plans, **{"live": True} | options)
        made._spent_today, made._call = (lambda: 0), call
        return made

    with pytest.raises(ValueError, match="no study here has completed first/start"):
        job("both").check()
    done = {}
    for name in ("first", "second", "both"):
        made = job(name)
        made.check()
        assert made.run() == 0
        done[name] = _record(made)
    start, tree, final = done["first"]["steps"]
    *_, grow, last = commands

    def named(argv, flag):
        return [Path(argv[i + 1]).parent.name for i, x in enumerate(argv) if x == flag]

    runs = {(r["reading"], r["images"]): r["id"] for r in start["records"]}
    assert set(named(grow, "--root-answers")) == {runs[1, "training"], runs[1, "validation"]}
    assert named(grow, "--judge-evidence") == named(last, "--tune-votes") == [runs[1, "training"]]
    assert set(named(grow, "--second-reader-votes")) == {r["id"] for r in done["second"]["steps"][0]["records"]}
    assert last[last.index("--answers-from") + 1] == final["records"][0]["id"]
    # Its own tree is read, and its record says whose answers it used.
    mine = done["both"]["steps"]
    assert f"tree={mine[0]['run_id']}" in last and mine[0]["run_id"] != tree["run_id"]
    assert mine[0]["answers_of"] == {"start": f"{done['first']['study_id']}: start",
                                     "second_reader": f"{done['second']['study_id']}: again"}
    assert set(mine[1]["answers_of"]) == {"tune", "answers_from"}
    # The newest completed study counts. Answers about other images are of no use.
    newer = done["second"] | {"study_id": "study-29991223T000000-aaaaaa"}
    path = tmp_path / "data/studies" / newer["study_id"] / "study.json"
    path.parent.mkdir()
    path.write_text(json.dumps(newer))
    assert run_study.earlier_step("second/again", live=True)["study_id"] == newer["study_id"]
    with pytest.raises(ValueError, match="no study here has completed"):
        run_study.earlier_step("second/again", live=False)
    manifest = runner.plans / "m.jsonl"
    manifest.write_text(manifest.read_text().replace('"label": "1"', '"label": "7"'))
    with pytest.raises(ValueError, match="answered about other images"):
        job("both").check()


def test_a_first_reading_without_any_answer_ends_the_step(runner, monkeypatch):
    runner.study["steps"] = [dict(kind="judges", id="start", area=AREA, plan="p.json", title="a",
                                  models=PANEL[:1], readings=3)]
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    job._spent_today, asked = (lambda: 0), []

    def ask(*_, ids, into, **options):
        asked.append(ids)
        into.run_ids, into.missing, into.spend = [f"r{len(asked)}"], {PANEL[0]: list(ids)}, _spent(.5)

    monkeypatch.setattr(run_study.judge_pass, "ask", ask)
    assert job.run() != 0
    assert len(asked) == 2 and _record(job)["cost_usd_total"] == 1


def test_first_answers_in_batches_are_all_sent_at_once(runner, monkeypatch):
    claude = [judge for judge in PANEL if judge.startswith("anthropic/")]
    step = dict(kind="judges", id="start", area=AREA, plan="p.json", title="a", models=claude, readings=3,
                half_price=True)
    runner.study["steps"] = [step]
    together, asked = threading.Barrier(6, timeout=20), []

    def ask(*_, ids, into, paid, **options):
        together.wait()
        asked.append(paid)
        into.run_ids, into.missing, into.spend = [f"r{len(asked)}"], {}, _spent(.5)

    monkeypatch.setattr(run_study.judge_pass, "ask", ask)
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    job._spent_today = lambda: 0
    assert job.run() == 0 and asked == [["--live", "--allow-spend", judge_pass.HALF_PRICE]] * 6
    # They go out before one has shown its price, so all of them have to fit into the day.
    monkeypatch.setattr(run_study.judge_pass, "half_price_usd", lambda models, images: 1e6)
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    job._spent_today = lambda: 0
    assert job.run() != 0 and len(asked) == 6 and _record(job)["stop_reason"] == "cost_cap"
    step["models"] = PANEL
    with pytest.raises(ValueError, match="only Claude"):
        run_study.Runner(runner.study, plans=runner.plans, live=True).check()


def _pair(runner, call):
    """A graph and a tree that grow at the same time, then a last step."""
    steps = [dict(kind=kind, id=kind, area=AREA, plan="p.json", title=kind, models=PANEL[:1])
             for kind in ("graph", "tree")]
    steps[1]["side_by_side"] = True
    runner.study["steps"] = [*steps, dict(kind="final", area=AREA, plan="p.json", title="last",
                                          policies=dict(graph="graph", tree="tree"))]
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    job._spent_today = lambda: 0
    job._call = lambda argv: call(job, argv)
    return job


def _finished_growth(argv, **state):
    kind = "tree" if argv[2].endswith("run_tree_experiment.py") else "graph"
    _run_file(kind, argv).write_text(json.dumps(dict(
        dict(area=AREA, status="completed", spend=_spent(.25).block(), cost_usd_total=.25, cycles=[]), **state)))


def test_two_steps_side_by_side_run_at_the_same_time(runner):
    both = threading.Barrier(2, timeout=20)
    begun = []

    def call(job, argv):
        begun.append(Path(argv[2]).name)
        if len(begun) == 3:
            raise run_study.StudyStopped("canceled")
        both.wait()                     # Neither gets on before the other has started.
        assert [s["status"] for s in _record(job)["steps"]] == ["running", "running", "waiting"]
        both.wait()                     # Nor before the other has seen both running.
        _finished_growth(argv)
        return 0

    job = _pair(runner, call)
    assert job.run() == 1
    state = _record(job)
    assert set(begun[:2]) == {"run_experiment.py", "run_tree_experiment.py"} and begun[2] == "run_final_reading.py"
    assert [s["status"] for s in state["steps"]] == ["completed", "completed", "stopped"]
    assert state["cost_usd_total"] == .5 and state["steps"][1]["side_by_side"]


def test_when_one_of_two_fails_the_other_one_is_finished_first(runner):
    failed = threading.Event()

    def call(job, argv):
        if argv[2].endswith("run_experiment.py"):
            _finished_growth(argv, status="failed")
            failed.set()
            return 1
        assert failed.wait(20)
        _finished_growth(argv)
        return 0

    job = _pair(runner, call)
    assert job.run() == 1
    state = _record(job)
    assert [s["status"] for s in state["steps"]] == ["stopped", "completed", "waiting"]
    assert (state["status"], state["stop_reason"]) == ("stopped", "step_failed")
    # Going on runs only the one that failed, and what comes after both.
    commands = []

    def rest(argv):
        commands.append(Path(argv[2]).name)
        if len(commands) == 2:
            raise run_study.StudyStopped("canceled")
        _finished_growth(argv)
        return 0

    again = run_study.Runner(job.study, plans=job.plans, live=True, resume=job.folder.name)
    again._spent_today, again._call = (lambda: 0), rest
    again.run()
    assert commands == ["run_experiment.py", "run_final_reading.py"]


@pytest.mark.parametrize("written", [True, False])
def test_growth_can_be_ended_by_hand(runner, capsys, written):
    """What a stopped graph or tree had kept goes on to the final reading, as long as it is all there."""
    def call(job, argv):
        kind = "tree" if argv[2].endswith("run_tree_experiment.py") else "graph"
        _finished_growth(argv, status="stopped", cycles=[
            dict(k=0, status="baseline", metrics=dict(test={})), dict(k=1, status="stopped", metrics=dict(test={}))])
        if kind == "tree" and written:
            path, = (run_study.ROOT / "data/tree-experiments").glob("*/experiment.json")
            path.with_name("tree.final.json").write_text("{}")
        return 1

    job = _pair(runner, call)
    assert job.run() == 1 and [s["status"] for s in _record(job)["steps"]] == ["stopped", "stopped", "waiting"]
    before = _record(job)
    assert run_study.main(["--end-growth", job.folder.name]) == (0 if written else 2)
    after = _record(job)
    if not written:
        assert after == before and "before it could write its last tree" in capsys.readouterr().err
        return
    assert [s["status"] for s in after["steps"]] == ["completed", "completed", "waiting"]
    assert {s["growth_ended"]["in_step"] for s in after["steps"][:2]} == {1}
    assert [s["cost_usd"] for s in after["steps"]] == [s["cost_usd"] for s in before["steps"]]
    for path in (run_study.ROOT / "data").glob("*experiments/*/experiment.json"):
        assert json.loads(path.read_text())["growth_stopped"].startswith("Growth was ended by hand in iteration 1,")
    # The study goes on with the step after them, and there is nothing left to end.
    commands = []

    def last(argv):
        commands.append(argv)
        raise run_study.StudyStopped("canceled")

    again = run_study.Runner(job.study, plans=job.plans, live=True, resume=job.folder.name)
    again._spent_today, again._call = (lambda: 0), last
    again.run()
    argv, = commands
    assert argv[2].endswith("run_final_reading.py")
    assert all(s["records"][0]["id"] in " ".join(argv) for s in after["steps"][:2])
    assert run_study.main(["--end-growth", job.folder.name]) == 2


def test_a_stop_reaches_both_steps(runner, tmp_path):
    """Two real children. A stop ends both, and none starts after it."""
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    with ThreadPoolExecutor(2) as pool:
        ran = [pool.submit(job._call, sleep) for _ in range(2)]
        until = time.monotonic() + 20
        while len(job.children) < 2 and time.monotonic() < until:
            time.sleep(.01)
        job.stop()
        assert all(one.result(timeout=20) != 0 for one in ran)
    assert not job.children
    with pytest.raises(run_study.StudyStopped, match="canceled"):
        job._call(sleep)


def test_a_study_uploads_the_photos_of_a_step_before_it(runner, monkeypatch):
    runner.study.update(uploads=True)
    job = _stand_in(run_study.Runner(runner.study, plans=runner.plans, live=True), run_study.ROOT)
    step, seen = job._call, []

    def call(argv):
        name = Path(argv[2]).name
        seen.append(name)
        return 0 if name == "upload_photos.py" else step(argv)

    job._call = call
    assert job.run() == 0
    assert seen == ["upload_photos.py", "run_experiment.py", "upload_photos.py", "run_zero_shot_baseline.py"]
    index = str(run_study.ROOT / "data/uploads/anthropic.json")
    assert job._photos() == {"RUSH_ANTHROPIC_FILES": index}
    # A rehearsal uploads nothing, and other studies send their pictures as before.
    job.live = False
    job._upload(runner.study["steps"][0])
    assert len(seen) == 4 and runner.study.pop("uploads") and job._photos() == {}
    # The pictures of a graph can go by file id alone. Its own runs upload them, so no step has to.
    assert job._examples() == {}
    runner.study["example_uploads"] = job.live = True
    job._upload(runner.study["steps"][0])
    assert len(seen) == 4 and job._photos() == {}
    assert job._examples() == {"RUSH_ANTHROPIC_EXAMPLES": index.replace("anthropic", "anthropic-examples")}


def test_every_worker_of_a_study_hears_of_its_order(runner, monkeypatch, capfd):
    from pipeline.providers import kg_label
    monkeypatch.setenv(kg_label.ORDER_VAR, kg_label.QUESTION_FIRST)
    told = [run_study.sys.executable, "-c", f"import os; print(repr(os.environ[{kg_label.ORDER_VAR!r}]))"]
    # One that names none has the usual order, whatever the shell says that started it.
    for study, order in ((runner.study, ""), ({**runner.study, "order": kg_label.RULES_FIRST}, kg_label.RULES_FIRST)):
        job = run_study.Runner(study, plans=runner.plans, live=False)
        assert job._call(told) == 0 and capfd.readouterr().out.strip() == repr(order)
        assert job.state.get("one_image_order", "") == order


def test_a_card_of_our_own_does_what_the_study_says(runner, monkeypatch, capfd):
    """How many requests it reads at once, and how long its answers may be."""
    monkeypatch.setenv(registry.LOCAL_AT_ONCE_VAR, "2")
    monkeypatch.setenv(registry.LOCAL_MAX_TOKENS_VAR, "900")
    told = [run_study.sys.executable, "-c", "import os; print(os.environ[{!r}], os.environ[{!r}])".format(
        registry.LOCAL_AT_ONCE_VAR, registry.LOCAL_MAX_TOKENS_VAR)]
    # A study that does not say leaves it to the computer it runs on.
    for more, heard in (({}, "2 900"), ({"at_once": 4}, "4 900"), ({"max_tokens": 1500}, "2 1500")):
        job = run_study.Runner({**runner.study, **more}, plans=runner.plans, live=False)
        assert job._call(told) == 0 and capfd.readouterr().out.strip() == heard
        assert job.state.get("max_tokens") == more.get("max_tokens")


def test_a_stopped_study_goes_on_with_the_limit_it_began_with(runner):
    """Its answers so far were cut off there."""
    job = _stand_in(run_study.Runner({**runner.study, "max_tokens": 1500}, plans=runner.plans, live=True),
                    run_study.ROOT)
    job.codes[1] = 1
    assert job.run() == 1 and _record(job)["status"] == "stopped"
    job.study["max_tokens"] = 3000
    with pytest.raises(ValueError, match="max_tokens. has changed"):
        _again(job)
    job.study["max_tokens"] = 1500
    assert _again(job).run() == 0


def test_a_canceled_reading_counts_what_it_cost(runner, monkeypatch):
    runner.study["steps"] = [dict(kind="judges", area=AREA, plan="p.json", title="a", models=PANEL[:1])]
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)

    def call(argv):
        folder = run_study.ROOT / "data/runs" / argv[argv.index("--run-id") + 1]
        folder.mkdir(parents=True)
        (folder / "costs.jsonl").write_text(json.dumps(dict(model_id=PANEL[0], batch_id="b", cost_usd=.75)) + "\n")
        raise run_study.StudyStopped("canceled")

    monkeypatch.setattr(job, "_call", call)
    assert job.run() == 1
    state = _record(job)
    assert (state["status"], state["stop_reason"], state["cost_usd_total"]) == ("stopped", "canceled", 1.5)
    assert [r["kind"] for r in state["steps"][0]["records"]] == ["judges"] * 2


def _growth_so_far(kind, argv):
    """A growth run or final reading that has paid $0.75 and is not finished."""
    path, state = _run_file(kind, argv), dict(area=AREA, status="running", cycles=[], cost_usd_total=0)
    if kind == "final":
        state["spend"] = _spent(.75).block()
    else:
        log, call = (("costs.jsonl", dict(image_id="k1-drafter-1")) if kind == "graph" else
                     ("calls.jsonl", dict(phase="fit", k=1)))
        (path.parent / log).write_text(json.dumps({**call, "model_id": "m", "cost_usd": .75}) + "\n")
    path.write_text(json.dumps(state))


def test_a_canceled_tree_is_closed_with_what_it_cost(runner, monkeypatch):
    """The tree's worker ends at once and leaves its record open."""
    runner.study["steps"] = [dict(kind="tree", id="tree", area=AREA, plan="p.json", title="a", models=PANEL[:1])]
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)

    def call(argv):
        _growth_so_far("tree", argv)
        job.stop()
        return -15

    monkeypatch.setattr(job, "_call", call)
    assert job.run() == 1
    state = _record(job)
    assert (state["stop_reason"], state["cost_usd_total"]) == ("canceled", .75)
    run, = (run_study.ROOT / "data/tree-experiments").glob("*/experiment.json")
    closed = json.loads(run.read_text())
    assert (closed["status"], closed["stop_reason"], closed["cost_usd_total"]) == ("stopped", "canceled", .75)


@pytest.mark.parametrize("kind", ["judges", "direct", "graph", "tree", "final"])
def test_a_study_whose_runner_was_killed_goes_on(runner, monkeypatch, tmp_path, kind):
    """Its record still says "running". The step it was in cost money, and the logs know how much."""
    runner.study["steps"] = [dict(kind=kind, area=AREA, plan="p.json", title="a", models=PANEL[:1], policies={})]
    job = run_study.Runner(runner.study, plans=runner.plans, live=True)
    data, lock = tmp_path / "data", threading.Lock()
    both = threading.Barrier(2 if kind == "judges" else 1, timeout=20)

    def save(name, call):
        (data / name).mkdir(parents=True)
        (data / name / ("calls.jsonl" if "api" in call else "costs.jsonl")).write_text(json.dumps(call) + "\n")

    def killed(argv):
        if kind == "judges":
            save("runs/" + argv[argv.index("--run-id") + 1], dict(model_id=PANEL[0], batch_id="b", cost_usd=.75))
        elif kind == "direct":
            reading = dict(api="z", image_id="s1", truth="1", cost_usd=.75)
            save("zero-shot/zs-20261222T000000-aaaaaa", reading)            # Another one, from before.
            save(f"zero-shot/zs-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-bbbbbb", reading)
        else:
            _growth_so_far(kind, argv)
        both.wait()
        with lock:
            if not (tmp_path / "at the kill").exists():
                shutil.copytree(data, tmp_path / "at the kill")
        raise run_study.StudyStopped("canceled")

    monkeypatch.setattr(job, "_call", killed)
    job.run()
    shutil.rmtree(data)
    (tmp_path / "at the kill").rename(data)
    assert _record(job)["status"] == "running"
    with pytest.raises(ValueError, match="not a stopped record"):
        _again(job)                                                         # It is still there.
    (job.folder / "worker.pid").write_text("999999999")
    step, = _again(job).state["steps"]
    first, = step.pop("earlier_tries")
    assert (step["status"], step["records"], step["cost_usd"]) == ("waiting", [], 0)
    # A judges' step reads two sets of images at the same time.
    n = len(first["records"])
    assert n == (2 if kind == "judges" else 1) and {run["kind"] for run in first["records"]} == {kind}
    assert (first["stop_reason"], first["cost_usd"], first["spend"]["total_usd"]) == ("worker_ended", n * .75, n * .75)
    for path in data.glob("*experiments/*/experiment.json"):
        assert json.loads(path.read_text())["status"] == "stopped"


def test_the_owner_changes_the_daily_limit_for_one_day(runner, capsys):
    data, today = run_study.ROOT / "data", date.today()
    assert run_study.main(["--set-daily-limit", "130", "--only-today"]) == 0
    assert "$130 a day" in capsys.readouterr().out and daily_limit.read(data) == 130
    assert daily_limit.read(data, today + timedelta(days=1)) == daily_limit.NORMAL_USD == 60
    # A study picks it up at its next step.
    assert runner.run() == 0
    assert runner.commands[0][runner.commands[0].index("--max-cost-usd") + 1] == "130.0000"
    assert run_study.main(["--set-daily-limit", "20"]) == 0
    assert daily_limit.read(data, today + timedelta(days=9)) == 20
    assert run_study.main(["--set-daily-limit", "0"]) == run_study.main(["--set-daily-limit", "nan"]) == 2
    assert daily_limit.read(data) == 20 and daily_limit.read(data / "elsewhere") == 60


def _listed():
    return [run_study.load_study(study["id"]) for study in json.loads(run_study.STUDIES.read_text())["studies"]]


def test_every_listed_study_is_runnable():
    """Each step's settings parse in its worker, and refer to earlier steps only."""
    from scripts import run_experiment, run_final_reading, run_tree_experiment
    for study in _listed():
        # What our own graphics cards answer costs nothing on record. The writer of a graph or a tree does.
        free = all(map(run_study._free, study["steps"]))
        assert (study["estimate_usd"] == 0) == free and "cap_usd" not in study
        assert "order" not in study or (study["per_request"] == 1 and study["order"] in (
            "rules, image, question", "question, rules, image"))
        earlier, files, common = {}, (Path("p"), Path("m")), dict(budget=1, live=True)
        # ``study/step`` names a step of a study listed further up.
        for other in itertools.takewhile(lambda other: other["id"] != study["id"], _listed()):
            earlier |= {f"{other['id']}/{step['id']}": step for step in other["steps"] if "id" in step}
        for step in study["steps"]:
            here = {name: source for name, source in step.get("policies", {}).items()
                    if not run_study.earlier_run(source)}
            for name in [*(step[key] for key in run_study.USES_ANSWERS if key in step), *here.values()]:
                source = earlier[name]
                assert source["area"] == step["area"]
                # Trained on the same images. A final step has a plan of its own.
                assert source["plan"].split(".")[0] == step["plan"].split(".")[0]
            assert step["plan"].endswith(".final.json" if step["kind"] == "final" else ".validation.json")
            earlier[step.get("id")] = step
            if "grows_on" in step:      # See the test of the bigger run.
                continue
            if step["kind"] == "graph":
                argv = run_study.graph_command(step, *files, key="k", archives=[], **common)
                assert run_experiment.parse_args(argv[3:]).max_cost_usd == 1
            elif step["kind"] == "tree":
                policy = earlier[step["start"]].get("policy")
                argv = run_study.tree_command(step, *files, key="k", evidence=[Path("e")], start=[Path("s")],
                                              policy=policy, second=[Path("o")] * ("second_reader" in step), **common)
                args = run_tree_experiment.parse_args(argv[3:])
                assert args.second_reader_votes == [Path("o")] * ("second_reader" in step)
                assert args.idle_rounds or args.split_on_confidence
                assert args.start_policy == policy
                assert run_tree_experiment.starting_tree(args)[1] == "simple_prompt"
                # A chat judge's own first answers come from outside, one set per reading.
                assert earlier[step["start"]]["readings"] == args.gate_reask + 1 and args.sum_readings
                assert earlier[step["start"]]["models"] == step["models"]
            elif step["kind"] == "final":
                assert set(here.values()) <= set(earlier)
                if study["id"] == "mnist-decisions":
                    # Two Decisions models alone, with the grown tree of an earlier study. No judge, no verdict.
                    args = run_final_reading.parse_args(run_study.final_command(
                        step, *files, key="final-1", policies=step["policies"], tune=[], **common)[3:])
                    assert (args.judges, args.apis.split(",")) == ("", [*run_study.DECISIONS]) and args.side_by_side
                    assert args.policy == ["tree=texp-20261223T095940-f4b462"] and study["max_usd"] == 10
                    continue
                assert set(step["policies"]) >= {"graph", "tree"}
                # A tree that starts from a graph's answers is held against that graph.
                grown = earlier[here["tree"]]
                assert here["tree"] != "tree" or earlier[grown["start"]].get("policy") in (None, step["policies"]["graph"])
                args = run_final_reading.parse_args(run_study.final_command(
                    step, *files, key="final-1", policies={}, tune=[], answers_from=step.get("answers_from"),
                    **common)[3:])
                assert args.answers_from == step.get("answers_from")
                # The model that learned gets the verdict. If another judge did best on the simple
                # question, it is named before any fresh image is read.
                assert [args.primary] == grown["models"] and args.reading_id == "final-1"
                gemini, haiku = "google/gemini-3.5-flash-lite", "anthropic/claude-haiku-5-5-low"
                newer = {"genai-pairs": 2, "genai-readers": 2, "genai-pairs-2": 1}.get(study["id"])
                asks_another = [earlier[name]["second_reader"] for name in here.values() if "second_reader" in earlier[name]]
                second = earlier[asks_another[0]]["models"][0] if asks_another else None
                # One digit study asks Haiku alone. The best model read the same digits in the study before it.
                best = gemini if step["area"] == "MNIST_Digits" and gemini in args.judges.split(",") else None
                assert (args.readings, args.primary, args.best_start) == (
                    (newer, "anthropic/claude-sonnet-5-6-low", second) if newer else (5, haiku, best))
                assert run_study.learner(study) == args.primary
                # The site takes the first graph step of a group for the grown graph. A step that only
                # reads the simple question needs a group of its own.
                if "graph" in here:
                    first = next(s for s in study["steps"] if s["kind"] == "graph" and s.get("group") == step.get("group"))
                    assert first is earlier[here["graph"]]


def test_both_areas_grow_with_the_same_settings():
    """An area brings its question, labels, images and rates. The loop is the same."""
    from pipeline.tree.crank import ROOT_ID
    from scripts import run_experiment, run_tree_experiment
    seen = {}
    for study in _listed():
        steps = {step["id"]: step for step in study["steps"] if "id" in step}
        if "graph" not in steps or not study["id"].endswith("growth-3"):
            continue
        graph, tree = steps["graph"], steps["tree"]
        assert graph["models"] == tree["models"] and len(graph["models"]) == 1
        assert graph["plan"] == tree["plan"] and tree["start"] == "start" and tree["side_by_side"]
        files = dict(plan=Path("p"), manifest=Path("m"), budget=1, live=True)
        g = run_experiment.parse_args(run_study.graph_command(graph, key="k", archives=[], **files)[3:])
        t = run_tree_experiment.parse_args(run_study.tree_command(
            tree, key="k", evidence=[], start=[Path("s")], **files)[3:])
        assert g.k_max == t.k_max == 60 and t.max_depth == 6
        assert g.concurrency == t.concurrency == study["at_once"]
        assert t.question_shape == "judge" and g.batch_size == judge_pass.PER_REQUEST == 10
        assert g.writers == t.writers == 12 and g.pool_min_net == t.pool_min_net == 3 and g.seed == t.seed == 42
        assert g.draft_attempts == t.refine_rounds + 1 == 3 and not t.carry_over
        assert g.drafter_model == t.drafter_model and g.drafter_effort == t.drafter_effort == "high"
        assert g.sum_readings and t.sum_readings and g.gate_reask == t.gate_reask == 2
        assert g.gate_flip_alpha == t.gate_flip_alpha == g.screen_alpha == t.screen_alpha == .05
        assert g.gate_recall_tol == t.gate_recall_tol == g.gate_fpr_tol == t.gate_fpr_tol == .03
        # The tree's first level is the question that the judges and the graph start from.
        question = run_tree_experiment.starting_tree(t)[0].node(ROOT_ID).question
        assert question in kg_label.task_of(tree["area"])
        # Short answers rank drafts like full ones for digits. For photos they save too little.
        assert g.short_trials == t.short_trials == (tree["area"] == "MNIST_Digits")
        # With writers, every training image is there from the first step.
        own = ("area", "models", "concurrency", "batch_n", "short_trials")
        seen[study["id"]] = [{k: v for k, v in vars(args).items() if k not in own} for args in (g, t)]
    assert set(seen) == {"genai-growth-3", "mnist-growth-3"} and seen["genai-growth-3"] == seen["mnist-growth-3"]


def test_round_four_differs_from_round_three_only_in_what_a_request_shows():
    """Same checks, limits and images. So a better policy is due to its requests."""
    from scripts import run_experiment, run_tree_experiment
    studies = {study["id"]: {step.get("id", "final"): step for step in study["steps"]} for study in _listed()}
    files = dict(plan=Path("p"), manifest=Path("m"), key="k", budget=1, live=True)
    for before, after, graph_change, tree_change in ((
            "genai-growth-3", "genai-round-4", {"batch_size": 1, "gate_reask_original_groups": False},
            {"root_per_request": 1, "question_shape": "branch", "short_answers": True}), (
            # The graph draws example pictures. They need fewer writers and a trial on more digits.
            # Fewer requests at a time change the pace, not the answers.
            "mnist-growth-3", "mnist-round-4", {
                "concurrency": 64, "batch_size": 1, "gate_reask_original_groups": False, "writers": 6, "example_pictures": 2,
                "rules_by_example": 12, "short_trials": False, "trial_part": 5, "pool_min_net": 10},
            {"concurrency": 64, "root_per_request": 1, "question_shape": "alone", "short_answers": True})):
        old, new = studies[before], studies[after]
        assert [run_study._per_request(old[name]) for name in old] == [10] * 4
        assert {run_study._per_request(new[name]) for name in ("start", "graph", "final")} == {
            graph_change["batch_size"]}
        graphs = [vars(run_experiment.parse_args(run_study.graph_command(steps["graph"], archives=[], **files)[3:]))
                  for steps in (old, new)]
        assert {key: graphs[1][key] for key in graphs[1] if graphs[1][key] != graphs[0][key]} == graph_change
        trees = [vars(run_tree_experiment.parse_args(run_study.tree_command(
            steps["tree"], evidence=[], start=[Path("s")], **files)[3:])) for steps in (old, new)]
        assert {key: trees[1][key] for key in trees[1] if trees[1][key] != trees[0][key]} == tree_change
        # Both arms start from the same readings of the same question.
        assert new["graph"]["plan"] == new["tree"]["plan"] == new["start"]["plan"] and new["tree"]["side_by_side"]


def test_on_newer_photos_sonnet_learns_and_the_program_tries_its_confidence():
    """The images, the learner and its price differ from round four. The checks and limits do not."""
    from scripts import run_experiment, run_final_reading, run_tree_experiment
    studies = {study["id"]: study for study in _listed()}
    old, new = studies["genai-round-4"], studies["genai-pairs"]
    sonnet = "anthropic/claude-sonnet-5-6-low"
    assert run_study.learner(new) == sonnet and {tuple(s["models"]) for s in new["steps"] if "models" in s} == {(sonnet,)}
    assert [run_study._per_request(step) for step in new["steps"]] == [1] * 5 and "order" not in new
    files = dict(plan=Path("p"), manifest=Path("m"), key="k", budget=1, live=True)
    fewer = {"concurrency": 64, "models": sonnet, "writers": 6, "idle_rounds": 3}
    graphs, trees = ([vars(worker.parse_args(command(study["steps"][place], **files)[3:])) for study in (old, new)]
                     for worker, place, command in (
        (run_experiment, 1, lambda step, **on: run_study.graph_command(step, archives=[], **on)),
        (run_tree_experiment, 2, lambda step, **on: run_study.tree_command(step, evidence=[], start=[Path("s")], **on))))
    for (before, after), change in ((graphs, {"rules_by_count": True}),
                                    (trees, {"split_on_confidence": True, "question_shape": "alone"})):
        assert {key: after[key] for key in after if after[key] != before[key]} == {**fewer, **change}
    # Once the final photos are read, the same policies read photos of generators that nobody learned from.
    last = [run_final_reading.parse_args(run_study.final_command(step, policies={}, tune=[], **files)[3:])
            for step in new["steps"][3:]]
    assert vars(last[0]) == vars(last[1]) and last[0].primary == sonnet and not last[0].apis
    assert last[0].judges.split(",") == [sonnet, "anthropic/claude-haiku-5-5-low", "openai/gpt-6-luna-low"]
    assert [step["plan"].removeprefix("GenAI-pairs.") for step in new["steps"]] == [
        *["validation.json"] * 3, "final.json", "unseen.final.json"]


def test_the_second_photo_graph_differs_only_in_what_it_may_try():
    """The same photos, starting answers, checks and limits. It shows labeled photos, and nobody writes rules."""
    from scripts import run_experiment
    studies = {study["id"]: study for study in _listed()}
    before, after = (next(s for s in studies[name]["steps"] if s["kind"] == "graph")
                     for name in ("genai-pairs", "genai-pairs-2"))
    assert (before["plan"], before["models"]) == (after["plan"], after["models"])
    assert after["start"] == "genai-pairs/start" and [run_study._per_request(s) for s in (before, after)] == [1, 1]
    files = dict(plan=Path("p"), manifest=Path("m"), key="k", budget=1, live=True, archives=[])
    old, new = (vars(run_experiment.parse_args(run_study.graph_command(
        step, start=[[Path("s")]] if "start" in step else [], **files)[3:])) for step in (before, after))
    assert {key: new[key] for key in new if new[key] != old[key]} == {
        "start_answers": [[Path("s")]], "writers": 0, "example_pictures": 6, "rules_by_example": 5, "trial_part": 4,
        "idle_rounds": 2}
    # The tree is the one that grew from the same answers. Both final steps read the same photos.
    final, again = studies["genai-pairs-2"]["steps"][1:]
    assert final["policies"] == {"graph": "graph", "tree": "genai-pairs/tree"} and final["plan"] == again["plan"]
    assert again["answers_from"] == "final" and again["policies"].items() >= final["policies"].items()


def test_the_tree_with_a_second_reader_differs_from_the_one_before_only_in_that():
    """Same first answers, photos, limits and checks. It asks no writer, because none helped before."""
    from scripts import run_final_reading, run_tree_experiment
    studies = {study["id"]: study for study in _listed()}
    old, new = studies["genai-pairs"], studies["genai-readers"]
    files = dict(plan=Path("p"), manifest=Path("m"), key="k", budget=1, live=True)
    before, after = (vars(run_tree_experiment.parse_args(run_study.tree_command(
        step, evidence=[], start=[Path("s")], second=second, **files)[3:]))
        for step, second in ((old["steps"][2], []), (new["steps"][0], [Path("o")])))
    assert {key: after[key] for key in after if after[key] != before[key]} == {
        "second_reader_votes": [Path("o")], "idle_rounds": 0}
    # Its first answers are the ones the other tree started from.
    assert new["steps"][0]["start"] == f"genai-pairs/{old['steps'][2]['start']}"
    assert studies["genai-second-reader"]["steps"][0]["models"] == ["anthropic/claude-opus-5-6-low"]
    for mine, theirs in zip(new["steps"][1:], old["steps"][3:], strict=True):
        assert mine["plan"] == theirs["plan"] and mine["answers_from"] == f"genai-pairs/{theirs['id']}"
        asked = [vars(run_final_reading.parse_args(run_study.final_command(
            step, policies={}, tune=[], **files)[3:])) for step in (theirs, mine)]
        assert {key: asked[1][key] for key in asked[1] if asked[1][key] != asked[0][key]} == {
            "best_start": "anthropic/claude-opus-5-6-low"}


def test_the_later_tree_differs_only_in_how_it_asks():
    """Same images, writers, limits and checks as in the third round. So a better tree is due to its requests."""
    from scripts import run_tree_experiment
    trees = {study["id"]: next((s for s in study["steps"] if s["kind"] == "tree"), None) for study in _listed()}
    for before, after, change in (
            ("genai-growth-3", "genai-tree-4", {"question_shape": "branch"}),
            ("mnist-growth-3", "mnist-tree-5", {"question_shape": "branch", "short_answers": True})):
        old, new = (vars(run_tree_experiment.parse_args(run_study.tree_command(
            trees[name], Path("p"), Path("m"), key="k", budget=1, live=True, evidence=[],
            start=[Path("s")])[3:])) for name in (before, after))
        assert {key: new[key] for key in new if new[key] != old[key]} == change
        assert all(trees[before][key] == trees[after][key] for key in ("plan", "models", "at_once"))
    # The tree below the graph has the same settings. Only its first answers come from the graph.
    same = ("plan", "models", "at_once", "options", "start")
    assert all(trees["mnist-graph-tree"][key] == trees["mnist-tree-5"][key] for key in same)


def test_the_tree_below_the_new_graph_grows_like_the_tree_beside_it():
    """Same digits, writers and checks as in the fourth round. It starts from the graph and ends earlier."""
    from scripts import run_final_reading, run_tree_experiment
    studies = {study["id"]: study for study in _listed()}
    old, new = studies["mnist-round-4"], studies["mnist-graph-tree-4"]
    haiku, files = "anthropic/claude-haiku-5-5-low", dict(plan=Path("p"), manifest=Path("m"), key="k", budget=1, live=True)
    start, tree, final = new["steps"]
    graph = start["policy"]
    before, after = (vars(run_tree_experiment.parse_args(run_study.tree_command(
        step, evidence=[], start=[Path("s")], policy=policy, **files)[3:]))
        for step, policy in ((old["steps"][2], None), (tree, graph)))
    assert {key: after[key] for key in after if after[key] != before[key]} == {
        "start_policy": graph, "idle_rounds": 3, "k_max": 30}
    same = ("plan", "models", "readings", "per_request")
    assert all(start[key] == old["steps"][0][key] for key in same) and new["example_uploads"]
    before, after = (vars(run_final_reading.parse_args(run_study.final_command(
        step, policies={}, tune=[], **files)[3:])) for step in (old["steps"][3], final))
    assert {key: after[key] for key in after if after[key] != before[key]} == {
        "judges": haiku, "apis": "", "best_start": None, "side_by_side": False, "concurrency": new["at_once"]}
    # Only Haiku is asked, five times, on the same final digits. The graph is the one the tree starts from.
    assert final["plan"] == old["steps"][3]["plan"] and final["policies"]["graph"] == graph


def test_every_labeler_labels_every_image_or_the_owner_said_otherwise(monkeypatch, capsys):
    haiku, luna, gemini = "anthropic/claude-haiku-5-5-low", "openai/gpt-6-luna-low", "google/gemini-3.5-flash-lite"
    assert set(PANEL) == {haiku, luna, gemini}
    whole = [{"kind": "judges"}, {"kind": "graph", "models": [*PANEL]}, {"kind": "direct"}, {"kind": "final"}]
    assert run_study.left_out({"steps": whole}) == []
    alone = [*whole[:3], {"kind": "final", "options": ["--primary", haiku, "--judges", haiku]}]
    assert set(run_study.left_out({"steps": alone})) == {luna, gemini}
    assert set(run_study.left_out({"steps": [{"kind": "tree", "models": [haiku, luna]}, *whole]})) == {gemini}
    # One that is listed has all three, or it waits for the owner's word.
    listed = json.loads(run_study.STUDIES.read_text(encoding="utf-8"))["studies"]
    assert [s["id"] for s in listed if not run_study.left_out(s)] == ["baseline"]
    assert [s["id"] for s in listed if "waits_for" not in s] == ["baseline"]
    assert all("owner’s word" in s.get("waits_for", s.get("fewer_labelers", ""))
               for s in listed if run_study.left_out(s))
    # A paid start is refused without that word. A rehearsal may go on, it costs nothing.
    study, started = {"id": "one", "steps": alone}, []

    class Runner:
        def __init__(self, study, **_):
            started.append(study)

        def check(self):
            pass

        def run(self):
            return 0

    monkeypatch.setattr(run_study, "load_study", lambda _: study)
    monkeypatch.setattr(run_study, "Runner", Runner)
    paid = ["--study", "one", "--live", "--allow-spend"]
    assert run_study.main(paid) == 2 and not started
    said = capsys.readouterr().err
    assert "every labeler labels every image, and it leaves out" in said and luna in said and gemini in said
    assert run_study.main(["--study", "one"]) == 0
    study["fewer_labelers"] = "The owner, 1 January: Haiku alone is enough here."
    assert run_study.main(paid) == 0 and len(started) == 2


def test_the_first_part_with_qwen_reads_as_december_did_and_grows_nothing():
    """It tells how many digits a graph and a tree of its own would need. No page may lead with it."""
    studies = {study["id"]: study for study in _listed()}
    first, december = studies["mnist-qwen4-first"], studies["mnist-round-4"]
    qwen, round_four = "local/qwen4-35b-a3b", "exp-20261223T095940-d490fb"
    agreed = re.compile(re.search(r"const CHEAP = /(.+)/;", Path("web/study-format.js").read_text(encoding="utf-8"))[1])
    assert agreed.search(run_study.learner(december)) and run_study.learner(first) == qwen and not agreed.search(qwen)
    # One digit per request with the simple question, as Haiku read them. One limit for both ways of thinking.
    assert (first["per_request"], first["max_tokens"]) == (december["per_request"], 2048) and "order" not in first
    assert [(s["kind"], s["models"], s.get("readings", 1), s.get("policy")) for s in first["steps"]] == [
        ("judges", [qwen], 1, None), ("judges", [qwen], 2, None),
        ("judges", [qwen + "-low"], 1, None), ("judges", [qwen], 1, round_four)]
    assert studies["mnist-graph-tree-4"]["steps"][0]["policy"] == round_four
    # The three ways of asking are compared on the same digits, and these are read three times in all.
    assert len({step["plan"] for step in first["steps"][1:]}) == 1 and first["steps"][0]["plan"] != first["steps"][1]["plan"]


def test_the_second_look_compares_its_ways_on_the_same_digits():
    study = {study["id"]: study for study in _listed()}["mnist-qwen4-look-again"]
    first, *again = study["steps"]
    assert "owner’s word" in study["fewer_labelers"] and (study["per_request"], study["max_tokens"]) == (1, 2048)
    assert [step["look_again"]["way"] for step in again] == list(run_study.look_again.WAYS)
    assert {step["look_again"]["after"] for step in again} == {first["id"]} and "look_again" not in first
    # Only the pictures differ: one plan, one model, one reading, one memory.
    assert len({json.dumps([s["plan"], s["models"], s["look_again"]["memory"], s.get("readings", 1)]) for s in again}) == 1
    assert (first["plan"], first["models"]) == (again[0]["plan"], again[0]["models"])
    # What it is told about the digits keeps to what a writer of rules may say.
    words = next(step["look_again"]["words"] for step in again if step["id"] == "told")
    assert not any(start_empty.wording_problem(one) or len(one.split()) > 60 for one in words.values())


def test_the_bigger_run_asks_nobody_twice_and_treats_both_forms_alike():
    studies = {study["id"]: study for study in _listed()}
    small, looks, growth = (studies[f"mnist-qwen4-{name}"] for name in ("look-again", "looks", "growth"))
    settings = ("learner", "at_once", "per_request", "max_tokens")
    assert len({json.dumps([study[key] for key in settings]) for study in (small, looks, growth)}) == 1
    # The small test's first answers count. Its digits are left out of the plan that is read once more.
    first, nearest, hard = looks["steps"]
    assert first["plan"] == "MNIST-qwen4-growth-rest.validation.json" and "look_again" not in first
    assert [(step["id"], step["look_again"]["way"]) for step in (nearest, hard)] == [("nearest",) * 2, ("hard",) * 2]
    before = {step["id"]: step for step in small["steps"]}
    for step in (nearest, hard):
        assert step["look_again"]["after"] == ["first", "mnist-qwen4-look-again/first"]
        assert step["look_again"]["memory"] == before[step["id"]]["look_again"]["memory"]
    # Graph and tree differ in nothing but their form, down to what their writer may cost.
    graph, tree, final = growth["steps"]
    said = ("id", "kind", "title")
    assert [{k: v for k, v in one.items() if k not in said} for one in (graph, tree)] == [
        dict(area="MNIST_Digits", plan=nearest["plan"], models=nearest["models"], at_once=4, per_request=1, max_usd=5,
             grows_on="mnist-qwen4-looks/nearest")] * 2
    assert graph["max_usd"] + tree["max_usd"] == growth["max_usd"] == growth["estimate_usd"] == 10
    assert final["policies"] == {"graph": "graph", "tree": "tree"} and final["grows_on"] == graph["grows_on"]
    # Their words stand beside the same similar digits alone, and beside no other pictures.
    assert final["options"] == ["--ways", "nearest"]
    # One method for every model: a second one that grows this way takes the same steps, down to the limits.
    other = ("id", "title", "models", "policy", "policies", "grows_on")
    assert len({json.dumps([{k: v for k, v in step.items() if k not in other} for step in study["steps"]])
                for study in studies.values() if any("grows_on" in step for step in study["steps"])}) == 1
    assert run_study._free(final) and not run_study._free(graph) and all(map(run_study._free, looks["steps"]))
    # These digits are fixed, and earlier studies have read them. The site says so.
    listed = json.loads(run_study.STUDIES.read_text(encoding="utf-8"))
    assert listed["used_before"][final["plan"]] == listed["used_before"]["MNIST-qwen4-4000.final.json"] == 4000


def test_a_study_names_its_learner_until_a_final_reading_does():
    final = {"kind": "final", "options": ["--readings", "5", "--primary", "one"]}
    for named in (run_study.learner, web_studies._learner):
        assert named({"steps": [{"kind": "judges"}]}) is None
        assert named({"learner": "two", "steps": [{"kind": "judges"}]}) == "two"
        assert named({"learner": "two", "steps": [{"kind": "judges"}, final]}) == "one"


def test_a_study_that_waits_starts_no_paid_run(monkeypatch, capsys):
    monkeypatch.setattr(run_study, "load_study", lambda _: {"id": "one", "waits_for": "the review"})
    monkeypatch.setattr(run_study, "Runner", lambda *_, **__: pytest.fail("started"))
    assert run_study.main(["--study", "one", "--live", "--allow-spend"]) == 2
    assert "nothing was started: it waits for the review" in capsys.readouterr().err
