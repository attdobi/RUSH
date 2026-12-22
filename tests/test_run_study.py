"""One study is several ordinary runs under one cap and one record."""
import json
from pathlib import Path

import pytest

from pipeline.experiment.spend import Spend
from pipeline.web.study import PANEL
from scripts import run_study

AREA = "MNIST_Digits"


def _plan(folder: Path, root: Path) -> None:
    folder.mkdir()
    rows = [dict(sample_id=f"s{i}", repo_rel_path=f"s{i}.png") for i in range(3)]
    for row in rows:
        (root / row["repo_rel_path"]).write_bytes(b"x")
    (folder / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "p.json").write_text(json.dumps({
        "schema": "rush-split-plan/1", "area": AREA, "seed": 42, "development_only": True,
        "manifest": "m.jsonl", "validation_split": "validation", "fit_ids": ["s0"],
        "gate_ids": ["s1"], "validation_ids": ["s2"], "fingerprint": None}))


def _metrics(accuracy, recall, fpr):
    return dict(accuracy=accuracy, n=10, macro_recall=recall, macro_fpr=fpr)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    """Children are replaced by the records they would leave behind."""
    monkeypatch.setattr(run_study, "ROOT", tmp_path)
    monkeypatch.setenv("RUSH_CODE_COMMIT", "abc1234")
    monkeypatch.setattr(run_study.signal, "signal", lambda *_: None)
    _plan(tmp_path / "plans", tmp_path)
    study = dict(id="x", title="X", asks="?", cap_usd=4.0, steps=[
        dict(kind="graph", area=AREA, plan="p.json", title="judges", options=["--k-max", "0"]),
        dict(kind="direct", area=AREA, plan="p.json", title="decisions")])
    job = run_study.Runner(study, plans=tmp_path / "plans", live=True)
    job.commands, job.codes, job.graph_cost = [], [0, 0], 2.5

    def call(argv):
        job.commands.append(argv)
        if argv[2].endswith("run_experiment.py"):
            spend = Spend()
            spend.add(step=0, stage="start", role="judge", model_id=PANEL[0], cost_usd=job.graph_cost)
            panel = dict(n=10, correct=9, recall=.9, fpr=.01)
            metrics = {PANEL[0]: _metrics(.8, .8, .02), "system": _metrics(1, 1, 0)}
            path = tmp_path / "data/experiments/exp-20261222T000000-abcdef/experiment.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(
                area=AREA, cost_usd_total=job.graph_cost, spend=spend.block(job.graph_cost),
                cycles=[dict(metrics=dict(test=metrics), validation_panel=panel,
                             start_readings=dict(readings=[dict(
                                 reading=2, metrics=metrics, validation_panel=panel,
                                 changed={PANEL[0]: 3, "system": 1})]))])))
            return job.codes[0], json.dumps(dict(experiment_id="exp-20261222T000000-abcdef"))
        for api in run_study.DECISIONS:
            path = tmp_path / "data/zero-shot" / f"zs-{api[-1]}"
            path.mkdir(parents=True)
            (path / "calls.jsonl").write_text(json.dumps(
                dict(api=api, input_tokens=100, cached_tokens=None, cost_usd=.1)) + "\n")
            (path / "run.json").write_text(json.dumps(dict(
                run_id=path.name, area=AREA, api=api,
                scores=dict(validation=dict(plain_rule=dict(n=10, right=7, recall=.7, fpr=.03))))))
        return job.codes[1], ""

    monkeypatch.setattr(job, "_call", call)
    return job


def _record(job):
    return json.loads((job.folder / "study.json").read_text())


def test_steps_share_one_cap_one_record_and_one_table(runner):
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


def test_unanswered_images_do_not_fail_a_direct_reading(runner):
    runner.codes = [0, run_study.DIRECT_UNANSWERED]
    assert runner.run() == 0


def test_a_missing_image_is_found_before_any_call(runner, tmp_path):
    (tmp_path / "s1.png").unlink()
    with pytest.raises(ValueError, match="1 image"):
        runner.check()
    assert not runner.commands


def test_every_listed_study_is_runnable():
    for study in json.loads(run_study.STUDIES.read_text())["studies"]:
        assert study["estimate_usd"] < study["cap_usd"]
        assert {s["kind"] for s in study["steps"]} <= {"graph", "direct"}
        for step in study["steps"]:
            argv = run_study.graph_command(step, Path("p"), Path("m"), budget=1, live=True, archives=[])
            if step["kind"] == "graph":
                from scripts.run_experiment import parse_args
                assert parse_args(argv[3:]).max_cost_usd == 1
