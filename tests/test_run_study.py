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


def _stand_in(job, root):
    """Children are replaced by the records they would leave behind."""
    job.commands, job.codes, job.graph_cost = [], [0, 0], 2.5

    def call(argv):
        job.commands.append(argv)
        no = sum(1 for _ in root.glob("data/*/*/"))
        if argv[2].endswith("run_experiment.py"):
            key = f"exp-20261222T000000-{no:06d}"
            spend = Spend()
            spend.add(step=0, stage="start", role="judge", model_id=PANEL[0], cost_usd=job.graph_cost)
            panel = dict(n=10, correct=9, undecided=1, recall=.9, fpr=.01)
            metrics = {PANEL[0]: _metrics(.8, .8, .02), "system": _metrics(1, 1, 0)}
            path = root / "data/experiments" / key / "experiment.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(
                area=AREA, cost_usd_total=job.graph_cost, spend=spend.block(job.graph_cost),
                cycles=[dict(metrics=dict(test=metrics), validation_panel=panel,
                             start_readings=dict(readings=[dict(
                                 reading=2, metrics=metrics, validation_panel=panel,
                                 changed={PANEL[0]: 3, "system": 1})]))])))
            return job.codes[0], json.dumps(dict(experiment_id=key))
        for api in run_study.DECISIONS:
            path = root / "data/zero-shot" / f"zs-{no}-{api[-1]}"
            path.mkdir(parents=True)
            (path / "calls.jsonl").write_text(json.dumps(
                dict(api=api, input_tokens=100, cached_tokens=None, cost_usd=.1)) + "\n")
            (path / "run.json").write_text(json.dumps(dict(
                run_id=path.name, area=AREA, api=api,
                scores=dict(validation=dict(plain_rule=dict(
                    n=10, right=7, unanswered=2, recall=.7, fpr=.03))))))
        return job.codes[1], ""

    job._call = call
    return job


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(run_study, "ROOT", tmp_path)
    monkeypatch.setenv("RUSH_CODE_COMMIT", "abc1234")
    monkeypatch.setattr(run_study.signal, "signal", lambda *_: None)
    _plan(tmp_path / "plans", tmp_path)
    study = dict(id="x", title="X", asks="?", cap_usd=4.0, steps=[
        dict(kind="graph", area=AREA, plan="p.json", title="judges", options=["--k-max", "0"]),
        dict(kind="direct", area=AREA, plan="p.json", title="decisions")])
    return _stand_in(run_study.Runner(study, plans=tmp_path / "plans", live=True), tmp_path)


def _again(job, **change):
    """A new runner that goes on with the stopped record."""
    options = dict(plans=job.plans, live=True, resume=job.folder.name) | change
    return _stand_in(run_study.Runner(job.study, **options), run_study.ROOT)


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


def test_every_listed_study_is_runnable():
    for study in json.loads(run_study.STUDIES.read_text())["studies"]:
        assert study["estimate_usd"] < study["cap_usd"]
        assert {s["kind"] for s in study["steps"]} <= {"graph", "direct"}
        for step in study["steps"]:
            argv = run_study.graph_command(step, Path("p"), Path("m"), budget=1, live=True, archives=[])
            if step["kind"] == "graph":
                from scripts.run_experiment import parse_args
                assert parse_args(argv[3:]).max_cost_usd == 1
