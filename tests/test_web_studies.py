"""Starting an agreed study from the site."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import threading

import pytest

from pipeline.experiment.spend import Spend
from pipeline.web import run_registry, studies, study as standard
from tests.test_web_tree_api import _request, web_server  # noqa: F401

PATH = "/api/studies/start"


@pytest.fixture
def plans(tmp_path, monkeypatch):
    """Private plans for every listed study."""
    folder = tmp_path / "plans"
    folder.mkdir()
    studies._counts.clear()
    monkeypatch.setattr(standard, "PLAN", folder / standard.PLAN.name)
    monkeypatch.setattr(studies, "load_split_plan", lambda path: json.loads(path.read_text()))
    (folder / "m.jsonl").write_text("")
    for name in {s["plan"] for item in studies.definitions() for s in item["steps"]}:
        (folder / name).write_text(json.dumps(dict(development_only=True, manifest="m.jsonl")))
    return folder


@pytest.fixture
def launched(monkeypatch):
    jobs = []

    def spawn(self, state, argv):
        jobs.append((state, argv))
        return state

    monkeypatch.setattr(run_registry.RunRegistry, "_spawn_and_monitor", spawn)
    # Archive checkouts beside this one would add arguments of their own.
    monkeypatch.setattr(run_registry, "EXPERIMENT_ARCHIVES", ())
    return jobs


def _start(server, **body):
    return _request(server, "POST", PATH, launch_pin=os.environ["RUSH_LAUNCH_CODE"], **body)


def _record(root, number, **state):
    folder = root / f"data/studies/study-20261222T00000{number}-abcdef"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "study.json").write_text(json.dumps(dict(
        study_id=folder.name, study="baseline", live=True, status="stopped", stop_reason="step_failed",
        cap_usd=60, cost_usd_total=1.766913, steps=[]) | state))
    return folder.name


def test_start_needs_the_password_a_known_study_and_a_yes_to_spend(web_server, plans, launched):  # noqa: F811
    assert _request(web_server, "POST", PATH, study="baseline", allow_spend=True)[0] == 403
    assert _start(web_server, study="other", allow_spend=True)[0] == 400
    assert _start(web_server, study="baseline")[0] == 402
    assert not launched
    # Settings in the request are ignored. The server owns them.
    status, body = _start(web_server, study="baseline", allow_spend=True, cap_usd=99)
    assert status == 202 and body["kind"] == "study"
    state, argv = launched[0]
    assert state["experiment_config"]["cap_usd"] == 60 and argv[-2:] == ["--live", "--allow-spend"]
    assert argv[argv.index("--study") + 1] == "baseline" and "99" not in argv
    assert argv[argv.index("--plans") + 1] == str(plans)
    assert os.environ["RUSH_LAUNCH_CODE"] not in json.dumps([state, argv])


def test_not_ready_or_already_running(web_server, plans, launched, monkeypatch):  # noqa: F811
    jobs = [{"kind": "experiment"}]
    monkeypatch.setattr(run_registry.RunRegistry, "list_jobs", lambda self, running_only=False: jobs)
    assert _start(web_server, study="baseline", allow_spend=True)[1]["error"]["code"] == "run_in_flight"
    held = [{**studies.definitions()[0], "waits_for": "the review"}]
    with monkeypatch.context() as patch:
        patch.setattr(studies, "definitions", lambda: held)
        assert _request(web_server, "GET", PATH.removesuffix("/start"))[1]["studies"][0]["waits_for"] == "the review"
        assert "waits for the review" in _start(web_server, study="baseline", allow_spend=True)[1]["error"]["message"]
    (plans / "m.jsonl").unlink()
    assert _start(web_server, study="baseline", allow_spend=True)[1]["error"]["code"] == "study_not_ready"
    assert not launched and not studies.ready(studies.definitions()[0])


def test_studies_of_two_areas_run_at_the_same_time(web_server, plans, launched, monkeypatch):  # noqa: F811
    jobs = [{"kind": "study", "study": "genai-growth-3"}]
    monkeypatch.setattr(run_registry.RunRegistry, "list_jobs", lambda self, running_only=False: jobs)
    monkeypatch.setattr(studies, "ready", lambda study: True)
    listed = {s["id"]: s["blocked"] for s in _request(web_server, "GET", "/api/studies")[1]["studies"]}
    assert listed == {"baseline": True, "genai-growth-3": True, "genai-tree-4": True, "genai-round-4": True,
                      "mnist-growth-3": False, "mnist-tree-5": False, "mnist-graph-tree": False,
                      "mnist-round-4": False, "genai-pairs": True, "genai-second-reader": True, "genai-readers": True,
                      "mnist-graph-tree-4": False, "genai-pairs-2": True, "mnist-decisions": False,
                      "mnist-qwen4-first": False, "mnist-qwen4-look-again": False, "mnist-qwen4-looks": False,
                      "mnist-qwen4-growth": False}
    assert _start(web_server, study="mnist-growth-3", allow_spend=True)[1]["error"]["code"] == "study_not_ready"
    # Today they all wait for the owner's word, because one labeler works alone in them.
    free = [{key: value for key, value in study.items() if key != "waits_for"} for study in studies.definitions()]
    monkeypatch.setattr(studies, "definitions", lambda: free)
    for study in ("genai-growth-3", "genai-tree-4", "baseline"):
        assert _start(web_server, study=study, allow_spend=True)[1]["error"]["code"] == "run_in_flight"
    assert _start(web_server, study="mnist-growth-3", allow_spend=True)[0] == 202 and len(launched) == 1


def test_a_stopped_study_goes_on_from_its_newest_record(web_server, plans, launched, tmp_path):  # noqa: F811
    def resume():
        return _request(web_server, "GET", "/api/studies")[1]["studies"][0]["resume"]

    assert resume() is None
    old, new = _record(tmp_path, 1), _record(tmp_path, 2)
    assert resume() == new
    for wrong in (old, "study-1", "../x", 5, True, ""):
        assert _start(web_server, study="baseline", allow_spend=True, resume=wrong)[1]["error"]["code"] == "not_resumable"
    assert not launched
    assert _start(web_server, study="baseline", allow_spend=True, resume=new)[0] == 202
    argv = launched[0][1]
    assert argv[argv.index("--resume") + 1] == new and argv[argv.index("--study") + 1] == "baseline"
    # Nothing to go on with once the newest record finished.
    _record(tmp_path, 2, status="completed", stop_reason=None)
    assert resume() is None
    assert _start(web_server, study="baseline", allow_spend=True, resume=new)[0] == 409


def test_todays_spending_stands_next_to_its_limit_and_ends_the_day(web_server, plans, launched, tmp_path):  # noqa: F811
    now = datetime.now(timezone.utc)

    def paid(at, usd):
        folder = tmp_path / f"data/runs/{at:%Y%m%dT%H%M%S}-abcdef12"
        folder.mkdir(parents=True)
        (folder / "run_manifest.json").write_text(json.dumps(dict(
            finished_at="now", cost=dict(per_model={"x/one": dict(total_cost_usd=usd, physical_requests=1)}))))
        studies._counts.clear()
        return _request(web_server, "GET", "/api/studies")[1]["day"]

    def shown(day):
        return [day[key] for key in ("spent_usd", "limit_usd", "reached")]

    assert shown(paid(now - timedelta(days=2), 50)) == [0, 60, False]
    day = paid(now, 1.5)
    assert shown(day) == [1.5, 60, False]
    assert [(r["role"], r["model_id"], r["calls"], r["cost_usd"]) for r in day["spend"]["rows"]] == [("judge", "x/one", 1, 1.5)]
    assert paid(now + timedelta(seconds=1), 58.46)["reached"] is True
    assert _start(web_server, study="baseline", allow_spend=True)[1]["error"]["code"] == "day_limit"
    # A single run shares the limit. Only a rehearsal of an experiment costs nothing.
    for path in ("/api/runs/start", "/api/runs/start-cascade", "/api/experiments/start", "/api/policy/propose-diff"):
        ask = lambda **body: _request(web_server, "POST", path, launch_pin=os.environ["RUSH_LAUNCH_CODE"], **body)[1]
        assert ask()["error"]["code"] == "day_limit"
        assert ("day_limit" in json.dumps(ask(live=False))) is (path != "/api/experiments/start")
    assert not launched


def test_one_count_of_the_day_serves_every_page(monkeypatch):
    began, may_end, asked = threading.Event(), threading.Event(), []

    class Slow:
        def __init__(self, *_):
            pass

        def now(self):
            asked.append(1)
            if len(asked) == 2:
                began.set()
                assert may_end.wait(10)
            spend = Spend()
            spend.add(step=0, stage="start", role="judge", model_id="m", cost_usd=len(asked))
            return spend

    monkeypatch.setattr(studies, "SpendCount", Slow)
    shared = studies._Shared(Path("data"), None)
    assert shared.block(60)["total_usd"] == 1 == shared.block(60)["total_usd"] and len(asked) == 1
    newer = threading.Thread(target=shared.block, args=(0,))
    newer.start()
    assert began.wait(10)
    # The next count is under way. Nobody waits for it, and nobody starts another one.
    assert shared.block(0)["total_usd"] == 1 and len(asked) == 2
    may_end.set()
    newer.join(10)
    assert shared.block(60)["total_usd"] == 2 and len(asked) == 2


def test_all_time_spending_adds_older_runs_and_published_ones_once(web_server, tmp_path):  # noqa: F811
    def total():
        studies._counts.clear()
        status, body = _request(web_server, "GET", "/api/spending")
        assert status == 200
        return body["spend"]

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def block(usd):
        return dict(schema=1, total_usd=usd, unattributed_usd=0, rows=[dict(
            step=2, role="drafter", stage="training", model_id="x/two", calls=1, input_tokens=5, output_tokens=5, cost_usd=usd)])

    before = total()
    write(tmp_path / "data/runs/20260701T000000-abcdef12/run_manifest.json", dict(
        finished_at="now", cost=dict(per_model={"x/one": dict(total_cost_usd=2, physical_requests=4)})))
    # An early run whose record holds a dollar that no call explains.
    write(tmp_path / "data/experiments/exp-20260701T000000-aaaaaa/experiment.json", dict(
        cost_usd_total=3, cycles=[dict(k=0, test_run_id="20260701T000000-abcdef12")]))
    write(tmp_path / "web/study-runs.json", dict(
        runs=[dict(experiment_id="exp-20261221T000000-bbbbbb", spend=block(5)),
              dict(experiment_id="exp-20260701T000000-aaaaaa", spend=block(100))],
        trees=[dict(runs=[dict(experiment_id="texp-20261221T000000-cccccc", spend=block(.5))])]))
    # The baseline runs: the models on our own cards have no bill.
    write(tmp_path / "web/baseline-runs.json", dict(areas=dict(A=dict(sets=[dict(cost_usd=0), dict(spend=block(.25))]))))
    after = total()
    assert [round(after[key] - before[key], 6) for key in ("total_usd", "unattributed_usd")] == [8.75, 1]
    assert [(r["role"], r["step"], r["calls"], r["cost_usd"]) for r in after["rows"] if r["model_id"].startswith("x/")] == [
        ("judge", 0, 4, 2), ("drafter", 0, 3, 5.75)]


def test_overview_lists_studies_and_paid_records(web_server, plans, tmp_path):  # noqa: F811
    for number, live in ((1, True), (2, False)):
        _record(tmp_path, number, live=live, status="running", stop_reason=None)
    status, body = _request(web_server, "GET", "/api/studies")
    assert status == 200 and body["running"] is False
    assert [s["id"] for s in body["studies"]][0] == "baseline" and body["studies"][0]["ready"]
    assert str(plans) not in json.dumps(body)
    # Each area's own learner, whose score on the simple question the pages hold learned rules against.
    assert {s["id"]: s["learner"] for s in body["studies"]} == {
        "baseline": None, "genai-second-reader": None, "mnist-decisions": None,
        "genai-pairs": "anthropic/claude-sonnet-5-6-low",
        "genai-readers": "anthropic/claude-sonnet-5-6-low", "genai-pairs-2": "anthropic/claude-sonnet-5-6-low",
        **dict.fromkeys(("mnist-qwen4-first", "mnist-qwen4-look-again", "mnist-qwen4-looks", "mnist-qwen4-growth"),
                        "local/qwen4-35b-a3b"),
        **dict.fromkeys(("genai-growth-3", "mnist-growth-3", "genai-tree-4", "mnist-tree-5",
                         "mnist-graph-tree", "genai-round-4", "mnist-round-4", "mnist-graph-tree-4"),
                        "anthropic/claude-haiku-5-5-low")}
    # The studies in which every model takes the same steps. The pages give them a place of their own.
    assert {s["id"] for s in body["studies"] if s["experiment"] == studies.ONE_METHOD} == {
        s["id"] for s in body["studies"] if s["id"].startswith("mnist-qwen4-")}
    # A record whose worker is gone must not read as running.
    assert [(r["study_id"], r["status"], r["stop_reason"]) for r in body["records"]] == [
        ("study-20261222T000001-abcdef", "stopped", "worker_ended")]


def test_a_record_says_who_learned_whatever_its_study_says_now():
    row = dict(role="judge", model_id="openai/gpt-6-luna-low")
    step = lambda *rows: dict(kind="judges", area="Generative_AI", spend=dict(rows=list(rows)) if rows else None)
    record = lambda **more: {"study": "genai-growth-3", "steps": [step(row)], **more}
    assert studies._who_learned(record()) == "openai/gpt-6-luna-low"
    assert studies._who_learned(record(learner="anthropic/claude-haiku-5-5-low")) == "anthropic/claude-haiku-5-5-low"
    planned = next(studies._learner(s) for s in studies.definitions() if s["id"] == "genai-growth-3")
    assert studies._who_learned(record(steps=[step()])) == planned
    assert studies._who_learned(record(study="gone", steps=[step()])) is None


def test_a_record_says_which_experiment_it_is_part_of(web_server, plans, tmp_path):  # noqa: F811
    grew = dict(title="Grow", kind="graph", area="MNIST_Digits", status="completed", records=[],
                answers_of={"grows_on": "study-1: It looks again"})
    _record(tmp_path, 1, study="baseline")
    _record(tmp_path, 2, study="mnist-qwen4-looks")
    # A second model can run under a name that the list does not have. What it grew on tells.
    _record(tmp_path, 3, study="mnist-haiku-growth", steps=[grew])
    _record(tmp_path, 4, study="mnist-haiku-growth", steps=[grew | {"answers_of": {"start": "study-1: It reads"}}])
    found = {one["study_id"][-8:]: one.get("experiment") for one in _request(web_server, "GET", "/api/studies")[1]["records"]}
    assert [*found.values()] == [None, "one method", "one method", None]


def test_growth_on_a_second_look_says_what_that_look_got_alone(web_server, plans, tmp_path):  # noqa: F811
    cycle = lambda k, right, status="accepted": {"k": k, "status": status, "validation_panel": {"correct": right}}
    learned = {"k": 2, "status": "accepted", "learned": [{"title": "4 or 9", "rule": "A 4 can be open.", "accepted": True}]}
    for run, more in (("exp-1", {"grows": "pairs"}), ("exp-2", {})):
        (tmp_path / "data/experiments" / run).mkdir(parents=True)
        (tmp_path / "data/experiments" / run / "experiment.json").write_text(json.dumps({
            "experiment_id": run, "cycles": [cycle(0, 7792, "baseline"), cycle(1, 7947), learned], **more}))
    _record(tmp_path, 1, steps=[dict(title="Grow", kind="graph", area="MNIST_Digits", status="completed", growth={"steps": 2, "kept": 1},
                                     records=[{"kind": "graph", "id": run}]) for run in ("exp-1", "exp-2")])
    pairs, other = (step["growth"] for step in _request(web_server, "GET", "/api/studies")[1]["records"][0]["steps"])
    assert pairs["second_look"] == 7947 and pairs["learned"][0]["text"] == "A 4 can be open."
    assert "second_look" not in other


def test_a_study_whose_worker_is_alive_reads_as_running(web_server, plans, tmp_path):  # noqa: F811
    _record(tmp_path, 1, status="running", stop_reason=None)
    (tmp_path / "data/runs/_jobs/job-1.json").write_text(json.dumps(dict(job_id="job-1", kind="study", study="baseline", pid=os.getpid())))
    body = _request(web_server, "GET", "/api/studies")[1]
    assert (body["running"], body["records"][0]["status"], body["studies"][0]["resume"]) == (True, "running", None)
    # The page cancels a study by its name.
    assert [job["study"] for job in _request(web_server, "GET", "/api/jobs?running=1")[1]["jobs"]] == ["baseline"]


def test_a_running_growth_step_says_how_far_it_is(web_server, plans, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(studies, "_running", lambda registry: [{"kind": "study", "study": "baseline"}])
    step = dict(title="Grow a tree", kind="tree", area="MNIST_Digits", status="running",
                started_at="2026-12-22T21:12:00Z", records=[])
    _record(tmp_path, 1, status="running", stop_reason=None, steps=[step])
    progress = lambda: _request(web_server, "GET", "/api/studies")[1]["records"][0]["steps"][0]["progress"]
    assert progress() is None

    def run(name, area, k, asked=(), **state):
        folder = tmp_path / "data/tree-experiments" / name
        (folder / "trees").mkdir(parents=True)
        (folder / "trees/t1.json").write_text(json.dumps({"nodes": [
            {"kind": "question", "question": text, "provenance": {"cycle": k} if k else None} for k, text in asked] + [{"kind": "leaf"}]}))
        (folder / "experiment.json").write_text(json.dumps(dict(
            experiment_id=name, area=area, k_max=20, cycles=[{"k": n} for n in range(k + 1)]) | state))

    run("texp-20261222T211100-aaaaaa", "MNIST_Digits", 9)       # Started before this step.
    assert progress() is None
    run("texp-20261222T211201-bbbbbb", "MNIST_Digits", 7, current_tree={"max_depth": 2}, grown_tree={"max_depth": 5})
    assert progress() == {"id": "texp-20261222T211201-bbbbbb", "done": 7, "tries": 0, "of": 20, "depth": 2, "learned": []}
    # Steps can run at once, so a study may name each one's run.
    run("texp-20261222T211202-cccccc", "MNIST_Digits", 3)
    # The first question is given, not learned. One that helps in several branches is one question.
    run("texp-20261222T211203-dddddd", "MNIST_Digits", 2, current_tree={"version": "t1"},
        asked=[(None, "Which digit?"), (2, "Is it round?"), (1, "Is it tall?"), (2, "Is it round?")])
    assert progress()["learned"] == [{"k": 1, "text": "Is it tall?", "branches": 1}, {"k": 2, "text": "Is it round?", "branches": 2}]
    _record(tmp_path, 1, status="running", stop_reason=None, steps=[step | {"run_id": "texp-20261222T211201-bbbbbb"}])
    assert progress()["id"] == "texp-20261222T211201-bbbbbb"


def test_a_growing_step_counts_toward_its_study_before_it_is_done(web_server, plans, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(studies, "_running", lambda registry: [{"kind": "study", "study": "baseline"}])
    block = lambda model, usd: {"schema": 1, "total_usd": usd, "unattributed_usd": 0.0, "rows": [dict(
        step=3, stage="training", role="judge", model_id=model, calls=4, input_tokens=1, cached_input_tokens=0,
        output_tokens=1, cost_usd=usd)]}
    run = tmp_path / "data/experiments/exp-20261222T211300-aaaaaa/experiment.json"
    run.parent.mkdir(parents=True)
    run.write_text(json.dumps(dict(experiment_id=run.parent.name, area="MNIST_Digits", k_max=20, cycles=[{"k": 3}],
                                   spend=block("model-b", 1.5))))
    done = dict(title="Read", kind="judges", area="MNIST_Digits", status="completed", cost_usd=0.5, records=[], spend=block("model-a", 0.5))
    grows = dict(title="Grow a graph", kind="graph", area="MNIST_Digits", status="running", cost_usd=0.0, records=[], run_id=run.parent.name)
    _record(tmp_path, 1, status="running", stop_reason=None, steps=[done, grows], cost_usd_total=0.5, spend=block("model-a", 0.5))
    [study] = _request(web_server, "GET", "/api/studies")[1]["records"]
    assert (study["cost_usd_total"], study["spend"]["total_usd"], study["spend"]["unattributed_usd"]) == (2.0, 2.0, 0.0)
    assert {row["model_id"]: row["cost_usd"] for row in study["spend"]["rows"]} == {"model-a": 0.5, "model-b": 1.5}
    assert study["steps"][1]["cost_usd"] == study["steps"][1]["spend"]["total_usd"] == 1.5
    assert study["steps"][1]["progress"]["done"] == 3 and "spend" not in study["steps"][1]["progress"]
    # A new baseline is a run without iterations. It costs, but nothing grows.
    run.write_text(run.read_text().replace('"k_max": 20', '"k_max": 0'))
    [step] = _request(web_server, "GET", "/api/studies")[1]["records"][0]["steps"][1:]
    assert (step["cost_usd"], step["progress"]) == (1.5, None)


def test_the_step_of_a_killed_worker_reads_as_stopped_with_its_cost_and_run(web_server, plans, tmp_path):  # noqa: F811
    run = tmp_path / "data/experiments/exp-20261222T211300-aaaaaa/experiment.json"
    run.parent.mkdir(parents=True)
    run.write_text(json.dumps(dict(experiment_id=run.parent.name, area="MNIST_Digits", k_max=20, cycles=[{"k": 3}],
                                   spend=dict(schema=1, total_usd=1.5, unattributed_usd=0.0, rows=[]))))
    open_step = dict(title="Grow a graph", kind="graph", area="MNIST_Digits", status="running", cost_usd=0.0, records=[], run_id=run.parent.name)
    _record(tmp_path, 1, status="running", stop_reason=None, steps=[open_step, open_step | dict(kind="judges", run_id=None)],
            cost_usd_total=0.5, spend=dict(schema=1, total_usd=0.5, unattributed_usd=0.0, rows=[]))
    [study] = _request(web_server, "GET", "/api/studies")[1]["records"]
    grew, read = study["steps"]
    assert (study["stop_reason"], study["cost_usd_total"], grew["status"], grew["cost_usd"], read["status"]) == ("worker_ended", 2.0, "stopped", 1.5, "stopped")
    assert grew["records"] == [{"kind": "graph", "id": run.parent.name}] and "progress" not in grew


def test_a_stopped_final_reading_says_how_often_everything_was_to_be_read(web_server, plans, tmp_path):  # noqa: F811
    folder = tmp_path / "data/final-readings/final-1"
    folder.mkdir(parents=True)
    (folder / "final.json").write_text(json.dumps(dict(status="stopped", primary_readings=5, runs=[
        dict(kind="judges", ids=["20261223T000000-aaaaaaaa"]), dict(kind="tree", ids=["texp-2"])])))
    read = lambda status, **final: dict(title="Read", kind="final", area="MNIST_Digits", status=status, **final,
                                        records=[dict(kind="final", id="final-1")])
    _record(tmp_path, 1, steps=[read("stopped", final={"verdicts": {}}), read("completed", final={"verdicts": {}}), read("stopped")])
    stopped, done, empty = _request(web_server, "GET", "/api/studies")[1]["records"][0]["steps"]
    assert stopped["final"]["readings_due"] == 5 and stopped["reads"] == ["texp-2"]
    assert "readings_due" not in done["final"] and "final" not in empty


def test_a_final_reading_says_when_an_earlier_study_read_its_images(web_server, plans, tmp_path):  # noqa: F811
    read = lambda images, *ids: dict(title="Read", kind="final", area="MNIST_Digits", status="completed", split_fingerprint=images,
                                     records=[dict(kind="final", id=run) for run in ids])
    _record(tmp_path, 1, steps=[read("a", "final-1"), read("a", "final-2"), read("c")])
    _record(tmp_path, 2, steps=[read("a", "final-3"), read("b", "final-4"), read("c", "final-5")])
    newer, older = _request(web_server, "GET", "/api/studies")[1]["records"]
    assert [step.get("read_before") for step in older["steps"]] == [False, False, None]
    assert [step.get("read_before") for step in newer["steps"]] == [True, False, False]


def test_a_final_set_with_images_that_another_step_had_used_says_how_many(web_server, plans, tmp_path):  # noqa: F811
    read = lambda plan, kind="final": dict(title="Read", kind=kind, area="MNIST_Digits", status="completed", plan=plan, records=[])
    fourth = "MNIST-20000.fourth.final.json"
    _record(tmp_path, 1, steps=[read(fourth), read("MNIST-20000.final.json"), read(fourth, "judges")])
    [study] = _request(web_server, "GET", "/api/studies")[1]["records"]
    assert [step.get("used_before") for step in study["steps"]] == [410, None, None]


def test_a_step_with_a_practice_plan_says_that_it_reads_two_halves(web_server, plans, tmp_path):  # noqa: F811
    read = lambda plan, kind="judges": dict(title="Read", kind=kind, area="MNIST_Digits", status="completed", plan=plan, records=[])
    practice, other = "MNIST-qwen4-first.validation.json", "MNIST-20000.validation.json"
    (plans / practice).write_text(json.dumps(dict(development_only=True, manifest="m.jsonl", leak_checks={"practice_on_training_images": True})))
    _record(tmp_path, 1, steps=[read(practice), read(other), read("gone.json"), read(practice, "final")])
    [study] = _request(web_server, "GET", "/api/studies")[1]["records"]
    assert [step.get("halves") for step in study["steps"]] == [True, None, None, None]


def test_a_form_that_kept_nothing_counts_as_a_comparison_in_older_readings(web_server, plans, tmp_path):  # noqa: F811
    row = dict(n=4000, readings=1, requests=4000, right_before=3800, right_after=3809, missing_before=0, missing_after=1,
               fixed=13, broken=4, gain=9.0, p=0.049042, p_adjusted=0.049042, verdict="better", why="more images right",
               accuracy=dict(change=0.00225, low=0.0002, high=0.0043))
    other = "second look, six similar digits and hard cases"
    read = lambda learned, rows: dict(title="Read", kind="final", area="MNIST_Digits", status="completed", records=[
        dict(kind="final", id="final-1")], final=dict(policies=[dict(name=name, learned=n) for name, n in learned.items()],
                                                      against_second_look=rows, against_level_0=rows, against_vote=rows))
    _record(tmp_path, 1, steps=[read({"graph": 0, "tree": 3}, {"tree": row}), read({"graph": 2, "tree": 3}, {"tree": row}),
                                read({"graph": 0, "tree": 3}, {"tree": row, other: row}), read({"graph": 0, "tree": 0}, {})])
    found = [step["final"] for step in _request(web_server, "GET", "/api/studies")[1]["records"][0]["steps"]]
    for name in ("against_second_look", "against_level_0"):
        tree, graph = (found[0][name][arm] for arm in ("tree", "graph"))
        assert (tree["verdict"], tree["p_adjusted"], tree["fixed"]) == ("no answer", 0.098084, 13)
        assert (graph["right_before"], graph["right_after"], graph["fixed"], graph["p"]) == (3800, 3800, 0, 1)
        # A graph that kept rules and was not read yet is no comparison, nor is one that may have grown on another look.
        assert found[1][name] == {"tree": row} and found[2][name] == {"tree": row, other: row} and not found[3][name]
    # What was compared besides stays as the reading wrote it, and so does its file.
    assert found[0]["against_vote"] == {"tree": row}
    assert json.loads(next(tmp_path.glob("data/studies/*/study.json")).read_text())["steps"][0]["final"][
        "against_second_look"] == {"tree": row}


def test_a_policy_tested_twice_on_the_same_images_counts_once(web_server, plans, tmp_path):  # noqa: F811
    def read(images, policies, **final):
        return dict(title="Read", kind="final", area="Generative_AI", status="completed", split_fingerprint=images, records=[dict(kind="final", id="f")],
                    final=dict(policies=[dict(name=name, record=run) for name, run in policies.items()], **final))
    best = dict(best_start="opus", against_best_start={"graph": {"right_before": 1436}, "tree": {"right_before": 1436}})
    rows = [dict(step=0, policy="simple question", reader=reader, reading=1, readings=n) for reader, n in (("sonnet", 2), ("opus", 1))]
    _record(tmp_path, 1, steps=[read("a", {"graph": "exp-1", "tree": "texp-1"}, best_start=None, against_best_start=None)])
    _record(tmp_path, 2, steps=[read("a", {"graph": "exp-1", "tree": "texp-2", "tree with one reader": "texp-1"}, **best), read("b", {"graph": "exp-1"})], results=rows)
    newer, older = _request(web_server, "GET", "/api/studies")[1]["records"]
    assert [step["tested_before"] for step in newer["steps"] + older["steps"]] == [["graph", "tree with one reader"], [], []]
    # The later study held the graph against the best model. That stands beside the first test, too.
    got = older["steps"][0]["final"]
    assert (got["best_start"], got["against_best_start"], got["best_start_later"], got["best_start_readings"]) == ("opus", {"graph": {"right_before": 1436}}, True, 1)
    assert "best_start_later" not in newer["steps"][0]["final"] and newer["steps"][0]["final"]["best_start_readings"] == 1


def test_growth_shows_what_it_learned_and_any_remark_about_its_run(web_server, plans, tmp_path, monkeypatch):  # noqa: F811
    agreed = studies._agreed()
    monkeypatch.setattr(studies, "_agreed", lambda: agreed | {"remarks": {"texp-1": "It misread the question."}})
    tree = {"cycles": [{"k": 1}], "current_tree": {"version": "t1"}, "grown_tree": {"version": "k3"}}
    for folder, run, state in (
            ("experiments", "exp-1", {"cycles": [{"k": 0}, {"k": 1, "learned": [
                {"title": "Shape", "rule": "Flag a closed loop.", "accepted": True}, {"rule": "Flag thin ink.", "accepted": False}]}]}),
            ("tree-experiments", "texp-1", tree), ("tree-experiments", "texp-2", tree)):
        (tmp_path / "data" / folder / run / "trees").mkdir(parents=True)
        (tmp_path / "data" / folder / run / "experiment.json").write_text(json.dumps(dict(experiment_id=run) | state))
        for version, asked in (("t1", ["Is it round?"]), ("k3", ["Is it round?", "Is it thin?", "Is it thin?"])):
            (tmp_path / "data" / folder / run / "trees" / f"{version}.json").write_text(json.dumps({"nodes": [
                {"kind": "question", "question": text, "provenance": {"cycle": 1}} for text in asked]}))
    grow = lambda kind, run, group, kept: dict(title="Grow", kind=kind, area="Flagged_Digits", group=group, status="completed",
                                               records=[{"kind": kind, "id": run}], growth={"steps": 1, "kept": kept} | ({"grown": {"kept": 3}} if kind == "tree" else {}))
    read = lambda group: dict(title="Read", kind="final", area="Flagged_Digits", group=group, status="waiting", records=[])
    _record(tmp_path, 1, steps=[grow("graph", "exp-1", "Rule 1", 1), grow("tree", "texp-1", "Rule 1", 0), read("Rule 1"),
                                grow("tree", "texp-2", "Rule 2", 1), read("Rule 2")])
    graph, tree, final, second, other = _request(web_server, "GET", "/api/studies")[1]["records"][0]["steps"]
    assert graph["growth"]["learned"] == [{"k": 1, "title": "Shape", "text": "Flag a closed loop."}]
    assert second["growth"]["learned"] == [{"k": 1, "text": "Is it round?", "branches": 1}]
    assert second["growth"]["grown"] == {"kept": 3, "questions": 2}
    assert "learned" not in tree["growth"]
    assert tree["remarks"] == final["remarks"] == {"tree": "It misread the question."}
    assert "remarks" not in second and "remarks" not in other


def test_a_learned_rule_brings_its_example_pictures(web_server, plans, tmp_path):  # noqa: F811
    # A picture that the site does not show keeps its label and has no address.
    folder = tmp_path / "data/images/mnist-classification/study-training"
    folder.mkdir(parents=True)
    for name in ("trn2k_0001.png", "fin1k_0002.png"):
        (folder / name).write_bytes(b"")
    manifest = tmp_path / "data/images/mnist-classification/manifests/combined_labels.jsonl"
    manifest.parent.mkdir()
    manifest.write_text("".join(json.dumps({"sample_id": i, "split": split, "repo_rel_path": f"data/{i}.png"}) + "\n"
                                for i, split in (("train_00003", "dev_golden"), ("bench_00001", "validation"))))
    pictures = [{"label": label, "image_id": i} for label, i in (
        ("8", "trn2k_0001"), ("9", "fin1k_0002"), ("3", "train_00003"), ("1", "bench_00001"))]
    rule = {"rule": "Compare the image with the labeled examples of this rule.", "examples": pictures}
    run = tmp_path / "data/experiments/exp-20261223T010000-abcdef"
    run.mkdir(parents=True)
    (run / "experiment.json").write_text(json.dumps({
        "experiment_id": run.name, "area": "MNIST_Digits", "status": "completed",
        "pool": [rule | {"tried": [{"step": 1, "outcome": "refused in training"}, {"step": 2, "outcome": "kept"}]}, {"tried": []}],
        "cycles": [{"k": 1}, {"k": 2, "learned": [{"title": "8 or 9", "rule": rule["rule"], "accepted": True}]}]}))
    tens = tmp_path / "data/experiments/exp-20261222T010000-abcdef"
    tens.mkdir(parents=True)
    (tens / "experiment.json").write_text(json.dumps({"experiment_id": tens.name, "batch_size": 10, "cycles": []}))
    judged = tmp_path / "data/runs/20261223T000000-abcdef"
    judged.mkdir(parents=True)
    (judged / "run_manifest.json").write_text(json.dumps({"batch_size": 1}))
    _record(tmp_path, 1, steps=[
        dict(title="Read", kind="judges", area="MNIST_Digits", status="completed", records=[{"kind": "judges", "id": judged.name}]),
        dict(title="Grow", kind="graph", area="MNIST_Digits", status="completed", records=[{"kind": "graph", "id": run.name}], growth={"steps": 2, "kept": 1}),
        dict(title="Final", kind="final", area="MNIST_Digits", status="completed", records=[{"kind": "final", "id": "final-1"}],
             final={"picture_sets": {"drawn by chance": [pictures[:1], pictures[2:]]}})])
    _record(tmp_path, 2, steps=[dict(title="Grow", kind="graph", area="MNIST_Digits", status="completed", records=[{"kind": "graph", "id": tens.name}])])
    _record(tmp_path, 3)
    without, ten, record = _request(web_server, "GET", "/api/studies")[1]["records"]
    assert (without["per_request"], ten["per_request"], record["per_request"]) == (None, 10, 1)
    shown = [{"label": "8", "src": "data/images/mnist-classification/study-training/trn2k_0001.png"}, {"label": "9", "src": None},
             {"label": "3", "src": "data/train_00003.png"}, {"label": "1", "src": None}]
    assert record["steps"][1]["growth"]["learned"] == [{"k": 2, "title": "8 or 9", "text": rule["rule"], "examples": shown}]
    # So do the pictures that stood beside the graph's in a final test.
    assert record["steps"][2]["final"]["picture_sets"] == {"drawn by chance": [shown[:1], shown[2:]]}
    pool = _request(web_server, "GET", f"/api/experiments/{run.name}")[1]["pool"]
    assert pool[0]["examples"] == shown and "examples" not in pool[1]


def test_a_reading_lists_validation_answers_of_a_listed_study_only(web_server, plans, tmp_path):  # noqa: F811
    listed, other, earlier = (f"zs-20261222T000000-{c * 6}" for c in "abc")
    _record(tmp_path, 1, status="completed", stop_reason=None, steps=[dict(
        records=[dict(kind="direct", id=listed), dict(kind="graph", id=other)],
        earlier_tries=[dict(records=[dict(kind="direct", id=earlier)])])])
    (plans / "m.jsonl").write_text(json.dumps(dict(sample_id="a", repo_rel_path="data/images/a.png")) + "\n")
    call = dict(truth="1", pred_plain_rule="7", confidence=.8, cost_usd=.001, error=None, set="validation")
    for name in (listed, other, earlier):
        folder = tmp_path / "data/zero-shot" / name
        folder.mkdir(parents=True)
        (folder / "calls.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (
            {**call, "image_id": "b", "pred_plain_rule": None, "error": "refusal"}, {**call, "image_id": "a"},
            {**call, "image_id": "sealed", "set": "benchmark"})))
    run = tmp_path / "data/zero-shot" / listed / "run.json"
    path = "/api/studies/readings/"
    # Canceled before its summary was written: the answers are still there.
    assert _request(web_server, "GET", path + listed)[1]["status"] == "canceled"
    assert len(_request(web_server, "GET", path + earlier)[1]["answers"]) == 2
    run.write_text(json.dumps(dict(run_id=listed, status="incomplete", manifest=str(plans / "m.jsonl"),
                                   split_plan="private/p.json", known_cost_usd=.002,
                                   scores=dict(validation=dict(n=2), benchmark=dict(n=1)))))
    status, body = _request(web_server, "GET", path + listed)
    assert status == 200 and body["known_cost_usd"] == .002 and body["scores"] == dict(n=2)
    assert [(a["image_id"], a["answer"], a["error"], a["repo_rel_path"]) for a in body["answers"]] == [
        ("a", "7", None, "data/images/a.png"), ("b", None, "refusal", None)]
    assert "private" not in json.dumps(body) and str(plans) not in json.dumps(body)
    for unknown in (other, "zs-1", "..", "%2e%2e"):
        assert _request(web_server, "GET", path + unknown)[0] == 404


def test_a_step_that_stopped_still_shows_what_its_judges_answered(web_server, plans, tmp_path):  # noqa: F811
    key, other = "exp-20261222T000000-aaaaaa", "exp-20261222T000000-bbbbbb"
    _record(tmp_path, 1, steps=[dict(area="Generative_AI", plan="GenAI-1000.validation.json", status="stopped",
                                     records=[dict(kind="graph", id=key)])])
    (plans / "m.jsonl").write_text("".join(json.dumps(dict(
        sample_id=image, label=label, truth_tier="gold_candidate", split="dev_golden",
        repo_rel_path=f"data/images/{image}.jpg")) + "\n" for image, label in (("a", "ai_generated"), ("b", "not_ai_generated"))))
    for name in (key, other):
        folder = tmp_path / "data/experiments" / name
        folder.mkdir(parents=True)
        (folder / "experiment.json").write_text(json.dumps(dict(
            experiment_id=name, status="failed", area="Generative_AI",
            passes=[dict(run_id="first"), dict(run_id="last", step=2, stage="validation")])))
    path = "/api/studies/readings/"
    assert _request(web_server, "GET", path + key)[0] == 404  # nothing was answered yet
    folder = tmp_path / "data/runs/last"
    folder.mkdir(parents=True)
    (folder / "run_manifest.json").write_text(json.dumps(dict(
        status="failed", sample_manifest_path=str(plans / "m.jsonl"),
        models=[dict(model_id="x/one"), dict(model_id="x/two")])))
    vote = dict(confidence=.9, justification="Smooth skin.", cost_usd=.1, prepared_image_sha256="f" * 64)
    (folder / "label_votes.jsonl").write_text("".join(json.dumps(
        {**vote, "image_id": image, "model_id": judge, "labeler_id": judge, "label": label}) + "\n"
        for image, judge, label in (("b", "x/one", "gen_ai"), ("a", "x/one", "gen_ai"), ("a", "x/two", "not_gen_ai"))))
    status, body = _request(web_server, "GET", path + key)
    assert status == 200 and body["judges"] == ["x/one", "x/two"] and body["run_id"] == "last"
    assert body["last_pass"] == dict(step=2, stage="validation") and str(plans) not in json.dumps(body)
    said = dict(confidence=.9, justification="Smooth skin.")
    assert body["answers"] == [
        dict(image_id="a", truth="gen_ai", repo_rel_path="data/images/a.jpg",
             judges={"x/one": dict(label="gen_ai", **said), "x/two": dict(label="not_gen_ai", **said)}),
        dict(image_id="b", truth="not_gen_ai", repo_rel_path="data/images/b.jpg",
             judges={"x/one": dict(label="gen_ai", **said)})]
    assert _request(web_server, "GET", path + other)[0] == 404


def test_the_judges_training_answers_and_a_completed_final_reading_are_listed(web_server, plans, tmp_path):  # noqa: F811
    judged, final = "20261222T000000-abcdef12", "final-20261222T000000-abcdef"
    # The stopped hidden-rule study is no longer listed. Its records stay readable.
    step = dict(area="Flagged_Digits", plan="Flags-simple.final.json", status="completed")
    shutil.copy(plans / "GenAI-5760.final.json", plans / step["plan"])
    _record(tmp_path, 1, status="completed", stop_reason=None, steps=[
        {**step, "records": [dict(kind="judges", id=judged)]}, {**step, "records": [dict(kind="final", id=final)]}])
    (plans / "m.jsonl").write_text("".join(json.dumps(dict(
        sample_id=image, label=label, truth_tier="gold_candidate", split="dev_golden", repo_rel_path=f"{image}.png"))
        + "\n" for image, label in (("a", "flag"), ("b", "no_flag"))))
    path = "/api/studies/readings/"
    for name in (judged, final):
        assert _request(web_server, "GET", path + name)[0] == 404
    run = tmp_path / "data/runs" / judged
    run.mkdir(parents=True)
    (run / "run_manifest.json").write_text(json.dumps(dict(status="completed", models=[dict(model_id="x/one")])))
    vote = dict(image_id="a", label="no_flag", confidence=.9)
    (run / "label_votes.jsonl").write_text("".join(json.dumps({**vote, "model_id": judge, "labeler_id": judge, **gave}) + "\n" for judge, gave in (
        ("x/one", dict(justification="A 3.")), ("decisions/local/two", dict(justification="", probabilities=dict(flag=.1, no_flag=.9))))))
    body = _request(web_server, "GET", path + judged)[1]
    assert [(a["image_id"], a["truth"], a["judges"]["x/one"]["label"]) for a in body["answers"]] == [("a", "flag", "no_flag")]
    said = body["answers"][0]["judges"]     # A Decisions model gives probabilities in place of a reason.
    assert "probabilities" not in said["x/one"] and said["decisions/local/two"]["probabilities"] == dict(flag=.1, no_flag=.9)
    # The final images stay unlisted until every reader has read them.
    folder = tmp_path / "data/final-readings" / final
    folder.mkdir(parents=True)
    column = dict(policy="graph", reader="x/one", answers=["flag", None])
    (folder / "answers.json").write_text(json.dumps(dict(images=["a", "b"], truth=["flag", "no_flag"], columns=[column, {**column, "reading": 2}])))
    for state, found in (("stopped", 404), ("completed", 200)):
        (folder / "final.json").write_text(json.dumps(dict(
            reading_id=final, status=state, area="Flagged_Digits", primary_reader="x/one", manifest_sha256="0" * 64)))
        status, body = _request(web_server, "GET", path + final)
        assert status == found
    assert body["columns"] == [dict(policy="graph", reader="x/one", reading=n) for n in (1, 2)]
    assert body["primary_reader"] == "x/one"
    assert body["answers"] == [
        dict(image_id="a", truth="flag", repo_rel_path="a.png", said=["flag", "flag"]),
        dict(image_id="b", truth="no_flag", repo_rel_path="b.png", said=[None, None])]
