"""Starting an agreed study from the site."""
import json
import os

import pytest

from pipeline.web import run_registry, studies, study as standard
from tests.test_web_tree_api import _request, web_server  # noqa: F401

PATH = "/api/studies/start"


@pytest.fixture
def plans(tmp_path, monkeypatch):
    """Private plans for every listed study."""
    folder = tmp_path / "plans"
    folder.mkdir()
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
    # The serving computer adds the archives of other checkouts to the command.
    monkeypatch.setattr(run_registry, "EXPERIMENT_ARCHIVES", ())
    return jobs


def _start(server, **body):
    return _request(server, "POST", PATH, launch_pin=os.environ["RUSH_LAUNCH_CODE"], **body)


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
    monkeypatch.setattr(run_registry.RunRegistry, "list_jobs",
                        lambda self, running_only=False: [{"kind": "experiment"}])
    assert _start(web_server, study="baseline", allow_spend=True)[1]["error"]["code"] == "run_in_flight"
    (plans / "m.jsonl").unlink()
    assert _start(web_server, study="baseline", allow_spend=True)[1]["error"]["code"] == "study_not_ready"
    assert not launched and not studies.ready(studies.definitions()[0])


def test_overview_lists_studies_and_paid_records(web_server, plans, tmp_path):  # noqa: F811
    for number, live in ((1, True), (2, False)):
        folder = tmp_path / f"data/studies/study-20261222T00000{number}-abcdef"
        folder.mkdir(parents=True)
        (folder / "study.json").write_text(json.dumps(dict(
            study_id=folder.name, live=live, status="running", stop_reason=None, steps=[])))
    status, body = _request(web_server, "GET", "/api/studies")
    assert status == 200 and body["running"] is False
    assert [s["id"] for s in body["studies"]][0] == "baseline" and body["studies"][0]["ready"]
    assert str(plans) not in json.dumps(body)
    # A record whose worker is gone must not read as running.
    assert [(r["study_id"], r["status"], r["stop_reason"]) for r in body["records"]] == [
        ("study-20261222T000001-abcdef", "stopped", "worker_ended")]


def test_a_reading_lists_validation_answers_of_a_listed_study_only(web_server, plans, tmp_path):  # noqa: F811
    listed, other = "zs-20261222T000000-aaaaaa", "zs-20261222T000000-bbbbbb"
    study = tmp_path / "data/studies/study-20261222T000001-abcdef"
    study.mkdir(parents=True)
    (study / "study.json").write_text(json.dumps(dict(
        study_id=study.name, live=True, status="completed", stop_reason=None,
        steps=[dict(records=[dict(kind="direct", id=listed), dict(kind="graph", id=other)])])))
    (plans / "m.jsonl").write_text(json.dumps(dict(sample_id="a", repo_rel_path="data/images/a.png")) + "\n")
    call = dict(truth="1", pred_plain_rule="7", confidence=.8, cost_usd=.001, error=None, set="validation")
    for name in (listed, other):
        folder = tmp_path / "data/zero-shot" / name
        folder.mkdir(parents=True)
        (folder / "calls.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (
            {**call, "image_id": "b", "pred_plain_rule": None, "error": "refusal"}, {**call, "image_id": "a"},
            {**call, "image_id": "sealed", "set": "benchmark"})))
    run = tmp_path / "data/zero-shot" / listed / "run.json"
    path = "/api/studies/readings/"
    # Canceled before its summary was written: the answers are still there.
    assert _request(web_server, "GET", path + listed)[1]["status"] == "canceled"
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
