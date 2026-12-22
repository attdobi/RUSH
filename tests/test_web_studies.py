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
    assert state["experiment_config"]["cap_usd"] == 4 and argv[-2:] == ["--live", "--allow-spend"]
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
            study_id=folder.name, live=live, status="running", stop_reason=None)))
    status, body = _request(web_server, "GET", "/api/studies")
    assert status == 200 and body["running"] is False
    assert [s["id"] for s in body["studies"]][0] == "baseline" and body["studies"][0]["ready"]
    assert str(plans) not in json.dumps(body)
    # A record whose worker is gone must not read as running.
    assert [(r["study_id"], r["status"], r["stop_reason"]) for r in body["records"]] == [
        ("study-20261222T000001-abcdef", "stopped", "worker_ended")]
