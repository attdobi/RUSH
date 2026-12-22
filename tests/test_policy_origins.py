"""What each policy version was grown from, and which runs belong in the archive."""
import json

from pipeline.web import policy_origins
from pipeline.web.handlers_experiment import handle_adjudication_queue, handle_list_experiments
from pipeline.web.handlers_policy import handle_policy_versions

AREA = "MNIST_Digits"


def _version(root, *versions, area=AREA):
    for version in versions:
        folder = root / "policy-graph" / area / version
        folder.mkdir(parents=True)
        (folder / "MD.root.md").write_text("---\nid: MD.root\ntitle: Root\nnode_type: root\nparent: null\n---\n# Root\n")


def _run(root, number, base, *kept, area=AREA, status="completed", **state):
    """Run ``number`` from ``base``, which kept a version in each of its first steps."""
    name = f"exp-20261222T0000{number:02d}-abcdef"
    folder = root / "data/experiments" / name
    folder.mkdir(parents=True)
    (folder / "experiment.json").write_text(json.dumps(dict(
        experiment_id=name, run_number=number, area=area, base_version=base, status=status, dry_run=False,
        started_at=f"2026-12-22T00:00:{number:02d}Z",
        cycles=[{"k": 0, "status": "baseline"}, *({"k": k, "status": "accepted", "new_version": v} for k, v in enumerate(kept, 1)),
                {"k": len(kept) + 1, "status": "rejected", "new_version": None}]) | state))
    return name


def _origins(root):
    status, payload = handle_policy_versions(root, area=AREA)
    assert status == 200
    return payload


def test_the_newest_finished_run_from_the_bare_question_opens_first(tmp_path):
    _version(tmp_path, "v0.0", "v0.1", "v1.1", "v2.1", "v3.1", "v3.2", "v4.1")
    _run(tmp_path, 1, "v0.1", "v1.1")
    _run(tmp_path, 2, "v1.1", "v2.1")
    assert _origins(tmp_path)["opens_on"] == "v0.0"             # No run from the bare question kept a rule.
    _run(tmp_path, 3, "v0.0", "v3.1", "v3.2")
    _run(tmp_path, 4, "v0.0", "v4.1", status="running")
    _run(tmp_path, 5, "v0.0")
    _run(tmp_path, 6, "v0.0", "v6.1", area="Generative_AI")
    found = _origins(tmp_path)
    assert found["opens_on"] == "v3.2"
    assert found["archived"] == ["v0.1", "v1.1", "v2.1"]
    assert found["grew_from"] == {"v1.1": "v0.1", "v2.1": "v1.1", "v3.1": "v0.0", "v3.2": "v3.1", "v4.1": "v0.0"}


def test_a_version_number_used_twice_belongs_to_the_newer_run(tmp_path):
    _version(tmp_path, "v0.0", "v0.1", "v1.1")
    old = _run(tmp_path, 1, "v0.1", "v1.1")
    _run(tmp_path, 2, "v0.0", "v1.1")
    found = _origins(tmp_path)
    assert (found["opens_on"], found["archived"]) == ("v1.1", ["v0.1"])
    assert policy_origins.archived_runs(tmp_path) == {old}


def test_without_a_bare_question_nothing_is_chosen(tmp_path):
    _version(tmp_path, "v0.1")
    assert _origins(tmp_path)["opens_on"] is None


def test_runs_and_review_items_say_when_they_are_archived(tmp_path):
    def flagged(*images):
        return {"items": [{"image_id": image, "sha256": image, "split": "dev_golden", "avg_confidence": 0.5, "source": {},
                           "gradient": {}, "consensus": {}, "votes": []} for image in images]}
    old = _run(tmp_path, 1, "v0.1", readjudication=flagged("both", "old"))
    new = _run(tmp_path, 2, "v0.0", readjudication=flagged("both", "new"))
    runs = handle_list_experiments(tmp_path)[1]["experiments"]
    assert {run["experiment_id"]: run["archived"] for run in runs} == {old: True, new: False}
    items = handle_adjudication_queue(tmp_path, {"area": AREA})[1]["items"]
    assert {item["image_id"]: item["archived"] for item in items} == {"both": False, "old": True, "new": False}
