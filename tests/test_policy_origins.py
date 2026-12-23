"""Which run made each policy version."""
import json

from pipeline.web.handlers_policy import handle_policy_versions
from pipeline.web.policy_origins import read_before

AREA = "MNIST_Digits"


def _run(root, number, base, *kept, area=AREA):
    """Run ``number`` from ``base``, which kept a version in each of its first steps."""
    name = f"exp-20261222T0000{number:02d}-abcdef"
    folder = root / "data/experiments" / name
    folder.mkdir(parents=True)
    (folder / "experiment.json").write_text(json.dumps(dict(
        experiment_id=name, area=area, base_version=base, started_at=f"2026-12-22T00:00:{number:02d}Z",
        cycles=[{"k": 0, "status": "baseline"}, *({"k": k, "status": "accepted", "new_version": v} for k, v in enumerate(kept, 1)),
                {"k": len(kept) + 1, "status": "rejected", "new_version": None}])))
    return name


def test_versions_name_the_run_that_made_them_and_how_far_it_was(tmp_path):
    (tmp_path / "policy-graph" / AREA / "v0.0").mkdir(parents=True)
    old, new = _run(tmp_path, 1, "v0.1", "v1.1", "v1.2"), _run(tmp_path, 2, "v0.0", "v1.1", "v2.4")
    _run(tmp_path, 3, "v0.0")
    _run(tmp_path, 4, "v0.0", "v9.1", area="Generative_AI")
    (tmp_path / "data/experiments/exp-broken").mkdir()
    (tmp_path / "data/experiments/exp-broken/experiment.json").write_text("{")
    status, found = handle_policy_versions(tmp_path, area=AREA)
    assert status == 200
    assert found["made_by"] == {
        "v1.1": {"run": new, "from": "v0.0", "change": 1, "of": 2},     # Both runs used this number.
        "v1.2": {"run": old, "from": "v0.1", "change": 2, "of": 2},
        "v2.4": {"run": new, "from": "v0.0", "change": 2, "of": 2}}


def test_what_the_judges_had_read_when_a_rule_took_a_picture_in(tmp_path):
    vote = lambda label, sure=None: {"label": label, "confidence": sure}  # noqa: E731
    cycle = {"status": "accepted", "new_version": "v3.1",
             "learned": [{"node_id": "MD.learned.rule_001", "change": "added"}, {"node_id": "MD.digit.8", "change": "reworded"}],
             "anchors": [{"image_id": "one", "votes": [vote("9", 0.93)]},
                         {"image_id": "agreed", "votes": [vote("2", 0.8), vote("2", 0.6)]},
                         {"image_id": "split", "votes": [vote("2"), vote("7")]},
                         {"image_id": "refused", "votes": [vote(None)]}, {"votes": [vote("1")]}, {"image_id": "none"}],
             "aligned_anchors": [{"image_id": "right", "votes": [vote("8", 0.7)]}]}
    run = tmp_path / "data/experiments/exp-20261223T000001-abcdef"
    run.mkdir(parents=True)
    dropped = {**cycle, "status": "rejected", "new_version": None, "learned": [{"node_id": "MD.learned.rule_002", "change": "added"}]}
    (run / "experiment.json").write_text(json.dumps({"area": AREA, "base_version": "v0.0", "started_at": "2026-12-23T00:00:01Z",
                                                     "cycles": [{"k": 0, "status": "baseline"}, cycle, dropped]}))
    # Several judges have no one certainty, and where they disagree there is no one answer.
    assert read_before(tmp_path, AREA, "v3.1") == {"MD.learned.rule_001": {
        "one": {"read": "9", "sure": 0.93}, "agreed": {"read": "2"}, "right": {"read": "8", "sure": 0.7}}}
    assert read_before(tmp_path, AREA, "v3.2") == read_before(tmp_path, "Generative_AI", "v3.1") == {}
