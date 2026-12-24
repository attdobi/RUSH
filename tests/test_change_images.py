"""The images behind the changes that a run kept."""
import json

import pytest

from pipeline.web import change_images
from pipeline.web._safety import APIError

RUN = "exp-20261223T000001-abcdef"
AREA = "MNIST_Digits"
A, B, C = "judge-a", "judge-b", "judge-c"


def _pass(root, name, answers, *, truth="8", rule="MD.digit.8"):
    """A stored validation pass. ``answers`` maps an image to what each judge said, in the order A, B, C."""
    folder = root / "data/runs" / name / "scoring"
    folder.mkdir(parents=True)
    (folder / "misalignment.json").write_text(json.dumps({"records": [
        {"image_id": image, "repo_rel_path": f"data/{image}.png", "sme_truth": truth, "votes": [
            {"labeler_id": judge, "label": label, "confidence": 0.9, "l2_label": rule, "policy_citations": [rule, "MD.extra"],
             "why": f"{name} said {label}"} for judge, label in zip((A, B, C), said)]}
        for image, said in answers.items()]}))
    return name


def _run(root, *cycles, base="v0.0"):
    folder = root / "data/experiments" / RUN
    folder.mkdir(parents=True)
    (folder / "experiment.json").write_text(json.dumps(
        {"experiment_id": RUN, "area": AREA, "base_version": base, "started_at": "2026-12-23T00:00:01Z", "cycles": cycles}))


def _start(root, answers):
    return {"k": 0, "status": "baseline", "test_run_id": _pass(root, "run-start", answers)}


def _kept(root, k, answers, **more):
    return {"k": k, "status": "accepted", "new_version": f"v{k}.1", "candidate_run_id": _pass(root, f"run-{k}", answers), **more}


def _ids(group):
    return [image["id"] for image in group["images"]]


def test_a_kept_change_names_the_answers_it_turned_and_those_of_one_judge(tmp_path):
    _run(tmp_path, _start(tmp_path, {"fixed": "998", "broken": "888", "same": "888", "one": "988", "tie": "89", "gone": "888"}),
         {"k": 1, "status": "rejected", "candidate_run_id": _pass(tmp_path, "run-dropped", {"fixed": "888"})},
         _kept(tmp_path, 2, {"fixed": "988", "broken": "998", "same": "888", "one": "888", "tie": "88"}))
    (step,) = change_images.changes(tmp_path, RUN)["steps"]
    # It is compared with the last kept policy, not with the dropped one. Two of three judges make the answer.
    assert (step["k"], step["n"], step["readings"], step["judges"]) == (2, 5, 1, 3)
    assert _ids(step["right"]) == ["fixed", "tie"] and _ids(step["wrong"]) == ["broken"] and _ids(step["single"]) == ["one"]
    assert step["right"]["images"][0] == {
        "id": "fixed", "src": "data/fixed.png", "truth": "8", "said": ("9", "8"),
        "before": [[A, "9", 0.9], [B, "9", 0.9], [C, "8", 0.9]], "after": [[A, "9", 0.9], [B, "8", 0.9], [C, "8", 0.9]]}


def test_a_judge_that_the_check_left_out_does_not_count(tmp_path):
    _run(tmp_path, _start(tmp_path, {"x": "989"}), _kept(tmp_path, 1, {"x": "889"}, gate={"system_exclude": [B, C]}))
    (step,) = change_images.changes(tmp_path, RUN)["steps"]
    assert step["judges"] == 1 and _ids(step["right"]) == ["x"]
    assert step["single"] == {"n": 0, "images": []}     # With one judge there is no "single judge among several".


def test_the_run_s_own_count_over_several_readings_wins(tmp_path):
    flips = {"good": 7, "bad": 0, "readings": 3, "good_ids": ["counted", "later"], "bad_ids": []}
    _run(tmp_path, _start(tmp_path, {"counted": "9", "chance": "9", "later": "8"}),
         _kept(tmp_path, 1, {"counted": "8", "chance": "8", "later": "8"}, gate={"flips": flips}))
    (step,) = change_images.changes(tmp_path, RUN)["steps"]
    # "chance" turned only in the stored reading, and "later" only in one that is not stored.
    assert step["readings"] == 3 and step["right"]["n"] == 7 and _ids(step["right"]) == ["counted"]


def test_a_large_group_is_sampled_at_even_distances(tmp_path):
    names = [f"i{number:03d}" for number in range(100)]
    _run(tmp_path, _start(tmp_path, dict.fromkeys(names, "9")), _kept(tmp_path, 1, dict.fromkeys(names, "8")))
    (step,) = change_images.changes(tmp_path, RUN)["steps"]
    assert step["right"]["n"] == 100 and len(step["right"]["images"]) == change_images.SAMPLE
    assert _ids(step["right"])[:3] == ["i000", "i008", "i016"]
    assert change_images.spread(["a", "b"], 5) == ["a", "b"]


def test_a_pass_that_the_site_does_not_hold_is_said_and_not_guessed(tmp_path):
    _run(tmp_path, {"k": 0, "status": "baseline", "test_run_id": "run-not-here"}, _kept(tmp_path, 1, {"x": "8"}),
         {"k": 2, "status": "accepted", "new_version": "v2.1", "candidate_run_id": "../../secrets"})
    assert change_images.changes(tmp_path, RUN) == {"steps": [{"k": 1, "n": 0}, {"k": 2, "n": 0}]}


def test_one_image_comes_with_what_was_said_before_the_change(tmp_path):
    train = _pass(tmp_path, "run-train", {"learned-from": "9"})
    _run(tmp_path, _start(tmp_path, {"x": "9"}), _kept(tmp_path, 1, {"x": "8"}, train_run_id=train))
    found = change_images.one(tmp_path, RUN, "1", "x")
    assert found["run_id"] == "run-1" and found["votes"][0]["why"] == "run-1 said 8" and found["before"][0]["why"] == "run-start said 9"
    # A training image was read once, so there is nothing before it.
    assert (one := change_images.one(tmp_path, RUN, "1", "learned-from"))["run_id"] == "run-train" and one["before"] is None
    for k, image in (("1", "../x"), ("7", "x"), ("1", "unknown")):
        with pytest.raises(APIError) as error:
            change_images.one(tmp_path, RUN, k, image)
        assert error.value.status == 404
    for run, status in (("../exp", 400), ("exp-20261223T000009-abcdef", 404)):
        with pytest.raises(APIError) as error:
            change_images.changes(tmp_path, run)
        assert error.value.status == status


def test_a_rule_shows_what_it_was_written_from_and_what_it_decided(tmp_path):
    def wrote(image, rule, **more):
        return {"anchors": [{"image_id": image, "repo_rel_path": f"data/{image}.png", "sme_truth": "8",
                             "votes": [{"model": A, "label": "9", "confidence": 0.7}]}, {"image_id": "no-picture"}],
                "edit_summary": [{"path": f"{rule}.md", "change": "added"}], **more}

    _run(tmp_path, _start(tmp_path, {"x": "9", "y": "8"}),
         {"k": 1, "status": "stacked", **wrote("first", "MD.learned.rule_001")},
         _kept(tmp_path, 2, {"x": "88", "y": "89"}, stack_gate={"cycles": [1, 2]}, **wrote("second", "MD.digit.8")),
         _kept(tmp_path, 3, {"x": "88", "y": "88"}, **wrote("third", "MD.digit.8")))
    found = change_images.rules(tmp_path, AREA, "v2.1")
    assert (found["run"], found["k"], found["n"], found["judges"], found["names"]) == (RUN, 2, 2, 2, True)
    # Two drafts were checked as one, so each rule's images stand in the iteration that wrote it.
    assert found["rules"]["MD.learned.rule_001"] == {"from": {"k": 1, "change": "added", "images": [
        {"id": "first", "src": "data/first.png", "truth": "8", "votes": [[A, "9", 0.7]]}]}}
    eight = found["rules"]["MD.digit.8"]
    assert eight["from"]["k"] == 2 and eight["cited"] == 2
    assert {key: eight["decided"][key] for key in ("n", "right", "wrong")} == {"n": 2, "right": 3, "wrong": 1}
    assert found["rules"]["MD.extra"]["decided"]["n"] == 0 and found["rules"]["MD.extra"]["cited"] == 2
    # The policy that the run began with has no kept change yet.
    start = change_images.rules(tmp_path, AREA, "v0.0")
    assert start["k"] == 0 and "from" not in start["rules"]["MD.digit.8"]
    assert change_images.rules(tmp_path, AREA, "v9.9") == {"run": None, "rules": {}}
