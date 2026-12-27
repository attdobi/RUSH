"""The count says how often a model was right, which mistakes last, and what another way to ask changed."""
import json

import pytest

from scripts import count_answers
from tests.test_run_study import AREA, _plan

QWEN = "local/qwen4-35b-a3b"
TRUTH = dict(a="4", b="4", c="9", d="9", e="7", f="1", kept="0")


@pytest.fixture
def counted(tmp_path):
    """``counted(*steps)``: the count of a study. A step is a title, the prompt version and runs, and a run is the
    number of its reading with what was said about each image. ``None`` stands for no answer."""
    plans, data = tmp_path / "plans", tmp_path / "data"
    _plan(plans, tmp_path)
    (plans / "m.jsonl").write_text("".join(json.dumps(dict(
        sample_id=i, repo_rel_path=f"{i}.png", label=label, truth_tier="gold_candidate", split="dev_golden", sha256=i))
        + "\n" for i, label in TRUTH.items()))
    plan = json.loads((plans / "p.json").read_text())
    (plans / "p.json").write_text(json.dumps(plan | dict(
        fit_ids=["a", "b", "c"], gate_ids=["d", "e", "f"], validation_ids=["kept"], fingerprint=None)))

    def record(name, *steps, status="completed"):
        listed = []
        for title, version, *runs in steps:
            listed.append(dict(title=title, kind="judges", area=AREA, plan="p.json", records=[]))
            for number, said in runs:
                for role, ids in (("training", "abc"), ("validation", "def")):
                    if not (some := {i: said[i] for i in ids if i in said}):
                        continue
                    run = f"{name}-{len(listed)}-{number}-{role}-{len(listed[-1]['records'])}"
                    listed[-1]["records"].append(dict(kind="judges", id=run, reading=number, images=role))
                    folder = data / "runs" / run
                    folder.mkdir(parents=True)
                    (folder / "run_manifest.json").write_text(json.dumps(dict(
                        area=AREA, models=[dict(model_id=QWEN)], policy_graph_version=version, sample_ids=list(some))))
                    votes = [dict(image_id=i, model_id=QWEN, label=v, confidence=.5 if v != TRUTH[i] else .9,
                                  output_tokens=60) for i, v in some.items() if v]
                    (folder / "label_votes.jsonl").write_text("".join(json.dumps(v) + "\n" for v in votes))
        folder = data / "studies" / name
        folder.mkdir(parents=True)
        (folder / "study.json").write_text(json.dumps(dict(study_id=name, status=status, steps=listed)))

    def count(*steps, earlier=(), **options):
        record("study-1", *steps, **options)
        record("study-0", *earlier)
        more = ["--beside", "study-0"] if earlier else []
        return ["study-1", "--plans", str(plans), "--data", str(data), *more]

    return count


FIRST = dict(a="4", b="9", c="9", d="4", e="7", f=None)


def test_mistakes_are_counted_by_kind_and_no_answer_is_one(counted, capsys):
    assert count_answers.main([*counted(("first", "v0", (1, FIRST))), "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    (one,) = found["readings"]
    assert (one["images"], one["right"], one["right_percent"], one["no_answer"]) == (6, 3, 50.0, 1)
    assert one["range_percent"] == [18.8, 81.2]
    assert one["wrong_by_role"] == {"training": "1 of 3", "validation": "2 of 3"}
    assert found["mistakes"]["kinds"] == {"4 read as 9": 1, "9 read as 4": 1, "1 read as none": 1}
    assert found["misread"] == ["b: 4 read as 9", "d: 9 read as 4", "f: 1 read as none"]
    # Both wrong answers came with little confidence, so three of six images would hold all mistakes.
    assert found["own_confidence"] == [dict(at_most=-1, images=1, mistakes_among_them=1),
                                       dict(at_most=.5, images=3, mistakes_among_them=3),
                                       dict(at_most=.9, images=6, mistakes_among_them=3)]
    assert "several_readings" not in found and not found["beside_the_first_reading"]


def test_a_mistake_lasts_if_it_comes_up_in_two_of_three_readings(counted, capsys):
    again = (2, dict(FIRST, a="9", f="1")), (3, dict(FIRST, d="9", f="1"))
    args = counted(("first", "v0", (1, FIRST)), ("again", "v0", *[(n - 1, said) for n, said in again]))
    count_answers.main([*args, "--json"])
    found = json.loads(capsys.readouterr().out)
    three = found["several_readings"]
    assert three["right_in_each"] == [3, 3, 5] and three["readings"] == 3
    # b was always wrong, d twice, a and f once, c and e never.
    assert three["wrong_so_many_times"] == dict(all=[2, 2, 1, 1], training=[1, 1, 0, 1], validation=[1, 1, 1, 0])
    assert (three["lasting"], three["answer_moved"], three["kinds_always_wrong"]) == (2, 3, {"4 read as 9": 1})
    # 2 of the 7/3 mistakes of a reading last, and half of all images were misread at first.
    assert three["share_that_lasts"] == .857 and three["lasting_percent_of_all"] == 42.86
    assert not found["beside_the_first_reading"]


def test_another_way_to_ask_is_compared_on_the_images_that_both_have_read(counted, capsys):
    graph = {i: TRUTH[i] if i != "c" else "7" for i in "bcdf"}
    count_answers.main([*counted(("first", "v0", (1, FIRST)), ("graph", "v1", (1, graph))), "--json"])
    found = json.loads(capsys.readouterr().out)
    assert found["beside_the_first_reading"] == [dict(
        title="graph", images=4, wrong_at_first=3, wrong_here=1, repaired=3, spoiled=1, p=.625)]
    assert "several_readings" not in found


def test_a_second_run_of_a_reading_only_fills_its_gaps(counted, capsys):
    count_answers.main([*counted(("first", "v0", (1, FIRST), (1, dict(f="1", b="4")))), "--json"])
    (one,) = json.loads(capsys.readouterr().out)["readings"]
    assert (one["images"], one["right"], one["no_answer"]) == (6, 4, 0)


def test_an_earlier_study_stands_beside_it(counted, capsys):
    earlier = (("theirs", "v0", (1, dict(FIRST, e="1")), (2, dict(FIRST, d="9"))), ("their graph", "v1", (1, TRUTH)))
    assert count_answers.main(counted(("first", "v0", (1, FIRST)), earlier=earlier)) == 0
    text = capsys.readouterr().out
    assert "  right there: 2, 4\n  right here: 3\n" in text
    assert "misread there at least once 3 of 4, misread there every time 2 of 2" in text


def test_a_study_that_still_runs_is_not_counted(counted, capsys):
    with pytest.raises(SystemExit):
        count_answers.main(counted(("first", "v0", (1, FIRST)), status="running"))
    assert "study-1 is running. Its answers are counted when it has completed." in capsys.readouterr().err
