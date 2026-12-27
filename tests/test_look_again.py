"""A second look at an image, behind labeled pictures that fit the first answer. No model is asked."""
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pipeline import runner as labeling
from pipeline.experiment import look_again as look
from pipeline.manifest import SampleRecord
from pipeline.providers import kg_label
from pipeline.providers.base import LabelResponse
from scripts import compare_looks, run_study
from tests.test_run_study import AREA, _record, _spent, runner  # noqa: F401
from tests.test_rule_writer import SEEDS

QWEN = "local/qwen4-35b-a3b"


@pytest.fixture
def digits(tmp_path):
    """Images of one gray each. The nearer the numbers, the more they look alike."""
    records = {}

    def add(name, label, gray, sha=None):
        path = tmp_path / f"{name}.png"
        Image.new("L", (4, 4), gray).save(path)
        records[name] = SampleRecord(name, str(path), "dev_golden", label, label, "mnist", sha or f"{name}-sha", "v")

    for n in range(6):
        add(f"w4-{n}", "4", 10 + n)            # A 4 that the model reads as 9.
        add(f"r9-{n}", "9", 60 + n)            # A 9 that it reads as 9.
        add(f"m4-{n}", "4", 100 + 10 * n)      # Labeled ones that it was not asked about.
        add(f"m9-{n}", "9", 105 + 10 * n)
        add(f"m7-{n}", "7", 200 + n)
    add("w7", "7", 90)                         # The only 7 that it reads as 9.
    add("w1", "1", 91)                         # A single mistake is no branch.
    add("a4", "4", 101)
    add("a9", "9", 131)
    add("a1", "1", 50)
    add("lost", "9", 52)
    add("tie-b", "7", 121)                     # Both are 10 away from the 9 to look at again.
    add("tie-a", "4", 141)
    return records


def _first(records):
    first = {name: "9" for name in records if name[:2] in ("w4", "r9", "w7", "a4", "a9")}
    return first | {"w1": "2", "a1": "1", "lost": None}


def _pick(records, way, **changes):
    options = dict(first=_first(records), records=records, seed="s", again=["a4", "a9", "a1", "lost"],
                   learn_from=[name for name in records if name[:2] in ("w4", "r9", "w7", "w1")],
                   memory=[name for name in records if name[0] == "m"])
    return look.pick(way, **options | changes)


def test_the_places_follow_the_mistakes_and_are_all_taken():
    assert look.shares(["4"] * 10 + ["7"] * 5 + ["2"], 4) == {"4": 3, "7": 1}
    assert look.shares(["4", "7", "2", "1", "0"], 4) == {"0": 1, "1": 1, "2": 1, "4": 1}
    for wrong in (["4"] * 4, ["4"] * 3 + ["7"], ["4", "7"] * 9 + ["5"], list("0123456789") * 3):
        given = look.shares(wrong, look.LEAST)
        assert given.total() == look.LEAST and all(n <= wrong.count(label) for label, n in given.items())


def test_all_ways_look_at_the_same_images_and_only_the_pictures_differ(digits):
    shown = {way: _pick(digits, way) for way in look.WAYS}
    # The 1 has a branch without a mistake, and the lost one has no first answer.
    assert all(set(one) == {"a4", "a9"} for one in shown.values())
    assert shown["none"] == {"a4": [], "a9": []}
    for way in ("mistakes", "random", "nearest"):
        for pictures in shown[way].values():
            assert len({image for _, image in pictures}) == look.PICTURES
            assert all(digits[image].sme_label == label for label, image in pictures)
    # Images that the model read wrong into this branch and others that belong there, the same for all of the branch.
    one, other = shown["mistakes"].values()
    assert one == other and Counter(image[:2] for _, image in one) == {"w4": 3, "w7": 1, "r9": 3}
    # By chance: the same labels, and none of the images that the model was asked about.
    one, other = shown["random"].values()
    assert one == other and Counter(image[:2] for _, image in one) == {"m4": 3, "m7": 1, "m9": 3}
    assert _pick(digits, "random") == shown["random"] != _pick(digits, "random", seed="another")
    # The nearest one comes last, right in front of the image to read.
    assert [image for _, image in shown["nearest"]["a4"]][-3:] == ["m4-1", "m9-0", "m4-0"]
    assert look.nearest(["a9"], ["m7-0", "tie-b", "tie-a"], digits) == {"a9": [("7", "m7-0"), ("7", "tie-b"), ("4", "tie-a")]}


def test_an_image_never_sees_itself_or_a_copy_of_its_file(digits):
    copy = digits["m4-0"]
    digits["m4-0"] = SampleRecord(**{**vars(copy), "sha256": digits["a4"].sha256})
    assert "m4-0" not in {image for pictures in _pick(digits, "nearest").values() for _, image in pictures}
    twice = [name for name in digits if name[0] == "m"] + ["a4"]
    assert "a4" not in {image for pictures in _pick(digits, "nearest", memory=twice).values() for _, image in pictures}


def test_a_branch_needs_enough_mistakes_and_enough_that_belong_there(digits):
    few = [name for name in digits if name[:2] == "r9"] + ["w4-0", "w4-1", "w7"]
    assert _pick(digits, "none", learn_from=few) == {} and set(_pick(digits, "none", learn_from=[*few, "w4-2"])) == {"a4", "a9"}
    assert _pick(digits, "none", learn_from=[name for name in digits if name[:2] in ("w4", "w7")]) == {}
    with pytest.raises(ValueError, match="none of mistakes, random"):
        _pick(digits, "best")


def test_the_file_is_read_as_written_and_refuses_what_nobody_may_see(digits, tmp_path):
    path = tmp_path / "pictures.jsonl"
    shown = _pick(digits, "mistakes")
    look.write(path, shown)
    found = look.read(path, digits.values(), ["a4"])
    assert found == {"a4": tuple((label, Path(digits[image].repo_rel_path)) for label, image in shown["a4"])}
    for pictures, told in (([["9", "m4-0"]], "no training image with the label 9"), ([["4", "gone"]], "gone is no training"),
                           ([["4", "a4"]], "would see itself")):
        look.write(path, {"a4": pictures})
        with pytest.raises(ValueError, match=told):
            look.read(path, digits.values(), ["a4"])
    with pytest.raises(ValueError, match="says nothing about a9"):
        look.read(path, digits.values(), ["a9"])
    locked = {**digits, "m4-0": SampleRecord(**{**vars(digits["m4-0"]), "split": "validation"})}
    look.write(path, {"a4": [["4", "m4-0"]]})
    with pytest.raises(ValueError, match="no training image"):
        look.read(path, locked.values(), ["a4"])
    Path(digits["m4-0"].repo_rel_path).unlink()
    with pytest.raises(FileNotFoundError, match="m4-0 is missing"):
        look.read(path, digits.values(), ["a4"])


def test_a_run_shows_each_image_its_own_pictures_and_keeps_a_copy(digits, tmp_path, monkeypatch):
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    path, seen = tmp_path / "shown.jsonl", {}
    look.write(path, {"a4": [("4", "m4-0"), ("9", "m9-0")], "a9": []})

    class Reader:
        model_id, spec = QWEN, SimpleNamespace(model_id=QWEN)

        def label(self, request):
            seen[request.image_id] = [(label, file.stem) for label, file in request.examples]
            return LabelResponse(image_id=request.image_id, model_id=QWEN, label="4", l2_label="", justification="a",
                                 confidence=1.0, difficulty=None, is_boundary=None, raw_provider_payload={}, error=None,
                                 latency_ms=1, attempts=1)

    def read(**options):
        return labeling.run_labeling(**dict(
            models=[QWEN], samples=list(digits.values()), sample_ids=["a4", "a9"], runs_root=tmp_path / "runs", area=AREA,
            policy_graph_dir=SEEDS / AREA / "v0.0", policy_graph_version=f"{AREA}.v0.0", batch_size=1,
            prompt_version=kg_label.BRIEF, client_factory=lambda _: Reader(), dry_run=False, pictures=path) | options)

    done = read()
    assert seen == {"a4": [("4", "m4-0"), ("9", "m9-0")], "a9": []}
    manifest = json.loads(done.paths.manifest.read_text())
    assert (done.paths.root / "pictures.jsonl").read_bytes() == path.read_bytes() and len(manifest["pictures"]) == 64
    # Answers that were given with pictures are never taken for answers to the question alone, nor the other way.
    votes = [done.paths.label_votes]
    assert read(stored_answers=votes).completed_calls == 2
    with pytest.raises(ValueError, match="with another pictures"):
        read(stored_answers=votes, pictures=None)
    with pytest.raises(ValueError, match="one image per request"):
        read(batch_size=2)


@pytest.fixture
def looking(runner, digits, monkeypatch):  # noqa: F811
    """A study that reads all digits once and then looks again at the validation ones, in each way."""
    half = [name for name in digits if name[:2] in ("w4", "r9", "w7", "w1")]
    rows = [dict(sample_id=r.sample_id, repo_rel_path=r.repo_rel_path, label=r.sme_label, truth_tier="gold_candidate",
                 split=r.split, sha256=r.sha256) for r in digits.values()]
    (runner.plans / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    plan = json.loads((runner.plans / "p.json").read_text())
    (runner.plans / "p.json").write_text(json.dumps(plan | dict(
        fit_ids=half, gate_ids=["a4", "a9", "a1", "lost"], validation_ids=["m7-5"], fingerprint=None)))
    (runner.plans / "all.json").write_text(json.dumps(plan | dict(
        fit_ids=[*half, *(name for name in digits if name[0] == "m" and name != "m7-5")], gate_ids=["a4", "a9", "a1", "lost"],
        validation_ids=["m7-5"], fingerprint=None)))
    step = dict(kind="judges", area=AREA, plan="p.json", models=[QWEN], per_request=1)
    study = dict(id="x", title="X", asks="?", fewer_labelers="The owner said so.", steps=[
        step | dict(id="first", title="first"),
        *(step | dict(id=way, title=way, look_again=dict(after="first", way=way, memory="all.json")) for way in look.WAYS)])
    job = run_study.Runner(study, plans=runner.plans, live=True)
    job._spent_today = lambda: 0
    job.asked = []

    def ask(call, root, *, ids, into, pictures=None, stage, **options):
        """The first answers of ``_first``. A second look corrects the 4 if it is shown a 4 that was misread."""
        into.run_ids = [f"r{len(job.asked)}"]
        job.asked.append((stage, sorted(ids), pictures and pictures.name))
        call([])
        shown = {} if pictures is None else {
            row["image_id"]: row["pictures"] for row in map(json.loads, pictures.read_text().splitlines())}
        path = root / "data/runs" / into.run_ids[0] / "label_votes.jsonl"
        path.parent.mkdir(parents=True)
        said = _first(digits)
        path.write_text("".join(json.dumps(dict(
            image_id=i, model_id=QWEN, label="4" if any(p[1][0] == "w" for p in shown.get(i, ())) else said[i])) + "\n"
            for i in ids if said[i]))
        into.missing, into.spend = {}, _spent(0)

    monkeypatch.setattr(run_study.judge_pass, "ask", ask)
    job._call = lambda argv: 0
    return job


def test_a_study_looks_again_only_at_validation_images_of_a_branch_with_pictures(looking):
    looking.check()
    assert looking.run() == 0
    first, again = looking.asked[:2], looking.asked[2:]
    assert [stage for stage, *_ in first] == ["training", "validation"] and {name for *_, name in first} == {None}
    assert again == [("validation", ["a4", "a9"], f"pictures-{way}.jsonl") for way in look.WAYS]
    for way, step in zip(look.WAYS, _record(looking)["steps"][1:]):
        assert step["look_again"] == dict(after="first", way=way, memory="all.json", images={"9": 2},
                                          first_answers=["r0", "r1"], pictures=f"pictures-{way}.jsonl")
        assert [r["images"] for r in step["records"]] == ["validation"]
    # The same first answers give the same pictures, so a step that goes on after a stop shows what it showed before.
    before = (looking.folder / "pictures-random.jsonl").read_bytes()
    step, plan = looking.study["steps"][2], json.loads((looking.plans / "p.json").read_text())
    looking._look_again(step, run_study.load_split_plan(looking.plans / "p.json"), looking.plans / "m.jsonl", {})
    assert (looking.folder / "pictures-random.jsonl").read_bytes() == before and plan["fit_ids"]


@pytest.mark.parametrize("change, fault", [({"way": "best"}, ValueError), ({"after": "gone"}, StopIteration),
                                           ({"memory": "no.json"}, FileNotFoundError)])
def test_a_second_look_is_checked_before_anything_starts(looking, change, fault):
    looking.study["steps"][1]["look_again"] |= change
    with pytest.raises(fault):
        looking.check()


def test_the_comparison_counts_what_was_repaired_and_what_was_spoiled(looking, capsys):
    looking.run()
    study = _record(looking)
    found = compare_looks.compare(study, run_study.ROOT / "data", looking.plans, hard=frozenset({"a4"}), hard_share=.1)
    before = dict(images=2, wrong_before=1, repaired=0, spoiled=0)
    assert found["none"]["all"] == before | dict(wrong_after=1, p=1.0) == found["none"]["branches"]["9"]
    one = found["mistakes"]
    # The 4 is right now and the 9 is wrong. One hard image was drawn, and three of the others.
    assert one["all"] == before | dict(wrong_after=1, repaired=1, spoiled=1, p=1.0)
    assert (one["hard"]["repaired"], one["other"]["spoiled"]) == (1, 1)
    assert one["fewer_mistakes_per_1000"] == round(1000 * .1 / 1 - 1000 * .9 / 3, 2)
    assert found["none in place of mistakes"]["all"]["repaired"] == found["none in place of mistakes"]["all"]["spoiled"] == 1
    assert compare_looks.main([study["study_id"], "--plans", str(looking.plans), "--data", str(run_study.ROOT / "data")]) == 0
    assert "all: 2 images, wrong 1 before and 1 after, 1 repaired, 1 spoiled, p 1.000" in capsys.readouterr().out
