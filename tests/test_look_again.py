"""A second look at the images in doubt, with labeled pictures of the two labels or a line. No model is asked."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pipeline import runner as labeling
from pipeline.experiment import look_again as look, look_results
from pipeline.manifest import SampleRecord
from pipeline.providers import kg_label
from pipeline.providers.base import LabelResponse
from scripts import compare_looks, run_study
from tests.test_run_study import AREA, _record, _spent, runner  # noqa: F401
from tests.test_rule_writer import SEEDS

QWEN = "local/qwen4-35b-a3b"
# Each image has one gray. The nearer the numbers, the more alike they look. The first letter says whether the
# model was asked: ``a`` and ``b`` are the two halves, ``m`` are labeled images that it was not asked about.
GRAYS = {"m4-0": 10, "m4-1": 20, "a4": 24, "m4-2": 30, "b1": 33, "b4": 38, "m4-3": 40, "a9": 44, "a9-lost": 60,
         "m9-0": 110, "b9": 114, "m9-1": 120, "m9-2": 130, "m9-3": 140,
         **{f"m7-{n}": 200 + 4 * n for n in range(7)}, "a7": 213, "b7": 215, "m2": 250}
FIRST = {"a4": "9", "a9": "9", "a7": "7", "b4": "9", "b9": "4", "b1": "9", "b7": "2"}
HALVES = {half: [name for name in GRAYS if name[0] == half] for half in "ab"}


@pytest.fixture
def digits(tmp_path):
    records = {}
    for name, gray in GRAYS.items():
        path = tmp_path / f"{name}.png"
        Image.new("L", (4, 4), gray).save(path)
        records[name] = SampleRecord(name, str(path), "dev_golden", name[1], name[1], "mnist", f"{name}-sha", "v")
    return records


WORDS = {str(n): f"This is what a {n} looks like." for n in range(10)}


def _pick(records, way, half="a", **changes):
    options = dict(alike=look.look_alikes(FIRST, records, records), records=records, seed="s", memory=records,
                   words=WORDS, again=HALVES[half], learn_from=HALVES["b" if half == "a" else "a"])
    return look.pick(way, **options | changes)


def _names(part):
    return sorted(image for _, image in part.pictures)


def test_an_image_is_in_doubt_where_the_most_similar_one_has_another_label(digits):
    alike = look.look_alikes(FIRST, digits, digits)
    # Both name a 7, so that answer stands. The lost one has no first answer to doubt.
    assert set(alike) == set(FIRST) and alike["a7"].both == [] and alike["a7"].pair is None
    assert look.in_doubt(alike, digits) == {"2|7": ["b7"], "4|9": ["a4", "a9", "b1", "b4", "b9"]}
    assert look.in_doubt(alike, HALVES["a"]) == {"4|9": ["a4", "a9"]}
    # Of the 4s two are equally near, 14 away. The lower id comes first.
    assert alike["a4"].near == [("4", "m4-1"), ("4", "m4-2"), ("1", "b1"), ("4", "b4"), ("4", "m4-0"), ("4", "m4-3"), ("9", "a9")]
    assert alike["a4"].both == [("4", name) for name in ("m4-1", "m4-2", "b4", "m4-0", "m4-3")] + [
        ("9", name) for name in ("a9", "a9-lost", "m9-0", "b9", "m9-1", "m9-2")]
    # All seven that look most like it are a 7. That outvotes the first answer, and one other label does not.
    assert (alike["b7"].vote, alike["a4"].vote, alike["a7"].vote) == ("7", "9", "7")
    assert look.look_alikes(FIRST, [], digits) == look.look_alikes({}, digits, digits) == {}


def test_all_ways_ask_about_the_same_images_and_only_what_goes_along_differs(digits):
    for half, asked in (("a", {"a4", "a9"}), ("b", {"b1", "b4", "b7", "b9"})):
        shown = {way: _pick(digits, way, half) for way in look.WAYS}
        assert all(set(one) == asked for one in shown.values())
        for way in ("nearest", "told", "hard", "more", "random"):
            assert all(digits[image].sme_label == label for one in shown[way].values() for label, image in one.pictures)
            assert not any(image in _names(one) or one.lines and way != "told" for image, one in shown[way].items())
        # Three of each label or six, where there are as many. The labels are in the same places then.
        for ways, each in ((("nearest", "random"), 3), (("more", "hard"), 6)):
            one, other = ([[label for label, _ in shown[way][image].pictures] for image in sorted(asked & {"a9", "b1", "b9"})]
                          for way in ways)
            assert one == other and all(sorted(labels) == each * ["4"] + each * ["9"] for labels in one)
    six = ["a9", "a9-lost", "b4", "m4-1", "m4-2", "m9-0"]
    assert _names(_pick(digits, "nearest")["a4"]) == six
    # It is a 4 itself, so there are only five others.
    assert _names(_pick(digits, "more")["a4"]) == sorted([*six, "m4-0", "m4-3", "b9", "m9-1", "m9-2"])
    assert _names(_pick(digits, "nearest", "b")["b7"]) == ["a7", "m2", "m7-3", "m7-4"]
    assert _pick(digits, "random") == _pick(digits, "random") != _pick(digits, "random", seed="another")
    # Without pictures it hears only which two labels are in question, in either order.
    named = [part for seed in "stuv" for part in _pick(digits, "named", seed=seed).values()]
    assert {part.pictures for part in named} == {()}
    assert {part.lines for part in named} == {("The label is most likely 4 or 9.",), ("The label is most likely 9 or 4.",)}
    # Told in words what the two labels look like, it sees the same pictures in the same order.
    told = [(one, _pick(digits, "nearest", seed=seed)[image]) for seed in "stuv"
            for image, one in _pick(digits, "told", seed=seed).items()]
    assert all(one.pictures == other.pictures for one, other in told)
    assert {tuple(one.lines) for one, _ in told} == {(WORDS["4"], WORDS["9"]), (WORDS["9"], WORDS["4"])}
    with pytest.raises(ValueError, match="none of nearest, named, told, hard, more, random"):
        _pick(digits, "best")


def test_hard_cases_come_on_top_of_the_most_similar_images(digits):
    """The 9s that look most like the 4 in question, in this order: a9, a9-lost, m9-0, b9, m9-1, m9-2, m9-3."""
    more = set(_names(_pick(digits, "more")["a4"]))
    # The other half was in doubt about b4 and b9 alone, and both are among the most similar ones anyway.
    assert set(_names(_pick(digits, "hard")["a4"])) == more
    first = {**FIRST, "m9-3": "4", "m9-2": "4", "m9-1": "4"}
    options = dict(alike=look.look_alikes(first, digits, digits))
    # The three most similar 9s stay. A hard case that looks less like it takes the last place.
    assert set(_names(_pick(digits, "hard", learn_from=["m9-3"], **options)["a4"])) == more - {"m9-2"} | {"m9-3"}
    # Of many hard cases it sees the most similar ones. One of a third label belongs to neither side.
    assert set(_names(_pick(digits, "hard", learn_from=["m9-3", "m9-2", "m9-1", "b9", "b1"], **options)["a4"])) == more


def test_an_image_never_sees_a_copy_of_its_file(digits):
    for name in ("m4-1", "b4"):
        digits[name] = SampleRecord(**{**vars(digits[name]), "sha256": digits["a4"].sha256})
    for way in ("nearest", "told", "hard", "more", "random"):
        assert not {"a4", "m4-1", "b4"} & set(_names(_pick(digits, way)["a4"]))


def test_the_look_alikes_are_read_as_written(digits, tmp_path):
    alike = look.look_alikes(FIRST, digits, digits)
    look.write_alikes(tmp_path / "look-alikes.jsonl", alike)
    assert look.read_alikes(tmp_path / "look-alikes.jsonl") == alike


def test_the_file_is_read_as_written_and_refuses_what_nobody_may_see(digits, tmp_path):
    path = tmp_path / "parts.jsonl"
    shown = _pick(digits, "hard")["a4"]
    look.write(path, {"a4": shown._replace(lines=("One line.",))})
    assert look.read(path, digits.values(), ["a4"]) == {"a4": look.Part(
        tuple((label, Path(digits[image].repo_rel_path)) for label, image in shown.pictures), ("One line.",))}
    for pictures, told in (([["9", "m4-0"]], "no training image with the label 9"), ([["4", "gone"]], "gone is no training"),
                           ([["4", "a4"]], "would see itself")):
        look.write(path, {"a4": look.Part(pictures)})
        with pytest.raises(ValueError, match=told):
            look.read(path, digits.values(), ["a4"])
    with pytest.raises(ValueError, match="says nothing about a9"):
        look.read(path, digits.values(), ["a9"])
    locked = {**digits, "m4-0": SampleRecord(**{**vars(digits["m4-0"]), "split": "validation"})}
    look.write(path, {"a4": look.Part([["4", "m4-0"]])})
    with pytest.raises(ValueError, match="no training image"):
        look.read(path, locked.values(), ["a4"])
    Path(digits["m4-0"].repo_rel_path).unlink()
    with pytest.raises(FileNotFoundError, match="m4-0 is missing"):
        look.read(path, digits.values(), ["a4"])


def test_a_run_gives_each_image_its_own_part_and_keeps_a_copy(digits, tmp_path, monkeypatch):
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    path, seen = tmp_path / "shown.jsonl", {}
    look.write(path, {"a4": look.Part([("4", "m4-0"), ("9", "m9-0")]), "a9": look.Part(lines=["It is a 9.", "Or a 4."])})

    class Reader:
        model_id, spec = QWEN, SimpleNamespace(model_id=QWEN)

        def label(self, request):
            asked = kg_label.brief_prompt(request.policy_markdown, area=request.area)[1]
            seen[request.image_id] = [(label, file.stem) for label, file in request.examples], asked
            return LabelResponse(image_id=request.image_id, model_id=QWEN, label="4", l2_label="", justification="a",
                                 confidence=1.0, difficulty=None, is_boundary=None, raw_provider_payload={}, error=None,
                                 latency_ms=1, attempts=1)

    def read(**options):
        return labeling.run_labeling(**dict(
            models=[QWEN], samples=list(digits.values()), sample_ids=["a4", "a9"], runs_root=tmp_path / "runs", area=AREA,
            policy_graph_dir=SEEDS / AREA / "v0.0", policy_graph_version=f"{AREA}.v0.0", batch_size=1,
            prompt_version=kg_label.BRIEF, client_factory=lambda _: Reader(), dry_run=False, parts=path) | options)

    done, question = read(), kg_label.MNIST_QUESTION
    assert seen == {"a4": ([("4", "m4-0"), ("9", "m9-0")], question),
                    "a9": ([], question + "\n\nRules\n- It is a 9.\n- Or a 4.")}
    manifest = json.loads(done.paths.manifest.read_text())
    assert (done.paths.root / "parts.jsonl").read_bytes() == path.read_bytes() and len(manifest["parts"]) == 64
    # Answers that were given with a part are never taken for answers to the question alone, nor the other way.
    votes = [done.paths.label_votes]
    assert read(stored_answers=votes).completed_calls == 2
    with pytest.raises(ValueError, match="with another parts"):
        read(stored_answers=votes, parts=None)
    with pytest.raises(ValueError, match="one image per request"):
        read(batch_size=2)


@pytest.fixture
def looking(runner, digits, monkeypatch):  # noqa: F811
    """A study that reads both halves once and then looks again at the digits in doubt, in each way."""
    rows = [dict(sample_id=r.sample_id, repo_rel_path=r.repo_rel_path, label=r.sme_label, truth_tier="gold_candidate",
                 split=r.split, sha256=r.sha256) for r in digits.values()]
    (runner.plans / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    plan = json.loads((runner.plans / "p.json").read_text())
    for name, change in {
            "p.json": dict(fit_ids=HALVES["a"], gate_ids=HALVES["b"], leak_checks={"practice_on_training_images": True}),
            "all.json": dict(fit_ids=[name for name in digits if name not in ("m9-3", "m7-0")], gate_ids=["m7-0"])}.items():
        (runner.plans / name).write_text(json.dumps(plan | change | dict(validation_ids=["m9-3"], fingerprint=None)))
    step = dict(kind="judges", area=AREA, plan="p.json", models=[QWEN], per_request=1)
    study = dict(id="x", title="X", asks="?", fewer_labelers="The owner said so.", steps=[
        step | dict(id="first", title="first"),
        *(step | dict(id=way, title=way, look_again=dict(after="first", way=way, memory="all.json", **(
            {"words": WORDS} if way == "told" else {}))) for way in look.WAYS)])
    job = run_study.Runner(study, plans=runner.plans, live=True)
    job._spent_today = lambda: 0
    job.asked = []

    def ask(call, root, *, ids, into, parts=None, stage, **options):
        """The first answers of ``FIRST``. Behind hard cases it says 4 every time, else the same as before."""
        with job.lock:
            into.run_ids = [f"r{len(job.asked)}"]
            job.asked.append((parts and parts.name, stage, sorted(ids)))
        call([])
        path = root / "data/runs" / into.run_ids[0] / "label_votes.jsonl"
        path.parent.mkdir(parents=True)
        said = dict.fromkeys(ids, "4") if parts and "hard" in parts.name else FIRST
        path.write_text("".join(json.dumps(dict(image_id=i, model_id=QWEN, label=said[i])) + "\n" for i in ids if i in said))
        into.missing, into.spend = {}, _spent(0)

    monkeypatch.setattr(run_study.judge_pass, "ask", ask)
    job._call = lambda argv: 0
    return job


def test_a_study_looks_again_only_at_the_images_in_doubt_of_both_halves(looking):
    looking.check()
    assert looking.run() == 0
    assert sorted(looking.asked[:2]) == [(None, "training", sorted(HALVES["a"])), (None, "validation", sorted(HALVES["b"]))]
    for n, (way, step) in enumerate(zip(look.WAYS, _record(looking)["steps"][1:]), 1):
        assert sorted(looking.asked[2 * n:2 * n + 2]) == [
            (f"parts-{way}.jsonl", "training", ["a4", "a9"]), (f"parts-{way}.jsonl", "validation", ["b1", "b4", "b7", "b9"])]
        assert step["look_again"] == dict(after="first", way=way, memory="all.json", images={"2|7": 1, "4|9": 5},
                                          first_answers=step["look_again"]["first_answers"], parts=f"parts-{way}.jsonl",
                                          **({"words": WORDS} if way == "told" else {}))
        assert sorted(step["look_again"]["first_answers"]) == ["r0", "r1"]
    # The same first answers give the same pictures, so a step that goes on after a stop shows what it showed before.
    files = [looking.folder / name for name in ("parts-random.jsonl", "look-alikes.jsonl")]
    before = [path.read_bytes() for path in files]
    plan = run_study.load_split_plan(looking.plans / "p.json")
    looking._look_again(looking.study["steps"][6], {"training": plan["fit_ids"], "validation": plan["gate_ids"]},
                        plan, looking.plans / "m.jsonl", {})
    assert [path.read_bytes() for path in files] == before


def _change_plan(folder, name, **change):
    plan = json.loads((folder / "p.json").read_text())
    (folder / name).write_text(json.dumps(plan | change | dict(fingerprint=None)))


def test_nothing_learns_from_the_validation_images_of_a_real_plan(looking, monkeypatch):
    _change_plan(looking.plans, "p.json", fit_ids=HALVES["b"], gate_ids=HALVES["a"], leak_checks={})
    pick, learned = look.pick, []

    def noted(way, **options):
        learned.append(tuple(sorted(options[key]) for key in ("again", "learn_from")))
        return pick(way, **options)

    monkeypatch.setattr(look, "pick", noted)
    looking.check()
    assert looking.run() == 0
    one, other, checks = learned[:3]
    # Each half of the training images learns from the other, and the validation images from both.
    assert one == other[::-1] and one[0] and sorted(one[0] + one[1]) == sorted(HALVES["b"])
    assert checks == (sorted(HALVES["a"]), sorted(HALVES["b"]))
    # The results of both stand apart.
    assert [(row["step"], row["images"], row["n"]) for row in _record(looking)["results"]][:10] == [
        *[(1, "training", 4)] * 4, *[(1, "validation", 4)] * 4, (2, "training", 4), (2, "validation", 4)]


def test_several_steps_can_have_the_first_answers_together(looking):
    _change_plan(looking.plans, "one.json", fit_ids=["a4", "a9"], gate_ids=["b4"])
    _change_plan(looking.plans, "two.json", fit_ids=["a7", "a9-lost"], gate_ids=["b1", "b7", "b9"])
    first, second = looking.study["steps"][:2]
    second["look_again"]["after"] = ["one", "two"]
    study = looking.study | {"steps": [first | dict(id=name, title=name, plan=f"{name}.json") for name in ("one", "two")]
                             + [second]}

    def job():
        job = run_study.Runner(study, plans=looking.plans, live=True)
        job._call, job._spent_today = looking._call, lambda: 0
        job.check()
        return job

    whole = job()
    assert whole.run() == 0 and _record(whole)["steps"][2]["look_again"]["images"] == {"2|7": 1, "4|9": 5}
    # Without the second step five of the eight images have no first answer.
    second["look_again"]["after"] = ["one"]
    with pytest.raises(ValueError, match="5 of 8 images have no first answer"):
        job().run()


def test_the_record_says_what_each_second_look_has_changed(looking):
    looking.run()
    study = _record(looking)
    found = compare_looks.compare(study, run_study.ROOT / "data", looking.plans)
    assert study["looks"]["ways"].keys() == found["ways"].keys() and study["looks"] == look_results.in_short(found)
    # The site shows these rows as they are. What needs no second look comes first and stands there once.
    rows = {row["policy"]: row for row in study["results"]}
    assert list(rows) == [look_results.NAMES[way] for way in ("first", "lookup", "vote", *look.WAYS)]
    assert len(study["results"]) == 9 and [row["step"] for row in study["results"]] == [1, 1, 1, 1, 2, 3, 4, 5, 6]
    assert rows["simple question"]["right"] == 2 and {
        way: rows[look_results.NAMES[way]]["right"] for way in found["ways"]} == {
        way: one["right_of_all"] for way, one in found["ways"].items()}
    for row in rows.values():
        assert (row["images"], row["n"], row["unanswered"], row["reader"]) == ("training", 8, 1, QWEN)


@pytest.mark.parametrize("stopped_in", [1, 2])
def test_a_study_that_goes_on_after_a_stop_has_every_result_once(looking, monkeypatch, stopped_in):
    ask = run_study.judge_pass.ask

    def stop(*args, **options):
        if len(looking.asked) > 2 * stopped_in:
            raise run_study.StudyStopped("by_hand")
        ask(*args, **options)

    with monkeypatch.context() as patch:
        patch.setattr(run_study.judge_pass, "ask", stop)
        assert looking.run() == 1
    assert [row["step"] for row in _record(looking)["results"]] == [1] * 4 * (stopped_in - 1)
    again = run_study.Runner(looking.study, plans=looking.plans, live=True, resume=looking.folder.name)
    again._call, again._spent_today = looking._call, lambda: 0
    assert again.run() == 0
    study = _record(looking)
    assert [row["step"] for row in study["results"]] == [1, 1, 1, 1, 2, 3, 4, 5, 6]
    assert study["looks"] == look_results.in_short(
        compare_looks.compare(study, run_study.ROOT / "data", looking.plans))


@pytest.mark.parametrize("change, fault", [
    ({"way": "best"}, "it needs one of the ways"), ({"way": "told"}, "needs words for every label"),
    ({"way": "told", "words": {"4": "Open at the top."}}, "needs words for every label"), ({"words": WORDS}, "needs words"),
     ({"after": "gone"}, None), ({"memory": "no.json"}, "no.json"),
    ({"memory": "p.json"}, "has the same first answers and labeled images")])
def test_a_second_look_is_checked_before_anything_starts(looking, change, fault):
    looking.study["steps"][1]["look_again"].update(change)
    with pytest.raises((ValueError, StopIteration, FileNotFoundError), match=fault):
        looking.check()


def test_the_comparison_counts_what_was_repaired_and_what_was_spoiled(looking, capsys):
    looking.run()
    study, data = _record(looking), run_study.ROOT / "data"
    found = compare_looks.compare(study, data, looking.plans)
    # Wrong are a4, b4, b9, b1, b7 and the one without an answer, which is not in doubt.
    # Of the five in doubt, b1 is neither a 4 nor a 9. What is learned about these two cannot repair it.
    assert found["first"] == dict(images=8, wrong=6, in_doubt=6, wrong_in_doubt=5, in_reach=4)
    ways, before = found["ways"], dict(images=6, wrong_before=5)
    assert list(ways) == ["lookup", "vote", *look.WAYS]
    # Hard cases repair both 4s and spoil the 9. The lookup reads all but that 9 and the 1. Seven 7s outvote the 2.
    for way, row in (("hard", dict(wrong_after=4, repaired=2, spoiled=1, p=1.0, right_of_all=3, in_reach=3)),
                     ("lookup", dict(wrong_after=2, repaired=4, spoiled=1, p=0.375, right_of_all=5, in_reach=1)),
                     ("vote", dict(wrong_after=4, repaired=1, spoiled=0, p=1.0, right_of_all=3, in_reach=3)),
                     ("named", dict(wrong_after=5, repaired=0, spoiled=0, p=1.0, right_of_all=2, in_reach=4))):
        pairs = ways[way].pop("pairs")
        assert ways[way] == before | row and {pair: one["images"] for pair, one in pairs.items()} == {"2|7": 1, "4|9": 5}
    assert found["against"]["hard in place of vote"] == before | dict(wrong_before=4, wrong_after=4, repaired=2, spoiled=2, p=1.0)
    assert compare_looks.main([study["study_id"], "--plans", str(looking.plans), "--data", str(data)]) == 0
    told = capsys.readouterr().out
    assert "8 images, 6 of them wrong at the first answer. In doubt are 6, with 5 of the mistakes. For 4 of these " in told
    assert "hard: 6 images, wrong 5 before and 4 after, 2 repaired, 1 spoiled, p 1.000. Right of all: 3. Mistakes left in reach of words: 3, 50.0% of" in told
    with pytest.raises(ValueError, match="looks at no image again"):
        compare_looks.compare({**study, "steps": study["steps"][:1]}, data, looking.plans)
    with pytest.raises(ValueError, match="another plan than the one that the study has read"):
        compare_looks.compare({**study, "steps": [s | {"split_fingerprint": "x"} for s in study["steps"]]}, data, looking.plans)
