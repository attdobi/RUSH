"""The final images, read once with a graph and a tree that have grown for pairs of labels. No model is asked."""
import json

import pytest

from pipeline.experiment import final_reading as final
from pipeline.web import studies
from scripts import run_pair_final as reader
from tests import test_run_pair_growth as worker_tests
from tests.test_pair_growth import BAR, OPEN, TAIL
from tests.test_run_pair_growth import AREA, QWEN, study, world  # noqa: F401

LEVEL_0, HARD = reader.LOOKS["nearest"], reader.LOOKS["hard"]
OVERRULED = reader.OVERRULED.format(HARD)


@pytest.fixture
def grown(world, monkeypatch):  # noqa: F811
    """A graph and a tree have learned to see all 4s and 7s. ``read`` reads the final images with them."""
    monkeypatch.setattr(reader, "ROOT", world.root)
    monkeypatch.setattr(reader.signal, "signal", lambda *_: None)
    runs = {}
    for form, folder in (("graph", "experiments"), ("tree", "tree-experiments")):
        world.grow(form)
        (path,) = (world.root / "data" / folder).iterdir()
        runs[form] = path.name
    world.asked.clear()

    def read(*options, policies=runs, plan="f.json"):
        return reader.main([
            "--area", AREA, "--split-plan", str(world.root / plan), "--manifest", str(world.root / "m.jsonl"),
            "--models", QWEN, "--memory", str(world.root / "all.json"),
            "--look-alikes", str(world.root / "alike.jsonl"), "--looked-again", str(world.root / "data/runs/again"),
            "--out-dir", str(world.root / "data/final-readings"), "--live", "--allow-spend",
            *(word for name, run in policies.items() for word in ("--policy", f"{name}={run}")), *options])

    world.runs, world.read = runs, read
    return world


def _record(world, name="final.json"):  # noqa: F811
    (path,) = world.root.glob(f"data/final-readings/*/{name}")
    return json.loads(path.read_text())


def test_every_policy_is_read_once_and_compared_with_what_needs_less(grown):
    assert grown.read() == 0
    record = _record(grown)
    assert (record["status"], record["live"], record["in_doubt"], record["out_of_reach"]) == ("completed", True, 42, 0)
    right = {row["policy"]: row["right"] for row in record["results"]}
    # Of 48 images the first answer gets the 2s and 0s right, and every second look with pictures the 9s, too.
    assert right == {final.SIMPLE: 18, reader.LOOKUP: 36, reader.VOTE: 18, reader.LOOKS["named"]: 18,
                     reader.LOOKS["random"]: 30, LEVEL_0: 30, reader.LOOKS["more"]: 30, HARD: 30, OVERRULED: 30,
                     "graph": 48, "tree": 48}
    assert {name: (one["verdict"], one["right_before"]) for name, one in record["verdicts"].items()} == {
        f"graph against {final.SIMPLE}": ("better", 18), f"tree against {final.SIMPLE}": ("better", 18),
        "graph against tree": ("no answer", 48)}
    # What the words add to the second look, and what the second look adds to what needs less.
    against = record["against_second_look"]
    assert {arm: (one["verdict"], one["fixed"], one["broken"]) for arm, one in against.items()} == {
        "graph": ("better", 18, 0), "tree": ("better", 18, 0)}
    assert {arm: one["fixed"] for arm, one in record["against_level_0"].items()} == {HARD: 0, "graph": 18, "tree": 18}
    assert {arm: (one["fixed"], one["broken"]) for arm, one in record["against_vote"].items()} == {
        HARD: (12, 0), "graph": (30, 0), "tree": (30, 0)}
    assert {other: (one["fixed"], one["broken"]) for other, one in record["level_0_against"].items()} == {
        reader.LOOKUP: (12, 18), reader.VOTE: (12, 0), reader.LOOKS["named"]: (12, 0), reader.LOOKS["random"]: (0, 0)}


def test_words_can_also_grow_on_the_most_similar_images_alone(grown):
    assert grown.read("--grew-on", "nearest") == 0
    record = _record(grown)
    right = {row["policy"]: row["right"] for row in record["results"]}
    # The hard cases are read all the same and stand beside the words, but nothing builds on them.
    turned = reader.OVERRULED.format(LEVEL_0)
    assert len(right) == 11 and (right[HARD], right[turned], right["graph"], right["tree"]) == (30, 30, 48, 48)
    counts = {name: {arm: (one["right_before"], one["right_after"]) for arm, one in record[name].items()}
              for name in ("against_second_look", "against_level_0", "against_vote")}
    assert counts["against_second_look"] == {"graph": (30, 48), "tree": (30, 48)}
    assert counts["against_level_0"] == counts["against_second_look"] | {HARD: (30, 30)}
    assert counts["against_vote"] == {HARD: (18, 30), LEVEL_0: (18, 30), "graph": (18, 48), "tree": (18, 48)}


def test_where_the_judge_is_mostly_wrong_in_training_a_count_overrules_it(grown):
    # Of the digits in doubt between 4 and 9 that it called a 9, only the 4s are on record here.
    again = {image: "9" for image in grown.doubts if image[2:6] in ("open", "tail")}
    grown.run("fours", again)
    assert grown.read("--looked-again", str(grown.root / "data/runs/fours")) == 0
    record = _record(grown)
    # All final images that it calls a 9 there are 4s now: twelve are, and the twelve 9s are lost.
    assert record["against_overruled"]["tree"]["right_before"] == 30 == record["against_second_look"]["tree"][
        "right_before"]
    answers = _record(grown, "answers.json")
    said = {column["policy"]: dict(zip(answers["images"], column["answers"])) for column in answers["columns"]}
    turned = {image for image, label in said[OVERRULED].items() if label != said[HARD][image]}
    assert {image.split("-")[1] for image in turned} == {"open", "tail", "plain"} and len(turned) == 24
    assert {said[OVERRULED][image] for image in turned} == {"4"}


def test_an_image_without_a_first_answer_still_looks_like_a_labeled_one(grown, monkeypatch):
    """And of a 2 that is called a 1 and looks like a 7, neither label is right."""
    monkeypatch.setattr(worker_tests, "_first", lambda image, first=worker_tests._first: (
        {"f-plain-0": None, "f-two-0": "1"}.get(image, first(image))))
    assert grown.read() == 0
    record, answers = _record(grown), _record(grown, "answers.json")
    at = answers["images"].index("f-plain-0")
    said = {column["policy"]: column["answers"][at] for column in answers["columns"]}
    # Without a first answer there is no doubt, so nobody looks again. The seven most similar ones do not agree here.
    assert {policy: label for policy, label in said.items() if label} == {reader.LOOKUP: "9"}
    assert (record["in_doubt"], record["out_of_reach"]) == (41, 1)


def test_the_record_says_that_it_is_running_while_it_runs(grown):
    seen = []
    grown.events = [(("final", 2), lambda: seen.append(_record(grown)))]
    grown.read()
    assert [(one["status"], one["stop_reason"], one["finished_at"]) for one in seen] == [("running", None, None)]


def test_only_images_in_doubt_are_read_again_and_with_what_belongs_to_their_pair(grown):
    grown.read()
    passes = [(len(images), lines) for stage, images, lines in grown.asked if stage == "final"]
    # The simple question, the five second looks and the graph. Two of three texts name a digit's labels.
    assert [n for n, _ in passes] == [48, 42, 42, 42, 42, 42, 42]
    assert passes[-1][1] == {(OPEN, TAIL), (BAR,)} and passes[2][1] == {()}
    questions = [(images[0], text) for stage, images, ((text,),) in (
        (stage, images, tuple(texts)) for stage, images, texts in grown.asked if stage == "question")]
    assert {image[0] for image, _ in questions} == {"f"}
    # The open ones are 4s after one question. The others in doubt between 4 and 9 get a second one.
    assert sorted(text for _, text in questions) == sorted([OPEN] * 24 + [TAIL] * 18 + [BAR] * 18)
    (folder,) = (grown.root / "data/final-readings").iterdir()
    hard = [json.loads(line) for line in (folder / "parts-5.jsonl").read_text().splitlines()]
    learned = {image for row in hard for _, image in row["pictures"]}
    # Hard cases come from training. No validation or final image shows itself.
    assert {image[0] for image in learned} == {"m", "t"} and len(learned) > 10


def test_the_site_shows_every_answer(study, monkeypatch):  # noqa: F811
    assert study.run() == 0
    root = study.folder.parents[2]
    monkeypatch.setattr(studies.standard, "PLAN", root / "p.json")
    monkeypatch.setattr(studies, "_running", lambda registry: [])
    (shown,) = studies.overview(root, None)["records"]
    step = shown["steps"][-1]
    assert step["final"]["against_second_look"]["tree"]["fixed"] == 18 and step["reads"] == []
    page = studies.reading(root, step["records"][0]["id"])
    (row,) = (row for row in page["answers"] if row["image_id"] == "f-tail-0")
    said = {column["policy"]: label for column, label in zip(page["columns"], row["said"])}
    assert [*said] == [row["policy"] for row in shown["results"]] and len(said) == 11
    assert said[final.SIMPLE] == said[LEVEL_0] == "9" and said["graph"] == said["tree"] == row["truth"] == "4"


def test_the_record_names_the_runs_of_each_policy(grown):
    grown.read()
    runs = _record(grown)["runs"]
    assert [run["kind"] for run in runs] == ["judges"] * 7 + ["questions"]
    assert all(len(run["ids"]) == (run["kind"] == "judges") for run in runs)


def test_a_form_that_kept_no_words_is_not_read_but_counts_as_a_comparison(grown, monkeypatch):
    path = grown.root / "data/tree-experiments" / grown.runs["tree"] / "tree.final.json"
    path.write_text((path.parent / "trees/t1.json").read_text())
    assert grown.read() == 0
    record = _record(grown)
    assert record["verdicts"][f"tree against {final.SIMPLE}"]["verdict"] == "did not grow"
    assert "tree" not in {row["policy"] for row in record["results"]} | record["against_vote"].keys()
    assert [one["learned"] for one in record["policies"]] == [3, 0]
    # It answers like the second look it grew on. The graph's p value is corrected for both.
    graph, tree = (record["against_second_look"][arm] for arm in ("graph", "tree"))
    assert (tree["right_before"], tree["right_after"], tree["fixed"], tree["broken"], tree["p"]) == (30, 30, 0, 0, 1)
    assert graph["p_adjusted"] == pytest.approx(2 * graph["p"]) and tree["verdict"] == "no answer"
    level_0 = record["against_level_0"]
    assert {arm: (one["right_after"], one["fixed"]) for arm, one in level_0.items()} == {
        HARD: (30, 0), "graph": (48, 18), "tree": (30, 0)}
    assert level_0["graph"]["p_adjusted"] == pytest.approx(3 * level_0["graph"]["p"])


def test_a_stop_keeps_what_was_read(grown):
    grown.events = [(("final", 3), lambda: grown.judges[-1].stop())]
    assert grown.read() == 1
    record = _record(grown)
    assert (record["status"], record["stop_reason"]) == ("stopped", "canceled")
    assert [row["policy"] for row in record["results"]] == [
        final.SIMPLE, reader.LOOKUP, reader.VOTE, reader.LOOKS["named"]]
    # It can be read again. Once that is complete the images are final.
    assert grown.read() == 0 and grown.read() == 2


@pytest.mark.parametrize("options, fault", [
    (dict(plan="p.json"), "p.json is not a final plan for digits"),
    (dict(policies={"graph": "exp-20261223T000000-aaaaaa"}), "No such file"),
    (("--ways", "nearest,told"), "no final reading looks again this way: told")])
def test_a_reading_that_cannot_work_asks_nobody(grown, capsys, options, fault):
    assert (grown.read(**options) if isinstance(options, dict) else grown.read(*options)) == 2
    assert fault in capsys.readouterr().err and not grown.asked


def test_only_what_grew_for_pairs_on_these_training_images_is_read(grown, capsys):
    path = grown.root / "data/experiments" / grown.runs["graph"] / "experiment.json"
    state = json.loads(path.read_text())
    others = state["split_plan"] | {"fit_ids_sha256": "x"}
    for change, fault in (({"grows": None}, "has not grown for pairs"),
                          ({"split_plan": others}, "was not grown on this plan's")):
        path.write_text(json.dumps(state | change))
        assert grown.read() == 2 and fault in capsys.readouterr().err
