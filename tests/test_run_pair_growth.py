"""A whole growth for all pairs of labels at once. Stand-ins answer and write, and no model is asked."""
import json

from PIL import Image
import pytest

from pipeline.experiment import look_again, pair_judge
from pipeline.experiment.look_again import Alike, Part
from pipeline.experiment.pair_growth import Graph, Tree
from pipeline.tree.answers import FakeRouter
from pipeline.tree.trace import load_traces
from scripts import run_final_reading, run_pair_final, run_pair_growth as worker, run_study
from tests.test_pair_growth import BAR, OPEN, SWAPS, TAIL, USELESS

AREA, QWEN = "MNIST_Digits", "local/qwen4-35b-a3b"
FORMS = pytest.mark.parametrize("form", ["graph", "tree"])
# As in ``test_pair_growth.py``: a 4 can be open or have a tail, a 7 can have a bar, and Qwen misses all of these.
TRUTH = {"open": "4", "tail": "4", "plain": "9", "two": "2", "bar": "7", "sure": "0"}
# The label of the labeled image that looks most like each. All pictures of a label have one gray.
LIKE = TRUTH | {"two": "7"}
GRAY = {"0": 5, "2": 25, "4": 45, "7": 65, "9": 85}
# So many of each: in training, and for validation.
MANY = {kind: (28, 12) if kind in ("plain", "two") else (14, 6) for kind in TRUTH}
SEES = {OPEN: "open", TAIL: "tail", BAR: "bar"}
MEANS = {OPEN: "4", TAIL: "4", BAR: "7", SWAPS: "4"}
ROUNDS = [{"4|9": [USELESS, OPEN, SWAPS], "2|7": [USELESS, SWAPS, USELESS]}, {"4|9": [TAIL], "2|7": [BAR]}]


def _kind(image):
    return image.split("-")[1]


def _first(image):
    """Qwen's first answer. It calls every plain 9 a 4, and the second look repairs that."""
    return {"plain": "4", "sure": "0"}.get(_kind(image)) or _says(image, ())


def _says(image, texts):
    """Qwen on the second look, with these texts."""
    pair = "2|7" if _kind(image) in ("two", "bar") else "4|9"
    known = (MEANS[text] for text in texts if text == SWAPS or SEES.get(text) == _kind(image))
    return next(known, pair[0] if pair == "2|7" else "9")


class World:
    """The files of a study that has read all images once and the ones in doubt twice."""

    def __init__(self, root):
        self.root, self.asked, self.pictures, self.events = root, [], [], []
        # Training, validation and final images, and one labeled image of each label.
        images = [f"{part}-{kind}-{n}" for at, part in enumerate("tvf") for kind in TRUTH
                  for n in range(MANY[kind][min(at, 1)])]
        read = [image for image in images if image[0] != "f"]
        self.doubts = [image for image in read if _kind(image) != "sure"]
        rows, labeled, locked = [], [f"m-{label}-0" for label in GRAY], "x-2-0"
        for image in [*images, *labeled, locked]:
            kind = _kind(image)
            Image.new("L", (28, 28), GRAY[LIKE.get(kind, kind)]).save(root / f"{image}.png")
            rows.append(dict(sample_id=image, repo_rel_path=str(root / f"{image}.png"), sha256=f"{image}-sha",
                             split="validation" if image == locked else "dev_golden",
                             label=TRUTH.get(kind, kind), truth_tier="gold_candidate"))
        (root / "m.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        train, plan = [i for i in images if i[0] == "t"], {
            "schema": "rush-split-plan/1", "area": AREA, "seed": 42, "development_only": True, "manifest": "m.jsonl",
            "validation_split": "validation", "validation_ids": [locked], "fingerprint": None}
        for name, change in {
                "p.json": dict(fit_ids=train, gate_ids=[i for i in images if i[0] == "v"]),
                "f.json": dict(fit_ids=train, gate_ids=[i for i in images if i[0] == "f"], gate_role="final"),
                "all.json": dict(fit_ids=labeled, gate_ids=train[:1])}.items():
            (root / name).write_text(json.dumps(plan | change))
        self.run("first", {image: _first(image) for image in read})
        self.run("again", {image: _says(image, ()) for image in self.doubts})
        alike, parts = {}, {}
        for image in self.doubts:
            pair, said = ("2", "7") if _kind(image) in ("two", "bar") else ("4", "9"), _first(image)
            both = [(label, f"m-{label}-0") for label in pair]
            alike[image] = Alike(said, [next(one for one in both if one[0] != said)] * 7, both)
            parts[image] = Part(both)
        look_again.write_alikes(root / "alike.jsonl", alike)
        look_again.write(root / "parts.jsonl", parts)

    def run(self, name, said):
        folder = self.root / "data" / "runs" / name
        folder.mkdir(parents=True)
        (folder / "label_votes.jsonl").write_text("".join(json.dumps(dict(
            image_id=image, model_id=QWEN, label=label, confidence=0.8, justification="I looked.")) + "\n"
            for image, label in said.items()))
        return folder

    def grow(self, form, *options):
        runs = self.root / "data" / "runs"
        return worker.main([
            "--form", form, "--area", AREA, "--split-plan", str(self.root / "p.json"),
            "--manifest", str(self.root / "m.jsonl"), "--models", QWEN, "--first-answers", str(runs / "first"),
            "--looked-again", str(runs / "again"), "--look-alikes", str(self.root / "alike.jsonl"),
            "--parts", str(self.root / "parts.jsonl"), "--live", "--allow-spend", *options])

    def state(self):
        (path,) = self.root.glob("data/*experiments/*/experiment.json")
        return json.loads(path.read_text())

    def event(self, stage):
        """A test can put something here that happens while the judge reads."""
        for wanted, happens in self.events:
            if wanted == (stage, sum(one[0] == stage for one in self.asked)):
                happens()


@pytest.fixture
def world(tmp_path, monkeypatch):
    world = World(tmp_path)
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker.signal, "signal", lambda *_: None)
    monkeypatch.setattr(worker.judge_pass, "PAUSES_S", (0, 0))
    world.judges = []

    def init(self, *args, init=pair_judge.PairJudge.__init__, **options):
        init(self, *args, **options)
        world.judges.append(self)

    monkeypatch.setattr(pair_judge.PairJudge, "__init__", init)

    def ask(call, root, *, models, ids, into, parts, stage, per_request, **options):
        """Without a picture it looks again and sees no more than the first time."""
        assert (models, per_request, options["paid"]) == ([QWEN], 1, ["--live", "--allow-spend"])
        shown = look_again.listed(parts) if parts else dict.fromkeys(ids, Part())
        assert set(shown) == set(ids)
        world.asked.append((stage, sorted(ids), {tuple(one.lines) for one in shown.values()}))
        world.pictures.append({len(one.pictures) for one in shown.values()})
        into.run_ids = [f"read-{len(world.pictures)}"]
        monkeypatch.setattr(pair_judge.subprocess, "Popen", lambda argv, cwd: Child())
        world.event(stage)
        call(["label"])
        world.run(into.run_ids[0], {
            image: _says(image, one.lines) if one.pictures else _first(image) for image, one in shown.items()})
        into.missing = {}

    class Child:
        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self):
            return 0

    class Router(FakeRouter):
        """Reads a tree's question. The first request of all meets a busy server."""

        def __init__(self, model_id):
            super().__init__(model_id, strategy=lambda _, image, question: (
                SEES.get(question.text) == _kind(image.image_id)))

        def ask_group(self, group, question):
            assert group.pictures_first and {label for label, _ in group.pictures} in ({"4", "9"}, {"2", "7"})
            call = super().ask_group(group, question)
            if not world.asked:
                call.members[0].answers = {question.question_id: "unknown"}
                call.error = call.members[0].error = "provider_error: 429 rate limit"
            world.asked.append(("question", [group.images[0].image_id], {(question.text,)}))
            return call

    def chat(model, usage_sink):
        def write(messages, **_):
            usage_sink.append(dict(model_id=model, input_tokens=1000, output_tokens=100, reasoning_effort="high"))
            about = json.loads(messages[1]["content"][0]["text"])
            texts = world.texts[bool(about.get("tried_before") or about.get("the_model_is_told_already")
                                     or about.get("questions_on_the_way"))]["|".join(about["in_doubt_between"])]
            return json.dumps({"texts": [{"text": text, "why": f"Why {text}"} for text in texts]})
        return write

    world.texts = ROUNDS
    monkeypatch.setattr(worker.judge_pass, "ask", ask)
    monkeypatch.setattr(pair_judge, "RegistryRouter", Router)
    monkeypatch.setattr(worker.pair_writer, "get_chat_callable", chat)
    # A line has to name one of its two labels. These short ones stand for such lines.
    monkeypatch.setattr(worker.pair_writer, "problem", lambda *_, **__: None)
    return world


@FORMS
def test_a_graph_and_a_tree_learn_what_the_judge_did_not_see(world, form):
    assert world.grow(form) == 0
    state = world.state()
    assert [(c["k"], c["status"], c["validation_panel"]["correct"]) for c in state["cycles"]] == [
        (0, "baseline", 18), (1, "accepted", 30), (2, "accepted", 36), (3, "accepted", 48)]
    assert state["status"] == "completed" and state["dry_run"] is False
    assert state["growth_stopped"] == "No pair of labels had enough mistakes left that words can repair, after round 2."
    assert state["notes"] == {"first_answers": ["first"], "looked_again": ["again"]}
    assert state["split_plan"]["gate_n"] == 48 and state["judge_models"] == [QWEN]
    writers = [row for row in state["spend"]["rows"] if row["role"] == "drafter"]
    assert [(row["step"], row["calls"]) for row in writers] == [(2, 2), (3, 2)] and state["cost_usd_total"] > 0


@FORMS
def test_an_ordinary_reading_refuses_what_is_only_for_images_in_doubt(world, form, monkeypatch):
    world.grow(form)
    (folder,) = world.root.glob("data/*experiments/*")
    monkeypatch.setattr(run_final_reading, "ROOT", world.root)
    with pytest.raises(ValueError, match=f"{folder.name} is only for images in doubt between two labels"):
        run_final_reading.load_policy(form, folder.name, {"area": AREA})


def test_a_graph_reads_each_pass_in_a_run_of_its_own(world):
    world.grow("graph")
    state = world.state()
    assert [stage for stage, *_ in world.asked] == [
        *["draft_check"] * 3, "validation", "training", "draft_check", "validation", "training"]
    assert [(one["run_id"], one["step"], one["stage"]) for one in state["passes"]] == [
        (f"read-{n}", 2 if n < 6 else 3, stage) for n, (stage, *_) in enumerate(world.asked, 1)]
    assert world.pictures == [{2}] * 8
    # The validation images hear all lines of their pair. In the second round that is one more for 4 and 9.
    assert world.asked[3][2] == {(OPEN,)} and world.asked[6][2] == {(OPEN, TAIL), (BAR,)}
    assert not any("sure" in image for _, images, _ in world.asked for image in images)
    assert (world.root / "policy-graph" / AREA / "v1.3" / "MD.boundary.4_vs_9.line_2.md").is_file()
    hard = (world.root / "policy-graph" / AREA / "v1.1" / "MD.boundary.4_vs_9.md").read_text()
    assert hard.count("/t-") == 14 + 14 + 28 and "/v-" not in hard


def test_a_tree_asks_one_question_at_a_time_and_again_after_a_busy_moment(world):
    world.grow("tree")
    (folder,) = world.root.glob("data/tree-experiments/*")
    calls = [json.loads(line) for line in (folder / "calls.jsonl").read_text().splitlines()]
    asked = [call for call in calls if call["role"] == "router"]
    assert len(asked) == len(world.asked) and [call["error"] is None for call in asked].count(False) == 1
    first = asked[0]["image_id"], asked[0]["question_ids"]
    assert sum((call["image_id"], call["question_ids"]) == first for call in asked) == 2
    assert {(call["phase"], call["stage"]) for call in asked} == {
        ("candidates", "draft_check"), ("gate", "validation"), ("fit", "training")}
    paths = load_traces(folder / "traces" / "gate-t3.jsonl")
    assert len(paths) == 48 and all(path["label"] == path["truth"] for path in paths)


@FORMS
def test_a_stop_ends_the_run_with_what_it_has(world, form):
    stage = "validation" if form == "graph" else "question"
    world.events.append(((stage, 1 if form == "graph" else 5), lambda: world.judges[0].stop()))
    if form == "tree":
        router = pair_judge.RegistryRouter.ask_group

        def ask_group(self, group, question):
            world.event("question")
            return router(self, group, question)

        pair_judge.RegistryRouter.ask_group = ask_group
    assert world.grow(form) == 1
    state = world.state()
    assert (state["status"], state["stop_reason"]) == ("stopped", "canceled")
    assert [c["status"] for c in state["cycles"]] == ["baseline", "accepted", "stopped"] and state["cost_usd_total"] > 0


@FORMS
@pytest.mark.parametrize("limit, rounds, spent, without", [
    ("0.035", 1, 0.024, 0),     # Two requests a round. The first of the second round could go beyond the limit.
    ("0.052", 2, 0.036, 1),     # Here the second of that round could. Its place gets no text, and the round goes on.
])
def test_the_growth_ends_with_what_it_has_before_the_writer_can_pass_its_limit(
        world, form, limit, rounds, spent, without, monkeypatch):
    monkeypatch.setattr(worker.pair_writer, "highest_price", lambda *_: 0.02)
    assert world.grow(form, "--max-cost-usd", limit) == 0
    state = world.state()
    assert (state["status"], state["stop_reason"]) == ("completed", None)
    assert state["growth_stopped"].startswith(f"After round {rounds} another request to the writer")
    assert [c["status"] for c in state["cycles"]] == ["baseline", "accepted", *["accepted"] * rounds]
    assert state["cost_usd_total"] == pytest.approx(spent) and spent < float(limit)
    sheets = [sheet for cycle in state["cycles"] for sheet in cycle.get("pool", {}).get("sheets", ())]
    assert [str(sheet["error"]).split(":")[0] for sheet in sheets].count("LimitReached") == without


@FORMS
def test_a_writer_that_fails_everywhere_ends_the_run(world, form):
    world.texts = [{"4|9": [], "2|7": []}] * 2
    with pytest.raises(RuntimeError, match="no usable text for any place"):
        world.grow(form)
    state = world.state()
    assert (state["status"], state["stop_reason"]) == ("stopped", "step_failed")
    # Three tries at three replies for each of two places. All of them were paid.
    assert sum(row["calls"] for row in state["spend"]["rows"]) == 3 * 3 * 2 and not world.asked


@FORMS
def test_nothing_grows_on_a_second_look_that_does_not_help(world, form):
    folder = world.root / "data" / "runs"
    (folder / "again" / "label_votes.jsonl").write_text((folder / "first" / "label_votes.jsonl").read_text())
    assert world.grow(form) == 0
    state = world.state()
    assert [c["status"] for c in state["cycles"]] == ["baseline", "skipped"] and not world.asked
    assert state["growth_stopped"].startswith("The second look did not pass") and state["cost_usd_total"] == 0


@pytest.fixture
def study(world, monkeypatch):
    """A study that has read everything twice. Now a graph and a tree grow on its second look and are tested."""
    step = dict(area=AREA, plan="p.json", models=[QWEN], per_request=1, at_once=4)
    steps = [step | dict(kind=kind, id=name, title=name) for kind, name in (
        ("judges", "first"), ("judges", "hard"), ("graph", "graph"), ("tree", "tree"), ("final", "final"))]
    steps[1]["look_again"] = dict(after="first", way="hard", memory="all.json")
    for one in steps[2:]:
        one["grows_on"] = "hard"
    steps[4] |= dict(plan="f.json", policies={"graph": "graph", "tree": "tree"})
    for script in (run_study, run_pair_final):
        monkeypatch.setattr(script, "ROOT", world.root)
        monkeypatch.setattr(script.signal, "signal", lambda *_: None)
    job = run_study.Runner(dict(id="x", title="X", asks="?", learner=QWEN, steps=steps), plans=world.root, live=True)
    job._spent_today = lambda: 0
    mains = {"run_pair_growth.py": worker.main, "run_pair_final.py": lambda argv: run_pair_final.main(
        [*argv, "--out-dir", str(world.root / "data/final-readings")])}
    job._call = lambda argv: mains[argv[2].rpartition("/")[2]](argv[3:])
    job.folder.mkdir(parents=True)
    (world.root / "alike.jsonl").rename(job.folder / "look-alikes.jsonl")
    (world.root / "parts.jsonl").rename(job.folder / "parts-hard.jsonl")
    job.check()
    for record, run in zip(job.state["steps"], ("first", "again")):
        record.update(status="completed", records=[dict(kind="judges", id=run, reading=1, images="training")])
    job.state["steps"][1]["look_again"] = steps[1]["look_again"] | dict(
        first_answers=["first"], parts="parts-hard.jsonl")
    return job


def test_a_study_grows_a_graph_and_a_tree_on_its_second_look_and_tests_both(study):
    assert study.run() == 0
    *grown, final = study.state["steps"][2:]
    for step in grown:
        growth = step["growth"]
        assert (growth["steps"], growth["kept"], step["cost_usd"] > 0) == (3, 3, True)
        assert growth["before"][QWEN]["right"] == 18 and growth["after"][QWEN]["right"] == 48
    # The words add 18 of 48 final images to what the second look alone gets.
    against = final["final"]["against_second_look"]
    assert {arm: (one["right_before"], one["right_after"]) for arm, one in against.items()} == {
        "graph": (30, 48), "tree": (30, 48)}
    assert final["final"]["level_0_against"] and final["final"]["primary_reader"] == QWEN
    rows = {row["policy"]: row["right"] for row in study.state["results"]}
    assert len(rows) == 11 and (rows["simple question"], rows["graph"], rows["tree"]) == (18, 48, 48)


def test_growth_can_build_on_the_second_look_of_an_earlier_study(study, monkeypatch):
    # So the free part can run first, and its answers say how many images the rest needs.
    looks = study.folder.with_name("study-20260101T000000-aaaaaa")
    study.folder.rename(looks)
    study.folder.mkdir()
    state = study.state | {"study_id": looks.name, "study": "looks", "steps": study.state["steps"][:2]}
    (looks / "study.json").write_text(json.dumps(state))
    earlier = {"id": "looks", "steps": study.study["steps"][:2]}
    study.study["steps"], study.state["steps"] = study.study["steps"][2:], study.state["steps"][2:]
    for one in study.study["steps"]:
        one["grows_on"] = "looks/hard"
    monkeypatch.setattr(run_study, "load_study", {"looks": earlier}.__getitem__)
    study.check()
    assert study.run() == 0
    graph, tree, final = study.state["steps"]
    assert graph["growth"]["kept"] == tree["growth"]["kept"] == 3
    assert graph["answers_of"] == {"grows_on": f"{looks.name}: hard"}
    assert {arm: one["right_after"] for arm, one in final["final"]["against_second_look"].items()} == {
        "graph": 48, "tree": 48}


@pytest.mark.parametrize("step, change", [
    (2, {"plan": "other.json"}), (2, {"models": [f"{QWEN}-low"]}), (3, {"grows_on": "first"}),
    (4, {"models": [f"{QWEN}-low"]}), (4, {"grows_on": "first"})])
def test_growth_needs_a_second_look_of_the_same_judge_at_the_same_images(study, step, change):
    (study.plans / "other.json").write_text((study.plans / "p.json").read_text())
    study.study["steps"][step].update(change)
    with pytest.raises(ValueError, match="grows_on needs a second look of its judge at its images"):
        study.check()


def test_nothing_written_by_hand_gets_into_a_graph_or_a_tree(study):
    assert (Graph().learned, Tree().learned) == ({}, {})
    look = study.study["steps"][1]["look_again"]
    look.update(way="told", words={label: "It is drawn in one stroke." for label in "0123456789"})
    with pytest.raises(ValueError, match="it starts without words, and hard has some, written by hand"):
        study.check()


@pytest.mark.parametrize("change, fault", [
    (["--area", "Generative_AI"], "Only digits can grow"), (["--models", f"{QWEN},{QWEN}-low"], "too many values"),
    (["--looked-again", "gone"], "has no answer for 140 of 140"), (["--parts", "empty.jsonl"], "says nothing about")])
def test_a_run_that_cannot_work_is_refused_before_anybody_is_asked(world, capsys, monkeypatch, change, fault):
    monkeypatch.chdir(world.root)
    (world.root / "empty.jsonl").write_text("")
    assert world.grow("graph", *change) == 2 and fault in capsys.readouterr().err
    assert not world.asked and not list(world.root.glob("data/experiments/*"))
    # Spending needs a word of its own.
    needed = "form area split-plan manifest models first-answers looked-again look-alikes parts".split()
    assert worker.main([word for name in needed for word in (f"--{name}", "graph")] + ["--live"]) == 2
