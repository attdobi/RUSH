"""The graph and the tree of one study get the same images, rules and second chances. No paid calls."""
import json
import re
import shutil

import pytest

from pipeline.experiment.rule_writer import RuleWriter
from pipeline.experiment.start_empty import NAMING_LABELS, wording_problem
from pipeline.manifest import load_policy_markdown, load_records
from pipeline.providers.decisions import zero_shot_question
from pipeline.providers.kg_label import brief_prompt, task_of
from pipeline.scoring.tasks import task_for_area
from pipeline.tree.drafter import build_question_messages, parse_candidates
from pipeline.tree.model import ROOT_ID
from scripts import run_experiment as graph_cli
from scripts import run_tree_experiment as tree_cli
from tests.test_hidden_rule import AREA, REPO, SEED, reply, sets  # noqa: F401 - fixture

LUNA = "openai/gpt-6-luna-low"


@pytest.fixture
def grow(sets, tmp_path, monkeypatch):  # noqa: F811
    """Run the graph arm on the hidden rule with a scripted drafter and a scripted judge."""
    plans = sets[0] / "plans"
    files = ["--manifest", str(plans / "Flags-simple-500.manifest.jsonl"),
             "--split-plan", str(plans / "Flags-simple-500.validation.json")]
    truth = {r.sample_id: r.sme_label for r in load_records(plans / "Flags-simple-500.manifest.jsonl")}
    shutil.copytree(SEED, tmp_path / "policy-graph" / AREA / "v0.0")
    asked, runs = [], []

    def plain(label, i):
        """No to everything at first, yes to everything under a broad draft, else right."""
        return ("flag" if "screen 1" in label and "broad" in asked[0]["replies"][0] else
                truth[i] if "screen" in label or "candidate" in label else "no_flag")

    says = [plain]

    def judge(*, sample_ids, label, models, run_id, **_):
        def answer(i):
            return says[-1](label, i)

        runs.append(label)
        folder = tmp_path / "data/runs" / run_id
        (folder / "scoring").mkdir(parents=True)
        records = [dict(image_id=i, sme_truth=truth[i], votes=[
            dict(image_id=i, model_id=m, label=answer(i)) for m in models]) for i in sample_ids]
        (folder / "label_votes.jsonl").write_text("".join(
            json.dumps(v) + "\n" for r in records for v in r["votes"]))
        (folder / "scoring/misalignment.json").write_text(json.dumps({"records": [
            r for r in records if any(v["label"] != r["sme_truth"] for v in r["votes"])]}))
        return dict(run_id=folder.name, errored_calls=0)

    monkeypatch.setattr(graph_cli, "ROOT", tmp_path)
    monkeypatch.setattr(graph_cli, "_run_child", judge)
    monkeypatch.setattr(graph_cli.signal, "signal", lambda *_: None)
    monkeypatch.setattr(graph_cli, "_run_cost", lambda _: 0.0)

    def go(*replies, options=(), ends_with=0):
        script = iter(replies)
        asked.append(dict(replies=replies, messages=[], settings=[]))

        def chat(messages, **settings):
            asked[-1]["messages"].append(messages)
            asked[-1]["settings"].append(settings)
            return next(script)

        monkeypatch.setattr(graph_cli.exp, "fake_drafter_callable", lambda _: chat)
        code = graph_cli.main(["--area", AREA, "--models", LUNA, "--k-max", "1", *files, "--seed", "42",
                               "--policy-version", "v0.0", "--screen-scope", "seen", *options])
        (path,) = (tmp_path / "data/experiments").glob("*/experiment.json")
        assert code == ends_with
        return json.loads(path.read_text()), asked[-1]["messages"], asked[-1]["settings"]

    return dict(go=go, files=files, truth=truth, out=tmp_path / "trees", runs=runs,
                judge=says.append)


def test_both_arms_learn_from_the_same_images_at_every_step(grow):
    options = ["--k-max", "2", "--batch-n", "40"]
    graph, _, _ = grow["go"](*[reply()] * 9, options=options)
    assert tree_cli.main(["--area", AREA, "--models", LUNA, *grow["files"], "--training-screen", "on",
                          "--candidates", "1", "--out-root", str(grow["out"]), *options]) == 0
    tree = json.loads(next(grow["out"].glob("*/experiment.json")).read_text())
    steps = [[sorted(c["train_ids"]) for c in state["cycles"] if c["k"]] for state in (graph, tree)]
    assert steps[0] == steps[1] and [len(ids) for ids in steps[0]] == [40, 40]


def test_a_reply_refused_for_its_wording_is_asked_again_and_uses_no_draft(grow):
    state, messages, _ = grow["go"](reply(rule="Flag the digits [3, 5, 8]."), reply(),
                                    options=["--draft-attempts", "1"])
    (cycle,) = [c for c in state["cycles"] if c["k"]]
    assert cycle["status"] == "accepted"
    (draft,) = cycle["draft_validation"]
    assert draft["passed"] and draft["refused"][0].startswith("in the rule, it uses '['")
    assert draft["refused"][0] in str(messages[1][-1]["content"])


def test_three_refused_replies_use_one_draft_and_the_next_one_learns_why(grow):
    state, messages, _ = grow["go"](*[reply(title="Flags: three digits")] * 3, reply(),
                                    options=["--draft-attempts", "2"])
    (cycle,) = [c for c in state["cycles"] if c["k"]]
    first, second = cycle["draft_validation"]
    assert not first["passed"] and len(first["refused"]) == 3 and second["passed"]
    assert "without a colon in the title" in json.loads(messages[3][-1]["content"])["repairs"][0]
    assert cycle["status"] == "accepted" and len(cycle["draft_screen"]["screens"]) == 1


def test_the_drafter_sees_the_images_its_draft_broke(grow):
    state, messages, settings = grow["go"](reply(rule="Flag every digit, a broad rule."), reply(), options=[
        "--draft-attempts", "2", "--redraft-images", "3", "--drafter-effort", "high"])
    (cycle,) = [c for c in state["cycles"] if c["k"]]
    broad, narrow = cycle["draft_screen"]["screens"]
    ids = broad["counterexample_ids"]
    assert len(ids) == 3 and set(ids) <= set(broad["bad_ids"]) and not broad["pass"] and narrow["pass"]
    assert not set(ids) & {*cycle["anchor_ids"], *cycle["aligned_anchor_ids"]}
    assert set(ids) <= set(cycle["train_ids"]) and "counterexample_ids" not in narrow
    told = json.loads(messages[1][-1]["content"])
    assert [row["image_id"] for row in told["broken_samples"]] == ids
    # Its votes are the ones under the draft that broke it.
    assert all(vote["label"] == "flag" for row in told["broken_samples"] for vote in row["votes"])
    assert {s["reasoning_effort_override"] for s in settings} == {"high"}


@pytest.mark.parametrize("area", ["Flagged_Digits", "Generative_AI", "MNIST_Digits"])
@pytest.mark.parametrize("text, named", [
    ("Is the digit a 3/5/8 with thin strokes?", None),
    ("Do the shadows/highlights differ between both cheeks?", None),
    ("Are the strokes at most two pixels wide?", "'pixels'"),
    ("Does it look like the one in img_12?", "single image"),
    ("Is it as high as its width and height allow?", "image file"),
])
def test_graph_rules_and_tree_questions_share_one_wording_check(area, text, named):
    problem = wording_problem(text)
    assert problem is None if named is None else named in problem
    # The same sentence as a graph rule ...
    draft = json.dumps(dict(summary="A rule.", title="A rule", rule=text, favors="several"))
    base = REPO / "policy-graph" / area / "v0.0"
    if named:
        with pytest.raises(ValueError, match="in the rule"):
            RuleWriter(area).parse(draft, base_dir=base)
    else:
        RuleWriter(area).parse(draft, base_dir=base)
    # ... and as a tree question.
    tree = tree_cli.simple_tree(area)
    kept, refused = parse_candidates(
        json.dumps({"candidates": [{"question": text}]}), tree=tree,
        leaf_id=tree.leaves()[0].node_id, max_candidates=1, plain_wording=True)
    assert [r["reason"] for r in refused] == ([problem] if named else []) and bool(kept) == (not named)


@pytest.mark.parametrize("area, question", [
    ("Generative_AI", "Is this image AI-generated (made by a generative image model) rather than "
                      "a real photograph?"),
    ("MNIST_Digits", "Review the image and return the digit in the image (0–9)."),
])
def test_every_run_starts_from_the_question_of_its_area(area, question):
    # The judges, and a graph before its first rule.
    seed = load_policy_markdown(REPO / "policy-graph" / area / "v0.0")
    assert brief_prompt(seed, area=area)[1] == question
    # The Decisions models.
    task = task_for_area(area)
    assert zero_shot_question(task.classes, task.positive_class).instructions == question
    # The first step of a tree.
    tree = tree_cli.simple_tree(area)
    assert tree.questions() == {tree.node(ROOT_ID).question_id: question}


# What an earlier version told the drafters to look for in each area.
CUES = ("finger", "hand", "shadow", "reflection", "texture", "skin", "lens", "garbled", "anatomy",
        "stroke", "loop", "stem", "bar", "crossing", "slant", "open top", "handwrit")


def test_every_area_gets_the_same_instructions_and_no_hints():
    graph, tree = set(), set()
    for area in ("Generative_AI", "MNIST_Digits", "Flagged_Digits"):
        rule = RuleWriter(area).system
        start = tree_cli.simple_tree(area)
        question = build_question_messages(
            tree=start, leaf_id=start.leaves()[0].node_id, class_counts={}, examples=[],
            max_candidates=1, k=1, gate_context={"rule": "x"})[0]["content"]
        task = task_of(area)
        # Both drafters are told what the judges are told about the area, and nothing else about it.
        assert start.node(ROOT_ID).question in task
        for text, seen in ((rule, graph), (question, tree)):
            assert text.count(task) == 1 and text.count(NAMING_LABELS) == 1
            seen.add(text.replace(task, ""))
            words = text.replace(task, "").lower()
            assert not [cue for cue in CUES if re.search(rf"\b{cue}", words)]
    assert len(graph) == len(tree) == 1
