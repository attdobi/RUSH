"""The final reading: who answered what, what counts as wrong, who won. No paid calls."""
import json
import shutil
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline.experiment import final_reading as final
from pipeline.experiment import judge_pass
from pipeline.experiment import start_flag
from pipeline.experiment.rule_writer import RuleWriter
from pipeline.manifest import load_policy_markdown
from pipeline.providers import kg_label, registry
from pipeline.experiment.split_plan import plan_fingerprint, plan_summary
from pipeline.experiment.verdict import rate_range
from pipeline.scoring.tasks import FLAG_BINARY, MNIST_MULTICLASS
from pipeline.scoring.thresholds import pick_recall_fpr_cut
from pipeline.tree import first_answer
from pipeline.tree.model import DecisionTree
from scripts import run_final_reading as cli
from scripts.run_tree_experiment import simple_binary_tree, simple_mnist_tree

LUNA, GEMINI, HAIKU = cli.PANEL
QWEN = "local/qwen4-35b-a3b-low"
AREA = start_flag.AREA
N = 100
TREE_RUN = "texp-20261222T000000-aaaaaa"


def test_a_missing_answer_is_wrong_on_both_sides():
    truth = {"a": "flag", "b": "flag", "c": "no_flag", "d": "no_flag"}
    row = final.score({"a": "flag", "c": "no_flag"}, truth, FLAG_BINARY)
    assert (row["right"], row["missing"], row["recall"], row["fpr"]) == (2, 2, .5, .5)
    digits = final.score({"a": "3"}, {"a": "3", "b": "5"}, MNIST_MULTICLASS)
    assert digits["right"] == 1 and digits["missing"] == 1 and digits["recall"] == .5


def test_cutoff_takes_the_best_balance_and_stays_near_the_middle():
    assert pick_recall_fpr_cut([.2, .3, .9, .95], [False, False, True, True]) == .5
    # 0.3 and 0.9 are equally good. 0.3 is closer to the middle.
    assert pick_recall_fpr_cut([.2, .3, .6, .9], [False, True, False, True]) == .3
    # 0.4 to 0.6 all separate the classes. The plain 0.5 is kept.
    assert pick_recall_fpr_cut([.1, .3, .6, .9], [False, False, True, True]) == .5
    assert pick_recall_fpr_cut([.1, .2, .3, .4], [False, False, True, True]) == .3
    with pytest.raises(ValueError):
        pick_recall_fpr_cut([.1, .2], [True, True])
    # Half the AI images need a cutoff that also flags 5 of 100 real ones. Within 0.03 that is out.
    scores = [.9] * 50 + [.3] * 50 + [.35] * 5 + [.1] * 95
    positives = [True] * 100 + [False] * 100
    assert pick_recall_fpr_cut(scores, positives) == .3
    assert pick_recall_fpr_cut(scores, positives, max_extra_fpr=.03) == .5
    assert pick_recall_fpr_cut(scores, positives, max_extra_fpr=.05) == .3
    votes = [dict(image_id="a", labeler_id=LUNA, label="no_flag", confidence=.7),
             dict(image_id="a", labeler_id=HAIKU, label="flag", confidence=.9)]
    scores = final.judge_scores(votes, FLAG_BINARY, LUNA)
    assert scores == {"a": pytest.approx(.3)}
    assert final.at_cutoff(scores, .25, FLAG_BINARY) == {"a": "flag"}


def test_a_row_is_the_average_of_its_readings():
    truth = {"a": "flag", "b": "flag", "c": "no_flag", "d": "no_flag"}
    right = dict(truth)
    once = [("simple question", LUNA, right), ("graph", LUNA, right)]
    again = [("simple question", LUNA, {**right, "a": "no_flag"}), ("graph", LUNA, right)]
    out = final.summarize(truth, once + again, task=FLAG_BINARY, primary=LUNA)
    simple, graph = out["results"]
    assert (simple["readings"], simple["right_each"], simple["right"], simple["recall"]) == (2, [4, 3], 4, .75)
    assert graph["right_each"] == [4, 4]
    assert (simple["recall_each"], simple["fpr_each"]) == ([1, .5], [0, 0])
    # How often the reader gave the same answer both times.
    assert (simple["same_every_time"], graph["same_every_time"]) == (3, 4)
    asked = out["comparisons"][LUNA]["graph against simple question"]
    assert (asked["readings"], asked["fixed"], asked["broken"], asked["gain"]) == (2, 1, 0, .5)
    # Stopped after the first graph reading: one reading of each is compared.
    asked = final.summarize(truth, once + again[:1], task=FLAG_BINARY)["comparisons"][LUNA]
    assert asked["graph against simple question"]["readings"] == 1


def test_rates_come_with_their_range():
    assert rate_range(3 / 100, 100) == [pytest.approx(.0103, abs=1e-4), pytest.approx(.0845, abs=1e-4)]
    assert rate_range(15 / 500, 500) == [pytest.approx(.0183, abs=1e-4), pytest.approx(.0489, abs=1e-4)]
    assert rate_range(0, 500)[0] == 0 and rate_range(0, 500)[1] == pytest.approx(.0076, abs=1e-4)
    assert rate_range(1, 50)[1] == 1
    truth = {f"p{i}": "flag" for i in range(50)} | {f"n{i}": "no_flag" for i in range(100)}
    wrong = {i: "flag" if i in ("n1", "n2", "n3") else label for i, label in truth.items()}
    # Five readings of 100 images are still 100 images.
    row = final.average([wrong] * 5, truth, FLAG_BINARY)
    assert row["fpr"] == .03 and row["fpr_range"] == rate_range(.03, 100)
    assert row["recall_range"] == rate_range(1, 50)
    digits = final.average([{"a": "3"}], {"a": "3", "b": "5"}, MNIST_MULTICLASS)
    assert digits["recall_range"] is digits["fpr_range"] is digits["same_every_time"] is None


def test_asking_twice_is_a_control_that_costs_nothing():
    truth = {"a": "flag", "b": "flag", "c": "no_flag", "d": "no_flag", "e": "flag"}
    once = {"a": "flag", "b": "no_flag", "c": "no_flag", "d": "no_flag"}
    again = {"a": "no_flag", "b": "flag", "c": "flag", "d": "no_flag"}
    # One yes is enough. An image without any answer stays without one.
    assert final.one_yes(once, again, FLAG_BINARY) == {
        "a": "flag", "b": "flag", "c": "flag", "d": "no_flag"}
    assert final.one_yes({}, {"d": "no_flag"}, FLAG_BINARY) == {"d": "no_flag"}
    readings = [(policy, reader, answers) for reader in (LUNA, HAIKU) for policy, answers in (
        (final.SIMPLE, once), (final.SIMPLE_AGAIN, again), ("tree", truth))] * 2
    out = final.summarize(truth, readings, task=FLAG_BINARY, primary=LUNA)
    (row,) = [r for r in out["results"] if r["policy"] == final.TWICE]
    assert (row["reader"], row["readings"], row["caught"], row["false_alarms"]) == (LUNA, 2, 2, 1)
    assert list(out["against_asked_twice"]) == ["tree"]
    assert (out["against_asked_twice"]["tree"]["fixed"], out["against_asked_twice"]["tree"]["broken"]) == (2, 0)
    assert list(out["controls_against_simple"]) == [final.TWICE]
    digits = final.summarize({"a": "3"}, [(p, LUNA, {"a": "3"}) for p in (final.SIMPLE, final.SIMPLE_AGAIN)],
                             task=MNIST_MULTICLASS, primary=LUNA)
    assert "against_asked_twice" not in digits and len(digits["results"]) == 2


def test_looking_once_more_is_a_free_control_for_a_tree_of_digits(tmp_path):
    truth = {f"d{i}": label for i, label in enumerate("8" * 6 + "9" * 6 + "1" * 6)}
    # The first reading knows the 8s and has two 1s wrong. The second one takes the 8s for 9s.
    first = truth | dict.fromkeys(("d12", "d13"), "7")
    again = truth | dict.fromkeys(("d0", "d1", "d2", "d3", "d4", "d5"), "9")
    assert final.once_more(first, again, ["9"]) == truth
    assert final.once_more({}, again, ["9"]) == again == final.once_more(first, again, [])
    readings = [(policy, HAIKU, answers) for policy, answers in (
        (final.SIMPLE, first), (final.SIMPLE_AGAIN, again), (final.TREE, truth))]
    out = final.summarize(truth, readings, task=MNIST_MULTICLASS, primary=HAIKU, asks_after=["9"])
    # The tree is no better than a second look here, and that look alone changed as much.
    assert out["against_control"]["tree"]["fixed"] == out["against_control"]["tree"]["broken"] == 0
    assert out["controls_against_simple"][final.ASKED_AGAIN]["fixed"] == 2
    assert "against_control" not in final.summarize(truth, readings, task=MNIST_MULTICLASS, primary=HAIKU)
    # It looks where the tree asks its first own question. A tree below a graph does not start from this reading.
    tree = simple_mnist_tree().split_leaf("r.9", question="Is it an 8?", yes_label="8", no_label="9")
    tree.save(tmp_path / "tree.json")
    policy = dict(name="tree", path=tmp_path / "tree.json")
    for policies, task, labels in (([policy], MNIST_MULTICLASS, ["9"]), ([policy], FLAG_BINARY, []),
                                   ([{**policy, "start_policy": "exp-1"}], MNIST_MULTICLASS, []),
                                   ([{**policy, "name": "tree of the third round"}], MNIST_MULTICLASS, [])):
        reading = SimpleNamespace(policies=policies, task=task)
        assert cli.Reading._labels_with_questions(reading) == labels


def test_digits_get_verdicts_and_a_comparison_with_the_best_model():
    truth = {f"d{i}": str(i % 10) for i in range(40)}
    wrong = dict.fromkeys(truth, "x")
    readings = [(final.SIMPLE, HAIKU, wrong), (final.SIMPLE_AGAIN, HAIKU, wrong),
                (final.GRAPH, HAIKU, truth), (final.TREE, HAIKU, wrong),
                (final.SIMPLE, LUNA, truth), (final.SIMPLE_AGAIN, LUNA, truth)]
    out = final.summarize(truth, readings, task=MNIST_MULTICLASS, primary=HAIKU, best_start=LUNA)
    assert {name: row["verdict"] for name, row in out["verdicts"].items()} == {
        "graph against simple question": "better", "tree against simple question": "no answer",
        "graph against tree": "better"}
    # Learning closed the gap to the best model, or it did not.
    assert {arm: (row["right_before"], row["verdict"]) for arm, row in out["against_best_start"].items()} == {
        "graph": (40, "no answer"), "tree": (40, "worse")}


def test_a_best_model_that_read_once_stands_beside_every_reading():
    truth = {f"p{i}": "flag" if i % 2 else "no_flag" for i in range(40)}
    late = truth | dict.fromkeys(("p1", "p3"), "no_flag")
    readings = [(final.SIMPLE, HAIKU, late), (final.TREE, LUNA, truth), (final.TREE, LUNA, late)]
    out = final.summarize(truth, readings, task=FLAG_BINARY, primary=LUNA, best_start=HAIKU)
    row = out["against_best_start"]["tree"]
    assert (row["readings"], row["right_before"], row["right_after"]) == (2, 38, 39)


def test_a_judges_changes_count_by_request_and_the_question_is_checked_against_itself():
    truth = {"a": "flag", "b": "flag", "c": "no_flag", "d": "no_flag"}
    missed = dict.fromkeys(truth, "no_flag")
    readings = [(policy, reader, answers) for reader in (LUNA, "decisions/x") for policy, answers in (
        (final.SIMPLE, missed), (final.SIMPLE_AGAIN, truth), ("graph", truth))]
    out = final.summarize(truth, readings, task=FLAG_BINARY, primary=LUNA,
                          requests={LUNA: [["a", "b"], ["c", "d"]]})
    judge, api = (out["comparisons"][r]["graph against simple question"] for r in (LUNA, "decisions/x"))
    assert (judge["requests"], judge["p"]) == (2, 1) and (api["requests"], api["p"]) == (4, .5)
    twice = out["same_question_twice"][LUNA]
    assert (twice["fixed"], twice["broken"], twice["requests"]) == (2, 0, 2)
    assert out["changed_on_second_reading"][LUNA] == 2


def test_a_tree_that_asks_by_branch_is_judged_by_its_own_requests():
    """The four fixed images are four draws in the judge's requests, but two in the ones of the branch."""
    truth = dict.fromkeys("abcdef", "flag") | {"x": "no_flag", "y": "no_flag"}
    mixed = [["a", "x"], ["b", "y"], ["c", "e"], ["d", "f"]]
    walk = [dict(image_id=i, call_id="", phase="root") for i in truth]
    walk += [dict(image_id=i, call_id=call, phase="gate") for i, call in zip("abcd", ("1", "1", "2", "2"))]
    walk += [dict(image_id="b", call_id="3", phase="gate")]     # Asked once more, or a question further down.
    own = final.tree_requests(walk, mixed)
    assert own == [["a"], ["b"], ["c", "d"], ["x"], ["y"], ["e"], ["f"]]
    missed = truth | dict.fromkeys("abcd", "no_flag")
    readings = [(policy, LUNA, answers) for policy, answers in (
        (final.SIMPLE, missed), (final.SIMPLE_AGAIN, missed), ("graph", truth), ("tree", truth))]
    out = final.summarize(truth, readings, task=FLAG_BINARY, primary=LUNA, requests={LUNA: mixed},
                          own_requests={"tree": [["a", "b"], ["c", "d"], ["e", "f"], ["x", "y"]]})
    rows = out["comparisons"][LUNA]
    # The graph was read in the judge's requests only. For the tree the grouping that leaves most to chance counts.
    assert rows["graph against simple question"]["p"] == .125
    assert rows["tree against simple question"]["p"] == .5 == out["verdicts"]["tree against simple question"]["p"]


def test_a_walk_with_an_unanswered_question_has_no_label():
    rows = [dict(model_id=LUNA, image_id="a", label="flag", n_defaulted=0, path=[]),
            dict(model_id=LUNA, image_id="b", label="flag", n_defaulted=1, path=[])]
    assert final.tree_answers(rows, FLAG_BINARY) == {LUNA: {"a": "flag"}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Finished growth runs on disk. Children answer by a scripted rule."""
    ids = {use: [f"{use}{i:02d}" for i in range(N)] for use in ("fit", "gate", "final", "seal")}
    truth = {i: "flag" if int(i[-2:]) % 2 else "no_flag" for group in ids.values() for i in group}
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("".join(json.dumps(dict(
        sample_id=i, label=label, split="holdout" if i.startswith("seal") else "dev_golden",
        repo_rel_path=f"{i}.png", truth_tier="gold_candidate")) + "\n" for i, label in truth.items()))
    plans = {}
    for role in ("validation", "final"):
        plan = dict(schema="rush-split-plan/1", area=AREA, seed=42, development_only=True,
                    manifest="m.jsonl", pool_split="dev_golden", validation_split="holdout",
                    fit_ids=ids["fit"], gate_ids=ids["gate" if role == "validation" else "final"],
                    validation_ids=ids["seal"], gate_role=role)
        plan["fingerprint"] = plan_fingerprint(plan)
        (tmp_path / f"{role}.json").write_text(json.dumps(plan))
        plans[role] = plan
    graphs = tmp_path / "policy-graph" / AREA
    shutil.copytree(cli.ROOT / "policy-graph" / AREA / "v0.0", graphs / "v0.0")
    shutil.copytree(graphs / "v0.0", graphs / "v1.1")
    files, _, _ = RuleWriter(AREA).parse(json.dumps(dict(
        summary="Odd.", title="Odd digits", rule="Flag an odd digit.", favors="flag")),
        base_dir=graphs / "v0.0")
    for name, text in files.items():
        (graphs / "v1.1" / name).write_text(text)
    grown = dict(area=AREA, status="completed", split_plan=plan_summary(plans["validation"]))

    def growth(version="v1.1", split=True, tree_config=None, tree_notes=None, tree_run=TREE_RUN, **changed):
        folder = tmp_path / "data/experiments/exp-20261222T000000-aaaaaa"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "experiment.json").write_text(json.dumps({**grown, "current_version": version, **changed}))
        folder = tmp_path / "data/tree-experiments" / tree_run
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "experiment.json").write_text(json.dumps({
            **grown, **({"config": tree_config} if tree_config else {}),
            **({"notes": tree_notes} if tree_notes else {})}))
        tree = simple_binary_tree(AREA)
        if split:
            tree = tree.split_leaf("r.n", question="Is it odd?", yes_label="flag", no_label="no_flag")
        tree.save(folder / "tree.final.json")

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli.signal, "signal", lambda *_: None)
    calls = []
    script = {"dropped": 0, "dropped_for_good": 0, "refused": 0, "canceled_at": None, "ending": cli.Stopped("canceled"),
              "exits": [], "once": [], "teaches_nothing": None, "cut_off": 0}
    monkeypatch.setattr(judge_pass, "wait", lambda *_, **__: None)

    def arg(argv, name):
        return argv[argv.index(name) + 1] if name in argv else None

    def answer(image, knows):
        return truth[image] if knows else "no_flag"

    def call(self, argv, once=False):
        calls.append(argv)
        script["once"] += [arg(argv, "--models")] * once
        models = (arg(argv, "--models") or arg(argv, "--apis")).split(",")
        if argv[0] == judge_pass.SCRIPT:
            folder = tmp_path / "data/runs" / arg(argv, "--run-id")
            folder.mkdir(parents=True)
            wanted = arg(argv, "--sample-ids").split(",")
            name = arg(argv, "--policy-graph-version-label") or arg(argv, "--policy-version")
            knows = name != "v0.0" and not (script["teaches_nothing"] and script["teaches_nothing"] in name)
            rows = [dict(image_id=i, model_id=m, labeler_id=m, confidence=.8, justification="a cue",
                         label=answer(i, knows),
                         prompt_version="kg-brief-v1",
                         policy_graph_version=f"{AREA}.{arg(argv, '--policy-version')}")
                    for m in models for i in wanted]
            if script["dropped"] and len(wanted) == N:
                rows = rows[script["dropped"]:]
            rows = [r for r in rows if r["image_id"] not in ids["final"][:script["dropped_for_good"]]]
            cut = [r for r in rows if r["image_id"] in ids["final"][:script["cut_off"]]]
            rows = [r for r in rows if r not in cut]
            (folder / "errors.jsonl").write_text("".join(json.dumps(dict(
                image_id=r["image_id"], model_id=r["model_id"], record=dict(batch_parse_failure="max_tokens"))) + "\n"
                for r in cut))
            (folder / "label_votes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (folder / "run_manifest.json").write_text(json.dumps(dict(finished_at="now", cost=dict(
                per_model={m: dict(physical_requests=4, total_cost_usd=.1) for m in models}))))
        elif argv[0].endswith("run_tree_experiment.py"):
            folder = tmp_path / "data/tree-experiments" / arg(argv, "--experiment-id")
            (folder / "traces").mkdir(parents=True)
            (folder / "traces/gate-t0.jsonl").write_text("".join(json.dumps(dict(
                image_id=i, model_id=m, label=answer(i, int(i[-2:]) < 75), n_defaulted=0, path=[]))
                + "\n" for m in models for i in ids["final"]))
            (folder / "calls.jsonl").write_text(json.dumps(dict(
                phase="gate", k=0, model_id=models[0], cost_usd=.2)) + "\n")
            # A tree by branch asks the images that it puts right in four requests of its own.
            (folder / "answers.jsonl").write_text("".join(json.dumps(dict(
                image_id=i, model_id=m, phase="gate", call_id=f"{m}-{n // 10}")) + "\n"
                for m in models for n, i in enumerate(i for i in ids["final"] if answer(i, int(i[-2:]) < 75) == "flag")))
            (folder / "experiment.json").write_text(json.dumps(dict(
                status="completed", cost_usd_total=.2,
                traces=[dict(role="gate", file="traces/gate-t0.jsonl")])))
        else:
            code = script["exits"].pop(0) if script["exits"] else 0
            for api in models:
                broke = code and api == models[-1]    # Halfway. The ones before it were through.
                folder = tmp_path / "data/zero-shot" / f"zs-{len(calls)}-{api[-1]}"
                folder.mkdir(parents=True)
                (folder / "calls.jsonl").write_text("".join(json.dumps(dict(
                    api=api, image_id=i, truth=truth[i], cost_usd=.001, input_tokens=9,
                    pred_plain_rule=None if i in ids["final"][:script["refused"]]
                    else answer(i, "--policy-dir" in argv))) + "\n"
                    for i in ids["final"][:N // 2 if broke else N]))
                (folder / "run.json").write_text(json.dumps(dict(
                    status="stopped_unpriced" if broke else "incomplete" if script["refused"] else "finished")))
        if len(calls) == script["canceled_at"]:
            raise script["ending"]
        return code if "--apis" in argv else 0

    monkeypatch.setattr(cli.Reading, "_call", call)
    tune = tmp_path / "tune/label_votes.jsonl"
    tune.parent.mkdir()
    tune.write_text("".join(json.dumps(dict(
        image_id=i, model_id=LUNA, labeler_id=LUNA, label="no_flag", justification="a cue",
        confidence=.6 if truth[i] == "flag" else .9, prompt_version="kg-brief-v1",
        policy_graph_version=f"{AREA}.v0.0")) + "\n" for i in ids["fit"]))

    def go(*extra, live=True, plan="final", tree_run=TREE_RUN, tuned=True):
        argv = ["--area", AREA, "--split-plan", str(tmp_path / f"{plan}.json"), "--manifest", str(manifest),
                "--policy", "graph=exp-20261222T000000-aaaaaa", *(["--policy", f"tree={tree_run}"] if tree_run else []),
                *(["--tune-votes", str(tune)] if tuned else []), "--out-dir", str(tmp_path / "out"), *extra]
        code = cli.main(argv + (["--live", "--allow-spend"] if live else []))
        found = sorted((tmp_path / "out").glob("*/final.json"))
        return code, json.loads(found[-1].read_text()) if found else None

    growth()
    return dict(go=go, growth=growth, calls=calls, script=script, root=tmp_path, tune=tune)


def test_five_readers_three_policies_one_verdict(world):
    code, state = world["go"]("--max-cost-usd", "5")
    assert code == 0 and state["status"] == "completed"
    read = {(r["policy"], r["reader"]) for r in state["results"]}
    for reader in (*cli.PANEL, *cli.DECISIONS):
        assert {(p, reader) for p in ("simple question", "graph", "tree")} <= read
    verdicts = {name: v["verdict"] for name, v in state["verdicts"].items()}
    assert verdicts["graph against simple question"] == "better"
    assert set(verdicts) == set(final.MAIN)
    assert state["cutoff"] == {"cutoff": pytest.approx(.4), "tuned_on": N,
                               "rule": "largest recall minus FPR on training images, with FPR at "
                                       "most 0.03 above the plain answer"}
    assert state["changed_on_second_reading"][LUNA] == 0
    # Judges read ten images in a request, Decisions models one.
    assert {reader: rows["graph against simple question"]["requests"]
            for reader, rows in state["comparisons"].items()} == {
                **dict.fromkeys(cli.PANEL, N // 10), **dict.fromkeys(cli.DECISIONS, N)}
    # Three judge passes at $0.30, two tree walks at $0.20, 400 direct calls.
    assert state["cost_usd_total"] == pytest.approx(.9 + .4 + .4)
    assert {row["stage"] for row in state["spend"]["rows"]} == {"final"}
    assert str(world["root"]) not in json.dumps(state)


def test_without_a_judge_nobody_gets_a_verdict(world):
    code, state = world["go"]("--judges", "", "--max-cost-usd", "5", tuned=False)
    assert code == 0 and state["status"] == "completed"
    assert state["primary_reader"] is None and state["verdicts"] is None
    # Each Decisions model stands against its own simple question.
    assert {r["reader"] for r in state["results"]} == set(state["comparisons"]) == set(cli.DECISIONS)
    for rows in state["comparisons"].values():
        assert rows["tree against simple question"]["gain"] > 0


def test_only_the_judges_read_a_graph_that_comes_with_example_pictures(world):
    _, plain = world["go"]("--max-cost-usd", "5")
    (rule,) = (world["root"] / "policy-graph" / AREA / "v1.1").glob("*learned*")
    rule.write_text(kg_label.with_examples(rule.read_text(), [("flag", "data/images/a.png")]))
    shutil.rmtree(world["root"] / "out")
    code, state = world["go"]("--max-cost-usd", "5")
    assert code == 0 and state["verdicts"]["graph against simple question"]["verdict"] == "better"
    assert {r["reader"] for r in state["results"] if r["policy"] == "graph"} == set(cli.PANEL)
    assert {r["reader"] for r in state["results"] if r["policy"] == "tree"} == {*cli.PANEL, *cli.DECISIONS}
    before, after = (one["policies"][0] for one in (plain, state))
    assert "example_pictures" not in before and after["example_pictures"] == 1
    assert before["fingerprint"] != after["fingerprint"]


def _show(world, *labels):
    """The graph now shows a labeled training picture for each of these labels."""
    (rule,) = (world["root"] / "policy-graph" / AREA / "v1.1").glob("*learned*")
    rule.write_text(kg_label.with_examples(rule.read_text(), [
        (label, f"fit{2 * n + (label == 'flag'):02d}.png") for n, label in enumerate(labels, 20)]))


def test_the_graph_stands_beside_as_many_pictures_chosen_without_growth(world):
    _show(world, "flag", "no_flag", "flag")
    world["script"]["teaches_nothing"] = ".pictures-"
    code, state = world["go"]("--max-cost-usd", "9", "--picture-controls", "2", "--readings", "2")
    assert code == 0 and state["status"] == "completed"
    sets = {name: [[(one["label"], one["image_id"]) for one in shown] for shown in sets]
            for name, sets in state["picture_sets"].items()}
    # Luna was equally sure of all its mistakes on the training images, so the first ones count.
    assert sets[final.SUREST] == [[("flag", "fit01"), ("flag", "fit03"), ("flag", "fit05")]]
    first, second = sets[final.BY_CHANCE]
    assert first != second and [[label for label, _ in shown] for shown in (first, second)] == [
        ["flag", "no_flag", "flag"]] * 2
    # Only the primary reader sees them, every set once in each round.
    rows = {(r["policy"], r["reader"]): r["readings"] for r in state["results"] if r["policy"] in sets}
    assert rows == {(final.SUREST, LUNA): 2, (final.BY_CHANCE, LUNA): 4}
    # They come the way a graph shows its pictures, with no word about them.
    folder = world["root"] / "out" / state["reading_id"]
    for n, shown in enumerate((*sets[final.SUREST], first, second)):
        policy = load_policy_markdown(folder / f"pictures-{n}")
        assert kg_label.learned_rules(policy, AREA) == [kg_label.BY_EXAMPLE]
        assert kg_label.example_pictures(policy) == tuple((label, f"{i}.png") for label, i in shown)
    # The graph is the better choice here, and the surest mistakes are no better than chance.
    found = {name: {arm: (row["verdict"], row["readings"], row["accuracy"]["change"])
                    for arm, row in state[name].items()}
             for name in ("against_surest_pictures", "against_random_pictures")}
    assert found == {"against_surest_pictures": {"graph": ("better", 2, .5)},
                     "against_random_pictures": {"graph": ("better", 4, .5), final.SUREST: ("no answer", 4, 0)}}
    # The study keeps the three verdicts it always had.
    assert set(state["verdicts"]) == set(final.MAIN)


def test_the_surest_pictures_are_chosen_as_they_were_while_the_graph_grew(world, capsys):
    """By how short the thought was, if the graph's own pictures of that kind were found that way."""
    _show(world, "flag", "flag")
    votes = [json.loads(line) for line in world["tune"].read_text().splitlines()]
    alone = ("--judges", QWEN, "--primary", QWEN, "--apis", "", "--max-cost-usd", "9", "--picture-controls", "1")

    def surest(name, **more):
        """More confident of the later images, and with a longer thought for them."""
        world["tune"].write_text("".join(json.dumps({
            **v, "model_id": QWEN, "labeler_id": QWEN, "confidence": .5 + n / 1000,
            **{key: value + n for key, value in more.items()}}) + "\n" for n, v in enumerate(votes)))
        code, state = world["go"](*alone, "--out-dir", str(world["root"] / name), tree_run=None)
        if code == 0:
            state = json.loads(next((world["root"] / name).glob("*/final.json")).read_text())
            return state["policies"][0].get("sure_by"), [
                one["image_id"] for one in state["picture_sets"][final.SUREST][0]]
        return code, capsys.readouterr().err

    assert surest("a", reasoning_tokens=20) == (None, ["fit99", "fit97"])
    world["growth"](surest_mistakes=True, sure_by="confidence")
    assert surest("b", reasoning_tokens=20) == ("confidence", ["fit99", "fit97"])
    world["growth"](surest_mistakes=True, sure_by="thinking")
    assert surest("c", reasoning_tokens=20) == ("thinking", ["fit01", "fit03"])
    code, said = surest("d")
    assert code == 2 and f"the answers of {QWEN} do not say how long it thought" in said


def test_more_sets_of_pictures_can_join_a_finished_reading(world):
    _show(world, "flag", "flag")
    paid = ("--max-cost-usd", "9", "--picture-controls")
    _, first = world["go"](*paid, "1", "--reading-id", "final-1")
    before = len(world["calls"])
    # The same reading again, or one with more sets that pays for everything once more, is refused.
    for again in (("1",), ("3",), ("1", "--answers-from", "final-1")):
        assert world["go"](*paid, *again, "--reading-id", "final-2")[0] == 2
    assert len(world["calls"]) == before
    code, state = world["go"](*paid, "3", "--reading-id", "final-2", "--answers-from", "final-1")
    assert code == 0 and state["picture_sets"][final.BY_CHANCE][:1] == first["picture_sets"][final.BY_CHANCE]
    # Only the primary reader is asked again, and only for the pictures.
    asked = [dict(zip(argv, argv[1:])) for argv in world["calls"][before:]]
    assert [(one["--models"], one["--policy-graph-version-label"]) for one in asked] == [
        (LUNA, f"{AREA}.pictures-{n}") for n in range(4)]
    assert state["against_random_pictures"]["graph"]["readings"] == 3


@pytest.mark.parametrize("shown, settings", [
    (["flag"] * 2, dict(tuned=False)), ([], {}), (["flag"] * (N // 2 + 1), {})])
def test_other_pictures_need_a_graph_with_pictures_and_enough_mistakes(world, capsys, shown, settings):
    if shown:
        _show(world, *shown)
    assert world["go"]("--max-cost-usd", "9", "--picture-controls", "2", **settings)[0] == 2
    said = capsys.readouterr().err
    assert ("hold only 50 mistakes" if len(shown) > 2 else "needs a graph that shows labeled pictures") in said
    assert not world["calls"]


def test_a_decisions_model_can_be_the_reader_that_learned(world, capsys):
    ours = "decisions/local/jev-2b"
    alone = ("--judges", ours, "--primary", ours, "--per-request", "1", "--max-cost-usd", "5")
    # A tree of the older kind would only fail at its turn, after the graph has been read.
    assert world["go"](*alone, "--apis", "", tuned=False)[0] == 2
    assert "only if it grew with --question-shape alone" in capsys.readouterr().err
    assert world["go"]("--apis", ours, "--max-cost-usd", "5", tree_run=None)[0] == 2
    assert "reads as one of the --judges" in capsys.readouterr().err
    _show(world, "flag")
    code, state = world["go"](*alone, "--apis", "", tuned=False, tree_run=None)
    assert code == 0 and {(r["policy"], r["reader"]) for r in state["results"]} == {
        (policy, ours) for policy in (final.SIMPLE, final.SIMPLE_AGAIN, final.TWICE, "graph")}
    assert state["verdicts"]["graph against simple question"]["verdict"] == "better"
    # A tree that grew in the shape of its own requests is read in it, from the answers to the simple question.
    world["growth"](tree_config={"question_shape": "alone"})
    before = len(world["calls"])
    code, state = world["go"](*alone, "--apis", "", "--out-dir", str(world["root"] / "tree"), tuned=False)
    state = json.loads(next((world["root"] / "tree").glob("*/final.json")).read_text())
    (walk,) = [c for c in world["calls"][before:] if "--question-shape" in c]
    assert code == 0 and walk[walk.index("--models") + 1] == ours and "--root-answers" in walk
    assert {"graph against simple question", "tree against simple question", "graph against tree"} <= set(
        state["verdicts"])
    # It reads one image at a time. OpenAI's service takes several, and then chance counts requests.
    luna = "decisions/gpt-6-luna"
    world["go"]("--judges", f"{luna},{ours}", "--primary", luna, "--per-request", "25", "--max-cost-usd", "5",
                "--apis", "", "--out-dir", str(world["root"] / "other"), tuned=False, tree_run=None)
    state = json.loads(next((world["root"] / "other").glob("*/final.json")).read_text())
    assert {reader: rows["graph against simple question"]["requests"]
            for reader, rows in state["comparisons"].items()} == {luna: N // 25, ours: N}


def test_a_chat_model_on_a_card_of_our_own_reads_every_image_alone_and_for_free(world):
    _show(world, "flag")
    _, state = world["go"]("--judges", f"{LUNA},{QWEN}", "--primary", LUNA, "--max-cost-usd", "5", "--apis", "",
                           tuned=False, tree_run=None)
    # Beside a judge that takes ten at once, each is counted by its own requests.
    assert {reader: rows["graph against simple question"]["requests"]
            for reader, rows in state["comparisons"].items()} == {LUNA: N // 10, QWEN: N}
    # Its first pass needs no money in hand. A hosted judge's does.
    for judge, passes in ((LUNA, 0), (QWEN, 1)):
        before = len(world["calls"])
        world["go"]("--judges", judge, "--primary", judge, "--max-cost-usd", "0.04", "--apis", "", "--out-dir",
                    str(world["root"] / f"poor-{passes}"), tuned=False, tree_run=None)
        assert len(world["calls"]) - before == passes


def test_an_answer_that_was_cut_off_on_our_own_card_is_wrong_and_asked_only_once(world, monkeypatch):
    alone = ("--judges", QWEN, "--primary", QWEN, "--apis", "", "--max-cost-usd", "5")
    monkeypatch.setenv(registry.LOCAL_MAX_TOKENS_VAR, "1500")
    # Of four images a hosted judge would be asked again, and then the reading would end.
    world["script"].update(cut_off=10, canceled_at=2)
    _, stopped = world["go"](*alone, tuned=False, tree_run=None)
    assert (stopped["status"], stopped["max_tokens"], len(world["calls"])) == ("stopped", 1500, 2)
    # What has been read is taken over, with its cut answers, if the limit is still the same.
    monkeypatch.setenv(registry.LOCAL_MAX_TOKENS_VAR, "3000")
    assert _go_on(world, stopped["reading_id"], *alone, tuned=False, tree_run=None) == (2, None, [])
    monkeypatch.setenv(registry.LOCAL_MAX_TOKENS_VAR, "1500")
    code, state, calls = _go_on(world, stopped["reading_id"], *alone, tuned=False, tree_run=None)
    assert code == 0 and state["status"] == "completed" and len(calls) == 2
    assert {r["policy"]: (r["missing"], r["right"]) for r in state["results"]} == {
        **dict.fromkeys((final.SIMPLE, final.SIMPLE_AGAIN, final.TWICE), (10, 45)), final.GRAPH: (10, 90)}
    # A hosted judge keeps its own limit, so the record names none.
    world["script"]["cut_off"] = 0
    world["go"]("--judges", LUNA, "--max-cost-usd", "5", "--apis", "", "--out-dir", str(world["root"] / "hosted"),
                tuned=False, tree_run=None)
    assert "max_tokens" not in json.loads(next((world["root"] / "hosted").glob("*/final.json")).read_text())


def test_a_completed_reading_keeps_every_answer(world):
    _, state = world["go"]("--max-cost-usd", "5")
    folder = world["root"] / "out" / state["reading_id"]
    saved = json.loads((folder / "answers.json").read_text())
    assert saved["schema"] == "rush.final-answers/1"
    assert len(saved["images"]) == len(saved["truth"]) == N
    rows = {(r["policy"], r["reader"]): r["right_each"] for r in state["results"]
            if r["policy"] not in (final.TUNED, final.TWICE)}
    columns = {}
    for c in saved["columns"]:
        columns.setdefault((c["policy"], c["reader"]), []).append(
            sum(a == t for a, t in zip(c["answers"], saved["truth"], strict=True)))
        assert c["reading"] == len(columns[c["policy"], c["reader"]])
    assert rows == columns


def test_the_primary_reader_reads_again_and_starts_each_walk_afresh(world):
    code, state = world["go"]("--max-cost-usd", "9", "--readings", "3", "--true-rule", "simple")
    assert code == 0 and state["primary_readings"] == 3
    readings = {(r["policy"], r["reader"]): r["readings"] for r in state["results"]}
    mine = {policy: n for (policy, reader), n in readings.items() if reader == LUNA}
    assert mine == dict.fromkeys((final.SIMPLE, final.SIMPLE_AGAIN, "graph", "tree", final.TUNED,
                                  final.TWICE, final.TRUE_RULE), 3)
    assert {n for (_, reader), n in readings.items() if reader != LUNA} == {1}
    assert all(row["readings"] == 3 for row in state["verdicts"].values())
    assert set(state["verdicts"]) == set(final.MAIN)
    # Each walk of the tree starts from its own second reading.
    walks = [c[c.index("--root-answers") + 1] for c in world["calls"] if "--root-answers" in c]
    seconds = [run["ids"][0] for run in state["runs"] if run["policy"] == final.SIMPLE_AGAIN]
    assert [Path(path).parent.name for path in walks] == seconds and len(set(seconds)) == 3


@pytest.mark.parametrize("options, three, alone, apis", [
    ([], "8", "24", "16"), (["--concurrency", "3"], "3", "3", "3")])
def test_each_model_gets_as_many_open_requests_as_its_provider_can_take(world, options, three, alone, apis):
    assert world["go"]("--max-cost-usd", "50", "--readings", "2", *options)[0] == 0
    asked = {(argv[argv.index("--models") + 1], argv[argv.index("--concurrency") + 1])
             for argv in world["calls"] if "--models" in argv}
    # The three judges read side by side, the one that learned also alone.
    assert asked == {(",".join(cli.PANEL), three), (LUNA, alone), (",".join(cli.DECISIONS), apis)}


def test_the_true_rule_is_read_like_a_learned_rule_and_only_by_the_primary_reader(world):
    _, state = world["go"]("--max-cost-usd", "5", "--true-rule", "exception")
    (call,) = [c for c in world["calls"] if "--policy-dir" in c and c[0] == judge_pass.SCRIPT]
    folder = Path(call[call.index("--policy-dir") + 1])
    assert kg_label.learned_rules(load_policy_markdown(folder), AREA) == [start_flag.TRUE_RULES["exception"]]
    assert call[call.index("--models") + 1] == LUNA and "--policy-version" not in call
    assert call[call.index("--policy-graph-version-label") + 1] == f"{AREA}.true-rule"
    assert [r["reader"] for r in state["results"] if r["policy"] == final.TRUE_RULE] == [LUNA]
    assert final.TRUE_RULE not in " ".join(state["verdicts"])


def test_each_arm_has_a_control_that_only_the_primary_reader_reads(world):
    code, state = world["go"]("--max-cost-usd", "9", "--readings", "2", "--controls")
    assert code == 0
    controls = {r["reader"]: r["readings"] for r in state["results"] if r["policy"] in
                (final.NEUTRAL, final.ASKED_AGAIN)}
    assert controls == {LUNA: 2}
    # The graph's control has one rule that points at nothing.
    call = next(c for c in world["calls"] if "--policy-dir" in c and c[0] == judge_pass.SCRIPT)
    folder = Path(call[call.index("--policy-dir") + 1])
    assert kg_label.learned_rules(load_policy_markdown(folder), AREA) == [final.NEUTRAL_RULE]
    # The tree's control repeats the question on the one branch the grown tree has split.
    tree = DecisionTree.load(folder.parent / "asked-again.json")
    root, again = tree.node("r"), tree.node("r.n")
    assert again.question == f"Look at the image once more. {root.question}" and tree.n_questions == 2
    assert [tree.node(f"r.n.{branch}").label for branch in "yn"] == ["flag", "no_flag"]
    assert state["written"] == {final.NEUTRAL: final.NEUTRAL_RULE, final.ASKED_AGAIN: again.question}
    # Each of its walks starts from that round's second reading, as the grown tree's does.
    walks = [c[c.index("--root-answers") + 1] for c in world["calls"] if "--root-answers" in c]
    assert len(walks) == 4 and walks[0] == walks[1] != walks[2] == walks[3]
    # The stand-in is right about everything under any rule, so the graph has shown nothing.
    assert state["verdicts"]["graph against simple question"]["verdict"] == "better"
    assert {arm: row["verdict"] for arm, row in state["against_control"].items()} == {
        "graph": "no answer", "tree": "no answer"}
    assert state["against_tuned_cutoff"]["graph"]["p_adjusted"] >= state["against_tuned_cutoff"]["graph"]["p"]
    # What the controls reach alone, so that a gain can be set beside it.
    assert {name: row["verdict"] for name, row in state["controls_against_simple"].items()} == {
        final.TUNED: "no answer", final.TWICE: "no answer", final.NEUTRAL: "better",
        final.ASKED_AGAIN: "better"}


def test_the_control_keeps_a_split_on_how_sure_the_first_answer_was(tmp_path):
    # It asks nobody. Below it the grown tree asks something on one of the two sides.
    sure = first_answer.QUESTIONS[2]
    tree = DecisionTree.stump(area=AREA, classes=("flag", "no_flag"), label="flag").split_leaf(
        "r", question="Is it red?", yes_label="flag", no_label="no_flag").split_leaf(
        "r.n", question=sure, yes_label="no_flag", no_label="flag").split_leaf(
        "r.n.n", question="Is it round?", yes_label="flag", no_label="no_flag")
    tree.save(tmp_path / "tree.json")
    reading = SimpleNamespace(area=AREA, task=FLAG_BINARY, folder=tmp_path, state={"written": {}})
    control = DecisionTree.load(cli.Reading._asked_again(reading, {"path": tmp_path / "tree.json"})["path"])
    assert {node_id: node.question for node_id, node in control.nodes.items() if not node.is_leaf} == {
        "r": "Is it red?", "r.n": sure, "r.n.n": "Look at the image once more. Is it red?"}
    assert {leaf.node_id: leaf.label for leaf in control.leaves()} == {
        "r.y": "flag", "r.n.y": "no_flag", "r.n.n.y": "flag", "r.n.n.n": "no_flag"}


def test_an_arm_that_did_not_grow_needs_no_control(world):
    world["growth"](version="v0.0")
    _, state = world["go"]("--max-cost-usd", "9", "--controls")
    assert list(state["written"]) == [final.ASKED_AGAIN] and list(state["against_control"]) == ["tree"]


def test_the_best_model_on_the_simple_question_is_named_before_the_reading(world):
    code, state = world["go"]("--max-cost-usd", "5", "--best-start", HAIKU, "--readings", "2")
    rows = state["against_best_start"]
    assert code == 0 and state["best_start"] == HAIKU and set(rows) == {"graph", "tree"}
    # Its two readings of the simple question, against two of the grown policy.
    assert (rows["graph"]["readings"], rows["graph"]["right_before"], rows["graph"]["right_after"]) == (
        2, N // 2, N)
    assert rows["graph"]["verdict"] == "better"
    assert world["go"]("--max-cost-usd", "5", "--best-start", LUNA)[0] == 2


def test_only_a_judge_can_read_again(world):
    assert world["go"]("--max-cost-usd", "5", "--readings", "2", "--primary", "someone")[0] == 2
    assert not world["calls"]


def test_judges_start_the_tree_from_their_second_reading(world):
    world["go"]("--max-cost-usd", "5")
    walks = [c for c in world["calls"] if c[0].endswith("run_tree_experiment.py")]
    second = [c for c in world["calls"] if c[0] == judge_pass.SCRIPT][1]
    votes = walks[0][walks[0].index("--root-answers") + 1]
    assert Path(votes).parent.name == second[second.index("--run-id") + 1]
    assert "--root-answers" not in walks[1]
    assert all(c[c.index("--k-max") + 1] == "0" for c in walks)


def test_a_tree_that_grew_below_the_graph_starts_from_the_graphs_answers(world):
    world["growth"](tree_notes={"start_policy": {"record": "exp-20261222T000000-aaaaaa"}})
    code, state = world["go"]("--max-cost-usd", "9", "--readings", "2", "--controls",
                              # The tree is named first. Its graph is read before it all the same.
                              "--policy", "tree again=texp-20261222T000000-aaaaaa")
    assert code == 0 and [p.get("start_policy") for p in state["policies"]] == [
        None, *["exp-20261222T000000-aaaaaa"] * 2]
    graph = [run["ids"][0] for run in state["runs"] if run["policy"] == "graph" and run["kind"] == "judges"]
    walks = [Path(c[c.index("--root-answers") + 1]).parent.name for c in world["calls"] if "--root-answers" in c]
    # The tree, its second name and its control, then the tree and its control in the second round.
    assert len(set(graph)) == 2 and walks == [graph[0]] * 3 + [graph[1]] * 2
    assert sum("--start-policy" in c for c in world["calls"]) == 5
    # A Decisions model has no such answers to start from.
    assert {r["policy"] for r in state["results"] if r["reader"] in cli.DECISIONS} == {"simple question", "graph"}
    world["growth"](tree_notes={"start_policy": {"record": "exp-20261222T000000-bbbbbb"}})
    shutil.rmtree(world["root"] / "out")
    assert world["go"]("--max-cost-usd", "9") == (2, None)


def test_a_tree_is_read_in_the_form_it_grew_in(world):
    """Luna reads one image with one question worse than ten together, so the form is part of the tree."""
    def shapes(calls):
        return [c[c.index("--question-shape") + 1] for c in calls if "--question-shape" in c]

    world["go"]("--max-cost-usd", "5", "--controls")
    before = list(world["calls"])
    assert set(shapes(before)) == {"single"}    # A record from before there was a choice.
    world["growth"](tree_config={"question_shape": "judge"})
    shutil.rmtree(world["root"] / "out")
    _, state = world["go"]("--max-cost-usd", "5", "--controls")
    assert shapes(world["calls"][len(before):]) == ["judge"] * 3
    assert [p.get("question_shape") for p in state["policies"]] == [None, "judge"]
    mixed = state["comparisons"][LUNA]["tree against simple question"]
    world["growth"](tree_config={"question_shape": "branch"})
    shutil.rmtree(world["root"] / "out")
    _, state = world["go"]("--max-cost-usd", "5", "--controls")
    assert shapes(world["calls"])[-3:] == ["branch"] * 3
    own = state["comparisons"][LUNA]["tree against simple question"]
    assert own["gain"] == mixed["gain"] and own["p"] == 2 / 2**4 > mixed["p"]
    # The answers get the length they had while the tree grew, also for its control.
    assert not any("--short-answers" in c for c in world["calls"]) and not state["policies"][1]["short_answers"]
    world["growth"](tree_config={"question_shape": "branch", "short_answers": True})
    shutil.rmtree(world["root"] / "out")
    before = len(world["calls"])
    _, state = world["go"]("--max-cost-usd", "5", "--controls")
    walks = [c for c in world["calls"][before:] if "--question-shape" in c]
    assert len(walks) == 3 and all("--short-answers" in c for c in walks) and state["policies"][1]["short_answers"]


def test_images_left_out_are_asked_once_more(world):
    world["script"]["dropped"] = 2
    _, state = world["go"]("--max-cost-usd", "5")
    assert [len(r["ids"]) for r in state["runs"] if r["kind"] == "judges"] == [2, 2, 2]
    assert all(r["missing"] == 0 for r in state["results"])


def test_an_arm_that_kept_no_rule_is_not_read(world):
    world["growth"](version="v0.0")
    _, state = world["go"]("--max-cost-usd", "5")
    assert "graph" not in {r["policy"] for r in state["results"]}
    assert state["verdicts"]["graph against simple question"] == {
        "verdict": "did not grow", "why": "the run kept no rule"}
    assert "graph against tree" not in state["verdicts"]


def test_a_tree_keeps_questions_not_rules(world):
    world["growth"](split=False)
    _, state = world["go"]("--max-cost-usd", "5")
    assert state["verdicts"]["tree against simple question"]["why"] == "the run kept no question"


def test_the_cap_stops_the_next_reading_and_keeps_the_record(world):
    code, state = world["go"]("--max-cost-usd", "0.5")
    assert code == 1 and (state["status"], state["stop_reason"]) == ("stopped", "cost_cap")
    # Nobody looks at single final answers before the reading is done.
    assert not list((world["root"] / "out").glob("*/answers.json"))
    assert {r["policy"] for r in state["results"]} >= {"simple question"}


@pytest.mark.parametrize("call, cost", [(2, .6), (4, 1.1), (5, 1.3)])
def test_a_canceled_reading_counts_what_it_cost_and_uses_no_answer_of_it(world, call, cost):
    """Three judge passes at $0.30, a tree walk at $0.20 and 200 direct calls at $0.001 come first."""
    world["script"]["canceled_at"] = call
    code, state = world["go"]("--max-cost-usd", "5")
    assert code == 1 and (state["status"], state["stop_reason"]) == ("stopped", "canceled")
    assert state["cost_usd_total"] == pytest.approx(cost)
    assert [run["kind"] for run in state["runs"]] == ["judges", "judges", "judges", "tree"][:call - 1]


def test_a_reading_that_breaks_counts_what_it_cost(world):
    """The study runner was killed, so nobody takes this reading's output any more."""
    world["script"].update(canceled_at=4, ending=BrokenPipeError())
    with pytest.raises(BrokenPipeError):
        world["go"]("--max-cost-usd", "5", "--reading-id", "final-mine")
    state = json.loads((world["root"] / "out/final-mine/final.json").read_text())
    assert (state["status"], state["stop_reason"]) == ("stopped", "step_failed")
    assert state["cost_usd_total"] == pytest.approx(1.1)


def _rows(state):
    return sorted(state["results"], key=lambda r: (r["policy"], r["reader"]))


def test_readers_side_by_side_give_the_same_result(world):
    paid = ("--max-cost-usd", "9", "--readings", "3", "--controls")
    _, one = world["go"](*paid)
    before = len(world["calls"])
    shutil.rmtree(world["root"] / "out")
    code, all_at_once = world["go"](*paid, "--side-by-side")
    assert code == 0 and all_at_once["status"] == "completed"
    for key in ("verdicts", "comparisons", "changed_on_second_reading", "cutoff"):
        assert all_at_once[key] == one[key]
    assert _rows(all_at_once) == _rows(one)
    # Each model has runs of its own, so the slowest does not hold up the others.
    calls = [dict(zip(c, c[1:])) for c in world["calls"][before:]]
    assert {c["--models"] for c in calls if "--models" in c} == {*cli.PANEL, *cli.DECISIONS}
    assert {c["--apis"] for c in calls if "--apis" in c} == set(cli.DECISIONS)


@pytest.fixture
def in_batches(world, monkeypatch):
    """``in_batches(n, ...)``: a reading by Haiku alone. Its first ``n`` calls go on once all of them have begun."""
    call = cli.Reading._call
    tune = world["root"] / "tune/label_votes.jsonl"
    tune.write_text(tune.read_text().replace(LUNA, HAIKU))

    def go(n, *extra, cap="9", options=("--half-price",), **settings):
        together = threading.Barrier(n, timeout=20)

        def begin(self, argv, **kw):
            if judge_pass.HALF_PRICE in argv:
                together.wait()
            with self.lock:
                return call(self, argv, **kw)

        monkeypatch.setattr(cli.Reading, "_call", begin)
        before = len(world["calls"])
        code, state = world["go"]("--max-cost-usd", cap, "--judges", HAIKU, "--primary", HAIKU, "--apis", "",
                                  "--readings", "3", *options, *extra, **settings)
        return code, state, world["calls"][before:]
    return go


def _by_kind(calls):
    return Counter(("tree" if argv[0] != judge_pass.SCRIPT else argv[argv.index("--policy-version") + 1],
                    judge_pass.HALF_PRICE in argv) for argv in calls)


def test_readings_in_batches_are_all_sent_at_the_start(world, in_batches):
    """Each can take an hour. Only a tree waits, for the answers that it starts from."""
    _, usual, calls = in_batches(1, options=())
    assert _by_kind(calls) == {("v0.0", False): 6, ("v1.1", False): 3, ("tree", False): 3}
    shutil.rmtree(world["root"] / "out")
    code, state, calls = in_batches(9)
    assert code == 0 and state["status"] == "completed"
    assert _by_kind(calls) == {("v0.0", True): 6, ("v1.1", True): 3, ("tree", False): 3}
    for key in ("verdicts", "comparisons", "changed_on_second_reading", "cutoff", "cost_usd_total"):
        assert state[key] == usual[key]
    assert _rows(state) == _rows(usual)


def test_a_graph_with_labeled_pictures_is_read_at_the_usual_price(world, in_batches):
    (rule,) = (world["root"] / "policy-graph" / AREA / "v1.1").glob("*learned*")
    rule.write_text(kg_label.with_examples(rule.read_text(), [("flag", "data/images/a.png")]))
    code, _, calls = in_batches(6)
    assert code == 0 and _by_kind(calls) == {("v0.0", True): 6, ("v1.1", False): 3, ("tree", False): 3}


def test_batches_have_to_fit_under_the_cap_together_and_finished_ones_do_not_count(world, in_batches):
    guess = judge_pass.half_price_usd([HAIKU], N)
    assert guess == pytest.approx(N * (1100 * .1 + 100 * .5) / 1e6 / 2)
    code, state, calls = in_batches(9, cap=f"{8.5 * guess:.6f}")
    assert code != 0 and state["stop_reason"] == "cost_cap" and calls == []
    shutil.rmtree(world["root"] / "out")
    world["script"]["canceled_at"] = len(world["calls"]) + 10    # The first walk of the tree.
    _, stopped, _ = in_batches(9)
    assert stopped["status"] == "stopped" and len(stopped["runs"]) == 9
    world["script"]["canceled_at"] = None
    code, state, calls = in_batches(9, "--go-on-from", stopped["reading_id"], "--reading-id", "final-9", cap="1")
    assert _by_kind(calls) == {("tree", False): 3} and state is not None and code == 0


def test_half_price_is_for_claude_and_says_so(world, capsys):
    assert world["go"]("--max-cost-usd", "5", "--half-price")[0] == 2 and not world["calls"]
    assert "--side-by-side" in capsys.readouterr().err
    code, _ = world["go"]("--max-cost-usd", "5", "--half-price", "--side-by-side")
    halved = [argv[argv.index("--models") + 1] for argv in world["calls"] if judge_pass.HALF_PRICE in argv]
    assert code == 0 and halved == [HAIKU] * 3


def test_a_reader_that_breaks_off_does_not_stop_the_others_side_by_side(world):
    world["script"]["exits"] = [4]    # A refusal for money, at one of the Decisions models.
    code, state = world["go"]("--max-cost-usd", "5", "--readings", "2", "--side-by-side")
    assert code != 0 and state["status"] == "stopped"
    walked = {r["reader"]: r["readings"] for r in state["results"] if r["policy"] == "tree"}
    (other,) = set(walked) & set(cli.DECISIONS)
    assert walked == {**dict.fromkeys((*cli.PANEL, other), 1), LUNA: 2}


def test_final_images_are_read_once(world):
    assert world["go"]("--max-cost-usd", "5")[0] == 0
    before = len(world["calls"])
    assert world["go"]("--max-cost-usd", "5")[0] == 2 and len(world["calls"]) == before


def test_a_run_that_was_stopped_is_read_as_far_as_it_got(world):
    world["growth"](status="stopped", cycles=[{}] * 18)
    code, state = world["go"]("--max-cost-usd", "5")
    assert code == 0 and [p.get("stopped_in_step") for p in state["policies"]] == [17, None]
    world["growth"](status="failed")
    assert world["go"]("--max-cost-usd", "5")[0] == 2


def test_refuses_a_plan_or_a_run_that_has_seen_the_images(world):
    assert world["go"]("--max-cost-usd", "5", plan="validation")[0] == 2
    seen = plan_summary(json.loads((world["root"] / "final.json").read_text()))
    world["growth"](split_plan=seen)
    assert world["go"]("--max-cost-usd", "5")[0] == 2
    assert world["go"]()[0] == 2  # live without a cap
    assert not world["calls"]


def test_a_lost_call_of_a_decisions_model_does_not_end_a_reading_that_was_paid_for(world):
    world["script"]["exits"] = [cli.DIRECT_LOST_CALL]
    code, state = world["go"]("--max-cost-usd", "5")
    assert code == 0 and state["status"] == "completed"
    # The first try of the one that broke off is paid for and on the record. Its answers are not used.
    assert state["cost_usd_total"] == pytest.approx(.9 + .4 + .4 + .05)
    first, lost, again = [run for run in state["runs"] if run["kind"] == "direct"][:3]
    assert lost["broke_off"] and "broke_off" not in first and "broke_off" not in again
    assert [run["readers"] for run in (first, lost, again)] == [[api] for api in (*cli.DECISIONS, cli.DECISIONS[1])]
    assert [argv[argv.index("--apis") + 1] for argv in world["calls"] if "--apis" in argv][:2] == [
        ",".join(cli.DECISIONS), cli.DECISIONS[1]]
    assert lost["ids"] != again["ids"]
    assert all(r["readings"] == 1 for r in state["results"] if r["reader"] in cli.DECISIONS)


@pytest.mark.parametrize("exits", [[cli.DIRECT_LOST_CALL] * 3, [4]])    # 4 is a refusal for money.
def test_a_decisions_model_that_stays_away_ends_the_reading(world, exits):
    world["script"]["exits"] = list(exits)
    code, state = world["go"]("--max-cost-usd", "5")
    assert code != 0 and state["status"] != "completed" and world["script"]["exits"] == []
    # Half of its answers are no result, and the one before it has its own.
    assert {r["reader"] for r in state["results"] if r["reader"] in cli.DECISIONS} == {cli.DECISIONS[0]}


def test_a_decisions_model_that_stays_away_does_not_take_the_other_one_along(world):
    world["script"]["exits"] = [4]
    code, state = world["go"]("--max-cost-usd", "5", "--judges", "", "--side-by-side", tuned=False)
    assert code != 0 and state["status"] == "stopped"
    assert Counter(r["reader"] for r in state["results"]) in [{api: 3} for api in cli.DECISIONS]
    # Going on asks only the one that is missing.
    (there,) = {r["reader"] for r in state["results"]}
    code, state, calls = _go_on(world, state["reading_id"], "--max-cost-usd", "5", "--judges", "",
                                "--side-by-side", tuned=False)
    assert code == 0 and state["status"] == "completed" and not any(there in " ".join(argv) for argv in calls)
    assert Counter(r["reader"] for r in state["results"]) == dict.fromkeys(cli.DECISIONS, 3)


@pytest.mark.parametrize("refused, code", [(2, 0), (4, 1)])
def test_a_decisions_model_may_leave_out_as_many_images_as_a_judge(world, refused, code):
    world["script"]["refused"] = refused
    ended, state = world["go"]("--max-cost-usd", "5")
    assert ended == code
    row = next(r for r in state["results"] if (r["policy"], r["reader"]) == (final.SIMPLE, cli.DECISIONS[0]))
    assert (row["n"], row["missing"]) == (N, refused)
    assert state["stop_reason"] == (None if code == 0 else "a Decisions model left out too many images")


def test_a_judge_without_enough_answers_ends_the_reading(world):
    """Its lost answers would count as wrong."""
    world["script"]["dropped_for_good"] = 4
    code, state = world["go"]("--max-cost-usd", "5")
    assert code != 0 and state["stop_reason"] == "a judge left out too many images"
    assert "verdicts" not in state or not state["verdicts"]


def _go_on(world, stopped, *extra, **settings):
    """The rest of a stopped reading, and what was asked for it."""
    world["script"].update(canceled_at=None, dropped_for_good=0)
    before = len(world["calls"])
    code, _ = world["go"](*extra, "--reading-id", "final-9", "--go-on-from", stopped, **settings)
    path = world["root"] / "out/final-9/final.json"
    return code, json.loads(path.read_text()) if path.is_file() else None, world["calls"][before:]


def test_a_stopped_reading_goes_on_where_it_was(world):
    paid = ("--max-cost-usd", "9", "--readings", "2", "--controls")
    _, whole = world["go"](*paid)
    shutil.rmtree(world["root"] / "out")
    world["script"]["canceled_at"] = len(world["calls"]) + 6    # In the second round of the primary reader.
    _, stopped = world["go"](*paid)
    assert stopped["status"] == "stopped" and len(stopped["runs"]) == 5
    code, state, calls = _go_on(world, stopped["reading_id"], *paid)
    assert code == 0 and state["status"] == "completed" and state["went_on_from"] == stopped["reading_id"]
    # Finished parts are not asked or paid for again, and the result is the one of a reading in one go.
    taken = [run for run in state["runs"] if run.get("taken_from")]
    assert [(r["policy"], r["ids"], r["cost_usd"]) for r in taken] == [
        (r["policy"], r["ids"], 0) for r in stopped["runs"]]
    assert {r["taken_from"] for r in taken} == {stopped["reading_id"]}
    paid_for = [run for run in state["runs"] if not run.get("taken_from")]
    assert len(paid_for) == len(whole["runs"]) - 5
    # The Decisions models answered the simple question and the graph in one call each, with an entry per model.
    assert len(calls) == len(paid_for) - 2
    assert state["cost_usd_total"] == pytest.approx(sum(run["cost_usd"] for run in paid_for))
    for key in ("results", "verdicts", "comparisons", "changed_on_second_reading", "cutoff"):
        assert state[key] == whole[key]


def test_going_on_reads_again_only_the_judge_that_had_left_out_too_much(world):
    """One provider refused its requests, and the two others had read everything."""
    world["script"]["dropped_for_good"] = 4
    _, stopped = world["go"]("--max-cost-usd", "5")
    run = world["root"] / "data/runs" / stopped["runs"][0]["ids"][0] / "label_votes.jsonl"
    rows = [json.loads(line) for line in run.read_text().splitlines()]
    there = {r["image_id"] for r in rows}
    rows += [{**rows[0], "image_id": i, "model_id": m, "labeler_id": m} for m in cli.PANEL[:2]
             for i in (f"final{n:02d}" for n in range(N)) if i not in there]
    run.write_text("".join(json.dumps(r) + "\n" for r in rows))
    code, state, calls = _go_on(world, stopped["reading_id"], "--max-cost-usd", "5", "--side-by-side")
    assert code == 0 and state["status"] == "completed"
    first = [c[c.index("--models") + 1] for c in calls if c[0] == judge_pass.SCRIPT and "v0.0" in c]
    assert Counter(first) == {**dict.fromkeys(cli.PANEL[:2], 1), cli.PANEL[2]: 2}


@pytest.mark.parametrize("change", ["finished", "other policy", "other form"])
def test_going_on_needs_a_stopped_reading_of_the_same_kind(world, change):
    world["script"]["canceled_at"] = None if change == "finished" else 4
    _, old = world["go"]("--max-cost-usd", "5")
    if change == "other policy":
        world["growth"](split=False)
    form = ("--per-request", "1") if change == "other form" else ()
    code, state, calls = _go_on(world, old["reading_id"], "--max-cost-usd", "5", *form)
    assert (code, state, calls) == (2, None, [])


def test_judges_can_read_one_image_at_a_time(world):
    code, state = world["go"]("--max-cost-usd", "5", "--per-request", "1")
    assert code == 0 and state["per_request"] == 1
    assert {c[c.index("--batch-size") + 1] for c in world["calls"] if "--batch-size" in c} == {"1"}
    # Every image then counts by itself.
    assert {rows["graph against simple question"]["requests"] for rows in state["comparisons"].values()} == {N}


OPUS = "anthropic/claude-opus-5-6-low"
ASKS_OPUS = {"second_reader": {"model": OPUS, "runs": ["fit-pass", "gate-pass"]}}


def test_a_second_reader_answers_the_simple_question_once_and_before_everyone(world):
    world["growth"](tree_notes=ASKS_OPUS)
    paid = ("--max-cost-usd", "9", "--readings", "2", "--best-start", OPUS)
    code, state = world["go"](*paid)
    assert code == 0 and state["second_reader"] == OPUS
    read = [run["ids"] for run in state["runs"] if OPUS in run["readers"]]
    assert state["runs"][0]["ids"] == read[0] and len(read) == 1 and world["script"]["once"] == [OPUS]
    first, *others = world["calls"]
    assert "v0.0" in first and first[first.index("--models") + 1] == OPUS
    assert not any(OPUS in " ".join(argv[:-1]) and "--second-reader-votes" not in argv for argv in others)
    # Every judge's walk gets these answers. A Decisions model has none of its own to start from.
    walks = [argv for argv in others if argv[0].endswith("run_tree_experiment.py")]
    assert {Path(argv[argv.index("--second-reader-votes") + 1]).parent.name for argv in walks} == set(read[0])
    assert {r["reader"] for r in state["results"] if r["policy"] == "tree"} == set(cli.PANEL)
    assert {r["policy"] for r in state["results"] if r["reader"] == OPUS} == {final.SIMPLE}
    # Asking the second reader alone is the other way to get here.
    assert {arm: row["readings"] for arm, row in state["against_best_start"].items()} == {"graph": 2, "tree": 2}


def test_a_second_reader_is_none_of_the_judges(world, capsys):
    world["growth"](tree_notes={"second_reader": {"model": HAIKU, "runs": []}})
    assert world["go"]("--max-cost-usd", "5")[0] == 2 and not world["calls"]
    assert "none of the judges" in capsys.readouterr().err


@pytest.fixture
def another_tree(world):
    """A completed reading, and then a tree that asks a second reader. The graph is the same."""
    paid = ("--max-cost-usd", "9", "--readings", "2")
    _, earlier = world["go"](*paid)
    other = TREE_RUN.replace("aaaaaa", "bbbbbb")
    world["growth"](tree_run=other, tree_notes=ASKS_OPUS)
    return earlier, dict(tree_run=other), (*paid, "--answers-from", earlier["reading_id"])


def test_what_a_completed_reading_has_of_the_same_policies_is_not_read_again(world, another_tree):
    earlier, tree, paid = another_tree
    before = len(world["calls"])

    def go(*extra):
        code, _ = world["go"](*paid, "--reading-id", "final-9", *extra, **tree)
        path = world["root"] / "out/final-9/final.json"
        return code, json.loads(path.read_text()) if path.is_file() else None

    assert go("--per-request", "1") == (2, None)            # Other requests, other answers.
    code, state = go()
    assert code == 0 and state["answers_from"] == earlier["reading_id"]
    taken = {(run["policy"], reader) for run in state["runs"] if run.get("taken_from") for reader in run["readers"]}
    assert taken == {(final.SIMPLE_AGAIN, reader) for reader in cli.PANEL} | {
        (policy, reader) for policy in (final.SIMPLE, "graph") for reader in (*cli.PANEL, *cli.DECISIONS)}
    read = [argv[argv.index("--models") + 1] for argv in world["calls"][before:]]
    assert read[0] == OPUS and all(argv[0].endswith("run_tree_experiment.py") for argv in world["calls"][before + 1:])
    rows = [{(r["policy"], r["reader"]): r["right_each"] for r in one["results"]} for one in (earlier, state)]
    assert all(rows[0][key] == rows[1][key] for key in taken)


def test_going_on_takes_over_what_the_stopped_reading_had_taken_over(world, another_tree):
    earlier, tree, paid = another_tree
    world["script"]["canceled_at"] = len(world["calls"]) + 3
    world["go"](*paid, "--reading-id", "final-8", **tree)
    assert json.loads((world["root"] / "out/final-8/final.json").read_text())["status"] == "stopped"
    code, state, calls = _go_on(world, "final-8", *paid, **tree)
    assert code == 0 and state["status"] == "completed"
    # Each finished part counts once, whichever of the two readings it comes from.
    ids = [(run["policy"], *run["ids"], *run["readers"]) for run in state["runs"]]
    assert len(ids) == len(set(ids)) and not any(OPUS in argv for argv in calls)
    assert {run.get("taken_from") for run in state["runs"]} == {None, "final-8", earlier["reading_id"]}
