"""The first measured GenAI policy is the simple question, before any learned split."""
import json

import pytest

from pipeline.experiment.start_empty import ROOT
from pipeline.providers.kg_label import empty_start_prompt
from pipeline.tree.crank import flip_alpha_for
from pipeline.tree.model import DecisionTree
from scripts import run_tree_experiment as cli
from scripts import tree_examples
from tests.test_tree_cli import manifest, plan  # noqa: F401 (shared synthetic fixtures)
from tests.test_tree_forest import _script

MODEL = "decisions/gpt-6-luna"


def _args(*extra, area="Generative_AI"):
    return cli.parse_args(["--models", MODEL, "--split-plan", "unused", "--area", area, *extra])


def test_genai_root_matches_the_graph_and_direct_router_control():
    args = _args()
    tree, kind = cli.starting_tree(args)
    prompt = empty_start_prompt("<!-- GA.root.md -->\n" + ROOT)
    direct = tree_examples.question()
    assert kind == tree.meta["init"] == "simple_prompt"
    assert tree.questions() == {direct.question_id: prompt} and prompt == direct.text
    assert tree.decide({direct.question_id: "yes"}).label == "gen_ai"
    assert tree.decide({direct.question_id: "no"}).label == "not_gen_ai"
    cfg = cli.build_config(args, seed=42, models=[MODEL], live=False)
    assert cfg.gate_objective == "recall_fpr" and not cfg.binary_stump_bootstrap
    assert not cfg.allow_label_questions
    assert flip_alpha_for(tree, cfg) == cfg.gate_flip_alpha < 1


@pytest.mark.parametrize("mode", ["tree", "boost"])
@pytest.mark.parametrize("model", [MODEL, "decisions/gemini-decision-2"])
def test_cycle_zero_and_estimate_count_the_same_calls(tmp_path, manifest, plan, capsys, model, mode):
    argv = ["--area", "Generative_AI", "--models", model, "--split-plan", str(plan),
            "--manifest", str(manifest), "--k-max", "0", "--experiment-id", "direct",
            "--out-root", str(tmp_path), "--mode", mode]
    assert cli.main([*argv, "--estimate"]) == 0
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["start_questions"] == 1
    assert cli.main(argv) == 0
    run = tmp_path / "direct"
    state = json.loads((run / "experiment.json").read_text())
    assert state["notes"]["tree_start"] == estimate["tree_start"] == "simple_prompt"
    assert state["current_tree"] == state["base_tree"]
    assert state["n_accepted"] == 0 and state["benchmark"] is None and state["dry_run"]
    assert state["ledger_total"]["gate"]["calls"] == estimate["worst_case_router_calls"]["gate_baseline"] == 20
    assert DecisionTree.load(run / "trees/t0.json").questions() == cli.starting_tree(_args())[0].questions()


def test_explicit_starts_are_distinct_and_mnist_is_not_a_binary_prompt(tmp_path):
    for flags, label in ((["--stump-label", "not_gen_ai"], "not_gen_ai"),
                         (["--binary-stump-bootstrap"], "gen_ai")):
        tree, kind = cli.starting_tree(_args(*flags))
        assert kind == "stump" and tree.decide({}).label == label
    path = tmp_path / "seed.json"
    tree.save(path)
    replay, kind = cli.starting_tree(_args("--init-tree", str(path)))
    assert kind == "supplied_tree" and replay.fingerprint() == tree.fingerprint()
    simulated = _args("--mode", "boost", "--simulate-accuracy", "1.0")
    assert cli.starting_tree(simulated) == (None, "empty_boost")
    digits = _args("--stump-label", "3", area="MNIST_Digits")
    assert cli.starting_tree(digits)[0].decide({}).label == "3"


@pytest.mark.parametrize("mode", ["tree", "boost"])
def test_live_policy_selection_requires_the_exact_control_before_dispatch(tmp_path, mode):
    # Only construct the seed. Never create a router or enter the runner.
    flags = ["--live", "--allow-spend", "--mode", mode]
    if mode == "boost":
        with pytest.raises(ValueError, match="binary"):
            cli.starting_tree(_args(*flags, area="MNIST_Digits"))
    else:
        digits, kind = cli.starting_tree(_args(*flags, area="MNIST_Digits"))
        assert kind == "simple_prompt" and digits.n_questions == 1 and digits.n_leaves == 10
        with pytest.raises(ValueError, match="offline only"):
            cli.starting_tree(_args(*flags, "--stump-label", "3", area="MNIST_Digits"))
    for override in (["--binary-stump-bootstrap"], ["--stump-label", "gen_ai"]):
        with pytest.raises(ValueError, match="offline only"):
            cli.starting_tree(_args(*flags, *override))
    tree, kind = cli.starting_tree(_args(*flags))
    assert kind == "simple_prompt"
    tree.meta["extras"] = "must not transfer"
    path = tree.save(tmp_path / "input.json")
    supplied = _args(*flags, "--init-tree", str(path))
    clean, kind = cli.starting_tree(supplied)
    assert kind == "simple_prompt" and clean.meta == {"init": "simple_prompt"}
    # The right question with reversed leaves would silently invert every vote.
    tree.node("r.y").label, tree.node("r.n").label = "not_gen_ai", "gen_ai"
    tree.save(path)
    with pytest.raises(ValueError, match="complete GenAI"):
        cli.starting_tree(supplied)


def test_forest_counts_the_root_and_never_resumes_from_a_different_start(
        tmp_path, manifest, plan, capsys, monkeypatch):
    forest = _script()
    argv = ["--trees", "2", "--forest-root", str(tmp_path), "--forest-id", "study",
            "--area", "Generative_AI", "--models", MODEL, "--split-plan", str(plan),
            "--manifest", str(manifest), "--k-max", "0"]
    monkeypatch.setattr(forest, "_setup", lambda *_: pytest.fail("unexpected image or label read"))
    assert forest.main([*argv, "--estimate"]) == 0
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["per_tree"]["tree_start"] == "simple_prompt"
    assert estimate["readout"]["questions_assumed"] == 2
    older = tmp_path / "study/trees/study-t1"
    older.mkdir(parents=True)
    tree, _ = cli.starting_tree(_args("--stump-label", "gen_ai"))
    (older / "experiment.json").write_text(json.dumps({"base_tree": {"fingerprint": tree.fingerprint()}}))
    assert forest.main(argv) == 2
    assert "different policy" in capsys.readouterr().err
    assert not (tmp_path / "study/forest.json").exists()


def _seal(plan, manifest):
    data = json.loads(plan.read_text())
    data["development_only"] = True
    plan.write_text(json.dumps(data))
    # A normal scorer would fail while converting these labels. A growth
    # run should only need the locked rows' split and image identities.
    rows = [json.loads(x) for x in manifest.read_text().splitlines()]
    for row in rows:
        if row["split"] != "dev_golden":
            row["label"] = "sealed"
            del row["label_int"]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return data


@pytest.mark.parametrize("mode", ["tree", "boost"])
def test_live_tree_requires_a_frozen_development_plan(tmp_path, manifest, plan, capsys, mode):
    argv = ["--area", "Generative_AI", "--models", MODEL, "--split-plan", str(plan),
            "--manifest", str(manifest), "--k-max", "0", "--mode", mode, "--estimate",
            "--live", "--allow-spend", "--max-cost-usd", "1"]
    assert cli.main(argv) == 2
    assert "frozen development-only" in capsys.readouterr().err
    data = _seal(plan, manifest)
    assert cli.main(argv) == 0
    assert cli.main([*argv, "--validation-final"]) == 2
    assert "cannot request a benchmark" in capsys.readouterr().err
    assert cli.main([*argv, "--validation-final", "--document-final"]) == 2
    del data["fingerprint"]
    plan.write_text(json.dumps(data))
    assert cli.main(argv) == 2
    assert "frozen development-only" in capsys.readouterr().err


def test_tree_rejects_protected_image_outside_sample_under_a_new_id(manifest, plan):
    data = _seal(plan, manifest)
    rows = [json.loads(x) for x in manifest.read_text().splitlines()]
    fit = next(row for row in rows if row["sample_id"] in data["fit_ids"])
    alias = {**fit, "split": "holdout", "sample_id": "sealed", "sha256": "different"}
    with manifest.open("a") as source:
        source.write(json.dumps(alias) + "\n")
    args = _args()
    args.split_plan = plan
    with pytest.raises(ValueError, match="protected roles"):
        cli.tree_plan(args, manifest, live=True)


def test_forest_can_never_read_or_score_protected_images_in_development(
        tmp_path, manifest, plan, capsys, monkeypatch):
    forest = _script()
    argv = ["--trees", "2", "--forest-root", str(tmp_path), "--forest-id", "study",
            "--area", "Generative_AI", "--models", MODEL, "--split-plan", str(plan),
            "--manifest", str(manifest), "--k-max", "0", "--no-llm-merge"]
    with monkeypatch.context() as m:
        m.setattr(forest, "grow", lambda *_a, **_kw: pytest.fail("entered paid growth"))
        for flags in ([], ["--readout-only"]):
            assert forest.main([*argv, "--live", "--allow-spend", "--max-cost-usd", "1", *flags]) == 2
            assert "frozen development-only" in capsys.readouterr().err
    data = _seal(plan, manifest)
    assert forest.main([*argv, "--estimate"]) == 0
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["development_only"]
    assert estimate["readout"]["images"] == estimate["readout"]["router_calls_worst_case"] == 50
    permitted = set(data["fit_ids"] + data["gate_ids"])
    _, rest = forest.parse_args(argv)
    setup = forest._setup(forest._tree_args(rest), live=True)
    assert set(setup["truth"]) == set(setup["images"]) == permitted
    directory = tmp_path / "study"
    for flags in ([], ["--readout-only", "--readout-seed", "all"], ["--analyse-only"]):
        assert forest.main([*argv, *flags]) == 0
        record = json.loads((directory / "forest.json").read_text())
        assert record["development_only"] and record["split_plan_fingerprint"] == data["fingerprint"]
        assert set(record["coverage"]) == {"training", "validation"}
        assert record["convergence"]["mean_decision_agreement"] is None
        assert record["merges"]["split_halves"]["convergence"]["mean_path_agreement"] is None
        for tree in [*record["trees"].values(), record["merges"]["fit"]]:
            assert set(tree["scores"]) == {"training", "validation"}
        answers = (directory / "answers.jsonl").read_text().splitlines()
        assert {json.loads(line)["image_id"] for line in answers} == permitted
    # The ID fingerprint does not include the development flag.
    del data["development_only"]
    plan.write_text(json.dumps(data))
    for flags in ([], ["--readout-only"], ["--analyse-only"]):
        assert forest.main([*argv, *flags]) == 2
        assert "frozen plan changed" in capsys.readouterr().err
