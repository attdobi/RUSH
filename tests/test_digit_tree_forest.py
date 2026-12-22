"""MNIST forests must keep the direct choice separate from learned rules."""
import json

import pytest

from pipeline.tree import forest
from pipeline.tree.answers import Answer, ImageRef
from scripts import build_split_plan
from tests.test_tree_cli import manifest  # noqa: F401 (shared synthetic fixture)
from tests.test_tree_forest import _script
from tests.test_tree_plain_start import _seal


MODELS = ["decisions/gpt-6-luna", "decisions/gemini-decision-2"]


def test_digit_forest_estimate_growth_and_reanalysis(tmp_path, manifest, capsys, monkeypatch):
    driver = _script()
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for i, row in enumerate(rows):
        row.update(label=str(i % 10), label_int=i % 10)
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    plan = tmp_path / "digits.json"
    assert build_split_plan.main([
        "--area", "MNIST_Digits", "--seed", "42", "--fit-n", "30", "--gate-n", "20",
        "--validation-n", "20", "--manifest", str(manifest), "--out", str(plan),
        "--near-duplicates", "off"]) == 0
    _seal(plan, manifest)
    argv = ["--trees", "2", "--forest-root", str(tmp_path), "--forest-id", "digits",
            "--area", "MNIST_Digits", "--models", ",".join(MODELS), "--split-plan", str(plan),
            "--manifest", str(manifest), "--k-max", "0"]
    monkeypatch.setattr(driver, "_llm_merge", lambda *a, **k: pytest.fail("binary merger called"))
    capsys.readouterr()
    assert driver.main([*argv, "--estimate"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["readout"]["router_calls_worst_case"] == 100
    assert summary["per_tree"]["start_leaves"] == 10
    assert summary["merge_call_usd_allowance"] == 0
    assert driver.main([*argv, "--estimate", "--k-max", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["readout"]["router_calls_worst_case"] == 200
    out = tmp_path / "digits"
    for flags in ([], ["--readout-only"], ["--analyse-only"]):
        assert driver.main([*argv, *flags]) == 0
        record = json.loads((out / "forest.json").read_text())
        assert record["status"] == "completed"
        assert record["merge_model"] is None and record["merges"]["llm"]["calls"] == 0
        assert record["merges"]["fit"]["tree"]["n_leaves"] == 10
        assert record["merges"]["fit"]["scores"] == record["baseline"]["scores"]
        assert set(record["coverage"]) == {"training", "validation"}
        assert all(c["n"] == c["complete"] for c in record["coverage"].values())
        assert record["convergence"]["n_rules"] == record["convergence"]["n_questions"] == 0
        assert record["convergence"]["same_root_share"] is None
        assert record["trees_without_splits"] == ["t1", "t2"]
        assert not record["questions"]
        assert len((out / "answers.jsonl").read_text().splitlines()) == 100
    assert record["reanalysis"]["calls"] == 0


def test_digit_root_is_asked_alone_and_reused_for_fit_and_each_half(tmp_path, monkeypatch):
    driver = _script()
    tree = driver.rte.simple_mnist_tree()
    root = tree.node("r")
    refined = tree.split_leaf("r.0", question="Does the stroke form two loops?",
                              yes_label="8", no_label="0")
    trees = {"first": refined, "second": tree}
    ids = [str(i) for i in range(40)]
    truth = {i: "8" if int(i) % 2 else "0" for i in ids}
    setup = dict(area=tree.area, task=driver.MNIST_MULTICLASS, models=MODELS, truth=truth,
                 images={i: ImageRef(i) for i in ids},
                 plan=dict(fit_ids=ids[:30], gate_ids=ids[30:], development_only=True))
    args, rest = driver.parse_args(["--area", tree.area, "--models", ",".join(MODELS),
                                    "--split-plan", "unused"])
    targs = driver._tree_args(rest)
    fake = driver.FakeRouter
    monkeypatch.setattr(driver, "FakeRouter", lambda m, **kw: fake(
        m, strategy=lambda model, image, q: "0" if q.options else truth[image.image_id] == "8"))
    store, summary = driver.readout(setup, trees, [], tmp_path, live=False, targs=targs, budget=None)
    assert summary["calls"] == 2 * len(ids) * len(MODELS)
    assert all(row.n_questions_in_call == 1 for row in store.rows())

    def analyse():
        return driver.analyse(setup, trees, store, tmp_path, args=args, targs=targs,
                              live=False, budget=None)

    result = analyse()
    assert result["convergence"]["n_questions"] == 1
    assert result["convergence"]["recurring_question_share"] == 0
    assert result["merges"]["fit"]["splits"][0]["leaf_id"] == "r.0"
    halves = result["merges"]["split_halves"]["scores"]
    assert halves["half1"]["validation"]["accuracy"] == 1
    assert halves["half2"] == result["baseline"]["scores"]
    store.put(Answer("30", "30", root.question_id, MODELS[0], "no", source="dryrun"))
    assert analyse()["coverage"]["validation"]["complete"] == 9
    _, retried = driver.readout(setup, trees, [], tmp_path, live=False, targs=targs, budget=None)
    assert retried["calls"] == 1
    with pytest.raises(ValueError, match="same direct"):
        forest.digit_seed({"a": tree, "b": tree.stump(area=tree.area, classes=tree.classes, label="0")})
