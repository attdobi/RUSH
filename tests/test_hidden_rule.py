"""Digits flagged by a rule no judge is told. No paid calls."""
import json
import shutil
from collections import Counter
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from pipeline.draft_validation import sync_declared_edges, validate_candidate
from pipeline.experiment import start_flag
from pipeline.experiment.split_plan import load_split_plan
from pipeline.manifest import load_policy_markdown, load_records
from pipeline.providers import kg_label
from pipeline.providers.decisions import zero_shot_question
from pipeline.providers.ontology import get_ontology
from pipeline.scoring.tasks import FLAG_BINARY, task_for_area
from pipeline.tree.drafter import drafter_system_prompt, label_leak_reason
from scripts import build_hidden_rule as build
from scripts import run_experiment as graph_cli
from scripts import run_tree_experiment as tree_cli

REPO = Path(__file__).resolve().parents[1]
SEED = REPO / "policy-graph/Flagged_Digits/v0.0"
AREA = start_flag.AREA


def reply(**changes):
    return json.dumps({"summary": "Three digits are flagged.", "title": "Flagged digits",
                       "rule": "Flag the digits 3, 5 and 8 unless the strokes are thick.",
                       "polarity": "positive", **changes})


def test_every_reader_gets_the_same_question():
    assert (SEED / "FD.root.md").read_text() == start_flag.ROOT
    system, question = kg_label.brief_prompt(load_policy_markdown(SEED), area=AREA)
    assert question == start_flag.QUESTION and "Use flag for yes and no_flag for no." in system
    assert zero_shot_question(FLAG_BINARY.classes, "flag").instructions == question
    assert tree_cli.simple_binary_tree(AREA).structure()["nodes"]["r"]["q"] == question
    assert task_for_area(AREA) is FLAG_BINARY and get_ontology(AREA).l1_classes == FLAG_BINARY.classes


def test_a_rule_that_names_digits_joins_the_graph(tmp_path):
    files, removed, _ = start_flag.parse(reply(), base_dir=SEED)
    assert list(files) == ["FD.learned.rule_001.md"]
    assert validate_candidate(base_dir=SEED, files=files, removed=removed) == []
    grown = shutil.copytree(SEED, tmp_path / "grown")
    for name, text in files.items():
        (grown / name).write_text(text)
    sync_declared_edges(base_dir=SEED, out_dir=grown, files=files)
    policy = load_policy_markdown(grown)
    assert kg_label.brief_prompt(policy, area=AREA)[1] == (
        start_flag.QUESTION + "\n\nRules\n- " + json.loads(reply())["rule"])
    assert list(start_flag.parse(reply(), base_dir=grown)[0]) == ["FD.learned.rule_002.md"]
    with pytest.raises(ValueError):
        start_flag.parse(reply(rule="Flag hr1_training_001."), base_dir=SEED, reserved=["hr1_training_001"])
    with pytest.raises(ValueError):
        kg_label.check_start(load_policy_markdown(REPO / "policy-graph/Generative_AI/v0.0"), AREA)


def test_both_drafters_get_the_same_task_and_may_name_digits():
    assert start_flag.TASK in start_flag.SYSTEM
    assert start_flag.TASK in drafter_system_prompt(area=AREA, max_candidates=1)
    ask = dict(area=AREA, classes=FLAG_BINARY.classes)
    assert label_leak_reason("Is the digit a 3, a 5 or an 8 drawn with thin strokes?", **ask) is None
    assert label_leak_reason("Would this digit be flagged?", **ask)


def test_schemas_keep_the_labels_of_each_area_apart():
    schema = json.loads((REPO / "schemas/llm-output.schema.json").read_text())
    row = {"label": "flag", "confidence": .5, "justification": "a flat top", "area": AREA,
           "prompt_version": "kg-brief-v1"}
    jsonschema.validate(row, schema)
    for wrong in ({"label": "gen_ai"}, {"label": "3"}, {"area": "MNIST_Digits"}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**row, **wrong}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({k: v for k, v in row.items() if k != "area"}, schema)


@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    """Synthetic digits: a bar of varying width, so stroke thickness is known."""
    root = tmp_path_factory.mktemp("sets")
    labels = np.repeat(np.arange(10), 2500)
    images = np.random.default_rng(0).integers(0, 100, (len(labels), 28, 28), dtype=np.uint8)
    widths = np.arange(len(labels)) % 10 + 1
    for image, width in zip(images, widths):
        image[4:24, 4:4 + width] = 255
    used = set(range(0, len(labels), 7))
    chosen = build.draw(images, labels, used)
    for rule in build.RULES:
        build.freeze(rule, chosen, images, root=root, images_dir=root / "images" / rule,
                     out_dir=root / "plans")
    return root, chosen, used, widths


def test_sets_are_balanced_fresh_and_never_shared(sets):
    root, chosen, used, widths = sets
    indexes = [c["index"] for c in chosen]
    assert len(indexes) == len(set(indexes)) == 2 * sum(build.SETS.values())
    assert not used & set(indexes)
    for item in chosen:
        special = item["digit"] in (3, 5, 8)
        thick = item["strokes"] == build.THICK
        assert (item["label"] == "flag") == (special and not thick)
        assert item["strokes"] is None or (widths[item["index"]] >= 9 if thick else widths[item["index"]] <= 2)
    for rule in build.RULES:
        records = load_records(root / f"plans/Flags-{rule}-500.manifest.jsonl")
        truth = {r.sample_id: r.sme_label for r in records}
        plans = [load_split_plan(root / f"plans/Flags-{rule}-500.{use}.json", records)
                 for use in ("validation", "final")]
        assert plans[0]["fit_ids"] == plans[1]["fit_ids"]
        assert not set(plans[0]["gate_ids"]) & set(plans[1]["gate_ids"])
        for ids, half in ((plans[0]["fit_ids"], 200), *((p["gate_ids"], 250) for p in plans)):
            assert Counter(truth[i] for i in ids) == {"flag": half, "no_flag": half}
        assert not any(word in i for i in truth for word in ("simple", "exception", "flag"))


def test_neither_the_digit_nor_the_strokes_give_the_second_rule_away(sets):
    rows = [c for c in sets[1] if c["rule"] == "exception" and c["use"] == "validation"]
    others = [c for c in rows if c["label"] == "no_flag"]
    assert sum(c["digit"] in (3, 5, 8) for c in others) / len(others) == .4
    assert .25 < sum(c["strokes"] == build.THIN for c in others) / len(others) < .35


def test_the_graph_run_keeps_a_rule_that_explains_the_flags(sets, tmp_path, monkeypatch):
    """A judge that says no to everything until the graph names the digits."""
    root, *_ = sets
    plan = root / "plans/Flags-simple-500.validation.json"
    manifest = root / "plans/Flags-simple-500.manifest.jsonl"
    truth = {r.sample_id: r.sme_label for r in load_records(manifest)}
    graphs = tmp_path / "policy-graph" / AREA
    shutil.copytree(SEED, graphs / "v0.0")
    names = []

    def read(*, sample_ids, label, models, **kwargs):
        names.append(label)
        folder = tmp_path / "data/runs" / f"pass{len(names)}"
        (folder / "scoring").mkdir(parents=True)
        knows = "screen" in label or "candidate" in label
        records = [dict(image_id=i, sme_truth=truth[i], votes=[
            dict(image_id=i, model_id=m, label=truth[i] if knows else "no_flag") for m in models])
            for i in sample_ids]
        (folder / "label_votes.jsonl").write_text("".join(
            json.dumps(v) + "\n" for r in records for v in r["votes"]))
        (folder / "scoring/misalignment.json").write_text(json.dumps({"records": [
            r for r in records if any(v["label"] != r["sme_truth"] for v in r["votes"])]}))
        return dict(run_id=folder.name, errored_calls=0)

    monkeypatch.setattr(graph_cli, "ROOT", tmp_path)
    monkeypatch.setattr(graph_cli, "_run_child", read)
    monkeypatch.setattr(graph_cli.signal, "signal", lambda *args: None)
    monkeypatch.setattr(graph_cli, "_run_cost", lambda _: 0.0)
    code = graph_cli.main(["--area", AREA, "--models", "openai/gpt-6-luna-low", "--k-max", "1",
                           "--manifest", str(manifest), "--split-plan", str(plan), "--seed", "42",
                           "--policy-version", "v0.0", "--screen-scope", "seen"])
    state = json.loads(next((tmp_path / "data/experiments").glob("*/experiment.json")).read_text())
    assert code == 0 and state["cycles"][1]["status"] == "accepted", names
    assert state["cycles"][0]["validation_panel"]["recall"] == 0


def test_the_tree_run_accepts_the_area(sets, tmp_path):
    root, *_ = sets
    code = tree_cli.main(["--area", AREA, "--models", "openai/gpt-6-luna-low", "--k-max", "1",
                          "--manifest", str(root / "plans/Flags-exception-500.manifest.jsonl"), "--batch-n", "40",
                          "--split-plan", str(root / "plans/Flags-exception-500.validation.json"),
                          "--drafter-feedback", "on", "--out-root", str(tmp_path)])
    state = json.loads(next(tmp_path.glob("*/experiment.json")).read_text())
    assert code == 0 and state["area"] == AREA and state["cycles"][0]["status"] == "baseline"


def test_images_must_be_named(sets):
    ask = ["--area", AREA, "--models", "openai/gpt-6-luna-low"]
    assert graph_cli.main([*ask, "--policy-version", "v0.0"]) == 2
    assert tree_cli.main([*ask, "--split-plan", str(sets[0] / "plans/Flags-simple-500.validation.json")]) == 2
