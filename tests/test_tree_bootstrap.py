"""Development-only binary tree growth, using synthetic routers and labels."""
import json
from dataclasses import replace

import pytest

from pipeline import experiment as exp
from pipeline.experiment.split_plan import SCHEMA
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS
from pipeline.tree import crank as tc
from pipeline.tree.answers import FakeRouter, ImageRef
from pipeline.tree.model import DecisionTree
from scripts import run_tree_experiment as cli

POS, NEG = GENAI_BINARY.classes
FIRST = "Are the shadows inconsistent?"
SECOND = "Is a reflection duplicated?"
CFG = tc.TreeConfig(area="Generative_AI", seed=42, models=["fake"], k_max=2,
                    batch_n=40, candidates=1, binary_stump_bootstrap=True,
                    drafter_feedback="on", examples_mode="contrast", concurrency=1)


def _fixture(tmp_path, *, cfg=CFG, label=POS, unknown=False, unstable=False, root_examples=None):
    # One in four positives is missed by the first split. A second split
    # separates the remaining errors. The benchmark has no labels or images.
    fit = [f"fit{i}" for i in range(40)]
    gate = [f"gate{i}" for i in range(40)]
    plan = dict(schema=SCHEMA, area=cfg.area, seed=cfg.seed, fit_ids=fit, gate_ids=gate,
                validation_ids=["locked"], validation_split="holdout")
    truth = {item: POS if i % 2 == 0 else NEG for i, item in enumerate(fit + gate)}
    missed = {item for i, item in enumerate(fit + gate) if i % 8 == 0}
    questions = iter([FIRST, SECOND])
    calls = []

    def drafter(messages, **kwargs):
        calls.append(messages)
        return json.dumps({"candidates": [{"question": next(questions), "rationale": "Cue"}]})

    reads = {}

    def route(model, image, question):
        item = image.image_id
        if unknown and item == "gate1":
            return "unknown"
        if question.text == FIRST:
            reads[item] = reads.get(item, 0) + 1
            if unstable and item == "gate0" and reads[item] > 1:
                return True
            return truth[item] == POS and item not in missed
        return truth[item] == POS

    stump = DecisionTree.stump(area=cfg.area, classes=GENAI_BINARY.classes, label=label)
    crank = tc.TreeCrank(
        config=cfg, plan=plan, truth=truth, images={i: ImageRef(i) for i in truth},
        task=GENAI_BINARY, routers=[FakeRouter("fake", strategy=route)], init_tree=stump,
        drafter_chat=drafter, out_dir=tmp_path, log=lambda _: None, root_examples=root_examples,
    )
    return crank, calls


def test_bootstrap_and_first_rule_anchor(tmp_path):
    crank, calls = _fixture(tmp_path)
    result = crank.run()
    assert result["status"] == "completed" and result["n_accepted"] == 2
    assert result["benchmark"] is None and "locked" not in crank.truth
    first, second = (c["splits"][0]["gate"] for c in result["cycles"][1:])
    assert first["rule"]["phase"] == "binary_stump_bootstrap"
    assert first["rule"]["reference_version"] == "t0"
    assert first["rule"]["rate_limits_applied"] is False
    assert first["rule"]["net_gain"] == 15
    assert first["flip_check"] == "on"
    assert first["rule"]["flip_p"] == exp.sign_test_p(20, 5)
    assert first["recall_after"] == .75
    assert second["rule"]["phase"] == "growth"
    assert second["rule"]["reference_version"] == "t1"
    assert second["rule"]["anchor"]["recall_start"] == .75
    assert second["rule"]["recall_slack"] == .05  # single-image floor
    assert second["rule"]["flip_checked"] is True
    assert result["bootstrap_reference"]["version"] == "t1"
    assert "first split" in json.loads(calls[0][1]["content"])["gate_context"]["rule"]
    assert "first accepted split" in calls[1][0]["content"]
    assert all("locked" not in json.dumps(messages) for messages in calls)


def test_use_rechecked_anchor_instead_of_first_reading(tmp_path):
    crank, _ = _fixture(tmp_path, unstable=True)
    result = crank.run()
    assert result["bootstrap_reference"]["recall"] == .8
    second = result["cycles"][2]["splits"][0]["gate"]["rule"]
    assert second["anchor"]["recall_start"] == .8


def test_negative_stump_also_eligible(tmp_path):
    crank, _ = _fixture(tmp_path, label=NEG)
    assert crank.run()["n_accepted"] == 2


def test_legacy_stump_rate_gate_unchanged(tmp_path):
    crank, _ = _fixture(tmp_path, cfg=replace(CFG, binary_stump_bootstrap=False, k_max=1))
    result = crank.run()
    assert result["n_accepted"] == 0 and "bootstrap_reference" not in result
    rule = result["cycles"][1]["splits"][0]["gate"]["rule"]
    assert not rule["recall_ok"] and not rule["flip_checked"]


def test_unanswered_validation_item_prevents_bootstrap(tmp_path):
    crank, _ = _fixture(tmp_path, cfg=replace(CFG, k_max=1), unknown=True)
    result = crank.run()
    assert result["n_accepted"] == 0 and "bootstrap_reference" not in result
    rule = result["cycles"][1]["splits"][0]["gate"]["rule"]
    assert not rule["complete"] and rule["net_gain"] > 0


@pytest.mark.parametrize("changes", [
    {"models": ["a", "b"]}, {"gate_mode": "off"}, {"gate_basis": "common"},
    {"gate_flip_alpha": 1}, {"gate_objective": "macro_f1"},
])
def test_bootstrap_requires_strict_settings(changes):
    with pytest.raises(ValueError, match="binary stump bootstrap"):
        replace(CFG, **changes).validate()


def test_bootstrap_requires_stump_and_binary_task():
    with pytest.raises(ValueError, match="one-leaf binary"):
        CFG.validate_start(MNIST_MULTICLASS, None)
    tree = DecisionTree.stump(area=CFG.area, classes=GENAI_BINARY.classes, label=POS)
    split = tree.split_leaf("r", question=FIRST, yes_label=POS, no_label=NEG)
    with pytest.raises(ValueError, match="one-leaf binary"):
        CFG.validate_start(GENAI_BINARY, split)


def test_no_constant_predictions_or_gain_within_chance():
    truth = {str(i): POS if i < 2 else NEG for i in range(10)}
    before = [{"image_id": i, "label": POS, "model_id": "fake"} for i in truth]
    for answers in ([NEG] * 10, [POS] * 7 + [NEG] * 3, [POS] * 10):
        after = [dict(row, label=label) for row, label in zip(before, answers)]
        comparison = exp.gate_comparison(before, after, truth, task=GENAI_BINARY, basis="all")
        result = tc._bootstrap_rule(comparison, dict(zip(truth, answers)), truth, CFG)
        assert not result["pass"]


def test_cli_flag_opt_in():
    argv = ["--area", CFG.area, "--models", "fake", "--split-plan", "synthetic"]
    for extra in ([], ["--binary-stump-bootstrap"]):
        cfg = cli.build_config(cli.parse_args(argv + extra), seed=42, models=["fake"], live=False)
        assert cfg.binary_stump_bootstrap == bool(extra)


ROOT_CFG = replace(CFG, k_max=1, examples_mode="random")
SELECTION = ["fit11", "fit4", "fit3", "fit0"]


def test_root_selection_replaces_only_the_examples_in_order(tmp_path):
    requested = list(SELECTION)
    controlled, calls = _fixture(tmp_path / "controlled", cfg=ROOT_CFG, root_examples=requested)
    random, control_calls = _fixture(tmp_path / "random", cfg=ROOT_CFG)
    requested.reverse()  # Preserve the order validated at construction.
    result = controlled.run()
    assert result["status"] == random.run()["status"] == "completed"
    assert result["cycles"][1]["splits"][0]["example_ids"] == SELECTION
    assert calls[0][0] == control_calls[0][0]
    a, b = (json.loads(msg[0][1]["content"]) for msg in (calls, control_calls))
    examples = a.pop("examples")
    assert examples == [{"image_id": i, "truth": controlled.truth[i]} for i in SELECTION]
    assert b.pop("examples") != examples
    assert a == b
    assert "fit11" not in json.dumps([result["config"], result["notes"], result["summary"]])
    subset = tc.growth.make_samples(["fit1", "fit2"], CFG.models, controlled.truth)
    for k, leaf in [(1, "r.y"), (2, "r")]:
        assert controlled._examples(subset, k=k, leaf_id=leaf) == random._examples(
            subset, k=k, leaf_id=leaf)
    with pytest.raises(ValueError, match="entire training"):
        controlled._examples(subset, k=1, leaf_id="r")


@pytest.mark.parametrize("ids", [SELECTION[:2], [f"fit{i}" for i in range(20)]])
def test_root_selection_image_packet_order(tmp_path, ids):
    crank, calls = _fixture(tmp_path, cfg=ROOT_CFG, root_examples=ids)
    loaded = []

    def load(i):
        loaded.append(i)
        return {"b64": "c3ludGhldGlj", "mime_type": "image/jpeg"}

    crank.image_loader = load
    assert crank.run()["status"] == "completed"
    assert loaded == ids
    packet = calls[0][1]["content"]
    assert [e["image_id"] for e in json.loads(packet[0]["text"])["examples"]] == ids
    assert len([part for part in packet if part["type"] == "image_url"]) == len(ids)


@pytest.mark.parametrize("ids", [
    [], ["fit1"], ["fit0", "fit0"], ["fit0", "fit2"], ["fit0", "fit2", "fit3"],
    ["fit0", "gate1"], ["fit0", "locked"], ["fit0", "missing"], ["fit1", ""],
    ["fit1", 2], ["fit1", []], {"fit1": 1}, "fit1", [f"fit{i}" for i in range(22)],
])
def test_invalid_root_packet_fails_before_growth(tmp_path, ids):
    with pytest.raises(ValueError, match="root-examples"):
        _fixture(tmp_path, cfg=ROOT_CFG, root_examples=ids)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("changes", [
    {"k_max": 2}, {"k_max": 0}, {"binary_stump_bootstrap": False}, {"batch_n": 39},
    {"batch_n": 41}, {"examples_mode": "contrast"},
])
def test_root_packet_restricted_to_one_full_batch(tmp_path, changes):
    with pytest.raises(ValueError, match="root-examples"):
        _fixture(tmp_path, cfg=replace(ROOT_CFG, **changes), root_examples=SELECTION)


def test_root_cli_estimate_is_private_and_checks_fit_only(tmp_path, monkeypatch, capsys):
    crank, _ = _fixture(tmp_path, cfg=ROOT_CFG)
    monkeypatch.setattr(cli, "load_records", lambda _: [])
    monkeypatch.setattr(cli, "load_split_plan", lambda *args, **kwargs: crank.plan)

    def truth(_, *, task, restrict_ids):
        assert set(restrict_ids) == set(crank.fit_pool)
        return {i: crank.truth[i] for i in restrict_ids}

    monkeypatch.setattr(exp, "load_truth_labels", truth)
    packet = tmp_path / "private-sample.json"
    argv = ["--area", CFG.area, "--models", "decisions/gpt-6-luna", "--split-plan", "fake",
            "--manifest", "fake", "--k-max", "1", "--binary-stump-bootstrap", "--estimate",
            "--batch-n", "40", "--root-examples", str(packet), "--examples-mode", "random"]
    for text in ("", "null", "{}", "not json", '["gate1","fit4"]'):
        packet.write_text(text)
        assert cli.main(argv) == 2
        err = capsys.readouterr().err
        assert "--root-examples" in err and "gate1" not in err and packet.name not in err
    packet.write_text(json.dumps(SELECTION))
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "fit11" not in out and packet.name not in out
    assert json.loads(out)["assumptions"]["drafter_images_per_call"] == len(SELECTION)
