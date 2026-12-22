"""Focused batches must use only the frozen training pool and current vote status."""
from hashlib import sha256
import json

import pytest

from pipeline import experiment as exp
from pipeline.experiment import split_plan
from pipeline.experiment.focused_training import SCHEMA, load_schedule
from scripts import run_experiment as driver


@pytest.fixture
def plan():
    return dict(area="Generative_AI", development_only=True, fingerprint="frozen", seed=42,
                fit_ids=list("abcdefgh"), gate_ids=["gate"], validation_ids=["sealed"])


@pytest.fixture
def schedule():
    return dict(schema=SCHEMA, split="frozen", batches=[
        dict(train_ids=list("hace"), targets=["h", "c"], controls=["e"]),
        dict(train_ids=list("bgfd"), targets=["b"], controls=["g", "d"]),
    ])


def read_schedule(tmp_path, plan, schedule):
    path = tmp_path / "groups.json"
    path.write_text(json.dumps(schedule))
    return load_schedule(path, plan, steps=2, batch_n=4)


def test_private_schedule_is_a_permutation_with_order_and_provenance(tmp_path, plan, schedule):
    batches, digest = read_schedule(tmp_path, plan, schedule)
    assert batches == schedule["batches"]
    assert sorted(i for batch in batches for i in batch["train_ids"]) == plan["fit_ids"]
    assert digest == sha256((tmp_path / "groups.json").read_bytes()).hexdigest()
    schedule["batches"][1]["controls"].reverse()
    assert read_schedule(tmp_path, plan, schedule)[1] != digest


@pytest.mark.parametrize("change", [
    {"development_only": False}, {"area": "MNIST_Digits"}, {"fingerprint": "other"},
    {"fingerprint": ""}, {"gate_ids": ["h"]}, {"validation_ids": ["a"]},
    {"fit_ids": list("abcdefghx")},
])
def test_plan_identity_and_separation(tmp_path, plan, schedule, change):
    with pytest.raises(ValueError):
        read_schedule(tmp_path, {**plan, **change}, schedule)


@pytest.mark.parametrize("change", [
    {"schema": "unknown"}, {"split": "different"}, {"instructions": "override"},
    {"batches": []}, {"batches": "ab"}, {"batches": [None, None]},
])
def test_no_other_payloads_or_missing_batches(tmp_path, plan, schedule, change):
    with pytest.raises(ValueError):
        read_schedule(tmp_path, plan, {**schedule, **change})


@pytest.mark.parametrize("change", [
    {"labels": ["x"]}, {"prompt": "untrusted"}, {"targets": []}, {"controls": "e"},
    {"targets": ["h", "h"]}, {"controls": ["e", "e"]}, {"targets": [1]},
    {"train_ids": list("hhce")}, {"train_ids": list("hce")}, {"train_ids": list("hbce")},
    {"train_ids": ["h", "gate", "c", "e"]}, {"train_ids": ["h", "sealed", "c", "e"]},
    {"targets": ["e"]}, {"targets": ["b"]}, {"controls": ["g"]},
    {"targets": ["sealed"]}, {"controls": ["gate"]},
])
def test_batches_cannot_import_other_rows_or_override_labels(tmp_path, plan, schedule, change):
    schedule["batches"][0].update(change)
    with pytest.raises(ValueError):
        read_schedule(tmp_path, plan, schedule)


def row(name, n_wrong=0, truth="gen_ai"):
    other = "not_gen_ai" if truth == "gen_ai" else "gen_ai"
    return dict(image_id=name, sme_truth=truth,
                misalignment_type="model_vs_sme" if n_wrong else "all_agree",
                votes=[dict(label=other if i < n_wrong else truth, model_id=str(i),
                            confidence=.9, policy_citations=["node"]) for i in range(3)])


def names(rows):
    return [r["image_id"] for r in rows]


def test_prior_errors_only_reorder_within_current_majority_and_split_tiers():
    rows = [row("a", 2), row("b", 2), row("c", 1), row("d", 1), row("fixed"), row("gate", 3)]
    args = dict(train_ids=["a", "b", "c", "d", "fixed"], seed=42, k=1, strategy="majority_first")
    assert names(exp.select_anchors(rows, max_anchors=10, **args)) == list("abcd")
    args["preferred_errors"] = ["gate", "fixed", "d", "b"]
    assert names(exp.select_anchors(rows, max_anchors=10, **args)) == list("badc")
    assert names(exp.select_anchors(rows[::-1], max_anchors=3, **args)) == list("bad")


def test_matched_controls_must_still_be_correct_and_in_this_batch():
    anchor = row("miss", 3)
    rows = [anchor, row("split", 1), row("sealed"), row("positive")]
    rows += [row(k, truth="not_gen_ai") for k in ("a", "b", "c")]
    ids = set(names(rows)) - {"sealed"}
    args = dict(seed=42, k=2, train_ids=ids, preferred_controls=["sealed", "split", "miss", "c", "b"])

    def select(limit):
        return exp.select_contrast_aligned_anchors(rows, [anchor], max_aligned=limit, **args)

    assert select(0) == []
    assert names(select(2)) == ["c", "b"]
    assert names(select(3)) == ["c", "b", "a"]
    assert names(select(5)) == ["c", "b", "a", "positive"]
    balanced = exp.diverse_controls(select(3), rows, train_ids=ids)
    assert names(balanced) == ["c", "b", "positive"]


@pytest.fixture
def cli(tmp_path, plan, schedule, monkeypatch):
    # Exercise the real parser and guards. Stop before an experiment can be created.
    monkeypatch.setattr(driver.signal, "signal", lambda *_: None)
    monkeypatch.setattr(driver, "_version_dir", lambda *_: tmp_path)
    monkeypatch.setattr(driver, "load_records", lambda *_: [])
    monkeypatch.setattr(split_plan, "load_split_plan", lambda *a, **kw: plan)
    monkeypatch.setattr(exp, "mint_experiment_id", lambda: pytest.fail("unexpected experiment"))
    for key in ("_COMPRESSED_MODELS_ARG", "_ANTHROPIC_PROMPT_CACHE", "_BATCH_SIZE_FOR_ARG", "_LABEL_CACHE_ARG"):
        monkeypatch.setattr(driver, key, getattr(driver, key))
    path = tmp_path / "groups.json"
    path.write_text(json.dumps(schedule))
    return ["--models", "a,b,c", "--area", "Generative_AI", "--manifest", str(tmp_path / "stub"),
            "--policy-version", "v0.1", "--strategy", "majority_first", "--aligned-mode", "contrast",
            "--k-max", "2", "--batch-n", "4",
            "--focused-training", str(path)]


@pytest.mark.parametrize("options", [
    ["--strategy", "random_misalignment"], ["--aligned-mode", "random"],
    ["--validation-final"], ["--holdout-final"], ["--corrupt-labels", ".1"],
    ["--seed", "41"], ["--k-max", "1"], ["--batch-n", "3"],
    ["--focused-training", "absent-groups.json"],
])
def test_cli_rejects_incompatible_settings_before_creating_state(cli, options):
    assert driver.main([*cli, "--split-plan", "frozen", *options]) == 2


def test_cli_requires_frozen_genai_development_plan(cli, plan):
    assert driver.parse_args(["--models", "a,b"]).focused_training is None
    assert driver.main(cli) == 2
    plan["development_only"] = False
    assert driver.main([*cli, "--split-plan", "frozen"]) == 2
    plan.update(area="MNIST_Digits", development_only=True)
    assert driver.main([*cli, "--split-plan", "frozen", "--area", "MNIST_Digits"]) == 2


def test_cli_honors_valid_schedule_before_startup(cli, monkeypatch):
    class Ready(Exception):
        pass

    def stop():
        raise Ready

    monkeypatch.setattr(exp, "mint_experiment_id", stop)
    with pytest.raises(Ready):
        driver.main([*cli, "--split-plan", "frozen"])
