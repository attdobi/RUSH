"""Paired tests between rows of the comparison table: the sign test, the flip
counts, and the rules for an image with no usable answer. Temporary data only."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def pr(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("paired_rows", ROOT / "scripts" / "paired_rows.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    module.ROOT = str(tmp_path) + "/"
    module.VEC.clear()
    module.EXPECT.clear()
    return module


def _write_lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_sign_test_is_exact_two_sided_and_symmetric(pr) -> None:
    assert pr.sign_p(0, 0) == 1.0
    assert pr.sign_p(5, 1) == pytest.approx(14 / 64)
    assert pr.sign_p(1, 5) == pr.sign_p(5, 1)
    assert pr.sign_p(3, 11) == pytest.approx(940 / 16384)
    assert pr.sign_p(7, 7) == 1.0          # never above 1
    assert pr.sign_p(0, 20) < 0.0001


def test_pair_counts_flips_on_the_same_images(pr) -> None:
    pr.VEC["a"] = {"i1": True, "i2": True, "i3": False, "i4": False, "i5": True}
    pr.VEC["b"] = {"i1": True, "i2": False, "i3": True, "i4": False, "i5": True}
    out = pr.pair("a against b", "a", "b")
    assert (out["a_right"], out["b_right"]) == (3, 3)
    assert (out["both_right"], out["neither_right"]) == (2, 1)
    assert (out["a_right_b_wrong"], out["b_right_a_wrong"]) == (1, 1)
    assert out["b_minus_a"] == 0 and out["sign_test_p_two_sided"] == 1.0


def test_pair_refuses_rows_on_different_images(pr) -> None:
    pr.VEC["a"] = {"i1": True}
    pr.VEC["b"] = {"i2": True}
    with pytest.raises(AssertionError):
        pr.pair("mismatch", "a", "b")


def test_tree_walk_with_every_step_defaulted_counts_as_no_label(pr, tmp_path: Path) -> None:
    step = {"defaulted": False}
    lost = {"defaulted": True}
    _write_lines(tmp_path / "data/tree-experiments/texp-x/traces/validation-t0.jsonl", [
        {"image_id": "i1", "model_id": "m", "label": "7", "truth": "7", "path": [step, step]},
        {"image_id": "i2", "model_id": "m", "label": "1", "truth": "7", "path": [step]},
        # the defaults happen to end on the right leaf, but no question was answered
        {"image_id": "i3", "model_id": "m", "label": "7", "truth": "7", "path": [lost, lost]},
        # one lost step among answered ones still gives a label
        {"image_id": "i4", "model_id": "m", "label": "7", "truth": "7", "path": [step, lost]},
    ])
    assert pr.tree_trace("texp-x", "t0") == {"i1": True, "i2": False, "i3": False, "i4": True}


def test_labeling_run_counts_a_missing_vote_as_wrong(pr, tmp_path: Path) -> None:
    run = tmp_path / "data/runs/r1"
    _write_lines(tmp_path / "manifest.jsonl", [
        {"sample_id": "i1", "label": "3"}, {"sample_id": "i2", "label": "5"}, {"sample_id": "i3", "label": "8"}])
    run.mkdir(parents=True)
    (run / "run_manifest.json").write_text(json.dumps(
        {"sample_ids": ["i1", "i2", "i3"], "sample_manifest_path": "manifest.jsonl"}), encoding="utf-8")
    _write_lines(run / "label_votes.jsonl", [
        {"image_id": "i1", "model_id": "judge", "label": "3"},
        {"image_id": "i2", "model_id": "judge", "label": "6"},
        {"image_id": "i1", "model_id": "other", "label": "9"},
    ])
    assert pr.labeling("r1", "judge") == {"i1": True, "i2": False, "i3": False}


def test_zero_shot_plain_rule_and_validation_cut(pr, tmp_path: Path) -> None:
    run = tmp_path / "data/zero-shot/zs-x"

    def call(i: str, truth: str, p: float, s: str = "benchmark") -> dict:
        return {"image_id": i, "set": s, "truth": truth, "probabilities": {"yes": p, "no": 1 - p},
                "pred_plain_rule": "gen_ai" if p >= 0.5 else "not_gen_ai"}

    _write_lines(run / "calls.jsonl", [
        call("i1", "gen_ai", 0.9), call("i2", "gen_ai", 0.2), call("i3", "not_gen_ai", 0.05),
        call("i4", "not_gen_ai", 0.3), call("v1", "gen_ai", 0.9, "validation")])
    cut = {"cut_from_validation": {"cut": 0.1}}
    (run / "run.json").write_text(json.dumps({"scores": {"validation": cut, "benchmark": cut}}), encoding="utf-8")
    assert pr.zero_shot("zs-x") == {"i1": True, "i2": False, "i3": True, "i4": True}
    assert pr.zero_shot("zs-x", "validation") == {"i1": True, "i2": True, "i3": True, "i4": False}
