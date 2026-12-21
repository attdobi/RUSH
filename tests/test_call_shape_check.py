"""The call-shape check runs offline end to end and reports both shapes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json"


def _scripts():
    sys.path.insert(0, str(ROOT / "scripts"))
    import call_shape_check
    import run_tree_forest

    return call_shape_check, run_tree_forest


def test_shape_check_offline(tmp_path: Path) -> None:
    if not PLAN.is_file():
        pytest.skip("MNIST split plan not in this checkout")
    csc, rtf = _scripts()
    common = ["--area", "MNIST_Digits",
              "--models", "openai/gpt-6-luna-low,google/gemini-3.1-flash-lite",
              "--split-plan", str(PLAN), "--drafter-model", "openai/gpt-6.3-astra-medium",
              "--simulate-accuracy", "0.9"]
    assert rtf.main(["--trees", "2", "--forest-id", "f", "--forest-root", str(tmp_path),
                     *common, "--k-max", "2", "--batch-n", "20",
                     "--candidate-batching", "per_image", "--candidates", "4"]) == 0
    runs = sorted((tmp_path / "f" / "trees").iterdir())
    out = tmp_path / "check"
    assert csc.main(["--questions-from", *map(str, runs), "--all-candidates",
                     "--images", "12", "--shared-size", "4", "--out", str(out),
                     *common]) == 0
    rec = json.loads((out / "shape_check.json").read_text())
    assert rec["live"] is False and len(rec["image_ids"]) == 12
    for row in rec["by_judge"].values():
        assert row["alone"]["answers"] == row["shared"]["answers"] > 0
        assert row["same_answer_both_shapes"] is not None
    assert set(rec["judges_agree"]) == {"alone", "shared"}
    q = next(iter(rec["by_question"].values()))
    assert "openai/gpt-6-luna-low|alone" in q and "openai/gpt-6-luna-low|shared" in q
    # The estimate needs no answers and makes no call.
    assert csc.main(["--questions-from", *map(str, runs), "--estimate", *common]) == 0
