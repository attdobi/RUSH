"""The question shape check asks the same questions in every shape and reports the noise of each."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import question_shape_check as check  # noqa: E402

from pipeline.io_paths import MNIST_SAMPLE_MANIFEST  # noqa: E402

PLAN = "data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json"


def _ask(tmp_path, *extra):
    code = check.main(["--area", "MNIST_Digits", "--split-plan", str(ROOT / PLAN),
                       "--manifest", str(MNIST_SAMPLE_MANIFEST),
                       "--question", "Does the digit have a closed loop?", "--per-class", "2",
                       "--max-cost-usd", "1", "--out", str(tmp_path), *extra])
    return code, json.loads((tmp_path / "question_shape_check.json").read_text())


def test_every_shape_reads_the_same_images(tmp_path):
    code, record = _ask(tmp_path)
    assert code == 0 and record["live"] is False and len(record["image_ids"]) == 20
    assert [row["shape"] for row in record["rows"]] == ["one", "one_short", "ten"]
    # Two readings of 20 images: 20 calls each when alone, two requests of ten.
    assert record["calls"] == 2 * (20 + 20 + 2)
    for row in record["rows"]:
        assert row["answers"] == [20, 20] and len(row["yes_rate"]) == 10
        assert row["same_answer_on_reread"] == 1.0  # The made-up answers never change.


def test_a_check_without_a_single_answer_ends_as_an_error(tmp_path, monkeypatch):
    class Down(check.FakeRouter):
        def ask(self, image, questions):
            return dataclasses.replace(super().ask(image, questions), error="connection refused")

    monkeypatch.setattr(check, "FakeRouter", Down)
    code, record = _ask(tmp_path)
    assert code == 1 and [row["answers"] for row in record["rows"]] == [[0, 0]] * 3


def test_an_unknown_shape_is_refused(tmp_path):
    assert check.main(["--area", "MNIST_Digits", "--split-plan", "x", "--manifest", "x", "--question",
                       "Is it a 3?", "--shapes", "five", "--max-cost-usd", "1"]) == 2
