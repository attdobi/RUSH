"""The command line of the second look (``scripts/second_look.py``), without a model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from scripts import second_look as script


def _votes(path: Path, model: str, labels: dict[str, tuple[str, float | None]]) -> str:
    path.write_text("".join(
        json.dumps({"image_id": image_id, "model_id": model, "label": label, "confidence": score})
        + "\n" for image_id, (label, score) in labels.items()), encoding="utf-8")
    return f"{path}:{model}"


def _plan(path: Path, ids: list[str]) -> str:
    path.write_text(json.dumps({"fit_ids": ids, "gate_ids": [], "validation_ids": []}),
                    encoding="utf-8")
    return str(path)


def test_readings_joined_by_an_ampersand_answer_only_where_they_agree(tmp_path: Path) -> None:
    one = _votes(tmp_path / "one.jsonl", "a/cheap", {"x": ("1", 0.9), "y": ("2", 0.9)})
    two = _votes(tmp_path / "two.jsonl", "a/cheap", {"x": ("1", 0.6), "y": ("7", 0.9)})
    three = _votes(tmp_path / "three.jsonl", "b/other", {"x": ("4", 0.9), "y": ("4", 0.9)})

    both = script.reading(f"{one}&{two}")
    mixed = script.reading(f"{three}+{one}&{two}+{one}")

    assert (both["x"].label, both["x"].confidence) == ("1", 0.6)
    assert both["y"].label == script.sl.DIFFER
    # A panel may hold such a reader: on x two of its three say 1.
    assert mixed["x"].label == "1" and mixed["y"].label == "4"


def test_runs_joined_by_a_bar_fill_what_an_earlier_run_did_not_answer(tmp_path: Path) -> None:
    # The first run was cut off: y came back as the worker's abstain, z not at all.
    cut = _votes(tmp_path / "cut.jsonl", "a/strong", {"x": ("1", 0.9), "y": ("abstain", None)})
    rest = _votes(tmp_path / "rest.jsonl", "a/strong",
                  {"x": ("7", 0.9), "y": ("2", 0.8), "z": ("3", 0.7)})

    joined = script.reading(f"{cut}|{rest}")

    assert {i: r.label for i, r in joined.items()} == {"x": "1", "y": "2", "z": "3"}
    assert script.reading(cut)["y"].label == "abstain"


def test_a_sample_of_the_plan_is_drawn_by_its_seed(tmp_path: Path) -> None:
    ids = [f"img-{k:03d}" for k in range(200)]
    plan = _plan(tmp_path / "plan.json", ids)

    def chosen(sample: int, seed: str = "0") -> list[str]:
        return script._ids(argparse.Namespace(plan=plan, role="fit", allow_benchmark=False,
                                              sample=sample, sample_seed=seed))

    assert chosen(0) == ids
    assert len(chosen(50)) == 50 and set(chosen(50)) < set(ids)
    assert chosen(50) == chosen(50) and chosen(50) != chosen(50, "1")
    with pytest.raises(SystemExit, match="only 200 images"):
        chosen(201)


def test_listed_images_are_left_out_after_the_sample_is_drawn(tmp_path: Path) -> None:
    ids = [f"img-{k:03d}" for k in range(200)]
    plan = _plan(tmp_path / "plan.json", ids)

    def chosen(leave_out: list[str]) -> list[str]:
        return script._ids(argparse.Namespace(plan=plan, role="fit", allow_benchmark=False,
                                              sample=50, sample_seed="0", leave_out=leave_out))

    sample = chosen([])
    shown = tmp_path / "shown.txt"
    # Two of the sample, one image outside it, and a comment.
    shown.write_text(f"# the examples\n{sample[0]}, {sample[7]}\nimg-999\n", encoding="utf-8")

    assert chosen([str(shown)]) == [i for i in sample if i not in {sample[0], sample[7]}]


def test_the_table_of_doubt_counts_the_mistakes_each_level_holds(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    ids = [f"img-{k:02d}" for k in range(20)]
    # The first reader is wrong on four digits: two with a low score, one where the
    # second reader differs, and one that nothing gives away.
    first = {i: ("1", 0.95) for i in ids}
    first.update({"img-00": ("7", 0.55), "img-01": ("7", 0.80), "img-02": ("7", 0.95),
                  "img-03": ("7", 0.95), "img-04": ("1", 0.70)})
    second = {i: ("1", 0.9) for i in ids}
    second.update({"img-00": ("7", 0.9), "img-01": ("7", 0.9), "img-02": ("1", 0.9),
                   "img-03": ("7", 0.9)})
    monkeypatch.setattr(script, "_truth", lambda args, wanted: {i: "1" for i in wanted})
    args = ["doubt", "--plan", _plan(tmp_path / "plan.json", ids), "--manifest", "unused",
            "--first", _votes(tmp_path / "first.jsonl", "a/cheap", first),
            "--second", _votes(tmp_path / "second.jsonl", "b/other", second),
            "--table", "0.6,0.9"]

    assert script.main(args) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "20 images, the first reader is wrong on 4"
    assert lines[1].startswith("score 0.60 or lower, or another answer: 2 doubtful (10.0%), 2 of")
    assert lines[2].startswith("score 0.90 or lower, or another answer: 4 doubtful (20.0%), 3 of")
    assert not list(tmp_path.glob("**/doubt.json"))
