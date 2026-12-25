"""The digit networks trained as a reference line (``scripts/train_digit_network.py``)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import train_digit_network as net


def _files(tmp_path: Path) -> tuple[Path, Path]:
    rows = {"train_0001": 5, "train_0002": 6, "val1k_0001": 7, "fin1k_0001": 9,
            "bench_0001": 60_005}
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(
        json.dumps({"sample_id": image_id, "source_index": row, "label": "1"}) + "\n"
        for image_id, row in rows.items()), encoding="utf-8")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"fit_ids": ["train_0001", "train_0002"],
                                "gate_ids": ["val1k_0001"],
                                "validation_ids": ["bench_0001"]}), encoding="utf-8")
    return manifest, plan


def test_no_validation_final_or_test_digit_is_trained_on(tmp_path: Path) -> None:
    manifest, plan = _files(tmp_path)
    known = net.manifest_rows([manifest])

    rows, held, counts = net.training_rows(known, net.plan_ids([plan], "fit"),
                                           holdout=3000, seed=0)

    assert {5, 6} <= set(rows) and not {7, 9} & (set(rows) | set(held))
    assert max(rows) < net.TRAINING_ROWS and max(held) < net.TRAINING_ROWS
    assert not set(rows) & set(held)
    assert counts == {"official_training": 60_000, "left_out_for_studies": 2,
                      "held_out": 3000, "trained_on": 60_000 - 2 - 3000}
    assert net.plan_ids([plan], "gate") == ["val1k_0001"]


def test_the_split_depends_on_its_seed_alone(tmp_path: Path) -> None:
    manifest, plan = _files(tmp_path)
    known, fit = net.manifest_rows([manifest]), net.plan_ids([plan], "fit")

    one = net.training_rows(known, fit, holdout=500, seed=3)
    two = net.training_rows(known, fit, holdout=500, seed=3)
    other = net.training_rows(known, fit, holdout=500, seed=4)

    assert one == two and one[1] != other[1]


def test_the_plans_training_digits_can_be_left_out_or_be_all_there_is(tmp_path: Path) -> None:
    manifest, plan = _files(tmp_path)
    known, fit = net.manifest_rows([manifest]), net.plan_ids([plan], "fit")

    without, _, counts = net.training_rows(known, fit, holdout=100, seed=0,
                                           keep_out_training=True)
    only, held, small = net.training_rows(known, fit, holdout=100, seed=0,
                                          only_plan_training=True)

    assert not {5, 6, 7, 9} & set(without) and counts["left_out_for_studies"] == 4
    assert only == [5, 6] and small["trained_on"] == 2
    assert len(held) == 100 and not {5, 6, 7, 9} & set(held)
    with pytest.raises(ValueError):
        net.training_rows(known, fit, holdout=100, seed=0, keep_out_training=True,
                          only_plan_training=True)
    with pytest.raises(ValueError):
        net.training_rows(known, fit, holdout=60_000, seed=0)


def test_rows_listed_in_a_file_are_left_out_whatever_a_plan_says(tmp_path: Path) -> None:
    manifest, plan = _files(tmp_path)
    known, fit = net.manifest_rows([manifest]), net.plan_ids([plan], "fit")
    listed = tmp_path / "final.source-rows.txt"
    listed.write_text("# rows of the archive\n5\n100\nfin_0002,101\n\n", encoding="utf-8")
    unclear = tmp_path / "ids.txt"
    unclear.write_text("5\nfin_0002\n", encoding="utf-8")

    closed = net.rows_in([listed])
    rows, held, counts = net.training_rows(known, fit, holdout=100, seed=0, leave_out=closed)
    only, _, _ = net.training_rows(known, fit, holdout=100, seed=0, leave_out=closed,
                                   only_plan_training=True)

    assert closed == {5, 100, 101}
    with pytest.raises(SystemExit, match="ids.txt, line 2"):
        net.rows_in([unclear])
    assert 6 in rows and not {5, 7, 9, 100, 101} & (set(rows) | set(held))
    assert counts["left_out_for_studies"] == 5 and only == [6]


def test_each_network_ends_with_the_side_its_last_layer_expects() -> None:
    assert {name: net.side_after(name) for name in net.SHAPES} == {"m3": 8, "m5": 8, "m7": 4}
    assert net.SHAPES["m3"][1][-1] == 176 and net.SHAPES["m7"][1] == (48, 96, 144, 192)


def test_the_official_test_digits_are_refused_without_the_flag(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="official test digits"):
        net.main(["score", "--out", str(tmp_path), "--official-test"])
    with pytest.raises(SystemExit, match="benchmark"):
        net.main(["score", "--out", str(tmp_path), "--role", "benchmark"])


def test_networks_that_saw_every_training_digit_are_scored_on_the_test_digits_alone(
        tmp_path: Path) -> None:
    manifest, plan = _files(tmp_path)
    with pytest.raises(SystemExit, match="no manifest"):
        net.main(["train", "--out", str(tmp_path / "new"), "--all-official-training",
                  "--manifest", str(manifest)])
    out = tmp_path / "published"
    out.mkdir()
    (out / "m7-seed0.pt").write_bytes(b"")
    (out / "training.json").write_text(json.dumps(
        {"split": {"all_official_training": True, "held_out_rows": []}}), encoding="utf-8")

    with pytest.raises(SystemExit, match="official test digits alone"):
        net.main(["score", "--out", str(out), "--manifest", str(manifest), "--plan", str(plan),
                  "--role", "gate"])
    assert not list(out.glob("answers-*")) and not list(out.glob("score-*"))


def test_a_small_network_trains_and_answers_like_a_reader(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    manifest, plan = _files(tmp_path)
    out = tmp_path / "networks"
    common = ["--out", str(out), "--manifest", str(manifest), "--plan", str(plan),
              "--device", "cpu"]

    net.main(["train", *common, "--networks", "m7", "--epochs", "1", "--limit", "240",
              "--holdout", "200"])
    report = net.main(["score", *common, "--role", "gate"])

    assert report == 0
    training = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert training["split"]["digits"]["trained_on"] == 240
    assert list(training["networks"]) == ["m7-seed0.pt"]
    votes = [json.loads(line) for line in
             (out / "answers-gate.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [vote["image_id"] for vote in votes] == ["val1k_0001"]
    assert votes[0]["model_id"] == net.MODEL_ID and votes[0]["label"] in "0123456789"
    scored = json.loads((out / "score-gate.json").read_text(encoding="utf-8"))
    assert set(scored["sets"]) == {"held_out", "gate"} and scored["sets"]["held_out"]["n"] == 200
    with pytest.raises(SystemExit, match="other digits"):
        net.main(["train", *common, "--networks", "m7", "--epochs", "1", "--limit", "120",
                  "--holdout", "200"])

    published = tmp_path / "published"
    net.main(["train", "--out", str(published), "--device", "cpu", "--networks", "m7",
              "--epochs", "1", "--limit", "240", "--all-official-training"])
    split = json.loads((published / "training.json").read_text(encoding="utf-8"))["split"]
    assert split["all_official_training"] is True and split["held_out_rows"] == []
    assert "all_official_training" not in training["split"]

    pictures = torch.rand((6, 1, 28, 28))
    moved = net.shift_and_turn(pictures, torch, torch.Generator().manual_seed(1))
    assert moved.shape == pictures.shape and not torch.equal(moved, pictures)
