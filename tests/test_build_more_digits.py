"""More digits for a plan, from the files of QMNIST."""
from __future__ import annotations

from collections import Counter
import gzip
import json
import struct

import numpy as np
from PIL import Image
import pytest

from pipeline.experiment.split_plan import load_split_plan, plan_fingerprint
from pipeline.manifest import load_records
from scripts import build_more_digits as more

# MNIST's own test digits, those that it left out, and how many of these one person wrote.
TEST, EXTRA, EACH = 30, 200, 10
TAKEN = [30, 31, 32, 100]


def _idx(path, array):
    kind = {np.dtype(np.uint8): 8, np.dtype(">i4"): 12}[array.dtype]
    head = bytes((0, 0, kind, array.ndim)) + struct.pack(f">{array.ndim}I", *array.shape)
    path.write_bytes(gzip.compress(head + array.tobytes()))
    return path


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(more, "MNIST_TEST", TEST)
    rng = np.random.default_rng(3)
    digits = tmp_path / "data/images/mnist-classification"
    digits.mkdir(parents=True)
    old = rng.integers(0, 255, (130, 28, 28), dtype=np.uint8)
    np.savez(digits / "mnist_full.npz", images=old, labels=np.arange(130, dtype=np.uint8) % 10)
    images = rng.integers(0, 255, (TEST + EXTRA, 28, 28), dtype=np.uint8)
    images[50], images[51] = old[7], images[52]      # One that MNIST has, and one that is there twice.
    labels = np.zeros((len(images), 8), dtype=">i4")
    labels[:, more.LABEL] = np.arange(len(images)) % 10
    labels[TEST:, more.WRITER] = 2100 + np.arange(EXTRA) // EACH
    world = type("World", (), dict(root=tmp_path, digits=digits, pixels=images, labels=labels))
    world.images, world.labels_file = _idx(tmp_path / "images.gz", images), _idx(tmp_path / "labels.gz", labels)
    (tmp_path / "taken.json").write_text(json.dumps(TAKEN))

    def plan(use, manifest, gate):
        ids = [f"trn2k_{n:04d}" for n in range(1, 41)], gate, [f"bench_{n}" for n in range(10)]
        rows = [dict(sample_id=i, label=str(n % 10), split="validation" if i.startswith("bench") else "dev_golden",
                     sha256=f"{i:>64}", repo_rel_path=f"{i}.png") for some in ids for n, i in enumerate(some)]
        (tmp_path / manifest).write_text("".join(json.dumps(row) + "\n" for row in rows))
        made = dict(zip(("fit_ids", "gate_ids", "validation_ids"), ids), schema="rush-split-plan/1", seed=42,
                    area="MNIST_Digits", development_only=True, pool_split="dev_golden", validation_split="validation",
                    manifest=manifest, gate_role=use, leak_checks={},
                    counts=dict(fit=40, gate=len(gate), validation=10))
        made["fingerprint"] = plan_fingerprint(made)
        (tmp_path / f"base.{use}.json").write_text(json.dumps(made))

    plan("validation", "base.jsonl", [f"val1k_{n:04d}" for n in range(1, 21)])
    plan("final", "last.jsonl", [f"fin1k_{n:04d}" for n in range(1, 11)])
    world.run = staticmethod(lambda *extra, name="more", training=60, validation=35: more.main([
        "--base-plan", str(tmp_path / "base.validation.json"), "--images", str(world.images),
        "--labels", str(world.labels_file), "--leave-out", str(tmp_path / "taken.json"), "--training", str(training),
        "--validation", str(validation), "--name", name, "--root", str(tmp_path), *extra]))
    return world


def _new(world, manifest):
    rows = [json.loads(line) for line in (world.root / manifest).read_text().splitlines()]
    return [row for row in rows if row.get("dataset") == "qmnist"]


def test_new_digits_join_a_plan_and_no_writer_is_on_both_sides(world, capsys):
    before = {path.name: path.read_bytes() for path in world.root.glob("base.*")}
    assert world.run("--final-plan", str(world.root / "base.final.json")) == 0
    assert "100 training and 55 validation images" in capsys.readouterr().out
    assert before == {path.name: path.read_bytes() for path in world.root.glob("base.*")}
    new = _new(world, "more.manifest.jsonl")
    assert new == _new(world, "more.final.manifest.jsonl")
    rows = [row["qmnist_row"] for row in new]
    # MNIST's own test digits are closed, the taken ones too, and a copy of another digit is no new one.
    assert len(set(rows)) == 95 and min(rows) >= TEST and not {*TAKEN, 50, 52} & {*rows}
    people = {use: {row["writer"] for row in new if row["policy_use"] == f"{use}_only"} for use in more.ROLES}
    assert all(people.values()) and not people["training"] & people["validation"]
    for row in new:
        with Image.open(world.root / row["repo_rel_path"]) as picture:
            assert (np.asarray(picture) == world.pixels[row["qmnist_row"]]).all()
        assert row["label"] == str(world.labels[row["qmnist_row"], more.LABEL])

    plan, final = (load_split_plan(world.root / f"more.{use}.json", load_records(world.root / manifest))
                   for use, manifest in (("validation", "more.manifest.jsonl"), ("final", "more.final.manifest.jsonl")))
    assert plan["fit_ids"] == final["fit_ids"] == [f"trn2k_{n:04d}" for n in range(1, 101)]
    assert plan["gate_ids"] == [f"val1k_{n:04d}" for n in range(1, 56)]
    assert final["gate_ids"] == [f"fin1k_{n:04d}" for n in range(1, 11)] and final["gate_role"] == "final"
    assert plan["leak_checks"]["added_skipped_copies"] == 2 and plan["leak_checks"]["added_left_out"] == len(TAKEN)
    assert len(set(plan["leak_checks"]["added_files_sha256"])) == 2
    # The draw is the same each time, and a plan is never replaced.
    with pytest.raises(SystemExit):
        world.run()
    assert "more exists already" in capsys.readouterr().err
    assert world.run(name="again") == 0 and _new(world, "again.manifest.jsonl") == new


def test_a_second_draw_takes_other_people(world):
    assert world.run() == 0
    base = str(world.root / "more.validation.json")
    assert world.run("--base-plan", base, name="most", training=40, validation=20) == 0
    new = _new(world, "most.manifest.jsonl")
    people = [{row["writer"] for row in new if (row["policy_use"], row in new[:95]) == kind} for kind in (
        ("training_only", True), ("validation_only", True), ("training_only", False), ("validation_only", False))]
    assert len({row["qmnist_row"] for row in new}) == len(new) == 155 and all(people)
    assert len(set.union(*people)) == sum(map(len, people))
    plan = load_split_plan(world.root / "most.validation.json", load_records(world.root / "most.manifest.jsonl"))
    assert plan["counts"] == {"fit": 140, "gate": 75, "validation": 10}


def test_the_draw_says_how_many_there_are_of_each_digit(world, capsys):
    assert world.run(training=50, validation=20) == 0
    counts = Counter(row["label"] for row in _new(world, "more.manifest.jsonl"))
    said = capsys.readouterr().out
    assert f"New digits from 0 to 9: {[counts[str(n)] for n in range(10)]}" in said and not (
        world.root / "more.final.json").exists()


@pytest.mark.parametrize("change, fault", [
    (dict(training=195), "Too few free digits for 195 more training images"),
    (dict(validation=140), "Too few free digits for 140 more validation images")])
def test_it_never_draws_fewer_than_asked(world, change, fault):
    with pytest.raises(ValueError, match=fault):
        world.run(**change)
    assert not list(world.root.glob("more*")) and not list(world.digits.glob("study-*"))


def test_other_files_are_refused(world):
    world.labels[0, more.LABEL] = 5
    _idx(world.labels_file, world.labels)
    with pytest.raises(ValueError, match="do not begin with MNIST's 30 test digits"):
        world.run()
    world.labels_file.write_bytes(gzip.compress(b"<html>"))
    with pytest.raises(ValueError, match="labels.gz is no file in the format of MNIST's"):
        world.run()


def test_a_row_that_the_files_do_not_have_is_refused(world):
    (world.root / "taken.json").write_text("[230]")
    with pytest.raises(ValueError, match="There is no digit 230"):
        world.run()


def test_a_final_plan_must_belong_to_the_same_training_digits(world, capsys):
    path = world.root / "base.final.json"
    plan = json.loads(path.read_text())
    plan["fit_ids"].pop()
    plan["fingerprint"] = plan_fingerprint(plan)
    path.write_text(json.dumps(plan))
    with pytest.raises(SystemExit):
        world.run("--final-plan", str(path))
    assert "base.final.json belongs to other training digits" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        world.run("--base-plan", str(path))
    assert "to a private plan for digits" in capsys.readouterr().err
