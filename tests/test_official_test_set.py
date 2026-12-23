"""The official MNIST test digits as a set (``scripts/build_official_test_set.py``)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from pipeline.experiment.split_plan import plan_fingerprint
from pipeline.manifest import HOLDOUT_SPLITS
from scripts import build_official_test_set as official


def test_every_digit_is_a_test_row_and_sits_in_the_benchmark_role(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")

    rows = official.build(official.ARCHIVE, tmp_path / "pictures", root=tmp_path, limit=30)
    plan = official.plan_of(rows, "m.jsonl")

    assert [row["sample_id"] for row in rows][:2] == ["test10k_00001", "test10k_00002"]
    assert [row["source_index"] for row in rows] == list(range(60_000, 60_030))
    assert {row["split"] for row in rows} <= HOLDOUT_SPLITS
    assert plan["fit_ids"] == [] and plan["gate_ids"] == []
    assert plan["validation_ids"] == [row["sample_id"] for row in rows]
    assert plan["fingerprint"] == plan_fingerprint(plan)
    with np.load(official.ARCHIVE) as data:
        pixels, labels = data["images"][60_000], data["labels"][60_000]
    first = tmp_path / rows[0]["repo_rel_path"]
    assert np.array_equal(np.asarray(image.open(io.BytesIO(first.read_bytes()))), pixels)
    assert rows[0]["label"] == str(int(labels)) and rows[0]["source_split"] == "test"


def test_the_pictures_must_lie_where_a_reader_looks(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    with pytest.raises(SystemExit, match="inside the repository"):
        official.build(official.ARCHIVE, tmp_path / "elsewhere", root=tmp_path / "repo", limit=1)


def test_the_command_writes_manifest_and_plan(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("numpy")
    monkeypatch.setattr(official, "ROOT", tmp_path)
    real = official.build
    monkeypatch.setattr(official, "build",
                        lambda archive, images, **kw: real(archive, images, root=tmp_path, **kw))

    official.main(["--out", str(tmp_path / "set"), "--images-dir", str(tmp_path / "p"),
                   "--limit", "12"])

    lines = (tmp_path / "set" / "MNIST-official-test.manifest.jsonl").read_text().splitlines()
    plan = json.loads((tmp_path / "set" / "MNIST-official-test.plan.json").read_text())
    assert len(lines) == 12 and plan["counts"] == {"fit": 0, "gate": 0, "validation": 12}
    assert json.loads(lines[0])["repo_rel_path"] == "p/test10k_00001.png"
