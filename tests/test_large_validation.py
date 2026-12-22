"""The 1,000-image validation and final sets must be new, balanced and free of leaks."""
import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from pipeline.experiment.split_plan import validate_split_plan
from pipeline.manifest import load_records
from scripts import build_large_validation as build


def _photo(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    small = np.random.default_rng(seed).integers(0, 255, (9, 9, 3), dtype=np.uint8)
    Image.fromarray(small).resize((90, 90), Image.Resampling.NEAREST).save(path)


@pytest.fixture
def photos(tmp_path):
    source = tmp_path / "data/images/genai-classification/source-datasets"
    for c, (name, label) in enumerate((s, l) for s in build.SOURCES for l in build.LABELS):
        for i in range(8):
            _photo(source / name / label / f"p{i}.png", 100 * c + i)
    return tmp_path, source


def test_photos_are_balanced_new_and_unmarked(photos):
    root, source = photos
    known_path = source / "wfir/ai_generated/p0.png"
    known = [{"repo_rel_path": known_path.relative_to(root).as_posix(), "sha256": "0" * 64}]
    # The same picture under another name and format is a near-duplicate.
    copy = source / "wfir/ai_generated/copy.jpg"
    Image.open(known_path).resize((60, 60)).save(copy, quality=80)
    out = root / "data/images/genai-classification/validation-1000"
    rows, skipped = build.draw_photos(source, known, root=root, images_dir=out, n=18, workers=2)
    assert Counter((r["policy_use"], r["dataset"], r["label"]) for r in rows) == {
        (f"{use}_only", s, l): 3 for use in build.SETS for s in build.SOURCES for l in build.LABELS}
    used = {r["source_repo_rel_path"] for r in rows}
    assert len(used) == 36 and not used & {known[0]["repo_rel_path"], copy.relative_to(root).as_posix()}
    assert skipped["known"] == 1 and skipped["near_duplicate"] == 1
    for row in rows:
        name = row["repo_rel_path"].rsplit("/", 1)[1]
        assert name == row["sample_id"] + ".jpg" and (root / row["repo_rel_path"]).is_file()
    again, _ = build.draw_photos(source, known, root=root, images_dir=out, n=18, workers=2)
    assert again == rows


def test_missing_known_image_stops_the_draw(photos):
    root, source = photos
    with pytest.raises(ValueError, match="missing"):
        build.draw_photos(source, [{"repo_rel_path": "gone.png", "sha256": "0" * 64}],
                          root=root, images_dir=root / "out", n=6)


def test_digit_plan_trains_on_old_images_and_validates_on_new(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    labels = np.array([i % 10 for i in range(300)], dtype=np.uint8)
    images = rng.integers(0, 255, (300, 28, 28), dtype=np.uint8)
    images[299] = images[9]        # A copy of a known nine is not a new image.
    archive = tmp_path / "mnist.npz"
    np.savez(archive, images=images, labels=labels)
    old = [dict(sample_id=f"train_{i}", label=str(i % 10), split="dev_golden", source_index=i,
                sha256=f"{i:064x}", repo_rel_path=f"o{i}.png") for i in range(100)]
    old += [dict(sample_id=f"bench_{i}", label=str(i % 10), split="validation", source_index=i,
                 sha256=f"{i:064x}", repo_rel_path=f"b{i}.png") for i in range(100, 120)]
    new, skipped = build.draw_digits(archive, old, root=tmp_path, images_dir=tmp_path / "new", n=80)
    assert Counter((r["policy_use"], r["label"]) for r in new) == {
        (f"{use}_only", str(d)): 8 for use in build.SETS for d in range(10)}
    assert not {r["source_index"] for r in new} & {*range(120), 299}
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in old))
    current = load_records(manifest)
    base = {"schema": "rush-split-plan/1", "area": "MNIST_Digits", "validation_split": "validation",
            "validation_ids": [f"bench_{i}" for i in range(100, 120)], "fingerprint": "f"}
    manifest.write_text("".join(json.dumps(r) + "\n" for r in old + new))
    plans = {use: build.freeze_plan(base, current, new, use, manifest="m", checks={}, fit_n=50)
             for use in build.SETS}
    for use, plan in plans.items():
        validate_split_plan(plan, load_records(manifest))
        assert plan["counts"] == {"fit": 50, "gate": 80, "validation": 20} and plan["development_only"]
        assert all(i.startswith("train_") for i in plan["fit_ids"])
        assert all(i.startswith(build.SETS[use]) for i in plan["gate_ids"])
    assert plans["validation"]["fit_ids"] == plans["final"]["fit_ids"]
