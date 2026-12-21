"""Local synthetic images only. Locked rows have no image to read."""

import hashlib
import json

from PIL import Image
import pytest

from scripts.check_development_overlap import DATA, MANIFEST, audit


@pytest.fixture
def development(tmp_path):
    plan = {
        "area": "Generative_AI", "pool_split": "dev_golden", "development_only": True,
        "manifest": str(MANIFEST), "fit_ids": ["fit-example"],
        "gate_ids": ["copy", "five", "eight"],
    }
    rows = []
    (tmp_path / DATA / "sample").mkdir(parents=True)
    for item, bits in [("fit-example", 0), ("copy", 0), ("five", 5), ("eight", 8)]:
        path = DATA / "sample" / f"{item}.png"
        # Exactly 'bits' descending horizontal edges in the first row.
        image = Image.new("L", (9, 8))
        image.putdata([max(bits - i, 0) for i in range(72)])
        image.save(tmp_path / path)
        sha = hashlib.sha256((tmp_path / path).read_bytes()).hexdigest()
        rows.append(dict(sample_id=item, split="dev_golden", repo_rel_path=str(path),
                         dataset="fixture", label="ai_generated" if bits else "not_ai_generated",
                         sha256=sha, source_sha256=sha, portable_sha256=sha))
    rows += [dict(sample_id=split, split=split) for split in ("holdout", "validation")]
    (tmp_path / MANIFEST).parent.mkdir(parents=True)
    (tmp_path / MANIFEST).write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return plan


def test_counts_include_exact_and_threshold_pairs_without_exposing_ids(development, tmp_path):
    report = audit(development, root=tmp_path)
    assert report["training"]["n"] == 1 and report["validation"]["n"] == 3
    assert report["validation"]["labels_by_source"]["fixture"] == {
        "ai_generated": 2, "not_ai_generated": 1,
    }
    assert report["pairs_compared"] == 3
    assert report["exact_pairs"] == report["source_hash_pairs"] == 1
    assert report["dhash"]["minimum_distance"] == 0
    assert report["dhash"]["pairs_at_most_5"] == 2
    assert report["dhash"]["pairs_at_most_8"] == 3
    assert "fit-example" not in json.dumps(report)


@pytest.mark.parametrize("bad_id", ["holdout", "validation", "missing", "fit-example"])
def test_invalid_membership_stops_before_reading_images(development, tmp_path, bad_id):
    (tmp_path / DATA / "sample/fit-example.png").unlink()
    with pytest.raises(ValueError, match="distinct IDs|development split"):
        audit(dict(development, gate_ids=[bad_id]), root=tmp_path)


def test_wrong_plan_or_changed_bytes_fail_closed(development, tmp_path):
    with pytest.raises(ValueError, match="development-only"):
        audit(dict(development, development_only=False), root=tmp_path)
    (tmp_path / DATA / "sample/fit-example.png").write_bytes(b"altered")
    with pytest.raises(ValueError, match="differs from the manifest"):
        audit(development, root=tmp_path)
