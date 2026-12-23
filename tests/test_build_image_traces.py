"""Synthetic tests for private training traces. No study files needed."""
import base64
from hashlib import sha256
from io import BytesIO
import json

from PIL import Image
import pytest

from pipeline.experiment.split_plan import SCHEMA
from scripts import build_image_traces as t


def test_whole_frame_without_metadata(tmp_path):
    path = tmp_path / "source.jpg"
    exif = Image.Exif()
    exif[270] = "private"
    Image.new("RGB", (800, 320)).save(path, exif=exif)
    data = t.thumbnail(path)
    prefix, encoded = data.split(",")
    assert prefix == "data:image/jpeg;base64"
    with Image.open(BytesIO(base64.b64decode(encoded))) as result:
        assert result.size == (200, 80)
        assert not result.getexif()


def test_write_only_private_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "HOME", tmp_path)
    name = "kg-images-genai.json"
    with pytest.raises(ValueError):
        t.save_private(tmp_path.parent, name, {})
    with pytest.raises(ValueError):
        t.save_private(tmp_path, "../" + name, {})
    t.save_private(tmp_path, name, {"images": []})
    out = tmp_path / name
    assert out.stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError):
        t.save_private(tmp_path, name, {"bad": float("nan")})
    assert json.loads(out.read_text()) == {"images": []}
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("issue", [None, "duplicate", "gate", "label", "image", "confidence", "parent"])
def test_join_by_model_and_image_only(issue):
    votes = [dict(image_id="a", run_id="pass", model_id=m, labeler_id=m, confidence=0.7,
                  label="9", justification=m, prompt_version=t.kg_label.BRIEF, private="secret",
                  prepared_image_sha256="sha", policy_graph_version="v") for m in reversed(t.PANEL)]
    if issue == "duplicate":
        votes[-1] = votes[0]
    elif issue:
        votes[0].update({"gate": dict(image_id="b"), "label": dict(label="other"),
                         "image": dict(prepared_image_sha256="wrong"), "confidence": dict(confidence=1.1),
                         "parent": dict(policy_graph_version="old")}[issue])
    args = (votes, "pass", "v", ["a"], {"a": "sha"}, t.mnist.DIGITS)
    if issue:
        with pytest.raises(ValueError):
            t.index_votes(*args)
    else:
        assert t.index_votes(*args)["a"] == [
            dict(model=m, reason=m, confidence=0.7, label="9") for m in t.PANEL]


@pytest.mark.parametrize("issue", [None, "label", "duplicate source"])
def test_only_open_verified_training_files(tmp_path, issue):
    root = tmp_path / "study"
    (root / "manifests").mkdir(parents=True)
    image = root / "training.png"
    Image.new("RGB", (28, 28)).save(image)
    digest = sha256(image.read_bytes()).hexdigest()
    golden = sha256(json.dumps([("a", digest, "7")], separators=(",", ":")).encode()).hexdigest()
    plan = dict(schema=SCHEMA, fit_ids=["a"], gate_ids=["b"], validation_ids=["c"], validation_split="holdout")
    # The other roles deliberately have no label or image path.
    rows = [dict(sample_id="a", split="dev_golden", sha256=digest, label="1" if issue == "label" else "7",
                 repo_rel_path=str(image), dataset="digits", sampling_version="v"),
            dict(sample_id="b", split="dev_golden", sha256="0"*64),
            dict(sample_id="c", split="holdout", sha256="1"*64)]
    if issue == "duplicate source":
        rows[-1]["source_sha256"] = digest
    file = root / "manifests" / "data.jsonl"
    file.write_text("\n".join(map(json.dumps, rows)))
    if issue:
        with pytest.raises(ValueError, match="Golden training records changed|duplicate source"):
            t.training_inputs(plan, file, golden)
    else:
        records, prepared = t.training_inputs(plan, file, golden)
        assert records.keys() == prepared.keys() == {"a"}
