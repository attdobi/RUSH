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


def test_only_added_images_may_fill_a_gap_from_other_sources(photos):
    root, source = photos
    for i in range(2, 8):
        (source / f"wfir/ai_generated/p{i}.png").unlink()
    where = {"root": root, "images_dir": root / "out", "n": 18, "workers": 2}
    with pytest.raises(ValueError, match="Only 2 of 6 unused images for wfir/ai_generated"):
        build.draw_photos(source, [], **where)
    rows, _ = build.draw_photos(source, [], sets={"training": "trn2k"}, **where)
    count = Counter((r["dataset"], r["label"]) for r in rows)
    assert count.pop(("wfir", "ai_generated")) == 2
    assert Counter(r["label"] for r in rows) == {label: 9 for label in build.LABELS}
    assert sorted(count.values()) == [3, 3, 3, 3, 4]
    assert len({r["source_repo_rel_path"] for r in rows}) == 18
    with pytest.raises(ValueError, match="too few"):
        build.draw_photos(source, [], sets={"training": "trn2k"}, **{**where, "n": 60})


def test_training_and_validation_share_a_scarce_source(photos):
    root, source = photos
    folders = {"training": root / "t", "validation": root / "v"}
    for i in range(4, 8):
        (source / f"wfir/ai_generated/p{i}.png").unlink()
    rows, _ = build.draw_photos(source, [], sets=build.MORE, root=root, workers=2, images_dir=folders,
                                n={"training": 18, "validation": 18, "final": 0})
    count = Counter((r["policy_use"], r["dataset"], r["label"]) for r in rows)
    assert count["training_only", "wfir", "ai_generated"] == count["validation_only", "wfir", "ai_generated"] == 2
    assert {(use, label): sum(n for (u, _, l), n in count.items() if (u, l) == (use, label))
            for use in ("training_only", "validation_only") for label in build.LABELS} == {
        (use, label): 9 for use in ("training_only", "validation_only") for label in build.LABELS}
    assert {r["repo_rel_path"][0] for r in rows if r["policy_use"] == "training_only"} == {"t"}
    assert all((root / r["repo_rel_path"]).is_file() for r in rows)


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


def test_more_training_images_leave_the_other_roles_alone(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    labels = np.array([i % 10 for i in range(900)], dtype=np.uint8)
    data = tmp_path / "data/images/mnist-classification"
    data.mkdir(parents=True)
    np.savez(data / "mnist_full.npz", images=rng.integers(0, 255, (900, 28, 28), dtype=np.uint8),
             labels=labels)
    old = [dict(sample_id=f"train_{i}", label=str(i % 10), split="dev_golden", source_index=i,
                sha256=f"{i:064x}", repo_rel_path=f"o{i}.png") for i in range(100)]
    old += [dict(sample_id=f"bench_{i}", label=str(i % 10), split="validation", source_index=i,
                 sha256=f"{i:064x}", repo_rel_path=f"b{i}.png") for i in range(100, 120)]
    sample = tmp_path / "sample.jsonl"
    sample.write_text("".join(json.dumps(r) + "\n" for r in old))
    first = {"schema": "rush-split-plan/1", "area": "MNIST_Digits", "seed": 42, "manifest": "sample.jsonl",
             "development_only": True, "pool_split": "dev_golden", "validation_split": "validation",
             "fit_ids": ["train_0"], "gate_ids": ["train_1"],
             "validation_ids": [f"bench_{i}" for i in range(100, 120)]}
    first["fingerprint"] = build.plan_fingerprint(first)
    (tmp_path / "first.json").write_text(json.dumps(first))
    monkeypatch.setattr(build, "MNIST_SAMPLE_MANIFEST", sample)
    plans = tmp_path / "plans"

    def run(*extra):
        return build.main(["--area", "MNIST_Digits", "--out-dir", str(plans), "--root", str(tmp_path), *extra])

    draw, freeze = build.draw_digits, build.freeze_plan
    with monkeypatch.context() as small:
        small.setattr(build, "draw_digits", lambda *a, n, **k: draw(*a, n=200, **k))
        small.setattr(build, "freeze_plan", lambda *a, **k: freeze(*a, fit_n=50, **k))
        assert run("--base-plan", str(tmp_path / "first.json")) == 0
    assert run("--base-plan", str(plans / "MNIST-1000.validation.json"), "--more-training", "150") == 0

    records = load_records(plans / "MNIST-200.manifest.jsonl")
    label = {r.sample_id: r.sme_label for r in records}
    for use in build.SETS:
        before, after = (json.loads((plans / f"MNIST-{n}.{use}.json").read_text()) for n in (1000, 200))
        validate_split_plan(after, records)
        assert all(before[key] == after[key] for key in ("gate_ids", "validation_ids", "gate_role", "seed"))
        added = set(after["fit_ids"]) - set(before["fit_ids"])
        assert set(before["fit_ids"]) < set(after["fit_ids"]) and len(added) == 150
        assert all(i.startswith("trn2k_") for i in added)
        assert set(Counter(label[i] for i in added).values()) == {15}
        assert after["leak_checks"]["widened"] == before["fingerprint"] != after["fingerprint"]
    with pytest.raises(SystemExit, match="already exists"):
        run("--base-plan", str(plans / "MNIST-1000.validation.json"), "--more-training", "150")
    with pytest.raises(SystemExit, match="belongs to another set"):
        run("--base-plan", str(plans / "MNIST-1000.validation.json"), "--more-training", "160")
    with pytest.raises(SystemExit, match="which need it"):
        run("--base-plan", str(plans / "MNIST-200.validation.json"), "--more-validation", "100")

    # A second round goes on from the first one. The final images stay as they are.
    assert run("--base-plan", str(plans / "MNIST-200.validation.json"),
               "--more-training", "100", "--more-validation", "50") == 0
    records = load_records(plans / "MNIST-300.manifest.jsonl")
    assert len({r.sha256 for r in records}) == len(records) == 120 + 400 + 150 + 150
    before, after = ({use: json.loads((plans / f"MNIST-{n}.{use}.json").read_text()) for use in build.SETS}
                     for n in (200, 300))
    for use in build.SETS:
        validate_split_plan(after[use], records)
        assert set(after[use]["fit_ids"]) - set(before[use]["fit_ids"]) == {
            f"trn2k_{n:04d}" for n in range(151, 251)}
    assert set(after["validation"]["gate_ids"]) - set(before["validation"]["gate_ids"]) == {
        f"val1k_{n:04d}" for n in range(201, 251)}
    assert after["final"]["gate_ids"] == before["final"]["gate_ids"]
    assert after["validation"]["fit_ids"] == after["final"]["fit_ids"]

    # As long as nothing has read the final images, new ones may join them.
    assert run("--base-plan", str(plans / "MNIST-300.validation.json"), "--more-training", "10",
               "--more-validation", "10", "--more-final", "20") == 0
    records = load_records(plans / "MNIST-310.manifest.jsonl")
    assert len({r.sha256 for r in records}) == len(records) == 820 + 40
    before, after = after, {use: json.loads((plans / f"MNIST-310.{use}.json").read_text()) for use in build.SETS}
    for use, new in (("validation", {f"val1k_{n:04d}" for n in range(251, 261)}),
                     ("final", {f"fin1k_{n:04d}" for n in range(201, 221)})):
        validate_split_plan(after[use], records)
        assert set(after[use]["gate_ids"]) - set(before[use]["gate_ids"]) == new

    # Once they are read, a policy that grows later needs others. The training images stay the same.
    assert run("--base-plan", str(plans / "MNIST-310.validation.json"), "--second-final", "30") == 0
    assert not (plans / "MNIST-310.second.validation.json").exists()
    second = json.loads((plans / "MNIST-310.second.final.json").read_text())
    validate_split_plan(second, load_records(plans / second["manifest"]))
    assert second["manifest"] == "MNIST-310.second.manifest.jsonl" and second["gate_role"] == "final"
    assert second["gate_ids"] == [f"fin1k_{n:04d}" for n in range(221, 251)]
    assert all(second[key] == after["final"][key] for key in ("fit_ids", "validation_ids"))
    assert second["counts"] == {**after["final"]["counts"], "gate": 30}
    # A third one shares no image with the second.
    assert run("--base-plan", str(plans / "MNIST-310.validation.json"), "--second-final", "10",
               "--final-name", "third") == 0
    third = json.loads((plans / "MNIST-310.third.final.json").read_text())
    assert third["gate_ids"] == [f"fin1k_{n:04d}" for n in range(251, 261)]
    assert third["leak_checks"]["known_images"] == second["leak_checks"]["known_images"] + 30
    with pytest.raises(SystemExit, match="already exists"):
        run("--base-plan", str(plans / "MNIST-310.validation.json"), "--second-final", "30")
    with pytest.raises(SystemExit, match="comes alone"):
        run("--base-plan", str(plans / "MNIST-310.validation.json"), "--second-final", "30", "--more-training", "10")


def test_validation_images_can_move_to_the_final_ones(tmp_path):
    """Without unused photos, a final set can only grow at the expense of the validation set."""
    rows = [dict(sample_id=f"v{n:03d}", dataset=source, label=label, split="dev_golden", sha256=f"{n:064x}",
                 repo_rel_path=f"v{n}.jpg")
            for n, (source, label) in enumerate(
                (s, l) for s, size in (("midjourney", 40), ("wfir", 10)) for l in build.LABELS for _ in range(size))]
    rows += [dict(sample_id=i, dataset="wfir", label=build.LABELS[n % 2], split=split, sha256=f"{900 + n:064x}",
                  repo_rel_path=f"{i}.jpg")
             for n, (i, split) in enumerate([(f"t{n}", "dev_golden") for n in range(6)]
                                            + [(f"f{n}", "dev_golden") for n in range(4)]
                                            + [(f"b{n}", "holdout") for n in range(2)])]
    (tmp_path / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    plan = {"schema": "rush-split-plan/1", "area": "Generative_AI", "seed": 42, "manifest": "m.jsonl",
            "development_only": True, "pool_split": "dev_golden", "validation_split": "holdout",
            "fit_ids": [f"t{n}" for n in range(6)], "validation_ids": ["b0", "b1"], "counts": {}, "leak_checks": {}}
    for use, ids in (("validation", [f"v{n:03d}" for n in range(100)]), ("final", [f"f{n}" for n in range(4)])):
        one = {**plan, "gate_role": use, "gate_ids": ids}
        one["fingerprint"] = build.plan_fingerprint(one)
        (tmp_path / f"GenAI-6.{use}.json").write_text(json.dumps(one))
    run = ["--area", "Generative_AI", "--base-plan", str(tmp_path / "GenAI-6.validation.json"),
           "--out-dir", str(tmp_path), "--move-to-final", "50"]
    assert build.main(run) == 0
    after = {use: json.loads((tmp_path / f"GenAI-6.shared.{use}.json").read_text()) for use in build.SETS}
    left, final = (set(after[use]["gate_ids"]) for use in ("validation", "final"))
    # Nothing is lost or read twice, and training and benchmark images stay.
    assert left | final == {f"v{n:03d}" for n in range(100)} | {f"f{n}" for n in range(4)} and not left & final
    where = {r["sample_id"]: (r["dataset"], r["label"]) for r in rows}
    assert Counter(where[i] for i in final if i.startswith("v")) == {
        (source, label): n for source, n in (("midjourney", 20), ("wfir", 5)) for label in build.LABELS}
    for use, one in after.items():
        validate_split_plan(one, load_records(tmp_path / "m.jsonl"))
        assert (one["fit_ids"], one["gate_role"], one["counts"]["gate"]) == (plan["fit_ids"], use, len(one["gate_ids"]))
        assert one["leak_checks"]["moved_from_validation_to_final"] == 50
    assert after["final"]["leak_checks"]["gate_never_used_before"] is False
    with pytest.raises(SystemExit, match="already exists"):
        build.main(run)
    with pytest.raises(SystemExit, match="comes alone"):
        build.main([*run, "--more-training", "10"])


def test_photos_of_earlier_development_are_drawn_again_only_when_asked(photos, monkeypatch):
    root, source = photos
    july = [{"repo_rel_path": path.relative_to(root).as_posix(), "dataset": "wfir", "split": split,
             "sha256": build.hashlib.sha256(path.read_bytes()).hexdigest()}
            for label in build.LABELS for i, split in ((0, "dev_golden"), (1, "holdout"))
            for path in [source / f"wfir/{label}/p{i}.png"]]
    (root / "july.jsonl").write_text("".join(json.dumps(r) + "\n" for r in july))
    (root / "now.jsonl").write_text("")
    plan = {"schema": "rush-split-plan/1", "area": "Generative_AI", "manifest": "now.jsonl",
            "development_only": True, "fit_ids": [], "gate_ids": [], "leak_checks": {}, "fingerprint": "f",
            "gate_role": "validation", "counts": {}}
    monkeypatch.setattr(build, "load_split_plan", lambda path, *_: {
        **plan, "gate_role": path.name.split(".")[1]})
    monkeypatch.setattr(build, "validate_split_plan", lambda *a: None)
    saved = {}
    monkeypatch.setattr(build, "save_split_plan", lambda plan, path: saved.update({path.name: plan}))
    seen = []
    draw = build.draw_photos
    monkeypatch.setattr(build, "draw_photos", lambda source, known, **k: seen.append(known) or draw(source, known, **k))
    run = ["--area", "Generative_AI", "--more-training", "24", "--more-validation", "18", "--root", str(root),
           "--base-plan", str(root / "GenAI-1.validation.json"), "--known-manifest", str(root / "july.jsonl"),
           "--out-dir", str(root / "plans")]
    assert build.main([*run, "--again", "wfir"]) == 0
    assert [r["split"] for r in seen[0]] == ["holdout"] * 2            # only the locked photos stay out
    checks = saved["GenAI-24.validation.json"]["leak_checks"]
    assert sum(checks["development_images_drawn_again"].values()) == 2
    assert len(saved["GenAI-24.validation.json"]["fit_ids"]) == 24
    assert len(saved["GenAI-24.validation.json"]["gate_ids"]) == 18 and not saved["GenAI-24.final.json"]["gate_ids"]
    with pytest.raises(SystemExit, match="--again adds photos"):
        build.main(["--area", "Generative_AI", "--base-plan", "x", "--out-dir", "y", "--again", "wfir"])
