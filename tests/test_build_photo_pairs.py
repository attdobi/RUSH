"""Pairs of a real and an AI picture: nothing but the picture itself may give the label away."""
from collections import Counter, defaultdict
import json

import numpy as np
import pytest
from PIL import Image

from pipeline.experiment.split_plan import load_split_plan, plan_fingerprint
from pipeline.manifest import load_records
from scripts import build_photo_pairs as build
from scripts.build_portable_fixture import DEFAULT_JPEG_QUALITY, jpeg_payload

IMAGES = "data/images/genai-classification"


def _photo(path, seed, size=(60, 60)):
    path.parent.mkdir(parents=True, exist_ok=True)
    small = np.random.default_rng(seed).integers(0, 255, (9, 9, 3), dtype=np.uint8)
    Image.fromarray(small).resize(size, Image.Resampling.NEAREST).save(path)


@pytest.fixture
def pairs(tmp_path):
    """Three generators with ten pairs each. The AI pictures are larger, as in real collections."""
    source = tmp_path / IMAGES / "source-datasets/pairs"
    for g, generator in enumerate(("alpha", "beta", "gamma")):
        for i in range(10):
            _photo(source / generator / f"0_real/part/p{i}.jpg", 1000 * g + i)
            _photo(source / generator / f"1_fake/part/p{i}.png", 1000 * g + 500 + i, (90, 90))
    return tmp_path, source


def _draw(pairs, sizes, known=(), first=frozenset()):
    root, source = pairs
    usable, skipped = build.usable_pairs(source, ["alpha", "beta", "gamma"], list(known), root=root, workers=2)
    folders = dict.fromkeys(sizes, root / IMAGES / "study")
    rows = build.write_images(build.share_out(usable, sizes, first), list(known), root=root, folders=folders)
    return rows, skipped


def test_both_pictures_of_a_pair_share_set_and_size(pairs):
    root, _ = pairs
    rows, skipped = _draw(pairs, {"training": 9, "validation": 6, "final": 3})
    assert not skipped
    assert Counter((row["policy_use"], row["dataset"], row["label"]) for row in rows) == {
        (f"{use}_only", generator, label): n for use, n in (("training", 3), ("validation", 2), ("final", 1))
        for generator in ("alpha", "beta", "gamma") for label in build.SIDES.values()}
    both = defaultdict(list)
    for row in rows:
        both[row["pair"]].append(row)
        assert row["sample_id"] not in row["source_repo_rel_path"] and row["pair"] not in row["repo_rel_path"]
    assert len(both) == 18
    for one, two in both.values():
        assert one["policy_use"] == two["policy_use"] and {one["label"], two["label"]} == set(build.SIDES.values())
        assert {(row["portable_width"], row["portable_height"]) for row in (one, two)} == {(60, 60)}
        for row in (one, two):          # The whole picture, scaled. Nothing is cut off.
            whole, *_ = jpeg_payload(root / row["source_repo_rel_path"], max_edge=60, quality=DEFAULT_JPEG_QUALITY)
            assert (root / row["repo_rel_path"]).read_bytes() == whole
    assert _draw(pairs, {"training": 9, "validation": 6, "final": 3})[0] == rows


def test_a_pair_is_left_out_for_its_shape_or_as_a_copy(pairs):
    root, source = pairs
    _photo(source / "alpha/1_fake/part/p0.png", 8001, (90, 60))
    _photo(source / "alpha/1_fake/part/p1.png", 8002, (900, 901))              # As good as square.
    shared = (source / "alpha/0_real/part/p2.jpg").read_bytes()
    (source / "beta/0_real/part/p2.jpg").write_bytes(shared)
    known = root / IMAGES / "old/x.jpg"
    known.parent.mkdir(parents=True)
    Image.open(source / "gamma/1_fake/part/p3.png").convert("RGB").resize((70, 70)).save(known, quality=70)
    row = {"sample_id": "trn2k_0041", "repo_rel_path": known.relative_to(root).as_posix(), "sha256": "0"}
    rows, skipped = _draw(pairs, {"training": 27}, [row])
    assert skipped == {"other_shape": 1, "used_before": 1, "near_duplicate": 1}
    out = {f"{g}/part/p{i}" for g in ("alpha", "beta", "gamma") for i in range(10)} - {r["pair"] for r in rows}
    assert out == {"alpha/part/p0", "beta/part/p2", "gamma/part/p3"}
    assert min(row["sample_id"] for row in rows) == "trn2k_0042"
    (source / "alpha/0_real/part/p4.jpg").unlink()
    with pytest.raises(ValueError, match="alpha: 1 file"):
        _draw(pairs, {"training": 6})


def _usable(**counts):
    return {g: [{"pair": f"{g}/{i}", "generator": g} for i in range(n)] for g, n in counts.items()}


def test_every_set_gets_the_same_mix_and_others_fill_a_gap():
    chosen = build.share_out(_usable(a=100, b=20, c=100), {"training": 60, "validation": 40, "final": 20})
    count = Counter((use, pair["generator"]) for use, pair in chosen)
    assert [sum(n for (_, g), n in count.items() if g == name) for name in "abc"] == [50, 20, 50]
    assert all(abs(count[use, "b"] - share) <= 1 for use, share in (("training", 10), ("validation", 7), ("final", 3)))
    assert Counter(use for use, _ in chosen) == {"training": 60, "validation": 40, "final": 20}
    assert len({pair["pair"] for _, pair in chosen}) == 120
    with pytest.raises(ValueError, match="1 pairs too few"):
        build.share_out(_usable(a=2, b=3), {"training": 6})


def test_pairs_that_were_looked_at_only_train():
    first = frozenset(f"{g}/{i}" for g in "ab" for i in range(90, 95))
    chosen = build.share_out(_usable(a=100, b=100), {"training": 20, "validation": 20}, first)
    assert first <= {pair["pair"] for use, pair in chosen if use == "training"}
    assert Counter(pair["generator"] for use, pair in chosen if use == "validation") == {"a": 10, "b": 10}
    with pytest.raises(ValueError, match="may only train"):
        build.share_out(_usable(a=100, b=100), {"training": 8, "validation": 20}, first)


def test_plans_and_the_generator_nobody_trained_on(pairs, tmp_path, capsys):
    root, source = pairs
    for i in range(4):
        _photo(source / f"new/0_real/part/p{i}.jpg", 7000 + i)
        _photo(source / f"new/1_fake/part/p{i}.png", 7500 + i, (64, 64))
    (source / "new/0_real/part/p0.jpg").write_bytes((source / "alpha/0_real/part/p5.jpg").read_bytes())
    old = []
    for i, (split, prefix) in enumerate([("dev_golden", "trn2k")] * 2 + [("dev_golden", "val1k")] * 2
                                        + [("dev_golden", "fin1k")] * 2 + [("holdout", "bench")] * 2):
        path = root / IMAGES / f"old/{i}.jpg"
        _photo(path, 9000 + i)
        old.append({"sample_id": f"{prefix}_{i:04d}", "label": list(build.SIDES.values())[i % 2], "split": split,
                    "repo_rel_path": path.relative_to(root).as_posix(), "sha256": f"{i:064x}"})
    plans = tmp_path / "plans"
    plans.mkdir()
    (plans / "GenAI-2.manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in old))
    base = {"schema": "rush-split-plan/1", "area": build.AREA, "seed": 42, "development_only": True,
            "manifest": "GenAI-2.manifest.jsonl", "pool_split": "dev_golden", "validation_split": "holdout",
            "fit_ids": ["trn2k_0000", "trn2k_0001"], "gate_ids": ["val1k_0002", "val1k_0003"],
            "validation_ids": ["bench_0006", "bench_0007"], "counts": {"fit": 2, "gate": 2, "validation": 2}}
    base["fingerprint"] = plan_fingerprint(base)
    (plans / "GenAI-2.validation.json").write_text(json.dumps(base))
    looked_at = tmp_path / "seen.txt"
    looked_at.write_text("alpha/part/p1\nbeta/part/p1\n")
    argv = ["--pairs", str(source), "--base-plan", str(plans / "GenAI-2.validation.json"), "--name", "GenAI-new",
            "--training", "18", "--validation", "12", "--final", "6", "--unseen", "new", "--root", str(root),
            "--only-training", str(looked_at), "--out-dir", str(plans)]
    assert build.main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["unseen"]["generators"] == {"new": 4} and summary["skipped_used_before"] == 1
    records = {r.sample_id: r for r in load_records(plans / "GenAI-new.manifest.jsonl")}
    loaded = {name: load_split_plan(plans / f"GenAI-new.{name}.json", list(records.values()))
              for name in ("validation", "final", "unseen.final")}
    rows = {r["sample_id"]: r for r in build.read_rows(plans / "GenAI-new.manifest.jsonl")}
    for name, plan in loaded.items():
        assert plan["fit_ids"] == loaded["final"]["fit_ids"] and plan["validation_ids"] == base["validation_ids"]
        assert plan["gate_role"] == name.rpartition(".")[2] and plan["development_only"]
        assert {rows[i]["dataset"] == "new" for i in plan["gate_ids"]} == {name == "unseen.final"}
    assert {"alpha/part/p1", "beta/part/p1"} <= {rows[i]["pair"] for i in loaded["final"]["fit_ids"]}
    ids = [i for plan in loaded.values() for i in plan["gate_ids"]] + loaded["final"]["fit_ids"]
    assert len(set(ids)) == len(ids) == 18 + 12 + 6 + 8 and not set(ids) & {row["sample_id"] for row in old}
    assert sorted(i for i in ids if i.startswith("fin1k")) == [f"fin1k_{n:04d}" for n in range(6, 20)]
    with pytest.raises(SystemExit, match="already exists"):
        build.main(argv)
    # One more final set for the same training photos, from pairs that are in none of the others.
    capsys.readouterr()
    more = ["--pairs", str(source), "--base-plan", str(plans / "GenAI-new.validation.json"), "--name", "GenAI-new",
            "--second-final", "12", "--root", str(root), "--out-dir", str(plans)]
    assert build.main(more) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["final"]["generators"] == {"alpha": 2, "beta": 2, "gamma": 2} and "training" not in summary
    manifest = plans / "GenAI-new.second.manifest.jsonl"
    later = load_split_plan(plans / "GenAI-new.second.final.json", load_records(manifest))
    assert later["gate_role"] == "final" and later["fit_ids"] == loaded["final"]["fit_ids"]
    assert later["validation_ids"] == base["validation_ids"] and not set(later["gate_ids"]) & set(ids)
    together = {r["sample_id"]: r for r in build.read_rows(manifest)}
    assert rows.items() <= together.items() and together.keys() - rows.keys() == set(later["gate_ids"])
    fresh = Counter(together[i]["pair"] for i in later["gate_ids"])
    assert set(fresh.values()) == {2} and not fresh.keys() & {row.get("pair") for row in rows.values()}
    assert not (plans / "GenAI-new.second.validation.json").exists()
    for wrong in ([*more, "--final", "6"], argv[:-2] + ["--second-final", "6", "--out-dir", str(plans)],
                  [a for a in argv if a not in ("--final", "6")]):
        with pytest.raises(SystemExit, match="--second-final comes alone"):
            build.main(wrong)
