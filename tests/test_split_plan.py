"""Frozen fit / gate / validation plans: disjoint roles, reproducible draws."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from PIL import Image

from pipeline import experiment as exp
from pipeline.experiment import near_duplicates as nd
from pipeline.experiment import split_plan as sp


@dataclass(frozen=True)
class Rec:
    sample_id: str
    split: str
    sme_label: str
    sha256: str = ""
    repo_rel_path: str = ""


def _records(dev: int = 30, locked: int = 20, locked_split: str = "holdout") -> list[Rec]:
    out = []
    for label in ("gen_ai", "not_gen_ai"):
        out += [Rec(f"dev_{label}_{i:03d}", "dev_golden", label, f"d{label}{i}") for i in range(dev)]
        out += [Rec(f"lock_{label}_{i:03d}", locked_split, label, f"l{label}{i}")
                for i in range(locked)]
    return out


def _plan(records=None, **kwargs) -> dict:
    params = dict(area="Generative_AI", seed=42, gate_n=20, fit_n=16, validation_n=12)
    params.update(kwargs)
    return sp.build_split_plan(records or _records(), **params)


def test_roles_are_disjoint_sized_and_stratified() -> None:
    plan = _plan()
    fit, gate, val = (set(plan[f"{r}_ids"]) for r in sp.ROLES)
    assert (len(fit), len(gate), len(val)) == (16, 20, 12)
    assert not (fit & gate or fit & val or gate & val)
    assert all(i.startswith("dev_") for i in fit | gate) and all(i.startswith("lock_") for i in val)
    for ids in (fit, gate, val):
        assert sum("not_gen_ai" in i for i in ids) == len(ids) // 2
    assert plan["counts"] == {"fit": 16, "gate": 20, "validation": 12}
    assert plan["validation_split"] == "holdout" and plan["pool_split"] == "dev_golden"


def test_plan_is_reproducible_and_seeded() -> None:
    assert _plan() == _plan()
    assert _plan()["fingerprint"] != _plan(seed=43)["fingerprint"]
    assert _plan()["fingerprint"] == sp.plan_fingerprint(_plan())


def test_gate_matches_the_knowledge_graph_test_partition() -> None:
    """Same seed and gate size: the plan's gate IS the test partition the
    knowledge-graph driver draws on its own."""
    records = _records()
    test_ids, train_pool = exp.partition_test_train(records, seed=42, test_n=20)
    plan = _plan(records, fit_n=None)
    assert plan["gate_ids"] == test_ids and plan["fit_ids"] == train_pool


def test_validation_prefers_the_validation_split() -> None:
    records = _records() + [Rec(f"val_{i:03d}", "validation", "gen_ai") for i in range(8)]
    plan = _plan(records, validation_n=None)
    assert plan["validation_split"] == "validation" and len(plan["validation_ids"]) == 8
    forced = _plan(records, validation_split="holdout")
    assert forced["validation_split"] == "holdout"
    with pytest.raises(ValueError, match="locked split"):
        _plan(records, validation_split="dev_golden")
    with pytest.raises(ValueError, match="no locked split"):
        _plan([r for r in _records() if r.split == "dev_golden"])


def test_excluded_items_never_reach_validation() -> None:
    records = _records(locked=8)
    banned = [r.sample_id for r in records if r.split == "holdout"][:10]
    plan = _plan(records, validation_n=None, exclude_validation_ids=banned,
                 leak_checks={"near_duplicates": {"n_flagged_locked": 10}})
    assert len(plan["validation_ids"]) == 6 and not set(plan["validation_ids"]) & set(banned)
    assert plan["excluded_validation_ids"] == sorted(banned)
    assert plan["leak_checks"]["near_duplicates"]["n_flagged_locked"] == 10


def test_validate_rejects_leaks_and_tampering() -> None:
    records = _records()
    plan = _plan(records)
    sp.validate_split_plan(plan, records)

    leak = dict(plan, validation_ids=[*plan["validation_ids"], plan["fit_ids"][0]])
    leak.pop("fingerprint")
    with pytest.raises(ValueError, match="leaks"):
        sp.validate_split_plan(leak)

    edited = dict(plan, gate_ids=plan["gate_ids"][:-1])
    with pytest.raises(ValueError, match="fingerprint"):
        sp.validate_split_plan(edited)

    wrong_split = dict(plan, validation_ids=plan["gate_ids"], gate_ids=plan["validation_ids"])
    wrong_split.pop("fingerprint")
    with pytest.raises(ValueError, match="expected"):
        sp.validate_split_plan(wrong_split, records)

    ghost = dict(plan, fit_ids=[*plan["fit_ids"], "not_in_manifest"])
    ghost.pop("fingerprint")
    with pytest.raises(ValueError, match="not in the manifest"):
        sp.validate_split_plan(ghost, records)

    for bad, match in (({**plan, "schema": "x"}, "schema"), ({**plan, "fit_ids": []}, "no fit")):
        with pytest.raises(ValueError, match=match):
            sp.validate_split_plan(bad)


def test_same_file_under_two_ids_is_a_leak() -> None:
    records = _records()
    plan = _plan(records)
    twin = plan["validation_ids"][0]
    shared_sha = next(r.sha256 for r in records if r.sample_id == plan["fit_ids"][0])
    doctored = [replace(r, sha256=shared_sha) if r.sample_id == twin else r for r in records]
    with pytest.raises(ValueError, match="same file"):
        sp.validate_split_plan(plan, doctored)


def test_save_load_and_summary(tmp_path: Path) -> None:
    records = _records()
    plan = _plan(records)
    path = sp.save_split_plan(plan, tmp_path / "plans" / "p.json")
    assert sp.load_split_plan(path, records) == plan
    summary = sp.plan_summary(plan)
    assert summary["fingerprint"] == plan["fingerprint"]
    assert (summary["fit_n"], summary["gate_n"], summary["validation_n"]) == (16, 20, 12)
    assert len(summary["gate_ids_sha256"]) == 64
    broken = json.loads(path.read_text())
    broken["fit_ids"].append(broken["gate_ids"][0])
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError):
        sp.load_split_plan(path)


# ---------------------------------------------------------------------------
# Near-duplicate check


def _picture(*, mirrored: bool = False, size: int = 64) -> Image.Image:
    """A smooth, non-periodic test picture: a diagonal ramp with one dark box."""
    img = Image.new("L", (size, size), 0)
    for x in range(size):
        for y in range(size):
            value = int(255 * (0.6 * (x / size) ** 2 + 0.4 * (y / size)))
            if size // 4 <= x < size // 2 and size // 8 <= y < size // 2:
                value = 10
            img.putpixel((size - 1 - x if mirrored else x, y), value)
    return img


def test_near_duplicates_catch_a_resized_reencoded_copy(tmp_path: Path) -> None:
    original = _picture()
    original.save(tmp_path / "pool_a.png")
    # The same picture with different bytes: resized and saved as JPEG.
    original.resize((96, 96)).convert("RGB").save(tmp_path / "locked_copy.jpg", quality=80)
    _picture(mirrored=True).save(tmp_path / "locked_other.png")
    records = [
        Rec("pool_a", "dev_golden", "gen_ai", "s1", "pool_a.png"),
        Rec("locked_copy", "holdout", "gen_ai", "s2", "locked_copy.jpg"),
        Rec("locked_other", "holdout", "gen_ai", "s3", "locked_other.png"),
        Rec("locked_gone", "holdout", "gen_ai", "s4", "missing.png"),
    ]
    pool_hash = nd.dhash(tmp_path / "pool_a.png")
    assert nd.hamming(pool_hash, nd.dhash(tmp_path / "locked_copy.jpg")) <= 2
    assert nd.hamming(pool_hash, nd.dhash(tmp_path / "locked_other.png")) > 16
    report = nd.near_duplicate_report(records, root=tmp_path, locked_split="holdout",
                                      max_distance=2)
    assert report["flagged_locked_ids"] == ["locked_copy"]
    assert report["pairs"][0]["pool_id"] == "pool_a"
    assert report["n_locked_missing_files"] == 1 and report["n_pool_hashed"] == 1
    assert nd.cross_pairs({"a": 0b1010}, {"b": 0b1010, "c": 0b0101}, max_distance=0) == [
        {"locked_id": "a", "pool_id": "b", "distance": 0}]


def test_genai_final_test_set_is_fresh_and_separate() -> None:
    """The working validation set (val200) and the final test set (test200)
    share fit and gate, never share a locked item, and neither touches the
    development pool. The test set is scored once, after every choice is made
    on gate (Attila, 2026-12-20: keep validation separate from development)."""
    root = Path(__file__).resolve().parents[1] / "data" / "split-plans"
    val = json.loads((root / "Generative_AI.seed42.fit100.gate100.val200.json").read_text())
    test = json.loads((root / "Generative_AI.seed42.fit100.gate100.test200.json").read_text())
    assert test["fit_ids"] == val["fit_ids"] and test["gate_ids"] == val["gate_ids"]
    dev = set(val["fit_ids"]) | set(val["gate_ids"])
    assert not set(test["validation_ids"]) & set(val["validation_ids"])
    assert not dev & (set(test["validation_ids"]) | set(val["validation_ids"]))
    assert test["validation_split"] == val["validation_split"] == "holdout"
    assert len(test["validation_ids"]) == len(val["validation_ids"]) == 200
    excluded = test["leak_checks"]["excludes_validation_of"]
    assert [e["fingerprint"] for e in excluded] == [val["fingerprint"]]
    assert test["leak_checks"]["near_duplicates"]["n_flagged_locked"] == 0
    sp.validate_split_plan(test)


def test_extend_gate_keeps_training_gate_and_benchmark() -> None:
    """2026-12-20 (Attila: "increase the gate set"): a bigger validation (gate)
    set keeps the base plan's training, gate and benchmark items."""
    records = _records(dev=60)
    base = _plan(records, gate_n=20, fit_n=16)
    plan = sp.extend_gate(base, records, gate_n=40, seed=42, base_label="base.json")
    assert set(base["gate_ids"]) < set(plan["gate_ids"]) and len(plan["gate_ids"]) == 40
    assert plan["fit_ids"] == base["fit_ids"]
    assert plan["validation_ids"] == base["validation_ids"]
    added = set(plan["gate_ids"]) - set(base["gate_ids"])
    labels = {r.sample_id: r.sme_label for r in records}
    assert sorted(labels[i] for i in added).count("gen_ai") == 10      # stratified
    assert plan["extends_gate_of"] == {"plan": "base.json", "fingerprint": base["fingerprint"],
                                       "n_gate_before": 20, "n_gate_added": 20}
    assert plan["fingerprint"] != base["fingerprint"]
    sp.validate_split_plan(plan, records)
    assert sp.extend_gate(base, records, gate_n=40, seed=42, base_label="base.json") == plan
    with pytest.raises(ValueError):
        sp.extend_gate(base, records, gate_n=20, seed=42)
    with pytest.raises(ValueError):
        sp.extend_gate(base, records, gate_n=200, seed=42)


def test_genai_200_image_gate_plans_extend_the_100_image_ones() -> None:
    root = Path(__file__).resolve().parents[1] / "data" / "split-plans"
    for bench in ("val200", "test200"):
        small = json.loads((root / f"Generative_AI.seed42.fit100.gate100.{bench}.json").read_text())
        big = json.loads((root / f"Generative_AI.seed42.fit100.gate200.{bench}.json").read_text())
        assert big["fit_ids"] == small["fit_ids"]
        assert big["validation_ids"] == small["validation_ids"]
        assert set(small["gate_ids"]) < set(big["gate_ids"]) and len(big["gate_ids"]) == 200
        assert big["extends_gate_of"]["fingerprint"] == small["fingerprint"]
        sp.validate_split_plan(big)
    val = json.loads((root / "Generative_AI.seed42.fit100.gate200.val200.json").read_text())
    test = json.loads((root / "Generative_AI.seed42.fit100.gate200.test200.json").read_text())
    assert val["gate_ids"] == test["gate_ids"]
    assert not set(val["validation_ids"]) & set(test["validation_ids"])
