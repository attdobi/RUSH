from types import SimpleNamespace

import pytest

from pipeline.experiment.split_plan import load_split_plan, save_split_plan, SCHEMA
from scripts.guard_growth_split import guarded


def fixture():
    plan = dict(schema=SCHEMA, area="Generative_AI", seed=42, manifest="synthetic",
                pool_split="dev_golden", validation_split="holdout",
                fit_ids=list("abcd"), gate_ids=list("efgh"), validation_ids=list("mn"))
    rows = [SimpleNamespace(sample_id=i, sme_label="ai" if i in "acegikm" else "real",
                            sha256=i, split="holdout" if i in "mn" else "dev_golden")
            for i in "abcdefghijklmn"]
    return plan, rows


def test_cross_run_roles_frozen_and_benchmark_scoring_blocked(tmp_path):
    base, rows = fixture()
    one = guarded(base, rows, {"e", "h"}, {"b"}, fit_n=2, gate_n=4)
    two = guarded(base, rows[::-1], {"e", "h"}, {"b"}, fit_n=2, gate_n=4)
    assert one == two and one["validation_ids"] == list("mn")
    assert not (set(one["gate_ids"]) & set("ehabcd"))
    assert "b" not in one["fit_ids"] and set("fg") <= set(one["gate_ids"])
    out = tmp_path / "dev.json"
    save_split_plan(one, out)
    assert load_split_plan(out, rows)["development_only"]
    with pytest.raises(ValueError, match="Development-only"):
        load_split_plan(out, rows, score_benchmark=True)


def test_duplicate_file_cannot_move_into_gate_and_prior_benchmark_use_blocks():
    base, rows = fixture()
    rows[8].sha256 = rows[4].sha256
    fixed = guarded(base, rows, {"e"}, set(), fit_n=2, gate_n=4)
    assert not set("ie") & set(fixed["gate_ids"])
    with pytest.raises(ValueError, match="benchmark touched"):
        guarded(base, rows, {"m"}, set(), fit_n=2, gate_n=4)
    with pytest.raises(ValueError):
        guarded(base, rows, set(), set("abcd"), fit_n=2, gate_n=4)


def test_two_schedules_share_one_order_and_never_reuse_training_images():
    from pipeline.experiment.split_plan import development_batches

    plan = {"fit_ids": [str(i) for i in range(80)], "seed": 42, "development_only": True}
    small = development_batches(plan, batch_n=20, steps=4, seed=42)
    large = development_batches(plan, batch_n=40, steps=2, seed=42)
    assert [small[0] + small[1], small[2] + small[3]] == large
    assert len(set(large[0] + large[1])) == 80
    with pytest.raises(ValueError):
        development_batches(plan, batch_n=40, steps=3, seed=42)
