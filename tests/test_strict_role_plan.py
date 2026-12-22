"""Only synthetic identities are used in these split checks."""
from collections import Counter
from hashlib import sha256
import json
import sys

import pytest

from pipeline.experiment.split_plan import SCHEMA, load_split_plan, plan_fingerprint, validate_split_plan
from scripts.strict_role_plan import build_plans, main


def identity(i, split="dev_golden", label=None):
    row = dict(sample_id=i, sha256=sha256(i.encode()).hexdigest(), split=split)
    if label is not None:
        row["label"] = label
    return row


def fixture(n_class=2):
    area = {2: "Generative_AI", 10: "MNIST_Digits"}[n_class]
    rows = [identity(str(i), label=str(i % n_class)) for i in range(500)]
    rows.append(identity("protected", "holdout"))
    fit, gate = [str(i) for i in range(80)], [str(i) for i in range(80, 280)]
    base = dict(schema=SCHEMA, seed=42, area=area, development_only=True, pool_split="dev_golden",
                validation_split="holdout", fit_ids=fit, gate_ids=gate, validation_ids=["protected"])
    base["fingerprint"] = plan_fingerprint(base)
    # The old ID now points to a different source. Reserve both versions.
    legacy = [dict(identity("0"), source_sha256=rows[1]["sha256"]),
              dict(identity("old"), source_sha256=rows[80]["sha256"])]
    legacy[0]["sha256"] = identity("resized")["sha256"]
    archive = dict(area=area, manifests={"current": rows, "legacy": legacy},
                   roles=[dict(manifest="legacy", fit_ids=["old"], gate_ids=["0"])])
    return base, archive


@pytest.mark.parametrize("classes", [2, 10])
def test_nested_pools_and_stable_gate(classes):
    base, archive = fixture(classes)
    before = json.dumps([base, archive])
    plans = build_plans(base, archive)
    assert before == json.dumps([base, archive])
    assert set(plans[80]["fit_ids"]) < set(plans[200]["fit_ids"])
    assert plans[80]["gate_ids"] == plans[200]["gate_ids"]
    for n, plan in plans.items():
        validate_split_plan(plan)
        assert plan["development_only"] and plan["validation_ids"] == ["protected"]
        assert plan["fingerprint"] == plan_fingerprint(plan)
        assert set(base["fit_ids"]) & set(plan["fit_ids"]) == set(base["fit_ids"]) - {"0", "1"}
        assert set(base["gate_ids"]) & set(plan["gate_ids"]) == set(base["gate_ids"]) - {"80"}
        assert plan["leak_checks"]["retained_gate"] == 199
        assert plan["leak_checks"]["retained_original_fit"] == 78
        assert set(Counter(int(i) % classes for i in plan["fit_ids"]).values()) == {n // classes}
        assert set(Counter(int(i) % classes for i in plan["gate_ids"]).values()) == {200 // classes}
    archive["manifests"]["current"].reverse()
    assert plans == build_plans(base, archive)


def test_protected_alias_and_training_preference():
    base, archive = fixture()
    rows = archive["manifests"]["current"]
    archive["manifests"]["legacy"].append(dict(identity("locked", "holdout"),
                                               source_sha256=rows[2]["sha256"]))
    archive["roles"].append(dict(manifest="current", fit_ids=["310"], gate_ids=["320"]))
    plan = build_plans(base, archive)[200]
    assert not {"2", "310", "320"} & set(plan["fit_ids"])
    assert "320" in plan["gate_ids"]


def test_later_roles_only_check_reversals():
    base, archive = fixture()
    expected = build_plans(base, archive)
    later = dict(manifest="current", fit_ids=expected[80]["fit_ids"], gate_ids=expected[80]["gate_ids"],
                 after_freeze=True)
    archive["roles"].append(later)
    assert build_plans(base, archive) == expected
    later["gate_ids"] = [next(iter(set(expected[200]["fit_ids"]) - set(expected[80]["fit_ids"])))]
    with pytest.raises(ValueError, match="Post-freeze"):
        build_plans(base, archive)


@pytest.mark.parametrize("bad", ["ghost", "protected"])
def test_unresolvable_or_locked_history(bad):
    base, archive = fixture()
    archive["roles"].append(dict(manifest="current", fit_ids=[bad], gate_ids=["90"]))
    with pytest.raises(ValueError, match="Unknown or protected role"):
        build_plans(base, archive)


@pytest.mark.parametrize("key,value", [("development_only", False), ("fingerprint", "bad"), ("area", "other")])
def test_reject_invalid_base(key, value):
    base, archive = fixture()
    base[key] = value
    with pytest.raises(ValueError):
        build_plans(base, archive)


@pytest.mark.parametrize("field", ["sha256", "source_sha256", "sample_id"])
def test_duplicate_identity(field):
    base, archive = fixture()
    rows = archive["manifests"]["current"]
    rows[-2][field] = rows[0]["sample_id" if field == "sample_id" else "sha256"]
    with pytest.raises(ValueError, match="Duplicate"):
        build_plans(base, archive)


@pytest.mark.parametrize("side", ["fit_ids", "gate_ids"])
def test_insufficient_capacity_never_recycles_other_role(side):
    base, archive = fixture()
    archive["roles"].append(dict(manifest="current", fit_ids=[], gate_ids=["90"]))
    archive["roles"][-1][side] = [str(i) for i in range(0, 500, 2)]
    with pytest.raises(ValueError, match="Insufficient"):
        build_plans(base, archive)


def test_local_cli_never_overwrites(tmp_path, monkeypatch):
    base, archive = fixture()
    (tmp_path / "base").write_text(json.dumps(base))
    (tmp_path / "archive").write_text(json.dumps(archive))
    out = tmp_path / "new"
    monkeypatch.setattr(sys, "argv", ["freeze", "--base", str(tmp_path / "base"),
                                    "--archive", str(tmp_path / "archive"), "--out-dir", str(out)])
    main()
    for n, expected in build_plans(base, archive).items():
        path = out / f"fit{n}-gate200.json"
        assert load_split_plan(path) == expected
        with pytest.raises(ValueError, match="Development-only"):
            load_split_plan(path, score_benchmark=True)
    with pytest.raises(FileExistsError):
        main()
