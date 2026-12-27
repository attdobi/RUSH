"""A part of a study's images for a model that is too slow for all of them. Every image keeps its role."""
from collections import Counter
import json

import pytest

from pipeline.experiment.split_plan import load_split_plan, plan_fingerprint
from pipeline.manifest import load_records
from scripts import build_plan_part as build


@pytest.fixture
def folder(tmp_path):
    """December's two plans in small: 200 training digits, 100 validation and 100 final ones."""
    roles = {"fit": 200, "gate": 100, "final": 100, "bench": 20}
    rows = [dict(sample_id=f"{role}_{i:03d}", repo_rel_path=f"{role}{i}.png", label=str(i % 10), sha256=f"{role}{i}",
                 split="validation" if role == "bench" else "dev_golden") for role, n in roles.items() for i in range(n)]
    (tmp_path / "m.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    ids = {role: [row["sample_id"] for row in rows if row["sample_id"].startswith(role)] for role in roles}
    for use, gate in (("validation", "gate"), ("final", "final")):
        plan = {"schema": "rush-split-plan/1", "area": "MNIST_Digits", "seed": 42, "development_only": True,
                "manifest": "m.jsonl", "pool_split": "dev_golden", "validation_split": "validation", "gate_role": use,
                "leak_checks": {"gate_never_used_before": True}, "fit_ids": ids["fit"], "gate_ids": ids[gate],
                "validation_ids": ids["bench"]}
        (tmp_path / f"whole.{use}.json").write_text(json.dumps({**plan, "fingerprint": plan_fingerprint(plan)}))
    return tmp_path


def _made(folder, name, *options, base="whole.validation.json"):
    assert build.main(["--base-plan", str(folder / base), "--name", name, *options]) == 0
    use = "final" if "--final" in options else "validation"
    return load_split_plan(folder / f"{name}.{use}.json", load_records(folder / "m.jsonl"))


def test_a_part_has_the_same_share_of_each_digit_and_keeps_the_roles(folder):
    whole = load_split_plan(folder / "whole.validation.json")
    part = _made(folder, "small", "--training", "50", "--validation", "30")
    assert part["counts"] == {"fit": 50, "gate": 30, "validation": 20} and part["fingerprint"] != whole["fingerprint"]
    for role, each in (("fit_ids", 5), ("gate_ids", 3)):
        assert set(part[role]) < set(whole[role])
        assert Counter(int(i[-1]) for i in part[role]) == dict.fromkeys(range(10), each)
    assert part["leak_checks"] == {"part_of": whole["fingerprint"], "gate_never_used_before": False}
    same = ("manifest", "gate_role", "development_only", "validation_ids", "seed")
    assert all(part[key] == whole[key] for key in same)
    # Images that a policy shows as examples need not be read with it.
    (folder / "shown.json").write_text(json.dumps([*part["fit_ids"][:9], *part["gate_ids"][:9]]))
    clean = _made(folder, "clean", "--training", "50", "--validation", "30", "--leave-out", str(folder / "shown.json"))
    assert not {*clean["fit_ids"], *clean["gate_ids"]} & {*part["fit_ids"][:9], *part["gate_ids"][:9]}
    assert clean["counts"] == part["counts"]
    # A part of that part, for the slower way to ask. Another name draws other digits.
    half = _made(folder, "half", "--training", "20", "--validation", "10", base="small.validation.json")
    assert set(half["fit_ids"]) < set(part["fit_ids"]) and set(half["gate_ids"]) < set(part["gate_ids"])
    assert _made(folder, "other", "--training", "50", "--validation", "30")["fit_ids"] != part["fit_ids"]


def test_a_frozen_part_is_drawn_once(folder, capsys):
    options = ["--training", "50", "--validation", "30"]
    first = _made(folder, "small", *options)
    assert _made(folder, "small", *options) == first
    with pytest.raises(SystemExit):
        _made(folder, "small", "--training", "60", "--validation", "30")
    assert "never replaced" in capsys.readouterr().err
    assert load_split_plan(folder / "small.validation.json") == first


def test_final_digits_can_be_frozen_before_anyone_knows_how_many_the_growth_needs(folder):
    (folder / "read.json").write_text(json.dumps([f"final_{i:03d}" for i in range(50)]))
    whole, unread = "whole.final.json", {f"final_{i:03d}" for i in range(50, 100)}
    frozen = _made(folder, "last", "--final", "20", "--leave-out", str(folder / "read.json"), base=whole)
    assert set(frozen["gate_ids"]) < unread and len(frozen["fit_ids"]) == 200
    # The images that were left out can serve a trial. A policy of the earlier study may read them there.
    trial = _made(folder, "trial", "--final", "10", "--only", str(folder / "read.json"), base=whole)
    assert not set(trial["gate_ids"]) & unread and trial["fit_ids"] == frozen["fit_ids"]
    # Later the same digits go with the training images that the graph and the tree grew on.
    grown = _made(folder, "small", "--training", "50", "--validation", "30")
    ready = _made(folder, "ready", "--final", "20", "--grown-on", str(folder / "small.validation.json"),
                  base="last.final.json")
    assert ready["gate_ids"] == frozen["gate_ids"] and ready["fit_ids"] == grown["fit_ids"]


@pytest.mark.parametrize("options, says", [
    (["--final", "10"], "not a private plan with final images"),
    (["--validation", "10", "--grown-on", "whole.validation.json"], "--grown-on names the training images")])
def test_a_part_keeps_to_the_kind_of_its_base(folder, capsys, options, says):
    with pytest.raises(SystemExit):
        build.main(["--base-plan", str(folder / "whole.validation.json"), "--name", "x", *options])
    assert says in capsys.readouterr().err
