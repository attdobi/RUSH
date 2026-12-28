"""A practice set for a second look. It takes training images only."""
from collections import Counter
import json

import pytest

from pipeline.experiment.split_plan import load_split_plan
from pipeline.manifest import load_records
from scripts import build_practice_plan as build
from tests.test_plan_part import folder  # noqa: F401


def _made(folder, name="again", *options):  # noqa: F811
    assert build.main(["--base-plan", str(folder / "whole.validation.json"), "--name", name, *options]) == 0
    return load_split_plan(folder / f"{name}.validation.json", load_records(folder / "m.jsonl"))


def test_it_draws_two_even_halves_of_training_images_that_are_not_left_out(folder):  # noqa: F811
    whole = load_split_plan(folder / "whole.validation.json")
    (folder / "used.json").write_text(json.dumps(whole["fit_ids"][:20]))
    options = ["--images", "40", "--leave-out", str(folder / "used.json")]
    plan = _made(folder, "again", *options)
    halves = set(plan["fit_ids"]), set(plan["gate_ids"])
    assert not halves[0] & halves[1] and halves[0] | halves[1] <= set(whole["fit_ids"][20:])
    assert [Counter(int(i[-1]) for i in half) for half in halves] == [dict.fromkeys(range(10), 2)] * 2
    assert plan["counts"] == {"fit": 20, "gate": 20, "validation": 20}
    assert plan["leak_checks"] == {"part_of": whole["fingerprint"], "practice_on_training_images": True,
                                   "gate_never_used_before": False}
    assert _made(folder, "again", *options) == plan
    # A plan can be left out as a whole, beside a list.
    other = _made(folder, "other", *options, "--leave-out", str(folder / "again.validation.json"))
    assert not {*other["fit_ids"], *other["gate_ids"]} & (halves[0] | halves[1] | set(whole["fit_ids"][:20]))


def test_it_refuses_too_many_images_another_plan_and_a_second_draw(folder, capsys):  # noqa: F811
    _made(folder, "again", "--images", "40")
    for more, told in ((["--images", "9999"], "cannot draw 9999 items"), (["--images", "20"], "never replaced"),
                       (["--images", "40", "--base-plan", str(folder / "whole.final.json")],
                        "not a private plan with validation images")):
        with pytest.raises(SystemExit):
            build.main(["--base-plan", str(folder / "whole.validation.json"), "--name", "again", *more])
        assert told in capsys.readouterr().err
