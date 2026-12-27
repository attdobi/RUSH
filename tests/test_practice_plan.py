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


def test_it_learns_from_half_of_the_hard_images_and_looks_again_at_the_rest(folder):  # noqa: F811
    whole = load_split_plan(folder / "whole.validation.json")
    hard, used = whole["fit_ids"][:60], whole["fit_ids"][50:70]
    # A hard image outside the training images is never taken.
    (folder / "hard.json").write_text(json.dumps([*hard, whole["gate_ids"][0]]))
    (folder / "used.json").write_text(json.dumps(used))
    options = ["--hard", str(folder / "hard.json"), "--others", "30", "--leave-out", str(folder / "used.json")]
    plan = _made(folder, "again", *options)
    learn, again = set(plan["fit_ids"]), set(plan["gate_ids"])
    assert learn | (again & set(hard)) == set(hard[:50]) and len(learn) == 25 and len(again) == 55
    ordinary = again - set(hard)
    assert Counter(int(i[-1]) for i in ordinary) == dict.fromkeys(range(10), 3)
    assert not (learn | again) & {*used, *whole["gate_ids"], *whole["validation_ids"]} and ordinary < set(whole["fit_ids"])
    assert plan["leak_checks"] == {"part_of": whole["fingerprint"], "practice_on_training_images": True,
                                   "gate_never_used_before": False}
    assert _made(folder, "again", *options) == plan
    fewer = _made(folder, "fewer", *options, "--hard-images", "20")
    assert fewer["counts"] == {"fit": 10, "gate": 40, "validation": 20}


def test_it_refuses_too_few_hard_images_another_plan_and_a_second_draw(folder, capsys):  # noqa: F811
    whole = load_split_plan(folder / "whole.validation.json")
    (folder / "hard.json").write_text(json.dumps(whole["fit_ids"][:10]))
    options = ["--hard", str(folder / "hard.json"), "--others", "10"]
    _made(folder, "again", *options)
    for more, told in ((["--hard-images", "11"], "10 hard training images are left, not 11"),
                       (["--hard-images", "4"], "never replaced"),
                       (["--base-plan", str(folder / "whole.final.json")], "not a private plan with validation images")):
        with pytest.raises(SystemExit):
            build.main(["--base-plan", str(folder / "whole.validation.json"), "--name", "again", *options, *more])
        assert told in capsys.readouterr().err
