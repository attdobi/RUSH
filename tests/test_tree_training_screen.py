"""The training check a graph draft must pass before the gate, in the tree arm."""
import json

import pytest

from pipeline.tree.answers import FakeRouter
from tests.test_tree_crank import _crank, _drafter_sequence, _world
from tests.test_tree_drafter_fixes import _payload
from tests.test_tree_plain_start import _args, cli

# Both catch every AI image that the simple question misses.
BROAD = "Do the shadows fall in more than one direction?"    # and 1 real image in 5
NARROW = "Do two shadows of one object cross?"


def _study(tmp_path, *rounds, **settings):
    """A judge that misses every third AI image under the simple question."""
    plan, truth, images = _world(dev=60, gate_n=60, fit_n=60)
    tree = cli.starting_tree(_args())[0]

    def answer(model, image, question):
        n, ai = int(image.image_id[-3:]), truth[image.image_id] == "gen_ai"
        if question.text == BROAD:
            return ai or n % 5 == 0
        return ai if question.text == NARROW else ai and n % 3 != 0

    drafter = _drafter_sequence(*rounds)
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter,
                   models=["m1"], routers=[FakeRouter("m1", strategy=answer)], init_tree=tree,
                   k_max=1, batch_n=60, candidates=1, carry_over=0, drafter_feedback="on",
                   examples_mode="contrast", **settings)
    return crank, crank.run(), drafter.seen


def test_the_next_draft_learns_why_a_broad_question_failed(tmp_path):
    crank, state, seen = _study(tmp_path, (BROAD,), (NARROW,), refine_rounds=1,
                                training_screen="on")
    (split,) = state["cycles"][1]["splits"]
    broad, narrow = split["candidates"]
    assert not broad["valid"] and broad["reject_reason"].startswith("training check: FPR")
    assert narrow["valid"] and split["chosen"]["question"] == NARROW
    assert split["status"] == "accepted" and state["n_accepted"] == 1
    first, second = map(_payload, seen)
    assert "training_check" in first["gate_context"] and "previous_attempts" not in first
    (tried,) = second["previous_attempts"]
    check = tried["training_check"]
    full = broad["extra"]["training_check"]
    assert not check["pass"] and check["fpr_after"] == full["fpr_after"] > .1
    assert check["flips_good"] > check["flips_bad"] == len(full["bad_ids"]) > 0
    # The drafter reads ids of the images it was shown, never of validation images.
    assert set(check["good_ids"]) | set(check["bad_ids"]) <= set(split["example_ids"])
    assert not set(crank.gate_ids) & set(json.dumps([first, second]).split('"'))


@pytest.mark.parametrize("screen", ["on", "off"])
def test_a_broad_question_does_not_reach_the_gate(tmp_path, screen):
    crank, state, _ = _study(tmp_path, (BROAD,), training_screen=screen)
    (split,) = state["cycles"][1]["splits"]
    assert state["n_accepted"] == 0
    # The baseline reads 60 validation images. Only a gate reading adds calls.
    looks = state["cycles"][1]["ledger"].get("gate", {}).get("calls", 0)
    if screen == "on":
        assert split["status"] == "no_valid_split" and "gate" not in split and not looks
    else:
        assert not split["gate"]["metric_pass"] and looks
        assert "training_check" not in split["candidates"][0]["extra"]


def test_only_a_known_setting_is_accepted(tmp_path):
    with pytest.raises(ValueError, match="training_screen"):
        _study(tmp_path, (BROAD,), training_screen="yes")
