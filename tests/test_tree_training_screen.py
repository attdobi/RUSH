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
# Refused: the readers see a smaller copy of the image.
FILE_CUE = "Does the photo have a low resolution?"


def _study(tmp_path, *rounds, **settings):
    """A judge that misses every third AI image under the simple question."""
    plan, truth, images = _world(dev=60, gate_n=60, fit_n=60)
    tree = cli.starting_tree(_args())[0]

    def answer(model, image, question):
        n, ai = int(image.image_id[-3:]), truth[image.image_id] == "gen_ai"
        if question.text == BROAD:
            return ai or n % 5 == 0
        return ai if question.text == NARROW else ai and n % 3 != 0

    drafter = settings.pop("drafter", None) or _drafter_sequence(*rounds)
    loader = settings.pop("image_loader", None)
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter,
                   models=["m1"], routers=[FakeRouter("m1", strategy=answer)], init_tree=tree,
                   k_max=1, batch_n=60, candidates=1, carry_over=0, drafter_feedback="on",
                   examples_mode="contrast", **settings)
    crank.image_loader = loader
    return crank, crank.run(), getattr(drafter, "seen", None)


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


@pytest.mark.parametrize("screen, drafts", [("on", 1), ("off", 3)])
def test_a_paired_tree_stops_at_its_first_question_that_passes(tmp_path, screen, drafts):
    _, state, seen = _study(tmp_path, (NARROW,), (BROAD,), refine_rounds=2, training_screen=screen)
    assert len(seen) == drafts and state["n_accepted"] == 1
    assert state["cycles"][1]["splits"][0]["chosen"]["question"] == NARROW


def test_a_question_refused_for_its_wording_is_asked_again_and_uses_no_draft(tmp_path):
    _, state, seen = _study(tmp_path, (FILE_CUE,), (NARROW,), training_screen="on")
    (split,) = state["cycles"][1]["splits"]
    assert split["chosen"]["question"] == NARROW and state["n_accepted"] == 1
    (refused,) = split["rejected_questions"]
    assert refused["question"] == FILE_CUE and "'resolution'" in refused["reason"]
    # Two calls for one draft. The second one names the word.
    assert len(split["drafter"]) == 1 and len(seen) == 2
    assert refused["reason"] in str(seen[1][-1]["content"])


def test_three_refused_replies_use_one_draft_and_the_next_one_learns_why(tmp_path):
    _, state, seen = _study(tmp_path, *[(FILE_CUE,)] * 3, (NARROW,), refine_rounds=1,
                            training_screen="on")
    (split,) = state["cycles"][1]["splits"]
    assert len(split["drafter"]) == 2 and state["n_accepted"] == 1
    told = _payload(seen[3])["previous_attempts"]
    assert {row["question"] for row in told} == {FILE_CUE} and "'resolution'" in told[0]["failed"]


def test_the_drafter_sees_the_images_its_question_broke(tmp_path):
    crank, state, seen = _study(tmp_path, (BROAD,), (NARROW,), refine_rounds=1, training_screen="on",
                                redraft_images=3, drafter_context="text_and_images",
                                image_loader=lambda i: {"b64": "aGk=", "mime": "image/png"})
    (split,) = state["cycles"][1]["splits"]
    (ids,) = split["counterexample_ids"]
    assert len(ids) == 3 and not set(ids) & set(split["example_ids"])
    assert set(ids) <= set(split["candidates"][0]["extra"]["training_check"]["bad_ids"])
    told = _payload(seen[1])["broken_examples"]
    assert [(row["image_id"], row["broken_by"]) for row in told] == [(i, BROAD) for i in ids]
    assert "broken_examples" not in _payload(seen[0])
    pictures = [sum(part.get("type") != "text" for part in m[1]["content"]) for m in seen]
    assert pictures == [len(split["example_ids"]), len(split["example_ids"]) + 3]


def test_the_drafters_effort_is_part_of_the_run(tmp_path):
    asked = []

    def chat(messages, **settings):
        asked.append(settings)
        return json.dumps({"candidates": [{"question": NARROW}]})

    for effort in (None, "high"):
        _, state, _ = _study(tmp_path / str(effort), drafter=chat, training_screen="on",
                             drafter_effort=effort)
        assert state["config"]["drafter_effort"] == effort
    assert "reasoning_effort_override" not in asked[0]
    assert asked[1]["reasoning_effort_override"] == "high"


def test_only_known_settings_are_accepted(tmp_path):
    with pytest.raises(ValueError, match="training_screen"):
        _study(tmp_path, (BROAD,), training_screen="yes")
    with pytest.raises(ValueError, match="redraft_images"):
        _study(tmp_path, (BROAD,), redraft_images=2)
