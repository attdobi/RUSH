"""Many writers per step: a pool of questions, ranked on one half of the training images, checked on the other."""
from __future__ import annotations

import json
from collections import Counter

import pytest

from pipeline.experiment import judge_pass
from pipeline.experiment.spend import UsageLog, own_usage
from pipeline.tree import question_pool
from pipeline.tree.answers import FakeRouter
from pipeline.tree.growth import Sample
from tests.test_deeper_growth import AI, GROWN, REAL, _depth
from tests.test_tree_crank import _crank, _world
from tests.test_tree_drafter_fixes import _payload
from tests.test_tree_plain_start import _args, cli

CLASSES = ("a", "b")


# ---- which question goes where ------------------------------------------------------------------


def _members(*truths):
    return [Sample(image_id=f"i{n:02d}", model_id="m", truth=t) for n, t in enumerate(truths)]


def _asked(name, members, yes, leaf="r.y"):
    kind = question_pool.Kind(leaf, "a", "b", ("i00", "i01"))
    return (question_pool.Drafted(name, name, "", kind, 1),
            {name: {s.pair: "yes" if n in yes else "no" for n, s in enumerate(members)}})


def _ranked(branches, *asked, **settings):
    answers = {k: v for _, says in asked for k, v in says.items()}
    places = question_pool.ranked([one for one, _ in asked], branches, answers, classes=CLASSES,
                         **{**dict(min_leaf=1, max_depth=6), **settings})
    return [(p.leaf_id, p.drafted.question_id, p.net, p.then and p.then.question_id) for p in places]


def test_the_question_that_sets_most_images_right_comes_first():
    here = _members(*"aaaaaabbbb")
    good, weak = _asked("good", here, {6, 7, 8, 9}), _asked("weak", here, {5, 6, 7, 8})
    useless = _asked("useless", here, {0, 1})
    assert _ranked({"r.y": ("a", here)}, weak, useless, good) == [
        ("r.y", "good", 4, None), ("r.y", "weak", 2, None)]
    # Tried here before, already on the way to this branch, too deep, too small a branch.
    assert _ranked({"r.y": ("a", here)}, good, weak, skip={("r.y", "good")})[0][1] == "weak"
    assert _ranked({"r.y": ("a", here)}, good, weak, on_path={"r.y": ["good"]})[0][1] == "weak"
    assert not _ranked({"r.y": ("a", here)}, good, max_depth=1)
    assert not _ranked({"r.y": ("a", here)}, good, min_leaf=5)


def test_a_question_counts_only_where_most_images_have_an_answer():
    here = _members(*"aaaaaabbbb")
    one, says = _asked("good", here, {6, 7, 8, 9})
    del says["good"][here[0].pair]
    assert _ranked({"r.y": ("a", here)}, (one, says))[0][2] == 4      # it goes with the larger side
    del says["good"][here[1].pair]
    assert not _ranked({"r.y": ("a", here)}, (one, says))


def test_a_question_that_changes_nothing_alone_is_worth_its_partner():
    here = _members(*"aaaaaaabbb")
    # Yes for the three b's and three a's: that side is a tie and stays a. The partner tells them apart.
    broad, partner = _asked("broad", here, {4, 5, 6, 7, 8, 9}), _asked("partner", here, {0, 1, 2, 3, 7, 8, 9})
    assert _ranked({"r.y": ("a", here)}, broad, partner) == [
        ("r.y", "broad", 3, "partner"), ("r.y", "partner", 3, "broad")]
    assert not _ranked({"r.y": ("a", here)}, broad, partner, max_depth=2)     # no level for the partner


# ---- what a writer sees -------------------------------------------------------------------------


def test_sheets_follow_the_mistakes_and_every_kind_gets_its_turn():
    truth = {**{f"x{n}": "b" for n in range(6)}, **{f"y{n}": "c" for n in range(2)}, "z": "d"}
    kinds = question_pool.kinds_of_mistakes({"r.a": list(truth)}, {"r.a": "a"}, truth)
    assert [(k.true, len(k.mistakes)) for k in kinds] == [("b", 6), ("c", 2)]      # one z shows nothing
    had = Counter()
    first = question_pool.share_out(kinds, 3, had)
    assert [k.true for k in first] == ["b", "b", "b"] and had == {("a", "b"): 3}
    assert [k.true for k in question_pool.share_out(kinds, 2, had)] == ["c", "b"]
    assert question_pool.share_out([], 3, had) == []


def test_a_sheet_shows_right_answers_from_both_branches():
    kind = question_pool.Kind("r.a", "a", "b", tuple(f"x{n}" for n in range(20)))
    right = {"r.a": [f"a{n}" for n in range(30)], "r.b": ["b1", "b2"], "r.c": ["c1"]}
    one = question_pool.sheet(kind, right, {"r.a": "a", "r.b": "b", "r.c": "c"}, seed="1")
    assert len(one.wrong) == len(one.right_here) == question_pool.SHOWN and set(one.right_elsewhere) == {"b1", "b2"}
    assert set(one.shown) == {*one.wrong, *one.right_here, "b1", "b2"}


def test_the_half_to_look_at_never_shares_a_request_with_the_other():
    ids = [f"i{n:03d}" for n in range(95)]
    look = question_pool.half_to_look_at(ids)
    assert len(look) in (45, 50) and all(
        look.issuperset(group) or look.isdisjoint(group) for group in judge_pass.requests_of(ids))


def test_writers_side_by_side_count_their_own_calls():
    from concurrent.futures import ThreadPoolExecutor

    from pipeline.policy_diff import call_and_parse_with_reask

    usage = UsageLog([{"model_id": "before"}])

    def chat(messages, **request):  # noqa: ARG001 - the time limit gives each call a thread of its own
        usage.append({"n": messages[0]["n"]})
        return "{}"

    def write(n):
        used = own_usage(usage)
        for _ in range(20):
            call_and_parse_with_reask(chat, [{"n": n}], parse=json.loads, model_id="fake", reasoning_effort="low")
        return [row["n"] for row in used()]

    with ThreadPoolExecutor(8) as writers:
        assert list(writers.map(write, range(16))) == [[n] * 20 for n in range(16)]


# ---- a run --------------------------------------------------------------------------------------

# The simple question misses every third AI image, for one of two reasons, and flags every tenth real one.
SKIN = "Does the skin look like plastic?"
HANDS = "Does a hand have an extra finger?"
SCREEN = "Is this a photo of a screen?"
NOTHING = "Is there a tree in the background?"
SMALL = dict(GROWN, k_max=12, first_batch_n=None, batch_n=50, writers=3, candidates=3, refine_rounds=2,
             min_mistakes=2)


def _run(tmp_path, offers, usage=None, **settings):
    plan, truth, images = _world(dev=500, locked=15, gate_n=300, fit_n=600)

    def cue(image_id, which):
        n = int(image_id[-3:])
        return {SKIN: truth[image_id] == AI and n % 6 == 0, HANDS: truth[image_id] == AI and n % 6 == 3,
                SCREEN: truth[image_id] == REAL and n % 10 == 0}.get(which, False)

    def says(model, image, question):
        i = image.image_id
        if question.text in (SKIN, HANDS, SCREEN, NOTHING):
            return cue(i, question.text)
        return (truth[i] == AI and int(i[-3:]) % 3 != 0) or cue(i, SCREEN)

    seen = []

    def drafter(messages, **_):
        payload = _payload(messages)
        seen.append(payload)
        if usage is not None:
            usage.append({"model_id": "openai/gpt-6.3-astra-medium", "input_tokens": 1000, "output_tokens": 100})
        wrong = "gen_ai" if payload["leaf"]["current_label"] != "gen_ai" else "not_gen_ai"
        return json.dumps({"candidates": [{"question": q, "rationale": "why"} for q in offers(wrong)]})

    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter, models=["m1"],
                   routers=[FakeRouter("m1", strategy=says)], init_tree=cli.starting_tree(_args())[0],
                   **{**SMALL, **settings})
    crank.drafter_usage = [] if usage is None else usage
    return crank, crank.run(), seen


def test_one_question_a_step_and_stored_ones_need_no_new_writer(tmp_path):
    crank, state, seen = _run(tmp_path, lambda wrong: (
        [SKIN, HANDS, NOTHING] if wrong == "gen_ai" else [SCREEN]))
    steps = state["cycles"][1:]
    kept = [split["chosen"]["question"] for c in steps for split in c["splits"] if split["status"] == "accepted"]
    assert sorted(kept) == sorted([SKIN, HANDS, SCREEN]) and state["summary"]["n_accepted"] == 3
    assert [c["status"] for c in steps[:3]] == ["accepted"] * 3 and _depth(crank.tree) == 3
    # The second question was in the pool. Then only the other kind of mistake was left, and got its writers.
    assert ["pool" in c for c in steps[:3]] == [True, False, True]
    assert [(row["writer"], row["true"]) for c in (steps[0], steps[2]) for row in c["pool"]["sheets"]] == [
        *((n, AI) for n in (1, 2, 3)), *((n, REAL) for n in (1, 2, 3))]
    assert {row["question"]: row["status"] for row in state["pool"]} == {
        SKIN: "kept", HANDS: "kept", SCREEN: "kept", NOTHING: "ranked"}
    row = next(r for r in state["pool"] if r["question"] == SKIN)
    assert row["net"] > 0 and row["tried"][-1]["outcome"] == "kept" and row["true"] == AI
    # Nothing is left to fix, so growth ends and says so.
    assert "no branch above the limit of 6 questions held two lasting mistakes" in state["growth_stopped"]
    assert len(steps) == 4 and state["status"] == "completed"


def test_writers_see_one_half_and_the_check_uses_the_other(tmp_path):
    crank, state, seen = _run(tmp_path, lambda wrong: [SKIN, HANDS] if wrong == "gen_ai" else [SCREEN], k_max=1)
    sheets = state["cycles"][1]["pool"]["sheets"]
    shown = {i for row in sheets for key in ("wrong_ids", "right_ids", "right_elsewhere_ids") for i in row[key]}
    assert shown and shown <= crank._look and len(crank._look) * 2 == len(crank._seen)
    (split,) = state["cycles"][1]["splits"]
    assert split["n_samples"] == sum(
        i not in crank._look for i in crank._seen
        if crank.base_tree.decide(crank.store.answers_for(crank.images[i].key, "m1")).leaf_id == split["leaf_id"])
    check = split["candidates"][0]["extra"]["training_check"]
    assert check["pass"] and check["chance_level"] == .05
    # The writer gets its kind of mistake, right answers of the same branch, and right answers for the true label.
    packet = seen[0]
    assert {row["truth"] for row in packet["right_answers_elsewhere"]["examples"]} == {sheets[0]["true"]}
    assert Counter(e["truth"] for e in packet["examples"]) == {AI: 8, REAL: 8}
    assert [p["writer"] for p in sorted(seen, key=lambda p: p["writer"])] == [1, 2, 3]


def test_growth_ends_after_three_rounds_without_a_kept_question(tmp_path):
    offers = iter(f"Is there a tree of kind {n}?" for n in range(10_000))
    _, state, seen = _run(tmp_path, lambda wrong: [next(offers)])
    assert len(state["cycles"][1:]) == 3 and len(seen) == 9 and not state["n_accepted"]
    assert state["growth_stopped"] == ("Growth ended in iteration 3: 3 rounds of 3 writers in a row gave no "
                                       "question that was kept.")
    # The next writers learn how the earlier questions of their kind split the branch.
    assert "previous_attempts" not in seen[0] and seen[-1]["previous_attempts"][0]["net"] == 0


def test_what_the_writers_cost_is_on_record(tmp_path):
    from pipeline.providers.pricing import compute_call_cost

    _, state, seen = _run(tmp_path, lambda wrong: [SKIN], usage=UsageLog(), k_max=1)
    (row,) = [row for row in state["spend"]["rows"] if row["role"] == "drafter"]
    one = compute_call_cost("openai/gpt-6.3-astra-medium", 1000, 100, image_count=0)
    assert (row["calls"], row["input_tokens"], row["output_tokens"]) == (3, 3000, 300) and len(seen) == 3
    assert one > 0 and row["cost_usd"] == pytest.approx(3 * one) == state["cost_usd_total"]


def test_a_round_in_which_every_writer_fails_stops_the_run(tmp_path):
    def broken(wrong):
        raise RuntimeError("You exceeded your current quota")

    _, state, _ = _run(tmp_path, broken)
    assert state["status"] != "completed" and "all 3 writers failed" in state["error"]
    assert "exceeded your current quota" in state["error"]


@pytest.mark.parametrize("settings, message", [
    (dict(screen_alpha=1.0, min_mistakes=1, waiting_questions=False), "writers"),
    (dict(every_branch=True), "writers"), (dict(redraft_images=2), "writers"),
])
def test_settings_that_do_not_fit_the_pool_are_refused(tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, lambda wrong: [], **settings)
