"""Many writers per step: a pool of questions, ranked on one half of the training images, checked on the other."""
from __future__ import annotations

import json
from collections import Counter

import pytest

from pipeline.experiment import judge_pass
from pipeline.experiment.spend import UsageLog, own_usage
from pipeline.providers.kg_label import BY_EXAMPLE
from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.tree import first_answer, question_pool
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


def _ranked(branches, *asked, refused=(), **settings):
    answers = {k: v for _, says in asked for k, v in says.items()}
    settings["refused"] = {(leaf, frozenset(ids)): net for leaf, ids, net in refused}
    places = question_pool.ranked([one for one, _ in asked], branches, answers, classes=CLASSES,
                         **{**dict(min_leaf=1, max_depth=6), **settings})
    return [(p.leaf_id, p.drafted.question_id, p.net, p.then and (p.then.question_id, p.side)) for p in places]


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
        ("r.y", "broad", 3, ("partner", "yes")), ("r.y", "partner", 3, ("broad", "yes"))]
    assert not _ranked({"r.y": ("a", here)}, broad, partner, max_depth=2)     # no level for the partner


def test_every_pair_of_questions_is_tried():
    # Twenty questions separate the labels better than the last two. Only those two fit together.
    here = _members(*"a" * 30, *"b" * 10)
    better = [_asked(f"q{n:02d}", here, {*range(n, n + 6), *range(36, 40)}) for n in range(20)]
    weak, partner = _asked("weak", here, {*range(15), *range(30, 36)}), _asked("partner", here, {*range(15, 40)})
    best = _ranked({"r.y": ("a", here)}, *better, weak, partner)
    assert sorted(best[:2]) == [("r.y", "partner", 6, ("weak", "yes")), ("r.y", "weak", 6, ("partner", "yes"))]
    assert best[2][2] == 4 and len(best) == 22


def test_a_refused_question_does_not_come_back_below_one_that_adds_nothing():
    here = _members(*"a" * 12, *"b" * 6)
    good = _asked("good", here, {*range(3), *range(12, 18)})             # six right, three wrong
    idle = _asked("idle", here, {*range(6), *range(12, 18)})             # keeps all that "good" changes together
    apart = _asked("apart", here, {*range(6, 12), *range(12, 18)})       # leaves out the three wrong ones
    assert _ranked({"r.y": ("a", here)}, good, idle)[0] == ("r.y", "good", 3, None)
    tried = dict(skip={("r.y", "good")}, refused=[("r.y", ["good"], 3)])
    assert not _ranked({"r.y": ("a", here)}, good, idle, **tried)
    # Below a question that takes out what it broke, it is another change.
    assert _ranked({"r.y": ("a", here)}, good, apart, **tried, min_more=3) == [("r.y", "apart", 6, ("good", "yes"))]
    assert not _ranked({"r.y": ("a", here)}, good, apart, **tried, min_more=4)
    # The same holds further down the tree.
    below = _members(*"a" * 9, *"b" * 6)
    again = _asked("good", below, {*range(9, 15)})
    assert not _ranked({"r.y.n": ("a", below)}, again, refused=[("r.y", ["good"], 4)], min_more=3)
    assert _ranked({"r.y.n": ("a", below)}, again, refused=[("r.y", ["good"], 3)], min_more=3)[0][2] == 6


def test_a_refused_pair_does_not_come_back_in_reverse_order():
    here = _members(*"aaaaaaabbb")
    pair = _asked("broad", here, {4, 5, 6, 7, 8, 9}), _asked("partner", here, {0, 1, 2, 3, 7, 8, 9})
    second = "r.y", ["partner"], 3
    assert _ranked({"r.y": ("a", here)}, *pair, skip={("r.y", "broad")}, refused=[second]) == [
        ("r.y", "partner", 3, ("broad", "yes"))]
    assert not _ranked({"r.y": ("a", here)}, *pair, skip={("r.y", "broad")},
                       refused=[second, ("r.y", ["partner", "broad"], 3)])


def test_a_place_says_what_yes_and_no_predict():
    here = _members(*"aaaaaaabbb")
    broad, partner = _asked("broad", here, {4, 5, 6, 7, 8, 9}), _asked("partner", here, {0, 1, 2, 3, 7, 8, 9})
    good = _asked("good", here, {0, 1, 2, 3, 4, 5, 6})
    for asked, gives in (((broad, partner), ("b", "a")), ((good,), ("a", "b"))):
        answers = {k: v for _, says in asked for k, v in says.items()}
        assert question_pool.ranked([one for one, _ in asked], {"r.y": ("a", here)}, answers, classes=CLASSES,
                                    min_leaf=1, max_depth=6)[0].gives == gives


# ---- building on an earlier question -------------------------------------------------------------


def test_a_writer_can_build_on_the_side_of_an_earlier_question_where_mistakes_pile_up():
    here = _members(*"a" * 30, *"b" * 6)
    wrong, right = [f"i{n:02d}" for n in range(30, 36)], [f"i{n:02d}" for n in range(30)]
    kind = question_pool.Kind("r.y", "a", "b", tuple(wrong))
    # Yes for five of the six mistakes and ten right images. The other two questions tell nothing apart.
    broad, no = _asked("broad", here, {*range(10), *range(30, 35)}), _asked("none", here, set())
    even = _asked("even", here, set(range(0, 36, 2)))
    second = _asked("second", here, set(range(36)) - {*range(18, 24), *range(32, 36)})
    answers = {k: v for _, says in (broad, no, even, second) for k, v in says.items()}

    def found(turn, *asked, right=right):
        return question_pool.to_build_on([one for one, _ in asked], kind, right, here, answers,
                                         classes=CLASSES, turn=turn)

    one, answer, mistakes, others = found(0, no, even, broad, second)
    assert (one.question_id, answer) == ("broad", "yes")
    assert mistakes == wrong[:5] and others == right[:10]
    one, answer, mistakes, others = found(1, no, even, broad, second)      # the next writer gets the next best
    assert (one.question_id, answer, mistakes, others) == ("second", "no", wrong[2:], right[18:24])
    assert found(2, broad, second)[0].question_id == "broad"
    # A side must do better than the whole branch, and hold right images to compare with.
    assert found(0, no, even) is None and found(0, broad, right=[]) is None
    sheet = question_pool.sheet(kind, {"r.y": right}, {"r.y": "a"}, seed="1", wrong=mistakes, right_here=others,
                                below=(one, answer))
    assert set(sheet.wrong) == set(mistakes) and set(sheet.right_here) == set(others)
    assert sheet.below == (one, "no")


# ---- what a writer sees -------------------------------------------------------------------------


def test_sheets_follow_the_mistakes_and_every_kind_gets_its_turn():
    truth = {**{f"x{n}": "b" for n in range(6)}, **{f"y{n}": "c" for n in range(2)}, "z": "d"}
    kinds = question_pool.kinds_of_mistakes({"r.a": list(truth)}, {"r.a": "a"}, truth)
    assert [(k.true, len(k.mistakes)) for k in kinds] == [("b", 6), ("c", 2)]      # one z shows nothing
    had = Counter()

    def shared(n):
        return [(kind.true, turn) for kind, turn in question_pool.share_out(kinds, n, had)]

    # Every other sheet of a pair of labels builds on the finds of earlier writers, the best one first.
    assert shared(3) == [("b", None), ("b", 0), ("b", None)] and had == {("a", "b"): 3}
    assert shared(2) == [("c", None), ("b", 0)]
    assert shared(6) == [("b", None), ("b", 1 - 1), ("c", 0), ("b", None), ("b", 1), ("b", None)]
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
# Of the images called real, all missed AI images and every other real one are round. Of the round
# ones, only the missed AI images are red.
ROUND = "Is there a round object in the photo?"
RED = "Is there a red object in the photo?"
# Neither tells the missed AI images from the real ones alone. Both answers yes, or both no, does.
LEFT = "Does the person look to the left?"
WARM = "Is the light in the photo warm?"
CUES = (SKIN, HANDS, SCREEN, NOTHING, ROUND, RED, LEFT, WARM)


def chance(n, ai):  # noqa: ARG001 - an answer that has nothing to do with the label
    return n % 7 < 3


SMALL = dict(GROWN, k_max=12, first_batch_n=None, batch_n=50, writers=3, candidates=3, refine_rounds=2,
             min_mistakes=2)


def _run(tmp_path, offers, usage=None, by_sheet=False, other_half=None, notes=(), sure=None, second=None, **settings):
    """``other_half`` holds other answers to some questions, for the images that no writer sees.

    ``sure`` gives the chance of yes for the simple question, from the answer and whether it is an AI image.
    ``second`` gives the one of a second reader, from the number of the image and whether it is an AI image.
    """
    plan, truth, images = _world(dev=500, locked=15, gate_n=300, fit_n=600)

    def cue(image_id, which):
        n, ai = int(image_id[-3:]), truth[image_id] == AI
        if which in (other_half or {}) and image_id not in crank._look:
            return other_half[which](n, ai)
        return {SKIN: ai and n % 6 == 0, HANDS: ai and n % 6 == 3, SCREEN: not ai and n % 10 == 0,
                ROUND: n % 2 == 0 or ai and n % 3 == 0, RED: ai or n % 2 == 1, LEFT: n % 2 == 0,
                WARM: (n % 2 == 0) == (ai and n % 3 == 0)}.get(which, False)

    def says(model, image, question):
        i = image.image_id
        if question.text in CUES:
            return cue(i, question.text)
        assert question.question_id not in crank._settled, "nobody has to be asked this"
        yes = (truth[i] == AI and int(i[-3:]) % 3 != 0) or cue(i, SCREEN)
        return sure(yes, truth[i] == AI) if sure and question.text not in offered else yes

    seen, offered = [], set()

    def drafter(messages, **_):
        payload = _payload(messages)
        seen.append(payload)
        if usage is not None:
            usage.append({"model_id": "openai/gpt-6.3-astra-medium", "input_tokens": 1000, "output_tokens": 100})
        wrong = "gen_ai" if payload["leaf"]["current_label"] != "gen_ai" else "not_gen_ai"
        questions = offers(payload if by_sheet else wrong)
        offered.update(questions)
        return json.dumps({"candidates": [{"question": q, "rationale": "why"} for q in questions]})

    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter, models=["m1"],
                   routers=[FakeRouter("m1", strategy=says)], init_tree=cli.starting_tree(_args())[0],
                   **({"second_reader": first_answer.SecondReader("anthropic/claude-opus-5-6-low", GENAI_BINARY, {
                       i: ("yes" if p >= .5 else "no", p, None) for i in truth
                       for p in (second(int(i[-3:]), truth[i] == AI),)})} if second else {}),
                   **{**SMALL, **settings})
    crank.drafter_usage = [] if usage is None else usage
    crank.notes.update(notes)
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


def test_with_one_image_per_request_a_new_question_is_asked_at_its_own_branch_only(tmp_path):
    for shape, asked_at in (("branch", {"r.y", "r.n"}), ("alone", {"r.n"})):
        crank, state, _ = _run(tmp_path / shape, lambda wrong: [SKIN] if wrong == "gen_ai" else [], k_max=1,
                               question_shape=shape, short_answers=True)
        row = next(r for r in state["pool"] if r["question"] == SKIN)
        assert row["leaf_id"] == "r.n" and row["net"] > 0, state.get("error")
        first = {i: crank.base_tree.decide(crank.store.answers_for(crank.images[i].key, "m1")).leaf_id
                 for i, _ in crank._pool_says[row["question_id"]]}
        assert set(first.values()) == asked_at and first.keys() <= crank._look


def test_a_writer_below_a_graph_sees_the_rules_behind_the_first_answer(tmp_path):
    graph = {"record": "exp-20261223T000000-aaaaaa", "version": "v9.1", "rules": ["Favor 8 for two loops."]}
    for notes, rules in (({}, None), ({"start_policy": graph}, graph["rules"])):
        _, state, seen = _run(tmp_path / str(len(notes)), lambda wrong: [SKIN], k_max=1, notes=notes)
        told = seen[0]["gate_context"].get("rules_behind_the_first_answer")
        assert (told and told["rules"]) == rules and state["notes"].get("start_policy") == notes.get("start_policy")
        assert "labeled_pictures" not in (told or {})
    # A rule that only shows has no words for a writer. It hears how many pictures of which label there were.
    shows = {**graph, "rules": [BY_EXAMPLE, *graph["rules"], BY_EXAMPLE], "example_pictures": {"2": 3, "8": 1}}
    _, _, seen = _run(tmp_path / "shows", lambda wrong: [SKIN], k_max=1, notes={"start_policy": shows})
    told = seen[0]["gate_context"]["rules_behind_the_first_answer"]
    assert told["rules"] == graph["rules"] and told["labeled_pictures"]["by_label"] == {"2": 3, "8": 1}


def test_two_questions_that_only_help_together_are_checked_as_one_change(tmp_path):
    crank, state, _ = _run(tmp_path, lambda wrong: [LEFT, WARM] if wrong == "gen_ai" else [], k_max=1)
    (split,) = state["cycles"][1]["splits"]
    first, second = split["learned"]
    assert split["status"] == "accepted" and {first["question"], second["question"]} == {LEFT, WARM}
    assert first["accepted"] and second["accepted"] and (first["yes_label"], first["no_label"]) == (REAL, REAL)
    # The second one comes below an answer of the first. Its check is the check of both.
    after = split["from_pool"]["after"]
    assert (after["question"], after["leaf_id"]) == (first["question"], first["leaf_id"])
    assert split["leaf_id"] == f"{first['leaf_id']}.{after['answer'][0]}" and _depth(crank.tree) == 3
    flips = split["candidates"][0]["extra"]["training_check"]
    assert flips["pass"] and flips["flips_good"] > 20 and not flips["flips_bad"]
    assert {row["question"]: row["status"] for row in state["pool"]} == {LEFT: "kept", WARM: "kept"}
    assert state["n_accepted"] == 1 and not crank._waiting


def test_a_pair_that_fails_its_check_leaves_nothing_in_the_tree(tmp_path):
    crank, state, _ = _run(tmp_path, lambda wrong: [LEFT, WARM] if wrong == "gen_ai" else [], k_max=1,
                           other_half={LEFT: chance, WARM: chance})
    splits = state["cycles"][1]["splits"]
    assert not state["n_accepted"] and crank.working.questions() == crank.base_tree.questions()
    # The first question is then looked at alone. It tells the labels apart no better than chance.
    assert "after" in splits[0]["from_pool"] and "after" not in splits[1]["from_pool"]
    row = next(r for r in state["pool"] if r["question_id"] == splits[1]["from_pool"]["question_id"])
    assert [one["outcome"] for one in row["tried"]][:2] == ["refused with a second question", "refused in training"]


def test_a_refused_question_is_not_checked_again_below_others(tmp_path):
    # LEFT tells nothing apart, but all images with SKIN are among its yes answers.
    crank, state, _ = _run(tmp_path, lambda wrong: [SKIN, LEFT, SCREEN], k_max=3, other_half={SKIN: chance})
    ids = {row["question"]: row["question_id"] for row in state["pool"]}
    checked = [split["from_pool"]["question_id"] for c in state["cycles"][1:] for split in c["splits"]]
    assert checked.count(ids[SKIN]) == 1
    (at,) = [key for key in crank._pool_refused if key[1] == {ids[SKIN]}]
    assert crank._pool_refused[at] >= SMALL.get("pool_min_net", 3)


def test_the_other_half_does_not_choose_what_an_answer_means(tmp_path):
    # There, no instead of yes marks the missed AI images. That is no proof of what the first half said.
    crank, state, _ = _run(tmp_path, lambda wrong: [SKIN] if wrong == "gen_ai" else [], k_max=1,
                           other_half={SKIN: lambda n, ai: not (ai and n % 3 == 0)})
    (split,) = state["cycles"][1]["splits"]
    (row,) = split["candidates"]
    assert split["status"] == "no_valid_split" and (row["yes_label"], row["no_label"]) == (AI, REAL)
    check = row["extra"]["training_check"]
    assert check["flips_bad"] > check["flips_good"] == 0 and not state["n_accepted"]


def test_a_pair_is_checked_even_if_its_first_question_would_change_answers_there(tmp_path):
    crank, state, _ = _run(tmp_path, lambda wrong: [LEFT, WARM] if wrong == "gen_ai" else [], k_max=1,
                           other_half={WARM: lambda n, ai: ai and n % 3 == 0 or n % 10 == 1})
    (split,) = state["cycles"][1]["splits"]
    first, second = split["learned"]
    assert (first["question"], second["question"]) == (WARM, LEFT) and split["status"] == "accepted"
    assert (first["yes_label"], first["no_label"]) == (REAL, REAL)


def test_a_refusal_counts_against_the_question_that_was_checked(tmp_path):
    # On the other half nothing has WARM, so the pair cannot be checked. LEFT is as good as before.
    crank, state, _ = _run(tmp_path, lambda wrong: [LEFT, WARM] if wrong == "gen_ai" else [], k_max=1,
                           refine_rounds=0, other_half={WARM: lambda n, ai: False})
    ids = {row["question"]: row["question_id"] for row in state["pool"]}
    (split,) = state["cycles"][1]["splits"]
    assert split["from_pool"]["question_id"] == ids[WARM] and split["status"] == "no_valid_split"
    assert [asked for _, asked in crank._pool_refused] == [{ids[WARM]}]


def test_a_refused_pair_counts_in_both_orders(tmp_path):
    crank, state, _ = _run(tmp_path, lambda wrong: [LEFT, WARM] if wrong == "gen_ai" else [], k_max=1,
                           refine_rounds=0, other_half={LEFT: chance, WARM: chance})
    ids = {row["question"]: row["question_id"] for row in state["pool"]}
    second = state["cycles"][1]["splits"][0]["from_pool"]["question_id"]
    assert {asked for _, asked in crank._pool_refused} == {frozenset([second]), frozenset(ids.values())}


def test_a_later_writer_gets_the_images_on_one_side_of_an_earlier_question(tmp_path):
    def offers(payload):
        if payload["leaf"]["current_label"] != REAL:
            return []
        return [RED] if any(step["step"] == "candidate" for step in payload["leaf"]["path"]) else [ROUND]

    crank, state, seen = _run(tmp_path, offers, by_sheet=True, k_max=3)
    steps = state["cycles"][1:]
    building = [p for p in seen if p["leaf"]["path"][-1]["step"] == "candidate"]
    # In the first round there is nothing to build on. ROUND is stored, because alone it changes no answer.
    assert building and {p["cycle_k"] for p in building} == {2} and not steps[0]["splits"]
    last = building[0]["leaf"]["path"][-1]
    assert (last["question"], last["answer"]) == (ROUND, "yes") and "not in the tree yet" in last["note"]
    ids = {i: int(i[-3:]) for i in (e["image_id"] for e in building[0]["examples"])}
    assert len(ids) == 16 and all(n % 3 == 0 or n % 2 == 0 for n in ids.values())
    assert sum(building[0]["leaf"]["class_counts"].values()) < sum(seen[0]["leaf"]["class_counts"].values())
    # The question is stored with the one it was written below, and both go into the tree together.
    below = {"question_id": next(r["question_id"] for r in state["pool"] if r["question"] == ROUND), "answer": "yes"}
    assert [row["below"] for row in state["pool"]] == [None, below]
    assert below in [row["below"] for row in steps[1]["pool"]["sheets"]]
    assert steps[1]["status"] == "accepted" and {ROUND, RED} <= set(crank.tree.questions().values())


def test_after_refusals_the_other_branches_get_their_turn(tmp_path):
    crank, *_ = _run(tmp_path, lambda wrong: [NOTHING], k_max=1)
    here = _members(*"aaaaaabbbb")
    best, other = _asked("best", here, {6, 7, 8, 9}), _asked("other", here, {6, 7, 8})
    places = [question_pool.Place("r.y", best[0], 4, 1.0), question_pool.Place("r.n", other[0], 3, 1.0)]
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(question_pool, "ranked", lambda *_, **__: places)
        assert crank._best_place({}).leaf_id == "r.y"
        crank._refusals["r.y"] = 1
        assert crank._best_place({}).leaf_id == "r.n"
        crank._refusals["r.n"] = 1
        assert crank._best_place({}).leaf_id == "r.y"


def test_only_so_many_questions_wait_on_the_way_to_a_branch(tmp_path, monkeypatch):
    crank, *_ = _run(tmp_path, lambda wrong: [NOTHING], k_max=1)
    one, said = next(iter(crank._pool.values())), []
    monkeypatch.setattr(crank, "_evaluate", lambda *_, may_wait, **__: said.append(may_wait) or ([], []))
    monkeypatch.setattr(question_pool, "MAX_WAITING", 1)
    for crank._waiting in ({}, {"r.y": 1}, {"r": 1}):
        crank._try_question(question_pool.Place("r.n", one, 3, 1.0), [], k=1, j=0)
    assert said == [True, True, False]


def test_growth_ends_after_five_rounds_without_a_kept_question(tmp_path):
    offers = iter(f"Is there a tree of kind {n}?" for n in range(10_000))
    _, state, seen = _run(tmp_path, lambda wrong: [next(offers)])
    assert len(state["cycles"][1:]) == 5 and len(seen) == 15 and not state["n_accepted"]
    assert state["growth_stopped"] == ("Growth ended in iteration 5: 5 rounds of 3 writers in a row gave no "
                                       "question that was kept.")
    # The next writers learn how the earlier questions of their kind split the branch.
    assert "previous_attempts" not in seen[0] and seen[-1]["previous_attempts"][0]["net"] == 0


@pytest.mark.parametrize("together", [1, 10])
def test_how_sure_the_first_answer_was_splits_a_branch_without_a_call(tmp_path, together):
    # Every missed AI image was a guess. The judge was sure of all other answers.
    crank, state, seen = _run(
        tmp_path, lambda wrong: [NOTHING], sure=lambda yes, ai: .95 if yes else .35 if ai else .05,
        split_on_confidence=True, idle_rounds=1, question_shape="alone", short_answers=True,
        root_per_request=together)
    (kept,) = [split for c in state["cycles"][1:] for split in c.get("splits", ()) if split["status"] == "accepted"]
    assert (kept["leaf_id"], kept["chosen"]["question"]) == ("r.n", first_answer.QUESTIONS[1])
    assert [crank.tree.node(f"r.n.{branch}").label for branch in "yn"] == [REAL, AI]
    # The program tries every number before it calls a writer. 60% would change nothing.
    assert [(row["question"], row["net"] > 0) for row in state["pool"][:4]] == list(
        zip(first_answer.QUESTIONS, (False, True, True, True)))
    assert ["pool" in c for c in state["cycles"][1:]] == [False, True] and len(seen) == 3
    # Images that shared the request of their first answer count once.
    flips = kept["gate"]["flips"]
    assert flips["good"] == 45 and (flips["requests"] == 45) is (together == 1)
    assert state["growth_stopped"] == ("Growth ended in iteration 2: 1 round of 3 writers in a row gave no "
                                       "question that was kept.")


def test_a_second_reader_is_asked_once_no_free_question_is_left(tmp_path):
    """The judge misses every third AI image and is sure of every answer. The second reader knows them all."""
    settings = dict(sure=lambda yes, ai: .95 if yes else .05, question_shape="alone", short_answers=True,
                    root_per_request=1, split_on_confidence=True, idle_rounds=0)
    crank, state, seen = _run(tmp_path / "sure", lambda wrong: [NOTHING], second=lambda n, ai: .9 if ai else .1, **settings)
    fifty, *_ = crank._settled.questions_about_second
    kept = [split for c in state["cycles"][1:] for split in c.get("splits", ()) if split["status"] == "accepted"]
    assert (kept[0]["leaf_id"], kept[0]["chosen"]["question"]) == ("r.n", fifty) and not seen
    # The questions about the judge itself came first. None of them would have changed anything.
    assert [row["question"] for row in state["pool"][:5]] == [*first_answer.QUESTIONS, fifty]
    assert not any(row["net"] > 0 for row in state["pool"][:4])
    assert [crank.tree.node(f"r.n.{branch}").label for branch in "yn"] == [AI, REAL]
    assert state["growth_stopped"].endswith("no question about how sure a reader was is worth a check any more, "
                                            "and no writer was to be asked.")
    # Its answers were recorded before, so growth itself called nobody for them.
    rows = [json.loads(line) for line in (crank.out_dir / "answers.jsonl").read_text().splitlines()]
    assert {r["cost_usd"] for r in rows if r["source"] == "second reader"} == {0.0}
    # If the judge was less sure of the images it missed, that free question does it. The second reader
    # then has only the false alarms left to repair.
    crank, state, _ = _run(tmp_path / "guess", lambda wrong: [NOTHING], second=lambda n, ai: .9 if ai else .1,
                           **{**settings, "sure": lambda yes, ai: .95 if yes else .35 if ai else .05})
    kept = [split for c in state["cycles"][1:] for split in c.get("splits", ()) if split["status"] == "accepted"]
    assert [(split["leaf_id"], split["chosen"]["question"] in first_answer.QUESTIONS) for split in kept] == [
        ("r.n", True), ("r.y", False)]


def test_a_tree_that_needs_a_second_reader_does_not_start_without_it(tmp_path):
    ask = "Is Claude Opus 5.6 at least 50% sure that the image is gen_ai?"
    tree = cli.starting_tree(_args())[0].split_leaf("r.n", question=ask, yes_label=AI, no_label=REAL)
    plan, truth, images = _world(dev=500, locked=15, gate_n=300, fit_n=600)
    with pytest.raises(ValueError, match="needs the answers of a second reader"):
        _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=lambda *_, **__: "", models=["m1"],
               routers=[FakeRouter("m1", strategy=lambda *_: True)], init_tree=tree)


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
    (dict(split_on_confidence=True, writers=0), "writers"), (dict(idle_rounds=0), "idle_rounds"),
])
def test_settings_that_do_not_fit_the_pool_are_refused(tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, lambda wrong: [], **settings)
