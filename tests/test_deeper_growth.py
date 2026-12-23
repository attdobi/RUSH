"""Deeper growth, in graph and tree: a training check for chance only, and questions that wait."""
from __future__ import annotations

import json
from collections import Counter

import pytest

from pipeline import experiment as exp
from pipeline.experiment import judge_pass
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS
from pipeline.tree import growth
from pipeline.tree.answers import FakeRouter
from pipeline.tree.model import DecisionTree, depth_of
from scripts import run_experiment as graph_cli
from tests.test_equal_arms import grow  # noqa: F401 - fixture
from tests.test_hidden_rule import reply, sets  # noqa: F401 - fixture
from tests.test_tree_crank import _crank, _drafter_sequence, _world
from tests.test_tree_drafter_fixes import _payload
from tests.test_tree_plain_start import _args, cli

AI, REAL = "gen_ai", "not_gen_ai"


def _panel(*labels):
    return [dict(image_id=str(i), model_id="a", label=label) for i, label in enumerate(labels)]


# ---- the check for chance -----------------------------------------------------------------------


def _summed(n_good, n_bad, **settings):
    """One reading of 100 AI images, all missed, and 100 real ones, all right, before the edit."""
    truth = {str(i): AI if i < 100 else REAL for i in range(200)}
    after = [AI if i < n_good or 100 <= i < 100 + n_bad else REAL for i in range(200)]
    return exp.summed_comparison([_panel(*[REAL] * 200)], [_panel(*after)], truth, truth,
                                 task=GENAI_BINARY, **settings)


def test_images_the_writer_was_shown_are_no_evidence():
    everything = _summed(8, 0)["flips"]
    assert (everything["gain"], everything["sign_p"]) == (8, pytest.approx(1 / 2**8, abs=1e-6))
    # The drafter saw six of the eight. They stay in the gain, not in the test.
    unseen = _summed(8, 0, shown=map(str, range(6)))["flips"]
    assert (unseen["gain"], unseen["sign_p"], unseen["requests"]) == (8, 1 / 2**2, 2)
    assert _summed(8, 0, shown=map(str, range(8)))["flips"]["sign_p"] == 1
    # Right on what it saw, wrong elsewhere: the gain is positive and says nothing.
    copied = _summed(8, 3, shown=map(str, range(8)))["flips"]
    assert (copied["gain"], copied["sign_p"]) == (5, 1)


def test_training_asks_for_more_than_chance_and_leaves_the_rates_to_the_gate():
    broad = _summed(62, 5)                      # a real draft of 22 December, refused at 0.03
    old = exp.screen_draft_rule(broad)
    assert not old["pass"] and "FPR" in old["reason"] and "chance_p" not in old
    new = exp.screen_draft_rule(broad, chance_level=.05)
    assert new["pass"] and new["fpr_after"] == .05 and new["chance_level"] == .05
    assert new["reason"].startswith("62 training image(s) were right more often and 5 less often")
    assert "more than chance" in new["reason"]
    small = exp.screen_draft_rule(_summed(6, 2), chance_level=.05)
    assert not small["pass"] and small["chance_p"] == pytest.approx(.1445, abs=1e-3)
    assert "could be chance" in small["reason"] and "limit 0.050" in small["reason"]
    worse = exp.screen_draft_rule(_summed(2, 6), chance_level=.05)
    assert not worse["pass"] and "chance" not in worse["reason"]


def test_at_most_a_third_of_the_mistakes_is_shown():
    assert [exp.mistakes_to_show(n) for n in (1, 6, 12, 30)] == [3, 3, 4, 10]


# ---- the tree -----------------------------------------------------------------------------------

# The simple question misses every third AI image and gets everything else right.
HINT = "Is the light even across the whole image?"    # every missed one, and two real images in three
PIN = "Do two shadows of one object cross?"           # every missed one
BROAD = "Is a reflection missing?"                    # every missed one, and one real image in twelve
GATE_ONLY = "Does a hand have an extra finger?"       # the same, but only on the validation images
NOTHING = "Is there a tree in the background?"        # no image
SPOT = "Does the skin look like plastic?"             # every AI image
ROOT = cli.starting_tree(_args())[0].node("r").question

GROWN = dict(k_max=2, batch_n=60, first_batch_n=120, candidates=1, carry_over=0, drafter_feedback="on",
             examples_mode="contrast", training_screen="on", sum_readings=True, screen_alpha=.05,
             min_mistakes=6, waiting_questions=True, gate_flip_alpha=.05, max_depth=6, max_leaves=32)


def _missed(image_id):
    return REAL not in image_id and int(image_id[-3:]) % 3 == 0


def _tree(tmp_path, *rounds, answer=None, **settings):
    plan, truth, images = _world(dev=150, gate_n=120, fit_n=180)
    validation = set(plan["gate_ids"])

    def says(model, image, question):
        i, n = image.image_id, int(image.image_id[-3:])
        real = truth[i] == REAL
        return (answer and answer(i, question.text)) or {
            HINT: _missed(i) or real and n % 3 != 1, PIN: _missed(i), NOTHING: False,
            BROAD: _missed(i) or real and n % 12 == 0,
            GATE_ONLY: _missed(i) or real and i in validation and n % 12 == 0,
        }.get(question.text, not real and not _missed(i))

    drafter = _drafter_sequence(*rounds)
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter, models=["m1"],
                   routers=[FakeRouter("m1", strategy=says)], init_tree=cli.starting_tree(_args())[0],
                   **{**GROWN, **settings})
    return crank, crank.run(), drafter.seen


def _depth(tree):
    """Levels of questions."""
    return max(depth_of(node) for node in tree.nodes)


def _saved(crank, name):
    return DecisionTree.load(crank.out_dir / "trees" / f"{name}.json")


def test_a_question_that_changes_no_answer_waits_for_the_one_below_it(tmp_path):
    crank, state, seen = _tree(tmp_path, (HINT,), (PIN,))
    one, two = state["cycles"][1:]
    # Both branches of the hint still say "not AI". No validation image is asked about it alone.
    assert one["status"] == one["splits"][0]["status"] == "stacked"
    assert not one["ledger"].get("gate", {}).get("calls") and "gate" not in one["splits"][0]
    assert one["splits"][0]["learned"][0]["accepted"] is False
    # The next one goes below it, and both are kept together.
    assert two["splits"][0]["leaf_id"] == "r.n.y" and two["status"] == "accepted"
    assert two["stack_gate"] == {"cycles": [1, 2], "outcome": "kept"}
    assert one["stack"] == {"outcome": "kept", "gated_at": 2}
    assert {HINT, PIN} <= set(crank.tree.questions().values()) and _depth(crank.tree) == 3
    assert state["grown_tree"]["fingerprint"] == state["current_tree"]["fingerprint"]
    assert [_saved(crank, f"k{k}").n_leaves for k in (1, 2)] == [3, 4] and state["n_accepted"] == 1
    # The drafter may offer such a question, and learns how training counts.
    told = _payload(seen[0])["gate_context"]
    assert "asked below it" in str(told) and "by more than chance explains" in told["training_check"]


def test_every_validation_check_leaves_the_path_of_each_image(tmp_path):
    crank, state, _ = _tree(tmp_path, (HINT,), (PIN,))
    (entry,) = [e for e in state["traces"] if e.get("k")]
    rows = [json.loads(line) for line in (crank.out_dir / entry["file"]).read_text().splitlines()]
    assert entry["file"] == "traces/gate-k2.jsonl" and {r["image_id"] for r in rows} == set(crank.gate_ids)
    assert max(len(r["path"]) for r in rows) == 3 and "reason" in rows[0]["path"][0]


def test_a_waiting_question_goes_when_no_check_keeps_it(tmp_path):
    crank, state, _ = _tree(tmp_path / "refused", (HINT,), (GATE_ONLY,), refine_rounds=0)
    one, two = state["cycles"][1:]
    assert two["splits"][0]["candidates"][0]["extra"]["training_check"]["pass"]
    assert two["status"] == "skipped" and "FPR" in two["splits"][0]["gate"]["rule"]["reason"]
    assert two["stack_gate"] == {"cycles": [1, 2], "outcome": "rejected"}
    assert one["stack"] == {"outcome": "rejected", "gated_at": 2}
    assert crank.tree.fingerprint() == crank.base_tree.fingerprint() and state["n_accepted"] == 0

    crank, state, _ = _tree(tmp_path / "alone", (HINT,), (NOTHING,), refine_rounds=0)
    one, two = state["cycles"][1:]
    assert one["stack"] == {"outcome": "not gated", "gated_at": None} and "stack_gate" not in two
    assert crank.tree.fingerprint() == crank.base_tree.fingerprint()
    assert state["grown_tree"]["n_leaves"] == 3 and state["current_tree"]["n_leaves"] == 2


def test_a_question_is_validated_without_those_that_wait_elsewhere(tmp_path):
    """The simple question also flags one real image in four. A question under "yes" takes them back
    while the hint waits under "no"."""
    def answer(i, question):
        if question == SPOT:
            return "no" if REAL in i else "yes"
        return "yes" if question == ROOT and REAL in i and int(i[-3:]) % 4 == 0 else None

    crank, state, _ = _tree(tmp_path, (HINT,), (NOTHING,), (SPOT,), (PIN,), answer=answer, k_max=4,
                            batch_n=20, refine_rounds=0)
    steps = state["cycles"][1:]
    # After a refusal the branch with the hint goes behind the one with fewer mistakes.
    assert [c["splits"][0]["leaf_id"] for c in steps] == ["r.n", "r.n.y", "r.y", "r.n.y"]
    assert [c["status"] for c in steps] == ["stacked", "skipped", "accepted", "accepted"]
    kept = {k: set(tree.questions().values()) for k, tree in crank.versions}
    assert kept[3] == {ROOT, SPOT} and kept[4] == {ROOT, SPOT, HINT, PIN}
    assert "stack_gate" not in steps[2] and steps[3]["stack_gate"] == {"cycles": [1, 4], "outcome": "kept"}
    assert steps[0]["stack"] == {"outcome": "kept", "gated_at": 4}


def test_a_question_that_only_relabels_its_branch_is_refused(tmp_path):
    """The simple question flags every real image here, and half of the AI images. Under "yes", both
    branches of the next question predict "not AI", so it would turn every answer and ask nothing."""
    def answer(i, question):
        n = int(i[-3:])
        if question == ROOT:
            return "yes" if REAL in i or n % 2 else "no"
        return "yes" if REAL in i and n % 3 == 0 else "no"

    crank, state, _ = _tree(tmp_path, (HINT,), answer=answer, k_max=1, refine_rounds=0)
    (split,) = state["cycles"][1]["splits"]
    (draft,) = split["candidates"]
    assert (split["leaf_id"], draft["yes_label"], draft["no_label"]) == ("r.y", REAL, REAL)
    assert split["status"] == "no_valid_split" and draft["reject_reason"].startswith("both children would be labeled")
    assert crank.working.fingerprint() == crank.base_tree.fingerprint()


def test_a_broad_question_passes_training_and_fails_validation(tmp_path):
    _, state, _ = _tree(tmp_path / "new", (BROAD,), k_max=1, refine_rounds=0)
    (split,) = state["cycles"][1]["splits"]
    check = split["candidates"][0]["extra"]["training_check"]
    assert check["pass"] and check["fpr_after"] > .03 and check["chance_p"] <= check["chance_level"] == .05
    assert not split["gate"]["metric_pass"] and "FPR" in split["gate"]["rule"]["reason"]
    # Before, the limit on FPR stopped it in training.
    _, state, _ = _tree(tmp_path / "old", (BROAD,), k_max=1, refine_rounds=0, screen_alpha=1.0,
                        waiting_questions=False, min_mistakes=1)
    (split,) = state["cycles"][1]["splits"]
    assert split["status"] == "no_valid_split"
    assert split["candidates"][0]["reject_reason"].startswith("training check: FPR")


def test_a_question_that_fits_only_its_examples_fails_the_trees_training_check(tmp_path):
    shown: set[str] = set()

    def answer(i, question):
        return ("yes" if i in shown and REAL not in i else "no") if question == PIN else None

    plan, truth, images = _world(dev=150, gate_n=120, fit_n=180)
    told = _drafter_sequence((PIN,))

    def drafter(messages, **settings):
        shown.update(i for i in truth if i in str(messages))
        return told(messages, **settings)

    def says(model, image, question):
        return answer(image.image_id, question.text) or (
            truth[image.image_id] == AI and not _missed(image.image_id))

    state = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter, models=["m1"],
                   routers=[FakeRouter("m1", strategy=says)], init_tree=cli.starting_tree(_args())[0],
                   **{**GROWN, "k_max": 1, "refine_rounds": 0, "waiting_questions": False}).run()
    (split,) = state["cycles"][1]["splits"]
    check = split["candidates"][0]["extra"]["training_check"]
    assert check["gain"] > 0 and check["flips_bad"] == 0 and check["chance_p"] == 1
    assert not check["pass"] and "could be chance on the images its writer was not shown" in check["reason"]


def test_each_further_draft_of_a_step_needs_stronger_evidence(tmp_path):
    _, state, _ = _tree(tmp_path, (NOTHING,), (NOTHING + " Or two?",), (PIN,), k_max=1, refine_rounds=2)
    (split,) = state["cycles"][1]["splits"]
    levels = {c["question"]: c["extra"]["training_check"].get("chance_level") for c in split["candidates"]}
    assert levels[PIN] == pytest.approx(.05 / 3, abs=1e-6) and split["status"] == "accepted"


def test_growth_stops_at_the_depth_limit_and_says_so(tmp_path):
    _, state, seen = _tree(tmp_path, (HINT,), (PIN,), k_max=3, max_depth=2, batch_n=30)
    one, *later = state["cycles"][1:]
    assert one["status"] == "stacked" and len(seen) == 1
    assert {c["note"] for c in later} == {
        "every branch with repeated mistakes in 6 requests was already 2 questions deep"}
    assert state["growth_stopped"] == f"From iteration 2 on, {later[0]['note']}."


def test_a_tree_without_enough_repeated_mistakes_costs_no_draft(tmp_path):
    _, state, seen = _tree(tmp_path, (PIN,), min_mistakes=100)
    assert not seen and not state["n_accepted"]
    assert state["growth_stopped"] == ("From iteration 1 on, no branch held repeated mistakes in 100 "
                                       "requests of ten images.")
    assert state["cycles"][1]["repeated_mistakes_at"]["r.n"] < 100


def test_mistakes_that_share_a_request_count_once(tmp_path):
    # The chance test counts a request once. The 120 images are read in 12 requests.
    _, state, seen = _tree(tmp_path, (PIN,), k_max=1, min_mistakes=13)
    assert not seen and state["cycles"][1]["repeated_mistakes_at"]["r.n"] > 13
    crank, state, seen = _tree(tmp_path / "fewer", (PIN,), k_max=1, min_mistakes=6)
    mistakes = state["cycles"][1]["splits"][0]["repeated_mistakes"]
    assert len(seen) == 1 and 6 <= mistakes["in_requests"] <= 12 < mistakes["wrong_every_time"]


# Half of the eights are misread: some as a 0, some as a 2, some as a 9.
LOOPS = "Does the ink form two closed loops?"
MISREAD = {0: "0", 2: "2", 4: "9"}


def _digits(tmp_path, *rounds, **settings):
    plan, truth, images = _world(classes=tuple("0123456789"), dev=70, fit_n=300, gate_n=300,
                                 validation_n=20, area="MNIST_Digits")
    asked = Counter()

    def says(model, image, question):
        label = truth[image.image_id]
        read = MISREAD.get(int(image.image_id[-3:]) % 6, label) if label == "8" else label
        if question.options:
            return read
        asked[question.text, read] += 1
        return label == "8"

    drafter = _drafter_sequence(*rounds)
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter, models=["m1"],
                   routers=[FakeRouter("m1", strategy=says)], init_tree=cli.simple_mnist_tree(),
                   task=MNIST_MULTICLASS, **{**GROWN, "k_max": 1, "batch_n": 300, "first_batch_n": 300,
                                             "min_mistakes": 2, "refine_rounds": 0, **settings})
    return crank, crank.run(), drafter.seen, asked


def test_a_question_is_asked_in_every_branch_where_it_corrects_answers(tmp_path):
    crank, state, seen, asked = _digits(tmp_path, (LOOPS,), every_branch=True)
    (split,) = state["cycles"][1]["splits"]
    first, *others = [split["leaf_id"], *split["chosen"]["also_at"]]
    assert split["status"] == "accepted" and {first, *others} == {"r.0", "r.2", "r.9"}
    assert split["learned"] == [{
        "kind": "question", "question": LOOPS, "question_id": split["chosen"]["question_id"],
        "leaf_id": first, "yes_label": "8", "no_label": first[-1], "also_at": others, "accepted": True}]
    assert crank.tree.n_leaves == 13
    for node_id in (first, *others):
        node = crank.tree.node(node_id)
        assert node.question == LOOPS and node.provenance.get("written_for") == (None if node_id == first else first)
        assert [crank.tree.node(f"{node_id}.{branch}").label for branch in "yn"] == ["8", node_id[-1]]
    # One check for all of them. Every misread eight is right now.
    check = split["candidates"][0]["extra"]["training_check"]
    wrong = [i for i in crank._seen if crank.truth[i] == "8" and int(i[-3:]) % 6 in MISREAD]
    assert sorted(check["good_ids"]) == sorted(wrong) and not check["bad_ids"]
    assert split["gate"]["recall_after"] == 1
    # Branches without a misread eight were never asked, and the drafter knows the rule.
    assert {read for _, read in asked} == {"0", "2", "9"}
    assert "it is asked there too, and all its changes count together" in str(_payload(seen[0]))


def test_one_branch_alone_holds_too_few_mistakes_to_prove_a_gain(tmp_path):
    crank, state, _, asked = _digits(tmp_path, (LOOPS,))
    (split,) = state["cycles"][1]["splits"]
    assert split["status"] == "no_valid_split" and crank.tree.n_leaves == 10 and len(asked) == 1
    check = split["candidates"][0]["extra"]["training_check"]
    assert check["flips_good"] >= 4 and not check["flips_bad"] and "could be chance" in check["reason"]


def test_a_question_is_read_in_the_requests_of_the_whole_set(tmp_path):
    crank, _, _, _ = _digits(tmp_path, (LOOPS,), every_branch=True)
    reached = [i for i in crank.gate_ids if crank._decide(crank.tree, [i])[1][i, "m1"].leaf_id.count(".") > 1]

    def draws(ids):
        return [mine for group in judge_pass.requests_of(crank.gate_ids)
                if (mine := [i for i in group if i in ids])]

    assert crank._draws(crank.base_tree, crank.tree, crank.gate_ids) == draws(reached)
    # Nearly every request holds some of them. In requests of their own they would be far fewer draws.
    assert len(draws(reached)) > 1.5 * len(judge_pass.requests_of(reached))
    # A draft goes to its own branch first and then to the others.
    own = [i for i in reached if crank._decide(crank.tree, [i])[1][i, "m1"].leaf_id.startswith("r.2.")]
    apart = crank._draws(crank.base_tree, crank.tree, crank.gate_ids, "r.2")
    assert sorted(apart) == sorted([*draws(own), *draws(set(reached) - set(own))])


def test_the_first_batch_can_be_larger(tmp_path):
    _, state, _ = _tree(tmp_path, (PIN,))
    assert [len(c["train_ids"]) for c in state["cycles"][1:]] == [120, 60]
    assert state["growth_stopped"].startswith("From iteration 2 on, no branch held repeated mistakes in 6 requests")


@pytest.mark.parametrize("settings, message", [
    (dict(sum_readings=False), "need sum_readings"), (dict(carry_over=1), "without carry_over"),
    (dict(splits_per_cycle=2), "one question per step"), (dict(screen_alpha=0), "screen_alpha must be"),
    (dict(screen_alpha=1.0), "every_branch need screen_alpha"),
    (dict(question_shape="branch", every_branch=True), "takes no every_branch"),
    (dict(first_batch_n=0), "first_batch_n must be"), (dict(min_mistakes=0), "min_mistakes")])
def test_settings_that_do_not_fit_together_are_refused(tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        _tree(tmp_path, (PIN,), **settings)


def test_a_leaf_that_was_refused_waits_its_turn():
    tree = DecisionTree.stump(area="Generative_AI", classes=(AI, REAL), label=REAL)
    tree = tree.split_leaf("r", question=HINT, yes_label=AI, no_label=REAL)
    truth = {str(i): AI if i % 2 else REAL for i in range(40)}
    by_leaf = {leaf: growth.make_samples(truth, ["m"], truth) for leaf in ("r.y", "r.n")}
    pick = dict(n_models=1, min_leaf=2, max_depth=6, mistakes={"r.y": 60, "r.n": 30}, min_mistakes=6)
    assert growth.select_leaf(tree, by_leaf, **pick) == "r.y"
    assert growth.select_leaf(tree, by_leaf, **pick, refusals=Counter({"r.y": 2})) == "r.n"


# ---- the graph ----------------------------------------------------------------------------------

DEEPER = ["--sum-readings", "--gate-flip-alpha", "0.05", "--screen-alpha", "0.05", "--draft-scope", "seen",
          "--first-batch-n", "100", "--batch-n", "50"]


@pytest.fixture
def deeper(grow):  # noqa: F811
    """A judge that says no to everything until a draft is right. ``reads`` lists who was asked what."""
    truth, reads = grow["truth"], {}

    def go(*replies, says, options=()):
        reads.clear()

        def judge(label, i):
            reads.setdefault(label, set()).add(i)
            return says(label, i)

        grow["judge"](judge)
        state, messages, _ = grow["go"](*replies, options=[*DEEPER, *options])
        return state, [c for c in state["cycles"] if c["k"]], messages

    return dict(go=go, truth=truth, reads=reads)


def _drafted(label):
    return "candidate" in label or "screen" in label and "current" not in label


def test_a_broad_rule_passes_the_graphs_training_check_and_fails_validation(deeper):
    truth = deeper["truth"]
    broad = set(sorted(i for i in truth if truth[i] == "no_flag")[::12])

    def says(label, i):
        return "flag" if _drafted(label) and (truth[i] == "flag" or i in broad) else "no_flag"

    _, (cycle,), messages = deeper["go"](reply(), says=says)
    (screen,) = cycle["draft_screen"]["screens"]
    assert screen["pass"] and screen["fpr_after"] > .03 and screen["chance_level"] == .05
    assert cycle["status"] == "skipped" and "FPR" in cycle["gate"]["rule"]["reason"]
    assert "limited at validation only" in str(messages[0]).replace("\\n", " ")


def test_a_rule_that_fits_only_its_examples_fails_the_graphs_training_check(deeper, monkeypatch):
    truth, shown, pick = deeper["truth"], set(), graph_cli.exp.select_anchors

    def picked(*args, **settings):
        anchors = pick(*args, **settings)
        shown.update(str(a["image_id"]) for a in anchors)
        return anchors

    def says(label, i):
        copied = "screen 1" in label
        return truth[i] if _drafted(label) and (not copied or i in shown) else "no_flag"

    monkeypatch.setattr(graph_cli.exp, "select_anchors", picked)
    _, (cycle,), _ = deeper["go"](reply(title="Copied"), reply(), says=says)
    copied, real = cycle["draft_screen"]["screens"]
    assert copied["gain"] == 3 * len(shown) > 0 and copied["chance_p"] == 1 and not copied["pass"]
    assert "could be chance on the images its writer was not shown" in copied["reason"]
    assert real["pass"] and real["chance_level"] == .025 and cycle["status"] == "accepted"


def test_the_graph_drafts_from_every_training_image_so_far(deeper):
    truth, reads = deeper["truth"], deeper["reads"]
    flagged = sorted(i for i in truth if truth[i] == "flag")
    half = set(flagged[::2])

    def says(label, i):
        step = int(label[1]) if label[:1] == "k" else 0
        # Step 1 finds nothing. The rule of step 2 catches half, the rule of step 3 all.
        rules = (step >= 2) * _drafted(label) + (step == 3)
        return "flag" if i in flagged and (rules >= 2 or rules == 1 and i in half) else "no_flag"

    state, (one, two, three), _ = deeper["go"](*[reply(title=f"Rule {n}") for n in range(9)], says=says,
                                               options=["--k-max", "3"])
    assert [c["status"] for c in (one, two, three)] == ["skipped", "accepted", "accepted"]
    assert [len(c["train_ids"]) for c in (one, two, three)] == [100, 50, 50]
    assert (state["draft_scope"], state["screen_alpha"], state["first_batch_n"]) == ("seen", .05, 100)
    first, second, third = (set(c["train_ids"]) for c in (one, two, three))

    def again(step):
        return [reads[f"k{step} train batch current r{n}"] for n in (2, 3)]

    # The policy did not change after step 1, so only the new images are read again in step 2.
    assert again(1) == [first] * 2 and again(2) == [second] * 2
    # Rule 1 changed it: every image so far is read again.
    assert again(3) == [first | second | third] * 2
    # Mistakes come from all images so far, and only those that the kept rule left.
    missed = {i for i in first | second if truth[i] == "flag"}
    assert two["repeated_mistakes"]["wrong_every_time"] == len(missed)
    left = {i for i in first | second | third if truth[i] == "flag"} - half
    assert three["repeated_mistakes"]["wrong_every_time"] == len(left) and set(three["anchor_ids"]) <= left


@pytest.mark.parametrize("options, message", [
    (["--screen-alpha", "0"], "must be in"), (["--first-batch-n", "0"], "at least 1"),
    (["--screen-alpha", "0.05"], "need --sum-readings"), (["--draft-scope", "seen"], "need --sum-readings")])
def test_graph_settings_that_do_not_fit_together_are_refused(capsys, options, message):
    argv = ["--area", "Generative_AI", "--policy-version", "v0.1", "--models", "openai/gpt-6-luna-low"]
    assert graph_cli.main([*argv, *options]) == 2
    assert message in capsys.readouterr().err
