"""A change or a mistake counts only when it repeats in every reading, in the graph and in the tree."""
from collections import Counter
import json

import pytest

from pipeline import experiment as exp
from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.tree import crank as tc
from pipeline.tree.answers import FakeRouter
from scripts import run_experiment as graph_cli
from tests.test_equal_arms import grow  # noqa: F401 - fixture
from tests.test_hidden_rule import reply, sets  # noqa: F401 - fixture
from tests.test_tree_cli import manifest, plan  # noqa: F401 - fixtures
from tests.test_tree_crank import _crank, _drafter_sequence, _world
from tests.test_tree_drafter_fixes import _payload
from tests.test_tree_judge_votes import LUNA, save, vote
from tests.test_tree_plain_start import _args, cli

AI, REAL = "gen_ai", "not_gen_ai"
GOOD = "Do two shadows of one object cross?"
LUCKY = "Is any reflection missing?"


# ---- what counts --------------------------------------------------------------------------------


def _panel(*answers, judges=("a",)):
    """One reading: the label of image 0, 1, ... from each judge."""
    return [dict(image_id=str(i), model_id=j, label=label)
            for j, labels in zip(judges, answers) for i, label in enumerate(labels)]


def test_a_change_counts_only_when_all_readings_agree_on_each_side():
    truth = {str(i): AI for i in range(5)}
    #                fixed  wavers before  wavers after  broken  missing once
    before = [_panel([REAL, REAL, REAL, AI, REAL]), _panel([REAL, AI, REAL, AI, REAL]),
              _panel([REAL, REAL, REAL, AI, REAL])]
    after = [_panel([AI, AI, AI, REAL, AI]), _panel([AI, AI, REAL, REAL]),
             _panel([AI, AI, AI, REAL, AI])]
    kept = exp.repeated_changes(before, after, truth, truth, task=GENAI_BINARY)
    assert kept == ["0", "3"]
    counted = exp.with_changes(before[0], after[0], kept)
    assert {v["image_id"]: v["label"] for v in counted} == {
        "0": AI, "1": REAL, "2": REAL, "3": REAL, "4": REAL}


def test_a_panel_is_counted_by_its_decision():
    truth, judges = {"0": AI}, ("a", "b", "c")
    # Another judge is right each time, so no judge changes for good. The panel does.
    before = [_panel([AI], [REAL], [REAL], judges=judges), _panel([REAL], [AI], [REAL], judges=judges)]
    after = [_panel([AI], [AI], [REAL], judges=judges), _panel([REAL], [AI], [AI], judges=judges)]
    assert exp.repeated_changes(before, after, truth, truth, task=GENAI_BINARY) == ["0"]


def test_a_wrong_vote_that_does_not_repeat_is_not_shown():
    record = dict(image_id="0", sme_truth=AI, votes=_panel([REAL], [REAL], [AI], judges=("a", "b", "c")))
    again = [_panel([REAL], [AI], [REAL], judges=("a", "b", "c"))]
    (seen,) = exp.drop_wavering([record], again)
    assert [v["model_id"] for v in seen["votes"]] == ["a", "c"]
    # A judge that gave no answer the second time has not repeated its mistake.
    assert exp.drop_wavering([record], [[]])[0]["votes"] == record["votes"][2:]
    assert exp.drop_wavering([record], []) == [record]


# ---- the graph ----------------------------------------------------------------------------------


@pytest.fixture
def noisy(grow):  # noqa: F811
    """A judge that says no to everything. Every third flagged digit is a miss by chance:
    it is wrong only in the first of three readings."""
    truth = grow["truth"]
    flagged = sorted(i for i, label in truth.items() if label == "flag")
    chance = set(flagged[::3])

    def first(label):
        return " r2" not in label and " r3" not in label

    def judge(label, i):
        if "candidate" in label or "screen" in label and "current" not in label:
            return truth[i]
        return "flag" if i in chance and not first(label) else "no_flag"

    def go(*replies, options=(), judge=judge):
        grow["judge"](judge)
        return grow["go"](*replies, options=["--only-repeated", *options])

    return dict(grow, go=go, chance=chance, first=first, plain=judge)


def test_the_graph_counts_and_shows_only_what_repeats(noisy):
    state, messages, _ = noisy["go"](reply())
    truth, chance = noisy["truth"], noisy["chance"]
    (cycle,) = [c for c in state["cycles"] if c["k"]]
    missed = {i for i in cycle["train_ids"] if truth[i] == "flag"}
    assert state["only_repeated"] and missed & chance and missed - chance
    # The drafter reads no mistake that a second reading would have taken back.
    told = cycle["repeated_mistakes"]
    assert (told["readings"], told["wrong_once"], told["wrong_every_time"]) == (
        3, len(missed), len(missed - chance))
    assert set(cycle["anchor_ids"]) <= missed - chance and cycle["n_misaligned"] == len(missed - chance)
    assert not set(cycle["aligned_anchor_ids"]) & chance
    # The scripted record lists mistakes only. The chance misses still count as answered.
    assert cycle["n_without_decision"] == len(cycle["train_ids"]) - len(missed)
    # In the training check and at the gate, the chance misses are no gain.
    (screen,) = cycle["draft_screen"]["screens"]
    assert screen["pass"] and screen["first_reading"] == {"good": len(missed), "bad": 0}
    assert set(screen["good_ids"]) == missed - chance and len(screen["reask_runs"]) == 4
    flagged = {i for i in state["splits"]["test_ids"] if truth[i] == "flag"}
    assert cycle["gate_reask"]["counts"] == "repeated" and cycle["status"] == "accepted"
    assert set(cycle["gate"]["flips"]["good_ids"]) == flagged - chance
    assert cycle["gate"]["recall_after"] == pytest.approx(len(flagged - chance) / len(flagged))
    # Both checks tell the drafter how changes are counted.
    assert "Only changes that repeat count" in str(messages[0])


def test_a_lucky_draft_fails_the_graphs_training_check(noisy):
    def judge(label, i):
        ours = "screen 1" in label and "current" not in label
        return "no_flag" if ours and not noisy["first"](label) else noisy["plain"](label, i)

    state, messages, _ = noisy["go"](reply(title="Lucky"), reply(), judge=judge)
    (cycle,) = [c for c in state["cycles"] if c["k"]]
    first, second = cycle["draft_screen"]["screens"]
    assert not first["pass"] and first["flips_good"] == 0 < first["first_reading"]["good"]
    assert first["reason"].endswith("changed, and no change repeated") and second["pass"]
    told = json.loads(messages[1][-1]["content"])
    assert "wrong in 3 of 3 readings without your edit" in told["instruction"]


def test_noise_of_a_kept_rule_is_no_drift_from_the_start(noisy):
    """The reading that let rule 1 in had false alarms by chance. Rule 2 is not blamed for them."""
    truth = noisy["truth"]
    real = sorted(i for i, label in truth.items() if label == "no_flag")
    false_alarms, half = set(real[::8]), set(sorted(i for i in truth if truth[i] == "flag")[::2])

    def judge(label, i):
        step = int(label[1]) if label[0] == "k" and label[1].isdigit() else 0
        ours = "candidate" in label or "screen" in label and "current" not in label
        rules = step - 1 + ours                      # each step keeps its rule
        if truth[i] == "no_flag":
            return "flag" if i in false_alarms and label.startswith("k1 candidate") else "no_flag"
        return "flag" if rules >= 2 or rules == 1 and i in half else "no_flag"

    state, _, _ = noisy["go"](reply(), reply(title="Second rule"), judge=judge,
                              options=["--k-max", "2", "--batch-n", "100"])
    one, two = [c for c in state["cycles"] if c["k"]]
    assert one["status"] == two["status"] == "accepted"
    # The first reading of the kept rule holds the false alarms. The gate's rates do not, and
    # step 2 starts where step 1 ended.
    assert one["metrics"]["test_candidate"]["system"]["per_class"]["flag"]["fpr"] > .1
    before, after = ([c["gate"][f"{rate}_{side}"] for rate in ("recall", "fpr")]
                     for c, side in ((two, "before"), (one, "after")))
    assert before == after == [.5, 0] and two["gate"]["recall_after"] == 1
    assert two["gate"]["rule"]["anchor"]["fpr_candidate"] == 0


@pytest.mark.parametrize("options", [["--gate-reask", "0"], ["--draft-screen", "off"],
                                     ["--test-mode", "resample", "--gate-objective", "macro_f1"]])
def test_the_graph_option_needs_checks_that_can_repeat(capsys, options):
    argv = ["--area", "Generative_AI", "--policy-version", "v0.1", "--models",
            "openai/gpt-6-luna-low", "--only-repeated", *options]
    assert graph_cli.main(argv) == 2
    assert "--only-repeated needs" in capsys.readouterr().err


# ---- the tree -----------------------------------------------------------------------------------


def _tree(tmp_path, *rounds, **settings):
    """Every third AI image is missed. Half of those misses, and all that LUCKY does, are chance."""
    plan, truth, images = _world(dev=120, gate_n=120, fit_n=120)
    asked = Counter()

    def answer(model, image, question):
        key = image.image_id, question.text
        asked[key] += 1
        n, first = int(image.image_id[-3:]), asked[key] == 1
        if question.text == LUCKY:
            return truth[image.image_id] == AI and first
        if question.text == GOOD:
            return truth[image.image_id] == AI
        return truth[image.image_id] == AI and (n % 3 != 0 or n % 2 == 0 and not first)

    drafter = _drafter_sequence(*rounds)
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter, models=["m1"],
                   routers=[FakeRouter("m1", strategy=answer)], init_tree=cli.starting_tree(_args())[0],
                   **{**dict(k_max=1, batch_n=120, candidates=1, carry_over=0, drafter_feedback="on",
                             examples_mode="contrast", training_screen="on", only_repeated=True), **settings})
    return crank, crank.run(), drafter.seen


def _lasting(ids):
    return {i for i in ids if AI in i and REAL not in i and int(i[-3:]) % 6 == 3}


def test_the_tree_counts_and_shows_only_what_repeats(tmp_path):
    crank, state, seen = _tree(tmp_path, (LUCKY,), (GOOD,), refine_rounds=1)
    (split,) = state["cycles"][1]["splits"]
    missed = {i for i in crank.fit_pool if REAL not in i and int(i[-3:]) % 3 == 0}
    assert split["repeated_mistakes"] == {
        "readings": 3, "wrong_once": len(missed), "wrong_every_time": len(_lasting(missed))}
    shown = [i for i in split["example_ids"] if REAL not in i]
    assert shown and set(shown) <= _lasting(missed)
    lucky, good = (c["extra"]["training_check"] for c in split["candidates"])
    assert not lucky["pass"] and lucky["flips_good"] == 0 and lucky["first_reading"]["good"] == len(missed)
    assert "no change repeated" in split["candidates"][0]["reject_reason"]
    assert good["pass"] and set(good["good_ids"]) == _lasting(missed)
    # The gate counts in the same way.
    assert split["status"] == "accepted" and split["gate_reask"]["counts"] == "repeated"
    assert set(split["gate"]["flips"]["good_ids"]) == _lasting(crank.gate_ids)
    first, second = map(_payload, seen)
    assert "wrong in 3 of 3 readings" in first["gate_context"]["training_check"]
    assert "Only changes that repeat count" in first["gate_context"]["rule"]
    assert "first_reading" not in second["previous_attempts"][0]["training_check"]


def test_a_leaf_without_a_mistake_that_repeats_costs_no_draft(tmp_path):
    plan, truth, images = _world(dev=120, gate_n=120, fit_n=120)
    asked = Counter()

    def answer(model, image, question):
        asked[image.image_id] += 1
        return truth[image.image_id] == AI and (int(image.image_id[-3:]) % 3 != 0 or asked[image.image_id] > 1)

    drafter = _drafter_sequence((GOOD,))
    state = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter, models=["m1"],
                   routers=[FakeRouter("m1", strategy=answer)], init_tree=cli.starting_tree(_args())[0],
                   k_max=1, batch_n=120, training_screen="on", only_repeated=True).run()
    (split,) = state["cycles"][1]["splits"]
    assert split["status"] == "no_valid_split" and "repeats in every reading" in split["reason"]
    assert not drafter.seen


def test_every_further_reading_of_a_tree_has_its_own_first_answers(tmp_path):
    plan, truth, images = _world(dev=120, gate_n=120, fit_n=120)
    ids = [*plan["fit_ids"], *plan["gate_ids"]]
    root = cli.starting_tree(_args())[0].node("r").question

    def first(wrong):
        return {(i, "m1"): ("yes" if truth[i] == AI and not wrong(int(i[-3:])) else "no", None) for i in ids}

    def answer(model, image, question):
        assert question.text != root, "the judge has answered this already"
        return truth[image.image_id] == AI

    readings = [first(lambda n: n % 3 == 0), first(lambda n: n % 6 == 3), first(lambda n: n % 6 == 3)]
    config = tc.TreeConfig(area=plan["area"], models=["m1"], seed=7, k_max=1, batch_n=120, candidates=1,
                           carry_over=0, min_leaf=2, permutations=100, training_screen="on",
                           only_repeated=True)
    kwargs = dict(config=config, plan=plan, truth=truth, images=images, task=GENAI_BINARY,
                  routers=[FakeRouter("m1", strategy=answer)], drafter_chat=_drafter_sequence((GOOD,)),
                  init_tree=cli.starting_tree(_args())[0], log=lambda _: None, root_answers=readings[0])
    state = tc.TreeCrank(**kwargs, out_dir=tmp_path / "run", root_answers_again=readings[1:]).run()
    (split,) = state["cycles"][1]["splits"]
    assert split["status"] == "accepted"
    assert set(split["gate"]["flips"]["good_ids"]) == _lasting(plan["gate_ids"])
    with pytest.raises(ValueError, match="one more set of first answers"):
        tc.TreeCrank(**kwargs, out_dir=tmp_path / "other")


def test_the_tree_worker_asks_for_the_further_first_answers(tmp_path, manifest, plan, capsys):  # noqa: F811
    doc = json.loads(plan.read_text())
    votes = str(save(tmp_path / "pass", [vote(i) for i in [*doc["fit_ids"], *doc["gate_ids"]]]))
    argv = ["--area", "Generative_AI", "--manifest", str(manifest), "--split-plan", str(plan), "--models", LUNA,
            "--k-max", "1", "--out-root", str(tmp_path / "out"), "--experiment-id", "again",
            "--root-answers", votes, "--training-screen", "on", "--only-repeated"]
    assert cli.main([*argv, "--root-answers-again", votes]) == 2
    assert "2 times, once for each further reading" in capsys.readouterr().err
    assert cli.main([*argv, *["--root-answers-again", votes] * 2]) == 0
    state = json.loads((tmp_path / "out/again/experiment.json").read_text())
    assert state["config"]["only_repeated"] and state["notes"]["root_answer_again_runs"] == [["pass"]] * 2
