"""Changed images are asked three times on each side and their right answers added up, in graph and tree."""
from collections import Counter
import json
import threading
from types import SimpleNamespace

import pytest

from pipeline import experiment as exp
from pipeline.experiment import judge_pass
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
JUMPY = "Is anything about the light odd?"


# ---- what counts --------------------------------------------------------------------------------


def _panel(*answers, judges=("a",)):
    """One reading: the label of image 0, 1, ... from each judge."""
    return [dict(image_id=str(i), model_id=j, label=label)
            for j, labels in zip(judges, answers) for i, label in enumerate(labels)]


def test_right_answers_are_added_up_over_all_readings():
    truth = {**{str(i): AI for i in range(5)}, "5": REAL, "6": AI}
    #  images 0 to 6: always fixed, fixed twice, luck, broken, no answer once (4 and 5), not changed
    before = [_panel([REAL, REAL, REAL, AI, REAL, REAL, AI]), _panel([REAL, REAL, AI, AI, REAL, REAL, REAL]),
              _panel([REAL, REAL, AI, AI, REAL, REAL, REAL])]
    after = [_panel([AI, AI, AI, REAL, AI, AI, AI]), _panel([AI, AI, REAL, REAL]),
             _panel([AI, REAL, REAL, REAL, AI, AI, REAL])]
    changed = list("012345")
    seen = exp.summed_comparison(before, after, changed, truth, task=GENAI_BINARY, basis="all",
                                 requests=[["0", "3"], ["1", "2", "6"], ["4", "5"]])
    flips = seen["flips"]
    # Images 4 and 5 have no answer in one reading. As everywhere at the gate, that is "not flagged".
    assert (flips["good_ids"], flips["bad_ids"], flips["gain"]) == (["0", "1", "4"], ["2", "3", "5"], 1)
    assert flips["by_truth"] == {AI: {"good": 3, "bad": 2}, REAL: {"good": 0, "bad": 1}}
    assert flips["sign_p"] == .5 and flips["readings"] == 3 and flips["requests"] == 1
    # The rates start at the first reading and move by the average change over the readings.
    assert seen["recall_before"] == pytest.approx(2 / 6) and seen["fpr_before"] == 0
    assert seen["recall_after"] == pytest.approx(2 / 6 + (3 + 2 - 1 - 3 + 2) / 18, abs=1e-5)
    assert seen["fpr_after"] == pytest.approx(2 / 3, abs=1e-5)


def test_chance_is_judged_by_request():
    truth = {str(i): AI for i in range(10)}
    before, after = [_panel([REAL] * 10)] * 3, [_panel([AI] * 10)] * 3
    alone = exp.summed_comparison(before, after, truth, truth, task=GENAI_BINARY)["flips"]
    pairs = exp.summed_comparison(before, after, truth, truth, task=GENAI_BINARY,
                                  requests=[[str(i), str(i + 1)] for i in range(0, 10, 2)])["flips"]
    assert alone["gain"] == pairs["gain"] == 30
    assert alone["sign_p"] == pytest.approx(1 / 2**10, abs=1e-6) and pairs["sign_p"] == 1 / 2**5
    with pytest.raises(ValueError, match="needs a request"):
        exp.summed_comparison(before, after, truth, truth, task=GENAI_BINARY, requests=[["0"]])


def test_the_rates_go_on_where_the_last_kept_edit_left_them():
    truth = {"0": AI, "1": AI, "2": REAL, "3": REAL}
    a, b, c = (_panel(row) for row in ([REAL, REAL, REAL, REAL], [AI, REAL, AI, REAL], [AI, AI, REAL, REAL]))
    one = exp.summed_comparison([a], [b], ["0", "2"], truth, task=GENAI_BINARY)
    # The first reading of the kept edit was lucky: later readings of it are what counts now.
    two = exp.summed_comparison([b, a], [c, c], ["1", "2"], truth, task=GENAI_BINARY, standing=one)
    assert (one["recall_after"], one["fpr_after"]) == (two["recall_before"], two["fpr_before"]) == (.5, .5)
    assert (two["recall_after"], two["fpr_after"]) == (1, .25)
    start = exp.since_start(two)
    assert (start["recall_before"], start["fpr_before"], start["recall_after"]) == (0, 0, 1)
    # A step that changes nothing leaves the rates alone.
    idle = exp.summed_comparison([c], [c], [], truth, task=GENAI_BINARY, standing=two)
    assert (idle["recall_after"], idle["fpr_after"], idle["flips"]["gain"]) == (1, .25, 0)
    assert not exp.recall_fpr_rule(idle, anchor=exp.since_start(idle))["pass"]


def test_a_new_reading_takes_the_place_of_the_lucky_one_in_the_rates():
    truth = {"0": AI, "1": AI, "2": REAL, "3": REAL}
    start, lucky, usual = (_panel(row) for row in ([REAL] * 4, [AI, AI, REAL, REAL], [AI, REAL, AI, REAL]))
    # An edit is kept with a first reading that has no mistake. In every other one, its policy makes two.
    kept = exp.summed_comparison([start] * 3, [lucky, usual, usual], ["0", "1"], truth, task=GENAI_BINARY)
    now = exp.read_again(kept, lucky, usual, truth, task=GENAI_BINARY)
    assert [(c["recall_after"], c["fpr_after"]) for c in (kept, now)] == [
        (pytest.approx(2 / 3, abs=1e-5), 0), (pytest.approx(1 / 2, abs=1e-5), pytest.approx(1 / 6, abs=1e-5))]
    # The next edit goes on from there, and the start stays the start.
    idle = exp.summed_comparison([usual], [usual], [], truth, task=GENAI_BINARY, standing=now)
    assert (idle["recall_before"], idle["fpr_before"]) == (now["recall_after"], now["fpr_after"])
    assert idle["start"] == {"recall": 0, "fpr": 0}


def test_harm_that_falls_on_other_images_each_time_is_refused():
    """The mean asks again only about images that changed, so it sees a third of such harm."""
    truth = {str(i): AI if i < 50 else REAL for i in range(150)}

    def reading(missed, flagged=()):
        return _panel([AI if i < 50 and i not in missed or i in flagged else REAL for i in range(150)])

    # The edit corrects ten misses every time. It also flags four real images, others each time.
    before = [reading(range(20))] * 3
    after = [reading(range(10), range(50 + 4 * n, 54 + 4 * n)) for n in range(3)]
    first = exp.gate_comparison(before[0], after[0], truth, task=GENAI_BINARY)
    mean = exp.summed_comparison(before, after, exp.flipped_ids(first), truth, task=GENAI_BINARY)
    assert (mean["fpr_after"], first["fpr_after"]) == (pytest.approx(.04 / 3, abs=1e-5), .04)
    assert exp.recall_fpr_rule(mean)["pass"]
    rule = exp.recall_fpr_rule(mean, first=first)
    assert not rule["pass"] and (rule["recall_ok"], rule["fpr_ok"]) == (True, False)
    assert rule["reason"] == "FPR rose 0.0400 in the first reading of all images, more than its tolerance 0.0300"
    assert rule["first_reading"] == {name: first[name] for name in rule["first_reading"]}


def test_the_first_reading_may_not_drift_from_the_start_either():
    def rates(*values):
        return dict(zip(("recall_before", "recall_after", "fpr_before", "fpr_after"), values, strict=True))

    step, start = rates(.7, .8, .02, .025), rates(.6, .8, 0, .025)
    assert exp.recall_fpr_rule(step, anchor=start, first=rates(.7, .8, .02, .03))["pass"]
    rule = exp.recall_fpr_rule(step, anchor=start, first=rates(.7, .8, .02, .035))
    assert rule["fpr_ok"] and not rule["anchor"]["ok"] and not rule["pass"]
    assert rule["reason"] == "drifted past the tolerance against the run's starting policy"


def test_a_panel_is_counted_by_its_decision():
    truth, judges = {"0": AI}, ("a", "b", "c")
    # Another judge is right each time, so no judge changes for good. The panel does.
    before = [_panel([AI], [REAL], [REAL], judges=judges), _panel([REAL], [AI], [REAL], judges=judges)]
    after = [_panel([AI], [AI], [REAL], judges=judges), _panel([REAL], [AI], [AI], judges=judges)]
    assert exp.summed_comparison(before, after, truth, truth, task=GENAI_BINARY)["flips"]["gain"] == 2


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

    def go(*replies, options=(), judge=judge, **more):
        grow["judge"](judge)
        return grow["go"](*replies, options=["--sum-readings", *options], **more)

    def redraft(label, i):
        """The second draft is right about everything, everybody else says no."""
        ours = "screen 1" not in label and ("candidate" in label or "screen 2" in label
                                            and "current" not in label)
        return truth[i] if ours else "no_flag"

    return dict(grow, go=go, chance=chance, first=first, plain=judge, redraft=redraft)


def test_the_graph_adds_up_answers_and_shows_only_what_repeats(noisy):
    state, messages, _ = noisy["go"](reply())
    truth, chance = noisy["truth"], noisy["chance"]
    (cycle,) = [c for c in state["cycles"] if c["k"]]
    missed = {i for i in cycle["train_ids"] if truth[i] == "flag"}
    assert state["sum_readings"] and missed & chance and missed - chance
    # The drafter reads no mistake that a second reading would have taken back.
    told = cycle["repeated_mistakes"]
    assert (told["readings"], told["wrong_once"], told["wrong_every_time"]) == (
        3, len(missed), len(missed - chance))
    assert set(cycle["anchor_ids"]) <= missed - chance and cycle["n_misaligned"] == len(missed - chance)
    assert not set(cycle["aligned_anchor_ids"]) & chance
    # The scripted record lists mistakes only. The chance misses still count as answered.
    assert cycle["n_without_decision"] == len(cycle["train_ids"]) - len(missed)
    # A miss that repeats gives three right answers, one by chance only the first.
    def gain(images):
        return 3 * len(images - chance) + len(images & chance)

    (screen,) = cycle["draft_screen"]["screens"]
    assert screen["pass"] and screen["first_reading"] == {"good": len(missed), "bad": 0}
    assert set(screen["good_ids"]) == missed and len(screen["reask_runs"]) == 4
    assert (screen["gain"], screen["readings"]) == (gain(missed), 3)
    flagged = {i for i in state["splits"]["test_ids"] if truth[i] == "flag"}
    assert cycle["gate_reask"]["counts"] == "sum" and cycle["status"] == "accepted"
    flips = cycle["gate"]["flips"]
    assert set(flips["good_ids"]) == flagged and flips["gain"] == gain(flagged)
    assert {key: flips[key] for key in exp.FLIP_TOTALS} == cycle["gate_reask"]["after_reask"]
    # Judged by request of ten, and the rates are averages over the three readings.
    assert 0 < flips["requests"] <= len(state["splits"]["test_ids"]) // 10
    assert flips["sign_p"] == pytest.approx(1 / 2 ** flips["requests"], abs=1e-6)
    assert cycle["gate"]["recall_after"] == pytest.approx(gain(flagged) / 3 / len(flagged), abs=1e-5)
    assert f"{gain(flagged):+d} right answers over 3 readings" in cycle["gate"]["rule"]["reason"]
    # The drafter is told how changes are counted.
    assert "is asked 3 times with and without the edit" in str(messages[0])


def test_a_lucky_draft_fails_the_graphs_training_check(noisy):
    flagged = sorted(i for i, label in noisy["truth"].items() if label == "flag")
    lasting = set(flagged[::3])

    def judge(label, i):
        ours = "screen 1" in label and "current" not in label
        if ours or i in lasting or noisy["first"](label):
            # Right in its first reading only, where the current version is wrong only then.
            return noisy["truth"][i] if ours and noisy["first"](label) else noisy["redraft"](label, i)
        return noisy["truth"][i]

    state, messages, _ = noisy["go"](reply(title="Lucky"), reply(), judge=judge)
    (cycle,) = [c for c in state["cycles"] if c["k"]]
    first, second = cycle["draft_screen"]["screens"]
    assert first["first_reading"]["good"] > first["first_reading"]["bad"] == 0
    assert not first["pass"] and first["gain"] < 0 and "less often" in first["reason"] and second["pass"]
    told = json.loads(messages[1][-1]["content"])
    assert "was asked 3 times with and without it" in told["instruction"]
    assert told["screen_result"]["gain"] == first["gain"]


@pytest.fixture
def meeting(noisy, monkeypatch):
    """Each of the four rechecks of a change waits for the other three before it starts."""
    read, others = graph_cli._run_child, threading.Barrier(4, timeout=20)

    def judges(then=read):
        def judge(**asked):
            if "re-ask" not in asked["label"]:
                return read(**asked)
            others.wait()
            return then(**asked)

        monkeypatch.setattr(graph_cli, "_run_child", judge)

    return judges


def test_the_four_rechecks_of_a_change_run_side_by_side(noisy, meeting, monkeypatch):
    meeting()
    judge, open_requests = graph_cli._run_child, {}
    monkeypatch.setattr(graph_cli, "_run_child", lambda **asked: (
        open_requests.update({asked["label"]: asked["concurrency"]}), judge(**asked))[1])
    state, _, _ = noisy["go"](reply(), options=["--concurrency", "24"])
    (cycle,) = [c for c in state["cycles"] if c["k"]]
    (screen,) = cycle["draft_screen"]["screens"]
    # Together they keep no more requests open than one large pass.
    assert open_requests["k1 draft screen 1"] == 24 and open_requests["k1 train batch current r2"] == 12
    assert {n for label, n in open_requests.items() if "re-ask" in label} == {6}
    # Whoever ends first, the record lists them in one order, and each pass once.
    for runs in (screen["reask_runs"], cycle["gate_reask"]["runs"]):
        assert [(run["side"], run["reading"]) for run in runs] == [
            ("current", 2), ("candidate", 2), ("current", 3), ("candidate", 3)]
    passes = [one["run_id"] for one in state["passes"]]
    assert len(set(passes)) == len(passes) == len(open_requests)


@pytest.mark.parametrize("error, ends_with, status", [
    (graph_cli.ExperimentStopped, 130, "stopped"), (graph_cli.BillingRefused, 4, "stopped"),
    (graph_cli.LabelPassFailed, 1, "failed")])
def test_a_pass_that_ends_early_beside_others_counts_what_all_have_cost(
        noisy, meeting, monkeypatch, error, ends_with, status):
    read = graph_cli._run_child

    def then(**asked):
        if "current" in asked["label"]:
            detail = ["out of credit"] if error is graph_cli.BillingRefused else []
            raise error(asked["label"], *detail, run_id=asked["run_id"])
        return read(**asked)

    meeting(then)
    monkeypatch.setattr(graph_cli, "_run_cost", lambda _: 1.0)
    state, _, _ = noisy["go"](reply(), ends_with=ends_with)
    assert state["status"] == state["cycles"][-1]["status"] == status
    assert len(state["passes"]) == 9 and state["cost_usd_total"] == 9


def test_a_failed_paid_pass_runs_again_after_a_pause(monkeypatch):
    monkeypatch.setattr(graph_cli, "_STOP_REQUESTED", False)
    notes, tries = [], []

    def one_pass(works_at, error=graph_cli.LabelPassFailed("lost its connection", "run")):
        tries.append(1)
        if len(tries) < works_at:
            raise error
        return {"run_id": "run"}

    def go(*args, pauses=(.01, .01)):
        tries.clear()
        return graph_cli.with_further_tries(lambda: one_pass(*args), pauses=pauses, note=notes.append)

    assert go(3) == {"run_id": "run"} and len(tries) == 3
    assert len(notes) == 2 and "starts again in 0.01 seconds: lost its connection" in notes[0]
    with pytest.raises(graph_cli.LabelPassFailed):
        go(4)
    # A rehearsal has no pauses. A stop and a refusal for money end the run at once.
    for error, pauses in ((graph_cli.LabelPassFailed("x", "run"), ()),
                          (graph_cli.BillingRefused("x", "no credit"), (.01,)),
                          (graph_cli.ExperimentStopped("x"), (.01,))):
        with pytest.raises(type(error)):
            go(2, error, pauses=pauses)
        assert len(tries) == 1


def test_a_stop_ends_every_pass_that_runs(monkeypatch):
    ended = []

    def child(name, code=None):
        return SimpleNamespace(poll=lambda: code, terminate=lambda: ended.append(name), wait=lambda timeout: 0)

    monkeypatch.setattr(graph_cli, "_CHILDREN", [child("one"), child("over", 0), child("two")])
    monkeypatch.setattr(graph_cli, "_STOP_REQUESTED", False)
    monkeypatch.setattr(graph_cli.retries, "stopping", threading.Event())
    graph_cli._forward_signal(15, None)
    assert ended == ["one", "two"] and graph_cli._STOP_REQUESTED


def test_noise_of_a_kept_rule_is_no_drift_from_the_start(noisy):
    """The reading that let rule 1 in had false alarms by chance. Rule 2 is not blamed for them."""
    truth = noisy["truth"]
    real = sorted(i for i, label in truth.items() if label == "no_flag")
    false_alarms, half = set(real[::40]), set(sorted(i for i in truth if truth[i] == "flag")[::2])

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
    # The first reading of the kept rule holds all false alarms. The gate's rates hold a third of
    # them, as they came in one reading of three. Step 2 reads the images again, and they are gone.
    seen = one["metrics"]["test_candidate"]["system"]["per_class"]["flag"]["fpr"]
    assert 0 < seen < .03
    ended, began, now = ([step["gate"][f"{rate}_{side}"] for rate in ("recall", "fpr")]
                         for step, side in ((one, "after"), (two, "before"), (two, "after")))
    assert (ended, began, now) == ([.5, pytest.approx(seen / 3, abs=1e-5)], [.5, 0], [1, 0])
    start = two["gate"]["rule"]["anchor"]
    assert (start["recall_start"], start["fpr_start"], start["fpr_candidate"]) == (0, 0, 0)


def test_the_graph_refuses_a_rule_whose_first_reading_breaks_too_much(noisy):
    truth = noisy["truth"]
    false_alarms = set(sorted(i for i, label in truth.items() if label == "no_flag")[::12])

    def judge(label, i):
        if truth[i] == "no_flag":
            return "flag" if i in false_alarms and label.startswith("k1 candidate") else "no_flag"
        return "flag" if "candidate" in label or "screen" in label and "current" not in label else "no_flag"

    state, _, _ = noisy["go"](reply(), judge=judge)
    (cycle,) = [c for c in state["cycles"] if c["k"]]
    rule = cycle["gate"]["rule"]
    assert cycle["draft_screen"]["passed"] and cycle["status"] == "skipped"
    assert rule["fpr_after"] < .03 < rule["first_reading"]["fpr_after"] and rule["flip_ok"]
    assert "in the first reading of all images" in rule["reason"]
    assert exp.funnel_stage(cycle) == "rate_limit"


@pytest.mark.parametrize("options", [["--gate-reask", "0"], ["--draft-screen", "off"],
                                     ["--test-mode", "resample", "--gate-objective", "macro_f1"]])
def test_the_graph_option_needs_checks_that_can_repeat(capsys, options):
    argv = ["--area", "Generative_AI", "--policy-version", "v0.1", "--models",
            "openai/gpt-6-luna-low", "--sum-readings", *options]
    assert graph_cli.main(argv) == 2
    assert "--sum-readings needs" in capsys.readouterr().err


# ---- the tree -----------------------------------------------------------------------------------


def _tree(tmp_path, *rounds, **settings):
    """Every third AI image is missed, half of them by chance. LUCKY says yes to all of those once,
    and to some real photos every time. JUMPY finds them all, and says yes to some real photos once."""
    plan, truth, images = _world(dev=120, gate_n=120, fit_n=120)
    asked = Counter()

    def answer(model, image, question):
        key = image.image_id, question.text
        asked[key] += 1
        n, first = int(image.image_id[-3:]), asked[key] == 1
        if question.text == LUCKY:
            return first if truth[image.image_id] == AI else n % 7 == 0
        if question.text in (GOOD, JUMPY):
            return truth[image.image_id] == AI or question.text == JUMPY and first and n % 12 == 0
        return truth[image.image_id] == AI and (n % 3 != 0 or n % 2 == 0 and not first)

    drafter = _drafter_sequence(*rounds)
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter, models=["m1"],
                   routers=[FakeRouter("m1", strategy=answer)], init_tree=cli.starting_tree(_args())[0],
                   **{**dict(k_max=1, batch_n=120, candidates=1, carry_over=0, drafter_feedback="on",
                             examples_mode="contrast", training_screen="on", sum_readings=True), **settings})
    return crank, crank.run(), drafter.seen


def _lasting(ids):
    return {i for i in ids if AI in i and REAL not in i and int(i[-3:]) % 6 == 3}


def _gain(missed):
    """A miss that repeats gives three right answers, one by chance only the first."""
    return 3 * len(_lasting(missed)) + len(missed) - len(_lasting(missed))


def test_the_tree_adds_up_answers_and_shows_only_what_repeats(tmp_path):
    crank, state, seen = _tree(tmp_path, (LUCKY,), (GOOD,), refine_rounds=1)
    (split,) = state["cycles"][1]["splits"]
    missed = {i for i in crank.fit_pool if REAL not in i and int(i[-3:]) % 3 == 0}
    at_leaf = {i for i in crank._seen if REAL in i or i in missed}
    assert split["repeated_mistakes"] == {
        "readings": 3, "wrong_once": len(missed), "wrong_every_time": len(_lasting(missed)),
        "in_requests": sum(any(i in _lasting(missed) for i in group)
                           for group in judge_pass.requests_of(at_leaf))}
    shown = [i for i in split["example_ids"] if REAL not in i]
    assert shown and set(shown) <= _lasting(missed)
    lucky, good = (c["extra"]["training_check"] for c in split["candidates"])
    seen_first = lucky["first_reading"]
    assert seen_first["good"] == len(missed) > seen_first["bad"] > 0
    assert not lucky["pass"] and lucky["gain"] == len(missed) - 3 * seen_first["bad"] < 0
    assert "right answers over 3 readings" in split["candidates"][0]["reject_reason"]
    assert good["pass"] and set(good["good_ids"]) == missed and good["gain"] == _gain(missed)
    # The gate counts in the same way.
    assert split["status"] == "accepted" and split["gate_reask"]["counts"] == "sum"
    gated, flips = {i for i in crank.gate_ids if REAL not in i and int(i[-3:]) % 3 == 0}, split["gate"]["flips"]
    assert set(flips["good_ids"]) == gated and flips["gain"] == _gain(gated)
    assert {key: flips[key] for key in exp.FLIP_TOTALS} == split["gate_reask"]["after_reask"]
    assert flips["requests"] <= len(crank.gate_ids) // 10
    first, second = map(_payload, seen)
    assert "is asked 3 times with and without the question" in first["gate_context"]["training_check"]
    assert "is asked 3 times with and without the edit" in first["gate_context"]["rule"]
    assert "first_reading" not in second["previous_attempts"][0]["training_check"]


def test_the_tree_refuses_a_question_whose_first_reading_breaks_too_much(tmp_path):
    _, state, _ = _tree(tmp_path, (JUMPY,))
    (split,) = state["cycles"][1]["splits"]
    rule = split["gate"]["rule"]
    assert split["candidates"][0]["extra"]["training_check"]["pass"] and split["status"] != "accepted"
    assert rule["fpr_after"] < .03 < rule["first_reading"]["fpr_after"] and rule["flip_ok"]
    assert "in the first reading of all images" in rule["reason"]


def test_a_leaf_without_a_mistake_that_repeats_costs_no_draft(tmp_path):
    plan, truth, images = _world(dev=120, gate_n=120, fit_n=120)
    asked = Counter()

    def answer(model, image, question):
        asked[image.image_id] += 1
        return truth[image.image_id] == AI and (int(image.image_id[-3:]) % 3 != 0 or asked[image.image_id] > 1)

    drafter = _drafter_sequence((GOOD,))
    state = _crank(tmp_path, plan=plan, truth=truth, images=images, drafter=drafter, models=["m1"],
                   routers=[FakeRouter("m1", strategy=answer)], init_tree=cli.starting_tree(_args())[0],
                   k_max=1, batch_n=120, training_screen="on", sum_readings=True).run()
    (split,) = state["cycles"][1]["splits"]
    assert split["status"] == "no_valid_split" and "repeats in every reading" in split["reason"]
    assert not drafter.seen


def test_every_further_reading_of_a_tree_has_its_own_first_answers(tmp_path):
    plan, truth, images = _world(dev=120, gate_n=120, fit_n=120)
    ids = [*plan["fit_ids"], *plan["gate_ids"]]
    root = cli.starting_tree(_args())[0].node("r").question

    def first(wrong):
        return {(i, "m1"): ("yes" if truth[i] == AI and not wrong(int(i[-3:])) else "no", None, None) for i in ids}

    def answer(model, image, question):
        assert question.text != root, "the judge has answered this already"
        return truth[image.image_id] == AI

    readings = [first(lambda n: n % 3 == 0), first(lambda n: n % 6 == 3), first(lambda n: n % 6 == 3)]
    config = tc.TreeConfig(area=plan["area"], models=["m1"], seed=7, k_max=1, batch_n=120, candidates=1,
                           carry_over=0, min_leaf=2, permutations=100, training_screen="on",
                           sum_readings=True)
    kwargs = dict(config=config, plan=plan, truth=truth, images=images, task=GENAI_BINARY,
                  routers=[FakeRouter("m1", strategy=answer)], drafter_chat=_drafter_sequence((GOOD,)),
                  init_tree=cli.starting_tree(_args())[0], log=lambda _: None, root_answers=readings[0])
    state = tc.TreeCrank(**kwargs, out_dir=tmp_path / "run", root_answers_again=readings[1:]).run()
    (split,) = state["cycles"][1]["splits"]
    assert split["status"] == "accepted"
    missed = {i for i in plan["gate_ids"] if REAL not in i and int(i[-3:]) % 3 == 0}
    flips = split["gate"]["flips"]
    assert set(flips["good_ids"]) == missed and flips["gain"] == _gain(missed)
    with pytest.raises(ValueError, match="one more set of first answers"):
        tc.TreeCrank(**kwargs, out_dir=tmp_path / "other")


def test_the_tree_worker_asks_for_the_further_first_answers(tmp_path, manifest, plan, capsys):  # noqa: F811
    doc = json.loads(plan.read_text())
    votes = str(save(tmp_path / "pass", [vote(i) for i in [*doc["fit_ids"], *doc["gate_ids"]]]))
    argv = ["--area", "Generative_AI", "--manifest", str(manifest), "--split-plan", str(plan), "--models", LUNA,
            "--k-max", "1", "--out-root", str(tmp_path / "out"), "--experiment-id", "again",
            "--root-answers", votes, "--training-screen", "on", "--sum-readings"]
    assert cli.main([*argv, "--root-answers-again", votes]) == 2
    assert "2 times, once for each further reading" in capsys.readouterr().err
    assert cli.main([*argv, *["--root-answers-again", votes] * 2]) == 0
    state = json.loads((tmp_path / "out/again/experiment.json").read_text())
    assert state["config"]["sum_readings"] and state["notes"]["root_answer_again_runs"] == [["pass"]] * 2
