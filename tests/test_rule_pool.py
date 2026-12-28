"""Many writers per step in the graph arm: rules are tried out, checked on unseen images, and kept one by one."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import itertools
import json
import re
import shutil
import threading

import pytest

from pipeline import experiment as exp
from pipeline.experiment import UNDECIDED, judge_pass, rule_pool
from pipeline.manifest import load_policy_markdown
from pipeline.providers import anthropic_files
from pipeline.providers.kg_label import BRIEF, BY_EXAMPLE, LABEL_ONLY, example_pictures
from pipeline.scoring.tasks import MNIST_MULTICLASS
from pipeline.tree import question_pool
from scripts import run_experiment as graph_cli
from tests.test_deeper_growth import DEEPER
from tests.test_equal_arms import grow  # noqa: F401 - fixture
from tests.test_hidden_rule import AREA, reply, sets  # noqa: F401 - fixture

QWEN = "local/qwen4-35b-a3b-low"

# ---- the chance test on a rule's own label ------------------------------------------------------


def _digits(*labels):
    return [dict(image_id=str(i), model_id="a", label=label) for i, label in enumerate(labels)]


def test_a_rule_about_one_label_is_tested_on_the_answers_that_involve_it():
    # Six 8s were read as 9 and are right now. Five other digits changed by chance, for the worse.
    truth = {str(i): label for i, label in enumerate("8" * 6 + "1" * 5 + "9" * 3)}
    before = _digits(*"9" * 6, *"1" * 5, *"9" * 3)
    after = _digits(*"8" * 6, *"7" * 5, *"9" * 3)
    changed = [str(i) for i in range(11)]
    one = [[before], [after], changed, truth]
    every = exp.summed_comparison(*one, task=MNIST_MULTICLASS)["flips"]
    own = exp.summed_comparison(*one, task=MNIST_MULTICLASS, about="8")["flips"]
    assert every["sign_p"] == .5 and "about" not in every
    assert own["sign_p"] == pytest.approx(1 / 2**6, abs=1e-6) and own["gain"] == every["gain"] == 1
    assert own["about"] == {"label": "8", "good": 6, "bad": 0, "gain": 6}
    # An answer that leaves the label counts as well: here every 9 goes, three of them wrongly.
    away = exp.summed_comparison([before], [_digits(*"8" * 6, *"1" * 5, *"8" * 3)],
                                 [str(i) for i in (*range(6), 11, 12, 13)], truth,
                                 task=MNIST_MULTICLASS, about="9")["flips"]
    assert (away["about"]["good"], away["about"]["bad"]) == (6, 3)
    check = exp.screen_draft_rule(exp.summed_comparison(*one, task=MNIST_MULTICLASS, about="8"),
                                  chance_level=.05)
    assert check["pass"] and check["about"]["label"] == "8"
    assert "of those that changed to or from 8, 6 and 0, +6" in check["reason"]


# ---- which rule comes next ----------------------------------------------------------------------


def _rule(n, *, favors="8", under="v1", net=3, **more):
    kind = question_pool.Kind("9", "9", "8", ("a", "b"))
    return rule_pool.Rule(dict(summary="s", title="t", rule=f"rule {n}", favors=favors), kind, 1, n, {},
                          under=under, trial=dict(fixed=net + 1, broke=1, net=net), **more)


def test_a_rule_is_tried_out_on_its_mistakes_and_on_a_third_of_the_images():
    truth = {f"i{n:03d}": "9" for n in range(120)}
    requests = judge_pass.requests_of(truth)
    lasting = {requests[7][0], requests[9][0]}
    truth.update(dict.fromkeys(lasting, "8"))
    mine = [*requests[7], *requests[9], *requests[0], *requests[1]]
    assert rule_pool.trial_images(_rule(1), requests, lasting, truth) == mine
    # A rule about several labels goes by the true label of the mistakes its writer saw.
    assert rule_pool.trial_images(_rule(1, favors="several"), requests, lasting, truth) == mine
    assert rule_pool.trial_images(_rule(1, favors="1"), requests, lasting, truth) == []
    # Every request with such a mistake is read, also when that is more than a third.
    many = {group[0] for group in requests[:6]}
    truth.update(dict.fromkeys(many, "8"))
    assert len(rule_pool.trial_images(_rule(1), requests, many, truth)) == 60


def test_only_lasting_mistakes_and_safe_answers_count_when_a_rule_is_tried_out():
    truth = dict(a="8", b="8", c="9", d="9", e="1", f="9", g="9", h="9")
    before = [{**truth, "a": "9", "b": "9"}, {**truth, "a": "9", "d": "8"}]
    after = dict(a="8", b="8", c="8", d="8", e="7")
    trial = rule_pool.tried_out(_rule(1), before, after, truth)
    # b was right once, d was wrong once, and e did not move to the rule's label.
    assert (trial["fixed_ids"], trial["broke_ids"], trial["n_images"]) == (["a"], ["c"], 5)
    # Two of the five safe answers (c, e, f, g, h) were in the trial, and one of the two broke.
    assert (trial["broke_in_all"], trial["net"]) == (2.5, round(1 - 2.5))


def test_an_answer_that_was_cut_off_counts_against_every_rule():
    truth = dict(a="8", b="8", c="9", d="1", e="1")
    before = [{**truth, "a": "9", "b": "9"}] * 2
    after = dict(a="8", b=UNDECIDED, c="9", d=UNDECIDED, e="7")
    # The rule speaks for the 8. That e moved to a 7 is not its doing, but d thought longer because of it.
    trial = rule_pool.tried_out(_rule(1), before, after, truth)
    assert (trial["fixed_ids"], trial["broke_ids"], trial["net"]) == (["a"], ["d"], 0)


def test_a_rule_about_several_labels_answers_for_the_mistakes_it_was_written_for():
    truth = dict(a="8", b="7", c="9", d="1")
    before = [dict(a="9", b="1", c="9", d="1")] * 2
    trial = rule_pool.tried_out(_rule(1, favors="several"), before, dict(a="8", b="7", c="8", d="7"), truth)
    # The changes from 1 to 7 are not about its mistakes, neither the good one nor the bad one.
    assert (trial["fixed_ids"], trial["broke_ids"]) == (["a"], ["c"]) and _rule(1, favors="several").label == "8"


def test_a_writer_can_improve_a_rule_that_fixes_much_and_breaks_much():
    def tried(n, fixed, broke, **more):
        rule = _rule(n, **more)
        rule.trial.update(fixed_ids=fixed, broke_ids=broke)
        return rule

    kind = question_pool.Kind("9", "9", "8", ("a", "b", "c", "d"))
    right = ["r", "s", "t", "u"]
    # The second one covers more mistakes for what it breaks. "x" is no mistake any more, "y" was not right.
    first, second = tried(1, ["a", "b", "x"], ["r", "s"]), tried(2, ["a", "b", "c", "d"], ["r", "s", "t", "y"])
    others = [tried(3, ["a"], ["r"]), tried(4, ["a", "b"], []), tried(5, ["a", "b"], ["r"], favors="1"),
              tried(6, ["a", "b", "c", "d"], ["r"], status="kept"), _rule(7)]
    others[-1].trial = None
    rules = [first, *others, second]
    assert rule_pool.to_improve(rules, kind, right, 0) == (second, ["a", "b", "c", "d"], ["r", "s", "t"])
    assert rule_pool.to_improve(rules, kind, right, 1) == (first, ["a", "b"], ["r", "s"])
    assert rule_pool.to_improve(rules, kind, right, 2)[0] is second
    assert rule_pool.to_improve(others, kind, right, 0) is None
    told = rule_pool.improvement((first, ["a", "b"], ["r", "s"]), ["s"])
    assert (told["rule"], told["mistakes_it_set_right"], told["right_answers_it_turned_wrong"],
            told["turned_wrong"]) == ("rule 1", 2, 2, ["s"])


def test_the_best_rules_come_first_and_old_ones_are_tried_again():
    rules = [_rule(1, net=2), _rule(2, net=5), _rule(3, net=4), _rule(4, net=9, status="kept"),
             _rule(5, net=6, under="v0"), _rule(6, net=0, under="v0")]
    assert [r.writer for r in rule_pool.worth_a_check(rules, under="v1", min_net=3)] == [2, 3]
    assert [r.writer for r in rule_pool.to_read_again(rules, under="v1", most=5)] == [5]
    told = rule_pool.earlier(rules, rules[0].kind, most=2)
    assert [(row["rule"], row["outcome"]) for row in told] == [("rule 4", "kept"), ("rule 5", "not checked yet")]


def test_the_program_counts_how_sure_a_judge_should_be():
    missed = question_pool.Kind("no", "no", "yes", ("a", "b"))
    alarms = question_pool.Kind("yes", "yes", "no", ("k",))
    truth = dict(a="yes", b="yes", c="no", d="yes", e="no", f="no", k="no", l="yes")
    # Under 60% two of three are wrong, under 70% three of four. Under 80 and 90% as many are right as wrong.
    answers = dict(a=("no", .5), b=("no", .55), c=("no", .59), d=("no", .6), e=("no", .7), f=("no", .79),
                   k=("yes", .95), l=("yes", None))
    rules = rule_pool.by_count([missed, alarms], answers, 2, truth)
    assert [r.doc["rule"] for r in rules] == [
        f"Choose yes unless you are at least {n}% sure that the image is no." for n in (60, 70)]
    assert [(r.name, r.label, r.sheet) for r in rules] == [
        ("k2-c1", "yes", {"wrong_ids": ["a", "b"], "right_ids": ["c"]}),
        ("k2-c2", "yes", {"wrong_ids": ["a", "b", "d"], "right_ids": ["c"]})]
    assert all(r.record()["by_count"] and "by_example" not in r.record() for r in rules)
    # What was tried under this policy already is not tried again.
    assert [r.name for r in rule_pool.by_count([missed], answers, 3, truth, known={rules[0].doc["rule"]})] == ["k3-c1"]


def test_the_simplest_set_shows_the_surest_mistakes_of_every_label_in_turn():
    truth = dict(a="8", b="8", c="8", d="9", e="9", f="4", g="4")
    said = dict(a=("9", .6), b=("9", .9), c=("3", .7), d=("4", None), e=("7", .5), f=("4", .99), g=("9", .2))
    # One for each label first, the surest in front. A right answer is never shown, however sure it was.
    in_turn = (("8", "b"), ("9", "e"), ("4", "g"), ("8", "c"), ("9", "d"), ("8", "a"))
    assert rule_pool.surest_mistakes(said, truth, 10) == in_turn
    assert rule_pool.surest_mistakes(said, truth, 3) == in_turn[:3]
    rule = rule_pool.the_surest(said, truth, 2, 4, 1)
    assert (rule.name, rule.doc["rule"], rule.examples) == ("k2-e4", BY_EXAMPLE, in_turn)
    assert rule.sheet == {"wrong_ids": [i for _, i in in_turn], "right_ids": []}


def test_a_judge_is_surest_after_the_shortest_thought_if_that_is_asked_for():
    votes = [dict(model_id=QWEN, confidence=sure, reasoning_tokens=tokens)
             for sure, tokens in ((.99, 900), (.5, 0), (None, 80), (.8, 81))]
    assert [rule_pool.sureness(v) for v in votes] == [.99, .5, None, .8]
    by_thought = [rule_pool.sureness(v, rule_pool.THINKING) for v in votes]
    assert sorted(by_thought, reverse=True) == [by_thought[n] for n in (1, 2, 3, 0)] and by_thought[1] == 1
    with pytest.raises(ValueError, match=f"the answers of {QWEN} do not say how long it thought"):
        rule_pool.sureness(dict(model_id=QWEN, confidence=.9), rule_pool.THINKING)


def test_pictures_drawn_by_chance_have_the_labels_of_the_ones_they_stand_for():
    truth = {f"{label}{n}": label for label in "489" for n in range(30)}
    shown = (("8", "80"), ("9", "91"), ("8", "82"), ("4", "43"))
    sets = [rule_pool.drawn_like(shown, truth, seed=str(n)) for n in range(5)]
    for drawn in sets:
        assert [label for label, _ in drawn] == ["8", "9", "8", "4"] == [truth[i] for _, i in drawn]
        assert len(set(drawn)) == 4
    assert len(set(sets)) == 5 and rule_pool.drawn_like(shown, truth, seed="0") == sets[0]
    with pytest.raises(ValueError):     # There are not as many of them.
        rule_pool.drawn_like(shown, {"80": "8", "91": "9", "43": "4"}, seed="0")


def test_a_rule_gives_up_the_pictures_that_have_no_room():
    def rules():
        return [_rule(1), _rule(2, examples=(("8", "a"), ("9", "b"))),
                _rule(3, examples=(("8", "c"), ("9", "d"), ("4", "e")), by_example=True)]

    for room, left in ((5, {1: 0, 2: 2, 3: 3}), (1, {1: 0, 2: 1, 3: 1}), (0, {1: 0, 2: 0})):
        assert {r.writer: len(r.examples) for r in rule_pool.that_fit(rules(), room)} == left


# ---- a run --------------------------------------------------------------------------------------

WIDE = DEEPER[:DEEPER.index("--first-batch-n")]


@pytest.fixture
def wide(grow, tmp_path, monkeypatch):  # noqa: F811
    """The judges flag nothing at first. What they flag then depends on the rules in their prompt."""
    truth = grow["truth"]
    flagged = sorted(i for i in truth if truth[i] == "flag")
    one, two = set(flagged[::2]), set(flagged[1::2])
    # Mistakes that a second reading does not make.
    shaky: set[str] = set()
    # What the judges flag as soon as they name the label alone.
    odd: set[str] = set()
    # How sure the judges are when they flag nothing. A rule can tell them what to do then.
    sure: dict[str, float] = {}
    # How long they think about an image, and which ones they never finish: always, or with pictures in front.
    thought: dict[str, int] = {}
    endless: set[str] = set()
    endless_with_pictures: set[str] = set()
    reads: dict[str, list[str]] = {}
    prompts: dict[str, str] = {}
    given: dict[str, list] = {}
    sizes: set[int] = set()

    def shows(rules):
        """Pictures alone teach the judges the half that no words describe."""
        return two if BY_EXAMPLE in rules and example_pictures(rules) else set()

    def judge(*, sample_ids, label, models, run_id, policy_version, policy_dir=None, judge_prompt=None, batch_size=None,
              stored_answers=(), **_):
        reads[label], prompts[label], given[label] = list(sample_ids), judge_prompt, stored_answers
        sizes.add(batch_size)
        rules = load_policy_markdown(policy_dir or tmp_path / "policy-graph" / AREA / policy_version)
        caught = (one if "Half one" in rules else set()) | (two if "Half two" in rules else set())
        caught |= shows(rules)
        caught |= one | set(sorted(truth.keys() - {*one, *two})[::3]) if "Too wide" in rules else set()
        if asked := re.search(r"at least (\d+)% sure that the image is no_flag", rules):
            caught |= {i for i, conf in sure.items() if 100 * conf < int(asked[1])}
        caught |= shaky if label.endswith("current r2") else set()
        caught |= odd if judge_prompt == LABEL_ONLY else set()
        folder = tmp_path / "data/runs" / run_id
        (folder / "scoring").mkdir(parents=True)
        cut = set(sample_ids) & (endless | (endless_with_pictures if example_pictures(rules) else set()))
        (folder / "errors.jsonl").write_text("".join(json.dumps(dict(
            image_id=i, model_id=m, reason="parse_failed", record=dict(batch_parse_failure="max_tokens"))) + "\n"
            for i in sorted(cut) for m in models))
        records = [dict(image_id=i, sme_truth=truth[i], votes=[
            dict(image_id=i, model_id=m, label="flag" if i in caught else "no_flag",
                 **({"confidence": sure[i]} if i in sure else {}),
                 **({"reasoning_tokens": thought[i]} if i in thought else {})) for m in models])
            for i in sample_ids if i not in cut]
        for r in records:
            r["misalignment_type"] = ("all_agree" if all(v["label"] == r["sme_truth"] for v in r["votes"])
                                      else "all_wrong")
        (folder / "label_votes.jsonl").write_text("".join(
            json.dumps(v) + "\n" for r in records for v in r["votes"]))
        (folder / "scoring/misalignment.json").write_text(json.dumps({"records": records}))
        return dict(run_id=folder.name, errored_calls=len(cut) * len(models))

    monkeypatch.setattr(graph_cli, "_run_child", judge)

    def go(*titles, options=(), ends=0):
        reads.clear()
        lock, turn, told = threading.Lock(), itertools.cycle(titles), []

        def chat(messages, **_):
            with lock:
                told.append(json.loads(messages[-1]["content"]))
                return reply(title=next(turn))

        monkeypatch.setattr(graph_cli.exp, "fake_drafter_callable", lambda _: chat)
        code = graph_cli.main(["--area", AREA, "--models", "openai/gpt-6-luna-low", *grow["files"], "--seed", "42",
                               "--policy-version", "v0.0", "--screen-scope", "seen", *WIDE, "--k-max", "9",
                               "--draft-attempts", "3", "--writers", "3", *options])
        assert code == ends
        (path,) = (tmp_path / "data/experiments").glob("*/experiment.json")
        state = json.loads(path.read_text())
        return state, [c for c in state["cycles"] if c["k"]], told

    return dict(go=go, reads=reads, truth=truth, one=one, two=two, shaky=shaky, odd=odd, sure=sure, prompts=prompts, sizes=sizes, given=given,
                thought=thought, endless=endless, endless_with_pictures=endless_with_pictures,
                out=tmp_path / "data/experiments")


def test_rules_are_kept_one_a_step_and_the_pool_needs_no_new_writer(wide):
    state, steps, told = wide["go"]("Half one", "Half two", "Nothing")
    assert [c["status"] for c in steps] == ["accepted", "accepted", "skipped"]
    assert ["pool" in c for c in steps] == [True, False, True] and len(told) == 3
    first = steps[0]["pool"]
    assert first["n_rules"] == 3 and [row["rule_id"] for row in first["sheets"]] == ["k1-w1", "k1-w2", "k1-w3"]
    assert {row["title"]: row["status"] for row in state["pool"]} == {
        "Half one": "kept", "Half two": "kept", "Nothing": "ranked"}
    # The second rule was tried out again under the policy with the first one.
    second = next(r for r in state["pool"] if r["rule_id"] == steps[1]["draft_screen"]["screens"][0]["rule_id"])
    assert second["trial"]["step"] == 2 and second["step"] == 1
    # All mistakes are gone, so growth ends and says so.
    assert state["growth_stopped"] == (
        "Growth ended after iteration 3: no kind of mistake was left with two lasting mistakes.")
    assert state["status"] == "completed" and steps[1]["metrics"]["test"]["system"]["accuracy"] == 1


def test_a_rule_from_the_pool_can_be_checked_when_the_mistakes_it_was_written_for_come_and_go(wide, monkeypatch):
    real = rule_pool.sorted_answers

    def sorted_answers(images, *rest):
        # The writers have their sheets now. From the next step on, some of these mistakes do not last.
        wide["shaky"].update(sorted(wide["two"] & set(images))[4:])
        return real(images, *rest)

    monkeypatch.setattr(rule_pool, "sorted_answers", sorted_answers)
    monkeypatch.setenv(anthropic_files.FILES_VAR, "unused")
    state, steps, _ = wide["go"]("Half one", "Half two", "Nothing", options=["--k-max", "2"])
    second = next(r for r in state["pool"] if r["title"] == "Half two")
    assert [c["status"] for c in steps] == ["accepted", "accepted"] and "pool" not in steps[1]
    shown = steps[1]["anchor_ids"]
    gone = wide["shaky"] & set(shown)
    # The step still shows every image its writer saw, with votes only where a mistake is left.
    assert gone and {a["image_id"] for a in steps[1]["anchors"] if not a["votes"]} == gone
    assert second["status"] == "kept" and second["trial"]["fixed"] == 4
    # How photos went to Claude is on the record of the run.
    assert state["claude_photos"] == anthropic_files.BY_FILE_ID


def test_writers_look_at_one_half_and_the_check_uses_the_other(wide):
    state, steps, told = wide["go"]("Half one", "Nothing", "Half two", options=["--k-max", "2", "--short-trials"])
    every = steps[0]["train_ids"]
    look = question_pool.half_to_look_at(every)
    shown = {i for row in steps[0]["pool"]["sheets"] for name in ("wrong_ids", "right_ids", "right_elsewhere_ids")
             for i in row[name]}
    reads = wide["reads"]
    assert shown and shown <= look and set(reads["k1 rule k1-w1 tried out"]) <= look
    assert set(reads["k1 draft screen 1"]) == set(every) - look
    assert reads["k1 train batch"] == every == sorted(every)
    # Short trials only rank the rules: the judges name the label alone. Every other reading is complete.
    assert {name for name, prompt in wide["prompts"].items() if prompt == LABEL_ONLY} == {
        name for name in reads if name.endswith(("tried out", "without a new rule"))}
    # Once per policy they do that without a new rule.
    assert set(reads["k1 answers without a new rule"]) == set(reads["k2 answers without a new rule"]) == look
    assert set(wide["prompts"].values()) == {LABEL_ONLY, BRIEF}
    assert state["growth_stopped"] == "All 2 iterations ran."
    # A kept rule passed partly by luck, so every image is read again, the half of the check too.
    assert reads["k2 train batch"] == every == steps[1]["train_ids"]
    assert steps[1]["metrics"]["train"] and set(reads["k1 train batch current r2"]) == look
    # The step shows the examples of the rule that it checked, and the exchange that wrote it.
    assert set(steps[0]["anchor_ids"]) <= shown and steps[0]["anchors"][0]["votes"]
    packet = told[0]
    assert "training images that no writer has seen" in packet["gate_context"]["training_check"]
    assert len(packet["misaligned_samples"]) == len(packet["aligned_samples"]) == 8
    (folder,) = wide["out"].iterdir()
    drafter = json.loads((folder / "agents/k2-drafter.json").read_text())
    rule = next(r for r in state["pool"] if r["rule_id"] == steps[1]["draft_screen"]["screens"][0]["rule_id"])
    assert json.loads(drafter["raw_response"])["title"] == rule["title"]


def test_a_rule_is_not_blamed_for_what_the_shorter_answer_changes(wide):
    truth = wide["truth"]
    wide["odd"].update(sorted(i for i in truth if truth[i] == "no_flag")[::5])
    wide["odd"].update(sorted(wide["one"])[:6])
    state, _, _ = wide["go"]("Half one", "Nothing", "Nothing 2", options=["--k-max", "1", "--short-trials"])
    trials = {row["title"]: row["trial"] for row in state["pool"]}
    # Six mistakes are gone without any rule. What is left of them in the trial is the rule's own work.
    assert trials["Nothing"]["fixed"] == trials["Nothing"]["broke"] == trials["Nothing 2"]["net"] == 0
    assert trials["Half one"]["broke"] == 0 < trials["Half one"]["fixed"]
    assert not wide["odd"] & set(trials["Half one"]["fixed_ids"])


def test_later_writers_get_a_rule_that_breaks_too_much_and_can_improve_it(wide):
    # "Too wide" catches half of the mistakes and flags as many images that are not to be flagged.
    state, steps, told = wide["go"]("Too wide", options=["--k-max", "2"])
    improving = [p for p in told if "rule_to_improve" in p["gate_context"]]
    assert set(wide["prompts"].values()) == {BRIEF}       # full answers throughout, unless told otherwise
    # The first round has nothing to improve. After that, it is every other writer's task.
    assert [row["improves"] for row in steps[0]["pool"]["sheets"]] == [None] * 3
    improves = [row["improves"] for row in steps[1]["pool"]["sheets"]]
    assert sorted(map(bool, improves)) == [False, True, True] and len(improving) == 2
    assert [row["improves"] for row in state["pool"]] == [None, None, None, *improves]
    truth, named = wide["truth"], set(improves) - {None}
    assert named <= {f"k1-w{n}" for n in (1, 2, 3)} and len(named) == 2      # not the same one twice
    for packet in improving:
        task = packet["gate_context"]["rule_to_improve"]
        fixed = {row["image_id"] for row in packet["misaligned_samples"]}
        broke = set(task["turned_wrong"])
        assert fixed <= wide["one"] and {truth[i] for i in broke} == {"no_flag"} and len(broke) == 8
        assert broke <= {row["image_id"] for row in packet["aligned_samples"]}
        assert task["mistakes_it_set_right"] >= 8 and "find what tells them apart" in task["how"]


def test_a_rule_can_come_with_pictures_and_some_rules_need_no_writer(wide):
    state, steps, told = wide["go"]("Half one", "Nothing", "Nothing 2", options=[
        "--example-pictures", "2", "--rules-by-example", "2", "--k-max", "2"])
    assert (state["example_pictures"], state["rules_by_example"]) == (2, 2) and len(told) == 3
    pool = {row["rule_id"]: row for row in state["pool"]}
    assert list(pool) == ["k1-w1", "k1-w2", "k1-w3", "k1-e1", "k1-e2"]
    assert steps[0]["pool"]["n_rules"] == 5 and len(steps[0]["pool"]["sheets"]) == 3
    assert [r.get("by_example", False) for r in pool.values()] == [False] * 3 + [True] * 2
    # One of each sort was kept. The second one came from the pool, where only written rules are tried again.
    kept = [r for r in pool.values() if r["status"] == "kept"]
    assert [c["status"] for c in steps] == ["accepted", "accepted"] and "pool" not in steps[1]
    assert {r.get("by_example", False) for r in kept} == {False, True}
    assert {r["title"]: r["trial"]["step"] for r in pool.values()} | {"Nothing": 1, "Nothing 2": 1} == {
        "Half one": 2, "Nothing": 1, "Nothing 2": 1, "flag or no_flag by example": 1, "Misread: flag as no_flag": 1}
    # Two mistakes with their true label and two right answers, all from the half that writers may see.
    look, truth = question_pool.half_to_look_at(steps[0]["train_ids"]), wide["truth"]
    for name, row in pool.items():
        # The last one is a set. It shows only mistakes, twelve in all, and there is one kind of them here.
        both = [] if name == "k1-e2" else ["no_flag", "no_flag"]
        assert sorted(e["label"] for e in row["examples"]) == ["flag"] * (2 if both else 12) + both
        assert (row["label"], row["true"]) == (("no_flag", "flag") if both else ("several", "several"))
        assert all(truth[e["image_id"]] == e["label"] and e["image_id"] in look for e in row["examples"])
        assert not {e["image_id"] for e in row["examples"]} & set(row["trial"]["fixed_ids"])
    # The judges get the pictures of both kept rules from the policy itself.
    (graph,) = wide["out"].parents[1].glob(f"policy-graph/{AREA}/{state['current_version']}")
    assert len(example_pictures(load_policy_markdown(graph))) == len({
        e["image_id"] for r in kept for e in r["examples"]})
    assert "together with 4 labeled pictures from your examples" in told[0]["gate_context"]["training_check"]
    (folder,) = wide["out"].iterdir()
    by_hand = [json.loads((folder / f"agents/k{k}-drafter.json").read_text())["messages"] == [] for k in (1, 2)]
    assert by_hand == [c["draft_screen"]["screens"][0]["rule_id"].startswith("k1-e") for c in steps]


def test_after_a_kept_rule_new_examples_are_drawn_from_the_mistakes_that_are_left(wide):
    # Pictures teach the judges the half that no words describe, so in the second step they add nothing.
    state, steps, told = wide["go"]("Nothing", options=[
        "--example-pictures", "2", "--rules-by-example", "2", "--k-max", "2", "--trial-part", "6"])
    assert state["trial_part"] == 6 and [c["status"] for c in steps] == ["accepted", "skipped"]
    assert ["pool" in c for c in steps] == [True, True] and len(told) == 6
    rows = {row["rule_id"]: row for row in state["pool"] if row.get("by_example")}
    assert list(rows) == ["k1-e1", "k1-e2", "k2-e1", "k2-e2"]
    first, second = ({e["image_id"] for n in (1, 2) for e in rows[f"k{k}-e{n}"]["examples"] if e["label"] == "flag"}
                     for k in (1, 2))
    assert first <= wide["one"] | wide["two"] and second <= wide["one"]


def test_one_set_can_show_the_mistakes_that_the_judge_was_surest_of(wide, monkeypatch):
    # Nothing is kept here, so a second round finds the same mistakes.
    monkeypatch.setattr(rule_pool, "worth_a_check", lambda *_, **__: [])
    truth = wide["truth"]
    wide["sure"].update({i: .5 + n / 1000 for n, i in enumerate(sorted(truth, key=lambda i: i[::-1]))})
    state, steps, _ = wide["go"]("Nothing", options=[
        "--example-pictures", "2", "--rules-by-example", "2", "--surest-mistakes", "--k-max", "2"])
    assert (state["surest_mistakes"], state["sure_by"]) == (True, "confidence") and "max_pictures" not in state
    sets = {row["rule_id"]: row for row in state["pool"] if row.get("by_example")}
    # It takes the place of the last set, once. Showing it again would teach nothing new.
    assert [row["title"] == "Misread: the surest mistakes" for row in sets.values()] == [False, True, False, False]
    look = question_pool.half_to_look_at(steps[0]["train_ids"])
    missed = sorted((i for i in look if truth[i] == "flag"), key=wide["sure"].get, reverse=True)
    assert [e["image_id"] for e in sets["k1-e2"]["examples"]] == missed[:12]


OWN_CARD = ["--models", QWEN, "--batch-size", "1", "--example-pictures", "2", "--rules-by-example", "2"]
BY_THOUGHT = [*OWN_CARD, "--surest-mistakes", "--sure-by", "thinking"]


def test_the_surest_mistakes_can_be_the_ones_it_thought_about_the_least(wide, monkeypatch):
    monkeypatch.setattr(rule_pool, "worth_a_check", lambda *_, **__: [])
    truth = wide["truth"]
    # What the judge says about itself points the other way.
    order = sorted(truth, key=lambda i: i[::-1])
    wide["thought"].update({i: 100 + n for n, i in enumerate(order)})
    wide["sure"].update({i: .5 + n / 1000 for n, i in enumerate(order)})
    state, steps, _ = wide["go"]("Nothing", options=[*BY_THOUGHT, "--k-max", "1"])
    assert state["sure_by"] == "thinking"
    (shown,) = [row["examples"] for row in state["pool"] if row["title"] == "Misread: the surest mistakes"]
    look = question_pool.half_to_look_at(steps[0]["train_ids"], {}, judge_pass.PER_REQUEST)
    missed = sorted((i for i in look if truth[i] == "flag"), key=wide["thought"].get)
    assert [e["image_id"] for e in shown] == missed[:12]


def test_growth_by_thought_ends_if_the_server_does_not_say_how_long_it_was(wide, capsys):
    state, _, _ = wide["go"]("Nothing", options=[*BY_THOUGHT, "--k-max", "1"], ends=1)
    assert state["status"] == "failed" and "do not say how long it thought" in capsys.readouterr().err


def test_pictures_that_make_the_judge_think_too_long_are_worth_no_check(wide):
    truth = wide["truth"]
    # Pictures teach it half of what it missed. Here they also cost it two thirds of its right answers.
    wide["endless_with_pictures"].update(i for n, i in enumerate(sorted(truth)) if truth[i] == "no_flag" and n % 3)
    state, (step,), _ = wide["go"]("Never asked", options=[
        *OWN_CARD, "--writers", "0", "--k-max", "1", "--trial-part", "1"])
    trials = [row["trial"] for row in state["pool"]]
    assert len(trials) == 2 and all(t["broke"] > t["fixed"] > 40 and t["net"] < 0 for t in trials)
    assert step["status"] == "skipped" and state["status"] == "completed"


def test_growth_does_not_start_with_a_limit_that_cuts_off_most_answers(wide, capsys):
    # A few images that it never finishes are wrong answers, from the first reading on.
    truth = wide["truth"]
    wide["endless"].update(sorted(truth)[::10])
    state, (step,), _ = wide["go"]("Half one", options=["--models", QWEN, "--batch-size", "1", "--k-max", "1"])
    assert step["status"] == "accepted"
    start = state["cycles"][0]
    assert start["errored_calls"] == len(wide["endless"] & set(state["splits"]["test_ids"])) > 3
    shutil.rmtree(wide["out"])
    wide["endless"].update(sorted(truth)[::2], sorted(truth)[1::4])
    state, steps, told = wide["go"]("Half one", options=["--models", QWEN, "--batch-size", "1"], ends=1)
    assert state["status"] == "failed" and steps == told == []
    assert "gave no answer for 375 of 500 images: 375 cut off at the limit (max_tokens)" in capsys.readouterr().err


def test_a_graph_never_shows_more_pictures_than_it_may(wide):
    state, steps, told = wide["go"]("Half one", "Nothing", "Nothing 2", options=[
        "--example-pictures", "2", "--rules-by-example", "2", "--max-pictures", "5", "--k-max", "2",
        "--trial-part", "6"])
    assert state["max_pictures"] == 5 and [c["status"] for c in steps] == ["accepted", "accepted"]
    pool = {row["rule_id"]: row for row in state["pool"]}
    # The set would show twelve.
    assert [len(pool[name]["examples"]) for name in ("k1-e1", "k1-e2")] == [4, 5]
    shown = [len(example_pictures(load_policy_markdown(wide["out"].parents[1] / f"policy-graph/{AREA}/{version}")))
             for version in (c["new_version"] for c in steps)]
    assert shown[0] in (4, 5) and shown[1] == 5
    # In the second step a rule brings only the pictures that still fit.
    later = [row for row in pool.values() if row["trial"] and row["trial"]["step"] == 2]
    assert later and {len(row["examples"]) for row in later} == {5 - shown[0]}
    assert "together with 4 labeled pictures from your examples" in told[0]["gate_context"]["training_check"]


@pytest.mark.parametrize("options, needs", [
    (["--example-pictures", "2", "--rules-by-example", "1", "--surest-mistakes"], "--surest-mistakes needs"),
    (["--example-pictures", "2", "--rules-by-example", "4", "--clusters", "2", "--surest-mistakes"],
     "--surest-mistakes needs"),
    (["--sure-by", "thinking"], "--sure-by thinking needs --surest-mistakes"),
    (["--example-pictures", "2", "--rules-by-example", "2", "--surest-mistakes", "--sure-by", "thinking"],
     "one judge that thinks on a card of our own"),
    ([*BY_THOUGHT, "--models", "local/qwen4-35b-a3b"], "one judge that thinks on a card of our own"),
    ([*BY_THOUGHT, "--models", f"{QWEN},local/inkling-2-mini"], "one judge that thinks on a card of our own"),
    (["--max-pictures", "10"], "--max-pictures needs --example-pictures"),
    (["--example-pictures", "2", "--max-pictures", "-1"], "--max-pictures needs --example-pictures")])
def test_choices_about_pictures_need_pictures(capsys, options, needs):
    code = graph_cli.main(["--area", AREA, "--models", "openai/gpt-6-luna-low", "--seed", "42",
                           "--policy-version", "v0.0", "--screen-scope", "seen", *WIDE, "--writers", "3", *options])
    assert code == 2 and needs in capsys.readouterr().err


def test_a_mistake_is_shown_next_to_the_other_one_of_its_pair():
    kind = question_pool.Kind("no", "no", "yes", ("a", "b", "c", "d"))
    truth = dict.fromkeys("abcd", "yes") | dict.fromkeys("klmnop", "no")
    sheet = question_pool.Sheet(kind, ("a", "b", "c", "d"), ("m", "n", "o", "p"), ())
    # The judges got the partners of a, b and c right. The one of d they did not, so another one stands in.
    beside = dict(a="k", b="l", c="m", k="a", l="b", m="c")
    for seed in range(20):
        shown = dict((i, label) for label, i in rule_pool.pictures(sheet, 3, truth, seed=str(seed), beside=beside))
        wrong = [i for i in shown if truth[i] == "yes"]
        assert len(wrong) == 3 == len(shown) - 3 and all(truth[i] == label for i, label in shown.items())
        partners = {beside[i] for i in wrong if i in beside}
        assert partners <= shown.keys() and len(shown.keys() - {*wrong, *partners}) == ("d" in wrong)
        # Without pairs the draw is the one it always was.
        alone = rule_pool.pictures(sheet, 3, truth, seed=str(seed))
        assert alone == rule_pool.pictures(sheet, 3, truth, seed=str(seed), beside={}) and len(alone) == 6


def test_a_graph_can_grow_from_examples_alone(wide, monkeypatch):
    real, truth = graph_cli.load_records, wide["truth"]
    flags, others = ([i for i in sorted(truth) if truth[i] == label] for label in ("flag", "no_flag"))
    pair = {i: f"pair {n}" for ids in (flags, others) for n, i in enumerate(ids)}
    monkeypatch.setattr(graph_cli, "load_records", lambda *a: [replace(r, pair=pair[r.sample_id]) for r in real(*a)])
    wide["sure"].update({i: .65 if i in wide["one"] else .95 for i in truth})
    state, steps, told = wide["go"]("Never asked", options=[
        "--writers", "0", "--example-pictures", "2", "--rules-by-example", "2", "--rules-by-count",
        "--batch-size", "1", "--idle-rounds", "2"])
    assert told == [] and state["writers"] == 0 and state["status"] == "completed"
    pool = {row["rule_id"]: row for row in state["pool"]}
    assert [name for name in pool if name.startswith("k1")] == ["k1-e1", "k1-e2", "k1-c1", "k1-c2", "k1-c3"]
    # One set of pictures and one line about how sure to be. Together they set everything right.
    assert [c["status"] for c in steps] == ["accepted", "accepted", "skipped"]
    assert Counter((row.get("by_example", False), row.get("by_count", False)) for row in pool.values()
                   if row["status"] == "kept") == {(True, False): 1, (False, True): 1}
    assert steps[1]["metrics"]["test"]["system"]["accuracy"] == 1
    assert state["growth_stopped"].endswith("no kind of mistake was left with two lasting mistakes.")
    assert steps[0]["pool"] == {"sheets": [], "n_rules": 5}
    # Pairs stay in one half, and each mistake is shown next to the other one of its pair.
    look = {i for name, ids in wide["reads"].items() if name.endswith("tried out") for i in ids}
    check = set(wide["reads"]["k1 draft screen 1"])
    assert not {pair[i] for i in look} & {pair[i] for i in check}
    shown = [e["image_id"] for e in pool["k1-e1"]["examples"]]
    assert len(shown) == 4 and Counter(pair[i] for i in shown) == dict.fromkeys({pair[i] for i in shown}, 2)


def test_growth_without_writers_ends_after_idle_rounds(wide, monkeypatch):
    monkeypatch.setattr(rule_pool, "worth_a_check", lambda *_, **__: [])
    state, steps, told = wide["go"]("Never asked", options=[
        "--writers", "0", "--example-pictures", "2", "--rules-by-example", "2", "--idle-rounds", "2"])
    assert len(steps) == 2 and told == [] and {row["rule_id"] for row in state["pool"]} == {
        "k1-e1", "k1-e2", "k2-e1", "k2-e2"}
    assert state["growth_stopped"] == (
        "Growth ended after iteration 2: 2 rounds of drafts by example in a row gave no rule that was kept.")


def test_with_one_image_per_request_every_image_counts_by_itself(wide):
    _, steps, _ = wide["go"]("Half one", options=["--batch-size", "1", "--k-max", "1"])
    flips = steps[0]["gate"]["flips"]
    assert wide["sizes"] == {1} and flips["requests"] == flips["good"] == len(flips["good_ids"]) > 100


@pytest.mark.parametrize("options", [
    ["--example-pictures", "2"], ["--writers", "3", "--rules-by-example", "2"], ["--rules-by-example", "2"],
    ["--writers", "3", "--example-pictures", "-1"]])
def test_example_pictures_need_a_pool_of_rules_and_the_brief_prompt(capsys, options):
    code = graph_cli.main(["--area", AREA, "--models", "openai/gpt-6-luna-low", "--seed", "42",
                           "--policy-version", "v0.0", "--screen-scope", "seen", *WIDE, *options])
    assert code == 2 and "--example-pictures needs --writers" in capsys.readouterr().err


def test_growth_ends_after_five_rounds_without_a_kept_rule(wide):
    state, steps, told = wide["go"]("Nothing")
    assert len(steps) == 5 and len(told) == 15 and {c["status"] for c in steps} == {"skipped"}
    assert state["growth_stopped"] == (
        "Growth ended after iteration 5: 5 rounds of 3 writers in a row gave no rule that was kept.")
    assert "no rule set 3 more answers right" in steps[0]["error"]
    # Nothing changed, so the training images are read once, and later writers learn what was tried.
    assert [len(c["train_ids"]) > 0 for c in steps] == [True, *[False] * 4]
    assert "earlier_rules_for_these_mistakes" not in told[0]["gate_context"]
    assert told[-1]["gate_context"]["earlier_rules_for_these_mistakes"][0]["set_right"] == 0


def test_a_round_in_which_every_writer_fails_stops_the_run(wide, monkeypatch):
    def broken(messages, **_):
        raise RuntimeError("no connection")

    monkeypatch.setattr(graph_cli.exp, "fake_drafter_callable", lambda _: broken)
    monkeypatch.setattr(graph_cli, "DRAFT_RETRIES", 0)
    with monkeypatch.context() as patched:
        patched.setattr(graph_cli.exp, "fake_drafter_callable", lambda _: broken)
        code = graph_cli.main(["--area", AREA, "--models", "openai/gpt-6-luna-low", "--seed", "42",
                               "--policy-version", "v0.0", "--screen-scope", "seen", *WIDE,
                               "--writers", "2", *wide.get("files", [])])
    assert code != 0


@pytest.mark.parametrize("options, needs", [
    (["--writers", "3"], "--writers and --rules-by-example need"),
    (["--writers", "-1"], "--writers and --rules-by-example need"),
    (["--writers", "3", *DEEPER, "--redraft-images", "2"], "--writers and --rules-by-example need"),
    (["--start-answers", "votes.jsonl"], "--start-answers needs one image per request")])
def test_settings_that_do_not_fit_together_are_refused(capsys, options, needs):
    code = graph_cli.main(["--area", AREA, "--models", "openai/gpt-6-luna-low", "--seed", "42",
                           "--policy-version", "v0.0", "--screen-scope", "seen", *options])
    assert code == 2 and needs in capsys.readouterr().err


def test_the_first_readings_take_over_what_was_answered_before(wide):
    state, steps, _ = wide["go"]("Half one", "Nothing", "Nothing 2", options=[
        "--batch-size", "1", "--k-max", "2", "--start-readings", "3",
        "--start-answers", "one/votes", "two/votes", "--start-answers", "three/votes"])
    assert state["start_answers"] == [["one", "two"], ["three"]] and steps[0]["status"] == "accepted"
    given = {label: [path.parent.name for path in paths] for label, paths in wide["given"].items() if paths}
    # Only readings of the starting question. A third one has nothing to take over.
    assert given == {"baseline validation (gate) eval": ["one", "two"], "baseline reading 2": ["three"],
                     "k1 train batch": ["one", "two"], "k1 train batch current r2": ["three"]}
    assert {"baseline reading 3", "k2 train batch"} <= wide["given"].keys()


def test_a_rule_can_move_the_line_between_the_two_labels_without_a_writer(wide):
    truth = wide["truth"]
    wide["sure"].update({i: .65 if i in wide["one"] | wide["two"] else .95 for i in truth})
    state, steps, told = wide["go"]("Nothing", options=["--rules-by-count", "--k-max", "2"])
    lines = [row for row in state["pool"] if row.get("by_count")]
    assert state["rules_by_count"] and [row["title"] for row in lines] == [
        f"flag unless at least {n}% sure" for n in (70, 80, 90)]
    # One of them sets every mistake right, so growth is over.
    (kept,) = (row for row in state["pool"] if row["status"] == "kept")
    assert kept in lines and steps[0]["status"] == "accepted" and len(told) == 3
    assert steps[0]["metrics"]["test"]["system"]["accuracy"] == 1
    (graph,) = wide["out"].parents[1].glob(f"policy-graph/{AREA}/{state['current_version']}")
    assert kept["rule"] in load_policy_markdown(graph)
