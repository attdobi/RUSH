"""``--clusters``: a graph that grows in several places at once. Scripted judges and writers, no paid calls."""
from __future__ import annotations

import json
import re
import shutil
from collections import Counter

import pytest

from pipeline.draft_validation import sync_declared_edges, validate_candidate
from pipeline.experiment import rule_clusters, rule_pool
from pipeline.experiment.rule_writer import RuleWriter
from pipeline.manifest import load_policy_markdown
from pipeline.providers import kg_label
from pipeline.tree import question_pool
from pipeline.tree.question_pool import Kind
from scripts import growth_funnel, summarize_study
from scripts import run_experiment as graph_cli
from tests.test_equal_arms import grow  # noqa: F401 - fixture
from tests.test_hidden_rule import AREA, REPO, sets  # noqa: F401 - fixture
from tests.test_rule_pool import _rule, wide  # noqa: F401 - fixture

PHOTOS = kg_label.task_of("Generative_AI")


def kind(label, true, n, start=0):
    return Kind(label, label, true, tuple(f"{true}{label}{i:03d}" for i in range(start, start + n)))


# ---- which mistakes belong together -------------------------------------------------------------


def test_every_kind_of_mistake_is_a_cluster_and_the_smallest_wait():
    kinds = [kind("4", "9", 30), kind("9", "4", 20), kind("1", "7", 12), kind("5", "3", 2)]
    found = rule_clusters.clusters(kinds, {}, 3)
    assert [(one.title, len(one.mistakes)) for one in found] == [
        ("9 read as 4", 30), ("4 read as 9", 20), ("7 read as 1", 12)]
    # Without reasons there is nothing to divide a kind by.
    assert len(rule_clusters.clusters(kinds, {}, 8)) == 4 and rule_clusters.clusters([], {}, 8) == []


def test_a_kind_that_had_drafts_makes_room_for_the_smaller_ones():
    kinds = [kind("4", "9", 60), kind("9", "4", 20), kind("1", "7", 12), kind("5", "3", 11), kind("2", "3", 9)]
    had, rounds = Counter(), []
    for _ in range(3):
        found = rule_clusters.clusters(kinds, {}, 3, had=had)
        rounds.append([one.label for one in found])
        question_pool.share_out(found, 4, had, each=True)
    # The two largest kinds have mistakes enough for more drafts. The smaller ones take turns.
    assert rounds == [["4", "9", "1"], ["4", "9", "5"], ["4", "9", "2"]]


def test_two_kinds_are_divided_by_the_words_of_the_judges_until_there_are_enough():
    missed, alarms = kind("not_gen_ai", "gen_ai", 40), kind("gen_ai", "not_gen_ai", 9)
    # The question's words in any form, small words, words that only judge and words about the file say
    # nothing about what is in an image.
    reasons = {i: "Real photograph with natural lighting" for i in missed.mistakes}
    for n, i in enumerate(missed.mistakes):
        reasons[i] += ", detailed skin" if n < 18 else ", soft fabric" if n < 30 else ""
        reasons[i] += ", high resolution, realistic" if n % 2 else ", overly synthetic generation, mostly"
    found = rule_clusters.clusters([missed, alarms], reasons, 4, task=PHOTOS)
    assert [(one.title, len(one.mistakes)) for one in found] == [
        ("gen_ai read as not_gen_ai (detailed)", 18), ("gen_ai read as not_gen_ai (fabric)", 12),
        ("gen_ai read as not_gen_ai", 10), ("not_gen_ai read as gen_ai", 9)]
    # Each mistake is in one cluster, and neither part of a divided one is smaller than a writer's sheet.
    assert Counter(i for one in found for i in one.mistakes) == Counter((*missed.mistakes, *alarms.mistakes))
    assert min(len(one.mistakes) for one in found) >= rule_clusters.LEAST == question_pool.SHOWN
    # Nothing is left that would divide one of them, so there are no more than these.
    assert rule_clusters.clusters([missed, alarms], reasons, 12, task=PHOTOS) == found
    # A word that the graph has a node for already goes first, so that its rules stay together.
    used = {("not_gen_ai", "gen_ai", "skin")}
    assert [one.words for one in rule_clusters.clusters([missed, alarms], reasons, 3, task=PHOTOS, used=used)] == [
        (), ("skin",), ()]


def test_every_cluster_gets_a_writer_before_one_gets_a_second():
    kinds = rule_clusters.clusters([kind("4", "9", 60), kind("9", "4", 6), kind("1", "7", 3)], {}, 3)
    alone = [one.label for one, _ in question_pool.share_out(kinds, 4, Counter())]
    each = [one.label for one, _ in question_pool.share_out(kinds, 4, Counter(), each=True)]
    assert (alone, each) == (["4"] * 4, ["4", "9", "1", "4"])
    # With fewer drafts than clusters, the clusters take turns.
    few, had = rule_clusters.clusters([kind("4", "9", 10), kind("9", "4", 8), kind("1", "7", 6)], {}, 3), Counter()
    turns = [[one.label for one, _ in question_pool.share_out(few, 2, had, each=True)] for _ in range(2)]
    assert turns == [["4", "9"], ["1", "4"]]


# ---- which rules are checked at the same time ---------------------------------------------------


def _tried(n, fixed, broke=0, **more):
    rule = _rule(n, **more)
    rule.trial = dict(fixed=len(fixed), fixed_ids=list(fixed), broke=broke, broke_in_all=broke, net=len(fixed) - broke)
    return rule


def test_the_rules_of_one_step_set_different_mistakes_right():
    rules = [_tried(1, "abcdefgh"), _tried(2, "abcdefg"), _tried(3, "ijklm", 1), _tried(4, "hij"), _tried(5, "xyz"),
             _tried(6, "nopq", under="v0"), _tried(7, "no")]
    ask = dict(under="v1", min_net=3)
    assert [r.writer for r in rule_pool.for_different_mistakes(rules, most=8, **ask)] == [1, 3, 5]
    assert [r.writer for r in rule_pool.for_different_mistakes(rules, most=2, **ask)] == [1, 3]
    # One at a time, the second best would be next, although the best one leaves it nothing to do.
    assert [r.writer for r in rule_pool.worth_a_check(rules, **ask)][:2] == [1, 2]
    assert rule_pool.for_different_mistakes(rules[5:], most=8, **ask) == []


def test_the_next_writers_hear_that_validation_refused_a_rule_in_a_group():
    refused, waits = _tried(1, "abc"), _tried(2, "ab")
    refused.tried.append({"step": 1, "outcome": "refused at validation", "rules": 2})
    assert [row["outcome"] for row in rule_pool.earlier([refused, waits], refused.kind)] == [
        "refused at validation, together with others", "not checked yet"]


def test_answers_that_leave_the_rules_label_count_too():
    truth = dict(a="8", b="9", c="8", d="8", e="1", f="8")
    before = [dict(a="9", b="8", c="8", d="8", e="1", f="8")] * 2
    after = dict(a="8", b="9", c="9", d="8", e="7")
    rule = _rule(1, favors="8")
    alone, both = (rule_pool.tried_out(rule, before, after, truth, both_ways=n) for n in (False, True))
    assert (alone["fixed_ids"], alone["broke_ids"]) == (["a"], [])
    # b was a wrong 8, and c is a right 8 that the rule turned into a 9. Three of the four safe answers were read.
    assert (both["fixed_ids"], both["broke_ids"], both["net"]) == (["a", "b"], ["c"], round(2 - 4 / 3))
    requests = [[i] for i in truth]
    assert rule_pool.trial_images(rule, requests, {"a", "b"}, truth, part=6) == ["a"]
    assert rule_pool.trial_images(rule, requests, {"a", "b"}, truth, part=6, said=before[0]) == ["a", "b"]


def test_the_limit_for_rules_that_are_checked_together():
    level = rule_clusters.shared_level
    assert level([.03, .001, .2, .02], .05) == pytest.approx(.0375)       # three of four pass
    assert level([.03], .05) == .05 and level([.03, .04], .05) == .05
    assert level([.03, .9, .9], .05) == pytest.approx(.05 / 3)            # none does
    assert level([], .05) == .05


# ---- where they stand in the graph --------------------------------------------------------------

LABELS = {"Generative_AI": ("gen_ai", "not_gen_ai"), "MNIST_Digits": ("9", "4"), AREA: ("flag", "no_flag")}


@pytest.mark.parametrize("area", LABELS)
def test_rules_hang_below_the_node_of_their_cluster_and_the_judges_read_the_rules_alone(area, tmp_path):
    writer, (one, other) = RuleWriter(area), LABELS[area]
    base = shutil.copytree(REPO / f"policy-graph/{area}/v0.0", tmp_path / "v0")
    whole = rule_clusters.Cluster(other, other, one, ("a", "b"))
    part = rule_clusters.Cluster(other, other, one, ("c",), ("stroke",))
    said = []
    for n, cluster in enumerate((part, whole, part), start=1):
        said.append(f"Look at the outline first, whatever the color is, in case {'I' * n}.")
        doc = dict(summary="Look at the outline.", title=f"Outline {'I' * n}", rule=said[-1], favors=one)
        files, removed, _ = writer.place(doc, base_dir=base)
        files = rule_clusters.under_its_cluster(files, cluster, base_dir=base, prefix=writer.prefix, area=area)
        assert validate_candidate(base_dir=base, files=files, removed=removed) == []
        # The first rule of a cluster brings its nodes along. Later ones find them.
        assert len(files) == (3 if n == 1 else 1)
        grown = shutil.copytree(base, tmp_path / f"v{n}")
        for name, text in files.items():
            (grown / name).write_text(text)
        sync_declared_edges(base_dir=base, out_dir=grown, files=files)
        base = grown
    top, below = (f"{writer.prefix}.learned.cluster_00{n}" for n in (1, 2))
    links = {e["source_node_id"]: e["target_node_id"] for e in json.loads((base / "edges.json").read_text())}
    assert links == {top: f"{writer.prefix}.root", below: top, **{
        f"{writer.prefix}.learned.rule_00{n}": node for n, node in ((1, below), (2, top), (3, below))}}
    policy = load_policy_markdown(base)
    assert f"title: {one} read as {other} (stroke)\n" in policy and kg_label.learned_rules(policy, area) == said
    prompt = kg_label.brief_prompt(policy, area=area)[1]
    assert prompt.endswith("\n\nRules\n" + "\n".join(f"- {rule}" for rule in said)) and "read as" not in prompt


def test_no_other_new_node_may_join_with_a_node_below_it(tmp_path):
    base = REPO / f"policy-graph/{AREA}/v0.0"
    cluster = rule_clusters.Cluster("no_flag", "no_flag", "flag", ("a",))
    doc = dict(summary="Look at the outline.", title="Outline", rule="Look at the outline first.", favors="flag")
    files = rule_clusters.under_its_cluster(
        RuleWriter(AREA).place(doc, base_dir=base)[0], cluster, base_dir=base, prefix="FD", area=AREA)
    assert validate_candidate(base_dir=base, files=files, removed=[]) == []
    renamed = {name.replace("cluster_001", "rule_009"): text.replace("cluster_001", "rule_009")
               for name, text in files.items()}
    assert validate_candidate(base_dir=base, files=renamed, removed=[]) == ["missing_parent_edge"]


# ---- a run --------------------------------------------------------------------------------------


@pytest.fixture
def judges(wide, monkeypatch):  # noqa: F811
    """The scripted judges of ``wide``, with a reason for every answer and with what a test adds to them."""
    says = {"reason": lambda i: "", "extra": lambda label, rules: set()}
    real = graph_cli._run_child

    def child(**asked):
        out = real(**asked)
        folder = asked.get("policy_dir") or wide["out"].parents[1] / "policy-graph" / AREA / asked["policy_version"]
        more = says["extra"](asked["label"], load_policy_markdown(folder))
        path = wide["out"].parents[1] / "data/runs" / out["run_id"] / "label_votes.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row["justification"] = says["reason"](row["image_id"])
            row["label"] = "flag" if row["image_id"] in more else row["label"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return out

    monkeypatch.setattr(graph_cli, "_run_child", child)
    return says


def graph_of(wide, state):  # noqa: F811
    """Title and parent of every node in the policy that a run ended with."""
    folder = wide["out"].parents[1] / "policy-graph" / AREA / state["current_version"]
    texts = {path.stem: path.read_text() for path in folder.glob("*.md")}
    title = {name: re.search(r"^title: (.+)$", text, re.M)[1] for name, text in texts.items()}
    above = {name: re.search(r"^parent: (.+)$", text, re.M)[1] for name, text in texts.items()}
    return {title[name]: title.get(above[name]) for name in texts}


def test_several_rules_join_the_graph_in_one_step(wide, judges):  # noqa: F811
    state, steps, told = wide["go"]("Half one", "Half two", "Nothing", options=["--clusters", "3"])
    # One at a time this takes two steps. Here the first step sets everything right.
    assert [c["status"] for c in steps] == ["accepted", "skipped"] and len(told) == 3
    assert steps[0]["metrics"]["test"]["system"]["accuracy"] == 1 and state["clusters"] == 3
    assert {row["title"]: row["status"] for row in state["pool"]} == {
        "Half one": "kept", "Half two": "kept", "Nothing": "ranked"}
    kept = {row["rule_id"] for row in state["pool"] if row["status"] == "kept"}
    assert set(steps[0]["rule_ids"]) == kept and {row["cluster"] for row in state["pool"]} == {"flag read as no_flag"}
    assert steps[0]["pool"]["clusters"] == [
        {"cluster": "flag read as no_flag", "n_mistakes": steps[0]["repeated_mistakes"]["to_look_at"]}]
    # Each was checked by itself, then both together, all on the half that no writer saw. Validation came once.
    screen = steps[0]["draft_screen"]
    first, second, both = screen["screens"]
    assert {first["rule_id"], second["rule_id"]} == set(both["rule_ids"]) == kept and "rule_id" not in both
    assert screen["n_drafts"] == 2 and first["pass"] and second["pass"] and both["pass"]
    assert both["gain"] == first["gain"] + second["gain"] > max(first["gain"], second["gain"])
    # Two limits for two rules, and one for what they do together.
    assert first["chance_level"] == second["chance_level"] == both["chance_level"] == .05
    look = question_pool.half_to_look_at(steps[0]["train_ids"])
    check = [set(ids) for name, ids in wide["reads"].items() if re.fullmatch(r"k1 draft screen \d", name)]
    assert check == [set(steps[0]["train_ids"]) - look] * 3
    assert sum("candidate validation" in name for name in wide["reads"]) == 1
    # What they saw and what each rule says is on the record of the step.
    assert steps[0]["rule_focus"]["summary"].startswith("2 rules at once: Half ")
    assert [row["title"] for row in steps[0]["learned"] if "rule" in row] and all(r["accepted"] for r in steps[0]["learned"])
    seen = {i for row in state["pool"] if row["status"] == "kept" for sheet in steps[0]["pool"]["sheets"]
            if sheet["rule_id"] == row["rule_id"] for i in sheet["wrong_ids"]}
    assert set(steps[0]["anchor_ids"]) == seen
    assert graph_of(wide, state) == {state_root(): None, "flag read as no_flag": state_root(),
                                     "Half one": "flag read as no_flag", "Half two": "flag read as no_flag"}
    # The report of a study counts both rules, and names the change that validation read once.
    rows = [row for row in summarize_study.steps_of("graph", state) if row[0] == 1]
    assert [row[-1] for row in rows] == ["passed its own check", "passed its own check", "kept"]
    assert rows[2][1] == "; ".join(row.get("rule") or row["title"] for row in steps[0]["learned"])
    assert " steps, 2 rules kept." in summarize_study.grown("graph", state)
    assert [one["step"] for one in summarize_study.growth_points("graph", state)["kept"]] == [1]


def state_root():
    text = (REPO / f"policy-graph/{AREA}/v0.0/FD.root.md").read_text()
    return re.search(r"^title: (.+)$", text, re.M)[1]


def test_a_divided_kind_makes_the_graph_deeper(wide, judges):  # noqa: F811
    judges["reason"] = lambda i: "a closed loop at the top" if i in wide["one"] else "a tail, open at the end"
    state, steps, told = wide["go"]("Half one", "Half two", options=["--clusters", "2", "--writers", "2"])
    names = ["flag read as no_flag", "flag read as no_flag (closed)"]
    clusters = steps[0]["pool"]["clusters"]
    assert sorted(row["cluster"] for row in clusters) == names and all(row["n_mistakes"] >= 8 for row in clusters)
    # Each writer saw mistakes of one cluster only.
    sheets = [set(row["wrong_ids"]) for row in steps[0]["pool"]["sheets"]]
    assert sorted((shown <= wide["one"], shown <= wide["two"]) for shown in sheets) == [(False, True), (True, False)]
    graph = graph_of(wide, state)
    assert graph[names[0]] == state_root() and graph[names[1]] == names[0]
    assert {graph["Half one"], graph["Half two"]} == set(names)
    assert steps[0]["status"] == "accepted" and "closed" not in str(told[0]["gate_context"])


def test_when_validation_refuses_several_rules_the_best_goes_there_by_itself(wide, judges):  # noqa: F811
    others = sorted(i for i, label in wide["truth"].items() if label == "no_flag")

    def clash(label, rules):
        """On validation images the two rules spoil each other's work."""
        return set(others) if "candidate validation" in label and {"Half one", "Half two"} <= set(
            re.findall("Half (?:one|two)", rules)) else set()

    judges["extra"] = clash
    state, steps, told = wide["go"]("Half one", "Half two", "Nothing", options=["--clusters", "3", "--k-max", "3"])
    assert [c["status"] for c in steps] == ["skipped", "accepted", "skipped"]
    both, best = steps[0]["rule_ids"], steps[1]["rule_ids"]
    assert len(both) == 2 and best == both[:1] and "pool" not in steps[1]
    # Its check was paid for in the first step and is not read again.
    assert not any(name.startswith("k2 draft screen") for name in wide["reads"])
    (again,) = steps[1]["draft_screen"]["screens"]
    first = next(row for row in steps[0]["draft_screen"]["screens"] if row.get("rule_id") == best[0])
    assert again["run_id"] == first["run_id"] and again["pass"] and again["cost_usd"] == 0
    pool = {row["rule_id"]: row for row in state["pool"]}
    assert pool[best[0]]["tried"] == [{"step": 1, "outcome": "refused at validation", "rules": 2},
                                      {"step": 2, "outcome": "kept"}]
    # The other one was tried out again under the new policy, and there it is the one that does the harm.
    other = pool[both[1]]
    assert other["trial"]["step"] == 3 and other["status"] == "refused at validation"
    run = growth_funnel.graph(state, most=3, answers=wide["out"].parents[1])
    assert run["fates"]["kept"] == run["fates"]["refused at validation"] == 1 and sum(run["fates"].values()) == 6
    assert run["steps"][0]["checks"][-1]["rule"] == " + ".join(both) == run["steps"][0]["validation"]["rule"]
    assert f"check {' + '.join(both)} (together" in "\n".join(growth_funnel.lines(run))
    fates = [(row[0], row[-1]) for row in summarize_study.steps_of("graph", state)]
    assert fates[:4] == [(1, "passed its own check"), (1, "passed its own check"), (1, "not kept"), (2, "kept")]


def test_the_better_policy_goes_to_validation(wide, judges):  # noqa: F811
    """Two rules that pass alone and disturb each other on the training images: only the best goes on."""
    others = sorted(i for i, label in wide["truth"].items() if label == "no_flag")
    judges["extra"] = lambda label, rules: (
        set(others[::2]) if "draft screen" in label and "Half one" in rules and "Half two" in rules else set())
    state, steps, _ = wide["go"]("Half one", "Half two", "Nothing", options=["--clusters", "3", "--k-max", "1"])
    (step,) = steps
    *_, together, best = step["draft_screen"]["screens"]
    assert not together["pass"] and "The best rule alone sets" in together["reason"] and best["pass"]
    assert step["status"] == "accepted" and step["rule_ids"] == [best["rule_id"]] and len(together["rule_ids"]) == 2
    assert sorted(row["status"] for row in state["pool"]) == ["kept", "ranked", "ranked"]
    # The next answers on this half are the ones under the policy that was kept.
    assert step["draft_screen"]["passed"] and step["draft_screen"]["n_drafts"] == 2


def test_each_cluster_can_have_pictures_of_its_own(wide, judges):  # noqa: F811
    judges["reason"] = lambda i: "a closed loop at the top" if i in wide["one"] else "a tail, open at the end"
    state, steps, told = wide["go"]("Never asked", options=[
        "--writers", "0", "--example-pictures", "2", "--rules-by-example", "2", "--clusters", "2", "--k-max", "1"])
    rows = [row for row in state["pool"] if row["step"] == 1]
    assert told == [] and [row["rule_id"] for row in rows] == ["k1-e1", "k1-e2"]
    # No set of several kinds: every picture belongs to the cluster of its rule.
    assert {row["cluster"] for row in rows} == {"flag read as no_flag", "flag read as no_flag (closed)"}
    for row in rows:
        shown = {e["image_id"] for e in row["examples"] if e["label"] == "flag"}
        assert shown and (shown <= wide["one"]) == row["cluster"].endswith("(closed)")


def test_without_the_setting_nothing_about_a_run_changes(wide):  # noqa: F811
    state, steps, _ = wide["go"]("Half one", "Nothing", "Nothing 2", options=["--k-max", "1"])
    assert "clusters" not in state and "clusters" not in steps[0]["pool"] and "rule_ids" not in steps[0]
    assert not any("cluster" in row for row in state["pool"]) and "read as" not in str(graph_of(wide, state))


def test_a_rule_that_fails_in_the_last_step_is_on_record_as_refused(wide, monkeypatch):  # noqa: F811
    check = graph_cli.exp.screen_draft_rule
    monkeypatch.setattr(graph_cli.exp, "screen_draft_rule", lambda *a, **b: {**check(*a, **b), "pass": False})
    state, _, _ = wide["go"]("Half one", options=["--k-max", "1", "--draft-attempts", "1"])
    assert sorted(row["status"] for row in state["pool"]) == ["ranked", "ranked", "refused in training"]


@pytest.mark.parametrize("options", [
    ["--clusters", "1"], ["--clusters", "4"], ["--clusters", "3", "--writers", "0"], ["--clusters", "-2"]])
def test_every_cluster_needs_a_draft(wide, options, capsys):  # noqa: F811
    with pytest.raises(AssertionError):
        wide["go"]("Half one", options=options)
    assert "--clusters needs at least two" in capsys.readouterr().err
