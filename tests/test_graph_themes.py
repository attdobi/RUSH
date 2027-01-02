"""``--themes``: a graph with themes, findings and links. Scripted judges and writers, no paid calls."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from pipeline import experiment as exp
from pipeline.draft_validation import validate_candidate
from pipeline.experiment import graph_themes, rule_writer
from pipeline.experiment.graph_themes import ThemeWriter
from pipeline.experiment.rule_writer import RuleWriter
from pipeline.manifest import load_policy_markdown
from pipeline.providers import kg_label
from pipeline.web import handlers_runs, studies
from scripts import run_experiment as graph_cli
from tests.test_equal_arms import LUNA, grow  # noqa: F401 - fixture
from tests.test_hidden_rule import AREA, sets  # noqa: F401 - fixture

SEEDS = Path(__file__).resolve().parents[1] / "policy-graph"
AREAS = sorted(rule_writer.ROOTS)
PHOTOS, DIGITS = "Generative_AI", "MNIST_Digits"


def reply(change="finding", *, title="Line ends", rule="Two ends that meet change the label.", **own):
    return json.dumps({"change": change, "summary": "Compare the two ends of the main line.", "title": title,
                       "rule": rule, "favors": "several", **own})


@pytest.fixture
def graph(tmp_path):
    """Grow a graph from the question alone, one reply after another. Every step passes the program's own checks."""
    def go(area, *replies):
        folder = SEEDS / area / "v0.0"
        for n, raw in enumerate(replies, 1):
            files, removed, _ = ThemeWriter(area).parse(raw, base_dir=folder)
            assert removed == [] and validate_candidate(base_dir=folder, files=files, removed=removed) == []
            clip = exp.clip_changes(files, removed, base_dir=folder, max_changes=exp.MAX_CHANGES_HARD_CAP)
            assert not clip["clipped"] and clip["n_applied"] == len(files)
            folder = exp.materialize_candidate(base_dir=folder, out_dir=tmp_path / area / str(n),
                                               files=files, removed=removed)
        return folder
    return go


def judges_read(folder, area):
    return kg_label.brief_prompt(load_policy_markdown(folder), area=area)[1]


def links(folder):
    """The links of a stored graph, as (from, kind, to), without those that only say what a node stands below."""
    short = lambda name: name.split(".", 1)[1].removeprefix("learned.")  # noqa: E731
    return sorted((short(e["source_node_id"]), e["edge_type"], short(e["target_node_id"]))
                  for e in json.loads((folder / "edges.json").read_text()) if e["edge_type"] != "subtype_of")


# ---- what the judges read -----------------------------------------------------------------------


@pytest.mark.parametrize("area", AREAS)
def test_a_graph_without_rules_is_exactly_the_simple_question(area):
    seed = SEEDS / area / "v0.0"
    assert {path.name: path.read_text() for path in seed.glob("*.md")} == ThemeWriter(area).start_nodes
    question = judges_read(seed, area)
    assert "\n" not in question and kg_label.task_of(area).startswith(question)
    assert question in ThemeWriter(area).system


def test_photos_get_the_themes_that_the_writer_names(graph):
    grown = graph(
        PHOTOS,
        reply(theme="People", rule="Fingers that run into each other point to AI."),
        reply(theme="Lettering", rule="Letters that spell no word point to AI."),
        reply(theme="people", rule="Teeth of one width point to AI."),
        reply("exception", to="001", rule="A fast movement blurs the fingers of a real hand."),
        reply("split", to="002", narrowed="Large letters that spell no word point to AI.",
              rule="Small letters far away say nothing."))
    assert judges_read(grown, PHOTOS) == f"""{kg_label.GENAI_QUESTION}

Rules
People:
- Fingers that run into each other point to AI.
  - Exception: A fast movement blurs the fingers of a real hand.
- Teeth of one width point to AI.
Lettering:
- Large letters that spell no word point to AI.
- Small letters far away say nothing."""
    assert links(grown) == [("rule_004", "exception_to", "rule_001"), ("rule_005", "boundary_with", "rule_002")]
    # One small file for each theme and each finding.
    assert sorted(path.stem.removeprefix("GA.learned.") for path in grown.glob("GA.learned.*.md")) == [
        *(f"rule_00{n}" for n in range(1, 6)), "theme_001", "theme_002"]


def test_the_ten_digits_are_themes_and_a_finding_links_the_two_that_get_mixed_up(graph):
    grown = graph(
        DIGITS,
        reply(theme="9", mixed_up_with="4", rule="A closed loop at the top means 9."),
        reply(theme="Digit 1", mixed_up_with="7", rule="No bar at the top means 1."),
        reply("exception", to="MD.learned.rule_001", rule="A pen that slips can close the top of a 4."),
        reply("split", to="2", narrowed="No bar at the top and no bend means 1.",
              rule="A bar through the stem means 7."))
    assert judges_read(grown, DIGITS) == f"""{kg_label.MNIST_QUESTION}

Rules
Digit 1:
- 1 or 7: No bar at the top and no bend means 1.
- 1 or 7: A bar through the stem means 7.
Digit 9:
- 9 or 4: A closed loop at the top means 9.
  - Exception: A pen that slips can close the top of a 4."""
    assert links(grown) == [
        ("rule_001", "confused_with", "theme_004"), ("rule_002", "confused_with", "theme_007"),
        ("rule_003", "exception_to", "rule_001"),
        ("rule_004", "boundary_with", "rule_002"), ("rule_004", "confused_with", "theme_007")]
    # The number of a theme is its digit. An empty theme has no file.
    assert sorted(path.stem[-3:] for path in grown.glob("*.theme_*.md")) == ["001", "004", "007", "009"]


@pytest.mark.parametrize("area", AREAS)
def test_every_kind_of_judge_gets_the_same_graph(area, graph):
    own = dict(theme="3", mixed_up_with="8") if area == DIGITS else dict(theme="Shape")
    policy = load_policy_markdown(graph(area, reply(**own), reply("exception", to="001", rule="Unless it is torn.")))
    question = judges_read(SEEDS / area / "v0.0", area)
    rules = kg_label.learned_rules(policy, area)
    # Each rule counts once, and a heading is no rule. A Decisions model gets its question from the same line.
    assert rules == ["Two ends that meet change the label.", "Unless it is torn."]
    text = kg_label.task_with_rules(question, rules)
    assert text == kg_label.brief_prompt(policy, area=area)[1] and "\n  - Exception: Unless it is torn." in text
    # The photos stay in the cache with the question, and the graph comes behind them.
    before, after = kg_label.around_photos(text, area)
    assert before == question and after.startswith("Rules\n") and before + "\n\n" + after == text
    # The site shows the text that the judges read.
    assert handlers_runs._judge_text(policy, area).endswith(f"Question\n\n{text}\n")
    # What an image gets of its own stands in front of the themes, not under the last of them.
    lines = kg_label.brief_prompt(kg_label.with_lines(policy, ["Look twice."]), area=area)[1].partition("Rules\n")[2]
    assert lines.startswith("- Look twice.\n")


# ---- what the writer may do ---------------------------------------------------------------------


@pytest.mark.parametrize("area", AREAS)
def test_the_writer_reads_the_evidence_like_the_standard_one(area):
    plain, themes = RuleWriter(area).system, ThemeWriter(area).system
    shared = rule_writer.EVIDENCE.format(task=kg_label.task_of(area))
    assert plain.startswith(shared) and themes.startswith(shared) and "Add one new rule only" not in themes
    assert ("mixed_up_with" in themes) == (area == DIGITS) and "{" not in themes
    # Nobody tells it what to look for, and not which themes there could be.
    assert not re.search(r"hands?\b|people|letter|shadow|loop", themes[len(shared):], re.I)
    without = ThemeWriter(area, reasons=False).system
    assert without == themes.replace(rule_writer.CHECK_REASONS, "") != themes


@pytest.mark.parametrize("area, raw, why", [
    (PHOTOS, reply("remove", to="001"), "change must be one of finding, exception, split"),
    (PHOTOS, reply(["finding"], theme="People"), "change must be one of"),
    (PHOTOS, reply(), "the fields do not fit the change finding"),
    (PHOTOS, reply(theme="People", to="001"), "the fields do not fit the change finding"),
    (PHOTOS, reply(theme="People", mixed_up_with="Animals"), "the fields do not fit the change finding"),
    (PHOTOS, reply("split", to="001"), "the fields do not fit the change split"),
    (PHOTOS, reply(theme="People: hands"), "theme must be a name of one to four plain words"),
    (PHOTOS, reply(theme="All that people have on them"), "theme must be a name of one to four plain words"),
    (PHOTOS, reply(theme="x" * 41), "theme must be one line of 40 characters at most"),
    (PHOTOS, reply(theme=""), "theme must be one line of 40 characters at most"),
    (PHOTOS, reply(theme="Like secret-photo"), "theme names a single image"),
    (PHOTOS, reply(theme="File format"), "in the theme, it says"),
    (PHOTOS, reply(theme="People", rule="word " * 61), "the rule has 61 words"),
    (PHOTOS, reply("exception", to="the first"), "to must be the number of a rule"),
    (PHOTOS, reply("exception", to="007"), "to must be one of 001, 003."),
    (PHOTOS, reply("exception", to="002"), "to must be one of 001, 003."),
    (PHOTOS, reply("split", to="001", narrowed="word " * 61),
     "narrowed is the new text of a rule, and the rule has 61"),
    (PHOTOS, reply("split", to="001", narrowed="Fingers that merge point to AI."), "narrowed must differ"),
    (PHOTOS, reply("split", to="001", narrowed="As in secret-photo."),
     "narrowed is the new text of a rule, and it names"),
    (DIGITS, reply(theme="People", mixed_up_with="4"), "theme must be one of the labels 0, 1, 2"),
    (DIGITS, reply(theme="4", mixed_up_with="none"), "mixed_up_with must be one of the labels"),
    (DIGITS, reply(theme="4", mixed_up_with="4"), "mixed_up_with must be another label than theme"),
    (DIGITS, reply(theme="4"), "the fields do not fit the change finding"),
])
def test_a_refused_change_says_why_and_echoes_no_image(area, raw, why, graph):
    first = reply(theme="People", rule="Fingers that merge point to AI.") if area == PHOTOS else (
        reply(theme="4", mixed_up_with="9"))
    folder = graph(area, first, reply("exception", to="001", rule="Unless the hand moves."),
                   reply(theme="People", rule="Teeth of one width point to AI.") if area == PHOTOS else first)
    writer = ThemeWriter(area)
    with pytest.raises(ValueError) as refused:
        writer.parse(raw, base_dir=folder, reserved=["secret-photo"])
    said = str(refused.value)
    assert why in said and said.endswith(writer.repair) and "secret-photo" not in said


def test_an_empty_graph_takes_a_finding_first():
    with pytest.raises(ValueError, match="the graph has no rule yet, so the change must be a finding"):
        ThemeWriter(PHOTOS).parse(reply("exception", to="001"), base_dir=SEEDS / PHOTOS / "v0.0")


def test_only_a_theme_may_join_together_with_a_rule_below_it(tmp_path):
    base = SEEDS / PHOTOS / "v0.0"
    files, _, about = ThemeWriter(PHOTOS).parse(reply(theme="People"), base_dir=base)
    assert list(files) == ["GA.learned.theme_001.md", "GA.learned.rule_001.md"]
    assert about == {"summary": "Compare the two ends of the main line.", "node": "GA.learned.rule_001",
                     "change": "added", "kind": "finding", "theme": "GA.learned.theme_001"}
    renamed = {name.replace("theme_001", "rule_009"): text.replace("theme_001", "rule_009")
               for name, text in files.items()}
    # Below an ordinary rule nothing may join in the same step, and an ordinary rule needs a text.
    assert validate_candidate(base_dir=base, files=renamed, removed=[]) == ["missing_decision", "missing_parent_edge"]


def test_an_exception_without_its_rule_is_no_graph(graph):
    folder = graph(PHOTOS, reply(theme="People"), reply("exception", to="001"))
    policy = load_policy_markdown(folder)
    start, end = policy.index("<!-- GA.learned.rule_001.md"), policy.index("<!-- GA.learned.rule_002.md")
    with pytest.raises(ValueError, match="needs the rule that it limits"):
        kg_label.learned_rules(policy[:start] + policy[end:], PHOTOS)


# ---- a run --------------------------------------------------------------------------------------


@pytest.fixture
def loop(grow, tmp_path, monkeypatch):  # noqa: F811
    """The agreed loop with small batches. Each kept change of the graph sets a part of the mistakes right."""
    truth = grow["truth"]
    flagged = sorted(i for i, label in truth.items() if label == "flag")
    real, reads = graph_cli._run_child, []

    def child(**asked):
        folder = Path(asked.get("policy_dir") or tmp_path / "policy-graph" / AREA / asked["policy_version"])
        text = judges_read(folder, AREA)
        reads.append((asked["label"], text))
        # Every "part N" that the judges read lets them see a quarter of the flagged digits.
        parts = {int(n) for n in re.findall(r"part (\d)", text)}
        grow["judge"](lambda label, i: "flag" if truth[i] == "flag" and flagged.index(i) % 4 in parts else "no_flag")
        return real(**asked)

    monkeypatch.setattr(graph_cli, "_run_child", child)

    def go(*replies, steps):
        state, messages, _ = grow["go"](*replies, options=[
            "--themes", "--screen-scope", "batch", "--k-max", str(steps), "--batch-n", "20"])
        return state, [c for c in state["cycles"] if c["k"]], messages, reads
    return go


def test_a_graph_grows_with_all_three_kinds_of_change(loop, tmp_path):
    state, steps, messages, reads = loop(
        reply(theme="Loops", title="First", rule="Flag it for part 0."),
        reply("exception", to="001", title="Second", rule="Flag it for part 1."),
        reply("split", to="001", title="Third", narrowed="Still flag it for part 0.", rule="Flag it for part 2."),
        reply("exception", to="002", title="Never", rule="Flag it for part 3."),
        reply(theme="loops", title="Fourth", rule="Flag it for part 3."), steps=4)
    assert state["themes"] is True and state["single_rule"] and state["max_changes"] == 1
    assert [c["status"] for c in steps] == ["accepted"] * 4
    # The refused reply was asked again in the same step and used up no draft.
    assert steps[3]["draft_validation"][0]["refused"][0].startswith("to must be one of 001, 003.")
    folder = tmp_path / "policy-graph" / AREA / state["current_version"]
    end = """
Rules
Loops:
- Still flag it for part 0.
  - Exception: Flag it for part 1.
- Flag it for part 2.
- Flag it for part 3."""
    assert judges_read(folder, AREA).endswith(end)
    # Each batch was read with the graph that was kept last, and the start with the simple question alone.
    text = {label: said.partition("\n\n")[2] for label, said in reads}
    batches = [text[f"k{k} train batch"] for k in range(1, 5)]
    assert batches[0] == text["baseline validation (gate) eval"] == "" and batches[1].endswith("part 0.")
    assert batches[3].endswith("Flag it for part 2.") and "Still flag it for part 0." in batches[3]
    # The writer saw the whole graph, and every message starts with the instructions for a graph with themes.
    assert "GA." not in str(messages[1]) and "title: Loops" in str(messages[1][1]["content"])
    assert {m[0]["content"] for m in messages} == {ThemeWriter(AREA).system}
    # What a step tried is on record, with the kind of change.
    assert [c["rule_focus"]["kind"] for c in steps] == ["finding", "exception", "split", "finding"]
    # A heading is nothing that was learned, so a step counts its rules alone. The row of a rule names its theme.
    assert [[(row["change"], row["title"]) for row in c["learned"]] for c in steps] == [
        [("added", "First")], [("added", "Second")], [("modified", "First"), ("added", "Third")], [("added", "Fourth")]]
    assert {row["theme"] for c in steps for row in c["learned"]} == {"FD.learned.theme_001"}
    assert steps[1]["learned"][0]["exception_to"] == "FD.learned.rule_001"
    assert "added FD.learned.rule_002 (Second), an exception to FD.learned.rule_001" in str(messages[2][1]["content"])
    # The site lists each kept rule once, with the text that it has now.
    (record,) = (tmp_path / "data/experiments").glob("*/experiment.json")
    assert [(one["k"], one["title"], one["text"]) for one in studies._kept_words(record, 0)] == [
        (3, "First", "Still flag it for part 0."), (2, "Second", "Flag it for part 1."),
        (3, "Third", "Flag it for part 2."), (4, "Fourth", "Flag it for part 3.")]


def test_without_the_setting_nothing_about_a_run_changes(grow):  # noqa: F811
    state, messages, _ = grow["go"](json.dumps({"summary": "Look.", "title": "Look", "favors": "flag",
                                                "rule": "Flag the digits 3, 5 and 8."}), options=["--batch-n", "40"])
    assert "themes" not in state and messages[0][0]["content"] == RuleWriter(AREA).system
    (cycle,) = [c for c in state["cycles"] if c["k"]]
    assert cycle["rule_focus"].keys() == {"summary", "node", "change"} and cycle["status"] == "accepted"


@pytest.mark.parametrize("options", [
    ["--writers", "2", "--sum-readings", "--gate-reask", "1", "--screen-scope", "seen", "--screen-alpha", "0.05",
     "--draft-scope", "seen"],
    ["--policy-version", "v0.1"],
])
def test_themes_need_the_plain_loop_from_the_question_alone(options, capsys):
    assert graph_cli.main(["--area", PHOTOS, "--models", LUNA, "--themes", *options]) == 2
    assert "--themes needs the start from the question alone and one writer per step" in capsys.readouterr().err


@pytest.mark.parametrize("area", AREAS)
def test_a_dry_run_goes_through_every_kind_of_change(area, tmp_path):
    folder = shutil.copytree(SEEDS / area / "v0.0", tmp_path / "v0.0")
    chat = lambda at: exp.fake_drafter_callable(at)([  # noqa: E731
        {"role": "system", "content": ThemeWriter(area).system}, {"role": "user", "content": "{}"}])
    kinds = []
    for n in range(4):
        files, removed, about = ThemeWriter(area).parse(chat(folder), base_dir=folder)
        assert validate_candidate(base_dir=folder, files=files, removed=removed) == []
        folder = exp.materialize_candidate(base_dir=folder, out_dir=tmp_path / str(n), files=files, removed=removed)
        kinds.append(about["kind"])
    assert kinds == ["finding", "exception", "split", "finding"] and set(kinds) == set(graph_themes.KINDS)
