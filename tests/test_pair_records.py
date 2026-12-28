"""The records of a graph and a tree that grow for all pairs at once, as the site reads them."""
from collections import Counter
from dataclasses import replace
import json

import pytest

from pipeline.experiment import pair_growth as growth
from pipeline.experiment.pair_growth import Graph, Said, Tree
from pipeline.experiment.pair_records import SECOND_LOOK, GraphRecord, Scores, TreeRecord, graph_of, tree_of
from pipeline.experiment.pair_writer import Reply, Written
from pipeline.providers.kg_label import example_pictures
from pipeline.scoring.tasks import task_for_area
from pipeline.tree.answers import Answer, ImageRef
from pipeline.tree.model import YES, DecisionTree, question_id
from pipeline.tree.trace import load_traces
from pipeline.web import change_images, handlers_experiment, handlers_policy, handlers_tree, policy_origins, studies
from tests.test_pair_growth import BAR, FIRST, OPEN, SWAPS, TAIL, USELESS, Judge, _cases

AREA, JUDGE, WRITER = "MNIST_Digits", "local/qwen4-35b-a3b", "openai/gpt-6.3-astra-medium"
SURE = {f"v-sure-{i}": str(i) for i in range(10)}
USED = {"model_id": WRITER, "input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 100,
        "reasoning_effort": "high"}
TEXTS = [FIRST, {"4|9": [TAIL], "2|7": [BAR]}]
FORMS = pytest.mark.parametrize("form", [Graph, Tree])


def _record(tmp_path, form):
    cases = [replace(case, why="Look 2.", sure=0.8) for case in _cases(form, "v", 5)]
    truth = {**SURE, **{case.image: case.truth for case in cases}}
    # At first the plain 9s were 4s. The second look repairs these ten.
    first = {**SURE, **{case.image: "4" if "plain" in case.image else case.said for case in cases}}
    scores = Scores(JUDGE, task_for_area(AREA), truth, {
        image: Said(label, "Look 1.", 0.8) for image, label in first.items()})
    about = {"area": AREA, "seed": 42, "drafter_model": WRITER, "max_cost_usd": 5.0, "notes": {}}
    if isinstance(form, Graph):
        files = {case.image: f"digits/{case.image}.png" for half in "ab" for case in _cases(form, half)}
        (tmp_path / "m.jsonl").write_text("".join(json.dumps(dict(
            sample_id=image, label=label, truth_tier="gold", split="dev_golden", repo_rel_path=f"digits/{image}.png"))
            + "\n" for image, label in {**truth, **{
                case.image: case.truth for half in "ab" for case in _cases(form, half)}}.items()))
        hard = {pair: [(label, f"digits/{label}.png") for label in pair.split("|")] for pair in ("4|9", "2|7")}
        return GraphRecord(tmp_path, "exp-20261228T000000-aaaaaa", scores, manifest=tmp_path / "m.jsonl", hard=hard,
                           files=files, run_number=26, **about), cases
    return TreeRecord(
        tmp_path, "texp-20261228T000000-aaaaaa", scores, question="Which digit is it?",
        images={image: ImageRef(image, tmp_path / f"{image}.png", image) for image in truth},
        pairs={case.image: case.pair for case in cases}, **about), cases


def _grow(tmp_path, form, *texts, refuse=(), stop_in=None):
    """A whole run with stand-ins. One that stops does so while the texts of that round are tried out."""
    record, cases = _record(tmp_path, form)
    record.simple_question()
    record.second_look(cases, record.scores.decide((), cases))
    judge, rounds = Judge(form), iter(range(1, 9))

    def write(k, sheets):
        record.open(k + 1, f"round {k}")
        for sheet in sheets:
            wanted = [Written(text, f"Why: {text}") for text in texts[k - 1][sheet.pair]]
            raw = json.dumps([one._asdict() for one in wanted])
            record.written(k + 1, sheet, Reply(wanted, [USED], [{"role": "user", "content": "..."}], raw, None))
        if k == stop_in:
            raise KeyboardInterrupt
        return {sheet.place: texts[k - 1][sheet.pair] for sheet in sheets}

    def ask(stage, k, asked):
        answers = judge(stage, k, asked)
        if isinstance(form, Tree):
            for case, (text,) in asked:
                record.store.put(Answer(case.image, case.image, question_id(text), JUDGE, answers[case.image][0], 0.9))
        return answers

    def decide(before, after):
        rule = record.scores.decide(before, after)
        return {**rule, "pass": rule["pass"] and next(rounds) not in refuse}

    try:
        for one in growth.grow(form, tuple(_cases(form, half) for half in "ab"), cases, write=write, ask=ask,
                               decide=decide, seed="s", rounds=len(texts)):
            record.round(one, form)
        record.end("completed")
    except KeyboardInterrupt:
        record.end("stopped", stopped="canceled")
    return record, json.loads((record.folder / "experiment.json").read_text())


@FORMS
def test_every_step_says_what_it_did_to_the_validation_images_and_what_it_cost(tmp_path, form):
    _, state = _grow(tmp_path, form(), *TEXTS)
    assert [(c["k"], c["status"], c["validation_panel"]["correct"]) for c in state["cycles"]] == [
        (0, "baseline", 15), (1, "accepted", 25), (2, "accepted", 30), (3, "accepted", 40)]
    # Of the 40 images 30 are in doubt, and a text can repair each of the mistakes.
    assert [c.get("in_doubt") for c in state["cycles"]] == [
        None, *({"images": 30, "wrong": wrong, "in_reach": wrong} for wrong in (15, 10, 0))]
    assert state["status"] == "completed" and state["grows"] == "pairs" and state["gate_flip_alpha"] == 0.05
    assert state["phase"] == "completed: 3 of 3 steps kept" and state["k_max"] == 4 and state["finished_at"]
    # Two places in the first round, and as many in the second.
    one, two = state["spend"]["rows"]
    assert [(row["role"], row["step"], row["calls"]) for row in (one, two)] == [("drafter", 2, 2), ("drafter", 3, 2)]
    assert [c["cost_usd"] for c in state["cycles"]] == [0, 0, one["cost_usd"], two["cost_usd"]] and one["cost_usd"] > 0
    assert state["cost_usd_total"] == state["spend"]["total_usd"] == pytest.approx(2 * one["cost_usd"])
    assert [[sheet["n_mistakes"] for sheet in c["pool"]["sheets"]] for c in state["cycles"][2:]] == [[8, 4], [4, 4]]
    # The gate of the site's other growth runs, with the flips of the whole step.
    gate = state["cycles"][2]["gate" if form is Graph else "splits"]
    gate = gate if form is Graph else gate[0]["gate"]
    assert (gate["decision"], gate["objective"], gate["comparison"]["flips"]["good"]) == ("accept", "recall_fpr", 5)
    assert gate["recall_after"] > gate["recall_before"] and gate["rationale"]


@FORMS
def test_a_refused_step_keeps_what_was_there_and_tells_what_it_would_have_done(tmp_path, form):
    form = form()
    record, state = _grow(tmp_path, form, FIRST, refuse=[1])
    last = state["cycles"][-1]
    assert (last["status"], last["validation_panel"]["correct"], form.learned) == ("skipped", 25, {})
    assert last["metrics"]["test"]["system"]["accuracy"] == 25 / 40
    assert last["metrics"]["test_candidate"]["system"]["accuracy"] == 30 / 40
    drafts = Counter((one.get("rule") or one["question"], one["status"], len(one["tried"])) for one in state["pool"])
    assert drafts == {(OPEN, "refused at validation", 1): 1, (USELESS, "ranked", 0): 3, (SWAPS, "ranked", 0): 2}
    if isinstance(form, Graph):
        assert state["current_version"] == "v26.1" and not (tmp_path / "policy-graph" / AREA / "v26.2").exists()
    else:
        assert state["current_tree"]["version"] == "t1" and not (record.folder / "trees" / "t2.json").exists()
    (learned,) = last["learned"] if isinstance(form, Graph) else last["splits"][0]["learned"]
    assert learned["accepted"] is False


@FORMS
def test_a_run_that_is_stopped_keeps_what_it_has_and_what_it_paid(tmp_path, form):
    record, state = _grow(tmp_path, form(), *TEXTS, stop_in=2)
    assert (state["status"], state["stop_reason"]) == ("stopped", "canceled")
    assert [c["status"] for c in state["cycles"]] == ["baseline", "accepted", "accepted", "stopped"]
    assert [row["calls"] for row in state["spend"]["rows"]] == [2, 2] and state["cost_usd_total"] > 0
    assert len(list((record.folder / "agents").iterdir())) == 4


@FORMS
def test_a_second_look_that_does_not_help_adds_no_version(tmp_path, form):
    record, cases = _record(tmp_path, form())
    record.simple_question()
    record.second_look(cases, {**record.scores.decide((), cases), "pass": False})
    record.end("completed", "The second look did not help.")
    state = json.loads((record.folder / "experiment.json").read_text())
    assert [c["status"] for c in state["cycles"]] == ["baseline", "skipped"]
    assert state["growth_stopped"] == "The second look did not help."
    assert not (tmp_path / "policy-graph").exists()
    if form is Tree:
        assert state["current_tree"]["version"] == "t0" and state["summary"]["gate_accuracy_final"] == 15 / 40


def test_a_graph_has_four_kinds_of_nodes(tmp_path):
    form = Graph()
    _, state = _grow(tmp_path, form, *TEXTS)
    assert [c.get("new_version") for c in state["cycles"]] == [None, "v26.1", "v26.2", "v26.3"]
    assert state["current_version"] == "v26.3"
    assert set(policy_origins.made_by(tmp_path, AREA)) == {"v26.1", "v26.2", "v26.3"}
    code, graph = handlers_policy.handle_policy_graph(tmp_path, "v26.3", AREA)
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert code == 200 and Counter(node["node_type"] for node in nodes.values()) == {
        "root": 1, "digit_class": 10, "boundary": 2, "clarification": 3}
    # The labeled pictures are the ones that Qwen finds hard, and every line has the pair that it is about.
    assert [picture["label"] for picture in nodes["MD.boundary.4_vs_9"]["examples"]] == ["4", "9"]
    assert nodes["MD.boundary.4_vs_9.line_2"]["parent"] == "MD.boundary.4_vs_9"
    links = {(link["source_node_id"], link["edge_type"], link["target_node_id"]) for link in graph["edges"]}
    assert {("MD.digit.4", "subtype_of", "MD.root"), ("MD.boundary.4_vs_9", "boundary_with", "MD.digit.9"),
            ("MD.boundary.4_vs_9.line_1", "clarifies", "MD.boundary.4_vs_9")} <= links and len(links) == 10 + 4 + 3
    folder = tmp_path / "policy-graph" / AREA / "v26.3"
    # A later reading finds the lines in the files.
    assert graph_of(folder).learned == form.learned == {"4|9": [OPEN, TAIL], "2|7": [BAR]}
    assert example_pictures((folder / "MD.boundary.2_vs_7.md").read_text()) == (
        ("2", "digits/2.png"), ("7", "digits/7.png"))
    # A version adds to the one before and changes nothing else.
    before, after = ({path.name: path.read_text() for path in (folder.parent / version).glob("*.md")}
                     for version in ("v26.2", "v26.3"))
    assert set(after) - set(before) == {"MD.boundary.4_vs_9.line_2.md", "MD.boundary.2_vs_7.line_1.md"}
    assert all(after[name] == text for name, text in before.items())
    code, shown = handlers_experiment.handle_get_experiment(tmp_path, state["experiment_id"])
    assert code == 200 and [one["title"] for one in shown["cycles"][3]["learned"]] == ["2 or 7", "4 or 9"]
    assert {(one["rule"], one["trial"]["net"]) for one in shown["pool"] if one["status"] == "kept"} == {
        (OPEN, 4), (TAIL, 4), (BAR, 4)}


def test_the_site_shows_what_a_line_was_written_from_and_which_answers_a_step_turned(tmp_path):
    _, state = _grow(tmp_path, Graph(), *TEXTS)
    key, cycles = state["experiment_id"], state["cycles"]
    # Each step has the answer to every validation image after it, as the record counts them.
    steps = change_images.changes(tmp_path, key)["steps"]
    assert [(step["k"], step["n"], step["right"]["n"], step["wrong"]["n"]) for step in steps] == [
        (1, 40, 10, 0), (2, 40, 5, 0), (3, 40, 10, 0)]
    assert {(card["truth"], *card["said"]) for card in steps[1]["right"]["images"]} == {("4", "9", "4")}
    found = change_images.one(tmp_path, key, "2", "v-open-open0")
    assert (found["votes"][0]["label"], found["before"][0]["label"]) == ("4", "9")
    assert (found["votes"][0]["justification"], found["before"][0]["justification"]) == ("I looked.", "Look 2.")
    # The training images as they stood when the texts were written, also when one opens a single one.
    assert [(len(c["train_ids"]), c["n_misaligned"]) for c in cycles[2:]] == [(24, 12), (24, 8)]
    assert change_images.one(tmp_path, key, "2", "a-open-open0")["votes"][0]["label"] == "9"
    # Every line has the images of its own writer, although all lines of a step were decided together.
    assert [len(c["anchors"]) for c in cycles[2:]] == [8, 8]
    rules = change_images.rules(tmp_path, AREA, "v26.3")["rules"]
    shown = {rule: {image["id"].split("-")[1] for image in one["from"]["images"]}
             for rule, one in rules.items() if one.get("from", {}).get("images")}
    assert shown == {"MD.boundary.4_vs_9.line_1": {"open", "tail"}, "MD.boundary.4_vs_9.line_2": {"tail"},
                     "MD.boundary.2_vs_7.line_1": {"bar"}}
    assert rules["MD.boundary.4_vs_9.line_1"]["from"]["images"][0]["src"].startswith("digits/a-")
    # Nobody was asked for these copies, so they cost nothing and are in no list of runs.
    assert {row["role"] for row in state["spend"]["rows"]} == {"drafter"}
    assert not list(tmp_path.glob("data/runs/*/run_manifest.json"))
    # The page of the study names the two digits that each line is for.
    record = tmp_path / "data/experiments" / key / "experiment.json"
    assert [(one["text"], one["between"]) for one in studies._kept_words(record, 0)] == [
        (OPEN, [["4", "9"]]), (BAR, [["2", "7"]]), (TAIL, [["4", "9"]])]
    # The step without words says what it is.
    assert cycles[1]["note"] == SECOND_LOOK and "learned" not in cycles[1]
    assert [edit["path"] for edit in cycles[1]["edit_summary"]] == ["MD.boundary.2_vs_7.md", "MD.boundary.4_vs_9.md"]


def test_every_version_of_a_tree_leads_each_validation_image_where_the_run_counted_it(tmp_path):
    form = Tree()
    record, state = _grow(tmp_path, form, *TEXTS)
    assert [row["version"] for row in state["traces"]] == ["t0", "t1", "t2", "t3"]
    for cycle, row in zip(state["cycles"], state["traces"]):
        tree = DecisionTree.load(record.folder / "trees" / f"{row['version']}.json")
        paths = load_traces(record.folder / row["file"])
        assert len(paths) == 40
        assert sum(path["label"] == path["truth"] for path in paths) == cycle["validation_panel"]["correct"]
        assert not any(step["error"] or step["defaulted"] for path in paths for step in path["path"])
    assert (tree.version, state["current_tree"]["n_questions"], state["current_tree"]["max_depth"]) == ("t3", 4, 3)
    assert state["n_accepted"] == 3 and state["base_tree"]["n_questions"] == 1
    assert tree_of(tree).learned == form.learned and len(form.learned) == 3
    # The simple question asks for the digit. From the second look on it says that there is one.
    first, now = (DecisionTree.load(record.folder / "trees" / f"t{n}.json").node("r").question for n in (0, 3))
    assert now == f"{first} {SECOND_LOOK}"
    (path,) = (path for path in paths if path["image_id"] == "v-tail-tail0")
    assert [(step["node_id"], step["answer"]) for step in path["path"]] == [
        ("r", "9"), ("r.9", YES), ("r.9.y", "no"), ("r.9.y.n", YES)] and path["label"] == "4"
    assert path["path"][0]["reason"] == "Look 2."
    # The page of the study names the two digits that each question is for, and none that the lookup settles.
    asked = studies._questions(record.folder, state["current_tree"])
    assert sorted((one["text"], one["between"], one["branches"]) for one in asked) == sorted(
        (text, [["4", "9"] if text != BAR else ["2", "7"]], 1) for text in (OPEN, TAIL, BAR))


def test_the_site_shows_what_a_question_was_written_from_and_what_it_turned(tmp_path, monkeypatch):
    monkeypatch.setattr(handlers_tree, "_picture", lambda root, area, image: f"/{image}.png")
    record, state = _grow(tmp_path, Tree(), *TEXTS)
    code, shown = handlers_tree.handle_get_tree_experiment(tmp_path, state["experiment_id"])
    assert code == 200 and list(shown["trees"]) == shown["traced"] == ["t0", "t1", "t2", "t3"]
    splits = [split for cycle in shown["experiment"]["cycles"] for split in cycle.get("splits", ())]
    assert [(split["leaf_id"], split["leaf_label"], split["chosen"]["yes_label"]) for split in splits] == [
        ("r.9.y", "9", "4"), ("r.2.y", "2", "7"), ("r.9.y.n", "9", "4")]
    # Both questions of the last round were decided together. Each has the images that it turned itself.
    assert [(split["gate"]["comparison"]["flips"]["good"], split["gate"]["flips"]["good"]) for split in splits] == [
        (5, 5), (10, 5), (10, 5)]
    sheets = [sheet for cycle in state["cycles"][2:] for sheet in cycle["pool"]["sheets"]]
    assert [sheet["leaf_id"] for sheet in sheets] == ["r.9.y", "r.2.y", "r.2.y", "r.9.y.n"]
    learned = handlers_tree.handle_get_learned_images(tmp_path, state["experiment_id"])[1]["learned"]
    assert {node: (one["k"], one["was"], one["says"], one["right"]["n"], one["wrong"]["n"])
            for node, one in learned.items()} == {
        "r.9.y": (2, "9", ["4"], 5, 0), "r.9.y.n": (3, "9", ["4"], 5, 0), "r.2.y": (3, "2", ["7"], 5, 0)}
    # The mistakes that the writer saw, and after them the right answers of both labels.
    assert [(len(learned[node]["from"]), learned[node]["from"][0]["truth"], learned[node]["from"][0]["src"][:3])
            for node in ("r.9.y", "r.2.y")] == [(12, "4", "/a-"), (8, "7", "/b-")]
