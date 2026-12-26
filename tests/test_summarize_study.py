"""The report of a study is read by people who did not see the run: every row has to explain itself."""
import json

import pytest

from pipeline.experiment import final_reading as fr
from pipeline.scoring.tasks import task_for_area
from scripts import summarize_study as report

LUNA, HAIKU = "openai/gpt-6-luna-low", "anthropic/claude-haiku-5-5-low"
AREA = "Generative_AI"
IDS = [f"p{i:03d}" for i in range(200)]
TRUTH = {i: "gen_ai" if n % 2 else "not_gen_ai" for n, i in enumerate(IDS)}


def _answers(wrong):
    """The truth, except on the first images of the AI class."""
    missed = [i for i in IDS if TRUTH[i] == "gen_ai"][:wrong]
    return {i: "not_gen_ai" if i in missed else label for i, label in TRUTH.items()}


def _check(good, bad, gain, passed):
    return {"flips_good": good, "flips_bad": bad, "gain": gain, "chance_p": .01 if passed else .4,
            "chance_level": .05, "pass": passed}


GATE = {"decision": "accept", "recall_before": .8, "recall_after": .86, "fpr_before": .04, "fpr_after": .05,
        "flips": {"good": 31, "bad": 4, "gain": 61, "sign_p": .003}}


@pytest.fixture
def study(tmp_path):
    def save(folder, name, file, state):
        path = tmp_path / "data" / folder / name / file
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(state))

    learned = lambda text: [{"node_id": "GA.learned.rule_001", "title": "Check", "rule": text}]  # noqa: E731
    save("experiments", "exp-1", "experiment.json", {
        "area": AREA, "k_max": 3, "judge_models": [LUNA], "cycles": [
            {"k": 0, "status": "baseline"},
            {"k": 1, "status": "accepted", "gate": GATE, "draft_screen": {"screens": [
                {**_check(2, 5, -4, False), "learned": learned("Look at A | B.")},
                {**_check(20, 3, 31, True), "learned": learned("Look at C.")}]}},
            {"k": 2, "status": "no_misalignments"}]})
    asked = lambda text, status, check, **more: {  # noqa: E731
        "leaf_id": "r.n", "status": status, "chosen": {"question": text},
        "candidates": [{"question": text, "extra": {"training_check": check}}], **more}
    save("tree-experiments", "texp-1", "experiment.json", {
        "area": AREA, "k_max": 2, "growth_stopped": "no branch holds 6 repeated mistakes",
        "current_tree": {"max_depth": 3, "n_leaves": 4}, "grown_tree": {"max_depth": 4, "n_leaves": 5},
        "cycles": [{"k": 0, "status": "baseline"},
                   {"k": 1, "status": "stacked", "splits": [asked("Is it D?", "stacked", _check(0, 0, 0, True))]},
                   {"k": 2, "status": "accepted", "gate": GATE,
                    "splits": [asked("Is it E?", "accepted", _check(9, 1, 20, True))]},
                   {"k": 3, "status": "skipped", "splits": [
                       asked("Is it G?", "no_valid_split", _check(3, 3, 0, False), from_pool={
                           "after": {"question": "Is it F?", "answer": "no", "leaf_id": "r", "question_id": "q"}}),
                       asked("Is it F?", "no_valid_split", None, from_pool={"then": "Is it G?"})]}]})
    reading = fr.summarize(TRUTH, [
        *[(fr.SIMPLE, LUNA, _answers(30))] * 2, *[(fr.SIMPLE_AGAIN, LUNA, _answers(31))] * 2,
        *[(fr.GRAPH, LUNA, _answers(4))] * 2, *[(fr.NEUTRAL, LUNA, _answers(29))] * 2,
        (fr.SIMPLE, HAIKU, _answers(8)), (fr.GRAPH, HAIKU, _answers(9))],
        task=task_for_area(AREA), primary=LUNA, best_start=HAIKU, grew={fr.GRAPH: True, fr.TREE: False})
    save("final-readings", "final-1", "final.json", {"primary_reader": LUNA, "best_start": HAIKU, **reading})
    step = lambda title, kind, status, *records, **more: dict(  # noqa: E731
        title=title, kind=kind, status=status, cost_usd=1.5, area=AREA, records=list(records), **more)
    save("studies", "study-1", "study.json", {
        "title": "Photos", "status": "running", "started_at": "10:00", "finished_at": None, "git_commit": "abc",
        "cost_usd_total": 4.5, "spend": {"rows": [
            {"role": "judge", "model_id": LUNA, "calls": 1200, "input_tokens": 5, "output_tokens": 6, "cost_usd": 1},
            {"role": "judge", "model_id": LUNA, "calls": 34, "input_tokens": 5, "output_tokens": 6, "cost_usd": 1.25},
            {"role": "drafter", "model_id": "openai/gpt-6.3-astra-high", "calls": 2, "cost_usd": 2.25}]},
        "steps": [step("Grow a graph", "graph", "completed", {"kind": "graph", "id": "exp-1"}),
                  step("Grow a tree", "tree", "running", run_id="texp-1"),
                  step("Read fresh photos", "final", "completed", {"kind": "final", "id": "final-1"}),
                  step("Later", "final", "waiting")]})
    return report.summarize(tmp_path, "study-1")


def test_the_report_adds_up_spending_by_agent_and_model(study):
    assert "| judge | gpt-6-luna-low | 1,234 | 10 | 12 | $2.25 |" in study
    assert "| drafter | gpt-6.3-astra-high | 2 | 0 | 0 | $2.25 |" in study and "**$4.50**" in study


def test_every_draft_says_what_it_was_and_how_far_it_got(study):
    rows = [line for line in study.splitlines() if "Look at" in line or "Is it" in line or "no draft" in line]
    assert rows == [
        "| 1 | Look at A / B. | failed (+2 / -5, -4 answers, p 0.400 of 0.050) |  |  |  |  | not kept |",
        "| 1 | Look at C. | passed (+20 / -3, +31 answers, p 0.010 of 0.050) | +31 / -4, +61 answers | 0.003 "
        "| 80.0% to 86.0% | 4.0% to 5.0% | kept |",
        "| 2 | no draft (no misalignments) |  |  |  |  |  |  |",
        "| 1 | Is it D? (at r.n) | passed (+0 / -0, +0 answers, p 0.010 of 0.050) |  |  |  |  "
        "| waits for a question below it |",
        "| 2 | Is it E? (at r.n) | passed (+9 / -1, +20 answers, p 0.010 of 0.050) | +31 / -4, +61 answers | 0.003 "
        "| 80.0% to 86.0% | 4.0% to 5.0% | kept |",
        "| 3 | Is it F? If no: Is it G? (at r.n) | failed (+3 / -3, +0 answers, p 0.400 of 0.050) |  |  |  |  "
        "| not kept |",
        "| 3 | Is it F? (at r.n) |  |  |  |  |  | not kept |"]


def test_growth_says_how_large_it_got_and_why_it_stopped(study):
    assert "2 of 3 steps, 1 rules kept." in study
    assert ("The kept tree has 3 levels and 4 predictions, the largest had 4 levels and 5 predictions. "
            "Why it stopped: no branch holds 6 repeated mistakes.") in study
    # A step that is still running already shows its run.
    assert "running, $1.50, records `texp-1`" in study and "waiting, $1.50, records none yet" in study


def test_comparisons_name_both_sides(study):
    named = {line.split(" | ")[0].strip("| "): line for line in study.splitlines()
             if " against " in line and "| gpt-6-luna-low |" in line}
    assert set(named) == {
        "graph against simple question", "tree against simple question",
        "graph against claude-haiku-5-5-low with the simple question",
        "graph against simple question with a neutral rule",
        "simple question asked twice, one yes is enough against simple question",
        "graph against simple question asked twice, one yes is enough",
        "simple question with a neutral rule against simple question",
        "the simple question against itself"}
    assert "+26 / -0 | +26 | +26.0" in named["graph against simple question"]
    assert named["tree against simple question"].endswith("| did not grow |")


def test_rates_come_with_their_range(study):
    line = next(line for line in study.splitlines() if line.startswith("| graph | gpt-6-luna-low | 196 of 200"))
    assert "| 96.0% (90.2 to 98.4) | 0.0% (0.0 to 3.7) | 2 | 0 |" in line


def test_digits_are_compared_on_right_answers_alone():
    truth = {i: str(n % 10) for n, i in enumerate(IDS)}
    eights = [i for i in IDS if truth[i] == "8"]
    read = lambda wrong: {i: "3" if i in eights[:wrong] else label for i, label in truth.items()}  # noqa: E731
    reading = fr.summarize(truth, [
        *[(fr.SIMPLE, HAIKU, read(12))] * 2, *[(fr.SIMPLE_AGAIN, HAIKU, read(12))] * 2,
        *[(fr.GRAPH, HAIKU, read(2))] * 2, (fr.SIMPLE, LUNA, read(1)), (fr.GRAPH, LUNA, read(1))],
        task=task_for_area("MNIST_Digits"), primary=HAIKU, best_start=LUNA, grew={fr.GRAPH: True, fr.TREE: False})
    text = "".join(report.final({"primary_reader": HAIKU, "best_start": LUNA, **reading}))
    line = next(line for line in text.splitlines() if line.startswith("| graph against simple question | claude"))
    assert line.startswith("| graph against simple question | claude-haiku-5-5-low | +10 / -0 | +10 |  |  | +5.0 (")


def test_the_report_names_the_pictures_that_stand_beside_the_graphs():
    truth = dict.fromkeys(IDS, "8")
    read = lambda wrong: {i: "3" if n < wrong else "8" for n, i in enumerate(IDS)}  # noqa: E731
    reading = fr.summarize(truth, [
        (fr.SIMPLE, LUNA, read(30)), (fr.GRAPH, LUNA, read(9)), (fr.SUREST, LUNA, read(8)),
        *((fr.BY_CHANCE, LUNA, read(wrong)) for wrong in (12, 20))],
        task=task_for_area("MNIST_Digits"), primary=LUNA, grew={fr.GRAPH: True}, draws=2)
    text = "".join(report.final({"primary_reader": LUNA, **reading}))
    assert {line.split(" | ")[0].strip("| "): line.split(" | ")[2:4]
            for line in text.splitlines() if " pictures: " in line and " against " in line} == {
        "graph against as many pictures: its surest mistakes": ["+0 / -1", "-1"],
        # Each reading stands beside every set, so the gain is an average over the sets.
        "graph against as many pictures: drawn by chance": ["+11 / -0", "+7"],
        "as many pictures: its surest mistakes against as many pictures: drawn by chance": ["+12 / -0", "+8"]}


def test_a_tree_costs_its_first_answer_and_the_questions_it_needs():
    run = lambda policy, kind, cost, reader=HAIKU: {  # noqa: E731
        "policy": policy, "kind": kind, "readers": [reader], "ids": [policy], "cost_usd": cost}
    text = report.use({"primary_reader": HAIKU, "results": [{"n": 2000}], "runs": [
        run(fr.SIMPLE, "judges", .2), run(fr.SIMPLE, "judges", .4), run(fr.SIMPLE_AGAIN, "judges", .2),
        run(fr.GRAPH, "judges", .5), run(fr.TREE, "tree", .1), run(fr.TREE, "tree", 9, reader=LUNA)]},
        questions_of=lambda _: (500, 1000))     # Half of the images in its requests only fill them up.
    assert text.splitlines()[2:] == ["| simple question | 1.00 | $0.150 |", "| graph | 1.00 | $0.250 |",
                                     "| tree | 1.25 | $0.125 |"]


def test_a_tree_with_a_second_reader_pays_for_it_where_it_asks():
    run = lambda policy, kind, cost, reader=HAIKU, **more: {  # noqa: E731
        "policy": policy, "kind": kind, "readers": [reader], "ids": [policy], "cost_usd": cost, **more}
    text = report.use({"primary_reader": HAIKU, "second_reader": LUNA, "results": [{"n": 2000}], "runs": [
        run(fr.SIMPLE, "judges", 8, LUNA), run(fr.SIMPLE_AGAIN, "judges", 0, taken_from="final-1"),
        run(fr.TREE, "tree", 0)]}, questions_of=lambda _: (0, 0),
        cost_of=lambda run: .2 if run.get("taken_from") else run["cost_usd"], second_of=lambda _: 500)
    # 1,000 first answers cost $0.10. A quarter of the images then goes to the second reader, at $4 per 1,000.
    assert text.splitlines()[2:] == ["| tree | 1.25 | $1.100 |"]


@pytest.mark.parametrize("shape, held", [("alone", 60), ("branch", 600), ("judge", 600)])
def test_the_images_in_a_trees_requests_follow_from_its_shape(shape, held):
    asked = {"ledger_total": {"gate": {"questions": 55, "calls": 60}}, "config": {"question_shape": shape}}
    assert report.questions(asked) == (55, held)


def test_a_tree_that_splits_only_by_how_sure_the_first_answer_was_asks_nobody():
    assert report.questions({"ledger_total": {"cost_usd": 0}, "config": {"question_shape": "alone"}}) == (0, 0)
    text = report.use({"primary_reader": HAIKU, "results": [{"n": 2000}], "runs": [
        {"policy": policy, "kind": kind, "readers": [HAIKU], "ids": ["x"], "cost_usd": cost}
        for policy, kind, cost in ((fr.SIMPLE_AGAIN, "judges", .2), (fr.TREE, "tree", 0))]}, lambda _: (0, 0))
    assert text.splitlines()[2:] == ["| tree | 1.00 | $0.100 |"]


def test_digits_are_counted_by_label_and_by_kind_of_mistake():
    column = lambda policy, labels, reader=HAIKU: {  # noqa: E731
        "policy": policy, "reader": reader, "answers": labels}
    by_label, mistakes = report.where(HAIKU, {"truth": ["8", "8", "9", "3"], "columns": [
        column(fr.SIMPLE, ["9", "9", "9", "3"]), column(fr.SIMPLE, ["8", "9", "9", None]),
        column(fr.GRAPH, ["8", "8", "8", "3"]), column(fr.GRAPH, ["8", "8", "9", "3"]),
        column(fr.SIMPLE, ["1", "1", "1", "1"], reader=LUNA), column(fr.NEUTRAL, ["1", "1", "1", "1"])]},
        groups=["8", "8", "9", "3"])
    assert by_label.splitlines() == ["| Images | Number | simple question | graph |", "| --- | --- | --- | --- |",
                                     "| 3 | 1 | 0.5 | 1.0 |", "| 8 | 2 | 0.5 | 2.0 |", "| 9 | 1 | 1.0 | 0.5 |"]
    assert mistakes.splitlines()[2:] == ["| 8 read as 9 | 1.5 | 0.0 |", "| 9 read as 8 | 0.0 | 0.5 |"]


def test_the_course_of_growth_can_be_drawn():
    def grew(**counted):
        kept = {"k": 1, "started_at": "2026-12-23T06:00:00Z", "closed_at": "2026-12-23T06:03:30+00:00",
                "draft_screen": {"screens": [{"pass": False}, {"pass": True, "learned": [{"rule": "Look at C."}]}]},
                "gate": {**GATE, "comparison": counted}}
        refused = {"k": 2, "started_at": "2026-12-23T06:03:30Z", "closed_at": "2026-12-23T06:10:00Z",
                   "gate": {**kept["gate"], "decision": "skip"}, "draft_screen": kept["draft_screen"]}
        return report.growth_points("graph", {"cycles": [{"k": 0}, kept, refused, {"k": 3, "status": "open"}]})

    photos = grew(rates_basis="positive class gen_ai", recall_unit=1 / 50, fpr_unit=1 / 100)
    assert (photos["minutes"], photos["steps"]) == (10, 3)
    (one,) = photos["kept"]
    assert (one["minute"], one["change"], one["fpr_after"]) == (3.5, "Look at C.", .05)
    assert (one["right_before"], one["right_after"]) == (40 + 96, 43 + 95)
    # Digits have one rate per digit. The mean of their recalls is the share of right answers.
    (one,) = grew(rates_basis="macro", recall_unit=1 / 1000, fpr_unit=1 / 9000)["kept"]
    assert (one["right_before"], one["right_after"]) == (800, 860)
    assert report.growth_points("tree", {"cycles": [{"k": 0}]}) == {
        "minutes": 0, "steps": 0, "stopped": None, "kept": []}
