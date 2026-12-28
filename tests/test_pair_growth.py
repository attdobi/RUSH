"""How a graph and a tree learn on top of a second look. A stand-in answers and another one writes."""
from collections import defaultdict
from dataclasses import replace

import pytest

from pipeline.experiment import pair_growth as growth
from pipeline.experiment.pair_growth import Case, Graph, Said, Tree
from pipeline.scoring.tasks import MNIST_MULTICLASS
from pipeline.tree.model import NO, YES, question_id

FORMS = (Graph, Tree)
# A 4 is open at the top. Among those that are closed, one with a tail is a 4 too. The judge says 9 to all of them.
# Of the images in doubt between 2 and 7 it gets every 7 with a bar wrong.
OPEN, TAIL, BAR = "Is the top open?", "Does it have a tail?", "Is there a bar?"
USELESS, SWAPS = "Is it dark?", "Is it a digit?"


def _case(form, name):
    """``b-open-3`` is the third open one of the second half."""
    kind = name.split("-")[1]
    pair, said = ("2|7", "2") if kind in ("two", "bar") else ("4|9", "9")
    truth = {"open": "4", "tail": "4", "plain": "9", "two": "2", "bar": "7"}[kind]
    return Case(name, truth, pair, said, form.place(pair, said))


def _cases(form, where, n=4, kinds=("open", "tail", "plain", "plain2", "two", "bar")):
    return [_case(form, f"{where}-{kind.rstrip('2')}-{kind}{i}") for kind in kinds for i in range(n)]


class Judge:
    """It answers what a text asks for. A graph hears several lines, and the ones it can use decide."""

    def __init__(self, form):
        self.form, self.calls = form, []

    def __call__(self, stage, k, asked):
        self.calls.append((stage, k, [(case.image, texts) for case, texts in asked]))
        return {case.image: Said(self.says(case, texts), "I looked.", 0.7) for case, texts in asked}

    def says(self, case, texts):
        kind = case.image.split("-")[1]
        seen = {OPEN: kind == "open", TAIL: kind == "tail", BAR: kind == "bar", SWAPS: True, USELESS: False}
        if isinstance(self.form, Tree):
            return YES if seen[texts[-1]] else NO
        gives = {OPEN: "4", TAIL: "4", BAR: "7", SWAPS: "4"}
        return next((gives[text] for text in texts if seen[text]), "2" if case.pair == "2|7" else "9")


class Writer:
    def __init__(self, *rounds):
        self.rounds, self.sheets = rounds, []

    def __call__(self, k, sheets):
        self.sheets.append(sheets)
        return {sheet.place: self.rounds[k - 1][sheet.pair] for sheet in sheets}


def _net_gain(before, after):
    return {"pass": sum(case.right for case in after) > sum(case.right for case in before)}


def _grow(form, *rounds, decide=_net_gain, judge=None, **options):
    judge, writer = judge or Judge(form), Writer(*rounds)
    halves = [_cases(form, half) for half in "ab"]
    found = list(growth.grow(form, halves, _cases(form, "v"), write=writer, ask=judge, decide=decide, seed="s",
                             rounds=len(rounds), **options))
    return found, judge, writer


FIRST = {"4|9": [USELESS, OPEN, SWAPS], "2|7": [USELESS, SWAPS, USELESS]}


@pytest.mark.parametrize("form", FORMS)
def test_the_other_half_picks_the_text_and_the_validation_images_decide(form):
    form = form()
    (one,), judge, writer = _grow(form, FIRST)
    # Written from the mistakes of the first half, the place with the most first.
    assert [(sheet.pair, len(sheet.wrong), len(sheet.right)) for sheet in one.sheets] == [("4|9", 8, 4), ("2|7", 4, 4)]
    assert all(case.image[0] == "a" for sheet in one.sheets for case in (*sheet.wrong, *sheet.right))
    assert not any(case.right for sheet in one.sheets for case in sheet.wrong)
    assert {case.image[0] for case in one.writing} == {"a"} and len(one.writing) == 24
    # The second half read three texts for each place, the validation images only the best one.
    assert [(stage, {image[0] for image, _ in asked}, len(asked)) for stage, _, asked in judge.calls] == [
        *[("draft_check", {"b"}, 24)] * 3, ("validation", {"v"}, 16), ("training", {"a"}, 16)]
    kept = one.chosen[one.sheets[0].place]
    assert (kept.text, kept.fixed, kept.broken) == (OPEN, 4, 0) and one.kept
    assert list(form.learned) == [one.sheets[0].place] == list(one.chosen)
    # The four open ones of the validation images are right now.
    assert [case.image for old, case in zip(_cases(form, "v"), one.checks) if case.right > old.right] == [
        f"v-open-open{i}" for i in range(4)]


@pytest.mark.parametrize("form", FORMS)
def test_only_mistakes_that_a_text_about_the_two_labels_can_repair_count(form):
    """In doubt between 4 and 9, some of these are an 8. The writer does not see them, whatever the judge says."""
    form = form()
    halves = [[replace(case, truth="8") if case.image.endswith(("open0", "open1", "two0")) else case
               for case in _cases(form, half, kinds=("open", "plain", "two"))] for half in "ab"]
    # Of the four mistakes in each half two are left, one too few.
    assert sum(not case.right for case in halves[0] if case.pair == "4|9") == 4
    assert not list(growth.grow(form, halves, [], write=None, ask=None, decide=None, seed="s"))
    halves[0] += [replace(case, image=f"{case.image}-more") for case in halves[0]]
    writer, judge = Writer({"4|9": [OPEN]}), Judge(form)
    (one,) = growth.grow(form, halves, _cases(form, "v"), write=writer, ask=judge, decide=_net_gain, seed="s", rounds=1)
    assert [(sheet.pair, sheet.mistakes, {case.truth for case in sheet.wrong}) for sheet in one.sheets] == [
        ("4|9", 4, {"4"})]
    # The other half has to hold one that can be repaired, too.
    halves[1] = [replace(case, truth="8") for case in halves[1]]
    assert not list(growth.grow(type(form)(), halves, [], write=None, ask=None, decide=None, seed="s"))


@pytest.mark.parametrize("form", FORMS)
def test_a_text_that_spoils_as_much_as_it_repairs_is_not_chosen(form):
    form = form()
    (one,), judge, _ = _grow(form, {"4|9": [SWAPS, USELESS], "2|7": [USELESS]})
    # It turns eight 4s and eight 9s around.
    swaps = one.drafts[one.sheets[0].place][0]
    assert (swaps.fixed, swaps.broken) == (8, 8)
    assert one.chosen == {} and one.rule is None and not one.kept and not form.learned
    assert {stage for stage, *_ in judge.calls} == {"draft_check"} and one.checks == _cases(form, "v")


@pytest.mark.parametrize("form", FORMS)
def test_a_refused_round_is_followed_by_new_texts_from_the_other_half(form):
    form, rules = form(), iter([{"pass": False}, {"pass": True}])
    (one, two), judge, writer = _grow(form, FIRST, {"4|9": [TAIL], "2|7": [BAR]}, decide=lambda *_: next(rules))
    assert (one.kept, two.kept) == (False, True) and one.checks == _cases(form, "v") != one.tried
    assert {case.image[0] for sheet in two.sheets for case in sheet.wrong} == {"b"}
    # The writer hears what was tried there and what it did.
    assert [(draft.text, draft.fixed) for draft in two.sheets[0].tried] == [(USELESS, 0), (OPEN, 4), (SWAPS, 8)]
    assert one.sheets[0].tried == [] and {sheet.pair for sheet in two.sheets} == {"4|9", "2|7"}
    assert [texts[0] for texts in form.learned.values()] == [TAIL, BAR]
    # The first half reads nothing twice: it was not asked with the refused texts.
    assert not any(stage == "training" for stage, k, _ in judge.calls if k == 1)


@pytest.mark.parametrize("form", FORMS)
def test_the_next_round_starts_from_the_new_answers(form):
    form = form()
    (one, two), judge, writer = _grow(form, FIRST, {"4|9": [TAIL], "2|7": [BAR]})
    assert one.kept and two.kept and all(case.right for case in two.checks)
    (sheet,) = (sheet for sheet in two.sheets if sheet.pair == "4|9")
    if isinstance(form, Graph):
        # All lines of a pair go along, the old one first.
        assert form.learned == {"4|9": [OPEN, TAIL], "2|7": [BAR]} and form.told(sheet.place) == [OPEN, TAIL]
        assert [draft.text for draft in sheet.tried] == [USELESS, SWAPS]
        assert {texts for stage, k, asked in judge.calls if (stage, k) == ("validation", 2) for _, texts in asked} == {
            (OPEN, TAIL), (BAR,)}
    else:
        # The open ones are right, so the next question goes to the closed ones alone.
        assert form.learned == {"4|9 9 ": (OPEN, "4", "9"), "4|9 9 n": (TAIL, "4", "9"), "2|7 2 ": (BAR, "7", "2")}
        assert sheet.place == "4|9 9 n" and form.told(sheet.place) == [(OPEN, NO)] and sheet.tried == []
        assert not any("open" in image for stage, k, asked in judge.calls if k == 2 for image, _ in asked)
    assert {case.image.split("-")[1] for case in sheet.wrong} == {"tail"}
    # The right answers show both labels of the pair, wherever they are in the tree.
    assert {case.truth for case in sheet.right} == {"4", "9"}


@pytest.mark.parametrize("form", FORMS)
def test_a_grown_form_reads_images_as_it_did_when_it_grew(form):
    grown = form()
    (_, last), judge, _ = _grow(grown, FIRST, {"4|9": [TAIL], "2|7": [BAR]})
    again, calls = form(grown.learned), len(judge.calls)
    assert again.learned == grown.learned
    said = again.read(_cases(form, "v"), judge, "final")
    assert [(case.image, case.said, case.place) for case in said] == [
        (case.image, case.said, case.place) for case in last.checks]
    # One request for an image with the graph, and one for each question on its way with the tree.
    assert len(judge.calls) - calls == (1 if form is Graph else 2)
    # Where nothing was learned, the answer of the second look stands.
    assert form({}).read(_cases(form, "v"), judge, "final") == _cases(form, "v")


def test_the_tree_is_a_decision_tree_below_the_ten_answers():
    form = Tree()
    (_, last), judge, _ = _grow(form, FIRST, {"4|9": [TAIL], "2|7": [BAR]})
    form.learned["2|4 2 "] = ("Is it round?", "2", "4")
    form.learned["2|7 5 "] = ("Is it flat?", "7", "2")
    tree = form.policy(area="MNIST_Digits", classes=MNIST_MULTICLASS.classes, question="Which digit is it?",
                       version="t2")
    asked = {node.node_id: node.question for node in tree.question_nodes()}
    assert asked == {
        "r": "Which digit is it?",
        "r.9": "Is it in doubt between 4 and 9?", "r.9.y": OPEN, "r.9.y.n": TAIL,
        "r.2": "Is it in doubt between 2 and 7?", "r.2.y": BAR,
        # A second pair where it said 2 comes below the first.
        "r.2.n": "Is it in doubt between 2 and 4?", "r.2.n.y": "Is it round?",
        # The second look can name a third label.
        "r.5": "Is it in doubt between 2 and 7?", "r.5.y": "Is it flat?"}
    assert tree.version == "t2" and tree.nodes["r.9.n"].label == tree.nodes["r.9.y"].label == "9"
    root = tree.nodes["r"].question_id
    for start, end in zip(_cases(form, "v"), last.checks):
        pairs = {question_id(growth.in_doubt_question(pair)): YES if pair == start.pair else NO
                 for pair in ("4|9", "2|7", "2|4")}
        answers = {question_id(text): judge.says(start, (text,)) for text in (OPEN, TAIL, BAR)}
        assert tree.decide({root: start.said, **pairs, **answers}).label == end.said == end.truth
        # Without a doubt the first answer stands.
        assert tree.decide({root: start.said, **dict.fromkeys(pairs, NO)}).label == start.said


@pytest.mark.parametrize("form", FORMS)
def test_an_image_without_a_usable_answer_is_wrong(form):
    form = form()
    lost = _cases(form, "v")[0]

    class Mute(Judge):
        def says(self, case, texts):
            return None if case.image == lost.image and texts == (OPEN,) else super().says(case, texts)

    (one, two), judge, _ = _grow(form, FIRST, {"4|9": [TAIL], "2|7": [BAR]}, judge=Mute(form))
    after = one.checks[0]
    assert (after.image, after.said, after.right) == (lost.image, None, False)
    # The next request to the graph shows more lines, so it can be right again. The tree does not know where to go on.
    asked = [image for stage, k, some in judge.calls if (stage, k) == ("validation", 2) for image, _ in some]
    assert (lost.image in asked, two.checks[0].right) == ((True, True) if isinstance(form, Graph) else (False, False))
    assert Tree.place("4|9", None) is None and Graph.place("4|9", None) == "4|9"


@pytest.mark.parametrize("form", FORMS)
def test_growth_ends_where_too_few_mistakes_are_left(form):
    form = form()
    everything = {"4|9": [OPEN, TAIL], "2|7": [BAR]}
    found, _, writer = _grow(form, everything, everything, everything, everything, everything)
    assert [one.kept for one in found] == [True, True] and len(writer.sheets) == 2
    assert all(case.right for case in found[-1].checks)


def test_a_place_needs_mistakes_in_both_halves():
    form = Graph()
    cases = defaultdict(list)
    for half, n in (("a", 3), ("b", 1)):
        cases[half] = [*_cases(form, half, n, ["open"]), *_cases(form, half, 3, ["plain"])]
    assert [sheet.place for sheet in growth._sheets(cases["a"], cases["b"], {}, "s")] == ["4|9"]
    # Two mistakes are too few to write from, and a text cannot be checked where all is right.
    assert growth._sheets(cases["b"], cases["a"], {}, "s") == []
    assert growth._sheets(cases["a"], _cases(form, "b", 3, ["plain"]), {}, "s") == []


def test_of_two_texts_that_help_as_much_the_one_that_spoils_less_wins():
    one, two, three, four = (growth.Draft(str(n), fixed=fixed, broken=broken)
                             for n, (fixed, broken) in enumerate([(5, 3), (3, 1), (3, 1), (2, 2)]))
    assert growth._best([one, two, three, four]) is two and growth._best([four]) is None and growth._best([]) is None


def test_yes_and_no_stand_for_one_label_of_the_pair_each():
    form = Tree()
    cases = [_case(form, name) for name in ("a-open-1", "a-open-2", "a-plain-1", "a-tail-1", "a-plain-2")]

    def gives(*answers, cases=cases):
        return form.answered(cases, {case.image: Said(answer) for case, answer in zip(cases, answers)})

    # Two 4s and a 9 got a yes, a 4 and a 9 a no.
    after, labels = gives(YES, YES, YES, NO, NO)
    assert labels == ("4", "9") and [case.said for case in after] == ["4", "4", "4", "9", "9"]
    assert {case.place for case in after} == {"4|9 9 y", "4|9 9 n"}
    # The other way around, although four of the five images are 4s now.
    assert gives(NO, NO, YES, NO, NO, cases=[*cases[:4], _case(form, "a-open-3")])[1] == ("9", "4")
    # Of two ways that are as good, no keeps the label of the branch.
    assert gives(YES, NO, cases=[cases[0], cases[1]])[1] == ("4", "9")
    assert gives(None, None, cases=cases[:2])[1] == ("4", "9")
    # Where the second look named a third label, each of the two is as good.
    lost = [replace(cases[0], said="7", place=form.place("4|9", "7"))]
    assert gives(YES, cases=lost)[1] == ("4", "9") and gives(NO, cases=lost)[1] == ("9", "4")


def test_a_branch_where_the_judge_is_mostly_wrong_gets_another_label_without_a_question():
    form = Tree()
    # It says 9 to three open 4s and two plain 9s, and 2 to three 2s and as many 7s.
    cases = [*_cases(form, "a", 3, ["open", "two", "bar"]), *_cases(form, "a", 2, ["plain"])]
    assert growth.mostly_wrong(cases) == {"4|9 9 ": "4"}
    # Two mistakes are too few to say so, and an image without an answer has no branch.
    assert growth.mostly_wrong(_cases(form, "a", 2, ["open"])) == {}
    assert growth.mostly_wrong([replace(case, said=None) for case in cases]) == {}
    # A third label is neither of the two that the image is in doubt between.
    assert growth.mostly_wrong([replace(case, truth="6") for case in cases]) == {}
