"""What the writer of a graph and a tree is asked for a pair of labels, what its reply may say, and what it may cost."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from threading import Barrier, Event

from PIL import Image
import pytest

from pipeline.experiment import pair_writer as writer
from pipeline.experiment.pair_growth import Case, Draft, Graph, Sheet, Tree
from pipeline.providers.kg_label import MNIST_QUESTION

AREA = "MNIST_Digits"
LINE = "A 4 is open at the top. A 9 closes its loop."
QUESTION = "Are the two upper strokes apart at the top?"


def _sheet(form, *, tried=(), said="9"):
    wrong = [Case(f"a{i}", "4", "4|9", said, form.place("4|9", said), "A closed loop." * i) for i in range(2)]
    right = [Case(f"b{i}", label, "4|9", label, form.place("4|9", label)) for i, label in enumerate("49")]
    return Sheet(form.place("4|9", said), "4|9", 7, wrong, right, list(tried))


def _reply(*texts):
    return json.dumps({"texts": [{"text": text, "why": "A pen that lifts leaves a gap."} for text in texts]})


def _about(messages):
    return json.loads(messages[1]["content"][0]["text"])


def _messages(sheet, form):
    return writer.messages(sheet, form, area=AREA, pictures={
        case.image: f"data:{case.image}" for case in (*sheet.wrong, *sheet.right)})


def test_a_graph_and_a_tree_get_the_same_request_but_for_what_a_text_looks_like():
    asked = [_messages(_sheet(form), form)[0]["content"] for form in (Graph(), Tree())]
    assert all(MNIST_QUESTION in text and "Learn the rule and not the example" in text for text in asked)
    line, question = (text.replace(writer.HOW[kind], "").replace(name, "texts") for text, kind, name in zip(
        asked, ("line", "question"), ("lines", "yes/no questions")))
    assert line == question
    assert "at most 60 words" in asked[0] and "ends with a question mark" in asked[1]


def test_the_writer_sees_the_mistakes_the_right_answers_and_what_is_there_already():
    graph = Graph({"4|9": [LINE]})
    sheet = _sheet(graph, tried=[Draft("Look at the tail.", fixed=2, broken=5)])
    sent = _messages(sheet, graph)
    assert _about(sent) == {
        "in_doubt_between": ["4", "9"], "mistakes_there": 7, "the_model_is_told_already": [LINE],
        "tried_before": [{"text": "Look at the tail.", "repaired": 2, "spoiled": 5}]}
    rows = [part.get("text") or part["image_url"]["url"] for part in sent[1]["content"][1:]]
    assert rows == [
        "WRONG. The right label is 4. The model said 9.", "data:a0",
        "WRONG. The right label is 4. The model said 9.", "data:a1",
        "RIGHT. The right label is 4. The model said 4.", "data:b0",
        "RIGHT. The right label is 9. The model said 9.", "data:b1"]
    tree = Tree({"4|9 9 ": (QUESTION, "4", "9")})
    place = "4|9 9 n"
    about = _about(_messages(_sheet(tree)._replace(place=place), tree))
    assert about == {"in_doubt_between": ["4", "9"], "mistakes_there": 7, "label_so_far": "9",
                     "questions_on_the_way": [{"question": QUESTION, "answer": "no"}]}
    nothing = _sheet(graph, said=None)
    assert "The model gave no usable answer." in json.dumps(_messages(nothing, graph))


@pytest.mark.parametrize("form, text, why", [
    (Graph(), LINE, None),
    (Tree(), QUESTION, None),
    (Graph(), "", "not one line"),
    (Graph(), LINE + " and so on" * 20, "the limit is 60"),
    (Graph(), "Look at the tail.", "neither of the two labels"),
    (Graph(), "In sample id 4 the top is open.", "it says 'sample id'"),
    (Graph({"4|9": [LINE]}), LINE.lower().replace("a 4", "A 4"), "told that already"),
    (Tree(), "Are the two upper strokes apart at the top", "question mark"),
    (Tree(), "Is the digit a 4?", "asks for the label"),
    (Tree(), "Is there a gap " * 25 + "?", "the limit is"),
])
def test_a_text_that_cannot_be_used_is_refused_in_words_the_writer_can_act_on(form, text, why):
    found = writer.problem(text, _sheet(form), form, area=AREA)
    assert found is None if why is None else why in found


def test_the_writer_sees_the_same_of_every_judge():
    """A chat model gives a reason, a Decisions model a probability. One method for all of them can't use either."""
    sheet, form = _sheet(Graph()), Graph()
    seen = [[replace(case, **beside) for case in sheet.wrong] for beside in (
        {"why": "A closed loop.", "sure": .9}, {"why": "", "sure": .62}, {"why": "", "sure": None})]
    chat, decisions, plain = (_messages(sheet._replace(wrong=wrong), form) for wrong in seen)
    assert chat == decisions == plain
    assert "with the right label and with what it said." in plain[0]["content"]


def test_what_was_tried_or_asked_on_the_way_is_not_asked_again():
    tree = Tree({"4|9 9 ": (QUESTION, "4", "9")})
    sheet = _sheet(tree, tried=[Draft("Is the stem straight?")])._replace(place="4|9 9 n")
    assert "tried before" in writer.problem(QUESTION, sheet, tree, area=AREA)
    assert "tried before" in writer.problem("Is the stem straight?", sheet, tree, area=AREA)
    assert writer.problem("Is the stem slanted?", sheet, tree, area=AREA) is None


def test_a_reply_keeps_its_good_texts_and_each_only_once():
    form = Graph()
    reply = _reply("Look at the tail.", LINE, LINE.upper(), "A 9 has a loop.", "A 4 has two arms.", "A 4 has corners.")
    assert [one.text for one in writer.parse(reply, _sheet(form), form, area=AREA)] == [
        LINE.upper(), "A 9 has a loop.", "A 4 has two arms."]
    assert writer.parse(f"```json\n{_reply(LINE)}\n```", _sheet(form), form, area=AREA)[0].why.startswith("A pen")
    for bad in ("", "I cannot see it.", "[]", '{"texts": 3}', '{"texts": [{"text": "A 4 is open."}]}'):
        with pytest.raises(ValueError, match="Reply with one JSON object"):
            writer.parse(bad, _sheet(form), form, area=AREA)
    with pytest.raises(ValueError, match="'Look at the tail.': it names neither of the two labels. Reply with"):
        writer.parse(_reply("Look at the tail."), _sheet(form), form, area=AREA)


def _files(tmp_path):
    files = {name: tmp_path / f"{name}.png" for name in ("a0", "a1", "b0", "b1")}
    for path in files.values():
        Image.new("L", (28, 28)).save(path)
    return files


class Chat:
    """Gives one reply after the other and notes what each call used."""

    def __init__(self, *replies):
        self.replies, self.sent, self.usage = list(replies), [], None

    def __call__(self, messages, **options):
        self.sent.append((messages, options))
        self.usage.append({"model_id": options["model_id"], "input_tokens": 10, "output_tokens": 5})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _writer(tmp_path, chat, form=Graph()):
    one = writer.Writer(AREA, form, _files(tmp_path), chat=chat)
    chat.usage = one.usage
    return one


def test_an_unusable_reply_is_asked_for_once_more_and_the_pictures_are_not_kept(tmp_path):
    chat = Chat(_reply("Look at the tail."), _reply(LINE))
    reply = _writer(tmp_path, chat).one(_sheet(Graph()))
    assert [one.text for one in reply.texts] == [LINE] and reply.error is None and len(reply.usage) == 2
    assert chat.sent[0][1]["model_id"] == "openai/gpt-6.3-astra-medium"
    assert chat.sent[0][1]["reasoning_effort"] == "high" == chat.sent[0][1]["reasoning_effort_override"]
    assert "neither of the two labels" in chat.sent[1][0][-1]["content"]
    assert "data:image" in json.dumps(chat.sent[0][0]) and "base64," not in json.dumps(reply.messages)


def test_a_place_without_a_usable_reply_gets_no_text_and_the_others_go_on(tmp_path, monkeypatch):
    monkeypatch.setattr(writer, "AT_ONCE", 1)
    chat = Chat(*["No."] * 3, _reply(LINE))
    one, sheet, got, asked = _writer(tmp_path, chat), _sheet(Graph()), [], []
    one.all([sheet, sheet], lambda place, reply: got.append(reply), lambda: asked.append(1), 9)
    assert got[0].texts == [] and got[0].error.startswith("ValueError") and len(got[0].usage) == 3
    assert [text.text for text in got[1].texts] == [LINE] and len(got[1].usage) == 1 and len(asked) == 2


def test_nobody_is_asked_once_a_run_has_to_stop(tmp_path):
    class Stop(RuntimeError):
        pass

    def check():
        raise Stop

    chat = Chat()
    with pytest.raises(Stop):
        _writer(tmp_path, chat).all([_sheet(Graph())], lambda *_: None, check, 9)
    assert chat.sent == []


def test_a_request_costs_at_most_its_longest_reply_and_generous_input():
    sent = [{"role": "system", "content": "ab"}, {"role": "user", "content": [
        {"type": "text", "text": "\u00e9"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]
    # Four bytes and a picture, all of it written to the cache, and 25,000 tokens of reply.
    assert writer.highest_price(writer.MODEL, sent) == pytest.approx((1004 * 8 * 1.25 + 25_000 * 40) / 1e6)
    assert writer.highest_price("local/qwen4-35b-a3b", sent) == 0


def _bought(purse, row, *, most=1.0):
    with purse.pays(most):
        purse.usage.append(row)


def test_nothing_is_asked_that_could_go_beyond_the_limit():
    row = {"model_id": writer.MODEL, "input_tokens": 0, "output_tokens": 10_000}     # $0.40
    purse = writer.Purse(2.0, [row] * 9)        # What came before does not count.
    for _ in range(3):
        _bought(purse, row)
    assert not purse.empty
    with pytest.raises(writer.LimitReached, match="could cost \\$1.00"):
        _bought(purse, row)
    assert purse.empty and len(purse.usage) == 12


def test_a_request_waits_until_the_others_give_back_what_they_did_not_need(monkeypatch):
    purse, both, go, asked = writer.Purse(2.5, []), Barrier(3), Event(), []

    def ask(name):
        with purse.pays(1.0):
            asked.append(name)
            both.wait(5)
            go.wait(5)

    with ThreadPoolExecutor(3) as pool:
        first = [pool.submit(ask, n) for n in range(2)]
        both.wait(5)
        both.reset()
        third = pool.submit(_bought, purse, {"model_id": "local/qwen4-35b-a3b"})
        assert not third.done() and len(asked) == 2 and not purse.usage
        go.set()
        for one in (*first, third):
            one.result(5)
    assert len(purse.usage) == 1 and not purse.empty and purse.aside == []
    # It does not wait forever. The writer then tries again after a pause.
    monkeypatch.setattr(writer, "WAIT_S", 0.01)
    with purse.pays(2.0), pytest.raises(TimeoutError):
        _bought(purse, {}, most=1.0)
    assert not purse.empty


def test_a_repeated_request_counts_as_well(tmp_path, monkeypatch):
    monkeypatch.setattr(writer, "highest_price", lambda *_: 0.001)
    chat, got = Chat(*["No."] * 3), []
    one = _writer(tmp_path, chat)
    # Each reply costs $0.00028. The third request could go beyond the limit.
    one.all([_sheet(Graph())], lambda _, reply: got.append(reply), lambda: None, 0.0014)
    assert len(chat.sent) == 2 == len(got[0].usage) and got[0].error.startswith("LimitReached") and one.purse.empty
