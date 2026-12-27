"""The scan finds what went wrong with the form of a study's answers, and never says how many were right."""
import json
from types import SimpleNamespace

import pytest

from pipeline import runner
from pipeline.providers import kg_label
from pipeline.providers.registry import build_client
from scripts import scan_answers
from tests.test_decisions_learner import _run
from tests.test_own_server import A_FIVE, CUE, QWEN

BARE, UNCLEAR = f'[{{"label": "5", {CUE}}}]', "It is a 5, or a 6."


@pytest.fixture
def scanned(tmp_path, monkeypatch, capsys):
    """``scanned(replies)``: the scan of a study with one reading of seven digits, whose replies come in this order."""
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("RUSH_LOCAL_BASE_URL", "http://127.0.0.1:1/v1")

    def scan(*passes):
        records = []
        for replies in passes:
            left = iter(replies)

            def create(**_):
                reply = next(left, A_FIVE)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="" if reply is None else reply),
                                             finish_reason="length" if reply is None else "stop")],
                    usage=SimpleNamespace(prompt_tokens=700, completion_tokens=90, prompt_tokens_details=None))

            service = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            file, _ = _run(tmp_path, [QWEN], batch_size=1, concurrency=1, dry_run=False,
                           client_factory=lambda _: build_client(QWEN, client=service))
            records.append({"kind": "judges", "id": file.parent.name, "reading": 1})
        data = file.parents[2]
        (data / "studies/study-1").mkdir(parents=True, exist_ok=True)
        (data / "studies/study-1/study.json").write_text(json.dumps(
            {"steps": [{"title": "The simple question", "records": records}]}))
        assert scan_answers.main(["study-1", "--data", str(data), "--json"]) == 0
        (found,) = json.loads(capsys.readouterr().out)
        assert scan_answers.main(["study-1", "--data", str(data)]) == 0
        return found, capsys.readouterr().out

    return scan


def test_every_kind_of_trouble_is_counted_and_the_words_are_shown(scanned):
    # Unreadable twice, unreadable once, cut off, empty twice, another form, and two in good form.
    found, text = scanned([UNCLEAR, UNCLEAR, UNCLEAR, A_FIVE, None, "", "", BARE])
    assert (found["images"], found["answered"], found["replies"]) == (7, 4, 10)
    assert found["answered_at_reply"] == {"1": 3, "2": 1} and found["most_replies_for_one"] == 2
    assert found["without_answer"] == {"cut off": 1, "empty": 1, "unreadable": 1}
    assert found["other_form"] == {"no frame around the item": 1} and found["refused_today"] == []
    # The words of all three replies without an answer, also of the one that a second try replaced.
    assert [u["reply"] for u in found["unread"]] == [UNCLEAR] * 3 and text.count("no answer in") == 3
    assert "7 images, 10 replies, 4 answered" in text and "right" not in text


def test_the_replies_of_a_further_run_are_added_up(scanned):
    """The study of 27 December still asked again in a second run."""
    found, _ = scanned([UNCLEAR, UNCLEAR], [UNCLEAR])
    # The second run here reads all seven again. The first digit had two replies before, and gets its answer at the fourth.
    assert found["most_replies_for_one"] == 4 and found["answered_at_reply"] == {"1": 6, "4": 1}
    assert found["without_answer"] == {}


def test_a_reply_that_the_reader_of_today_would_refuse_is_named(scanned, monkeypatch, tmp_path):
    two = A_FIVE.replace("{", '{"label": "6", ', 1)
    with monkeypatch.context() as older:
        # The reader of 27 December took the digit in the list.
        older.setattr("pipeline.providers.openai_client.PARTS", ())
        found, _ = scanned([two])
        assert found["refused_today"] == [] and found["other_form"] == {"words or fields beside it": 1}
    study = json.loads((tmp_path / "studies/study-1/study.json").read_text())
    ((_, _, found),) = scan_answers.readings(study, tmp_path)
    assert [r["reply"] for r in found["refused_today"]] == [two]


@pytest.mark.parametrize("reply, what", [
    ("yes", "the bare word"), (BARE.replace("5", "yes"), "no frame around the item"), (A_FIVE[:-2], "damaged JSON"),
    (A_FIVE.replace("img001", "IMAGE 1"), "another name for the image, or none"),
    (A_FIVE.replace("0.9", '"0.9"'), "the confidence in quotes"), (f"Here: {A_FIVE}", "words or fields beside it")])
def test_the_form_has_a_name(reply, what):
    assert scan_answers.form(reply, ("yes", "no")) == what
