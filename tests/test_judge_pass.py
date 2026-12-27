"""A judges' reading outlasts a lost connection, and never pays for the same failure twice. No paid calls."""
import json
from pathlib import Path

import pytest

from pipeline import policy_diff
from pipeline.experiment import judge_pass
from pipeline.scoring.tasks import task_for_area

LUNA, HAIKU, QWEN = "openai/gpt-6-luna-low", "anthropic/claude-haiku-5-5-low", "local/qwen4-35b-a3b-low"
AREA = "Generative_AI"
IDS = [f"p{i:03d}" for i in range(200)]


@pytest.fixture
def reading(tmp_path, monkeypatch):
    """``reading(answered)``: ``answered(n, judge, images)`` gives the images that call ``n`` gets an answer for."""
    waits, asked = [], []
    monkeypatch.setattr(judge_pass, "wait", lambda seconds, stopped: waits.append(seconds))

    def go(answered, *, models=(LUNA,), ids=IDS, usd=.1, error=None, cut=(), unread=(), paid=(), code=0):
        def call(argv):
            go.halved.append(judge_pass.HALF_PRICE in argv)
            arg = lambda name: argv[argv.index(name) + 1]  # noqa: E731
            judges, images = arg("--models").split(","), arg("--sample-ids").split(",")
            asked.append((judges, images))
            folder = tmp_path / "data/runs" / arg("--run-id")
            folder.mkdir(parents=True)
            rows = [dict(image_id=i, model_id=m, labeler_id=m, label="gen_ai")
                    for m in judges for i in answered(len(asked), m, images)]
            (folder / "label_votes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            errors = [dict(model_id=judges[0], reason=error)] if error else [
                dict(model_id=m, image_id=i, reason="parse_failed", record=dict(batch_parse_failure="max_tokens"))
                for m in judges for i in images if i in cut] + [
                dict(model_id=m, image_id=i, reason="parse_failed") for m in judges for i in images if i in unread]
            (folder / "errors.jsonl").write_text("".join(json.dumps(e) + "\n" for e in errors))
            (folder / "run_manifest.json").write_text(json.dumps(dict(finished_at="now", cost=dict(
                per_model={m: dict(physical_requests=1, total_cost_usd=usd) for m in judges}))))
            return code

        got = judge_pass.ask(call, tmp_path, area=AREA, task=task_for_area(AREA), models=list(models),
                             ids=list(ids), manifest=tmp_path / "m.jsonl", paid=paid)
        return got, asked, waits
    go.halved = []
    return go


def test_a_long_list_of_images_goes_into_a_file_that_lives_as_long_as_the_reading():
    """Linux refuses an argument above 128 KB. A pass over 10,000 digits has more."""
    assert judge_pass.Listed(["a", "b"]).argument == "a,b"
    ids = [f"trn2k_{n:05d}" for n in range(10_000)]
    listed = judge_pass.Listed(ids)
    path = Path(listed.argument.removeprefix("@"))
    assert listed.argument.startswith("@") and path.read_text().split(",") == ids
    del listed
    assert not path.exists()


def test_a_few_missing_answers_are_asked_for_once_more_at_once(reading):
    got, asked, waits = reading(lambda n, judge, images: [] if n > 1 else images[4:])
    assert [len(images) for _, images in asked] == [200, 4] and waits == []
    assert got.missing == {LUNA: IDS[:4]} and not judge_pass.too_many(got.missing, IDS)
    assert got.spend.split_usd == pytest.approx(.2)


def test_a_lost_connection_is_waited_out_and_only_the_gap_is_asked_again(reading):
    # The line goes down after 150 images, comes back for 20 and is then stable.
    kept = {1: 150, 2: 20, 3: 200}
    got, asked, waits = reading(lambda n, judge, images: images[:kept[n]])
    assert [len(images) for _, images in asked] == [200, 50, 30] and waits == [30, 120]
    assert got.missing == {} and len(got.votes) == 200


@pytest.mark.parametrize("first, halved", [(4, [True, False]), (150, [True, True])])
def test_a_few_missing_answers_are_not_worth_another_batch(reading, first, halved):
    got, asked, _ = reading(lambda n, judge, images: images[first:] if n == 1 else images, models=(HAIKU,),
                            paid=["--live", judge_pass.HALF_PRICE])
    assert got.missing == {} and reading.halved == halved and [len(images) for _, images in asked] == [200, first]


def test_an_answer_that_was_cut_off_counts_as_wrong_and_is_not_asked_for_again(reading, capsys):
    """On a card of our own the limit on an answer is a choice. 30 of 200 is far more than a judge may lose."""
    got, asked, waits = reading(lambda n, judge, images: images[30:], models=(QWEN,), usd=0, cut=IDS[:30])
    assert len(asked) == 1 and waits == [] and got.missing == {} and len(got.votes) == 170
    assert ("30 answers count as wrong and are not asked for again: 30 cut off at the limit (max_tokens)."
            in capsys.readouterr().out)
    # What got lost beside them is asked for as ever.
    got, asked, _ = reading(lambda n, judge, images: images[34:] if n == 2 else images, models=(QWEN,), usd=0,
                            cut=IDS[:30])
    assert [len(images) for _, images in asked[1:]] == [200, 4] and got.missing == {}
    # A hosted judge has to answer.
    got, asked, _ = reading(lambda n, judge, images: images[30:] if len(images) > 30 else [], cut=IDS[:30])
    assert got.missing == {LUNA: IDS[:30]} and judge_pass.too_many(got.missing, IDS)


def test_an_answer_that_nobody_could_read_twice_counts_as_wrong_and_is_not_asked_for_again(reading, capsys):
    """The run asks a second time itself. Our own model gets no third chance, however many are missing for it."""
    got, asked, waits = reading(lambda n, judge, images: images[30:], models=(QWEN,), usd=0, unread=IDS[:30])
    assert len(asked) == 1 and waits == [] and got.missing == {} and len(got.votes) == 170
    assert "asked for again: 30 unreadable twice." in capsys.readouterr().out
    # Beside them the line went down for 20. Only those are asked for, in the same reading.
    got, asked, waits = reading(lambda n, judge, images: images[50:] if len(images) > 50 else images,
                                models=(QWEN,), usd=0, unread=IDS[:30])
    assert [images for _, images in asked[1:]] == [IDS, IDS[30:50]] and waits == [30] and got.missing == {}
    # A hosted judge is asked as ever.
    got, asked, _ = reading(lambda n, judge, images: images[4:] if len(images) > 4 else [], unread=IDS[:4])
    assert [len(images) for _, images in asked[3:]] == [200, 4] and got.missing == {LUNA: IDS[:4]}


def test_a_limit_that_cuts_off_most_answers_ends_the_reading_at_once(reading):
    assert reading(lambda n, judge, images: images[100:], models=(QWEN,), usd=0, cut=IDS[:100])[0].missing == {}
    with pytest.raises(ValueError, match="no answer for 101 of 200 images: 101 cut off at the limit"):
        reading(lambda n, judge, images: images[101:], models=(QWEN,), usd=0, cut=IDS[:101])
    with pytest.raises(ValueError, match=r"101 of 200 images: 41 cut off at the limit \(max_tokens\), 60 unreadable"):
        reading(lambda n, judge, images: images[101:], models=(QWEN,), usd=0, cut=IDS[:41], unread=IDS[41:101])


def test_what_stays_missing_after_two_pauses_ends_the_reading(reading):
    got, asked, waits = reading(lambda n, judge, images: images[:100] if n == 1 else [])
    assert len(asked) == 3 and waits == [30, 120]
    assert judge_pass.too_many(got.missing, IDS)


def test_only_the_judge_with_a_gap_is_asked_again(reading):
    got, asked, _ = reading(lambda n, judge, images: images[60:] if n == 1 and judge == HAIKU else images,
                            models=(LUNA, HAIKU))
    assert asked[1:] == [([HAIKU], IDS[:60])] and got.missing == {}


@pytest.mark.parametrize("usd, tries", [(.1, 1), (0, 3)])
def test_a_judge_without_any_answer_is_asked_again_only_if_it_cost_nothing(reading, usd, tries):
    got, asked, waits = reading(lambda *_: [], usd=usd)
    assert len(asked) == tries and len(waits) == tries - 1
    assert judge_pass.too_many(got.missing, IDS)


def test_a_refusal_for_money_is_never_asked_again(reading):
    _, asked, waits = reading(lambda n, judge, images: images[:100], error="provider_error:X:billing_refusal")
    assert len(asked) == 1 and waits == []


def test_a_batch_that_was_refused_for_money_is_not_sent_again(reading):
    """The run ends without votes. What the batch had answered waits for the next run."""
    got, asked, waits = reading(lambda *_: [], usd=0, code=judge_pass.REFUSED_FOR_MONEY)
    assert len(asked) == 1 and waits == [] and judge_pass.too_many(got.missing, IDS)


def test_a_small_set_may_not_go_without_every_answer():
    assert judge_pass.too_many({LUNA: ["a", "b"]}, ["a", "b"])
    assert not judge_pass.too_many({LUNA: ["a"]}, ["a", "b"])
    assert not judge_pass.too_many({LUNA: IDS[:4]}, IDS) and judge_pass.too_many({LUNA: IDS[:5]}, IDS)


def test_a_stop_ends_the_pause(monkeypatch):
    naps = []
    monkeypatch.setattr(judge_pass.time, "sleep", naps.append)
    judge_pass.wait(120, stopped=lambda: len(naps) == 2)
    assert len(naps) == 2


def test_a_drafter_waits_for_the_connection_but_not_for_money(monkeypatch):
    naps, calls = [], []
    monkeypatch.setattr(policy_diff.time, "sleep", naps.append)

    class APIConnectionError(Exception):
        """What the provider's library raises, by name."""

    class Status(Exception):
        def __init__(self, code):
            super().__init__(f"status {code}")
            self.status_code = code

    def draft(errors):
        calls.clear(), naps.clear()

        def chat(messages, **_):
            calls.append(1)
            if len(calls) <= len(errors):
                raise errors[len(calls) - 1]
            return "a rule"
        return policy_diff._call_chat_with_retries(
            chat, [], model_id="m", reasoning_effort="high", retries=policy_diff.DRAFT_RETRIES, backoff_s=2)

    assert draft([APIConnectionError("Connection error."), Status(503), Status(429), TimeoutError()]) == "a rule"
    assert naps == [2, 4, 8, 16]
    for error in (Status(402), Status(400), ValueError("bad reply")):
        with pytest.raises(type(error)):
            draft([error])
        assert len(calls) == 1
