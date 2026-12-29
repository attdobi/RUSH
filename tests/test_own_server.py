"""A chat model on a server of our own as a judge: a server that is away or slow, and what its replies look like."""
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import openai
import pytest
from PIL import Image

from pipeline import runner
from pipeline.experiment import judge_pass
from pipeline.providers import kg_label, retries
from pipeline.providers.ontology import get_ontology
from pipeline.providers.openai_client import only_json
from pipeline.providers.registry import LOCAL_MAX_TOKENS_VAR, build_client, list_models, own_card_on_record
from pipeline.providers.retries import OwnServer
from pipeline.stored_answers import CUT_OFF, UNREADABLE, given_up
from pipeline.tree import answers
from scripts import run_bulk_labeling
from scripts import run_experiment as graph_cli
from tests.test_decisions_learner import _asked, _run
from tests.test_equal_arms import grow  # noqa: F401 - fixture
from tests.test_hidden_rule import AREA, sets  # noqa: F401 - fixture
from tests.test_rule_pool import wide  # noqa: F401 - fixture

POST = httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions")
QWEN, LUNA = "local/qwen4-35b-a3b-low", "openai/gpt-6-luna-low"
A_FIVE = '{"items": [{"image_id": "img001", "label": "5", "conf_score": 0.9, "reasoning": "A flat top."}]}'


def _no_answer(cause=None):
    """What the SDK raises after a time limit. The cause tells a machine that is off from a slow model."""
    try:
        raise openai.APITimeoutError(request=POST) from cause
    except openai.APITimeoutError as exc:
        return exc


OFF = openai.APIConnectionError(request=POST)
UNREACHABLE = _no_answer(httpx.ConnectTimeout("no route"))
SLOW = _no_answer(httpx.ReadTimeout("still thinking"))
BUSY = openai.InternalServerError("loading", response=httpx.Response(503, request=POST), body=None)


@pytest.fixture
def server(monkeypatch):
    """One server, its next replies, the tries it saw and a clock that only moves by hand."""
    seen = SimpleNamespace(tries=0, waits=[], reply=None, clock=0.0)
    monkeypatch.setattr(retries, "time", SimpleNamespace(monotonic=lambda: seen.clock))
    own = OwnServer()

    def send():
        seen.tries += 1
        if isinstance(seen.reply, Exception):
            raise seen.reply
        return seen.reply

    def ask(reply):
        """The tries that one request needed, and its answer or error."""
        before, seen.reply = seen.tries, reply
        try:
            answer = own.call(send, is_retryable=lambda exc: exc is not SLOW and isinstance(
                exc, (openai.APIConnectionError, openai.InternalServerError)), sleep=seen.waits.append)
        except Exception as exc:
            answer = exc
        return seen.tries - before, answer

    seen.ask = ask
    return seen


@pytest.mark.parametrize("gone", [OFF, UNREACHABLE])
def test_a_machine_that_is_off_costs_one_round_of_waiting_and_not_one_for_each_image(server, gone):
    assert server.ask(gone) == (6, gone) and len(server.waits) == 5
    # The next ones fail at once and are not even sent.
    assert server.ask(gone) == server.ask("5") == (0, gone)
    # Then each request asks once whether it is back.
    server.clock += OwnServer.AWAY_S
    assert server.ask(gone) == (1, gone) and server.ask("5") == (0, gone)
    server.clock += OwnServer.AWAY_S
    assert server.ask("5") == (1, "5")
    # From the first answer on a short break is bridged again.
    assert server.ask(gone) == (6, gone)


def test_a_server_that_only_reports_errors_is_asked_once_for_each_image(server):
    assert server.ask(BUSY) == (6, BUSY)
    assert server.ask(BUSY) == (1, BUSY) and server.ask("5") == (1, "5")
    assert server.ask(BUSY) == (6, BUSY)


def test_a_slow_model_is_not_taken_for_a_server_that_is_away(server):
    assert server.ask(SLOW) == (1, SLOW) and server.ask("5") == (1, "5")
    server.ask(OFF)
    server.clock += OwnServer.AWAY_S
    # It took the request, so it is there.
    assert server.ask(SLOW) == (1, SLOW) and server.ask(BUSY) == (6, BUSY)


@pytest.mark.parametrize("reply", [
    A_FIVE, f"```json\n{A_FIVE}\n```", f"Here is my answer:\n{A_FIVE}\nDone.",
    "<think>\nIs {this} a 5 or a 6?\n</think>\n\n" + A_FIVE])
def test_a_local_model_may_write_around_its_json(tmp_path, monkeypatch, reply):
    sent = []

    def create(**call):
        sent.append(call)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=700, completion_tokens=90, prompt_tokens_details=None))

    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    monkeypatch.setenv("RUSH_LOCAL_BASE_URL", "http://127.0.0.1:1/v1")
    client = build_client(QWEN, client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    vote = client.label(_asked(tmp_path, QWEN, 1)[0])
    assert (vote.label, vote.confidence, vote.justification, vote.error) == ("5", .9, "A flat top.", None)
    (call,) = sent
    assert (call["model"], call["reasoning_effort"], call["max_tokens"]) == ("qwen/qwen4-35b-a3b", "low", 2048)
    # LM Studio refuses the way in which OpenAI is asked for JSON, and has no use for the key to its cache.
    assert call["response_format"] == {"type": "text"} and "extra_body" not in call


@pytest.fixture
def thinker(tmp_path, monkeypatch):
    """``thinker(model)`` has a chat model read seven digits. Its second answer reaches the limit and is cut off."""
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("RUSH_LOCAL_BASE_URL", "http://127.0.0.1:1/v1")

    def go(model, **more):
        limits = []

        def create(**call):
            # LM Studio lists only the older name for the limit, and OpenAI's reasoning models take only the newer one.
            (name,) = call.keys() & {"max_tokens", "max_completion_tokens"}
            assert name == ("max_tokens" if model == QWEN else "max_completion_tokens")
            limits.append(call[name])
            cut = len(limits) == 2
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="" if cut else A_FIVE),
                                         finish_reason="length" if cut else "stop")],
                usage=SimpleNamespace(prompt_tokens=700, completion_tokens=500, prompt_tokens_details=None,
                                      completion_tokens_details=SimpleNamespace(reasoning_tokens=100 * len(limits))))

        service = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        file, votes = _run(tmp_path, [model], batch_size=1, dry_run=False,
                           client_factory=lambda _: build_client(model, client=service), **more)
        return file, votes, limits

    return go


def test_an_answer_that_was_cut_off_is_not_asked_again_on_our_own_card(thinker):
    file, votes, limits = thinker(QWEN)
    assert len(limits) == 7 and len(votes) == 6
    ((cut, why),) = given_up(file.parent).items()
    assert cut[0] == QWEN and cut[1] not in {v["image_id"] for v in votes} and why == CUT_OFF
    # Every vote says how long the model had thought.
    assert [v["reasoning_tokens"] for v in votes] == [100, 300, 400, 500, 600, 700]
    (row,) = [json.loads(line) for line in (file.parent / "errors.jsonl").read_text().splitlines()]
    assert (row["reason"], row["record"]["batch_parse_failure"], row["attempts"]) == ("parse_failed", "max_tokens", 1)
    # A hosted model gets its second try, as ever. Its limit is no choice between time and answers.
    file, votes, limits = thinker(LUNA)
    assert len(limits) == 8 and len(votes) == 7 and given_up(file.parent) == {}


def test_a_run_keeps_the_words_of_our_own_model_when_no_answer_is_found_in_them(tmp_path, monkeypatch):
    """Otherwise nobody can check afterwards whether it had said the right digit."""
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("RUSH_LOCAL_BASE_URL", "http://127.0.0.1:1/v1")
    words, other = "The target shows a curved top hook, so it is a 5.", A_FIVE.replace('"5"', '"five"')

    def said(model, reply):
        replies = iter([A_FIVE])

        def create(**_):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=next(replies, reply)), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=700, completion_tokens=90, prompt_tokens_details=None))

        service = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        file, votes = _run(tmp_path, [model], batch_size=1, dry_run=False,
                           client_factory=lambda _: build_client(model, client=service))
        rows = [json.loads(line) for line in (file.parent / "errors.jsonl").read_text().splitlines()]
        assert len(votes) == 1 and len(rows) == 6 and {row["attempts"] for row in rows} == {2}
        # After the one retry nobody asks our own model again, not even in a later run that takes these answers over.
        lost = {(QWEN, row["image_id"]): UNREADABLE for row in rows}
        assert given_up(file.parent) == (lost if model == QWEN else {})
        if model == QWEN:
            again, _ = _run(tmp_path, [model], batch_size=1, dry_run=False, stored_answers=[file],
                            client_factory=lambda _: pytest.fail("It asked again"))
            assert given_up(again.parent) == lost
        return rows[0]["reason"], (rows[0].get("record") or {}).get("reply")

    assert said(QWEN, words) == ("parse_failed", words) and said(QWEN, other) == ("invalid_batch_label", other)
    # The words of a paid service are never kept.
    assert said(LUNA, words) == ("parse_failed", None)


CUE = '"conf_score": 0.9, "reasoning": "A flat top."'


@pytest.fixture
def judge(tmp_path, monkeypatch):
    """``judge(model, reply)`` has it read one digit. ``area`` and ``version`` ask it for something else."""
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    monkeypatch.setenv("RUSH_LOCAL_BASE_URL", "http://127.0.0.1:1/v1")

    def ask(model, reply, images=1, area="MNIST_Digits", version=kg_label.BRIEF):
        answer = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=700, completion_tokens=90, prompt_tokens_details=None))
        service = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: answer)))
        if area == "Tree_Question":
            requests = [replace(r, area=area, policy_markdown="Is the top of the digit closed?")
                        for r in _asked(tmp_path, model, images)]
        else:
            requests = _asked(tmp_path, model, images, get_ontology(area))
        requests = [replace(r, prompt_version=version) for r in requests]
        return build_client(model, client=service).batch_label(requests)

    return ask


@pytest.mark.parametrize("reply", [
    f'[{{"image_id": "img001", "label": "5", {CUE}}}]', f'```json\n[{{"image_id": "img001", "label": "5", {CUE}}}]\n```',
    f'{{"image_id": "img001", "label": "5", {CUE}}}', f'{{"label": "5", {CUE}}}',
    f'{{"items": [{{"image_id": "IMAGE 1", "label": "5", {CUE}}}]}}', f'{{"items": {{"label": 5, {CUE}}}}}',
    A_FIVE.replace("0.9", '"0.9"'),
    # One field has another name.
    f'{{"predicted_label": "5", {CUE}}}', A_FIVE.replace("label", "predicted_label"),
    A_FIVE.replace("conf_score", "confidence_score"), A_FIVE.replace("reasoning", "reason"),
    # The JSON itself is damaged: a brace is missing or one too many, a comma, the quotes.
    A_FIVE[:-2], A_FIVE[:-3], A_FIVE + "}", A_FIVE.replace('."}', '.",}'), A_FIVE.replace(', "conf_score"', ' "conf_score"'),
    A_FIVE.replace('"', "'"), A_FIVE.replace('"label"', "label"), "```json\n" + A_FIVE[:-3] + "\n```"])
def test_an_answer_about_one_image_counts_when_only_its_form_is_wrong(judge, reply):
    """Qwen 4 without thinking wrote one of five replies about a digit like this."""
    (vote,) = judge(QWEN, reply)
    assert (vote.label, vote.confidence, vote.justification, vote.error) == ("5", .9, "A flat top.", None)
    assert vote.raw_provider_payload["put_in_order"] and vote.raw_provider_payload["own_reply"] == reply
    # Nobody has to guess here what a hosted model means: its provider can hold it to the form.
    assert judge(LUNA, reply)[0].error


@pytest.mark.parametrize("model", [m.model_id for m in list_models() if m.provider == "local"])
@pytest.mark.parametrize("area, label", [
    ("MNIST_Digits", "5"), ("Generative_AI", "not_gen_ai"), ("Flagged_Digits", "no_flag"), ("Tree_Question", "yes")])
def test_every_chat_model_on_our_own_cards_is_read_this_way_with_every_question(judge, model, area, label):
    (vote,) = judge(model, f'[{{"label": "{label}", {CUE}}}]', area=area)
    assert (vote.label, vote.confidence, vote.error) == (label, .9, None)


def test_the_older_way_to_ask_a_tree_question_takes_the_bare_word_too(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSH_LOCAL_BASE_URL", "http://127.0.0.1:1/v1")
    path = tmp_path / "digit.png"
    Image.new("L", (28, 28), color=120).save(path)
    image, question = answers.ImageRef("one", path), answers.Question("q1", "Is the top of the digit closed?")

    def ask(model, reply, *questions):
        answer = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply), finish_reason="stop")],
                                 usage=SimpleNamespace(prompt_tokens=700, completion_tokens=2, prompt_tokens_details=None))
        service = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: answer)))
        call = answers.RegistryRouter(model, client=service).ask(image, questions)
        return list(call.answers.values()), call.error

    assert ask(QWEN, "Yes.", question) == (["yes"], None) and ask(QWEN, "Maybe.", question) == (["unknown"], "parse_failed")
    # With two questions nobody knows which one it answers, and a hosted model is read as before.
    assert ask(QWEN, "Yes.", question, answers.Question("q2", "Is there a tail?"))[1] == "parse_failed"
    assert ask(LUNA, "Yes.", question) == (["unknown"], "parse_failed")


@pytest.mark.parametrize("reply, as_asked", [
    (A_FIVE, True), (f"```json\n{A_FIVE}\n```", True), (f"<think>A 6? No.</think>\n{A_FIVE}", True),
    (f"Here it is:\n{A_FIVE}", False), (f"{A_FIVE}\nIt could be a 6.", False), (A_FIVE.replace("{", '{"label": "5", ', 1), False)])
def test_the_words_are_kept_when_there_is_more_than_the_answer(judge, reply, as_asked):
    (vote,) = judge(QWEN, reply)
    assert (vote.label, vote.error) == ("5", None) and vote.raw_provider_payload["put_in_order"] is not as_asked


@pytest.mark.parametrize("reply", [
    "5", "It is a 5.", "[]", '{"items": []}', '{"items": [5]}', f'{{"digit": "5", {CUE}}}',
    f'{{"first_label": "5", "second_label": "6", {CUE}}}', f'{{"other_labels": ["5", "6"], {CUE}}}',
    f'[{{"label": "5", {CUE}}}, {{"label": "6", {CUE}}}]', f'{{"items": [{{"label": "5", {CUE}}}, {{"label": "6", {CUE}}}]}}',
    f'{{"label": "5", "label": "6", {CUE}}}', '{"label": "5", "reasoning": "A flat top."}',
    # It says two things: beside the list and in it, or in one field.
    A_FIVE.replace("{", '{"label": "6", ', 1), A_FIVE.replace("{", '{"conf_score": 0.2, ', 1),
    *(A_FIVE.replace('"5"', both) for both in ("5 or 6", "5/6", '"5" or "6"', '"5", "6"', '"5"/"6"', '"5 or 6"', '["5", "6"]')),
    A_FIVE.replace("0.9", '"high"'), A_FIVE.replace("0.9", '"90"'), A_FIVE.replace("0.9", '"nan"'),
    f'{{"label": "five", {CUE}}}', f'{{"label": null, {CUE}}}',
    f'[{{"label": "5", {CUE}}}, {{"label": "6", {CUE}}}', '{"label": "5", "conf_score": 0.9', "The label: 5, I would say."])
def test_an_answer_that_is_unclear_or_lacks_a_part_stays_none(judge, reply):
    assert judge(QWEN, reply)[0].error in ("parse_failed", "invalid_batch_label")


@pytest.mark.parametrize("reply, answer", [
    ("yes", "yes"), ("No.", "no"), ('"yes"', "yes"), ("**No**\n", "no"), ('{"label": "yes"}', "yes"),
    ('[{"image_id": "img001", "label": "No"}]', "no"), ("yes or no", None), ("maybe", None), ("", None)])
def test_a_question_of_a_tree_may_be_answered_with_the_bare_word(judge, reply, answer):
    (vote,) = judge(QWEN, reply, area="Tree_Question", version=kg_label.LABEL_ONLY)
    assert (vote.label if vote.error is None else None) == answer
    # A word alone says nothing about how sure the model is. Where that is asked for, it is no answer.
    if not reply.startswith(("{", "[")):
        assert judge(QWEN, reply, area="Tree_Question")[0].error == "parse_failed"


def test_two_images_in_one_request_need_the_exact_form(judge):
    both = json.loads(A_FIVE)["items"] + [{**json.loads(A_FIVE)["items"][0], "image_id": "img002"}]
    assert [v.error for v in judge(QWEN, json.dumps({"items": both}), images=2)] == [None, None]
    assert [v.error for v in judge(QWEN, json.dumps(both), images=2)] == ["parse_failed"] * 2


def test_a_run_keeps_the_words_of_an_answer_that_it_had_to_put_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("RUSH_LOCAL_BASE_URL", "http://127.0.0.1:1/v1")
    bare = f'[{{"image_id": "img001", "label": "5", {CUE}}}]'
    replies = iter([A_FIVE])

    def create(**_):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=next(replies, bare)), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=700, completion_tokens=90, prompt_tokens_details=None))

    service = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    file, votes = _run(tmp_path, [QWEN], batch_size=1, dry_run=False,
                       client_factory=lambda _: build_client(QWEN, client=service))
    outputs = [json.loads(line)["output"] for line in (file.parent / "llm_outputs.jsonl").read_text().splitlines()]
    assert len(votes) == 7 and [o.get("reply") for o in outputs] == [None] + [bare] * 6
    # Each image was asked once.
    assert {v["label"] for v in votes} == {"5"} and not (file.parent / "errors.jsonl").exists()


def test_a_later_run_takes_over_what_was_cut_off_and_asks_nothing(thinker, monkeypatch):
    first, votes, _ = thinker(QWEN)
    again, taken, limits = thinker(QWEN, stored_answers=[first])
    assert limits == [] and given_up(again.parent) == given_up(first.parent) != {}
    assert [(v["image_id"], v["label"], v["reasoning_tokens"]) for v in taken] == [
        (v["image_id"], v["label"], v["reasoning_tokens"]) for v in votes]
    manifest = json.loads((again.parent / "run_manifest.json").read_text())
    assert manifest["totals"] == {"expected_calls": 7, "completed_calls": 6, "errored_calls": 1}
    # With a longer limit it could have answered, so these answers no longer stand beside new ones.
    monkeypatch.setenv(LOCAL_MAX_TOKENS_VAR, "4096")
    with pytest.raises(ValueError, match="given with another max_tokens"):
        thinker(QWEN, stored_answers=[first])


def test_the_longest_answer_on_our_own_card_is_a_setting(thinker, monkeypatch):
    def noted(file):
        return json.loads((file.parent / "run_manifest.json").read_text()).get("max_tokens")

    file, _, limits = thinker(QWEN)
    assert set(limits) == {2048} and noted(file) is None and own_card_on_record([QWEN]) == {}
    monkeypatch.setenv(LOCAL_MAX_TOKENS_VAR, "1500")
    file, _, limits = thinker(QWEN)
    assert set(limits) == {1500} and noted(file) == 1500 and own_card_on_record([LUNA, QWEN]) == {"max_tokens": 1500}
    # It says nothing about a hosted model.
    file, _, limits = thinker(LUNA)
    assert set(limits) == {2000} and noted(file) is None and own_card_on_record([LUNA]) == {}
    monkeypatch.setenv(LOCAL_MAX_TOKENS_VAR, "a lot")
    assert set(thinker(QWEN)[2]) == {2048}


def test_the_record_of_a_run_says_how_long_the_answers_of_each_model_may_be(tmp_path, monkeypatch):
    monkeypatch.setenv(LOCAL_MAX_TOKENS_VAR, "1500")
    assert run_bulk_labeling.main(["--models", f"{QWEN},{LUNA}", "--split", "dev_golden", "--limit", "2",
                                   "--runs-root", str(tmp_path)]) == 0
    manifest = json.loads(next(tmp_path.glob("*/run_manifest.json")).read_text())
    assert manifest["max_tokens"] == 1500 and {
        m["model_id"]: m["params"]["max_completion_tokens"] for m in manifest["models"]} == {QWEN: 1500, LUNA: 2000}


def test_only_the_last_object_counts():
    assert only_json("") == only_json("I can't tell.") == ""
    assert only_json('<think>{"a": 1}</think>{"b": {"c": 2}}') == '{"b": {"c": 2}}'


def test_a_chat_model_on_our_own_card_grows_a_graph(wide):  # noqa: F811
    state, steps, told = wide["go"]("Half one", "Nothing", "Half two", options=[
        "--models", QWEN, "--batch-size", "1", "--k-max", "2"])
    assert state["judge_models"] == [QWEN] and wide["sizes"] == {1} and len(told) == 3
    assert [c["status"] for c in steps] == ["accepted", "accepted"]
    # Every image comes in a request of its own, so every changed answer is evidence of its own.
    for step in steps:
        flips = step["gate"]["flips"]
        assert flips.get("requests", len(flips["good_ids"])) == len(flips["good_ids"])
    assert len(judge_pass.requests_of(state["splits"]["test_ids"], 1)) == len(state["splits"]["test_ids"])


@pytest.mark.parametrize("options, needs", [
    (["--batch-size", "10"], f"--batch-size 1: {QWEN}"),
    (["--batch-size", "1", "--judge-prompt", kg_label.VERSION], "a local one needs kg-brief-v1"),
    (["--batch-size", "10", "--batch-size-for", f"{QWEN}=1", "--gate-reask", "1", "--gate-reask-original-groups"],
     "hosted judges at 10 images per request")])
def test_growth_says_what_a_model_on_our_own_card_needs(grow, tmp_path, capsys, options, needs):  # noqa: F811
    code = graph_cli.main(["--area", AREA, *grow["files"], "--policy-version", "v0.0", "--k-max", "1",
                           "--models", QWEN, *options])
    assert code == 2 and needs in capsys.readouterr().err
    assert not (tmp_path / "data/experiments").exists()
