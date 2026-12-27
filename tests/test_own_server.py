"""A chat model on a server of our own as a judge: a server that is away or slow, and what its replies look like."""
from types import SimpleNamespace

import httpx
import openai
import pytest

from pipeline.experiment import judge_pass
from pipeline.providers import kg_label, retries
from pipeline.providers.openai_client import only_json
from pipeline.providers.registry import build_client
from pipeline.providers.retries import OwnServer
from scripts import run_experiment as graph_cli
from tests.test_decisions_learner import _asked
from tests.test_equal_arms import grow  # noqa: F401 - fixture
from tests.test_hidden_rule import AREA, sets  # noqa: F401 - fixture
from tests.test_rule_pool import wide  # noqa: F401 - fixture

POST = httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions")
QWEN = "local/qwen4-35b-a3b-low"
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
    assert (call["model"], call["reasoning_effort"], call["max_completion_tokens"]) == ("qwen/qwen4-35b-a3b", "low", 6000)
    # LM Studio refuses the way in which OpenAI is asked for JSON, and has no use for the key to its cache.
    assert call["response_format"] == {"type": "text"} and "extra_body" not in call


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
