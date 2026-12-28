"""A Decisions model as the judge that a graph grows with: its requests, its answers, the runner, growth. No paid calls."""
import http.server
import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import httpx
import jsonschema
import pytest
from openai import APIConnectionError

from pipeline import runner
from pipeline.experiment import build_drafter_messages, judge_pass, rule_writer
from pipeline.manifest import SampleRecord, load_policy_markdown
from pipeline.providers import auth, decisions, kg_label
from pipeline.providers.decisions import DecisionsClient, DecisionsHTTPError
from pipeline.providers.decisions_labeler import AFTER_EXAMPLES, BEFORE_EXAMPLES, DecisionsLabeler
from pipeline.providers.kg_label import BRIEF, LABEL_ONLY
from pipeline.providers.ontology import GENAI_ONTOLOGY, MNIST_ONTOLOGY
from pipeline.providers.pricing import compute_call_cost
from pipeline.providers.registry import build_client
from pipeline.tree.answers import ImageGroup, ImageRef, Question, RegistryRouter
from scripts import run_experiment as graph_cli
from tests.test_equal_arms import grow  # noqa: F401 - fixture
from tests.test_example_pictures import START, _grown
from tests.test_hidden_rule import AREA, sets  # noqa: F401 - fixture
from tests.test_provider_image_batches import HAIKU, _requests, _sent
from tests.test_rule_pool import wide  # noqa: F401 - fixture
from tests.test_rule_writer import SEEDS

LUNA, GOOGLE, LOCAL = "decisions/gpt-6-luna", "decisions/gemini-decision-2", "decisions/local/jev-2b"
DIGITS = MNIST_ONTOLOGY.area


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """These models write no reason, so nothing here may count its tokens."""
    monkeypatch.setattr(kg_label, "encoding", lambda: pytest.fail("the tokenizer was asked for"))
    monkeypatch.setenv(auth.GEMINI_API_KEY_VAR, "a-made-up-key")


def _asked(tmp_path, model, count, area=MNIST_ONTOLOGY, **more):
    policy = load_policy_markdown(SEEDS / area.area / "v0.0")
    return [replace(r, **{"prompt_version": BRIEF, "policy_markdown": policy, **more})
            for r in _requests(tmp_path, model, count, area)]


def _digit(name, label, sure=.9, options=MNIST_ONTOLOGY.l1_classes):
    rest = (1 - sure) / (len(options) - 1)
    return {"type": "choice", "name": name, "choice": label,
            "probabilities": {option: sure if option == label else rest for option in options}}


def _labeler(model, reply):
    """The real client on top of a stand-in for the service, and what was sent to it."""
    sent = []

    def post(path, body=None, json=None, **_):
        sent.append(body or json)
        answer = reply(sent[-1])
        if isinstance(answer, Exception):
            raise answer
        return answer if body is not None else SimpleNamespace(status_code=200, json=lambda: answer)

    client = build_client(model, client=SimpleNamespace(post=post))
    assert isinstance(client, DecisionsLabeler)
    client.api._sleep = lambda _: None
    return client, sent


def _parts(content):
    """The parts of a request in order: the words, or the word picture."""
    return [part.get("text") or "picture" for part in content]


# ---- requests -----------------------------------------------------------------------------------

def test_openai_reads_many_images_behind_one_part_that_all_requests_share(tmp_path):
    *requests, eight, nine = _asked(tmp_path, LUNA, 5)
    policy = load_policy_markdown(_grown(tmp_path / "p", [("8", "a.png"), ("9", "b.png")]))
    requests = [replace(r, policy_markdown=policy, examples=(("8", eight.image_path), ("9", nine.image_path)))
                for r in requests]
    usage = {"input_tokens": 3_001, "input_tokens_details": {"cached_tokens": 2_000, "cache_write_tokens": 500}}
    client, sent = _labeler(LUNA, lambda _: {"usage": usage, "answers": [
        _digit(f"img{n:03d}", label, .8) for n, label in ((3, "2"), (1, "0"), (2, "1"))]})
    answers = client.batch_label(requests)
    (payload,) = sent
    question, rules = kg_label.around_photos(kg_label.brief_prompt(policy, area=DIGITS)[1], DIGITS)
    (message,) = payload["input"]
    assert _parts(message["content"]) == [
        f"{decisions.INPUT_TEXT}\n\n{rules}\n\n{BEFORE_EXAMPLES}\n\nEXAMPLE, correct label 8:", "picture",
        "EXAMPLE, correct label 9:", "picture", AFTER_EXAMPLES]
    # Each question has its own image and the same words. The rules stand once, in front.
    assert [q["name"] for q in payload["questions"]] == ["img001", "img002", "img003"]
    for asked, request in zip(payload["questions"], requests):
        picture, words = asked["instructions"]
        assert picture["image_url"].endswith(_sent(request).to_base64()) and words["text"] == question
        assert [c["value"] for c in asked["choices"]] == list(MNIST_ONTOLOGY.l1_classes)
    # What stays the same is kept by the service, and nothing behind it.
    marked = [n for n, part in enumerate(message["content"]) if "prompt_cache_breakpoint" in part]
    assert marked == [4] and payload["prompt_cache_options"] == {"mode": "explicit"}
    assert payload["prompt_cache_key"].startswith("rush:") and len(payload["prompt_cache_key"]) <= 64
    # Names of images can hold the answer. They stay here.
    assert not any(said in json.dumps(payload) for said in ("private-source", "sample-", str(tmp_path)))
    # The answers are joined by name, not by place.
    assert [(r.image_id, r.label, r.confidence) for r in answers] == [
        (request.image_id, label, .8) for request, label in zip(requests, "012")]
    assert all(r.justification == "" and r.error is None and sum(r.probabilities.values()) == pytest.approx(1)
               for r in answers)
    # What the request cost is shared among its images, and nothing gets lost.
    assert [sum(getattr(r, name) for r in answers) for name in (
        "input_tokens", "cached_input_tokens", "cache_creation_input_tokens")] == [3_001, 2_000, 500]
    assert sum(r.cost_usd for r in answers) == pytest.approx((501 + 2_000 * .1 + 500 * 1.25) * .10 / 1e6)
    assert {r.request_input_tokens for r in answers} == {3_001}


@pytest.mark.parametrize("model", [LUNA, GOOGLE, LOCAL])
def test_an_image_that_is_read_alone_stands_between_the_examples_and_the_question(tmp_path, model):
    *requests, fake, real = _asked(tmp_path, model, 4, GENAI_ONTOLOGY, pictures_first=True)
    requests = [replace(r, examples=(("gen_ai", fake.image_path), ("not_gen_ai", real.image_path))) for r in requests]

    def reply(payload):
        if model == GOOGLE:
            return {"answers": {"is_ai_generated": {"type": "noul", "noul": .3}}, "usage": {"total_input_tokens": 700}}
        return {"answers": [{"type": "predicate", "name": "is_ai_generated", "probability": .3}],
                "usage": {"input_tokens": 700}}

    client, sent = _labeler(model, reply)
    answers = client.batch_label(requests)
    assert len(sent) == 2       # One request for each image, whatever the runner hands over.
    content = sent[0]["input"] if model == GOOGLE else sent[0]["input"][0]["content"]
    # The examples speak the language of the question.
    assert _parts(content) == [
        f"{decisions.INPUT_TEXT}\n\n{BEFORE_EXAMPLES}\n\nEXAMPLE, the correct answer is yes:", "picture",
        "EXAMPLE, the correct answer is no:", "picture", AFTER_EXAMPLES, "picture"]
    (asked,) = sent[0]["questions"].values() if model == GOOGLE else sent[0]["questions"]
    assert asked["instructions"] == kg_label.GENAI_QUESTION
    # Only OpenAI's service takes a mark, and it stands before the image.
    marked = [n for n, part in enumerate(content) if "prompt_cache_breakpoint" in part]
    assert (marked, "prompt_cache_key" in sent[0]) == (([4], True) if model == LUNA else ([], False))
    for answer in answers:
        assert (answer.label, answer.confidence) == ("not_gen_ai", .7)
        assert answer.probabilities == {"gen_ai": .3, "not_gen_ai": .7}
        assert answer.cost_usd == (0 if model == LOCAL else pytest.approx(700 * .10 / 1e6))


@pytest.mark.parametrize("model", [LUNA, GOOGLE, LOCAL])
def test_a_tree_asks_its_own_question_behind_labeled_pictures(tmp_path, model):
    image, four, nine = (request.image_path for request in _asked(tmp_path, model, 3))
    name, text = "answer", "Is the top open?"

    def reply(payload):
        if model == GOOGLE:
            return {"answers": {name: {"type": "noul", "noul": .3}}, "usage": {"total_input_tokens": 700}}
        return {"answers": [{"type": "predicate", "name": name, "probability": .3}], "usage": {"input_tokens": 700}}

    router = RegistryRouter(model, client=object())
    router._label_client, sent = _labeler(model, reply)
    call = router.ask_group(ImageGroup((ImageRef("a", image, "sha", (280, 280)),), pictures_first=True,
                                       pictures=(("4", four), ("9", nine))), Question("q1", text))
    (payload,), (member,) = sent, call.members
    content = payload["input"] if model == GOOGLE else payload["input"][0]["content"]
    # The pictures are labeled digits. What they are is no answer to the question.
    assert _parts(content) == [
        f"{decisions.INPUT_TEXT}\n\n{BEFORE_EXAMPLES}\n\nEXAMPLE, an image of label 4:", "picture",
        "EXAMPLE, an image of label 9:", "picture", AFTER_EXAMPLES, "picture"]
    (asked,) = payload["questions"].values() if model == GOOGLE else payload["questions"]
    assert asked["instructions"] == f"{text}\n\nIf this does not apply to the image, the answer is no."
    assert (member.answers, member.probabilities, member.error) == ({"q1": "no"}, {"q1": .3}, None)
    # Only a question that comes with labeled pictures goes this way.
    assert "unsupported router provider" in router.ask(ImageRef("a", image, "sha"), [Question("q1", text)]).error


@pytest.mark.parametrize("model", [LUNA, GOOGLE, LOCAL])
def test_without_a_rule_it_is_the_request_of_the_simple_question(tmp_path, model):
    (request,) = _asked(tmp_path, model, 1, pictures_first=True)
    client, sent = _labeler(model, lambda _: {"answers": {} if model == GOOGLE else []})
    assert client.label(request).error == "parse_failed"
    image = _sent(request)
    question = decisions.zero_shot_question(MNIST_ONTOLOGY.l1_classes, None)
    assert sent == [DecisionsClient(model, client=object()).build_payload(image.bytes_, image.mime_type, question)]
    # A question per image has nothing to share yet, so there is nothing to keep.
    if model == LUNA:
        client.batch_label(_asked(tmp_path, model, 2))
        (message,) = sent[-1]["input"]
        assert _parts(message["content"]) == [decisions.INPUT_TEXT] and "prompt_cache_key" not in sent[-1]


def test_a_request_has_a_place_for_everything_or_is_refused(tmp_path):
    question = decisions.zero_shot_question(MNIST_ONTOLOGY.l1_classes, None)
    with pytest.raises(ValueError, match="no image inside a question"):
        DecisionsClient(GOOGLE, client=object()).build_request(["Look."], [question], own=[(b"x", "image/png")])
    for many in (0, 401):
        with pytest.raises(ValueError, match="1 to 400 questions"):
            DecisionsClient(LUNA, client=object()).build_request(["Look."], [question] * many)
    client, sent = _labeler(LUNA, lambda _: {})
    with pytest.raises(ValueError, match="brief judge prompts"):
        client.batch_label(_asked(tmp_path, LUNA, 1, prompt_version="v0.1.0"))
    assert sent == [] and client.batch_label([]) == []


# ---- answers ------------------------------------------------------------------------------------

def test_one_image_without_an_answer_leaves_the_others_alone(tmp_path):
    client, _ = _labeler(LUNA, lambda _: {"usage": {"input_tokens": 90}, "answers": [
        _digit("img001", "7"), {"type": "refusal", "name": "img002"}, _digit("img003", "4", .55)]})
    seven, refused, four, missing = client.batch_label(_asked(tmp_path, LUNA, 4))
    assert (seven.label, four.label, four.confidence) == ("7", "4", .55)
    for answer, why in ((refused, "refusal"), (missing, "missing_answer")):
        assert answer.error == "parse_failed" and answer.label != "7" and answer.probabilities is None
        assert answer.raw_provider_payload["batch_parse_failure"] == why
        assert answer.cost_usd == pytest.approx(90 * .10 / 1e6 / 4)     # It is paid for all the same.


def test_a_block_by_a_safety_filter_and_a_refusal_for_money_keep_their_names(tmp_path):
    error = {"error": {"code": "prohibited_content", "message": "blocked"}}
    client, sent = _labeler(GOOGLE, lambda _: DecisionsHTTPError(400, error, "blocked", None))
    (answer,) = client.batch_label(_asked(tmp_path, GOOGLE, 1))
    assert (answer.error, answer.raw_provider_payload["block_reason"]) == ("parse_failed", "PROHIBITED_CONTENT")
    assert len(sent) == 1
    client, _ = _labeler(LUNA, lambda _: RuntimeError("no such model"))
    both = client.batch_label(_asked(tmp_path, LUNA, 2))
    assert {r.error.split(":")[0] for r in both} == {"provider_error"} and {r.cost_usd for r in both} == {None}


def test_a_model_of_our_own_is_free_and_known_by_its_prefix():
    assert decisions.spec_of(LOCAL)["model"] == "jev-2b" and not decisions.takes_several_images(LOCAL)
    assert decisions.takes_several_images(LUNA) and not decisions.takes_several_images(GOOGLE)
    assert [decisions.is_decision_model(m) for m in (LUNA, LOCAL, decisions.LOCAL_PREFIX, "decisions/other", HAIKU)
            ] == [True, True, False, False, False]
    assert not decisions.gives_reasons([LUNA, f" {LOCAL}"]) and decisions.gives_reasons([LUNA, HAIKU])
    with pytest.raises(KeyError, match="unknown Decisions API"):
        build_client("decisions/other")
    # A server that counts no tokens makes an answer free, not of unknown price.
    client = DecisionsClient(LOCAL, client=object())
    assert client.cost_for(None, None, None) == 0 and DecisionsClient(LUNA).cost_for(None, None, None) is None
    assert compute_call_cost(LOCAL, 10**6, 0) == 0 and compute_call_cost(LUNA, 10**6, 500) == pytest.approx(.10)


def test_each_open_model_can_have_a_server_of_its_own(monkeypatch):
    monkeypatch.delenv(decisions.LOCAL_URL_VAR, raising=False)
    assert decisions.local_url("jev-2b") == decisions.DEFAULT_LOCAL_URL
    monkeypatch.setenv(decisions.LOCAL_URL_VAR, "http://10.0.0.5:8000/v1?a=b")
    assert decisions.local_url("jev-2b") == decisions.local_url("valen-9b") == "http://10.0.0.5:8000/v1?a=b"
    monkeypatch.setenv(decisions.LOCAL_URL_VAR, "jev-2b=http://127.0.0.1:8001/v1, valen-9b=http://127.0.0.1:8002/v1")
    assert decisions.local_url("valen-9b") == "http://127.0.0.1:8002/v1"
    with pytest.raises(KeyError, match="names no address for 'other'"):
        build_client("decisions/local/other")


def test_a_server_of_our_own_is_asked_again_and_never_sees_a_paid_key(tmp_path, monkeypatch):
    seen = []

    class Server(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["Authorization"], body["model"]))
            data = json.dumps({"answers": [_digit("digit", "5")]}).encode()
            self.send_response(503 if len(seen) == 1 else 200)      # The model is still loading.
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv(decisions.LOCAL_URL_VAR, f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv(auth.OPENAI_API_KEY_VAR, "a-paid-key")
    monkeypatch.delenv(auth.LOCAL_API_KEY_VAR, raising=False)
    client = build_client(LOCAL)
    client.api._sleep = lambda _: None
    try:
        answer = client.label(_asked(tmp_path, LOCAL, 1, pictures_first=True)[0])
    finally:
        server.shutdown()
    assert (answer.label, answer.cost_usd, answer.attempts) == ("5", 0, 2)
    assert seen == [("/v1/decisions", f"Bearer {auth.LOCAL_API_KEY_PLACEHOLDER}", "jev-2b")] * 2


def test_a_run_does_not_wait_for_a_server_that_stays_away_at_every_image(tmp_path):
    waits, sent = [], []

    def post(*_, **__):
        sent.append(1)
        raise APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1:1/v1/decisions"))

    client = build_client(LOCAL, client=SimpleNamespace(post=post))
    client.api._sleep = waits.append
    answers = [client.label(request) for request in _asked(tmp_path, LOCAL, 3, pictures_first=True)]
    assert {answer.error for answer in answers} == {"provider_error:APIConnectionError"}
    # One round of attempts for all three (tests/test_own_server.py has the rest).
    assert [answer.attempts for answer in answers] == [6, 1, 1] and len(sent) == 6 and len(waits) == 5


# ---- the runner ---------------------------------------------------------------------------------

def _run(tmp_path, models, **more):
    """A rehearsal of the runner, and the votes it wrote."""
    samples = [SampleRecord(r.image_id, str(r.image_path), "dev_golden", "a", "1", "test", f"{i:064x}", "test")
               for i, r in enumerate(_requests(tmp_path, LUNA, 7, MNIST_ONTOLOGY))]
    result = runner.run_labeling(**{
        **dict(models=models, samples=samples, runs_root=tmp_path / "runs", area=DIGITS, policy_graph_dir=START,
               policy_graph_version=f"{DIGITS}.v0.0", batch_size=3, prompt_version=BRIEF, dry_run=True), **more})
    votes = result.paths.root / "label_votes.jsonl"
    return votes, [json.loads(line) for line in votes.read_text().splitlines()]


def test_the_runner_keeps_every_probability_and_wants_no_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    together = []
    real = runner.DeterministicFakeClient.batch_label
    monkeypatch.setattr(runner.DeterministicFakeClient, "batch_label",
                        lambda self, asked: together.append((self.model_id, len(asked))) or real(self, asked))
    file, votes = _run(tmp_path, [LUNA, GOOGLE, LOCAL])
    assert len(votes) == 21 and {v["justification"] for v in votes} == {""}
    for vote in votes:
        assert vote["probabilities"].keys() == set(MNIST_ONTOLOGY.l1_classes)
        assert vote["confidence"] == vote["probabilities"][vote["label"]] == max(vote["probabilities"].values())
    outputs = [json.loads(line)["output"] for line in (file.parent / "llm_outputs.jsonl").read_text().splitlines()]
    assert [o["probabilities"] for o in outputs] == [v["probabilities"] for v in votes]
    for name, rows in (("label-vote", votes), ("llm-output", outputs)):
        schema = json.loads((SEEDS.parent / f"schemas/{name}.schema.json").read_text())
        for row in rows:
            jsonschema.validate(row, schema)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**rows[0], "probabilities": {"4": 1.2}}, schema)
    # Only OpenAI's service takes several images. The others get one at a time, whatever the run asks for.
    assert {model for model, _ in together} == {LUNA} and max(size for _, size in together) == 3


def test_answers_with_probabilities_are_taken_over_by_a_later_run(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    file, votes = _run(tmp_path, [LOCAL], batch_size=1)
    monkeypatch.setattr(runner.DeterministicFakeClient, "label", lambda *_: pytest.fail("asked again"))
    _, again = _run(tmp_path, [LOCAL], batch_size=1, stored_answers=[file])
    assert [(v["image_id"], v["label"], v["probabilities"]) for v in again] == [
        (v["image_id"], v["label"], v["probabilities"]) for v in votes]


def test_a_growth_run_accepts_an_answer_without_a_reason_only_with_its_probabilities():
    options = MNIST_ONTOLOGY.l1_classes
    scores = {**dict.fromkeys(options, 0), "4": .4, "9": .6}
    vote = {"model_id": LOCAL, "label": "4", "justification": "", "confidence": .4, "probabilities": scores}
    # A service can name another answer than the likeliest one. Its own answer counts.
    assert graph_cli._explained(vote, BRIEF, options)
    for wrong in ({"probabilities": {}}, {"probabilities": {"4": .4, "9": .6}}, {"confidence": .6},
                  {"model_id": HAIKU}):
        assert not graph_cli._explained({**vote, **wrong}, BRIEF, options)


def test_each_open_model_has_a_lane_of_its_own_and_its_question_comes_last(monkeypatch):
    monkeypatch.delenv("RUSH_LOCAL_AT_ONCE", raising=False)
    assert runner._sem_key_and_size("decisions", LOCAL, 16) == (LOCAL, 1)
    assert runner._sem_key_and_size("decisions", LUNA, 16) == ("decisions", 16)
    assert [runner._model_batch_size(m, 25, {}) for m in (LUNA, GOOGLE, LOCAL)] == [25, 1, 1]
    monkeypatch.setenv(kg_label.ORDER_VAR, kg_label.QUESTION_FIRST)
    assert runner.picture_first(1, BRIEF, DIGITS, LOCAL) and not runner.picture_first(25, BRIEF, DIGITS, LUNA)


# ---- the writer of a rule -----------------------------------------------------------------------

def _anchor(**vote):
    return {"image_id": "one", "sme_truth": "4", "votes": [{"model_id": LUNA, "label": "9", **vote}]}


def _packet(*anchors):
    messages = build_drafter_messages(area=DIGITS, base_version="v0.0", k=1, policy_markdown="# Rules",
                                      anchors=list(anchors), max_changes=1, brief_evidence=True)
    text = messages[-1]["content"]
    return json.loads(text if isinstance(text, str) else text[0]["text"]), json.dumps(messages)


def test_a_writer_sees_what_else_the_model_thought_possible():
    sure = _anchor(confidence=.612, probabilities={"9": .612, "4": .338, "7": .046, "0": .004})
    told, _ = _packet(sure)
    (vote,) = told["misaligned_samples"][0]["votes"]
    assert vote["probabilities"] == {"9": .61, "4": .34} and vote["confidence"] == .61 and "justification" not in vote
    assert told["judge_output"].startswith("A vote with probabilities comes from a judge")
    assert "brief visual cue" not in told["judge_output"]
    # Beside a judge that explains itself, both kinds of answers are described.
    said = _anchor(confidence=.9, justification="A closed loop.")
    both, _ = _packet(sure, said)
    assert "brief visual cue" in both["judge_output"] and "A vote with probabilities" in both["judge_output"]
    alone, _ = _packet(said)
    assert "probabilit" not in alone["judge_output"]
    assert alone["misaligned_samples"][0]["votes"][0]["justification"] == "A closed loop."


def test_a_writer_is_only_told_to_check_reasons_that_exist():
    with_reasons, without = (rule_writer.RuleWriter(DIGITS, reasons=reasons).system for reasons in (True, False))
    assert rule_writer.CHECK_REASONS in with_reasons
    assert without == with_reasons.replace(rule_writer.CHECK_REASONS, "") and "justification" not in without


# ---- growth -------------------------------------------------------------------------------------

def test_a_decisions_model_grows_a_graph_and_chance_counts_its_requests(wide):  # noqa: F811
    state, steps, told = wide["go"]("Half one", "Nothing", "Half two", options=[
        "--models", LUNA, "--batch-size", "25", "--k-max", "2"])
    assert state["judge_models"] == [LUNA] and wide["sizes"] == {25} and len(told) == 3
    assert [c["status"] for c in steps] == ["accepted", "accepted"]
    # Nobody says that the images of a request leave each other's answers alone. So what became of a whole request
    # is one piece of evidence, however many of its images changed.
    asked = judge_pass.requests_of(state["splits"]["test_ids"], 25)
    for step in steps:
        flips = step["gate"]["flips"]
        assert flips["requests"] == sum(any(i in flips["good_ids"] for i in group) for group in asked)
        assert flips["requests"] < len(flips["good_ids"]) / 4
    # And no request holds images that a writer may see beside those that check what it wrote.
    look = {i for name, ids in wide["reads"].items() if name.endswith("tried out") for i in ids}
    check = set(wide["reads"]["k1 draft screen 1"])
    halves = [{bool(look & {i}) - bool(check & {i}) for i in group}
              for group in judge_pass.requests_of(steps[0]["train_ids"], 25)]
    assert {1} in halves and {-1} in halves and not any({1, -1} <= half for half in halves)
    (folder,) = wide["out"].iterdir()
    system = json.loads((folder / "agents/k1-drafter.json").read_text())["messages"][0]["content"]
    assert rule_writer.CHECK_REASONS not in system and "justification" not in system


@pytest.mark.parametrize("options, needs", [
    (["--models", GOOGLE], "--batch-size 1"),
    (["--models", f"{LUNA},{LOCAL}", "--batch-size", "10"], f"--batch-size 1: {LOCAL}"),
    (["--models", LUNA, "--judge-prompt", LABEL_ONLY], "simple question"),
    (["--models", LUNA, "--short-trials"], "give none"),
])
def test_growth_says_what_a_decisions_model_needs(grow, tmp_path, capsys, options, needs):  # noqa: F811
    code = graph_cli.main(["--area", AREA, *grow["files"], "--policy-version", "v0.0", "--screen-scope", "seen",
                           "--k-max", "1", *options])
    assert code == 2 and needs in capsys.readouterr().err
    assert not (tmp_path / "data/experiments").exists()
