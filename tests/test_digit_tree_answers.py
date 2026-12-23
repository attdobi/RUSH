"""Offline contract tests for the single-choice digit root."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from pipeline.labeling.image_prep import prepare_image_for_labeling
from pipeline.providers.decisions import DecisionsClient, zero_shot_question
from pipeline.scoring.tasks import MNIST_MULTICLASS
from pipeline.tree import answers as ans
from pipeline.tree.crank import router_call_counts
from pipeline.tree.model import UNKNOWN

BASE = zero_shot_question(MNIST_MULTICLASS.classes, None)
DIGIT = ans.Question("digit_root", BASE.instructions, options=BASE.options)
BINARY = ans.Question("binary_rule", "Does the digit contain a closed loop?")
SCORES = {key: (.5 if key in ("0", "1") else 0.) for key in BASE.options}


@pytest.fixture()
def image(tmp_path):
    path = tmp_path / "synthetic.png"
    Image.new("L", (28, 28), color=120).save(path)
    return ans.ImageRef(image_id="synthetic", path=path, sha256="a" * 64)


@pytest.fixture(params=["openai", "gemini"])
def route(request):
    calls = []
    entry = dict(type="choice", choice="0", confidence=.72, probabilities=dict(SCORES))
    if request.param == "openai":
        entry["name"] = BASE.name
        usage = {"input_tokens": 100, "input_tokens_details": dict(cached_tokens=20, cache_write_tokens=4)}
        body = {"answers": [entry], "usage": usage}

        def create(**payload):
            calls.append(payload)
            return body

        router = ans.DecisionsRouter(client=SimpleNamespace(decisions=SimpleNamespace(create=create)))
    else:
        body = {"answers": {BASE.name: entry}, "usage": {"total_input_tokens": 100}}

        def post(url, *, headers, json):
            calls.append(json)
            return SimpleNamespace(status_code=200, json=lambda: body)

        router = ans.GeminiDecisionsRouter(client=SimpleNamespace(post=post), api_key="test")
    return router, calls, entry, body


@pytest.mark.parametrize("digit", ["0", "1", "9"])
def test_choice_matches_the_direct_payload_and_survives_reload(route, image, tmp_path, digit):
    router, calls, entry, _ = route
    entry["choice"] = digit
    if digit == "9":
        entry["probabilities"] = {d: float(d == "9") for d in DIGIT.options}
    scores = entry["probabilities"]
    if router.provider == "openai":
        entry["probabilities"] = [dict(value=d, probability=p) for d, p in scores.items()]
    result = router.ask(image, [DIGIT])
    client = DecisionsClient(router.model_id)
    prepared = prepare_image_for_labeling(image.path, max_size=image.max_image_size,
                                          min_edge=client.spec["min_image_edge"])
    assert calls == [client.build_payload(prepared.bytes_, prepared.mime_type, BASE)]
    assert result.error is None and not result.question_errors
    assert result.answers == {"digit_root": digit}
    assert result.probabilities == {"digit_root": scores[digit]}
    assert result.provider_choices == {"digit_root": digit}
    assert result.confidences == {"digit_root": .72}
    assert result.distributions == {"digit_root": scores}
    assert result.input_tokens == 100 and result.output_tokens == 0
    expected = client.cost_for(100, 20, 4) if router.provider == "openai" else .00001
    assert result.cost_usd == expected
    cache = tmp_path / "answers.jsonl"
    ans.AnswerStore(cache).put_call(result)
    replay = ans.AnswerStore(cache)
    assert replay.answers_for(image.key, router.model_id) == {"digit_root": digit}
    row = replay.get(image.key, DIGIT.question_id, router.model_id)
    assert ans.valid_digit_answer(row, require_live=True)
    assert row.provider_choice == row.answer == digit
    assert row.distribution == scores and row.probability == scores[digit] and row.confidence == .72
    assert row.cost_usd == result.cost_usd
    assert "base64" not in cache.read_text()


def test_unique_max_inferred_only_when_provider_did_not_choose(route, image):
    router, _, entry, body = route
    del entry["choice"]
    del entry["confidence"]
    entry["probabilities"].update({"0": .49, "1": .51})
    call = router.ask(image, [DIGIT])
    assert call.answers == {"digit_root": "1"}
    assert call.provider_choices == {"digit_root": None}
    assert call.confidences == {"digit_root": None}
    assert ans.valid_digit_answer(ans.AnswerStore().put_call(call)[0])
    assert call.probabilities == {"digit_root": .51}
    del body["usage"]
    unpriced = router.ask(image, [DIGIT])
    assert unpriced.cost_usd is None and router_call_counts(unpriced)["unpriced_calls"] == 1


@pytest.mark.parametrize("bad,reason", [
    (dict(type="refusal"), "refusal"),
    (dict(choice=None), "ambiguous_choice"),
    (dict(choice="yes"), "invalid_choice"),
    (dict(choice=0), "invalid_choice"),
    (dict(confidence=True), "invalid_confidence"),
    (dict(probabilities={"0": 1}), "invalid_probabilities"),
    (dict(probabilities={**SCORES, "8": .9}), "invalid_probabilities"),
])
def test_invalid_digit_is_unroutable_but_charged(route, image, bad, reason):
    router, _, entry, _ = route
    entry.update(bad)
    call = router.ask(image, [DIGIT])
    assert call.error == "no_usable_answers" and call.question_errors == {"digit_root": reason}
    assert call.answers == {"digit_root": UNKNOWN}
    assert call.cost_usd > 0 and router_call_counts(call)["unpriced_calls"] == 0
    row, = ans.AnswerStore().put_call(call)
    assert row.answer == UNKNOWN and row.error == reason and row.probability is None
    assert not ans.valid_digit_answer(row)


def test_choice_requires_direct_prompt_alone_before_provider_access(route, image):
    router, calls, _, _ = route
    for questions in ([DIGIT, BINARY], [BINARY, DIGIT],
                      [ans.Question("root", "Read a digit", BASE.options)],
                      [ans.Question("root", BASE.instructions, BASE.options[:2])]):
        with pytest.raises(ValueError):
            router.ask(image, questions)
    assert calls == []
    with pytest.raises(ValueError, match="Decisions router"):
        ans.RegistryRouter("openai/gpt-6-luna-low", client=object()).ask(image, [DIGIT])


def test_dry_choices_are_deterministic_and_never_alias_binary_answers(image):
    fake = ans.FakeRouter("fixture")
    assert fake.ask(image, [DIGIT]).answers == fake.ask(image, [DIGIT]).answers
    store = ans.AnswerStore()
    fake = ans.FakeRouter("fixture", strategy=lambda _, __, q: "1")
    for q, expected in ((DIGIT, "1"), (BINARY, "yes")):
        call = fake.ask(image, [q])
        row, = store.put_call(call)
        assert row.source == "dryrun" and row.answer == expected and row.cost_usd == 0
        assert ("distribution" in row.to_dict()) == bool(q.options)
    choice = store.get(image.key, DIGIT.question_id, fake.model_id)
    assert ans.valid_digit_answer(choice)
    assert not ans.valid_digit_answer(choice, require_live=True)
    assert store.answers_for(image.key, fake.model_id) == {"digit_root": "1", "binary_rule": "yes"}
    with pytest.raises(ValueError):
        fake.ask(image, [DIGIT, BINARY])
    with pytest.raises(ValueError):
        ans.FakeRouter("fixture", strategy=lambda *args: False).ask(image, [DIGIT])


def test_unreadable_success_is_not_retried_or_counted_as_free(image):
    calls = []

    def post(url, *, headers, json):
        calls.append(url)
        return SimpleNamespace(status_code=200, json=lambda: None)

    router = ans.GeminiDecisionsRouter(client=SimpleNamespace(post=post), api_key="test")
    call = router.ask(image, [DIGIT])
    assert len(calls) == call.attempts == 1
    assert call.answers == {"digit_root": UNKNOWN}
    assert call.question_errors == {"digit_root": "missing_answer"}
    assert call.cost_usd is None and router_call_counts(call)["unpriced_calls"] == 1


def test_corrupt_choice_cache_cannot_be_used_to_score(route, image):
    router, _, _, _ = route
    row, = ans.AnswerStore().put_call(router.ask(image, [DIGIT]))
    assert ans.valid_digit_answer(row) and not ans.valid_digit_answer(None)
    for change in (dict(error="refusal"), dict(answer="yes"), dict(n_questions_in_call=2),
                   dict(provider_choice=None), dict(provider_choice="1"), dict(confidence=True),
                   dict(probability=.2), dict(distribution=None), dict(distribution={"0": .5}),
                   dict(distribution={**SCORES, "2": .2}), dict(source="other")):
        assert not ans.valid_digit_answer(replace(row, **change)), change


def test_provider_choice_is_replayed_into_actual_tree_and_trace(route, image, tmp_path):
    from pipeline.tree.model import DecisionTree, ROOT_ID
    from pipeline.tree.trace import item_trace

    tree = DecisionTree.digit_root(area="MNIST_Digits", classes=BASE.options,
                                   question=BASE.instructions)
    root = tree.node(ROOT_ID)
    router, calls, entry, _ = route
    entry.update(choice="1", probabilities={key: .1 for key in BASE.options}, confidence=.37)
    q = ans.Question(root.question_id, root.question, root.options)
    cache = tmp_path / "answers.jsonl"
    ans.AnswerStore(cache).put_call(router.ask(image, [q]))
    saved = ans.AnswerStore(cache)
    row = saved.get(image.key, root.question_id, router.model_id)
    trace = item_trace(tree, {root.question_id: row}, image_id=image.image_id,
                       model_id=router.model_id, truth="1")
    assert len(calls) == 1 and trace["correct"] and trace["label"] == "1"
    assert trace["path"][0]["provider_choice"] == "1"
    assert trace["path"][0]["provider_confidence"] == .37
    assert trace["path"][0]["distribution"] == entry["probabilities"]
    assert trace["path_confidence"] == .1 and "p_yes" not in trace["path"][0]
