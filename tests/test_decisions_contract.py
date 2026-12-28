"""Response contracts for the one-question clients. All replies are local fixtures."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline.labeling import image_prep
# Loaded before a test puts a stand-in into image_prep. Loaded later, it would keep that stand-in for all tests to come.
from pipeline.providers import gemini_client  # noqa: F401
from pipeline.providers.decisions import DecisionQuestion, DecisionsClient


CHOICE = DecisionQuestion("label", "choice", "Which letter?", (("a", "A"), ("b", "B")))
BINARY = DecisionQuestion("label", "yes_no", "Is it A?")


@pytest.fixture(params=["openai", "gemini"])
def ask(request, monkeypatch):
    """Use each provider's native envelope and a synthetic, priced response."""
    openai = request.param == "openai"
    client = DecisionsClient("decisions/gpt-6-luna" if openai else "decisions/gemini-decision-2")
    monkeypatch.setattr(image_prep, "prepare_image_for_labeling",
                        lambda *a, **kw: SimpleNamespace(bytes_=b"x", mime_type="image/jpeg"))

    def send(entry, question=CHOICE):
        if openai:
            answers = [] if entry is None else [dict(entry, name="label")]
            body = {"answers": answers, "usage": {"input_tokens": 125}}
        else:
            answers = {} if entry is None else {"label": entry}
            body = {"answers": answers, "usage": {"total_input_tokens": 125}}
        monkeypatch.setattr(client, "_send", lambda payload: body)
        return client.ask(Path("fixture.jpg"), question)

    return send


@pytest.mark.parametrize("probs", [
    {"a": 0.5, "b": 0.5},
    {"b": 0.5, "a": 0.5},
    [{"value": "a", "probability": 0.5}, {"value": "b", "probability": 0.5}],
    {"a": 0.55, "b": 0.45},
])
def test_explicit_choice_is_authoritative_even_when_rounded_scores_tie(ask, probs):
    result = ask({"type": "choice", "choice": "b", "probabilities": probs, "confidence": 0.49})
    assert result.error is None and result.provider_choice == result.top == "b"
    assert result.confidence_source == "provider" and result.confidence == 0.49


def test_missing_choice_allows_unique_maximum_only(ask):
    result = ask({"type": "choice", "probabilities": {"a": 0.61, "b": 0.38}})
    assert result.error is None and result.top == "a" and result.provider_choice is None
    assert result.probabilities == {"a": 0.61, "b": 0.38}
    assert result.confidence_source is None and result.confidence is None
    tied = ask({"type": "choice", "probabilities": {"a": 0.5, "b": 0.5}})
    assert tied.error == "ambiguous_choice" and tied.top is None


@pytest.mark.parametrize("probs", [
    None, {}, 3, ["not a row"], {"a": 0.7}, {"a": 0.7, "c": 0.3}, {"a": 1, "b": 1},
    {"a": 0.7, "b": 0.3, "x": 0},
    [{"value": "a", "probability": 0.7}, {"value": "a", "probability": 0.3}],
])
def test_bad_distribution_keeps_choice_and_cost_without_inventing_scores(ask, probs):
    result = ask({"type": "choice", "choice": "a", "probabilities": probs})
    assert result.error == "invalid_probabilities" and result.provider_choice == "a"
    assert result.top is None and not result.probabilities and result.confidence is None
    assert result.input_tokens == 125 and result.cost_usd == pytest.approx(125 * 0.10 / 1e6)


@pytest.mark.parametrize("invalid", [True, "0.3", -0.1, 1.1, float("nan"), float("inf")])
def test_reject_invalid_numeric_values(ask, invalid):
    assert ask({"type": "choice", "choice": "b",
                "probabilities": {"a": invalid, "b": 0.7}}).error == "invalid_probabilities"
    assert ask({"type": "choice", "choice": "b", "probabilities": {"a": 0.3, "b": 0.7},
                "confidence": invalid}).error == "invalid_confidence"


def test_bad_option_and_duplicate_question_options(ask):
    result = ask({"type": "choice", "choice": "other", "probabilities": {"a": 0.2, "b": 0.8}})
    assert result.error == "invalid_choice" and result.top is None
    with pytest.raises(ValueError, match="unique"):
        DecisionQuestion("label", "choice", "Which?", (("a", "A"), ("a", "B")))


def test_absence_and_refusal_are_distinct(ask):
    for entry, reason in [(None, "missing_answer"), ({"type": "refusal"}, "refusal")]:
        result = ask(entry)
        assert result.error == reason and result.top is None and result.probabilities == {}
        assert result.cost_usd is not None


@pytest.mark.parametrize("value", [None, 0, 2**64, -1, False, 1.5, float("inf"), float("nan")])
def test_bad_usage_cannot_reduce_spend_or_appear_free(value):
    for api, key in [("decisions/gpt-6-luna", "input_tokens"),
                     ("decisions/gemini-decision-2", "total_input_tokens")]:
        client = DecisionsClient(api)
        assert client.cost_for(*client._usage({"usage": {key: value}})) is None


def test_cache_counts_must_fit_the_total():
    client = DecisionsClient("decisions/gpt-6-luna")
    details = {"cached_tokens": 6, "cache_write_tokens": 5}
    body = {"usage": {"input_tokens": 10, "input_tokens_details": details}}
    assert client.cost_for(*client._usage(body)) is None
    details["cached_tokens"] = 4
    assert client.cost_for(*client._usage(body)) == pytest.approx((1 + 0.4 + 6.25) * 0.1 / 1e6)


def test_duplicate_or_wrong_type_answer_is_not_used():
    client = DecisionsClient("decisions/gpt-6-luna")
    entry = {"name": "label", "type": "noul", "probability": 0.8}
    assert client._parse({"answers": [entry]}, BINARY).error == "invalid_answer_type"
    entry["type"] = "predicate"
    assert client._parse({"answers": [entry, entry]}, BINARY).error == "duplicate_answer"


@pytest.mark.parametrize("api,kind,key", [
    ("decisions/gpt-6-luna", "predicate", "probability"),
    ("decisions/gemini-decision-2", "noul", "noul"),
])
def test_binary_confidence_source_and_invalid_probability(api, kind, key):
    client = DecisionsClient(api)

    def parse(p, **fields):
        entry = {"type": kind, key: p, "name": "label", **fields}
        answers = [entry] if kind == "predicate" else {"label": entry}
        return client._parse({"answers": answers}, BINARY)

    for bad in [None, False, -0.001, 1.001, float("nan"), float("-inf")]:
        assert parse(bad).error == "invalid_probability"
    assert parse(0.5).top == "yes"
    assert parse(0).confidence == 1 and parse(0).confidence_source == "derived"
    supplied = parse(0.2, confidence=0.78)
    assert supplied.top == "no" and supplied.confidence == 0.78
    assert supplied.confidence_source == "provider" and supplied.provider_choice is None
    assert client._parse({"answers": 7}, BINARY).error == "invalid_answers"
