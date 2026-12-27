"""A chat judge answers a tree's question in the request it gets for a policy: ten images at a time."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pipeline.experiment.start_flag import AREA, ROOT
from pipeline.manifest import load_policy_markdown
from pipeline.providers import kg_label
from pipeline.providers.batch_results import batch_prompt
from pipeline.providers.ontology import QUESTION_AREA, get_ontology
from pipeline.tree import question_pool
from pipeline.tree.answers import (
    UNREAD_RETRIES, AnswerStore, FakeRouter, ImageGroup, ImageRef, Question, RegistryRouter, ask_stream)
from pipeline.tree.growth import Sample
from tests.test_tree_crank import _crank, _scripted_drafter, _world

LUNA = "openai/gpt-6-luna-low"
QWEN = "local/qwen4-35b-a3b-low"
QUESTION = Question("q1", "Is the digit a 3?")


class FakeOpenAI:
    """Answers every image of a request by ``answer(position)``, or raises."""

    def __init__(self, answer, *, fail=None, finish="stop"):
        self.requests, self.answer, self.fail, self.finish = [], answer, fail, finish
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.requests.append(params)
        if self.fail:
            raise self.fail
        n = sum(part["type"] == "image_url" for part in params["messages"][1]["content"])
        items = [self.answer(i) for i in range(1, n + 1)]
        text = json.dumps({"items": [item for item in items if item]})
        return {"choices": [{"message": {"content": text}, "finish_reason": self.finish}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100}}


def _item(i, label="yes", conf=0.9):
    return {"image_id": f"img{i:03d}", "label": label, "conf_score": conf,
            "reasoning": "two stacked curves open to the left"}


def _images(tmp_path, n):
    out = []
    for i in range(n):
        path = tmp_path / f"d{i}.png"
        Image.new("L", (28, 28), i).save(path)
        out.append(ImageRef(image_id=f"d{i}", path=path, sha256=f"sha{i}", max_image_size=(112, 112)))
    return tuple(out)


@pytest.fixture(autouse=True)
def _words_as_tokens(monkeypatch):
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))


def test_the_request_is_the_judges_own_with_the_question_as_the_policy():
    system, user = batch_prompt(get_ontology(QUESTION_AREA), QUESTION.text, kg_label.BRIEF)
    judge, _ = kg_label.brief_prompt("<!-- FD.root.md -->\n" + ROOT, area=AREA)
    assert user == QUESTION.text
    # The judges' own words, but for the two labels and the graph.
    assert system == judge.replace("Use flag for yes and no_flag for no.", "Use yes or no as the label."
                                   ).replace(", linked to a relevant knowledge graph rule when applicable", "")
    # Answers that only rank questions come without the score and the reason. Nothing else differs.
    short, user = batch_prompt(get_ontology(QUESTION_AREA), QUESTION.text, kg_label.LABEL_ONLY)
    same = system.partition("Each item has exactly")[0]
    assert user == QUESTION.text and same.endswith("in input order. ")
    assert short == same + "Each item has exactly two fields. Copy image_id exactly. Return label."


def test_a_question_that_fits_one_image_is_still_asked_for_all_of_them(tmp_path):
    """Haiku answered "In a person's smile, ..." for the one photo with a smile and left out nine."""
    images = _images(tmp_path, 10)
    api = FakeOpenAI(_item)
    router = RegistryRouter(LUNA, client=api)
    for n in (10, 1):
        router.ask_group(ImageGroup(images[:n]), QUESTION)
    ten, one = (request["messages"][1]["content"][0]["text"] for request in api.requests)
    assert ten == (QUESTION.text + "\n\nAnswer this for each of the 10 images, img001 to img010, one item per image. "
                   "If it does not apply to an image, the answer is no.")
    assert one == QUESTION.text + "\n\nIf this does not apply to the image, the answer is no."
    # With uploaded photos the question and this line come after them. The photos stay in the cache.
    assert kg_label.around_photos(ten, QUESTION_AREA) == ("", ten)
    # The simple question of an area is asked as it always was.
    for area, question in (("MNIST_Digits", kg_label.MNIST_QUESTION), ("Generative_AI", kg_label.GENAI_QUESTION)):
        policy = load_policy_markdown(Path(__file__).resolve().parents[1] / "policy-graph" / area / "v0.0")
        assert batch_prompt(get_ontology(area), policy, kg_label.BRIEF, images=10)[1] == question


def test_answers_that_only_rank_questions_are_labels_alone(tmp_path):
    api = FakeOpenAI(lambda i: {k: v for k, v in _item(i, "yes" if i < 3 else "no").items()
                                if k in ("image_id", "label")})
    call = RegistryRouter(LUNA, client=api).ask_group(
        ImageGroup(_images(tmp_path, 4), label_only=True), QUESTION)
    assert len(api.requests) == 1 and call.error is None
    assert [m.answers["q1"] for m in call.members] == ["yes", "yes", "no", "no"]
    assert {m.probabilities["q1"] for m in call.members} == {None}


@pytest.mark.parametrize("shape, short, sizes", (
    ("judge", True, [10, 10]), ("judge", False, [10, 10]), ("alone", True, [1] * 20)))
def test_only_short_trials_rank_the_pool_by_yes_or_no_alone(tmp_path, shape, short, sizes):
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, models=["m1"],
                   routers=[FakeRouter("m1")], question_shape=shape, short_trials=short)
    ids, sent = plan["fit_ids"][:20], []
    crank._look, crank._pool_answers = set(ids), AnswerStore(tmp_path / "answers.jsonl")
    crank._dispatch = lambda jobs, **_: sent.extend(jobs)
    asked = question_pool.Drafted("q1", QUESTION.text, "", question_pool.Kind("r", "a", "b", ()), 1)
    crank._ask_pool([(asked, ["r"])], {"r": [Sample(image_id=i, model_id="m1", truth="a") for i in ids]}, k=1)
    assert [(len(group.images), group.label_only) for _, group, _ in sent] == [(n, short) for n in sizes]


def test_one_request_answers_for_every_image_and_shares_its_cost(tmp_path):
    images = _images(tmp_path, 10)
    api = FakeOpenAI(lambda i: _item(i, "yes" if i <= 4 else "no", 0.8))
    call = RegistryRouter(LUNA, client=api).ask_group(ImageGroup(images[:7], images[7:]), QUESTION)
    assert len(api.requests) == 1 and call.error is None and call.n_answers == 7
    assert [m.answers["q1"] for m in call.members] == ["yes"] * 4 + ["no"] * 3
    assert call.members[0].probabilities["q1"] == 0.8 and call.members[6].probabilities["q1"] == 0.2
    assert call.members[0].reasons["q1"] == "two stacked curves open to the left"
    # The request was paid for ten images, and its three fillers are not kept.
    assert call.input_tokens == 1000 and call.cost_usd == pytest.approx(10 * call.members[0].cost_usd)
    store = AnswerStore(tmp_path / "answers.jsonl")
    for member in call.members:
        store.put_call(member, phase="fit", k=1)
    row = json.loads((tmp_path / "answers.jsonl").read_text().splitlines()[0])
    assert row["reason"] and row["n_images_in_call"] == 10 and len(store) == 7


def test_an_image_left_out_is_asked_once_more_and_then_counts_as_unanswered(tmp_path):
    images = _images(tmp_path, 3)
    api = FakeOpenAI(lambda i: None if i == 2 else _item(i))
    call = RegistryRouter(LUNA, client=api).ask_group(ImageGroup(images), QUESTION)
    assert len(api.requests) == 2 and call.input_tokens == 2000 and call.error is None
    assert [m.answers["q1"] for m in call.members] == ["yes", "unknown", "yes"]
    assert call.question_errors == {"d1": "batch_id_mismatch"}


def test_a_failed_request_fails_as_a_whole(tmp_path):
    class RateLimitError(Exception):
        status_code = 429

    api = FakeOpenAI(_item, fail=RateLimitError("slow down"))
    router = RegistryRouter(LUNA, client=api)
    router._label_client._is_retryable = lambda exc: False
    call = router.ask_group(ImageGroup(_images(tmp_path, 4)), QUESTION)
    assert call.error == "provider_error:RateLimitError:429" and call.cost_usd is None
    assert {m.answers["q1"] for m in call.members} == {"unknown"}


def test_groups_and_single_images_share_one_pool():
    images = tuple(ImageRef(image_id=f"d{i}") for i in range(12))
    router = FakeRouter("a", strategy=lambda model, image, q: image.image_id == "d3")
    jobs = [(router, ImageGroup(images[:10]), [QUESTION]), (router, images[10], [QUESTION])]
    calls = dict(ask_stream(jobs))
    assert [m.image_id for m in calls[0].members if m.answers["q1"] == "yes"] == ["d3"]
    assert {m.call_id for m in calls[0].members} == {calls[0].call_id} != {calls[1].call_id}


@pytest.mark.parametrize("failures, asked, answer", [(2, 3, "no"), (99, 1 + UNREAD_RETRIES, "unknown")])
def test_an_image_whose_answer_is_unreadable_is_asked_again_in_the_same_request(tmp_path, failures, asked, answer):
    class Forgetful(FakeRouter):
        """Its first replies leave out one image. It says yes at first and no from then on."""

        groups: list[ImageGroup] = []

        def ask_group(self, group, question):
            self.groups = [*self.groups, group]
            call = super().ask_group(group, question)
            for member in call.members:
                if member.image_id == lost.image_id and len(self.groups) <= failures:
                    member.answers, member.error = {question.question_id: "unknown"}, "batch_id_mismatch"
            call.question_errors = {m.image_id: m.error for m in call.members if m.error}
            return call

    router = Forgetful("m1", strategy=lambda *_: len(router.groups) == 1)
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, models=["m1"], routers=[router],
                   drafter=_scripted_drafter())
    some = [images[i] for i in plan["fit_ids"][:10]]
    lost = some[3]
    group = ImageGroup(tuple(some[:8]), tuple(some[8:]), tuple(some[::-1]), label_only=True)
    crank._dispatch([(router, group, [QUESTION])], phase="candidates", k=1, store=crank.store)
    assert len(router.groups) == asked and {g.sent for g in router.groups} == {group.sent}
    assert all(g.images == (lost,) and g.label_only for g in router.groups[1:])
    says = {i.image_id: crank.store.get(i.key, "q1", "m1").answer for i in some[:8]}
    assert says.pop(lost.image_id) == answer and set(says.values()) == {"yes"}     # these stand


def _asks(tmp_path, judge, api, **settings):
    """A run with one judge, and the calls that ask it the question about one image."""
    plan, truth, images = _world()
    router = RegistryRouter(judge, client=api)
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, models=[judge], routers=[router], **settings)
    (picture,) = _images(tmp_path, 1)
    image = crank.images[plan["fit_ids"][0]] = replace(picture, image_id=plan["fit_ids"][0])
    return crank, crank._calls_for(router, QUESTION, [image], "r")


@pytest.mark.parametrize("judge, asked", [(QWEN, 1), (LUNA, 2 * (1 + UNREAD_RETRIES))])
def test_an_answer_that_was_cut_off_on_our_own_card_gets_no_second_try(tmp_path, judge, asked):
    """Otherwise the question that makes the model think longest would get the most tries."""
    api = FakeOpenAI(lambda i: None, finish="length")
    crank, jobs = _asks(tmp_path, judge, api, question_shape="alone")
    crank._dispatch(jobs, phase="fit", k=1, store=crank.store)
    assert len(api.requests) == asked
    (row,) = crank.store.rows()
    assert (row.answer, row.error) == ("unknown", "ran_too_long" if judge == QWEN else "parse_failed")


@pytest.mark.parametrize("judge, kept, asked", [(QWEN, True, 4), (LUNA, False, 2 * (1 + UNREAD_RETRIES))])
def test_the_words_of_our_own_model_are_kept_when_they_answer_nothing(tmp_path, judge, kept, asked):
    """It gets at most three retries, as many as with the simple question or a graph (``test_judge_pass.py``)."""
    api = FakeOpenAI(lambda i: {"image_id": f"img{i:03d}", "label": "perhaps"})
    crank, jobs = _asks(tmp_path, judge, api, question_shape="alone")
    crank._dispatch(jobs, phase="fit", k=1, store=crank.store)
    assert len(api.requests) == asked
    (row,) = crank.store.rows()
    assert (row.answer, "perhaps" in (row.reason or "")) == ("unknown", kept)


def test_a_model_on_our_own_card_gets_the_request_of_a_hosted_judge(tmp_path):
    """The image before the question, and yes or no alone."""
    sent = []
    for judge in (LUNA, QWEN):
        api = FakeOpenAI(lambda i: {"image_id": f"img{i:03d}", "label": "yes"})
        crank, jobs = _asks(tmp_path / judge, judge, api, question_shape="alone", short_answers=True)
        crank._dispatch(jobs, phase="fit", k=1, store=crank.store)
        assert [row.answer for row in crank.store.rows()] == ["yes"]
        sent += [request["messages"] for request in api.requests]
    assert len(sent) == 2 and sent[0] == sent[1]
    assert sent[1][1]["content"][-1]["text"].startswith(QUESTION.text)
    # Where a hosted judge gets ten images at once, it still gets each one alone.
    _, ((_, asked, _),) = _asks(tmp_path / "ten", QWEN, None, question_shape="judge")
    assert isinstance(asked, ImageRef)
