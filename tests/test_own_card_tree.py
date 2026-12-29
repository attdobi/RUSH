"""A Decisions model on a server of our own as the one that a tree grows with. No server, no paid calls."""
import base64
import io
import json
from dataclasses import replace

import pytest
from PIL import Image

from pipeline.experiment import PROBABILITIES_ONLY
from pipeline.providers import decisions
from pipeline.providers.registry import LOCAL_AT_ONCE_VAR
from pipeline.tree import judge_votes
from pipeline.tree.answers import RegistryRouter, build_router, lane_limit, router_lane
from pipeline.tree.drafter import JUDGE_OUTPUT_NOTE, NO_REASONS_NOTE, judge_output_note
from pipeline.tree.model import question_id
from scripts import run_tree_experiment as cli
from tests.test_decisions_learner import GOOGLE, LOCAL, LUNA, _labeler, _offline  # noqa: F401 - fixture
from tests.test_tree_cli import _tree_args, manifest, plan  # noqa: F401 - fixtures
from tests.test_tree_crank import GOOD, NOISE, _crank, _scripted_drafter, _world

CHAT = "local/qwen4-35b-a3b-low"


def _shade(payload):
    """What the stand-in sees: the picture is white for an AI photo and black for a real one."""
    (picture,) = [part["image_url"] for part in payload["input"][0]["content"] if part["type"] == "input_image"]
    url = picture["url"] if isinstance(picture, dict) else picture
    return Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2]))).convert("L").getpixel((3, 3)) > 127


def _grown(tmp_path, reply, *, start=None, **settings):
    """A whole growth with the open model as its only judge, and what was sent to it."""
    split, truth, images = _world()
    for name, image in images.items():
        path = tmp_path / f"{name}.png"
        Image.new("L", (32, 32), 255 if truth[name] == "gen_ai" else 0).save(path)
        images[name] = replace(image, path=path)
    router = build_router(LOCAL, client=object())
    router._label_client, sent = _labeler(LOCAL, reply)
    crank = _crank(tmp_path, plan=split, truth=truth, images=images, models=[LOCAL], routers=[router],
                   init_tree=start, drafter=_scripted_drafter(NOISE, GOOD), question_shape="alone", **settings)
    return crank, crank.run(), sent


def test_an_open_decisions_model_grows_a_tree_for_free(tmp_path):
    simple = cli.simple_binary_tree("Generative_AI")
    first = simple.node("r").question

    def reply(payload):
        (question,) = payload["questions"]
        # The simple question finds nothing. Only the good question sees what is in the picture.
        sure = .9 if question["instructions"].startswith(GOOD) and _shade(payload) else .2
        return {"answers": [{"type": "predicate", "name": question["name"], "probability": sure}],
                "usage": {"input_tokens": 300}}

    crank, state, sent = _grown(tmp_path, reply, start=simple)
    assert (state["status"], state["n_accepted"], crank.cost_total) == ("completed", 1, 0)
    assert [n.question for n in crank.tree.nodes.values() if n.question] == [first, GOOD]
    asked = {payload["questions"][0]["instructions"] for payload in sent}
    assert asked == {f"{text}\n\nIf this does not apply to the image, the answer is no."
                     for text in (first, GOOD, NOISE)}
    for payload in sent:
        # One image and one question in each request: the image first, as when it reads a graph.
        content = payload["input"][0]["content"]
        assert [part["type"] for part in content] == ["input_text", "input_image"]
        assert content[0]["text"] == decisions.INPUT_TEXT and len(payload["questions"]) == 1
    rows = [r for r in crank.store.rows() if r.question_id == question_id(GOOD)]
    assert rows and {(r.answer, r.probability, r.cost_usd) for r in rows} == {("yes", .9, 0), ("no", .2, 0)}


def test_a_server_that_counts_no_tokens_does_not_end_the_growth(tmp_path):
    """A hosted service without usage would stop it, because then nobody knows the price."""
    _, state, _ = _grown(tmp_path, lambda payload: {"answers": [
        {"type": "predicate", "name": payload["questions"][0]["name"], "probability": .9 if _shade(payload) else .1}]})
    assert state["status"] == "completed" and state["ledger_total"]["unpriced_calls"] == 0


def test_every_model_of_our_own_has_a_router_and_a_lane(monkeypatch):
    monkeypatch.delenv(LOCAL_AT_ONCE_VAR, raising=False)
    kinds = {model: build_router(model, client=object()) for model in (LOCAL, CHAT, LUNA, GOOGLE)}
    assert [isinstance(router, RegistryRouter) for router in kinds.values()] == [True, True, False, False]
    assert [router_lane(router) for router in kinds.values()] == [LOCAL, CHAT, None, None]
    assert [lane_limit(router, 16) for router in kinds.values()] == [1, 1, 16, 16]
    monkeypatch.setenv(LOCAL_AT_ONCE_VAR, "8")
    assert [lane_limit(router, 16) for router in kinds.values()] == [8, 8, 16, 16]


@pytest.mark.parametrize("models, options, needs", [
    (LOCAL, [], "reads a tree with --question-shape alone"),
    (f"{CHAT},{LOCAL}", ["--question-shape", "judge"], f"{LOCAL}: a Decisions model"),
    ("decisions/other", ["--question-shape", "alone"], "unknown router id(s): decisions/other"),
    ("decisions/local/", ["--question-shape", "alone"], "unknown router id(s): decisions/local/"),
])
def test_the_program_says_how_such_a_model_reads_a_tree(
        tmp_path, manifest, plan, capsys, models, options, needs):  # noqa: F811
    argv = _tree_args(plan, manifest, tmp_path, *options)
    argv[argv.index("--models") + 1] = models
    assert cli.main(argv) == 2 and needs in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_the_program_takes_it_in_a_rehearsal_and_expects_no_cost(tmp_path, manifest, plan, capsys):  # noqa: F811
    argv = _tree_args(plan, manifest, tmp_path, "--question-shape", "alone")
    argv[argv.index("--models") + 1] = LOCAL
    assert cli.main([*argv, "--estimate"]) == 0
    estimate = json.loads(capsys.readouterr().out)
    free = estimate["router_cost_usd"]
    assert estimate["worst_case_router_calls"]["total"] > 0 and (free["assumed"], free["upper_bound"]) == (0, 0)
    assert cli.main(argv) == 0


def test_digits_start_from_its_own_pass(tmp_path, manifest, plan, capsys):  # noqa: F811
    argv = _tree_args(plan, manifest, tmp_path, "--question-shape", "alone")
    argv[argv.index("--area") + 1], argv[argv.index("--models") + 1] = "MNIST_Digits", LOCAL
    assert cli.main(argv) == 2 and "Name that pass with --root-answers" in capsys.readouterr().err


# ---- the writer of a question -------------------------------------------------------------------

def _vote(image, model, **more):
    return {"image_id": image, "labeler_id": model, "label": "gen_ai", "confidence": .612, **more}


def test_a_writer_sees_what_else_the_model_thought_possible():
    decided = _vote("a", LOCAL, justification="", probabilities={"gen_ai": .612, "not_gen_ai": .388})
    explained = _vote("a", CHAT, justification="six fingers")
    evidence = judge_votes.drafter_evidence([decided, explained], ["a"])
    assert evidence == {"a": [
        {"model": LOCAL, "label": "gen_ai", "confidence": .61, "probabilities": {"gen_ai": .61, "not_gen_ai": .39}},
        {"model": CHAT, "label": "gen_ai", "confidence": .612, "justification": "six fingers"}]}
    # It is only told to check reasons that exist.
    decided, explained = evidence["a"]
    assert judge_output_note([explained]) == JUDGE_OUTPUT_NOTE
    assert judge_output_note([decided]) == NO_REASONS_NOTE and "justification" not in NO_REASONS_NOTE
    assert judge_output_note([decided, explained]) == f"{JUDGE_OUTPUT_NOTE} {PROBABILITIES_ONLY}"
