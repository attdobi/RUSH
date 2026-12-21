"""The question drafter's packet and parser, and the seed-tree compiler."""
from __future__ import annotations

import json

import pytest

from pipeline.tree import compiler, drafter
from pipeline.tree.model import NO, YES, DecisionTree, question_id

GENAI = ("gen_ai", "not_gen_ai")
MNIST = tuple(str(d) for d in range(10))
Q1 = "Is any visible text garbled?"


def _tree() -> DecisionTree:
    stump = DecisionTree.stump(area="Generative_AI", classes=GENAI, label="not_gen_ai")
    return stump.split_leaf("r", question=Q1, yes_label="gen_ai", no_label="not_gen_ai")


# ---------------------------------------------------------------------------
# Questions that ask for the label are not policy


@pytest.mark.parametrize("question", [
    "Is this image AI-generated?",
    "Was the picture created by a diffusion model?",
    "Is the image synthetic?",
    "Does this look like a real photograph?",
    "Should the label be gen_ai?",
    "Is this a deepfake?",
])
def test_genai_label_questions_are_flagged(question: str) -> None:
    assert drafter.label_leak_reason(question, area="Generative_AI", classes=GENAI)


@pytest.mark.parametrize("question", [
    "Does any hand show more than five fingers?",
    "Is there visible sensor noise in the flat areas?",
    "Are the shadows cast in two different directions?",
    "Is any visible text garbled or made of letter-like shapes?",
])
def test_genai_evidence_questions_pass(question: str) -> None:
    assert drafter.label_leak_reason(question, area="Generative_AI", classes=GENAI) is None


@pytest.mark.parametrize("question", [
    "Is this a 7?", "Is the digit a 3?", "Does the image show the digit 9?",
    "Does it look like a 4?", "Is it the number seven?",
])
def test_mnist_label_questions_are_flagged(question: str) -> None:
    assert drafter.label_leak_reason(question, area="MNIST_Digits", classes=MNIST)


@pytest.mark.parametrize("question", [
    "Does the stroke form exactly one closed loop?",
    "Are there two closed loops stacked vertically?",
    "Is there a horizontal bar at the top of the figure?",
    "Does the figure have one closed loop or two?",
    "Is the bottom of the figure open?",
])
def test_mnist_topology_questions_pass(question: str) -> None:
    assert drafter.label_leak_reason(question, area="MNIST_Digits", classes=MNIST) is None


# ---------------------------------------------------------------------------
# The drafter packet


def test_packet_shows_the_leaf_and_only_what_it_is_given() -> None:
    tree = _tree()
    messages = drafter.build_question_messages(
        tree=tree, leaf_id="r.n", class_counts={"gen_ai": 4, "not_gen_ai": 9},
        examples=[{"image_id": "fit_01", "truth": "gen_ai", "secret": "x"}],
        max_candidates=3, k=2,
        previous_attempts=[{"question": "Old?", "gain": 0.01}],
    )
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "up to 3 candidate" in messages[0]["content"] and "finger count" in messages[0]["content"]
    payload = json.loads(messages[1]["content"])
    assert payload["leaf"]["path"] == [{"step": "r", "question": Q1, "answer": NO}]
    assert payload["leaf"]["class_counts"] == {"gen_ai": 4, "not_gen_ai": 9}
    assert payload["examples"] == [{"image_id": "fit_01", "truth": "gen_ai"}]
    assert payload["questions_already_in_tree"] == [Q1]
    assert payload["previous_attempts"][0]["question"] == "Old?"
    mnist = drafter.drafter_system_prompt(area="MNIST_Digits", max_candidates=2)
    assert "closed" in mnist and "finger count" not in mnist


def test_packet_attaches_images_in_the_provider_shape() -> None:
    tree = _tree()
    image = {"image_id": "fit_01", "truth": "gen_ai", "mime_type": "image/png", "b64": "AAAA"}
    common = dict(tree=tree, leaf_id="r.n", class_counts={"gen_ai": 1}, examples=[image],
                  max_candidates=2, k=1, images=[image])
    openai_parts = drafter.build_question_messages(provider="openai", **common)[1]["content"]
    assert openai_parts[-1] == {"type": "image_url",
                                "image_url": {"url": "data:image/png;base64,AAAA"}}
    claude_parts = drafter.build_question_messages(provider="anthropic", **common)[1]["content"]
    assert claude_parts[-1]["source"] == {"type": "base64", "media_type": "image/png", "data": "AAAA"}
    assert "true label: gen_ai" in claude_parts[-2]["text"]


# ---------------------------------------------------------------------------
# Parsing the drafter's reply


def test_parse_candidates_filters_and_explains() -> None:
    tree = _tree()
    raw = json.dumps({"candidates": [
        {"question": "Does any hand show more than five fingers", "rationale": "gen_ai says yes"},
        {"question": "Does any hand show more than five fingers?"},
        {"question": Q1},
        {"question": "Is this image AI-generated?"},
        {"question": "Does it resemble training item fit_0042?"},
        {"question": "Was this tried before?"},
        {"question": "x" * 400},
        "Is there visible sensor noise in flat areas?",
        {"question": "Are the shadows cast in two different directions?"},
        {"question": ""},
        42,
    ]})
    accepted, rejected = drafter.parse_candidates(
        f"```json\n{raw}\n```", tree=tree, leaf_id="r.n", max_candidates=2,
        already_tried=["Was this tried before?"], forbidden_terms=["fit_0042"],
    )
    assert [c.question for c in accepted] == [
        "Does any hand show more than five fingers?",
        "Is there visible sensor noise in flat areas?",
    ]
    assert accepted[0].question_id == question_id("Does any hand show more than five fingers?")
    assert accepted[0].rationale == "gen_ai says yes"
    reasons = {r["question"][:24]: r["reason"] for r in rejected}
    assert reasons["Does any hand show more "] == "duplicate candidate"
    assert reasons[Q1[:24]] == "already asked on the path to this leaf"
    assert "label" in reasons["Is this image AI-generat"]
    assert reasons["Does it resemble trainin"] == "names a specific training item"
    assert reasons["Was this tried before?"] == "already tried at this leaf"
    assert "longer than" in reasons["x" * 24]
    assert reasons["Are the shadows cast in "] == "over the candidate cap"

    allowed, _ = drafter.parse_candidates(
        json.dumps({"candidates": [{"question": "Is this image AI-generated?"}]}),
        tree=tree, leaf_id="r.n", max_candidates=2, allow_label_questions=True,
    )
    assert len(allowed) == 1


@pytest.mark.parametrize("raw", ["", "no json here", '{"candidates": "nope"}', '{"other": 1}'])
def test_parse_candidates_raises_on_the_wrong_shape(raw: str) -> None:
    with pytest.raises(ValueError):
        drafter.parse_candidates(raw, tree=_tree(), leaf_id="r.n", max_candidates=2)


def test_fake_drafter_round_trips_through_the_parser() -> None:
    tree = _tree()
    messages = drafter.build_question_messages(
        tree=tree, leaf_id="r.n", class_counts={"gen_ai": 3}, examples=[], max_candidates=3, k=4)
    raw = drafter.fake_question_drafter()(messages, model_id="any")
    accepted, rejected = drafter.parse_candidates(raw, tree=tree, leaf_id="r.n", max_candidates=3)
    assert len(accepted) == 3 and not rejected
    assert all("leaf r.n at cycle 4" in c.question for c in accepted)


# ---------------------------------------------------------------------------
# The seed-tree compiler


NESTED = {
    "question": "Is any visible text garbled",
    "yes": {"label": "gen_ai"},
    "no": {
        "question": "Does any hand show more than five fingers?",
        "default": "yes",
        "yes": {"label": "gen_ai"},
        "no": {"label": "not_gen_ai"},
    },
}


def test_compile_packet_holds_the_bundle_and_no_items() -> None:
    messages = compiler.build_compile_messages(
        policy_markdown="# Policy\nRule one.", area="Generative_AI", classes=GENAI,
        max_depth=3, max_leaves=6,
    )
    payload = json.loads(messages[1]["content"])
    assert set(payload) == {"task", "area", "allowed_classes", "max_depth", "max_leaves",
                            "policy_markdown"}
    assert "at most 3 questions deep" in messages[0]["content"]


def test_tree_from_nested_builds_validates_and_round_trips() -> None:
    tree = compiler.tree_from_nested(NESTED, area="Generative_AI", classes=GENAI,
                                     max_depth=4, max_leaves=8, meta={"init": "compiled"})
    assert tree.n_leaves == 3 and tree.max_depth == 2 and tree.meta["init"] == "compiled"
    assert tree.node("r").question.endswith("?")
    assert tree.node("r.n").default_branch == YES
    assert tree.decide({}).leaf_id == "r.n.y"  # root defaults no, then the node's own default
    assert compiler.tree_from_nested(
        compiler.tree_to_nested(tree), area="Generative_AI", classes=GENAI
    ).fingerprint() == tree.fingerprint()
    parsed = compiler.parse_compiled_tree(
        "Here you go:\n" + json.dumps({"tree": NESTED}), area="Generative_AI", classes=GENAI)
    assert parsed.fingerprint() == tree.fingerprint()


@pytest.mark.parametrize(("nested", "match"), [
    ({"label": "cat"}, "allowed"),
    ({"question": "Is this image AI-generated?", "yes": {"label": "gen_ai"},
      "no": {"label": "not_gen_ai"}}, "label"),
    ({"question": "Is any text garbled?", "yes": {"label": "gen_ai"}}, "both"),
    ({"question": "Is any text garbled?", "default": "maybe", "yes": {"label": "gen_ai"},
      "no": {"label": "not_gen_ai"}}, "default"),
    ("nope", "not an object"),
])
def test_tree_from_nested_rejects_bad_trees(nested, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        compiler.tree_from_nested(nested, area="Generative_AI", classes=GENAI)


def test_tree_from_nested_enforces_the_size_budget() -> None:
    with pytest.raises(ValueError, match="deep"):
        compiler.tree_from_nested(NESTED, area="Generative_AI", classes=GENAI, max_depth=1)
    with pytest.raises(ValueError, match="leaves"):
        compiler.tree_from_nested(NESTED, area="Generative_AI", classes=GENAI, max_leaves=2)
    stump = compiler.parse_compiled_tree(
        compiler.fake_compiler(GENAI)([]), area="Generative_AI", classes=GENAI)
    assert stump.n_leaves == 1 and stump.decide({}).label == "gen_ai"
