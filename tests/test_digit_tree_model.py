"""The direct MNIST question and refinements, independent of model calls."""
from __future__ import annotations

import json

import pytest

from pipeline.providers.decisions import zero_shot_question
from pipeline.tree.compiler import parse_compiled_tree, tree_from_nested, tree_to_nested
from pipeline.tree.model import (
    BRANCHES, NO, YES, DecisionTree, child_id, choice_question_id, question_id,
)


DIGITS = tuple("0123456789")
AREA = "MNIST_Digits"
ROOT = zero_shot_question(DIGITS, None).instructions
CUE = "Does the stroke form two enclosed loops?"


def direct():
    return DecisionTree.digit_root(area=AREA, classes=DIGITS, question=ROOT, meta={"init": "simple_prompt"})


def refined():
    return direct().split_leaf("r.0", question=CUE, yes_label="8", no_label="0", version="t1")


def test_all_ten_choices_are_one_question():
    tree = direct()
    root = tree.node("r")
    qid = root.question_id
    assert (tree.n_questions, tree.n_leaves, tree.max_depth) == (1, 10, 1)
    assert root.branches == root.options == DIGITS
    assert root.default_branch is root.label is None
    assert qid == choice_question_id(ROOT.upper(), DIGITS)
    assert qid not in (question_id(ROOT), choice_question_id(ROOT, DIGITS[::-1]))
    assert tree.questions() == {qid: ROOT}
    assert tree.next_question({}) is root
    for digit in DIGITS:
        answers = {qid: digit}
        decision = tree.decide(answers)
        assert decision.depth == 1 and not decision.n_defaulted
        assert decision.path[0].answer == decision.path[0].branch == digit
        assert decision.label == digit
        assert decision.leaf_id == child_id("r", digit) == "r." + digit
        assert tree.next_question(answers) is None
        assert tree.node(decision.leaf_id).branches == ()
        assert tree.path_to(decision.leaf_id) == [(root, digit)]


@pytest.mark.parametrize("bad", [None, "", "unknown", "yes", "no", "10", " 2", "02", 0, 1, False, {}, []])
def test_bad_digit_cannot_silently_default_or_be_billed_again(bad):
    tree = direct()
    answers = {tree.node("r").question_id: bad}
    with pytest.raises(ValueError, match="digit"):
        tree.decide({})
    with pytest.raises(ValueError, match="digit"):
        tree.decide(answers)
    with pytest.raises(ValueError, match="digit"):
        tree.next_question(answers)


def test_binary_growth_changes_only_the_selected_branch():
    start = direct()
    tree = refined()
    assert tree.n_leaves == 11 and tree.n_questions == tree.max_depth == 2
    first, second = tree.question_nodes()
    assert second.branches == BRANCHES
    assert tree.path_to("r.0.y") == [(first, "0"), (second, YES)]
    assert tree.next_question({first.question_id: "0"}) is second
    for digit in DIGITS[1:]:
        answers = {first.question_id: digit, second.question_id: YES}
        assert tree.decide(answers) == start.decide(answers)
        assert tree.next_question(answers) is None
    for raw, branch, label in (("0", NO, "0"), ("1", YES, "8"), ("unknown", NO, "0")):
        decision = tree.decide({first.question_id: "0", second.question_id: raw})
        assert decision.label == label
        assert decision.path[-1].branch == branch
        assert decision.n_defaulted == int(raw == "unknown")
    assert tree.collapse("r.0").fingerprint() == start.fingerprint()
    with pytest.raises(ValueError, match="cannot prune"):
        tree.collapse("r", label="2")
    with pytest.raises(ValueError):
        child_id("r.0", "2")


def test_saved_and_nested_trees_round_trip_and_render_all_answers(tmp_path):
    tree = refined()
    raw = tree.to_dict()
    assert raw["nodes"][0]["options"] == list(DIGITS)
    assert "default_branch" not in raw["nodes"][0]
    assert all("options" not in node for node in raw["nodes"][1:])
    directory = tree.write_policy_dir(tmp_path)
    assert DecisionTree.load(directory / "tree.json").to_dict() == raw
    document = (directory / (AREA + ".tree.md")).read_text()
    assert ROOT in document and CUE in document and "follow `None`" not in document
    for digit in DIGITS:
        assert f"{digit} -> **`r.{digit}`**" in document
    nested = tree_to_nested(tree)
    assert nested["options"] == list(DIGITS)
    assert nested["children"]["0"]["yes"] == {"label": "8"}
    restored = tree_from_nested(json.loads(json.dumps(nested)), area=AREA, classes=DIGITS)
    assert restored.fingerprint() == tree.fingerprint()
    assert restored.collapse("r.0").fingerprint() == direct().fingerprint()
    with pytest.raises(ValueError, match="binary"):
        parse_compiled_tree(json.dumps(nested), area=AREA, classes=DIGITS)


@pytest.mark.parametrize("change", [
    lambda nodes: nodes.pop(),
    lambda nodes: nodes.append(nodes[1]),
    lambda nodes: nodes.append({"node_id": "r.y", "kind": "leaf", "label": "5"}),
    lambda nodes: nodes[0].update(default_branch="0"),
    lambda nodes: nodes[0].update(options="0123456789"),
    lambda nodes: nodes[0].update(options=list(DIGITS[::-1])),
    lambda nodes: nodes[0].update(question_id=question_id(ROOT)),
    lambda nodes: nodes[1].update(options=list(DIGITS)),
    lambda nodes: nodes[1].update(label="2"),
])
def test_reject_malformed_digit_tree(change):
    payload = direct().to_dict()
    change(payload["nodes"])
    with pytest.raises(ValueError):
        DecisionTree.from_dict(payload)


def test_enforce_digit_inventory_and_binary_refinements():
    with pytest.raises(ValueError):
        DecisionTree.digit_root(area=AREA, classes=DIGITS[:-1], question=ROOT)
    with pytest.raises(ValueError):
        DecisionTree.digit_root(area=AREA, classes=DIGITS, question="  ")
    nested = tree_to_nested(direct())
    with pytest.raises(ValueError, match="leaves"):
        tree_from_nested(nested, area=AREA, classes=DIGITS, max_leaves=9)
    nested["children"]["2"] = tree_to_nested(direct())
    with pytest.raises(ValueError, match="root"):
        tree_from_nested(nested, area=AREA, classes=DIGITS)
    del nested["children"]["2"]
    with pytest.raises(ValueError):
        tree_from_nested(nested, area=AREA, classes=DIGITS)
