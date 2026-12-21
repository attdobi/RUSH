"""The decision-tree policy model: deterministic decisions, local growth."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from pipeline.manifest import load_policy_markdown
from pipeline.tree.model import (
    NO,
    UNKNOWN,
    YES,
    DecisionTree,
    child_id,
    depth_of,
    normalize_answer,
    parent_id,
    question_id,
)

CLASSES = ("gen_ai", "not_gen_ai")
Q1 = "Is any visible text garbled?"
Q2 = "Does a hand show six fingers?"
Q3 = "Is there visible sensor noise in flat areas?"


def _tree() -> DecisionTree:
    stump = DecisionTree.stump(area="Generative_AI", classes=CLASSES, label="not_gen_ai")
    t1 = stump.split_leaf("r", question=Q1, yes_label="gen_ai", no_label="not_gen_ai")
    return t1.split_leaf("r.n", question=Q2, yes_label="gen_ai", no_label="not_gen_ai",
                         default_branch=NO, version="t2")


def test_ids_are_path_shaped() -> None:
    assert child_id("r", YES) == "r.y" and child_id("r.y", NO) == "r.y.n"
    assert parent_id("r.y.n") == "r.y" and parent_id("r") is None
    assert depth_of("r") == 0 and depth_of("r.n.y") == 2
    with pytest.raises(ValueError):
        child_id("r", "maybe")


def test_question_id_ignores_case_and_spacing() -> None:
    assert question_id("Is  any visible TEXT garbled?") == question_id(Q1)
    assert question_id(Q1) != question_id(Q2)
    assert question_id(Q1).startswith("q_") and len(question_id(Q1)) == 14


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(True, YES), (False, NO), ("Yes", YES), (" no ", NO), ("y", YES), ("0", NO),
     (None, UNKNOWN), ("maybe", UNKNOWN), ("", UNKNOWN)],
)
def test_normalize_answer(raw: object, expected: str) -> None:
    assert normalize_answer(raw) == expected


def test_stump_decides_without_questions() -> None:
    stump = DecisionTree.stump(area="Generative_AI", classes=CLASSES, label="gen_ai")
    decision = stump.decide({})
    assert (decision.label, decision.leaf_id, decision.path) == ("gen_ai", "r", ())
    assert stump.n_leaves == 1 and stump.n_questions == 0 and stump.max_depth == 0


def test_decide_follows_answers() -> None:
    tree = _tree()
    q1, q2 = question_id(Q1), question_id(Q2)
    assert tree.decide({q1: YES}).leaf_id == "r.y"
    assert tree.decide({q1: NO, q2: YES}).label == "gen_ai"
    final = tree.decide({q1: NO, q2: NO})
    assert (final.label, final.leaf_id, final.depth) == ("not_gen_ai", "r.n.n", 2)
    assert [step.branch for step in final.path] == [NO, NO]


def test_decision_is_a_pure_function_of_the_answers() -> None:
    """The determinism claim: same answers in, same decision out, every time,
    including across a save/load round trip."""
    tree = _tree()
    reloaded = DecisionTree.from_dict(json.loads(json.dumps(tree.to_dict())))
    q1, q2 = question_id(Q1), question_id(Q2)
    for a1, a2 in itertools.product((YES, NO, UNKNOWN), repeat=2):
        answers = {q1: a1, q2: a2}
        first = tree.decide(answers)
        assert all(tree.decide(dict(answers)) == first for _ in range(5))
        assert reloaded.decide(answers) == first
    assert reloaded.fingerprint() == tree.fingerprint()


def test_unknown_or_missing_answers_take_the_default_branch() -> None:
    tree = _tree()
    q1 = question_id(Q1)
    missing = tree.decide({})
    assert missing.leaf_id == "r.n.n" and missing.n_defaulted == 2
    partly = tree.decide({q1: "unknown", question_id(Q2): YES})
    assert partly.leaf_id == "r.n.y" and partly.path[0].defaulted and not partly.path[1].defaulted


def test_next_question_walks_the_path_lazily() -> None:
    tree = _tree()
    q1, q2 = question_id(Q1), question_id(Q2)
    assert tree.next_question({}).question_id == q1
    assert tree.next_question({q1: YES}) is None            # leaf reached, q2 never needed
    assert tree.next_question({q1: NO}).question_id == q2
    assert tree.next_question({q1: UNKNOWN}).question_id == q2  # unknown counts as answered
    assert tree.next_question({q1: NO, q2: NO}) is None


def test_split_is_local_and_never_mutates() -> None:
    """Splitting one leaf only changes decisions that stopped at that leaf."""
    tree = _tree()
    before = tree.fingerprint()
    grown = tree.split_leaf("r.y", question=Q3, yes_label="not_gen_ai", no_label="gen_ai")
    assert tree.fingerprint() == before and "r.y.y" not in tree.nodes
    q1, q2, q3 = question_id(Q1), question_id(Q2), question_id(Q3)
    for a1, a2, a3 in itertools.product((YES, NO), repeat=3):
        answers = {q1: a1, q2: a2, q3: a3}
        old, new = tree.decide(answers), grown.decide(answers)
        if old.leaf_id == "r.y":
            assert new.leaf_id.startswith("r.y.")
            assert new.path[: len(old.path)] == old.path     # old path is a prefix
        else:
            assert new == old


def test_split_rejects_bad_requests() -> None:
    tree = _tree()
    with pytest.raises(ValueError, match="not a leaf"):
        tree.split_leaf("r", question=Q3, yes_label="gen_ai", no_label="not_gen_ai")
    with pytest.raises(ValueError, match="already asked"):
        tree.split_leaf("r.n.y", question=Q1.upper(), yes_label="gen_ai", no_label="not_gen_ai")
    with pytest.raises(ValueError, match="outside"):
        tree.split_leaf("r.y", question=Q3, yes_label="cat", no_label="gen_ai")
    with pytest.raises(ValueError, match="non-empty"):
        tree.split_leaf("r.y", question="  ", yes_label="gen_ai", no_label="not_gen_ai")
    with pytest.raises(KeyError):
        tree.split_leaf("r.y.y.y", question=Q3, yes_label="gen_ai", no_label="not_gen_ai")


def test_collapse_restores_the_leaf() -> None:
    tree = _tree()
    pruned = tree.collapse("r.n")
    assert pruned.n_leaves == 2 and pruned.node("r.n").is_leaf
    assert pruned.node("r.n").label == "not_gen_ai"
    assert pruned.decide({question_id(Q1): NO}).leaf_id == "r.n"


def test_validate_catches_broken_trees() -> None:
    payload = _tree().to_dict()
    payload["nodes"] = [n for n in payload["nodes"] if n["node_id"] != "r.n.y"]
    with pytest.raises(ValueError, match="missing its yes child"):
        DecisionTree.from_dict(payload)
    with pytest.raises(ValueError, match="schema"):
        DecisionTree.from_dict({"schema": "nope"})


def test_fingerprint_tracks_decisions_not_bookkeeping() -> None:
    tree = _tree()
    same = tree.copy()
    same.version = "renamed"
    same.nodes["r"].stats["n"] = 99
    assert same.fingerprint() == tree.fingerprint()
    relabeled = tree.collapse("r.n", label="gen_ai")
    assert relabeled.fingerprint() != tree.fingerprint()


def test_policy_dir_is_readable_by_the_labeling_runner(tmp_path: Path) -> None:
    """Document mode: the rendered tree is a valid --policy-dir bundle."""
    tree = _tree()
    out = tree.write_policy_dir(tmp_path / "policy")
    assert DecisionTree.load(out / "tree.json").fingerprint() == tree.fingerprint()
    bundle = load_policy_markdown(out)
    assert Q1 in bundle and Q2 in bundle and "`r.n.n`" in bundle
    assert tree.render_markdown() == tree.render_markdown()  # byte-stable
    assert tree.fingerprint() in bundle
