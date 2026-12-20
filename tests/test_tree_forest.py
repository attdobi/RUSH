"""Many trees, merged (pipeline/tree/forest.py, scripts/run_tree_forest.py).

Attila, 2026-12-20 18:03 UTC: "Run it, test it, document". Nothing here
calls a model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.tree import forest
from pipeline.tree.model import NO, YES, DecisionTree, question_id

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("gen_ai", "not_gen_ai")
Q_TEXT = "Is any visible text garbled?"
Q_SAME = "Are letters in the image malformed?"
Q_INV = "Is every visible letter well formed?"
Q_NOISE = "Is there a cloud in the sky?"


def _world(n: int = 30):
    """n AI and n real images, two judges; Q_TEXT and Q_SAME answer from the
    label, Q_INV the opposite, Q_NOISE alternates."""
    truth = {**{f"p{i}": "gen_ai" for i in range(n)},
             **{f"n{i}": "not_gen_ai" for i in range(n)}}
    ids = {t: question_id(t) for t in (Q_TEXT, Q_SAME, Q_INV, Q_NOISE)}
    answers = {}
    for k, (image_id, cls) in enumerate(sorted(truth.items())):
        pos = cls == "gen_ai"
        for model in ("a", "b"):
            answers[(image_id, model)] = {
                ids[Q_TEXT]: YES if pos else NO,
                ids[Q_SAME]: YES if pos else NO,
                ids[Q_INV]: NO if pos else YES,
                ids[Q_NOISE]: YES if k % 2 else NO,
            }
    return truth, ids, answers


def _tree(question: str, version: str = "t1") -> DecisionTree:
    stump = DecisionTree.stump(area="Generative_AI", classes=CLASSES, label="not_gen_ai")
    return stump.split_leaf("r", question=question, yes_label="gen_ai", no_label="not_gen_ai",
                            version=version)


def test_rules_are_grouped_by_answers_not_words() -> None:
    truth, ids, answers = _world()
    rule_of, pairs = forest.equivalence_clusters(list(ids.values()), answers)
    assert rule_of[ids[Q_TEXT]]["rule"] == rule_of[ids[Q_SAME]]["rule"]
    assert rule_of[ids[Q_INV]]["rule"] == rule_of[ids[Q_TEXT]]["rule"]
    assert rule_of[ids[Q_INV]]["sign"] == -rule_of[ids[Q_TEXT]]["sign"]
    assert rule_of[ids[Q_NOISE]]["rule"] != rule_of[ids[Q_TEXT]]["rule"]
    assert any(p["agreement"] == 0.0 for p in pairs)     # the inverted pair


def test_convergence_counts_shared_rules_paths_and_roots() -> None:
    truth, ids, answers = _world()
    trees = {"t1": _tree(Q_TEXT), "t2": _tree(Q_SAME), "t3": _tree(Q_NOISE)}
    # An inverted question: yes means real, so its children swap labels.
    stump = DecisionTree.stump(area="Generative_AI", classes=CLASSES, label="not_gen_ai")
    trees["t4"] = stump.split_leaf("r", question=Q_INV, yes_label="not_gen_ai",
                                   no_label="gen_ai")
    rule_of, _ = forest.equivalence_clusters(list(ids.values()), answers)
    decisions = {n: forest.decide(t, sorted(truth), ["a", "b"], truth, answers)
                 for n, t in trees.items()}
    conv = forest.convergence(trees, decisions, rule_of)
    pair = {(r["a"], r["b"]): r for r in conv["pairs"]}
    assert pair[("t1", "t2")]["rule_jaccard"] == 1.0
    assert pair[("t1", "t2")]["path_agreement"] == 1.0
    assert pair[("t1", "t4")]["path_agreement"] == 1.0      # inverted wording, same path
    assert pair[("t1", "t4")]["decision_agreement"] == 1.0
    assert pair[("t1", "t3")]["rule_jaccard"] == 0.0 and not pair[("t1", "t3")]["same_root_rule"]
    assert conv["n_rules"] == 2 and conv["recurring_question_share"] == 0.75


def test_fit_tree_finds_the_separating_question_and_scores_it() -> None:
    truth, ids, answers = _world()
    questions = {ids[Q_NOISE]: Q_NOISE, ids[Q_TEXT]: Q_TEXT}
    tree, log = forest.fit_tree(questions, sorted(truth), ["a", "b"], truth, answers,
                                area="Generative_AI", classes=CLASSES, max_depth=2,
                                max_leaves=4, min_leaf=2, permutations=200)
    assert tree.node("r").question == Q_TEXT and log[0]["question"] == Q_TEXT
    decisions = forest.decide(tree, sorted(truth), ["a", "b"], truth, answers)
    sc = forest.score(decisions, truth, task=GENAI_BINARY)
    assert sc["accuracy"] == 1.0 and sc["recall"] == 1.0 and sc["fpr"] == 0.0
    weak = forest.decide(_tree(Q_NOISE), sorted(truth), ["a", "b"], truth, answers)
    verdict = forest.gate_verdict(decisions, weak, truth, task=GENAI_BINARY)
    assert verdict["pass"] and verdict["recall_after"] == 1.0
    assert not forest.gate_verdict(weak, decisions, truth, task=GENAI_BINARY)["pass"]


def test_merge_replies_are_checked() -> None:
    questions = {question_id(Q_TEXT): Q_TEXT, question_id(Q_NOISE): Q_NOISE}
    kw = dict(questions=questions, area="Generative_AI", classes=CLASSES, max_depth=1,
              max_leaves=2)
    good = {"tree": {"question_id": question_id(Q_TEXT), "yes": {"label": "gen_ai"},
                     "no": {"label": "not_gen_ai"}}, "rationale": "shared rule"}
    tree, why = forest.parse_merge("```json\n" + json.dumps(good) + "\n```", **kw)
    assert tree.node("r").question == Q_TEXT and why == "shared rule"
    with pytest.raises(ValueError, match="not in the table"):
        forest.parse_merge(json.dumps({"tree": {"question_id": "q_x", "yes": {"label": "gen_ai"},
                                                "no": {"label": "gen_ai"}}}), **kw)
    with pytest.raises(ValueError, match="unknown label"):
        forest.parse_merge(json.dumps({"tree": {"label": "cat"}}), **kw)
    deep = {"tree": {"question_id": question_id(Q_TEXT),
                     "yes": {"question_id": question_id(Q_NOISE), "yes": {"label": "gen_ai"},
                             "no": {"label": "gen_ai"}},
                     "no": {"label": "not_gen_ai"}}}
    with pytest.raises(ValueError, match="deeper"):
        forest.parse_merge(json.dumps(deep), **kw)
    msgs = forest.merge_messages({"t1": _tree(Q_TEXT)}, [{"question_id": "x"}],
                                 classes=CLASSES, max_depth=3, max_leaves=4)
    assert "At most 3 questions" in msgs[0]["content"]
    assert json.loads(msgs[1]["content"])["trees"][0]["name"] == "t1"


def _forest_args(tmp_path: Path, *extra: str) -> list[str]:
    plan = ROOT / "data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json"
    if not plan.is_file():
        pytest.skip("MNIST split plan not in this checkout")
    return ["--trees", "2", "--forest-id", "fexp-test", "--forest-root", str(tmp_path),
            *extra, "--area", "MNIST_Digits",
            "--models", "openai/gpt-6-luna-low,google/gemini-3.1-flash-lite",
            "--split-plan", str(plan), "--drafter-model", "openai/gpt-6.3-astra-medium",
            "--k-max", "2", "--batch-n", "20", "--candidate-batching", "per_image",
            "--candidates", "4", "--simulate-accuracy", "0.9"]


def _script():
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_tree_forest

    return run_tree_forest


def test_forest_runs_offline_end_to_end_and_resumes(tmp_path: Path, capsys) -> None:
    rtf = _script()
    assert rtf.main(_forest_args(tmp_path)) == 0
    out = tmp_path / "fexp-test"
    record = json.loads((out / "forest.json").read_text())
    assert record["status"] == "completed" and len(record["runs"]) == 2
    assert set(record["trees"]) == {"t1", "t2"}
    assert {"convergence", "merges", "questions", "readout"} <= set(record)
    assert record["merges"]["fit"]["gate_vs_best"]["reason"] is not None
    assert "scores" in record["merges"]["llm"]                # the offline fake merge
    assert (out / "merge.fit.json").is_file() and (out / "merge.llm.json").is_file()
    assert record["runs"][0]["seed"] != record["runs"][1]["seed"]
    # Facts a reader needs without tree_args; the plan by file name only.
    assert record["area"] == "MNIST_Digits" and len(record["classes"]) == 10
    assert record["models"] == ["openai/gpt-6-luna-low", "google/gemini-3.1-flash-lite"]
    assert record["split_plan"] == "MNIST_Digits.seed42.fit100.gate100.val200.json"
    assert record["k_max"] == 2
    # A second call keeps both trees and grows nothing.
    capsys.readouterr()
    assert rtf.main(_forest_args(tmp_path, "--readout-only")) == 0
    assert capsys.readouterr().out.count("kept from an earlier call") == 2


def test_forest_refuses_per_tree_overrides_and_a_live_run_without_a_cap(tmp_path) -> None:
    rtf = _script()
    with pytest.raises(SystemExit):
        rtf.parse_args(["--trees", "2", "--seed", "3"])
    assert rtf.main(_forest_args(tmp_path, "--forest-id", "x") + [
        "--live", "--allow-spend"]) == 2


def test_forest_estimate(tmp_path: Path, capsys) -> None:
    rtf = _script()
    assert rtf.main(_forest_args(tmp_path, "--estimate")) == 0
    est = json.loads(capsys.readouterr().out)
    assert est["trees"] == 2 and est["readout"]["questions_assumed"] == 4
    assert est["total_cost_usd_assumed"] > 0


def test_forest_json_says_growing_after_each_tree(tmp_path: Path, monkeypatch) -> None:
    rtf = _script()
    seen: list[tuple[str, int]] = []
    real_grow = rtf.grow

    def spy(args, rest, forest_dir, live, on_tree=None):
        def note(rows):
            on_tree(rows)
            rec = json.loads((forest_dir / "forest.json").read_text())
            seen.append((rec["status"], len(rec["runs"])))
        return real_grow(args, rest, forest_dir, live, on_tree=note)

    monkeypatch.setattr(rtf, "grow", spy)
    assert rtf.main(_forest_args(tmp_path)) == 0
    assert seen == [("growing", 1), ("growing", 2)]
