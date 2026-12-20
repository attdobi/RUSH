"""Node purity (pipeline.experiment.purity) and its use in both growth loops.

Offline only: hand-built evidence, misalignment records and trees.
"""
from __future__ import annotations

import json
import math

import pytest

from pipeline import experiment as exp
from pipeline.experiment import purity
from pipeline.experiment.purity import Evidence
from pipeline.tree import growth
from pipeline.tree.model import DecisionTree

CLASSES = ("gen_ai", "not_gen_ai")
POS = "gen_ai"


def _ev(i: int, truth: str, decision: str, model: str = "m1", p: float | None = None) -> Evidence:
    return Evidence(image_id=f"img{i}", model_id=model, truth=truth, decision=decision,
                    p_positive=p)


def test_gini_entropy_and_split_potential_by_hand() -> None:
    counts = {"gen_ai": 8, "not_gen_ai": 2}
    assert purity.gini(counts) == pytest.approx(1 - 0.64 - 0.04)
    assert purity.entropy(counts) == pytest.approx(-(0.8 * math.log2(0.8) + 0.2 * math.log2(0.2)))
    truths = ["gen_ai"] * 8 + ["not_gen_ai"] * 2
    assert purity.split_potential(truths, positive_class=POS) == pytest.approx(10 * 0.32)
    # fp_cost 2: the two negatives weigh 4 -> W = 12, p = (8/12, 4/12)
    w = purity.split_potential(truths, positive_class=POS, fp_cost=2.0)
    assert w == pytest.approx(12 * (1 - (8 / 12) ** 2 - (4 / 12) ** 2))
    assert purity.split_potential(["gen_ai"] * 5, positive_class=POS) == 0.0


def test_node_purity_binary_rates_and_hint() -> None:
    rows = ([_ev(i, POS, POS) for i in range(6)]            # 6 TP
            + [_ev(10 + i, POS, "not_gen_ai") for i in range(2)]   # 2 FN
            + [_ev(20 + i, "not_gen_ai", POS) for i in range(3)]   # 3 FP
            + [_ev(30 + i, "not_gen_ai", "not_gen_ai") for i in range(9)])  # 9 TN
    rec = purity.node_purity(rows, classes=CLASSES, positive_class=POS)
    d = rec["decisions"]
    assert (d["tp"], d["fn"], d["fp"], d["tn"]) == (6, 2, 3, 9)
    assert d["recall"] == pytest.approx(0.75)
    assert d["fpr"] == pytest.approx(0.25)
    assert d["precision"] == pytest.approx(6 / 9, abs=1e-6)
    assert d["accuracy"] == pytest.approx(15 / 20)
    assert rec["errors"] == 5 and rec["error_mass"] == 5
    assert rec["class_counts"] == {"gen_ai": 8, "not_gen_ai": 12}
    assert rec["hint"] == "split"          # mixed node, both kinds of error
    heavy = purity.node_purity(rows, classes=CLASSES, positive_class=POS, fp_cost=3.0)
    assert heavy["error_mass"] == 2 + 3 * 3


def test_action_hints_narrow_broaden_keep() -> None:
    fp_only = [_ev(i, "not_gen_ai", POS) for i in range(4)] + [_ev(9, POS, POS)]
    assert purity.node_purity(fp_only, classes=CLASSES, positive_class=POS)["hint"] == "narrow"
    # A node that mostly decides positive but still misses some: broaden it.
    misses = [_ev(i, POS, POS) for i in range(5)] + [_ev(9, POS, "not_gen_ai")]
    assert purity.node_purity(misses, classes=CLASSES, positive_class=POS)["hint"] == "broaden"
    # A negative node where positives hide (the "authentic photo" default):
    # carve them out.
    hiding = ([_ev(i, "not_gen_ai", "not_gen_ai") for i in range(8)]
              + [_ev(20 + i, POS, "not_gen_ai") for i in range(4)])
    assert purity.node_purity(hiding, classes=CLASSES, positive_class=POS)["hint"] == "split"
    clean = [_ev(i, POS, POS) for i in range(3)]
    assert purity.node_purity(clean, classes=CLASSES, positive_class=POS)["hint"] == "keep"


def test_multiclass_node_uses_macro_rates() -> None:
    rows = [Evidence("a", "m", "1", "1"), Evidence("b", "m", "7", "1"),
            Evidence("c", "m", "7", "7"), Evidence("d", "m", "1", "1")]
    rec = purity.node_purity(rows, classes=tuple(str(i) for i in range(10)))
    assert rec["decisions"]["accuracy"] == pytest.approx(0.75)
    assert rec["decisions"]["averaging"].startswith("macro")
    assert rec["hint"] == "split"


def test_gradient_sums_when_soft_scores_exist() -> None:
    rows = [_ev(0, POS, POS, p=0.9), _ev(1, "not_gen_ai", POS, p=0.8)]
    rec = purity.node_purity(rows, classes=CLASSES, positive_class=POS)
    g = rec["gradient"]
    assert g["G"] == pytest.approx((0.9 - 1) + (0.8 - 0))
    assert g["H"] == pytest.approx(0.9 * 0.1 + 0.8 * 0.2)


# ---------------------------------------------------------------------------
# Knowledge-graph nodes


def _record(image_id: str, truth: str, votes: list[tuple[str, str, list[str], float]],
            mis_type: str | None = None) -> dict:
    out = {
        "image_id": image_id, "sme_truth": truth,
        "votes": [{"labeler_id": m, "label": label, "l2_label": cites[0],
                   "policy_citations": cites, "confidence": conf}
                  for m, label, cites, conf in votes],
    }
    labels = {v["label"] for v in out["votes"]}
    out["misalignment_type"] = mis_type or (
        "all_agree" if labels == {truth} else "all_disagree")
    return out


def _graph_records() -> list[dict]:
    # GA.eyes fires for both classes and both judges err on the real ones.
    recs = []
    for i in range(4):
        recs.append(_record(f"ai{i}", POS, [("m1", POS, ["GA.eyes"], 0.9),
                                            ("m2", POS, ["GA.eyes"], 0.8)]))
    for i in range(3):
        recs.append(_record(f"real{i}", "not_gen_ai", [("m1", POS, ["GA.eyes"], 0.7),
                                                       ("m2", POS, ["GA.eyes"], 0.6)]))
    # GA.text: one judge's quirk only.
    recs.append(_record("ai9", POS, [("m1", "not_gen_ai", ["GA.text"], 0.6),
                                     ("m2", POS, ["GA.text"], 0.9)], "split_disagree"))
    # GA.photo: clean.
    for i in range(3):
        recs.append(_record(f"photo{i}", "not_gen_ai",
                            [("m1", "not_gen_ai", ["GA.photo"], 0.9),
                             ("m2", "not_gen_ai", ["GA.photo"], 0.9)]))
    return recs


def test_graph_node_purity_from_citations() -> None:
    table = purity.graph_node_purity(_graph_records(), classes=CLASSES, positive_class=POS)
    eyes = table["GA.eyes"]
    assert eyes["class_counts"] == {"gen_ai": 8, "not_gen_ai": 6}   # samples = votes
    assert eyes["n_images"] == 7 and eyes["n_models_wrong"] == 2
    assert eyes["decisions"]["fpr"] == pytest.approx(1.0)
    assert eyes["decisions"]["recall"] == pytest.approx(1.0)
    assert eyes["hint"] == "narrow"
    assert table["GA.photo"]["errors"] == 0 and table["GA.photo"]["hint"] == "keep"
    only = purity.graph_node_purity(_graph_records(), classes=CLASSES, positive_class=POS,
                                    image_ids=["photo0"])
    assert set(only) == {"GA.photo"}


def test_graph_growth_target_is_model_agnostic_with_fallback() -> None:
    table = purity.graph_node_purity(_graph_records(), classes=CLASSES, positive_class=POS)
    target = purity.graph_growth_target(table)
    assert target["node"] == "GA.eyes" and not target["single_judge_fallback"]
    assert target["purity"]["decisions"]["fp"] == 6
    # Without GA.eyes only a single-judge node is left: fallback, flagged.
    target = purity.graph_growth_target(table, exclude=["GA.eyes"])
    assert target["node"] == "GA.text" and target["single_judge_fallback"]
    assert purity.graph_growth_target({"GA.photo": table["GA.photo"]}) is None
    rows = purity.compact_purity_table(table)
    assert rows[0]["node"] == "GA.eyes" and rows[-1]["errors"] == 0


def test_impurity_focus_anchors_come_from_the_target_node() -> None:
    recs = _graph_records()
    recs.append(_record("other", POS, [("m1", "not_gen_ai", ["GA.misc"], 0.99),
                                       ("m2", "not_gen_ai", ["GA.misc"], 0.99)]))
    picked = exp.select_anchors(recs, seed=1, k=1, max_anchors=3, strategy="impurity_focus",
                                focus_nodes=frozenset({"GA.eyes"}))
    assert [r["image_id"] for r in picked] == ["real0", "real1", "real2"]
    # The confident miss elsewhere would lead under plain top_gradient.
    top = exp.select_anchors(recs, seed=1, k=1, max_anchors=1, strategy="top_gradient")
    assert top[0]["image_id"] == "other"
    aligned = exp.select_aligned_anchors(recs, seed=1, k=1, max_aligned=2,
                                         focus_nodes=frozenset({"GA.eyes"}))
    assert {r["image_id"] for r in aligned} <= {f"ai{i}" for i in range(4)}


def test_drafter_packet_unchanged_without_growth_target() -> None:
    kwargs = dict(policy_markdown="# p", base_version="v0.1", area="Generative_AI",
                  anchors=[], max_changes=1, k=1)
    plain = exp.build_drafter_messages(**kwargs)
    assert exp.GROWTH_TARGET_GUIDANCE not in plain[0]["content"]
    assert "growth_target" not in json.loads(plain[1]["content"])
    target = {"node": "GA.eyes", "hint": "narrow"}
    grown = exp.build_drafter_messages(**kwargs, growth_target=target)
    assert grown[0]["content"].endswith(exp.GROWTH_TARGET_GUIDANCE)
    assert json.loads(grown[1]["content"])["growth_target"] == target
    assert grown[0]["content"].startswith(plain[0]["content"])
    # With the drafter feedback of PR 7 too: feedback guidance first, then the target.
    both = exp.build_drafter_messages(**kwargs, growth_target=target,
                                      error_mix={"misaligned_by_truth": {"gen_ai": 3}})
    system = both[0]["content"]
    assert system.index(exp.DRAFTER_FEEDBACK_GUIDANCE) < system.index(exp.GROWTH_TARGET_GUIDANCE)
    payload = json.loads(both[1]["content"])
    assert payload["growth_target"] == target and "error_mix" in payload


# ---------------------------------------------------------------------------
# Tree nodes


def _tree() -> DecisionTree:
    t = DecisionTree.stump(area="Generative_AI", classes=CLASSES, label=POS)
    t = t.split_leaf("r", question="Is any text garbled?", yes_label=POS,
                     no_label="not_gen_ai")
    return t.split_leaf("r.n", question="Are the hands odd?", yes_label=POS,
                        no_label="not_gen_ai")


def test_select_leaf_impurity_prefers_the_mixed_leaf() -> None:
    t = _tree()
    S = growth.Sample
    # r.y: 8 AI + 2 real (2 errors, gini mass 3.2); r.n.n: 3 AI + 3 real (3 errors, mass 3.0)
    by_leaf = {
        "r.y": [S(f"a{i}", "m", POS) for i in range(8)] + [S(f"b{i}", "m", "not_gen_ai")
                                                          for i in range(2)],
        "r.n.n": [S(f"c{i}", "m", POS) for i in range(3)] + [S(f"d{i}", "m", "not_gen_ai")
                                                            for i in range(3)],
    }
    common = dict(n_models=1, min_leaf=1, max_depth=4)
    assert growth.select_leaf(t, by_leaf, **common) == "r.n.n"
    assert growth.select_leaf(t, by_leaf, priority="impurity", positive_class=POS,
                              **common) == "r.y"
    with pytest.raises(ValueError):
        growth.leaf_priority_score([], POS, priority="nope")


def test_node_report_covers_every_node() -> None:
    t = _tree()
    answers = {
        ("x1", "m"): {t.node("r").question_id: "yes"},
        ("x2", "m"): {t.node("r").question_id: "no", t.node("r.n").question_id: "yes"},
        ("x3", "m"): {t.node("r").question_id: "no", t.node("r.n").question_id: "no"},
    }
    samples = [growth.Sample("x1", "m", POS), growth.Sample("x2", "m", "not_gen_ai"),
               growth.Sample("x3", "m", "not_gen_ai")]
    decisions = growth.route(t, samples, answers)
    rows = {r["node_id"]: r for r in growth.node_report(t, samples, decisions,
                                                        positive_class=POS)}
    assert set(rows) == set(t.nodes)
    assert rows["r"]["n_samples"] == 3 and rows["r"]["kind"] == "question"
    assert rows["r.n"]["decisions"]["fp"] == 1          # x2 went to r.n.y = gen_ai
    assert rows["r.n.y"]["priority_errors"] == 1
    assert rows["r.y"]["decisions"]["tp"] == 1 and rows["r.y"]["errors"] == 0
