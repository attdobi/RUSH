"""Drafter quality: separation, screen, hit rate and the tried table (no model call)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.tree import drafter_quality as dq  # noqa: E402

POS = "gen_ai"


def test_candidate_quality_reads_separation_from_branch_counts() -> None:
    # The kept "thin bright outline" question of the real 20 December run.
    q = dq.candidate_quality({"gen_ai": 33, "not_gen_ai": 23}, {"gen_ai": 19, "not_gen_ai": 60},
                             positive_class=POS, router_agreement=0.5263)
    assert q["separation"] == round(33 / 52 - 23 / 83, 4)
    assert q["n_yes"] == 56
    assert dq.screen(q) is not None and "agree" in dq.screen(q)
    assert not dq.is_hit(q)
    # No positive class (MNIST): the best one-digit-against-the-rest separation.
    m = dq.candidate_quality({"3": 5}, {"8": 5}, positive_class=None, router_agreement=1.0)
    assert m["separation"] == 1.0 and m["separation_class"] == "3" and dq.is_hit(m)
    loops = dq.candidate_quality({"0": 4, "8": 4, "1": 1}, {"1": 3, "7": 4, "8": 1},
                                 positive_class=None, router_agreement=0.9)
    # Never yes on 7 beats always yes on 0: |0 - 9/13| > 1 - 5/13.
    assert loops["separation_class"] == "7" and loops["separation"] == round(-9 / 13, 4)
    assert dq.candidate_quality({"3": 5}, {"3": 2}, positive_class=None,
                                router_agreement=1.0)["separation"] is None
    # One side empty: separation unknown.
    assert dq.candidate_quality({"gen_ai": 4}, {"gen_ai": 2}, positive_class=POS,
                                router_agreement=None)["separation"] is None


def test_screen_needs_yes_answers_and_agreement() -> None:
    few = {"n_yes": 9, "router_agreement": 0.95}
    assert "fewer than 10" in dq.screen(few)
    assert dq.screen(few, min_yes=5) is None
    shaky = {"n_yes": 30, "router_agreement": 0.6}
    assert "under 0.7" in dq.screen(shaky)
    assert dq.screen({"n_yes": 30, "router_agreement": None}) is None


def test_hit_rate_and_tried_table() -> None:
    rows = [
        {"separation": 0.3, "router_agreement": 0.9},
        {"separation": -0.25, "router_agreement": 0.85},   # separates the other way: a hit
        {"separation": 0.1, "router_agreement": 0.95},
        {"separation": 0.4, "router_agreement": 0.5},
        {"separation": None, "router_agreement": None},
    ]
    hr = dq.hit_rate(rows)
    assert hr["n_candidates"] == 5 and hr["n_hits"] == 2 and hr["hit_rate"] == 0.4
    assert hr["median_abs_separation"] == 0.275 and hr["min_router_agreement"] == 0.5
    assert dq.hit_rate([])["hit_rate"] is None

    table = dq.tried_table([
        {"question": "Is text garbled?", "cycle_k": 1, "separation": 0.1, "outcome": "rejected"},
        {"question": "Are hands odd?", "cycle_k": 1, "separation": 0.2, "outcome": "rejected"},
        {"question": "Is text garbled?", "cycle_k": 2, "separation": 0.3, "outcome": "kept"},
    ], limit=5)
    assert [r["question"] for r in table] == ["Are hands odd?", "Is text garbled?"]
    assert table[-1]["outcome"] == "kept" and table[-1]["cycle_k"] == 2
    assert len(dq.tried_table([{"question": f"q{i}?"} for i in range(30)], limit=4)) == 4


def test_gate_context_and_guidance_name_the_rule() -> None:
    ctx = dq.gate_context(rule_text="Hard rule ...", recall=0.6, fpr=0.1, recall_tol=0.03,
                          fpr_tol=0.03, n_gate=200)
    assert ctx["current_fpr"] == 0.1 and ctx["validation_images"] == 200
    text = dq.DRAFTER_FEEDBACK_GUIDANCE
    assert "false positive" in text and "tried_questions" in text and "contrast_pairs" in text


def test_format_cues_are_named_and_the_tree_parser_can_refuse_them() -> None:
    import json

    from pipeline.tree.drafter import parse_candidates
    from pipeline.tree.model import DecisionTree

    # The 20 December tree run on gate200 drafted this one (recall 0.07 -> 0.87,
    # FPR 0.00 -> 0.41 at the gate).
    assert dq.format_cue_reason("Are the image's width and height equal?")
    assert dq.format_cue_reason("Is there visible JPEG compression blocking?")
    assert dq.format_cue_reason("Are the hands deformed?") is None
    tree = DecisionTree.stump(area="Generative_AI", classes=("gen_ai", "not_gen_ai"),
                              label="not_gen_ai")
    raw = json.dumps({"candidates": [{"question": "Is the image resolution low?"},
                                     {"question": "Do shadows fall two ways?"}]})
    ok, rejected = parse_candidates(raw, tree=tree, leaf_id="r", max_candidates=3,
                                    reject_format_cues=True)
    assert [c.question for c in ok] == ["Do shadows fall two ways?"]
    assert "image file" in rejected[0]["reason"]
    ok_all, _ = parse_candidates(raw, tree=tree, leaf_id="r", max_candidates=3)
    assert len(ok_all) == 2


def test_report_script_reads_tree_and_boost_runs(tmp_path) -> None:
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import drafter_quality_report as rep

    good = {"counts_yes": {"gen_ai": 18, "not_gen_ai": 2},
            "counts_no": {"gen_ai": 2, "not_gen_ai": 18}, "router_agreement": 0.9}
    weak = {"counts_yes": {"gen_ai": 5, "not_gen_ai": 4},
            "counts_no": {"gen_ai": 15, "not_gen_ai": 16}, "router_agreement": 0.6}
    tree_run = tmp_path / "texp-a"
    tree_run.mkdir()
    (tree_run / "experiment.json").write_text(json.dumps({"cycles": [
        {"k": 1, "splits": [{"leaf_id": "r", "status": "accepted",
                             "chosen": {"question": "Do shadows fall two ways?"},
                             "candidates": [
                                 {"question": "Do shadows fall two ways?", **good},
                                 {"question": "Is the image resolution low?", **weak}]}]},
    ]}))
    out = rep.report(tree_run, positive_class="gen_ai", min_yes=10, min_agreement=0.7)
    assert out["hit_rate"]["n_hits"] == 1 and out["hit_rate"]["n_candidates"] == 2
    first, second = out["candidates"]
    assert first["kept"] and first["hit"] and not first["screen"]
    assert not second["kept"] and second["screen"] and second["format_cue"]
    assert out["n_screened_out"] == 1 and out["n_format_cues"] == 1

    boost_run = tmp_path / "bexp-a"
    boost_run.mkdir()
    (boost_run / "experiment.json").write_text(json.dumps({
        "policy_kind": "boosted_trees", "cycles": [
            {"k": 1, "round": {"status": "skipped",
                               "learned": [{"questions": ["Do shadows fall two ways?"]}],
                               "growth": {"candidates": [
                                   {"question": "Do shadows fall two ways?", **good}]}}},
            {"k": 2, "round": {"status": "accepted",
                               "learned": [{"questions": ["Are hands odd?"]}],
                               "growth": {"candidates": [
                                   {"question": "Are hands odd?", **good},
                                   {"question": "Is it a cat?", **weak}]}}}]}))
    out = rep.report(boost_run, positive_class="gen_ai", min_yes=10, min_agreement=0.7)
    assert [r["kept"] for r in out["candidates"]] == [False, True, False]
    assert out["hit_rate"]["n_hits"] == 2
    assert rep.main([str(tree_run), str(boost_run), "--json"]) == 0
    assert rep.main([str(tmp_path / "missing")]) == 2
