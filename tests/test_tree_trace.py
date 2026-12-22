"""Decision traces, their aggregate and the escalation cascade. Offline only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from pipeline.tree import trace
from pipeline.tree.answers import Answer
from pipeline.tree.model import NO, UNKNOWN, YES, DecisionTree

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("gen_ai", "not_gen_ai")
Q_TEXT = "Is any visible text garbled?"
Q_HANDS = "Does a hand show six fingers?"


def _tree() -> DecisionTree:
    """r: garbled text? yes -> gen_ai; no -> r.n: six fingers? yes gen_ai, no not."""
    tree = DecisionTree.stump(area="Generative_AI", classes=CLASSES, label="not_gen_ai")
    tree = tree.split_leaf("r", question=Q_TEXT, yes_label="gen_ai", no_label="not_gen_ai",
                           version="t1")
    return tree.split_leaf("r.n", question=Q_HANDS, yes_label="gen_ai",
                           no_label="not_gen_ai", version="t2")


def _row(tree: DecisionTree, node_id: str, answer: str, p: float | None,
         cost: float = 0.001, model: str = "m1", image: str = "img") -> Answer:
    return Answer(image_id=image, image_key=image, question_id=str(tree.node(node_id).question_id),
                  model_id=model, answer=answer, probability=p, cost_usd=cost)


def _rows(tree: DecisionTree, *answers: tuple[str, str, float | None]) -> dict[str, Answer]:
    return {str(tree.node(n).question_id): _row(tree, n, a, p) for n, a, p in answers}


def test_trace_records_every_step_with_its_confidence() -> None:
    tree = _tree()
    rows = _rows(tree, ("r", NO, 0.1), ("r.n", YES, 0.7))
    t = trace.item_trace(tree, rows, image_id="img", model_id="m1", truth="gen_ai",
                         ask_scope="tree", role="validation")

    assert t["label"] == "gen_ai" and t["leaf_id"] == "r.n.y" and t["correct"] is True
    assert [s["node_id"] for s in t["path"]] == ["r", "r.n"]
    assert t["path"][0]["question"] == Q_TEXT
    assert t["path"][0]["branch_confidence"] == pytest.approx(0.9)
    assert t["path"][1]["branch_confidence"] == pytest.approx(0.7)
    assert t["path_confidence"] == pytest.approx(0.63)
    assert t["min_step_confidence"] == pytest.approx(0.7)
    # Soft: P(gen_ai) = 0.1 (r yes) + 0.9 * 0.7 (r.n yes) = 0.73.
    assert t["soft"]["complete"] is True
    assert t["soft"]["label_probs"] == {"gen_ai": pytest.approx(0.73),
                                        "not_gen_ai": pytest.approx(0.27)}
    assert t["soft"]["label"] == "gen_ai" and t["soft"]["confidence"] == pytest.approx(0.73)
    assert t["cost_usd"] == pytest.approx(0.002) and t["n_answers"] == 2


def test_soft_decision_can_overrule_a_weak_hard_path() -> None:
    tree = _tree()
    # Hard path: r=no (0.55 sure), r.n=no (0.6 sure) -> not_gen_ai with 0.33.
    rows = _rows(tree, ("r", NO, 0.45), ("r.n", NO, 0.4))
    t = trace.item_trace(tree, rows, image_id="img", model_id="m1", truth="gen_ai",
                         ask_scope="tree")
    assert t["label"] == "not_gen_ai" and t["correct"] is False
    # P(gen_ai) = 0.45 + 0.55 * 0.4 = 0.67.
    assert t["soft"]["label"] == "gen_ai" and t["soft"]["correct"] is True


def test_path_scope_has_no_soft_decision_and_flags_gaps() -> None:
    tree = _tree()
    # Only the root was asked; it says yes, so r.n is off the path.
    path_only = _rows(tree, ("r", YES, 0.8))
    t = trace.item_trace(tree, path_only, image_id="img", model_id="m1", truth="gen_ai")
    assert t["soft"]["complete"] is False and t["soft"]["label_probs"] is None
    assert t["soft"]["label"] == t["label"] == "gen_ai"
    assert t["soft"]["confidence"] == pytest.approx(0.8) == t["path_confidence"]
    assert t["n_answers"] == 1

    # An unknown answer follows the default branch and has no confidence.
    failed = _rows(tree, ("r", UNKNOWN, None))
    t = trace.item_trace(tree, failed, image_id="img", model_id="m1", truth="gen_ai")
    assert t["path"][0]["defaulted"] is True and t["path"][0]["branch_confidence"] is None
    assert t["path"][1]["error"] == "not_asked"
    assert t["path_confidence"] is None and t["n_defaulted"] == 2

    # A self-reported probability that contradicts the answer is flagged.
    odd = _rows(tree, ("r", YES, 0.3))
    t = trace.item_trace(tree, odd, image_id="img", model_id="m1", truth="gen_ai")
    assert t["path"][0]["inconsistent"] is True
    assert t["path"][0]["branch_confidence"] == pytest.approx(0.3)


def _traces(spec: list[tuple[str, str, float, float]], model: str = "m1") -> list[dict]:
    """(image, truth, p_root_yes, p_rn_yes) -> traces in tree scope."""
    tree = _tree()
    out = []
    for image, truth, p_root, p_rn in spec:
        rows = {
            str(tree.node("r").question_id): _row(tree, "r", YES if p_root >= 0.5 else NO,
                                                  p_root, model=model, image=image),
            str(tree.node("r.n").question_id): _row(tree, "r.n", YES if p_rn >= 0.5 else NO,
                                                    p_rn, model=model, image=image),
        }
        out.append(trace.item_trace(tree, rows, image_id=image, model_id=model, truth=truth,
                                    ask_scope="tree", role="validation"))
    return out


# Soft confidence in brackets: P(gen_ai) = p_root + (1 - p_root) * p_rn.
SPEC = [
    ("a", "gen_ai", 0.99, 0.5),       # right (0.995)
    ("b", "not_gen_ai", 0.01, 0.02),  # right (0.970)
    ("c", "gen_ai", 0.3, 0.2),        # wrong (0.560)
    ("d", "not_gen_ai", 0.2, 0.55),   # wrong (0.640)
]


def test_aggregate_reports_quality_calibration_and_unsure_questions() -> None:
    traces = _traces(SPEC)
    summary = trace.aggregate(traces, CLASSES)
    row = summary["models"]["m1"]
    assert row["n"] == 4 and row["hard"]["accuracy"] == pytest.approx(0.5)
    assert row["soft_complete_share"] == 1.0
    assert row["cost_per_1k_decisions_usd"] == pytest.approx(2.0)
    root = next(n for n in row["nodes"] if n["node_id"] == "r")
    assert root["n"] == 4 and root["question"] == Q_TEXT and root["yes"] == 1
    bands = [b for b in row["calibration"] if b.get("band")]
    assert sum(b["n"] for b in bands) == 4
    top = next(b for b in bands if b["band"][0] == 0.95)
    assert top["n"] == 2 and top["accuracy"] == 1.0
    assert {leaf["leaf_id"] for leaf in row["leaves"]} == {"r.y", "r.n.y", "r.n.n"}


def test_cascade_curve_escalates_the_unsure_items_and_counts_their_cost() -> None:
    traces = _traces(SPEC)
    second = {i: {"label": t, "cost_usd": 0.01} for i, t, *_ in SPEC}
    second["c"] = {"label": None, "cost_usd": 0.01}  # the panel tied on c
    curve = trace.cascade_curve(traces, second, CLASSES, thresholds=(0.0, 0.9, 1.0000001))

    never, mid, always = curve
    assert never["escalated"] == 0 and never["accuracy"] == pytest.approx(0.5)
    assert never["cost_usd"] == pytest.approx(0.008)
    # c and d are under 0.9; the panel tied on c, so c keeps the tree's label.
    assert mid["escalated"] == 2 and mid["fallback"] == 1
    assert mid["accuracy"] == pytest.approx(0.75)
    assert mid["cost_usd"] == pytest.approx(0.008 + 0.02)
    assert always["rule"] == "always escalate" and always["escalated"] == 4
    assert trace.pick_threshold(curve)["threshold"] == 0.9  # same quality, cheaper


def test_escalation_from_votes_takes_the_majority_or_one_judge() -> None:
    votes = [
        {"image_id": "a", "model_id": "m1", "label": "gen_ai", "cost_usd": 0.01},
        {"image_id": "a", "model_id": "m2", "label": "gen_ai", "cost_usd": 0.02},
        {"image_id": "b", "model_id": "m1", "label": "gen_ai", "cost_usd": 0.01},
        {"image_id": "b", "model_id": "m2", "label": "not_gen_ai", "cost_usd": 0.02},
        {"image_id": "c", "model_id": "m1", "label": "abstain", "cost_usd": 0.01},
    ]
    system = trace.escalation_from_votes(votes)
    assert system["a"] == {"label": "gen_ai", "cost_usd": pytest.approx(0.03), "n_votes": 2}
    assert system["b"]["label"] is None          # a tie is no decision
    assert system["c"]["label"] is None
    one = trace.escalation_from_votes(votes, model="m2")
    assert one["b"] == {"label": "not_gen_ai", "cost_usd": 0.02, "n_votes": 1}
    assert "c" not in one


# ---------------------------------------------------------------------------
# The cascade report script, on a synthetic finished run


def _write_run(tmp_path: Path) -> Path:
    tree = _tree()
    run = tmp_path / "tree-run"
    (run / "traces").mkdir(parents=True)
    tree.save(run / "tree.final.json")
    (run / "experiment.json").write_text(json.dumps({"experiment_id": "texp-test",
                                                     "policy_kind": "tree"}))
    traces = _traces(SPEC, model="decisions/gpt-6-luna")
    trace.write_traces(run / "traces" / f"validation-{tree.version}.jsonl", traces)
    trace.write_traces(run / "traces" / f"gate-{tree.version}.jsonl", traces)
    return run


def _write_votes(run_dir: Path) -> Path:
    run_dir.mkdir(parents=True)
    with (run_dir / "label_votes.jsonl").open("w") as fh:
        for image, truth, *_ in SPEC:
            for model in ("m1", "m2"):
                fh.write(json.dumps({"image_id": image, "model_id": model, "label": truth,
                                     "cost_usd": 0.004}) + "\n")
    return run_dir


def test_cascade_report_picks_on_gate_and_reads_validation(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT))
    from scripts import tree_cascade_report as report_mod

    run = _write_run(tmp_path)
    val, gate = _write_votes(tmp_path / "val"), _write_votes(tmp_path / "gate")
    out = tmp_path / "out" / "cascade.json"
    code = report_mod.main(["--tree-run", str(run), "--escalate", f"runs:{val},{gate}",
                            "--out", str(out)])
    assert code == 0
    report = json.loads(out.read_text())
    assert report["model"] == "decisions/gpt-6-luna" and report["picked_on"].startswith("gate")
    assert report["validation"]["second_alone"]["accuracy"] == 1.0
    assert report["validation"]["tree_alone"]["accuracy"] == pytest.approx(0.5)
    assert report["validation"]["at_picked"]["accuracy"] == 1.0
    # Paths outside the checkout are written as a bare folder name (public repo).
    assert report["escalation"]["validation"] == "val"
    assert out.with_suffix(".md").read_text().startswith("# Cascade")

    # Benchmark answers must never select a threshold.
    report = report_mod.build_report(
        tree_run=run, model=None,
        escalation={"kind": "runs", "source": "x", "validation": val, "gate": None},
        escalate_model="system", key="soft")
    assert report["picked_on"] is None and report["picked"] is None
    assert report["validation"]["at_picked"] is None
    assert "No threshold selected" in report_mod.render_markdown(report)


def test_second_source_alone_pays_for_ties_and_counts_them_wrong() -> None:
    sys.path.insert(0, str(ROOT))
    from scripts.tree_cascade_report import second_source_alone

    traces = [{"image_id": i, "truth": "gen_ai"} for i in ("a", "b", "c", "d")]
    escalation = {
        "a": {"label": "gen_ai", "cost_usd": 0.01},
        "b": {"label": "gen_ai", "cost_usd": 0.01},
        "c": {"label": None, "cost_usd": 0.01},       # a panel tie, still paid for
    }
    out = second_source_alone(traces, escalation, ["gen_ai", "not_gen_ai"])
    assert out["accuracy"] == 1.0 and out["n"] == 2
    assert out["no_decision"] == 2
    assert out["accuracy_all_items"] == 0.5
    assert out["cost_usd"] == pytest.approx(0.03)
    assert out["cost_per_1k_decisions_usd"] == pytest.approx(7.5)


def test_cascade_markdown_keeps_its_table_whole() -> None:
    sys.path.insert(0, str(ROOT))
    from scripts.tree_cascade_report import render_markdown

    row = {"macro_f1": 0.5, "accuracy": 0.5, "cost_per_1k_decisions_usd": 1.0}
    report = {
        "model": "m", "tree_version": "t0", "confidence_key": "soft",
        "picked_on": "gate items", "picked": {"rule": "escalate below 0.9"},
        "escalation": {"kind": "runs", "source": "x"},
        "validation": {
            "tree_alone": row,
            "second_alone": {**row, "no_decision": 3, "accuracy_all_items": 0.4},
            "at_picked": {**row, "escalated_share": 0.5},
            "curve": [],
        },
    }
    lines = render_markdown(report).splitlines()
    start = lines.index("| Benchmark | Escalated | Macro F1 | Accuracy | Cost per 1,000 |")
    table = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        table.append(line)
    assert table[-1].startswith("| Cascade at the picked threshold")
    assert any(line.startswith("The second source left 3 item(s)") for line in lines)


def test_graph_run_ids_follow_the_final_policy() -> None:
    sys.path.insert(0, str(ROOT))
    from scripts.tree_cascade_report import graph_run_ids

    state = {
        "cycles": [
            {"k": 0, "test_run_id": "run-base"},
            {"k": 1, "status": "skipped", "candidate_run_id": "run-cand-1"},
            {"k": 2, "status": "accepted", "candidate_run_id": "run-cand-2"},
            {"k": 3, "status": "skipped", "candidate_run_id": "run-cand-3"},
        ],
        "benchmark": {"final": {"run_id": "run-val"}},
    }
    assert graph_run_ids(state) == {"gate": "run-cand-2", "validation": "run-val"}


def test_a_probability_cut_picked_on_gate_reads_small_probabilities() -> None:
    # Like the Decisions API on 20 December: AI images near 0.05, real ones at 0.
    gate = _traces([(f"g{i}", "gen_ai", 0.0, 0.05) for i in range(4)]
                   + [(f"h{i}", "not_gen_ai", 0.0, 0.0) for i in range(3)]
                   + [("h9", "not_gen_ai", 0.0, 0.05)])
    val = _traces([(f"v{i}", "gen_ai", 0.0, 0.04) for i in range(3)]
                  + [(f"w{i}", "not_gen_ai", 0.0, 0.0) for i in range(3)])
    half = trace.probability_cut_curve(val, CLASSES, "gen_ai", [0.5])[0]
    assert half["accuracy"] == pytest.approx(0.5)          # every image called real
    curve = trace.probability_cut_curve(gate, CLASSES, "gen_ai")
    picked = trace.pick_cut(curve)
    assert picked["cut"] == 0.05 and picked["accuracy"] == pytest.approx(7 / 8)
    at = trace.probability_cut_curve(val, CLASSES, "gen_ai", [picked["cut"]])[0]
    assert at["accuracy"] == 0.5  # 0.04 on the benchmark cannot move the 0.05 cut.
    legacy = trace.probability_cut_curve(gate, CLASSES, "gen_ai", legacy_grid=True)
    old_cut = trace.pick_cut(legacy, legacy_grid=True)["cut"]
    assert old_cut < 0.04
    assert trace.probability_cut_curve(val, CLASSES, "gen_ai", [old_cut],
                                       legacy_grid=True)[0]["accuracy"] == 1.0
    assert trace.probability_auc(val, "gen_ai") == 1.0
    assert trace.probability_auc(gate, "gen_ai") == pytest.approx((12 + 4 * 0.5) / 16)
    with pytest.raises(ValueError):
        trace.probability_cut_curve(val, ("0", "1", "2"), "0")


def test_cascade_report_carries_the_probability_cut(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT))
    from scripts import tree_cascade_report as report_mod

    run = _write_run(tmp_path)
    val, gate = _write_votes(tmp_path / "val"), _write_votes(tmp_path / "gate")
    out = tmp_path / "out" / "cascade.json"
    assert report_mod.main(["--tree-run", str(run), "--escalate", f"runs:{val},{gate}",
                            "--out", str(out)]) == 0
    cut = json.loads(out.read_text())["probability_cut"]
    assert cut["positive"] == "gen_ai" and cut["picked"] is not None
    assert cut["validation_at_half"]["cut"] == 0.5
    assert "cut-off picked on the validation (gate) set" in out.with_suffix(".md").read_text()


def test_cut_only_report_is_written_into_the_run_folder(tmp_path: Path) -> None:
    """Without --escalate the report records the probability cut picked on the
    validation (gate) items and the scores at it, next to the run's record,
    so a number read off the cut is traceable from the run."""
    sys.path.insert(0, str(ROOT))
    from scripts import tree_cascade_report as report_mod

    run = _write_run(tmp_path)
    assert report_mod.main(["--tree-run", str(run)]) == 0
    cut = json.loads((run / "probability_cut.json").read_text())
    assert cut["schema"] == "rush.tree_probability_cut/1" and cut["tree_run"] == "texp-test"
    assert cut["model"] == "decisions/gpt-6-luna" and cut["positive"] == "gen_ai"
    assert cut["picked_on"].startswith("validation (gate) items")
    for block in ("validation_at_cut", "benchmark_at_cut", "benchmark_at_half"):
        assert set(cut[block]) == {"n", "right", "accuracy", "recall", "fpr"}
        assert cut[block]["n"] == len(SPEC)
    assert cut["benchmark_at_cut"]["right"] >= cut["benchmark_at_half"]["right"]
    assert (run / "probability_cut.md").read_text().startswith("# Probability cut")


def test_validation_is_the_only_source_of_cuts(tmp_path: Path) -> None:
    from scripts import tree_cascade_report as reports

    run = _write_run(tmp_path)
    tree = _tree()
    gate = _traces([("pos", "gen_ai", 0.0, 0.456789), ("neg", "not_gen_ai", 0.0, 0.41)])
    bench = _traces([("a", "gen_ai", 0, 0.456789), ("b", "not_gen_ai", 0, 0.456788),
                     ("c", "gen_ai", 0, 0.15)])
    trace.write_traces(run / "traces" / f"gate-{tree.version}.jsonl", gate)
    trace.write_traces(run / "traces" / f"validation-{tree.version}.jsonl", bench)
    report = reports.build_cut_report(tree_run=run, model=None)
    assert report["cut"] == 0.456789 and report["comparator"] == ">="
    for name in ("validation_curve", "benchmark_curve"):
        assert [row["cut"] for row in report[name]] == [0.41, 0.456789]
    assert report["benchmark_at_cut"]["right"] == 2
    assert report["benchmark_at_half"]["right"] == 1
    assert reports.main(["--tree-run", str(run), "--legacy-grid"]) == 0
    replay = json.loads((run / "probability_cut.json").read_text())
    assert replay["comparator"] == ">" and replay["method"] == "legacy_grid"
    assert [row["cut"] for row in replay["validation_curve"]] == list(trace.PROBABILITY_CUTS)
    (run / "traces" / f"gate-{tree.version}.jsonl").unlink()
    with pytest.raises(ValueError, match="no validation"):
        reports.build_cut_report(tree_run=run, model=None)


def test_tree_unknowns_cannot_score_a_lucky_default(tmp_path: Path) -> None:
    from scripts import tree_cascade_report as reports

    tree = _tree()
    unknown = trace.item_trace(tree, {}, image_id="missing", model_id="m1", truth="not_gen_ai")
    assert unknown["label"] == "not_gen_ai"
    assert unknown["correct"] is False and unknown["soft"]["correct"] is False
    # Also handle an older trace whose defaulted path was marked correct.
    unknown["correct"] = unknown["soft"]["correct"] = True
    agg = trace.aggregate([unknown], CLASSES)["models"]["m1"]
    assert agg["hard"]["accuracy"] == agg["soft"]["accuracy"] == 0.0
    assert agg["coverage"] == 0 and agg["unanswered"] == 1
    assert agg["nodes"][0]["accuracy_of_items_through"] == 0.0
    assert agg["leaves"][0]["accuracy"] == 0.0
    never, always = trace.cascade_curve(
        [unknown], {"missing": {"label": "not_gen_ai"}}, CLASSES, thresholds=(0, 1.01))
    assert never["accuracy"] == 0.0 and never["unanswered"] == 1
    assert always["accuracy"] == 1.0 and always["unanswered"] == 0
    # A valid hard answer without a probability is still unusable for a cut.
    missing_p = trace.item_trace(tree, _rows(tree, ("r", YES, None)), image_id="b",
                                 model_id="m1", truth="gen_ai")
    bench = [unknown, missing_p, *_traces([("c", "gen_ai", 0.8, 0.1)])]
    run = _write_run(tmp_path)
    trace.write_traces(run / "traces" / f"validation-{tree.version}.jsonl", bench)
    trace.write_traces(run / "traces" / f"gate-{tree.version}.jsonl",
                       _traces([("d", "gen_ai", 0.2, 0), ("e", "not_gen_ai", 0.1, 0)]))
    report = reports.build_cut_report(tree_run=run, model=None)
    assert report["coverage"]["benchmark"] == {
        "n": 3, "n_usable": 1, "coverage": pytest.approx(1/3, abs=1e-6),
        "unanswered": 2, "defaulted": 1, "missing_truth": 0}
    assert report["benchmark_at_cut"]["right"] == 1
    assert report["benchmark_at_cut"]["accuracy"] == 0.3333
    assert report["benchmark_curve"][-1]["accuracy"] == pytest.approx(1/3, abs=1e-6)
    assert "2 unanswered" in reports.render_cut_markdown(report)
    cut = reports.probability_cut_report(_traces(SPEC), [unknown], CLASSES, positive="gen_ai")
    assert cut["validation_at_picked"]["accuracy"] == 0.0
    assert cut["coverage"]["benchmark"]["coverage"] == 0.0
