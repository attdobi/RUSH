"""Many trees, merged (pipeline/tree/forest.py, scripts/run_tree_forest.py).

Attila, 2026-12-20 18:03 UTC: "Run it, test it, document". Nothing here
calls a model.
"""
from __future__ import annotations

import json
import threading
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


def _fake_capped_tree(caps: list[float], overrun: float = 0.25):
    """A stand-in for the tree runner: every tree stops on its cap (exit 3)."""
    def fake_main(argv):
        run_dir = Path(argv[argv.index("--out-root") + 1]) / argv[argv.index("--experiment-id") + 1]
        run_dir.mkdir(parents=True, exist_ok=True)
        cap = float(argv[argv.index("--max-cost-usd") + 1])
        caps.append(cap)
        (run_dir / "experiment.json").write_text(json.dumps(
            {"status": "stopped_budget", "cost_usd_total": cap + overrun,
             "current_tree": {"version": "t1"}}))
        return 3
    return fake_main


def test_trees_that_stop_on_their_cap_are_kept_and_the_reserve_holds(tmp_path, monkeypatch):
    rtf = _script()
    caps: list[float] = []
    monkeypatch.setattr(rtf.rte, "main", _fake_capped_tree(caps))
    args, rest = rtf.parse_args(["--trees", "5", "--max-cost-usd", "14",
                                 "--per-tree-max-cost-usd", "2.0", "--models", "a,b"])
    rows = rtf.grow(args, rest, tmp_path, live=True)
    assert [r["status"] for r in rows] == ["stopped_budget"] * 5
    assert caps == [2.0] * 5          # 14 - 4 x 2.25 - 2.5 reserve = 2.5 left for tree 5
    # With a tighter cap the reserve shortens the last trees instead of the readout.
    caps.clear()
    args, rest = rtf.parse_args(["--trees", "5", "--max-cost-usd", "12",
                                 "--per-tree-max-cost-usd", "2.0", "--models", "a,b"])
    rows = rtf.grow(args, rest, tmp_path / "b", live=True)
    assert caps[:4] == [2.0] * 4 and abs(caps[4] - 0.5) < 1e-9
    assert sum(r["cost_usd"] for r in rows) <= 12 - 2.5 + 0.25 * 5


def test_a_killed_tree_is_merged_from_its_last_version_and_spend_carries_over(tmp_path):
    rtf = _script()
    assert rtf.main(_forest_args(tmp_path)) == 0
    out = tmp_path / "fexp-test"
    run_dir = out / "trees" / "fexp-test-t2"
    state = json.loads((run_dir / "experiment.json").read_text())
    version = state["current_tree"]["version"]
    assert (run_dir / "trees" / f"{version}.json").is_file()
    state["status"] = "running"                 # as if the process had been killed
    (run_dir / "experiment.json").write_text(json.dumps(state))
    (run_dir / "tree.final.json").unlink()
    (out / "forest.spend.json").write_text(json.dumps({"readout_usd": 1.0, "merge_usd": 0.5}))
    assert rtf.main(_forest_args(tmp_path, "--readout-only")) == 0
    record = json.loads((out / "forest.json").read_text())
    assert record["status"] == "completed" and set(record["trees"]) == {"t1", "t2"}
    assert record["interrupted_trees"] == ["t2"]
    assert record["cost_usd_total"] >= 1.5      # earlier readout and merge still count


def test_answer_store_skips_a_torn_last_line(tmp_path: Path) -> None:
    from pipeline.tree.answers import AnswerStore

    path = tmp_path / "answers.jsonl"
    rtf = _script()
    assert rtf.main(_forest_args(tmp_path)) == 0
    src = (tmp_path / "fexp-test" / "answers.jsonl").read_text().splitlines()
    path.write_text("\n".join(src[:3]) + "\n" + src[3][: len(src[3]) // 2])
    store = AnswerStore(path)
    assert len(store._rows) == 3
    # The fragment is cut off, so the next append and every later load are clean.
    assert path.read_text().endswith("\n") and len(path.read_text().splitlines()) == 3
    store.put(__import__("pipeline.tree.answers", fromlist=["Answer"]).Answer(
        **json.loads(src[3])))
    assert len(AnswerStore(path)._rows) == 4
    # A last row without its newline is kept, and the next append starts a new line.
    path.write_text("\n".join(src[:2]))
    store = AnswerStore(path)
    store.put(__import__("pipeline.tree.answers", fromlist=["Answer"]).Answer(
        **json.loads(src[2])))
    assert len(AnswerStore(path)._rows) == 3
    path.write_text(src[0][:10] + "\n" + "\n".join(src[1:3]) + "\n")
    with pytest.raises(json.JSONDecodeError):
        AnswerStore(path)


def test_analyse_only_is_free_reuses_the_model_merge_and_reports_coverage(tmp_path):
    rtf = _script()
    assert rtf.main(_forest_args(tmp_path)) == 0
    out = tmp_path / "fexp-test"
    record = json.loads((out / "forest.json").read_text())
    record["live"] = True                      # as if it had been grown live
    (out / "forest.json").write_text(json.dumps(record))
    # A plain (simulated) call on a live forest is refused.
    assert rtf.main(_forest_args(tmp_path, "--readout-only")) == 2
    # Drop the readout's benchmark answers: the re-analysis must not ask for them.
    bench = set(json.loads((ROOT / "data/split-plans/MNIST_Digits.seed42.fit100.gate100"
                                    ".val200.json").read_text())["validation_ids"])
    lines = (out / "answers.jsonl").read_text().splitlines()
    kept = [ln for ln in lines if json.loads(ln)["image_id"] not in bench]
    assert len(kept) < len(lines)
    (out / "answers.jsonl").write_text("\n".join(kept) + "\n")
    assert rtf.main(_forest_args(tmp_path, "--analyse-only")) == 0
    after = json.loads((out / "forest.json").read_text())
    assert len((out / "answers.jsonl").read_text().splitlines()) == len(kept)   # no call
    assert (out / "forest.original.json").is_file() and after["reanalysed_at"]
    assert after["live"] is True and after["cost_usd_total"] == record["cost_usd_total"]
    assert after["merges"]["llm"]["reused"] is True and "scores" in after["merges"]["llm"]
    cov = after["coverage"]
    assert cov["training"]["complete"] == cov["training"]["n"]
    assert cov["benchmark"]["complete"] < cov["benchmark"]["n"]
    # Other tree arguments than the run's, or a record still growing: refused.
    assert rtf.main(_forest_args(tmp_path, "--analyse-only", "--k-max", "3")) == 2
    grown = json.loads((out / "forest.json").read_text())
    (out / "forest.json").write_text(json.dumps({**grown, "status": "growing"}))
    assert rtf.main(_forest_args(tmp_path, "--analyse-only")) == 2
    # ... unless the run is known to have ended.
    assert rtf.main(_forest_args(tmp_path, "--analyse-only", "--run-ended")) == 0
    # The paid flags may differ from the run's command line.
    assert rtf.main(_forest_args(tmp_path, "--analyse-only", "--live", "--allow-spend")) == 0
    # A failed call is not an answer: one error row makes its image incomplete.
    lines = (out / "answers.jsonl").read_text().splitlines()
    used = {q["question_id"] for q in json.loads((out / "forest.json").read_text())["questions"]}
    row = next(r for r in map(json.loads, lines) if r["question_id"] in used)
    row["error"] = "timeout"
    (out / "answers.jsonl").write_text("\n".join(lines + [json.dumps(row)]) + "\n")
    before = json.loads((out / "forest.json").read_text())["coverage"]
    assert rtf.main(_forest_args(tmp_path, "--analyse-only")) == 0
    now = json.loads((out / "forest.json").read_text())["coverage"]
    assert sum(c["complete"] for c in now.values()) == sum(
        c["complete"] for c in before.values()) - 1
    # --no-llm-merge does not drop the stored merge.
    (out / "forest.json").write_text(json.dumps(grown))
    assert rtf.main(_forest_args(tmp_path, "--analyse-only", "--no-llm-merge")) == 0
    assert json.loads((out / "forest.json").read_text())["merges"]["llm"]["reused"] is True


def test_the_flip_check_starts_after_the_stump(tmp_path: Path) -> None:
    from pipeline.tree.crank import TreeConfig, flip_alpha_for
    from pipeline.tree.model import DecisionTree

    stump = DecisionTree.stump(area="MNIST_Digits", classes=[str(d) for d in range(10)],
                               label="0", version="t0")
    cfg = TreeConfig(area="MNIST_Digits", models=["a"], seed=1)
    assert flip_alpha_for(stump, cfg) == 1.0
    assert flip_alpha_for(stump, TreeConfig(area="MNIST_Digits", models=["a"], seed=1,
                                            flip_check_at_stump=True)) == cfg.gate_flip_alpha
    # In a grown forest: the first gate is against the stump (check off),
    # gates after an accepted split have the check on.
    rtf = _script()
    assert rtf.main(_forest_args(tmp_path)) == 0
    state = json.loads((tmp_path / "fexp-test" / "trees" / "fexp-test-t1"
                        / "experiment.json").read_text())
    gates = [s["gate"] for c in state["cycles"] for s in c.get("splits", []) if s.get("gate")]
    assert gates and gates[0]["flip_check"].startswith("off")


def test_a_first_split_from_a_stump_must_get_more_images_right() -> None:
    from pipeline.tree.crank import stump_first_split

    def cmp(good, bad):
        return {"flips": {"good": good, "bad": bad}}

    # The stopped forest's root candidates (flips good/bad):
    assert stump_first_split(cmp(7, 0))[0]            # zero-oval root, kept then too
    assert not stump_first_split(cmp(9, 10))[0]       # fewer right than the stump
    assert not stump_first_split(cmp(10, 10))[0]      # as many right
    assert stump_first_split(cmp(14, 10))[0] and stump_first_split(cmp(10, 6))[0]
    assert not stump_first_split(cmp(6, 10))[0]


def test_a_shared_gate_asks_the_candidate_with_its_screen_companions(tmp_path: Path) -> None:
    from pipeline.tree.crank import TreeConfig

    with pytest.raises(ValueError):
        TreeConfig(area="MNIST_Digits", models=["a"], seed=1, gate_shape="shared").validate()
    rtf = _script()
    assert rtf.main(_forest_args(tmp_path, "--gate-shape", "shared")) == 0
    run = tmp_path / "fexp-test" / "trees" / "fexp-test-t1"
    state = json.loads((run / "experiment.json").read_text())
    gates = [s for c in state["cycles"] for s in c.get("splits", []) if s.get("gate")]
    assert gates and all(s["gate"]["shape"] == "shared" for s in gates)
    first = gates[0]
    assert first["gate"]["companions"]
    # The companions were answered on validation images, in the same calls.
    gate_ids = set(json.loads((ROOT / "data/split-plans/MNIST_Digits.seed42.fit100.gate100"
                                       ".val200.json").read_text())["gate_ids"])
    rows = [json.loads(ln) for ln in (run / "answers.jsonl").read_text().splitlines()]
    asked = {r["question_id"] for r in rows if r["image_id"] in gate_ids}
    assert set(first["gate"]["companions"]) <= asked
    assert first["chosen"]["question_id"] in asked


def test_a_shared_gate_asks_every_tree_question_with_its_own_companions(tmp_path: Path) -> None:
    """Below the root too: gate re-asks (fresh stores) and new training images
    ask each tree question with the questions it was screened with, not the
    root's companions in the first call and the rest alone."""
    from pipeline.tree.crank import TreeConfig

    with pytest.raises(ValueError):
        TreeConfig(area="MNIST_Digits", models=["a"], seed=1, gate_shape="shared",
                   candidate_batching="per_image", ask_scope="tree").validate()
    rtf = _script()
    args = _forest_args(tmp_path, "--gate-shape", "shared")
    args[args.index("--k-max") + 1] = "4"
    assert rtf.main(args) == 0
    from pipeline.tree.crank import shared_call
    from pipeline.tree.answers import Question

    checked = {"fit": 0, "reask_below_root": 0, "screen_order": 0}
    for run in sorted((tmp_path / "fexp-test" / "trees").glob("fexp-test-t*")):
        # question id -> (companion ids in the screen call's order, own place)
        asked_with: dict[str, tuple[list[str], int]] = {}
        for path in (run / "trees").glob("*.json"):
            nodes = json.loads(path.read_text()).get("nodes") or []
            for node in (nodes.values() if isinstance(nodes, dict) else nodes):
                prov = node.get("provenance") or {}
                rows = prov.get("asked_with")
                if node.get("question_id") and rows:
                    asked_with[node["question_id"]] = (
                        [r["question_id"] for r in rows], int(prov.get("asked_place", 0)))
        assert asked_with, "no split kept the questions it was screened with"
        # Each kept question sits where the screen call had it.
        screen: dict[tuple[str, str], list[str]] = {}
        for line in (run / "answers.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["phase"] == "candidates":
                screen.setdefault((row["call_id"], row["model_id"]), []).append(row["question_id"])
        for qid, (companions, place) in asked_with.items():
            full = [*companions[:place], qid, *companions[place:]]
            if any(call == full for call in screen.values()):
                checked["screen_order"] += 1
        for store in [run / "answers.jsonl", *sorted(run.glob("answers.gate-reask.*.jsonl"))]:
            reask = store.name != "answers.jsonl"
            known: dict[tuple[str, str], set[str]] = {}
            calls: dict[str, list[dict]] = {}
            for line in store.read_text().splitlines():
                row = json.loads(line)
                calls.setdefault(row["call_id"], []).append(row)
            for rows in calls.values():
                pair = (rows[0]["image_id"], rows[0]["model_id"])
                qids = [r["question_id"] for r in rows]
                before = known.setdefault(pair, set())
                tree_qs = [q for q in qids if q in asked_with]
                if rows[0]["phase"] in ("fit", "gate") and tree_qs:
                    shapes = {
                        q: [x.question_id for x in shared_call(
                            Question(q, q), [Question(c, c) for c in asked_with[q][0]],
                            asked_with[q][1], before)]
                        for q in tree_qs}
                    assert qids in shapes.values(), (store.name, qids, shapes)
                    if len(qids) > 1 and rows[0]["phase"] == "fit":
                        checked["fit"] += 1
                    if len(qids) > 1 and reask and before:
                        checked["reask_below_root"] += 1
                before.update(qids)
    assert all(checked.values()), checked


def test_shared_call_keeps_the_screen_order() -> None:
    from pipeline.tree.answers import Question
    from pipeline.tree.crank import shared_call

    q = lambda i: Question(i, i)  # noqa: E731
    ids = lambda qs: [x.question_id for x in qs]  # noqa: E731
    comp = [q("a"), q("b"), q("c")]
    assert ids(shared_call(q("t"), comp, 0, set())) == ["t", "a", "b", "c"]
    assert ids(shared_call(q("t"), comp, 2, set())) == ["a", "b", "t", "c"]
    assert ids(shared_call(q("t"), comp, 3, set())) == ["a", "b", "c", "t"]
    # Answered companions drop out; the rest keep their order.
    assert ids(shared_call(q("t"), comp, 2, {"a"})) == ["b", "t", "c"]
    assert ids(shared_call(q("t"), comp, 2, {"a", "b", "c"})) == ["t"]
    # The tree question itself is asked even when an old answer exists.
    assert ids(shared_call(q("t"), comp, 1, {"t"})) == ["a", "t", "b", "c"]


def test_readout_splits_questions_into_equal_calls(tmp_path: Path) -> None:
    rtf = _script()
    sizes = lambda n: [len(c) for c in rtf.balanced_chunks(list(range(n)), 8)]  # noqa: E731
    assert sizes(0) == [] and sizes(1) == [1] and sizes(8) == [8]
    assert sizes(9) == [5, 4] and sizes(17) == [6, 6, 5] and sizes(25) == [7, 6, 6, 6]
    args = _forest_args(tmp_path, "--readout-seed", "none", "--readout-chunk", "2")
    args[args.index("--k-max") + 1] = "4"
    assert rtf.main(args) == 0
    out = tmp_path / "fexp-test"
    record = json.loads((out / "forest.json").read_text())
    n = record["readout"]["questions"]
    assert record["readout"]["chunks"] == "balanced" and n > 2
    expected = set(sizes_n := [len(c) for c in rtf.balanced_chunks(list(range(n)), 2)])
    rows = [json.loads(ln) for ln in (out / "answers.jsonl").read_text().splitlines()]
    assert rows and all(r["phase"] == "forest_readout" for r in rows)
    assert {r["n_questions_in_call"] for r in rows} == expected, (n, sizes_n)


def test_a_run_that_died_before_its_readout_is_reseeded_as_it_was_started(
        tmp_path: Path) -> None:
    rtf = _script()
    assert rtf.main(_forest_args(tmp_path)) == 0          # default seed: training
    out = tmp_path / "fexp-test"
    record = json.loads((out / "forest.json").read_text())
    assert record["readout_seed"] == "training"
    died = {k: v for k, v in record.items() if k != "readout"}
    (out / "forest.json").write_text(json.dumps({**died, "status": "growing"}))
    (out / "answers.jsonl").write_text("")
    assert rtf.main(_forest_args(tmp_path, "--analyse-only", "--run-ended")) == 0
    fit = set(json.loads((ROOT / "data/split-plans/MNIST_Digits.seed42.fit100.gate100"
                                  ".val200.json").read_text())["fit_ids"])
    rows = [json.loads(ln) for ln in (out / "answers.jsonl").read_text().splitlines()]
    assert rows and {r["image_id"] for r in rows} <= fit   # no validation answer copied
    assert json.loads((out / "forest.json").read_text())["status"] == "ended_early"


def _rate_limit_args(tmp_path: Path) -> list[str]:
    plan = ROOT / "data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json"
    if not plan.is_file():
        pytest.skip("MNIST split plan not in this checkout")
    return ["--area", "MNIST_Digits",
            "--models", "openai/gpt-6-luna-low,google/gemini-3.1-flash-lite",
            "--split-plan", str(plan), "--drafter-model", "openai/gpt-6.3-astra-medium",
            "--k-max", "2", "--batch-n", "20", "--candidate-batching", "per_image",
            "--candidates", "4", "--simulate-accuracy", "0.9", "--gate-shape", "shared",
            "--concurrency", "4", "--out-root", str(tmp_path), "--seed", "102",
            "--experiment-id", "texp-rl"]


GEMINI_429 = "429 RESOURCE_EXHAUSTED. Resource has been exhausted (e.g. check quota)."
OPENAI_NO_CREDIT = ("Error code: 429 - {'error': {'message': 'You exceeded your current quota, "
                    "please check your plan and billing details.', 'type': 'insufficient_quota', "
                    "'code': 'insufficient_quota'}}")


def _gemini_429(monkeypatch, *, fail_first_try_from: int, until: int | None,
                model: str = "gemini", error: str = GEMINI_429,
                end_on_pause: bool = False) -> dict:
    """``model`` fails with ``error`` on calls from ``fail_first_try_from`` on
    (a retry of the same call succeeds unless ``until`` is None: then every
    call from there on fails, until a pause when ``end_on_pause``)."""
    import pipeline.tree.answers as ans

    monkeypatch.setattr(ans, "RATE_LIMIT_PAUSES_S", (0.0, 0.0, 0.0))
    original = ans.FakeRouter.ask
    seen = {"n": 0, "keys": set(), "failed": 0, "pauses": 0, "on": True}
    lock = threading.Lock()

    def ask(self, image, questions):
        call = original(self, image, questions)
        if model not in self.model_id:
            return call
        key = (image.key, tuple(q.question_id for q in questions))
        with lock:
            seen["n"] += 1
            n = seen["n"]
            retry = key in seen["keys"]
            seen["keys"].add(key)
            fail = seen["on"] and n >= fail_first_try_from and (
                until is None or (n < until and not retry))
            if fail:
                seen["failed"] += 1
        if fail:
            call.answers = {q: "unknown" for q in call.answers}
            call.error = error
        return call

    def pause(seconds: float) -> None:
        seen["pauses"] += 1
        if end_on_pause:
            seen["on"] = False

    monkeypatch.setattr(ans.FakeRouter, "ask", ask)
    monkeypatch.setattr(ans.time, "sleep", pause)
    return seen


def _latest_rows(run: Path) -> list[dict]:
    latest: dict[tuple, dict] = {}
    for line in (run / "answers.jsonl").read_text().splitlines():
        row = json.loads(line)
        latest[(row["image_key"], row["question_id"], row["model_id"])] = row
    return list(latest.values())


def test_a_rate_limited_judge_pauses_and_its_calls_are_asked_again(
        tmp_path: Path, monkeypatch) -> None:
    _script()                       # puts scripts/ on the path
    import run_tree_experiment as rte

    seen = _gemini_429(monkeypatch, fail_first_try_from=30, until=50)
    assert rte.main(_rate_limit_args(tmp_path)) == 0
    run = tmp_path / "texp-rl"
    state = json.loads((run / "experiment.json").read_text())
    assert state["status"] == "completed" and seen["failed"] >= 5
    assert state.get("rate_limit_pauses", 0) >= 1
    # Every call that failed on the rate limit was asked again and answered.
    assert not [r for r in _latest_rows(run) if r.get("error")]


def test_a_judge_that_stays_rate_limited_stops_the_tree(tmp_path: Path, monkeypatch) -> None:
    _script()
    import run_tree_experiment as rte

    _gemini_429(monkeypatch, fail_first_try_from=30, until=None)
    assert rte.main(_rate_limit_args(tmp_path)) == 1
    state = json.loads((tmp_path / "texp-rl" / "experiment.json").read_text())
    assert state["status"] == "stopped_rate_limited"
    assert state["rate_limit_pauses"] == 3 and "rate limits" in state["error"]
    rtf = _script()
    assert "stopped_rate_limited" in rtf.USABLE and "stopped_rate_limited" in rtf.STOP_AFTER


def test_an_outage_that_ends_in_the_first_pause_leaves_the_tree_as_without_it(
        tmp_path: Path, monkeypatch) -> None:
    _script()
    import run_tree_experiment as rte

    clean = tmp_path / "clean"
    assert rte.main([*_rate_limit_args(clean)]) == 0
    seen = _gemini_429(monkeypatch, fail_first_try_from=30, until=None, end_on_pause=True)
    hit = tmp_path / "hit"
    assert rte.main([*_rate_limit_args(hit)]) == 0
    state = json.loads((hit / "texp-rl" / "experiment.json").read_text())
    assert seen["failed"] >= 5 and seen["pauses"] == 1
    assert state["status"] == "completed" and state["rate_limit_pauses"] == 1
    assert not state.get("rate_limited_unknown_answers")
    assert not [r for r in _latest_rows(hit / "texp-rl") if r.get("error")]
    tree = lambda d: json.loads((d / "texp-rl" / "tree.final.json").read_text())["nodes"]  # noqa: E731
    assert tree(hit) == tree(clean)


def test_a_billing_refusal_stops_the_tree_at_once(tmp_path: Path, monkeypatch) -> None:
    _script()
    import run_tree_experiment as rte

    from pipeline.tree.answers import is_billing_error, is_rate_limited

    assert is_billing_error(OPENAI_NO_CREDIT) and not is_rate_limited(OPENAI_NO_CREDIT)
    assert is_rate_limited(GEMINI_429) and not is_billing_error(GEMINI_429)
    assert is_billing_error("403 PERMISSION_DENIED. Billing account is disabled")
    _gemini_429(monkeypatch, fail_first_try_from=30, until=None, model="luna",
                error=OPENAI_NO_CREDIT)
    assert rte.main(_rate_limit_args(tmp_path)) == 1
    state = json.loads((tmp_path / "texp-rl" / "experiment.json").read_text())
    assert state["status"] == "stopped_billing" and "insufficient_quota" in state["error"]
    assert not state.get("rate_limit_pauses")


def test_a_rate_limited_tree_stops_the_forest_which_resumes_later(
        tmp_path: Path, monkeypatch) -> None:
    rtf = _script()
    seen = _gemini_429(monkeypatch, fail_first_try_from=10**9, until=None)
    real_main = rtf.rte.main

    def main(argv):
        # The outage starts with tree 2 and lasts through every pause.
        if argv[argv.index("--experiment-id") + 1].endswith("-t2"):
            seen["n"] = 10**9
        return real_main(argv)

    monkeypatch.setattr(rtf.rte, "main", main)
    assert rtf.main(_forest_args(tmp_path)) == 4
    out = tmp_path / "fexp-test"
    record = json.loads((out / "forest.json").read_text())
    assert record["status"] == "stopped_rate_limited"
    assert record["stopped_by"]["tree"] == "t2" and "rate limits" in record["stopped_by"]["error"]
    assert "readout" not in record and not (out / "answers.jsonl").exists()
    stopped_cost = record["runs"][1]["cost_usd"] or 0.0
    # The outage is over: the same command keeps tree 1, sets the short tree 2
    # aside (its spend stays on the books) and grows it again.
    seen["on"] = False
    assert rtf.main(_forest_args(tmp_path)) == 0
    record = json.loads((out / "forest.json").read_text())
    assert record["status"] == "completed"
    assert [r["status"] for r in record["runs"]] == ["completed", "completed"]
    assert record["runs"][0].get("kept") and not record["runs"][1].get("kept")
    assert len(list((out / "trees").glob("fexp-test-t2.stopped-*"))) == 1
    assert record["spend_ledger"]["stopped_trees_usd"] == pytest.approx(0.0 * stopped_cost)


def test_an_outage_from_a_tree_s_first_call_is_a_rate_limit_not_a_dead_router(
        tmp_path: Path, monkeypatch) -> None:
    _script()
    import run_tree_experiment as rte

    _gemini_429(monkeypatch, fail_first_try_from=1, until=None)
    assert rte.main(_rate_limit_args(tmp_path)) == 1
    state = json.loads((tmp_path / "texp-rl" / "experiment.json").read_text())
    assert state["status"] == "stopped_rate_limited" and state["rate_limit_pauses"] == 3
    assert state["rate_limited_unknown_answers"] > 0


def test_a_readout_stopped_by_rate_limits_makes_no_merge(tmp_path: Path, monkeypatch) -> None:
    rtf = _script()
    seen = _gemini_429(monkeypatch, fail_first_try_from=10**9, until=None)
    real = rtf.readout

    def readout(*a, **kw):
        seen["n"] = 10**9                 # the outage starts with the readout
        return real(*a, **kw)

    monkeypatch.setattr(rtf, "readout", readout)
    assert rtf.main(_forest_args(tmp_path)) == 4
    record = json.loads((tmp_path / "fexp-test" / "forest.json").read_text())
    assert record["status"] == "stopped_rate_limited"
    assert record["readout"]["stopped_status"] == "stopped_rate_limited"
    assert not (record["merges"].get("llm") or {}).get("tree")


def test_the_readout_asks_failed_calls_again(tmp_path: Path, monkeypatch) -> None:
    import pipeline.tree.answers as ans

    rtf = _script()
    monkeypatch.setattr(ans, "RATE_LIMIT_PAUSES_S", (0.0, 0.0, 0.0))
    flags = {"readout": False, "n": 0}
    tried: set = set()
    original = ans.FakeRouter.ask
    lock = threading.Lock()

    def ask(self, image, questions):
        call = original(self, image, questions)
        key = (self.model_id, image.key, tuple(q.question_id for q in questions))
        # In the readout, every third Gemini call's first try times out once
        # (scattered failures: no pause, each asked again).
        with lock:
            flags["n"] += 1 if "gemini" in self.model_id else 0
            fail = (flags["readout"] and "gemini" in self.model_id and key not in tried
                    and flags["n"] % 3 == 0)
            if fail:
                tried.add(key)
        if fail:
            call.answers = {q: "unknown" for q in call.answers}
            call.error = "provider_error:APITimeoutError:Request timed out."
        return call

    real = rtf.readout

    def readout(*a, **kw):
        flags["readout"] = True
        return real(*a, **kw)

    monkeypatch.setattr(ans.FakeRouter, "ask", ask)
    monkeypatch.setattr(rtf, "readout", readout)
    assert rtf.main(_forest_args(tmp_path)) == 0
    record = json.loads((tmp_path / "fexp-test" / "forest.json").read_text())
    assert tried and record["status"] == "completed"
    assert record["readout"]["failed_calls_left"] == 0
    assert record["readout"]["rate_limit_pauses"] == 0
    assert all(c["complete"] == c["n"] for c in record["coverage"].values())


def test_a_provider_outage_is_paused_retried_and_stopped_like_a_rate_limit(
        tmp_path: Path, monkeypatch) -> None:
    _script()
    import run_tree_experiment as rte

    from pipeline.tree.answers import is_rate_limited, is_unavailable

    outage = "provider_error:ServerError:[503,UNAVAILABLE]503 UNAVAILABLE. The model is overloaded."
    assert is_unavailable(outage) and not is_rate_limited(outage)
    assert not is_unavailable("parse_failed") and not is_unavailable("no_usable_answers")
    _gemini_429(monkeypatch, fail_first_try_from=30, until=None, error=outage)
    assert rte.main(_rate_limit_args(tmp_path)) == 1
    state = json.loads((tmp_path / "texp-rl" / "experiment.json").read_text())
    assert state["status"] == "stopped_provider_unavailable" and state["rate_limit_pauses"] == 3
    rtf = _script()
    assert "stopped_provider_unavailable" in rtf.STOP_AFTER


def test_a_rerun_of_a_finished_forest_does_not_pay_for_the_merge_again(
        tmp_path: Path, monkeypatch) -> None:
    rtf = _script()
    calls = {"n": 0}
    real = rtf._llm_merge

    def merge(*a, **kw):
        if kw.get("reuse") is None:
            calls["n"] += 1
        return real(*a, **kw)

    monkeypatch.setattr(rtf, "_llm_merge", merge)
    assert rtf.main(_forest_args(tmp_path)) == 0
    first = json.loads((tmp_path / "fexp-test" / "forest.json").read_text())
    assert calls["n"] == 1 and first["merges"]["llm"].get("tree")
    assert rtf.main(_forest_args(tmp_path)) == 0
    again = json.loads((tmp_path / "fexp-test" / "forest.json").read_text())
    assert calls["n"] == 1 and again["merges"]["llm"]["reused"] is True
    assert again["readout"]["calls"] == 0
