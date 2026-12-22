"""The tree arm's command-line entry points, offline.

Covers the spend rails (nothing live without ``--live --allow-spend`` and a
cap), the split-plan file, the dry run, the estimate and the comparison
report. A synthetic manifest is written per test, so no repo data is read
except the tracked v0.1 policy bundle.
"""
from __future__ import annotations

import json
import signal
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_split_plan as bsp  # noqa: E402
from scripts import compare_policy_arms as cpa  # noqa: E402
from scripts import compile_policy_tree as cpt  # noqa: E402
from scripts import run_tree_experiment as rte  # noqa: E402

MODELS = "openai/gpt-6-luna-low,anthropic/claude-haiku-5-5-low,google/gemini-3.5-flash-lite"


@pytest.fixture()
def manifest(tmp_path: Path) -> Path:
    rows = []
    for split, n in (("dev_golden", 60), ("holdout", 40)):
        for i in range(n):
            generated = i % 2 == 0
            rows.append({
                "sample_id": f"{split}_{i:03d}",
                "repo_rel_path": f"data/images/none/{split}_{i:03d}.jpg",
                "split": split,
                "label": "ai_generated" if generated else "not_ai_generated",
                "label_int": int(generated),
                "truth_tier": "gold",
                "dataset": "synthetic",
                "sha256": f"{split}{i:03d}".encode().hex().ljust(64, "0"),
                "sampling_version": "test",
            })
    path = tmp_path / "manifest.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture()
def plan(tmp_path: Path, manifest: Path) -> Path:
    out = tmp_path / "plan.json"
    assert bsp.main(["--area", "Generative_AI", "--seed", "5", "--fit-n", "30", "--gate-n", "20",
                     "--validation-n", "20", "--manifest", str(manifest), "--out", str(out),
                     "--near-duplicates", "off"]) == 0
    return out


def _tree_args(plan: Path, manifest: Path, tmp_path: Path, *extra: str) -> list[str]:
    return ["--area", "Generative_AI", "--models", MODELS, "--split-plan", str(plan),
            "--manifest", str(manifest), "--out-root", str(tmp_path / "runs"),
            "--k-max", "2", "--batch-n", "15", *extra]


# ---------------------------------------------------------------------------
# build_split_plan


def test_split_plan_file_is_frozen(tmp_path: Path, manifest: Path, plan: Path, capsys) -> None:
    data = json.loads(plan.read_text())
    assert data["schema"] == "rush-split-plan/1" and data["validation_split"] == "holdout"
    assert data["counts"] == {"fit": 30, "gate": 20, "validation": 20}
    assert data["leak_checks"] == {"sha256_disjoint": True}

    same = ["--area", "Generative_AI", "--seed", "5", "--fit-n", "30", "--gate-n", "20",
            "--validation-n", "20", "--manifest", str(manifest), "--out", str(plan),
            "--near-duplicates", "off"]
    assert bsp.main(same) == 0 and "unchanged" in capsys.readouterr().out
    changed = [a if a != "30" else "24" for a in same]
    assert bsp.main(changed) == 2 and "frozen plan" in capsys.readouterr().err
    assert json.loads(plan.read_text())["counts"]["fit"] == 30
    assert bsp.main([*changed, "--force"]) == 0
    assert json.loads(plan.read_text())["counts"]["fit"] == 24
    assert bsp.main(["--area", "Generative_AI", "--seed", "5", "--gate-n", "999",
                     "--manifest", str(manifest), "--out", str(tmp_path / "x.json"),
                     "--near-duplicates", "off"]) == 2


def test_split_plan_near_duplicate_report_tolerates_missing_files(
    tmp_path: Path, manifest: Path, capsys
) -> None:
    out = tmp_path / "p2.json"
    assert bsp.main(["--area", "Generative_AI", "--seed", "5", "--fit-n", "30", "--gate-n", "20",
                     "--validation-n", "20", "--manifest", str(manifest), "--out", str(out)]) == 0
    near = json.loads(out.read_text())["leak_checks"]["near_duplicates"]
    assert near["action"] == "report" and near["n_flagged_locked"] == 0
    assert near["n_locked_missing_files"] == 40 and "partial" in capsys.readouterr().err
    name = bsp.default_plan_path("Generative_AI", 5, {"fit": 30, "gate": 20, "validation": 20})
    assert name.name == "Generative_AI.seed5.fit30.gate20.val20.json"


# ---------------------------------------------------------------------------
# run_tree_experiment: the spend rails


@pytest.mark.parametrize(("extra", "message"), [
    (["--live"], "refusing --live without --allow-spend"),
    (["--live", "--allow-spend"], "needs --max-cost-usd"),
    (["--live", "--allow-spend", "--max-cost-usd", "1", "--simulate-accuracy", "0.9"],
     "dry runs only"),
    (["--gate-mode", "off"], "hash noise"),
    (["--stump-label", "cat"], "--stump-label"),
    (["--candidates", "99"], "candidates"),
    (["--drafter-model", "google/gemini-3.5-flash-lite", "--drafter-context",
      "text_and_images"], "text_only"),
    (["--mode", "boost", "--document-final", "--validation-final"], "not --mode boost"),
    (["--mode", "boost", "--flip-repeats", "1"], "flip"),
])
def test_tree_runner_refuses_unsafe_or_bad_arguments(
    tmp_path: Path, manifest: Path, plan: Path, capsys, extra: list[str], message: str
) -> None:
    assert rte.main(_tree_args(plan, manifest, tmp_path, *extra)) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_tree_runner_rejects_unknown_models_and_mismatched_plans(
    tmp_path: Path, manifest: Path, plan: Path, capsys
) -> None:
    args = _tree_args(plan, manifest, tmp_path)
    args[args.index(MODELS)] = "openai/not-a-model"
    assert rte.main(args) == 2 and "unknown router" in capsys.readouterr().err
    wrong_area = _tree_args(plan, manifest, tmp_path)
    wrong_area[1] = "MNIST_Digits"
    assert rte.main(wrong_area) == 2
    missing = _tree_args(tmp_path / "nope.json", manifest, tmp_path)
    assert rte.main(missing) == 2 and "bad --split-plan" in capsys.readouterr().err


def test_live_run_stops_before_any_call_when_images_are_missing(
    tmp_path: Path, manifest: Path, plan: Path, capsys, monkeypatch
) -> None:
    def _no_router(*_a, **_k):
        raise AssertionError("a live router was built")

    monkeypatch.setattr(rte, "build_router", _no_router)
    plan.write_text(json.dumps({**json.loads(plan.read_text()), "development_only": True}))
    code = rte.main(_tree_args(plan, manifest, tmp_path, "--live", "--allow-spend",
                               "--max-cost-usd", "1"))
    assert code == 2 and "nothing was called" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# run_tree_experiment: dry runs and the estimate


def test_dry_run_never_builds_a_live_client(
    tmp_path: Path, manifest: Path, plan: Path, capsys, monkeypatch
) -> None:
    def _forbidden(*_a, **_k):
        raise AssertionError("a dry run tried to build a live client")

    monkeypatch.setattr(rte, "build_router", _forbidden)
    import pipeline.providers.registry as registry

    monkeypatch.setattr(registry, "get_chat_callable", _forbidden)
    monkeypatch.setattr(registry, "build_client", _forbidden)
    code = rte.main(_tree_args(plan, manifest, tmp_path, "--validation-final",
                               "--experiment-id", "dry"))
    assert code == 0
    state = json.loads((tmp_path / "runs" / "dry" / "experiment.json").read_text())
    assert state["dry_run"] is True and state["status"] == "completed"
    assert state["cost_usd_total"] == 0.0 and state["n_accepted"] == 0
    assert state["split_plan"]["fingerprint"] == json.loads(plan.read_text())["fingerprint"]
    assert "simulation" not in state["notes"]
    assert "dry-run" in capsys.readouterr().out
    # The same id is never overwritten.
    assert rte.main(_tree_args(plan, manifest, tmp_path, "--experiment-id", "dry")) == 2


def test_simulated_dry_run_grows_a_tree_and_says_it_is_a_simulation(
    tmp_path: Path, manifest: Path, plan: Path, capsys
) -> None:
    code = rte.main(_tree_args(plan, manifest, tmp_path, "--simulate-accuracy", "1.0",
                               "--validation-final", "--flip-repeats", "1", "--flip-n", "10",
                               "--experiment-id", "sim"))
    assert code == 0
    out = capsys.readouterr().out
    assert "not measurements" in out and "ACCEPTED split at r" in out
    run = tmp_path / "runs" / "sim"
    state = json.loads((run / "experiment.json").read_text())
    assert state["n_accepted"] == 1 and state["dry_run"] is True
    assert "simulator" in state["notes"]["simulation"]["warning"]
    assert state["benchmark"]["final"]["metrics"]["system"]["macro_f1"] == 1.0
    assert state["flip_rate"]["n"] == 10
    assert (run / "policy" / "Generative_AI.tree.md").is_file()


def test_estimate_prints_bounds_and_touches_nothing(
    tmp_path: Path, manifest: Path, plan: Path, capsys
) -> None:
    code = rte.main(_tree_args(plan, manifest, tmp_path, "--stump-label", "gen_ai",
                               "--validation-final", "--flip-repeats", "3", "--flip-n", "10",
                               "--estimate"))
    assert code == 0 and not (tmp_path / "runs").exists()
    est = json.loads(capsys.readouterr().out)
    calls = est["worst_case_router_calls"]
    # k_max 2, batch 15, 3 routers, 3 candidates, stump start -> deepest path 2.
    assert calls["gate_baseline"] == 0 and calls["fit"] == 15 * 3 * 0 + 15 * 3 * 1
    # From the second cycle on, the carried near miss is asked again (--carry-over 1).
    assert calls["candidates"] == 15 * 3 * 3 + 30 * 3 * (3 + 1) and calls["gate"] == 2 * 20 * 3
    assert calls["validation"] == 20 * 3 * 2 and calls["repeat"] == 3 * 3 * 2 * 10
    assert calls["total"] == sum(v for k, v in calls.items() if k != "total")
    assert est["worst_case_drafter_calls"] == 2 * 3
    assert 0 < est["total_cost_usd_assumed"] < est["total_cost_usd_upper_bound"]
    assert "no call was made" in est["kind"]

    tree_scope = rte.main(_tree_args(plan, manifest, tmp_path, "--stump-label", "gen_ai",
                                     "--validation-final", "--ask-scope", "tree", "--estimate"))
    assert tree_scope == 0
    assert json.loads(capsys.readouterr().out)["worst_case_router_calls"]["validation"] == 60


def test_estimate_prices_the_drafter_images(
    tmp_path: Path, manifest: Path, plan: Path, capsys
) -> None:
    # Since 2026-12-20 the drafter sees example images by default: up to
    # examples_per_class (4) per class, two classes on Generative_AI.
    assert rte.main(_tree_args(plan, manifest, tmp_path, "--estimate")) == 0
    with_images = json.loads(capsys.readouterr().out)
    assert with_images["assumptions"]["drafter_images_per_call"] == 2 * 4
    assert with_images["assumptions"]["drafter_tokens_per_call"][0] == (
        rte.EST_DRAFTER_INPUT_TOKENS + 8 * rte.EST_IMAGE_TOKENS["default"]
    )
    assert rte.main(_tree_args(plan, manifest, tmp_path, "--drafter-context", "text_only",
                               "--estimate")) == 0
    text_only = json.loads(capsys.readouterr().out)
    assert text_only["assumptions"]["drafter_images_per_call"] == 0
    assert text_only["drafter_cost_usd_assumed"] < with_images["drafter_cost_usd_assumed"]


def test_boost_mode_estimate_dry_run_and_simulation(
    tmp_path: Path, manifest: Path, plan: Path, capsys
) -> None:
    """``--mode boost`` prices, dry-runs and (on a simulated signal) adds rules.

    The defaults of the tree mode are untouched: no ``--mode`` still builds a
    ``TreeConfig`` with ``carry_over`` 1, and the boost run records its own kind.
    """
    assert rte.main(_tree_args(plan, manifest, tmp_path, "--mode", "boost",
                               "--validation-final", "--estimate")) == 0
    assert not (tmp_path / "runs").exists()
    est = json.loads(capsys.readouterr().out)
    assert est["mode"] == "boost" and "no call was made" in est["kind"]
    calls = est["worst_case_router_calls"]
    assert calls["total"] == sum(v for k, v in calls.items() if k != "total")
    assert est["worst_case_drafter_calls"] == 2 * 3
    # The drafter's hard and easy images are priced (10 + 5 by default).
    assert est["assumptions"]["drafter_images_per_call"] == 15
    text_only = rte.main(_tree_args(plan, manifest, tmp_path, "--mode", "boost",
                                    "--drafter-context", "text_only", "--estimate"))
    assert text_only == 0
    est_text = json.loads(capsys.readouterr().out)
    assert est_text["assumptions"]["drafter_images_per_call"] == 0
    assert est_text["drafter_cost_usd_per_call"] < est["drafter_cost_usd_per_call"]

    assert rte.main(_tree_args(plan, manifest, tmp_path, "--mode", "boost",
                               "--validation-final", "--experiment-id", "bdry")) == 0
    dry = json.loads((tmp_path / "runs" / "bdry" / "experiment.json").read_text())
    assert dry["policy_kind"] == "boosted_trees" and dry["dry_run"] is True
    assert dry["n_accepted"] == 0 and dry["cost_usd_total"] == 0.0
    assert dry["config"]["carry_over"] == 0 and dry["config"]["boost_gate"] == "hard"

    assert rte.main(_tree_args(plan, manifest, tmp_path, "--mode", "boost",
                               "--simulate-accuracy", "1.0", "--validation-final",
                               "--experiment-id", "bsim")) == 0
    out = capsys.readouterr().out
    assert "not measurements" in out and "ACCEPTED rule" in out
    run = tmp_path / "runs" / "bsim"
    sim = json.loads((run / "experiment.json").read_text())
    assert sim["n_accepted"] >= 1
    accepted = [c for c in sim["cycles"] if c.get("status") == "accepted"]
    gate = accepted[0]["round"]["gate"]
    assert gate["boost_gate"] == "hard" and gate["soft"] is None
    assert gate["decided_by"] == "metric_rule"
    assert gate["rule"]["pass"] and gate["rule"]["improved"]
    assert (run / "boost.final.json").is_file()
    assert (run / "policy" / "Generative_AI.boost.md").is_file()

    tree_cfg = rte.build_config(rte.parse_args(_tree_args(plan, manifest, tmp_path)),
                                seed=5, models=MODELS.split(","), live=False)
    assert type(tree_cfg).__name__ == "TreeConfig" and tree_cfg.carry_over == 1
    assert tree_cfg.leaf_priority == "errors" and tree_cfg.fp_cost == 1.0


# ---------------------------------------------------------------------------
# compile_policy_tree


def test_compile_is_a_no_op_without_the_spend_flags(tmp_path: Path, capsys, monkeypatch) -> None:
    import pipeline.providers.registry as registry

    def _forbidden(*_a, **_k):
        raise AssertionError("the compiler tried to build a live client")

    monkeypatch.setattr(registry, "get_chat_callable", _forbidden)
    out = tmp_path / "seed.json"
    assert cpt.main(["--area", "Generative_AI", "--out", str(out)]) == 0
    assert "nothing was sent" in capsys.readouterr().out and not out.exists()
    assert cpt.main(["--area", "Generative_AI", "--live", "--out", str(out)]) == 2
    assert cpt.main(["--area", "Generative_AI", "--policy-version", "v9.9"]) == 2
    capsys.readouterr()
    assert cpt.main(["--area", "MNIST_Digits", "--print-prompt"]) == 0
    messages = json.loads(capsys.readouterr().out)
    packet = json.loads(messages[1]["content"])
    assert packet["allowed_classes"] == [str(d) for d in range(10)]
    assert set(packet) == {"task", "area", "allowed_classes", "max_depth", "max_leaves",
                           "policy_markdown"}


def test_hand_written_seed_tree_starts_a_run(
    tmp_path: Path, manifest: Path, plan: Path, capsys
) -> None:
    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps({"tree": {
        "question": "Is any visible text garbled?",
        "yes": {"label": "gen_ai"}, "no": {"label": "not_gen_ai"}}}))
    seed = tmp_path / "seed.tree.json"
    assert cpt.main(["--area", "Generative_AI", "--from-json", str(nested),
                     "--out", str(seed)]) == 0
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"question": "Is this image AI-generated?",
                               "yes": {"label": "gen_ai"}, "no": {"label": "not_gen_ai"}}))
    assert cpt.main(["--area", "Generative_AI", "--from-json", str(bad),
                     "--out", str(tmp_path / "x.json")]) == 2
    capsys.readouterr()

    code = rte.main(_tree_args(plan, manifest, tmp_path, "--init-tree", str(seed),
                               "--experiment-id", "seeded"))
    assert code == 0
    state = json.loads((tmp_path / "runs" / "seeded" / "experiment.json").read_text())
    assert state["base_tree"]["n_leaves"] == 2
    assert state["ledger_total"]["gate"]["calls"] >= 60   # the seed tree was scored at k=0
    assert rte.main(["--area", "MNIST_Digits", "--models", MODELS, "--split-plan", str(plan),
                     "--init-tree", str(seed)]) == 2


# ---------------------------------------------------------------------------
# compare_policy_arms


def test_compare_cli_writes_a_report_marked_as_not_measured(
    tmp_path: Path, manifest: Path, plan: Path, capsys
) -> None:
    assert rte.main(_tree_args(plan, manifest, tmp_path, "--simulate-accuracy", "1.0",
                               "--validation-final", "--experiment-id", "sim")) == 0
    tree_state = json.loads((tmp_path / "runs" / "sim" / "experiment.json").read_text())
    system = {"system": {"macro_f1": 0.7, "accuracy": 0.7, "n": 20}}
    graph_dir = tmp_path / "graph"
    graph_dir.mkdir()
    (graph_dir / "experiment.json").write_text(json.dumps({
        "experiment_id": "exp-x", "area": "Generative_AI", "seed": tree_state["seed"],
        "status": "completed", "dry_run": True, "judge_models": tree_state["judge_models"],
        "drafter_model": tree_state["drafter_model"], "base_version": "v0.1",
        "current_version": "v0.1", "cost_usd_total": 0.0,
        "split_plan": tree_state["split_plan"], "splits": tree_state["splits"],
        "cycles": [{"k": 0, "status": "baseline", "metrics": {"test": system}}],
        "benchmark": {"n": 20, "split": "holdout",
                      "start": {"version": "v0.1", "run_id": "r1", "metrics": system},
                      "final": {"version": "v0.1", "run_id": "r1", "metrics": system}},
    }))
    report, payload = tmp_path / "out" / "report.md", tmp_path / "out" / "cmp.json"
    code = cpa.main(["--tree", str(tmp_path / "runs" / "sim"), "--graph", str(graph_dir),
                     "--runs-root", str(tmp_path / "no-runs"), "--out", str(report),
                     "--json", str(payload)])
    assert code == 0
    text = report.read_text()
    assert "NOT A MEASUREMENT" in text and "Same frozen split plan: yes" in text
    data = json.loads(payload.read_text())
    assert data["comparable"] is True and data["measured"] is False
    assert data["deltas_tree_minus_graph"]["validation_final_macro_f1"] == pytest.approx(0.3)

    capsys.readouterr()
    assert cpa.main(["--tree", str(graph_dir), "--graph", str(graph_dir)]) == 2
    assert cpa.main(["--tree", "texp-missing", "--graph", str(graph_dir)]) == 2
    assert cpa.main(["--tree", str(tmp_path / "runs" / "sim"), "--graph", str(graph_dir),
                     "--graph-repeat-runs", "only-one"]) == 2


# ---------------------------------------------------------------------------
# The knowledge-graph driver's --split-plan option (argument checks only;
# they return before any state is written)


@pytest.fixture()
def restore_signals():
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


@pytest.mark.parametrize(("extra", "message"), [
    (["--test-mode", "resample"], "resample"),
    (["--holdout-final"], "--validation-final"),
    (["--area", "MNIST_Digits"], "split plan is for area"),
])
def test_graph_driver_rejects_conflicts_with_a_split_plan(
    manifest: Path, plan: Path, capsys, restore_signals, extra: list[str], message: str
) -> None:
    from scripts import run_experiment as driver

    before = {p.name for p in (ROOT / "data" / "experiments").iterdir()}
    argv = ["--area", "Generative_AI", "--models", MODELS, "--manifest", str(manifest),
            "--split-plan", str(plan), "--gate-mode", "metric_only", *extra]
    assert driver.main(argv) == 2
    assert message in capsys.readouterr().err
    assert {p.name for p in (ROOT / "data" / "experiments").iterdir()} == before


def test_graph_driver_rejects_a_tampered_split_plan(
    tmp_path: Path, manifest: Path, plan: Path, capsys, restore_signals
) -> None:
    from scripts import run_experiment as driver

    data = json.loads(plan.read_text())
    data["validation_ids"].append(data["fit_ids"][0])       # a leak, fingerprint now stale
    bad = tmp_path / "bad-plan.json"
    bad.write_text(json.dumps(data))
    before = {p.name for p in (ROOT / "data" / "experiments").iterdir()}
    argv = ["--area", "Generative_AI", "--models", MODELS, "--manifest", str(manifest),
            "--split-plan", str(bad), "--gate-mode", "metric_only"]
    assert driver.main(argv) == 2 and "bad --split-plan" in capsys.readouterr().err
    assert {p.name for p in (ROOT / "data" / "experiments").iterdir()} == before
    assert driver.parse_args(["--models", "a"]).split_plan is None


# ---------------------------------------------------------------------------
# Document mode: the same tree, read by the ordinary judge panel


def test_document_final_scores_the_rendered_tree_with_the_labeling_runner(
    tmp_path: Path, manifest: Path, plan: Path, capsys
) -> None:
    assert rte.main(_tree_args(plan, manifest, tmp_path, "--document-final")) == 2
    assert "--validation-final" in capsys.readouterr().err

    code = rte.main(_tree_args(plan, manifest, tmp_path, "--simulate-accuracy", "1.0",
                               "--validation-final", "--document-final",
                               "--experiment-id", "doc"))
    assert code == 0
    run = tmp_path / "runs" / "doc"
    state = json.loads((run / "experiment.json").read_text())
    document = state["benchmark"]["document"]
    assert document["mode"] == "document" and document["version"] == "t1"
    assert document["returncode"] == 0 and document["n"] == 20
    assert document["calls"] == 20 * 3 and "system" in document["metrics"]
    # The child labeling run stays inside the tree run's folder.
    assert Path(document["run_dir"]).parent == run / "document-runs"
    assert (Path(document["run_dir"]) / "label_votes.jsonl").is_file()
    assert state["ledger_total"]["document_calls"] == 60
    assert "read as a document" in capsys.readouterr().out

    assert rte.main(_tree_args(plan, manifest, tmp_path, "--validation-final",
                               "--document-final", "--estimate")) == 0
    est = json.loads(capsys.readouterr().out)
    assert est["document_readout_judge_calls"] == 60
    assert est["document_readout_cost_usd_assumed"] > 0


def test_document_readout_is_skipped_when_the_cap_cannot_cover_it(tmp_path: Path) -> None:
    class _Crank:
        out_dir = tmp_path
        experiment_id = "texp-x"
        cost_total = 0.99

        class config:
            area = "Generative_AI"
            models = ["openai/gpt-6-luna-low", "decisions/gpt-6-luna"]

        class tree:
            version = "t3"

            @staticmethod
            def fingerprint() -> str:
                return "abc"

    block = rte.document_readout(
        crank=_Crank(), plan={"validation_ids": [f"v{i}" for i in range(200)]},  # type: ignore[arg-type]
        manifest=tmp_path / "m.jsonl", task=None, live=True, concurrency=1, max_cost_usd=1.0,
    )
    assert "exceeds" in block["skipped"] and "run_id" not in block
    assert block["models"] == ["openai/gpt-6-luna-low"]       # Decisions cannot read a document

    _Crank.config.models = ["decisions/gpt-6-luna"]
    none = rte.document_readout(
        crank=_Crank(), plan={"validation_ids": ["v1"]},  # type: ignore[arg-type]
        manifest=tmp_path / "m.jsonl", task=None, live=True, concurrency=1, max_cost_usd=1.0,
    )
    assert "no model" in none["skipped"]


def test_run_notes_carry_no_absolute_path(tmp_path: Path) -> None:
    # Run folders may be published; the manifest note must not name a home folder.
    assert rte._public_path(rte.ROOT / "data" / "x.csv") == "data/x.csv"
    assert rte._public_path(Path.home() / "Downloads" / "m.csv") == "~/Downloads/m.csv"
    assert rte._public_path("data/split-plans/p.json") == "data/split-plans/p.json"
    outside = rte._public_path(Path("/opt/elsewhere/m.csv"))
    assert outside == "m.csv"


def test_a_loaded_tree_starts_as_t0_and_a_repeated_question_is_paid_once(
    tmp_path: Path, manifest: Path, plan: Path, capsys
) -> None:
    """A forest merge or another run's tree keeps its own name in meta, the
    run calls it t0 (the site reads trees/t<n>.json), and a question that sits
    at two nodes counts once in the cost per 1,000 decisions."""
    repeated = "Is any visible text garbled?"
    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps({"tree": {
        "question": "Are the hands drawn with the wrong number of fingers?",
        "yes": {"question": repeated, "yes": {"label": "gen_ai"}, "no": {"label": "gen_ai"}},
        "no": {"question": repeated, "yes": {"label": "gen_ai"}, "no": {"label": "not_gen_ai"}},
    }}))
    seed = tmp_path / "seed.tree.json"
    assert cpt.main(["--area", "Generative_AI", "--from-json", str(nested),
                     "--out", str(seed)]) == 0
    payload = json.loads(seed.read_text())
    payload["version"] = "m-llm"
    seed.write_text(json.dumps(payload))
    capsys.readouterr()

    args = _tree_args(plan, manifest, tmp_path, "--init-tree", str(seed),
                      "--experiment-id", "walk", "--ask-scope", "tree", "--validation-final")
    args[args.index("--k-max") + 1] = "0"
    code = rte.main(args)
    assert code == 0
    run = tmp_path / "runs" / "walk"
    state = json.loads((run / "experiment.json").read_text())
    assert state["base_tree"]["version"] == "t0" and state["current_tree"]["version"] == "t0"
    assert (run / "trees" / "t0.json").is_file() and not (run / "trees" / "m-llm.json").exists()
    start = json.loads((run / "trees" / "t0.json").read_text())
    assert start["meta"]["init_version"] == "m-llm"
    from pipeline.tree.model import DecisionTree
    assert DecisionTree.from_dict(start).fingerprint() == DecisionTree.load(seed).fingerprint()
    bench = state["benchmark"]
    assert bench["set"] == "benchmark (test)"
    cost = bench["final"]["decision_cost"]
    assert cost["answers_per_decision"] == 2.0   # two distinct questions, three nodes


def test_the_tree_drafter_defaults_to_astra_and_the_start_line_names_it(
    tmp_path: Path, manifest: Path, plan: Path, capsys
) -> None:
    """Every tree run so far used Astra medium; one deeper MNIST tree started on
    the graph loop's default by mistake. The default and the start line say it."""
    args = rte.parse_args(["--models", MODELS, "--split-plan", str(plan)])
    assert args.drafter_model == rte.TREE_DRAFTER_MODEL == "openai/gpt-6.3-astra-medium"
    assert rte.main(_tree_args(plan, manifest, tmp_path, "--experiment-id", "d")) == 0
    assert "drafter openai/gpt-6.3-astra-medium" in capsys.readouterr().out


def test_question_bank_implies_per_image_batching(plan, manifest, tmp_path):
    args = rte.parse_args(_tree_args(plan, manifest, tmp_path))
    options = dict(seed=5, models=MODELS.split(","), live=False)
    assert rte.build_config(args, **options).candidate_batching == "per_question"
    args.question_bank_texts = ["Do the reflections match the scene?"]
    config = rte.build_config(args, **options)
    config.validate()
    assert config.candidate_batching == "per_image"
    args.candidate_batching = "per_question"
    with pytest.raises(ValueError, match="per_image"):
        rte.build_config(args, **options).validate()
