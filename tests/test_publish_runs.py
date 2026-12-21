"""scripts/publish_runs.py: finished runs only, nothing overwritten, a privacy check, and a rollback."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import publish_runs as pub  # noqa: E402

RUN_A = "20261220T100000-aaaaaaaa"
RUN_B = "20261220T100100-bbbbbbbb"


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")


def _graph_run(root: Path, exp_id: str, **over) -> None:
    state = {
        "experiment_id": exp_id, "area": "Generative_AI", "run_number": 4, "status": "completed",
        "dry_run": False, "k_max": 2, "base_version": "v0.1", "current_version": "v4.1",
        "started_at": "2026-12-20T10:00:00Z",
        "cycles": [
            {"k": 0, "status": "baseline", "test_run_id": RUN_A},
            {"k": 1, "status": "accepted", "new_version": "v4.1", "candidate_run_id": RUN_B},
            {"k": 2, "status": "skipped"},
        ],
    }
    state.update(over)
    _write(root / "data/experiments" / exp_id / "experiment.json", state)


def _source(tmp: Path) -> Path:
    src = tmp / "src"
    for run in (RUN_A, RUN_B):
        _write(src / "data/runs" / run / "summary.json", {"run_id": run})
    _write(src / "policy-graph/Generative_AI/v4.1/root.md", "# root\n")
    _graph_run(src, "exp-20261220T100000-000001")
    return src


def test_plans_a_finished_run_with_its_scoring_runs_and_kept_version(tmp_path: Path) -> None:
    src = _source(tmp_path)
    dst = tmp_path / "dst"
    dst.mkdir()
    [plan] = pub.plan_runs(src, dst)
    assert plan.skipped is None and plan.problems == []
    assert plan.folders == [
        "data/experiments/exp-20261220T100000-000001",
        f"data/runs/{RUN_A}", f"data/runs/{RUN_B}",
        "policy-graph/Generative_AI/v4.1",
    ]


def test_skips_dry_running_simulated_readout_and_hidden_runs(tmp_path: Path) -> None:
    src = _source(tmp_path)
    _graph_run(src, "exp-20261220T100000-000002", dry_run=True)
    _graph_run(src, "exp-20261220T100000-000003", status="running")
    _graph_run(src, "exp-20261220T100000-000004", k_max=0)
    _graph_run(src, "_exp-20261220T100000-000005")
    _write(src / "data/tree-experiments/texp-20261220T100000-000006/experiment.json",
           {"area": "Generative_AI", "status": "completed", "notes": {"simulation": {"accuracy": 0.5}}})
    # A tree read-out (k_max 0) is not a run either, whatever paths its record holds.
    _write(src / "data/tree-experiments/texp-20261220T100000-000007/experiment.json",
           {"area": "MNIST_Digits", "status": "completed", "k_max": 0, "dry_run": False})
    dst = tmp_path / "dst"
    dst.mkdir()
    why = {p.run_id: p.skipped for p in pub.plan_runs(src, dst)}
    assert why["exp-20261220T100000-000002"] == "dry run"
    assert why["exp-20261220T100000-000003"].startswith("not finished")
    assert why["exp-20261220T100000-000004"] == "read-out with no cycle"
    assert why["texp-20261220T100000-000006"] == "simulation"
    assert why["texp-20261220T100000-000007"] == "read-out with no cycle"
    assert "_exp-20261220T100000-000005" not in why


def test_never_overwrites_a_different_folder_and_skips_an_identical_one(tmp_path: Path) -> None:
    src = _source(tmp_path)
    dst = tmp_path / "dst"
    _write(dst / "data/runs" / RUN_A / "summary.json", {"run_id": RUN_A})  # identical
    _write(dst / "policy-graph/Generative_AI/v4.1/root.md", "# another run's v4.1\n")  # collision
    _write(dst / "data/experiments/exp-20260707T000000-july/experiment.json",
           {"area": "Generative_AI", "run_number": 4, "status": "completed", "started_at": "2026-07-07T00:00:00Z"})
    [plan] = [p for p in pub.plan_runs(src, dst) if p.run_id.endswith("000001")]
    assert f"data/runs/{RUN_A}" in plan.same
    assert any("run #4 also names a run on the site from 2026-07-07" in n for n in plan.notes)
    assert any("policy-graph/Generative_AI/v4.1" in p and "other content" in p for p in plan.problems)
    assert pub.apply_plans(src, dst, [plan], tmp_path / "manifests") is None
    assert not (dst / "data/experiments/exp-20261220T100000-000001").exists()
    assert (dst / "policy-graph/Generative_AI/v4.1/root.md").read_text() == "# another run's v4.1\n"


def test_writes_a_home_folder_as_tilde_and_stops_on_a_local_pattern(tmp_path: Path) -> None:
    src = _source(tmp_path)
    home = "/" + "Users" + "/" + "alice" + "/work/x.png"  # built so this file names no home folder
    _write(src / "data/runs" / RUN_B / "votes.jsonl", json.dumps({"path": home}) + "\n")
    dst = tmp_path / "dst"
    dst.mkdir()
    [plan] = pub.plan_runs(src, dst)
    assert not plan.problems
    assert any("home folder path(s) written as ~" in n for n in plan.notes)
    assert "alice" not in " ".join(plan.notes)
    manifest = pub.apply_plans(src, dst, [plan], dst / "local-notes/publish")
    assert manifest is not None
    copied = (dst / "data/runs" / RUN_B / "votes.jsonl").read_text()
    assert "alice" not in copied and json.loads(copied)["path"] == "~/work/x.png"
    assert "alice" in (src / "data/runs" / RUN_B / "votes.jsonl").read_text()  # the source is left as it is
    # A patterns file may hold the home folder itself: it is checked on the text as published.
    home_dir = "/" + "Users" + "/" + "alice"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    [plan2] = pub.plan_runs(src, elsewhere, extra_patterns=[home_dir])
    assert not plan2.problems
    # Published again later, the copy counts as the same folder, not as other content.
    [again] = pub.plan_runs(src, dst)
    assert again.skipped == "already on the site"
    assert pub.rollback(dst, manifest, apply=False)[0].endswith("would be removed")
    _write(src / "data/runs" / RUN_B / "votes.jsonl", json.dumps({"host": "box-7"}) + "\n")
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    [plan] = pub.plan_runs(src, fresh, extra_patterns=["box-7"])
    assert any("pattern 1 of the patterns file" in p for p in plan.problems)
    assert "box-7" not in " ".join(plan.problems)


def test_apply_copies_writes_a_manifest_and_rollback_removes_exactly_that(tmp_path: Path) -> None:
    src = _source(tmp_path)
    dst = tmp_path / "dst"
    _write(dst / "data/experiments/exp-20260707T000000-old/experiment.json", {"status": "completed"})
    plans = pub.plan_runs(src, dst)
    manifest = pub.apply_plans(src, dst, plans, dst / "local-notes/publish")
    assert manifest is not None
    assert (dst / "policy-graph/Generative_AI/v4.1/root.md").is_file()
    assert (dst / "data/runs" / RUN_B / "summary.json").is_file()
    again = pub.plan_runs(src, dst)
    assert again[0].skipped == "already on the site"
    said = pub.rollback(dst, manifest, apply=True)
    assert all(line.endswith("removed") for line in said)
    assert not (dst / "data/experiments/exp-20261220T100000-000001").exists()
    assert not (dst / "policy-graph/Generative_AI/v4.1").exists()
    assert (dst / "data/experiments/exp-20260707T000000-old/experiment.json").is_file()


def test_rollback_leaves_a_folder_changed_since_publishing(tmp_path: Path) -> None:
    src = _source(tmp_path)
    dst = tmp_path / "dst"
    dst.mkdir()
    manifest = pub.apply_plans(src, dst, pub.plan_runs(src, dst), tmp_path / "m")
    _write(dst / "data/runs" / RUN_A / "extra.json", {"later": True})
    said = pub.rollback(dst, manifest, apply=True)
    assert any(RUN_A in line and "left in place" in line for line in said)
    assert (dst / "data/runs" / RUN_A / "extra.json").is_file()


def test_report_only_by_default(tmp_path: Path, capsys) -> None:
    src = _source(tmp_path)
    dst = tmp_path / "dst"
    dst.mkdir()
    assert pub.main(["--source", str(src), "--target", str(dst)]) == 0
    out = capsys.readouterr().out
    assert "1 run(s) ready to publish" in out
    assert not (dst / "data").exists()


def test_a_finished_live_set_of_trees_is_published_whole_and_a_simulated_one_is_not(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    dst.mkdir()
    live = "fexp-20261220T210000-abcdef"
    sim = "fexp-20261220T200000-000000"
    growing = "fexp-20261220T220000-111111"
    for fid, extra in ((live, {"status": "completed", "live": True}), (sim, {"status": "completed", "live": False}),
                       (growing, {"status": "growing", "live": True})):
        _write(src / "data/tree-forests" / fid / "forest.json",
               {"schema": "rush.tree_forest.v1", "forest_id": fid, "area": "MNIST_Digits",
                "started_at": "2026-12-20T21:00:00Z", **extra})
        _write(src / "data/tree-forests" / fid / "trees" / f"{fid}-t1" / "experiment.json", {"status": "completed"})
    plans = {p.run_id: p for p in pub.plan_runs(src, dst)}
    assert plans[live].skipped is None and plans[live].folders == [f"data/tree-forests/{live}"]
    assert plans[live].kind == "forest" and "set of trees" in plans[live].label
    assert plans[sim].skipped == "simulation"
    assert plans[growing].skipped == "not finished (growing)"
