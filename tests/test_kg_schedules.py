"""Keep the public GenAI development report reproducible and private."""
from collections import Counter
import json
from pathlib import Path

import pytest

from scripts import build_kg_schedules as report

ROOT = Path(__file__).resolve().parents[1]


def test_missing_majority_is_neither_a_catch_nor_a_false_alarm():
    truth = {"a": "gen_ai", "b": "not_gen_ai", "c": "not_gen_ai"}
    votes = [{"image_id": item, "model_id": model, "labeler_id": model, "label": label}
             for model, positive in zip(report.MODELS[:2], (True, False))
             for item, label in (("a", "gen_ai"), ("b", "gen_ai"),
                                 ("c", "gen_ai" if positive else "not_gen_ai"))]
    rows = report.scores(votes, truth)
    assert rows[0] == {"model": "panel", "correct": 1, "caught": 1, "false_alarms": 1, "unanswered": 1}
    assert rows[-1]["unanswered"] == len(truth)


def test_protected_images_cannot_be_used_as_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(report.study, "settings", lambda *args: {})
    monkeypatch.setattr(report, "development_batches", lambda *args, **kwargs: [[1]])
    trial = dict(area="Generative_AI", experiment_id=report.RUNS[20], status="completed",
                 dry_run=False, holdout=None, benchmark={"final": {}}, splits={"holdout_locked": True})
    with pytest.raises(ValueError, match="benchmark"):
        report.check_plan(trial, {}, 20)


def test_named_report_counts_all_six_steps_and_excludes_private_data():
    text = (ROOT / "web/kg-schedules.json").read_text()
    assert not any(s in text for s in (
        "dev_golden_", "image_id", "sample_id", "train_ids", "sample_manifest_path",
        "raw_response", "raw_provider", "messages", "base64,", "justification", "policy_quotes",
    ))
    data = json.loads(text)
    assert data["plan"] == report.study.FINGERPRINT
    assert data["haiku"]["requests"] == {report.study.HAIKU: {"10": 20}}
    assert data["haiku"]["n"] == 200 and data["haiku"]["unanswered"] == 0
    seen = {data["haiku"]["run_id"]}
    assert [r["train_batch"] for r in data["runs"]] == [20, 40]
    for run in data["runs"]:
        assert len(run["steps"]) * run["train_batch"] == 80
        assert run["experiment_id"] == report.RUNS[run["train_batch"]]
        cost = run["drafter_cost_usd"]
        for p in run["passes"]:
            assert p["run_id"] not in seen
            seen.add(p["run_id"])
            cost += p["cost_usd"]
            assert set(p["requests"]) == set(report.MODELS)
            for hist in p["requests"].values():
                assert all(1 <= int(size) <= 10 for size in hist)
                assert sum(int(size) * n for size, n in hist.items()) == p["images"]
        assert cost == pytest.approx(run["cost_usd"], abs=.00005)
        retained = run["start"]
        for k, step in enumerate(run["steps"], 1):
            assert step["iteration"] == k and step["rules"]
            assert step["anchors"]["errors"] <= 10 and step["anchors"]["correct"] <= 5
            assert step["training"]["passed"] == bool(step["rows"])
            if step["kept"]:
                assert step["rows"]
                retained = step["first_reading"]
            for name in ("baseline", "rows", "initial_baseline", "first_reading"):
                if step.get(name):
                    assert Counter(r["model"] for r in step[name]) == Counter(["panel", *report.MODELS])
        assert run["final"] == retained
