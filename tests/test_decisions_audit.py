"""Synthetic inputs for the offline report. No local experiment data required."""
import json

import pytest

from scripts import build_decisions_audit as audit


def test_observed_validation_cut_and_choice_tie():
    # The first longest plateau wins, with its upper midpoint.
    pairs = [(0.1, False), (0.2, True), (0.2, False), (0.3, True)]
    assert audit.tune(pairs) == 0.3
    assert audit.predict({"error": None, "probabilities": {"yes": 0.3}}, 0.3) == audit.POS
    digits = dict.fromkeys("0123456789", 0)
    digits.update({"1": 0.5, "7": 0.5})
    assert audit.predict({"error": None, "probabilities": digits, "provider_choice": "7"},
                         None) == "7"


def test_reached_refusal_abstains_and_unused_refusal_preserves_valid_path():
    nodes = {"r": dict(kind="question", question_id="root", node_id="r"),
             "r.y": dict(kind="leaf", label="a"),
             "r.n": dict(kind="question", question_id="left", node_id="r.n")}
    answers = {"root": dict(probability=0.5, error=None, answer="yes"),
               "left": dict(error="refusal", probability=None)}
    assert audit.hard_label(nodes, answers) == "a"
    answers["root"] = dict(probability=0.4, error=None, answer="no")
    assert audit.hard_label(nodes, answers) is None
    counts = audit.accounting([dict(cost_usd=0.000000125, question_errors={"left": "refusal"})])
    assert counts["refusals"] == counts["question_errors"] == 1
    assert counts["cost_usd"] == 0.000000125 and counts["errors"] == 0


def test_binary_missing_and_explicit_unflagged_policy_have_distinct_denominators():
    truth = {"p": audit.POS, "n": audit.NEG}
    votes = {"p": audit.POS, "n": None}
    raw = audit.score(truth, votes, [])
    policy = audit.score(truth, votes, [], fallback_negative=True)
    assert raw["accuracy"] == 0.5 and policy["accuracy"] == 1
    assert raw["coverage"] == policy["coverage"] == 0.5
    assert raw["answered"] == policy["valid_right"] == policy["unanswered"] == 1
    scores = audit.score({i: str(i) for i in range(10)}, dict.fromkeys(range(10), "0"), [])
    assert scores["precision"] == 0.01 and scores["fpr"] == scores["recall"] == 0.1


def test_wrong_ids_labels_fingerprints_and_unknown_charges_rejected():
    sample = {"image_id": "x", "truth": "n"}
    with pytest.raises(ValueError, match="duplicate"):
        audit.index([sample, sample])
    with pytest.raises(ValueError, match="image sets"):
        audit.index([sample], {"z": "n"})
    with pytest.raises(ValueError, match="truth"):
        audit.index([sample], {"x": "p"}, truth=True)
    with pytest.raises(ValueError, match="fingerprint"):
        audit.fingerprint("https://example.invalid/secret")
    for invalid in (None, 0, -1, True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="price"):
            audit.accounting([{"cost_usd": invalid}])


def test_tuned_replay_locks_the_validation_cut_before_scoring_benchmark(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "SIZES", {"validation": 2, "benchmark": 2})
    files = {}
    for model, run_id in zip(audit.APIS, audit.DIRECT[audit.GEN]):
        folder = tmp_path / "zero-shot" / run_id
        files[folder / "run.json"] = dict(
            kind="live", status="finished", run_id=run_id, area=audit.GEN, api=model,
            git_commit=audit.REVISION, split_plan_fingerprint="a" * 64,
            sets=audit.SIZES, concurrency=8, calls_per_image=1, calls=4, cost_usd=0.04,
            scores={s: dict(plain_rule={"right": 1},
                            cut_from_validation=dict(cut=0.3, right=2 if s == "validation" else 1))
                    for s in audit.SIZES})
        files[folder / "calls.jsonl"] = [
            dict(image_id=f"secret-{s}-{label}", set=s, truth=label, api=model,
                 error=None, cost_usd=0.01, probabilities={"yes": p})
            for s, positive in (("validation", 0.3), ("benchmark", 0.2))
            for label, p in ((audit.POS, positive), (audit.NEG, 0.1))]
    for name in ("read", "lines"):
        monkeypatch.setattr(audit, name, files.__getitem__)
    runs, rows = [], []
    audit.direct(tmp_path, audit.GEN, {}, runs, rows)
    assert len(runs) == 2 and len(rows) == 4
    assert rows[1]["threshold"] == 0.3
    assert rows[1]["validation"]["right"] == 2 and rows[1]["benchmark"]["right"] == 1
    assert "secret-" not in json.dumps([runs, rows])


def test_graph_report_counts_shared_router_once_and_excludes_private_inputs(tmp_path, monkeypatch):
    graph = tmp_path / "kg-subgraph" / audit.GRAPH
    tie = tmp_path / "tie-breaks" / audit.GRAPH
    split = "a" * 64
    truth = {"private-1": audit.POS, "private-2": audit.NEG, "private-3": audit.NEG}
    routes = [dict(image_id=i, cost_usd=0.01, probabilities=dict.fromkeys(range(10), 0.1),
                   router=audit.APIS[1], prompt="secret") for i in truth]
    labels = [dict(image_id=i, arm=arm, judge=j, truth=t, cost_usd=1.0, error=None,
                   latency_ms=42 if arm == "full" else 500,
                   label=audit.NEG if j == audit.JUDGES[0] else t, url="https://private")
              for i, t in truth.items() for j in audit.JUDGES for arm in ("full", "subgraph")]
    files = {
        graph / "routing.jsonl": routes,
        graph / "labels.jsonl": labels,
        graph / "summary.json": dict(live=True, area=audit.GEN, role="validation",
                                     max_cost_usd=2.5, run_id=audit.GRAPH,
                                     policy_version="v0.1", split_plan_fingerprint=split,
                                     threshold=0.2, spend_usd=12.03),
        tie / "calls.jsonl": [dict(image_id="private-1", label=audit.POS, cost_usd=0.01, latency_ms=123)],
        tie / "summary.json": dict(source=audit.GRAPH, split_plan_fingerprint=split,
                                   max_cost_usd=0.25,
                                   judges=audit.JUDGES, tiebreaker=audit.THIRD, stop=None,
                                   before={"right": 2}, after={"right": 3}, known_cost_usd=0.01),
    }
    for name in ("read", "lines"):
        monkeypatch.setattr(audit, name, files.__getitem__)
    runs, rows = [], []
    audit.graph_rows(tmp_path, split, truth, runs, rows)
    assert runs[0]["settings"]["subgraph_pair_cost_usd"] == 6.03
    assert runs[-1]["settings"]["median_call_ms"] == {
        audit.JUDGES[0]: 42, audit.JUDGES[1]: 42, audit.THIRD: 123}
    assert sum(r["calls"] for r in runs) == 16
    assert sum(r["cost_usd"] for r in runs) == pytest.approx(12.04)
    assert rows[-1]["benchmark"]["cost_usd"] == 6.01
    assert rows[-1]["benchmark"]["right"] == 3
    export = json.dumps([runs, rows])
    assert all(s not in export for s in ("private", "https:", "secret", "image_id", "truth"))
    files[tie / "calls.jsonl"][0]["image_id"] = "private-2"
    with pytest.raises(ValueError, match="disagreements"):
        audit.graph_rows(tmp_path, split, truth, [], [])
