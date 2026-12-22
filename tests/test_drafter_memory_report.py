"""Paired writer pilot checks using only synthetic data."""
import json
from types import SimpleNamespace

import pytest

from scripts import build_drafter_memory as audit
from scripts import drafter_memory


@pytest.fixture(autouse=True)
def tokenizer(monkeypatch):
    monkeypatch.setattr(audit.kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))


def sample(truth, wrong=()):
    votes = [dict(model_id=m, image_id=i, label=(audit.NEG if y == audit.POS else audit.POS)
                  if (m, i) in wrong else y, confidence=.8, justification="private cue")
             for m in audit.PANEL for i, y in truth.items()]
    return votes, [dict(model_id=v["model_id"], cost_usd=.001) for v in votes]


def test_pool_uses_each_class_denominator_and_actual_pairs():
    first = {"private-a": audit.POS, "private-b": audit.NEG}
    second = {"private-c": audit.POS, "private-d": audit.POS}
    a, b, _ = audit.PANEL
    batches = [
        (first, dict(before=sample(first),
                     control=sample(first, [(a, "private-a"), (b, "private-a")]),
                     memory=sample(first, [(a, "private-b"), (b, "private-b")]))),
        (second, dict(before=sample(second), control=sample(second), memory=sample(second))),
    ]
    totals = audit.pooled(batches)
    assert totals["n"] == 4 and totals["positives"] == 3 and totals["negatives"] == 1
    assert totals["control"][0]["recall"] == pytest.approx(2 / 3)
    assert totals["control"][0]["fpr"] == 0 and totals["memory"][0]["fpr"] == 1
    assert totals["comparison"][0] == dict(model="panel", fixed=1, lost=1, common=4)
    assert totals["comparison"][-1]["lost"] == totals["comparison"][-1]["fixed"] == 0
    assert "private" not in json.dumps(totals)
    with pytest.raises(ValueError, match="repeated"):
        audit.pooled(batches + batches)


def test_failed_arm_prevents_unmatched_comparisons():
    truth = {"private": audit.NEG}
    inputs = dict(before=sample(truth), control=sample(truth), memory=None)
    rows = audit.scores(truth, inputs)
    assert rows["comparison"] is rows["memory"] is None
    assert rows["control"][0]["correct"] == 1
    assert audit.pooled([(truth, inputs)])["n"] == 0
    inputs["control"][0].pop()
    with pytest.raises(ValueError, match="Missing"):
        audit.scores(truth, inputs)


@pytest.fixture
def trial(tmp_path, monkeypatch):
    obj = object.__new__(audit.Pilot)
    obj.folder = obj.root = tmp_path
    folder = obj.root / "k2-control"
    (folder / "agents").mkdir(parents=True)
    meta = dict(iteration=2, arm="control", valid=False, order=1, seconds=1.2,
                model=audit.WRITER, run_id=None, version=None)
    (folder / "receipt.json").write_text(json.dumps(meta))
    writer = dict(run_id=audit.RUN, batch_index=2, image_id="k2-drafter-0", model_id=audit.WRITER,
                  cost_usd=.01, input_tokens=250, cached_input_tokens=240, output_tokens=40)
    (folder / "costs.jsonl").write_text(json.dumps(writer) + "\n")
    messages = [dict(role="user", content="private")]
    transcript = dict(k=2, role="drafter", messages=messages, raw_response="private invalid response")
    (folder / "agents" / "k2-drafter.json").write_text(json.dumps(transcript))
    monkeypatch.setattr(drafter_memory, "messages_for", lambda *args: messages)
    return obj, folder


def test_invalid_proposal_still_charged_without_judging(trial):
    obj, _ = trial
    row, scored = obj.arm(2, "control", ["private"])
    assert scored is None and row["valid"] is False and row["run_id"] is None
    assert row["cost_usd"] == row["drafter_cost_usd"] == .01 and row["judge_cost_usd"] == 0
    assert row["cached_input_tokens"] == 240
    assert "private" not in json.dumps(row)


@pytest.mark.parametrize("change", ["packet", "order", "role", "repeated", "usage", "worker"])
def test_detect_changed_setup(trial, change):
    obj, folder = trial
    if change == "packet":
        path = folder / "agents" / "k2-drafter.json"
        row = audit.read(path)
        row["messages"][0]["content"] += "extra"
    elif change in ("order", "worker"):
        path = folder / "receipt.json"
        row = audit.read(path)
        if change == "order":
            row["order"] = 2
        else:
            row["run_id"] = "20261222T012345-00000000"
    else:
        path = folder / "costs.jsonl"
        row = audit.read(path)
        if change == "role":
            row["image_id"] = "k2-gate-0"
        elif change == "usage":
            row["cached_input_tokens"] = 251
    path.write_text((json.dumps(row) + "\n") * (2 if change == "repeated" else 1))
    with pytest.raises(ValueError):
        obj.arm(2, "control", ["private"])


def test_new_valid_rule_must_be_reviewed(tmp_path, monkeypatch):
    (tmp_path / "GA.root.md").write_text(audit.start_empty.ROOT)
    (tmp_path / "edges.json").write_text("[]")
    monkeypatch.setattr(audit, "BASE", tmp_path)
    raw = json.dumps(dict(title="Lines", polarity="positive", summary="Follow visible lines.",
                          rule="Check the edge unless the view is obstructed."))
    with pytest.raises(ValueError, match="Unreviewed"):
        audit.proposal(raw, tmp_path / "candidate", 2, "control", True, [])


def test_pilot_cost_does_not_rebill_run_19(monkeypatch):
    obj = object.__new__(audit.Pilot)
    obj.truth = {str(k): audit.NEG for k in audit.STEPS}
    obj.state = dict(judge_requests=[dict(run_id="original")])
    assert audit.sequence(2) == audit.sequence(4) == ("control", "memory")
    assert audit.sequence(3) == audit.sequence(5) == ("memory", "control")

    def batch(k):
        values = dict(cost_usd=.11, judge_cost_usd=.01, drafter_cost_usd=.10,
                      input_tokens=1024, cached_input_tokens=0, output_tokens=50, valid=True)
        truth = {str(k): audit.NEG}
        step = dict(cost_usd=.22, drafter_cost_usd=.20, judge_cost_usd=.02,
                    before=[dict(cost_usd=.5)],
                    control=dict(run_id=f"{k}-control", **values), memory=dict(run_id=f"{k}-memory", **values))
        return step, (truth, {arm: sample(truth) for arm in ("before", *audit.ARMS)})

    monkeypatch.setattr(obj, "batch", batch)
    result = obj.report()
    assert result["training_only"] and not result["promoted"]
    assert result["cost_usd"] == .88 and result["drafter_cost_usd"] == .80
    assert result["before_cost_usd"] == 2 and result["costs_by_arm"]["memory"]["cost_usd"] == .44
    obj.state["judge_requests"].append(dict(run_id="3-control"))
    with pytest.raises(ValueError, match="Reused"):
        obj.report()
