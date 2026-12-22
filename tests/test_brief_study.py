"""Only synthetic development evidence. Never read real study records or load a tokenizer."""
import json
from types import SimpleNamespace

import pytest

from scripts import build_brief_study as audit


@pytest.fixture
def controls(tmp_path, monkeypatch):
    truth = {f"private-{i}": audit.POS if i % 2 == 0 else audit.NEG for i in range(20)}
    records = [SimpleNamespace(sample_id=i, sme_label=y, split="dev_golden") for i, y in truth.items()]
    pins = dict(plan="split", order="sequence", policy="seed")
    policy = "private seed policy"
    pairs = audit.prompts(policy)
    hashes = {a: audit.digest("\n".join(p)) for a, p in pairs.items()}
    hashes["old"] = hashes["label"]
    monkeypatch.setattr(audit, "load_policy_markdown", lambda _: policy)
    monkeypatch.setattr(audit, "frozen_inputs", lambda _: (truth, {}, pins, None))
    monkeypatch.setattr(audit, "load_records", lambda _: records)
    monkeypatch.setattr(audit, "_mixed_order", lambda items: items)
    monkeypatch.setattr(audit.kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    tests = {}
    for name, arms in (("controls", audit.CONTROLS), ("plainbrief", ["bare"] * 2), ("attached", ["attached"] * 2)):
        root = tmp_path / name
        root.mkdir()
        design = dict(**pins, models=list(audit.PANEL), sequence=arms, prompts=hashes)
        (root / "design.json").write_text(json.dumps(design))
        for i, arm in enumerate(arms):
            rid = f"20261222T010000-{len(tests):08x}"
            tests[rid] = arm
            meta = dict(index=i, arm=arm, size=10, seconds=5, repeat=arms[:i+1].count(arm), run_id=rid)
            (root / f"pass-{i}.json").write_text(json.dumps(meta))

    def collect(rid, ids, hashes, *, groups, models, prompt, version):
        assert ids == truth.keys() and [len(g) for g in groups] == [10, 10]
        brief = tests[rid] in {"brief", "bare"}
        assert version == "v0.1" and prompt == (audit.kg_label.BRIEF if brief else audit.kg_label.VERSION)
        votes, bill = [], []
        for model in models:
            for key, y in truth.items():
                if tests[rid] == "plain" and key == "private-0":
                    y = audit.NEG
                if tests[rid] == "attached" and key == "private-1" and model != audit.PANEL[-1]:
                    y = audit.POS
                v = dict(model_id=model, image_id=key, label=y)
                if brief:
                    v.update(confidence=.9, justification="private cue", justification_too_long=key == "private-1")
                votes.append(v)
                bill.append(dict(model_id=model, cost_usd=.001))
        return votes, bill, dict(run_id=rid, images=len(ids), errors=0, cost_usd=len(bill)*.001)

    monkeypatch.setattr(audit, "collect", collect)
    return tmp_path


def test_controls_only_is_paired_billed_once_and_scrubbed(controls):
    report = audit.build(controls, controls_only=True)
    assert report["growth"] is report["labels_growth"] is None
    assert report["cost_usd"] == report["controls_cost_usd"] == .64
    assert len(report["passes"]) == 12 and len(report["comparisons"]) == 6
    assert "private" not in json.dumps(report)
    assert report["prompts"]["attached"]["user"] == report["prompts"]["plain"]["user"] + "\n\n[POLICY DOCUMENT]"
    for p in report["passes"]:
        row = p["rows"][0]
        if p["arm"] == "old":
            assert len(p["rows"]) == 1 and row["model"] == audit.study.GEMINI
            continue
        assert row["model"] == "panel" and row["cost_usd"] == .06
        if p["arm"] == "attached":
            assert row["recall"] == 1 and row["fpr"] == .1
        if p["arm"] in ("brief", "bare"):
            assert (row["cues"], row["shortened"], row["max_tokens"]) == (60, 3, 2)
    for pair in report["comparisons"]:
        if pair["after"] == "attached":
            assert pair["rows"][0] == dict(model="panel", fixed=1, lost=1, common=20)
            assert pair["rows"][-1]["lost"] == 0


@pytest.mark.parametrize("change", ["extra", "reorder", "duplicate", "digest", "split"])
def test_reject_changed_controls(controls, change):
    root = controls / "attached"
    if change == "extra":
        (root / "pass-2.json").write_text("{}")
    elif change == "digest":
        path = root / "design.json"
        data = audit.read(path)
        data["prompts"]["attached"] = "other"
        path.write_text(json.dumps(data))
    elif change == "split":
        audit.load_records(None)[0].split = "reserved"
    else:
        path = root / "pass-1.json"
        data = audit.read(path)
        if change == "reorder":
            data["repeat"] = 1
        else:
            data["run_id"] = audit.read(root / "pass-0.json")["run_id"]
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        audit.build(controls, controls_only=True)


def test_rechecks_require_original_request_peers_per_model():
    groups = [["a", "b"], ["c"]]
    rows = [dict(model_id=m, batch_index=k, image_id=i)
            for m in audit.PANEL for k, group in enumerate(groups) for i in group]
    audit.verify_groups(rows[::-1], audit.PANEL, groups)
    rows[-1]["batch_index"] = 0
    with pytest.raises(ValueError, match="membership"):
        audit.verify_groups(rows, audit.PANEL, groups)


def test_oversized_cue_or_unexpected_evidence_fails(controls):
    for cue in ("", "word " * 26):
        with pytest.raises(ValueError):
            audit.evidence([dict(justification=cue, confidence=.1)], True)
    with pytest.raises(ValueError):
        audit.evidence([dict(confidence=.1)], False)
    assert audit.evidence([dict(confidence=.1, justification_too_long=True)], True)["shortened"] == 1


def test_stopped_child_costs_included_without_partial_scores(monkeypatch):
    runner = object.__new__(audit.Growth)
    runner.number, runner.run, runner.folder = 17, "example", audit.SEED
    runner.version, runner.validation = audit.SEED, {}
    runner.current = runner.initial = []
    runner.state = dict(status="stopped", k_max=5, area="Generative_AI", current_version=audit.SEED.name,
                        cycles=[dict(k=i, status=status) for i, status in enumerate(
                            ("start", "skipped", "skipped", "stopped"))],
                        drafter_model="drafter", cost_usd_total=.8,
                        judge_requests=[dict(run_id=str(i), label="train") for i in range(4)] +
                        [dict(run_id="child", label="k3 draft screen 1 (interrupted)")])
    runner.state["cycles"][-1].update(drafter={"n_calls": 1}, draft_validation=[{}])
    runner.passes = [dict(run_id=str(i), iteration=i, cost_usd=.1) for i in range(4)]
    monkeypatch.setattr(audit, "size", lambda _: (1, 0))
    monkeypatch.setattr(audit, "scored", lambda *args: [])
    monkeypatch.setattr(audit, "lines", lambda _: [dict(batch_index=i, run_id="example", model_id="drafter",
                                                      cost_usd=.1) for i in range(1, 4)])

    def record(rid, k, role, **kwargs):
        runner.passes.append(dict(run_id=rid, iteration=k, cost_usd=.1))

    def step(c):
        if c["status"] == "stopped":
            return runner.interrupted(c, set(), {"iteration": c["k"]})
        return dict(iteration=c["k"], attempts=1, cost_usd=.2)

    monkeypatch.setattr(runner, "read", record)
    monkeypatch.setattr(runner, "step", step)
    result = runner.report()
    assert result["status"] == "stopped" and len(result["steps"]) == 2
    assert result["cost_usd"] == .8 and result["interrupted"]["cost_usd"] == .3
    assert "rows" not in result["interrupted"] and result["passes"][-1]["run_id"] == "child"
    runner.passes.pop()
    runner.state["judge_requests"].append(dict(label="stray", run_id="unknown"))
    with pytest.raises(ValueError, match="Missing reading"):
        runner.report()
