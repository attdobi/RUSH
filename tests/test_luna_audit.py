"""Synthetic judge requests only. The public audit contains aggregate fields."""
import json

import pytest

from scripts import build_luna_audit as audit


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def study(tmp_path, monkeypatch):
    # A tiny complete gate with two requests per standard pass. Put the second
    # request first on disk to simulate concurrent completion out of order.
    truth = {f"private-{i}": audit.POS if i % 2 == 0 else audit.NEG for i in range(20)}
    hashes = {k: "private-hash-" + k for k in truth}
    pins = {"order": "private-order", "plan": "private-plan", "policy": "private-policy"}
    node = "GA.negative.authentic_photo"
    monkeypatch.setattr(audit, "frozen_inputs", lambda _: (truth, hashes, pins, {node: "True wording."}))
    nonce = 0
    for name, keys in audit.ROUNDS.items():
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        ids = {}
        for key in keys:
            nonce += 1
            ids[key] = f"20261222T010000-{nonce:08x}"
            haiku, gemini = key.startswith("haiku_"), key.startswith("gemini_")
            finish = "end_turn" if haiku else "FinishReason.STOP" if gemini else "stop"
            size = 1 if key == "direct" else 10
            groups = []
            for i, (item, expected) in enumerate(truth.items()):
                if i % size == 0:
                    groups.append(dict(arm=key, group=i // size, run_id=ids[key], rows=[]))
                label = expected
                if (key == "standard" and i == 0) or (key == "gemini_standard" and i in (0, 2)):
                    label = audit.NEG
                if key == "haiku_plain" and i == 1:
                    label = audit.POS
                row = dict(image_id=item, hash=hashes[item], label=label, error=None, cost=.001,
                           inputs=i, outputs=2, attempts=2 if i < 10 else 1, reason="private reason")
                if key == "direct":
                    row["yes"] = .5 if label == audit.POS else .49
                else:
                    row.update(finish=finish, l2=node)
                if name != ".":
                    row.update(cached=10, written=1, citations=[node],
                               quotes=["True wording." if i % 2 else "true wording."])
                groups[-1]["rows"].append(row)
            write(folder / (key + ".jsonl"), reversed(groups))
        (folder / "design.json").write_text(json.dumps(dict(**pins, ids=ids)))
    return tmp_path


def test_distinct_models_pairs_and_request_units(study):
    report = audit.build(study)
    assert report["schema"] == "rush.judge-audit/1" and report["n"] == 20
    assert "private" not in json.dumps(report) and "wording" not in json.dumps(report)
    rows = {p["key"]: p for p in report["passes"]}
    assert len(rows) == 24 and report["cost_usd"] == pytest.approx(.48)
    assert rows["standard"]["missed_as_authentic"] == 1
    assert rows["standard"]["exact_quotes"] is rows["standard"]["cached_tokens"] is None
    assert rows["warm"]["exact_quotes"] == 10 and rows["warm"]["fixed"] == 1
    assert rows["gemini_plain"]["fixed"] == rows["gemini_apply"]["fixed"] == 2
    assert rows["haiku_plain"]["fixed"] == 0 and rows["haiku_plain"]["broken"] == 1
    assert rows["haiku_plain"]["exact_quotes"] is rows["haiku_plain"]["missed_as_authentic"] is None
    for key in ("warm", "gemini_evidence", "haiku_evidence"):
        row = rows[key]
        assert row["correct"] == 20 and row["caught"] == 10 and row["false_alarms"] == 0
        assert row["requests"] == row["normal_stops"] == 2 and row["attempts"] == 3
        assert row["inputs_max"] == (255 if key.startswith("haiku") else 145)
        assert row["outputs_max"] == 20 and row["cached_tokens"] == 200 and row["write_tokens"] == 20
    assert rows["direct"]["normal_stops"] is rows["direct"]["outputs_max"] is None
    assert rows["direct"]["requests"] == rows["direct"]["correct"] == 20


def test_panel_pairs_by_image_only_once_per_judge(study):
    for model in ("gemini", "haiku"):
        path = study / "explicit" / f"{model}_apply.jsonl"
        groups = audit.records(path)
        groups[-1]["rows"][3]["label"] = audit.POS
        write(path, groups if model == "gemini" else reversed(groups))
    results = audit.build(study)["panel"]
    assert [r["key"] for r in results] == ["plain", "standard", "apply", "compact_kg", "evidence"]
    assert results[0] == dict(key="plain", correct=20, caught=10, false_alarms=0,
                              unanswered=0, fixed=1, broken=0)
    assert results[1] == dict(key="standard", correct=19, caught=9, false_alarms=0,
                              unanswered=0, fixed=0, broken=0)
    assert results[2] == dict(key="apply", correct=19, caught=10, false_alarms=1,
                              unanswered=0, fixed=1, broken=1)


def test_panel_requires_every_vote_even_when_two_agree(study):
    path = study / "panel" / "haiku_plain.jsonl"
    groups = audit.records(path)
    groups[0]["rows"][0].update(label=None, error="missing")
    write(path, groups)
    with pytest.raises(ValueError, match="Missing vote"):
        audit.build(study)


@pytest.mark.parametrize("mutation", [
    lambda groups: groups.pop(),
    lambda groups: groups[0].update(group=0),
    lambda groups: groups[0].update(run_id="other"),
    lambda groups: groups[0].update(arm="other"),
    lambda groups: groups[0]["rows"].reverse(),
    lambda groups: groups[0]["rows"][0].update(image_id="sealed"),
    lambda groups: groups[0]["rows"][0].update(hash="other"),
    lambda groups: groups[0]["rows"][0].update(attempts=8),
    lambda groups: groups[0]["rows"][0].update(cost=float("nan")),
    lambda groups: groups[0]["rows"][0].update(label="other"),
    lambda groups: groups[0]["rows"][0].update(finish="length"),
])
def test_wrong_evidence_never_yields_partial_report(study, mutation):
    path = study / "plain.jsonl"
    groups = audit.records(path)
    mutation(groups)
    write(path, groups)
    with pytest.raises(ValueError):
        audit.build(study)


def test_unsupported_polarity_and_different_policy_rejected(study):
    path = study / "direct.jsonl"
    groups = audit.records(path)
    groups[0]["rows"][0]["yes"] = 1
    write(path, groups)
    with pytest.raises(ValueError, match="Decisions score"):
        audit.build(study)
    design = study / "design.json"
    design.write_text(json.dumps({**json.loads(design.read_text()), "policy": "other"}))
    with pytest.raises(ValueError, match="design"):
        audit.build(study)


def test_quote_must_come_from_the_cited_primary_node():
    nodes = {"a": "A rule.", "b": "Other wording."}
    row = dict(l2="a", citations=["a", "b"], quotes=["", "Other wording."])
    assert not audit.exact_quote(row, nodes)
    row["quotes"].append("A rule.")
    assert audit.exact_quote(row, nodes)
    row["citations"] = ["b"]
    assert not audit.exact_quote(row, nodes)


@pytest.mark.parametrize("overlap", ["fit", "validation", "hash"])
def test_invalid_split_stops_before_loading_images(tmp_path, monkeypatch, overlap):
    plan = dict(area=audit.AREA, gate_ids=list(range(200)), fit_ids=list(range(200, 280)),
                validation_ids=[300], leak_checks={"sha256_disjoint": overlap != "hash"})
    if overlap != "hash":
        plan[overlap + "_ids"][0] = 0
    monkeypatch.setattr(audit.study, "archived_available", lambda area: True)
    monkeypatch.setattr(audit.study, "load_split_plan", lambda path: plan)
    with pytest.raises(ValueError, match="split"):
        audit.frozen_inputs(tmp_path)


def test_published_instructions_match_production_and_frozen_variants():
    from scripts import luna_prompts as prompts
    from pipeline.providers import kg_label
    from pipeline.providers.batch_results import batch_prompt
    from pipeline.providers.ontology import GENAI_ONTOLOGY

    policy = audit.load_policy_markdown(audit.DEFAULT_POLICY_GRAPH_DIR)
    assert prompts.prompts("apply", policy) == kg_label.prompt(policy)
    assert prompts.prompts("standard", policy) == batch_prompt(GENAI_ONTOLOGY, policy)
    assert prompts.follow_up("cold", policy) == prompts.follow_up("warm", policy)
    data = json.loads((audit.REPO_ROOT / "web/judge-prompts.json").read_text())
    assert data == prompts.templates()
    for arm, entry in data["genai"].items():
        if arm == "direct":
            assert entry["question"] == prompts.QUESTION.instructions
            continue
        text = entry["user"]
        for marker, bundle in data["policies"].items():
            text = text.replace(marker, bundle)
        render = prompts.follow_up if arm in prompts.FOLLOW_UP else prompts.prompts
        assert (entry["system"], text) == render(arm, policy)
