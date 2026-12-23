"""Small, entirely synthetic records for the cold-start export."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import build_cold_start as audit


@pytest.fixture
def seed(tmp_path):
    root = tmp_path / "v0.0"
    root.mkdir()
    (root / "GA.root.md").write_text(audit.start_empty.ROOT)
    (root / "edges.json").write_text("[]")
    return root


@pytest.fixture(autouse=True)
def tokenizer(monkeypatch):
    monkeypatch.setattr(audit.kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))


def test_no_hidden_seed_rules(seed):
    prompts = audit.seed_prompts(seed)
    assert prompts["user"] == audit.QUESTION.instructions
    assert prompts["writer"] == audit.start_empty.SYSTEM
    assert "[POLICY DOCUMENT]" not in json.dumps(prompts)
    (seed / "extra.md").write_text("old graph")
    with pytest.raises(ValueError, match="task root"):
        audit.seed_prompts(seed)


def test_reject_overlap_before_opening_records():
    plan = dict(fingerprint=audit.study.FINGERPRINT, development_only=True,
                leak_checks={"sha256_disjoint": True}, fit_ids=list(range(80)),
                gate_ids=list(range(80, 280)), validation_ids=[123])
    with pytest.raises(ValueError, match="split"):
        audit.development_inputs(plan)


@pytest.mark.parametrize("change", [None, "title", "summary", "policy", "attempt"])
def test_only_reviewed_response_matching_served_rule(tmp_path, seed, monkeypatch, change):
    doc = dict(summary="Compare the outline across a joint.", title="Joint outlines",
               rule="Check both edges unless the view is obstructed.", polarity="positive")
    raw = json.dumps(doc)
    monkeypatch.setattr(audit, "REVIEWED", {(1, 1): audit.digest(raw)})
    files, _, _ = audit.start_empty.parse(raw, base_dir=seed)
    d = tmp_path / "candidates" / "k1-screen1"
    d.mkdir(parents=True)
    (d / "GA.root.md").write_text(audit.start_empty.ROOT)
    (d / "edges.json").write_text("[]")
    for name, text in files.items():
        (d / name).write_text(text + ("private" if change == "policy" else ""))
    if change in ("title", "summary"):
        doc[change] = "Private content"
    source = dict(messages=[dict(role="user", content="private")], raw_response=json.dumps(doc))
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "k1-drafter.json").write_text(json.dumps(source))
    if change:
        with pytest.raises(ValueError, match="Unreviewed|differs"):
            audit.reviewed_rule(tmp_path, seed, 1, 2 if change == "attempt" else 1)
    else:
        row = audit.reviewed_rule(tmp_path, seed, 1, 1)
        assert row == dict(node=doc["title"], text=doc["rule"], rule=doc["summary"],
                           added=True, polarity="positive")


def test_paired_counts_separate_each_judge_from_panel():
    truth = {"private-a": audit.POS, "private-b": audit.NEG}

    def votes():
        return [dict(model_id=m, image_id=i, label=y, confidence=.8, justification="private cue")
                for m in audit.PANEL for i, y in truth.items()]

    before, after = votes(), votes()
    before[0]["label"] = before[2]["label"] = audit.NEG
    after[3]["label"] = audit.POS
    baseline, rows = audit.ColdStart.score_pair(before, after, truth)
    assert [v["recall"] for v in baseline] == [0, 0, 0, 1]
    assert [(v["fixed"], v["lost"]) for v in rows] == [(1, 0), (1, 0), (1, 1), (0, 0)]
    assert rows[0]["cues"] == 6 and "private" not in json.dumps(rows + baseline)


@pytest.fixture
def writer(tmp_path, seed):
    runner = object.__new__(audit.ColdStart)
    runner.state = dict(cycles=[])
    runner.version, runner.folder = seed, tmp_path
    runner.truth = {"private-a": audit.POS, "private-b": audit.NEG}
    records = [dict(image_id=i, sme_truth=y) for i, y in runner.truth.items()]
    c = dict(k=1, anchors=records[:1], aligned_anchors=records[1:],
             drafter_evidence=dict(misaligned_images=1, aligned_images=1),
             drafter_feedback=dict(edit_history_rows=0, current_recall=.9, current_fpr=.01, error_mix={}))
    votes = [dict(model_id=m, image_id=i, label=y, confidence=.8, justification="private cue")
             for m in audit.PANEL for i, y in runner.truth.items()]
    votes[0]["label"] = votes[2]["label"] = audit.NEG
    items = [dict(**r, votes=[dict(model=v["model_id"], label=v["label"], confidence=v["confidence"],
                                    justification=v["justification"]) for v in votes if v["image_id"] == r["image_id"]])
             for r in records]
    items[0]["decision_counts"] = dict(right=1, wrong=2)
    items[1]["decision_counts"] = dict(right=3, wrong=0)
    packet = dict(cycle_k=1, base_version=seed.name, misaligned_samples=items[:1], aligned_samples=items[1:],
                  error_mix={}, gate_context=dict(current_recall=.9, current_fpr=.01))
    parts = [dict(type="text", text=json.dumps(dict(policy_markdown=audit.writer_markdown(seed)))),
             dict(type="text", text=json.dumps(packet))]
    for r in records:
        parts.extend([dict(type="text", text=f"anchor {r['image_id']} — SME truth: {r['sme_truth']}"),
                      dict(type="image_url", image_url={"url": "<image-bytes-omitted>"})])
    messages = [dict(role="system", content=audit.start_empty.SYSTEM), dict(role="user", content=parts)]
    (tmp_path / "agents").mkdir()
    return runner, c, votes, messages


@pytest.mark.parametrize("change", [None, "image", "message", "cue", "confidence", "split", "feedback"])
def test_writer_requires_images_votes_and_correct_contrasts(writer, change):
    runner, cycle, votes, messages = writer
    train = set(runner.truth)
    if change == "image":
        messages[1]["content"].pop()
    elif change == "message":
        messages[0]["content"] = "previous system"
    elif change == "cue":
        votes[3]["justification"] = "different"
    elif change == "confidence":
        votes[1]["confidence"] = .4
    elif change == "split":
        train.remove("private-a")
    elif change == "feedback":
        cycle["drafter_feedback"]["current_fpr"] = .2
    (runner.folder / "agents" / "k1-drafter.json").write_text(json.dumps(dict(messages=messages)))
    if change:
        with pytest.raises(ValueError):
            runner.writer_context(cycle, {}, train, votes)
    else:
        context = runner.writer_context(cycle, {}, train, votes)
        a = context["anchors"]
        assert a["panel_errors"] == a["correct"] == 1 and a["images"] == 2
        assert a["wrong_votes"] == 2 and a["correct_votes"] == 4
        assert a["cues"] == a["confidence_scores"] == 6 and a["max_tokens"] == 2
        assert "private" not in json.dumps(context)


def test_no_unfinished_results_by_default():
    runner = object.__new__(audit.ColdStart)
    runner.state = {"cycles": [{"k": 0}, {"k": 1, "status": "open"}], "status": "running"}
    with pytest.raises(ValueError, match="Unfinished"):
        runner.report()


def test_wide_uses_the_same_fit_order_in_two_groups_of_40(tmp_path, seed, monkeypatch):
    from scripts import build_brief_study as shared

    plan = dict(fit_ids=[str(i) for i in range(80)], development_only=True, seed=42)
    original = audit.development_batches(plan, batch_n=16, steps=5, seed=42)
    (tmp_path / "wide").mkdir()
    (tmp_path / "wide" / "id").write_text(audit.WIDE_RUN)
    monkeypatch.setattr(audit, "BASE", seed)
    monkeypatch.setattr(audit.study, "load_split_plan", lambda _: plan)
    monkeypatch.setattr(audit, "development_inputs", lambda _, **kw: ({}, {}))
    monkeypatch.setattr(audit.ColdStart, "initialize", lambda *a, **kw: None)
    obj = audit.ColdStart(tmp_path, wide=True)
    assert (obj.number, obj.train_batch, obj.planned_steps) == (20, 40, 2)
    assert [len(g["train_ids"]) for g in obj.training] == [40, 40]
    assert [i for g in obj.training for i in g["train_ids"]] == sum(original, [])
    obj.records = [SimpleNamespace(sample_id=i) for i in plan["fit_ids"]]
    obj.passes, obj.hashes = [], {}

    def collect(rid, ids, hashes, *, groups, **kwargs):
        assert [len(g) for g in groups] == [10] * 4 and set(sum(groups, [])) == ids
        return [], [], {"run_id": rid}

    monkeypatch.setattr(shared, "collect", collect)
    obj.read("example", 1, "Training", train=set(obj.training[0]["train_ids"]))
    with pytest.raises(ValueError, match="run 19 only"):
        audit.build(tmp_path, replay=True, wide=True)


@pytest.mark.parametrize("errors,fixed,lost,passed,phrase", [
    (0, 0, 0, False, "no panel errors"),
    (0, 0, 2, False, "2 new training errors"),
    (2, 0, 1, False, "1 new training error and fixed none"),
    (2, 1, 1, False, "as many"),
    (2, 0, 0, False, "No panel decisions changed"),
    (2, 1, 0, True, "advanced to development validation"),
])
def test_wide_distinguishes_training_outcomes(errors, fixed, lost, passed, phrase):
    screen = dict(panel_errors_before=errors, fixed=fixed, newly_wrong=lost, passed=passed)
    assert phrase in audit.training_reason(screen)


def test_unanimous_training_batch_skips_writer_but_needs_every_label(monkeypatch):
    obj = object.__new__(audit.ColdStart)
    obj.number, obj.version = 20, audit.BASE
    obj.truth = {str(i): audit.NEG for i in range(40)}
    obj.training = [dict(train_ids=list(obj.truth))]
    votes = [dict(image_id=i, label=v, model_id=m) for i, v in obj.truth.items() for m in audit.PANEL]
    monkeypatch.setattr(obj, "read", lambda *args, **kw: votes)
    cycle = dict(k=1, status="no_misalignments", train_ids=list(obj.truth), train_run_id="example",
                 generator_before="v0.0")
    step = obj.step(cycle)
    assert step["attempts"] == step["panel_errors_before"] == 0 and not step["screens"]
    assert step["validation"] is None and not step["writer_prompt_verified"]
    votes[0]["label"] = audit.POS
    with pytest.raises(ValueError, match="unanimous"):
        obj.step(cycle)


@pytest.fixture
def expanded(tmp_path, monkeypatch):
    from pipeline.experiment.split_plan import SCHEMA, plan_fingerprint

    def ids(role):
        return [f"private-{role}-{i}" for i in range(200)]

    plan = dict(schema=SCHEMA, area="Generative_AI", seed=42, fit_ids=ids("fit"), gate_ids=ids("gate"),
                validation_ids=ids("protected"), pool_split="dev_golden", validation_split="holdout",
                development_only=True, counts=dict(fit=200, gate=200, validation=200),
                leak_checks=dict(base=audit.study.FINGERPRINT, id_and_source_history=True, sha256_disjoint=True,
                                 retained_original_fit=78, retained_gate=197, historical_fit_in_gate=0,
                                 historical_gate_in_fit=0, protected_role_overlap=0))
    plan["fingerprint"] = plan_fingerprint(plan)
    monkeypatch.setattr(audit, "EXPANDED_PLAN", plan["fingerprint"])
    manifest = tmp_path / "examples.jsonl"
    monkeypatch.setattr(audit.study, "GENAI_PORTABLE_MANIFEST", manifest)
    records = [dict(sample_id=i, split="dev_golden", repo_rel_path=i, sha256=audit.digest(i),
                    source_sha256=audit.digest("source-" + i),
                    label="ai_generated" if n % 2 else "not_ai_generated")
               for n, i in enumerate(plan["fit_ids"] + plan["gate_ids"])]
    # This record has no label or path and cannot be coerced into a scored sample.
    records.append(dict(sample_id=plan["validation_ids"][0], split="holdout"))
    return plan, records, manifest


def test_expanded_batches_and_run_pin(expanded, tmp_path, seed, monkeypatch):
    plan, records, manifest = expanded
    manifest.write_text("\n".join(map(json.dumps, records)))
    (tmp_path / audit.EXPANDED_FILE).write_text(json.dumps(plan))
    (tmp_path / "expanded").mkdir()
    run = tmp_path / "expanded" / "id"
    run.write_text(audit.WIDE_RUN)
    monkeypatch.setattr(audit, "EXPANDED_RUN", "right-run")
    with pytest.raises(ValueError, match="Unknown cold start"):
        audit.ColdStart(tmp_path, expanded=True)
    run.write_text("right-run")
    monkeypatch.setattr(audit, "BASE", seed)

    def initialize(obj, observed, truth, hashes, *, records, fingerprint, **settings):
        assert observed == plan and fingerprint == plan["fingerprint"] and settings["cold_start"]
        assert {r.sample_id for r in records} == set(plan["fit_ids"] + plan["gate_ids"])
        obj.state = dict(split_plan=audit.plan_summary(plan))

    monkeypatch.setattr(audit.ColdStart, "initialize", initialize)
    monkeypatch.setattr(audit, "development_inputs", lambda p, **kw: ({}, {}))
    obj = audit.ColdStart(tmp_path, expanded=True)
    assert (obj.number, obj.train_batch, obj.planned_steps) == (21, 40, 5)
    assert [g["train_ids"] for g in obj.training] == audit.development_batches(plan, batch_n=40, steps=5, seed=42)
    with pytest.raises(ValueError, match="run 19 only"):
        audit.build(tmp_path, expanded=True, replay=True)
    with pytest.raises(ValueError, match="Choose one"):
        audit.ColdStart(tmp_path, expanded=True, wide=True)


@pytest.mark.parametrize("change", ["fingerprint", "cross", "history", "source", "class", "role", "missing"])
def test_expanded_rejects_changed_plan_or_source_before_images(expanded, change):
    plan, records, manifest = expanded
    if change == "fingerprint":
        plan["fit_ids"][0] = "substitution"
    elif change == "cross":
        plan["fit_ids"][0] = plan["gate_ids"][0]
    elif change == "history":
        plan["leak_checks"]["historical_gate_in_fit"] = 1
    elif change == "source":
        records[0]["source_sha256"] = records[200]["source_sha256"]
    elif change == "class":
        records[0]["label"] = records[1]["label"]
    elif change == "role":
        records[0]["split"] = "holdout"
    else:
        records.pop(1)
    manifest.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError):
        audit.expanded_records(plan)


def test_wide_review_pin_cannot_approve_expanded_draft(tmp_path, seed, monkeypatch):
    raw = json.dumps(dict(summary="Look for edge continuity.", title="Edges",
                          rule="Check both edges unless the view is obstructed.", polarity="positive"))
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "k1-drafter.json").write_text(json.dumps(dict(messages=[], raw_response=raw)))
    monkeypatch.setattr(audit, "WIDE_REVIEWED", {(1, 1): audit.digest(raw)})
    with pytest.raises(ValueError, match="Unreviewed"):
        audit.reviewed_rule(tmp_path, seed, 1, 1, expanded=True)


@pytest.mark.parametrize("field", ["test", "train", "test_candidate"])
def test_expanded_replays_first_readings(monkeypatch, field):
    runner = object.__new__(audit.ColdStart)
    runner.number, runner.passes = 21, [dict(errors=0)]
    runner.validation = {"private-a": audit.POS, "private-b": audit.NEG}
    runner.truth = {**runner.validation, "private-c": audit.POS}
    train = {"private-c"} if field == "train" else None
    scored = {"private-c": audit.POS} if train else runner.validation
    votes = [dict(image_id=i, model_id=m, labeler_id=m, label=y) for i, y in scored.items() for m in audit.PANEL]
    k = int(field != "test")
    cycle = dict(train_run_id="train", candidate_run_id="test_candidate",
                 metrics={field: audit.panel_metrics(votes, scored, task=audit.GENAI_BINARY)})
    runner.state = dict(cycles=[{}] * k + [cycle])
    monkeypatch.setattr(audit.Growth, "read", lambda *args, **kwargs: votes)
    assert runner.read(field, k, "Synthetic", train=train) == votes
    runner.passes[-1]["errors"] = 1
    with pytest.raises(ValueError, match="Incomplete"):
        runner.read(field, k, "Synthetic", train=train)
    runner.passes[-1]["errors"] = 0
    votes[0]["label"] = audit.NEG
    with pytest.raises(ValueError, match="scores"):
        runner.read(field, k, "Synthetic", train=train)
