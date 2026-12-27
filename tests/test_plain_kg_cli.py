"""Simple KG CLI starts, without running any providers or reading benchmark images."""
import json
from unittest.mock import Mock

import pytest

from pipeline.experiment import start_digits, start_empty
from pipeline.providers import kg_label
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS, task_for_area
from pipeline.web.study import PANEL
from scripts import run_experiment as driver

QWEN = "local/qwen4-35b-a3b-low"


MODEL_ARGS = ["--models", ",".join(PANEL)]


@pytest.mark.parametrize("area", ["Generative_AI", "MNIST_Digits"])
@pytest.mark.parametrize("options", [[], ["--live"], ["--policy-version", "v0.0"]])
def test_live_start_and_explicit_dry_rehearsal_match(area, options):
    args = driver.parse_args(["--area", area, *MODEL_ARGS, *options])
    assert args.policy_version == "v0.0" and args.judge_prompt == kg_label.BRIEF
    assert args.single_rule and args.max_changes == args.stack_size == 1
    assert args.drafter_context == "text_and_images" and args.drafter_images == "all"
    assert args.drafter_model == "openai/gpt-6.3-astra-medium"
    assert args.strategy == "majority_first" and args.drafter_effort == "medium"
    assert args.concurrency == 4 and args.k_max == 5
    assert args.batch_n == (40 if area == "MNIST_Digits" else 16)
    assert (args.max_anchors, args.max_aligned_anchors) == (10, 5)
    assert args.draft_screen == args.drafter_feedback == "on" and args.draft_attempts == 2
    assert args.gate_mode == "metric_only" and args.gate_objective == "recall_fpr"
    assert args.gate_reask_original_groups and args.gate_reask == 2
    assert not args.allow_spend and not args.holdout_final and not args.validation_final


def test_legacy_replay_and_explicit_compatible_options():
    legacy = driver.parse_args([*MODEL_ARGS, "--policy-version", "v0.1"])
    assert legacy.judge_prompt == "v0.1" and legacy.max_changes == 3 and not legacy.single_rule
    assert not legacy.gate_reask_original_groups and legacy.gate_mode == "agent"
    for override in [["--gate-reask", "0"], ["--batch-size", "5"],
                     ["--no-gate-reask-original-groups"], ["--batch-size-for", PANEL[0] + "=5"]]:
        args = driver.parse_args([*MODEL_ARGS, "--live", "--strategy", "top_gradient", *override])
        assert args.strategy == "top_gradient" and not args.gate_reask_original_groups
        assert args.policy_version == "v0.0"


@pytest.fixture
def guarded(monkeypatch, tmp_path):
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver.signal, "signal", lambda *_: None)
    monkeypatch.setattr(driver, "_run_child", lambda **_: pytest.fail("unexpected judge run"))
    monkeypatch.setattr(driver.exp, "mint_experiment_id", lambda: pytest.fail("unexpected job"))
    monkeypatch.setattr(kg_label, "encoding", Mock())
    for name in ("_COMPRESSED_MODELS_ARG", "_BATCH_SIZE_FOR_ARG", "_ANTHROPIC_PROMPT_CACHE", "_LABEL_CACHE_ARG"):
        monkeypatch.setattr(driver, name, getattr(driver, name))
    return tmp_path


def seed(root, area):
    folder = root / "policy-graph" / area / "v0.0"
    folder.mkdir(parents=True)
    digits = area == "MNIST_Digits"
    nodes = start_digits.SEED if digits else {"GA.root.md": start_empty.ROOT}
    for name, text in nodes.items():
        (folder / name).write_text(text)
    (folder / "edges.json").write_text(json.dumps(start_digits.EDGES if digits else []))
    return folder


@pytest.mark.parametrize("area", ["MNIST_Digits", "Generative_AI"])
def test_live_growth_needs_spend_permission_and_frozen_roles(guarded, area, capsys):
    seed(guarded, area)
    args = [*MODEL_ARGS, "--area", area, "--live"]
    assert driver.main(args) == 2
    assert "without --allow-spend" in capsys.readouterr().err
    assert driver.main([*args, "--allow-spend"]) == 2
    assert "frozen --split-plan" in capsys.readouterr().err


@pytest.mark.parametrize("area", ["MNIST_Digits", "Generative_AI"])
@pytest.mark.parametrize("version", ["v0.1", "v5.3", "v9.2", ""])
def test_live_never_uses_an_archived_graph(guarded, area, version, capsys):
    seed(guarded, area)
    assert driver.main([*MODEL_ARGS, "--area", area, "--live", "--allow-spend",
                        "--split-plan", "unused", "--policy-version", version]) == 2
    assert "live growth must start at v0.0" in capsys.readouterr().err


@pytest.mark.parametrize("area", ["MNIST_Digits", "Generative_AI"])
def test_never_substitute_a_handwritten_map_for_a_missing_or_changed_template(guarded, area, capsys):
    folder = guarded / "policy-graph" / area / "v0.1"
    folder.mkdir(parents=True)
    args = [*MODEL_ARGS, "--area", area, "--live", "--allow-spend", "--split-plan", "unused"]
    assert driver.main(args) == 2
    assert "no such policy version" in capsys.readouterr().err
    cold = seed(guarded, area)
    (cold / "old.md").write_text("previous rule")
    assert driver.main(args) == 2
    assert "unmodified task template" in capsys.readouterr().err
    (cold / "old.md").unlink()
    (cold / "edges.json").write_text("invalid")
    assert driver.main(args) == 2
    assert "unmodified task template" in capsys.readouterr().err


@pytest.mark.parametrize("options", [
    ["--judge-prompt", "v0.1"], ["--drafter-feedback", "off"], ["--drafter-context", "text_only"],
    ["--gate-mode", "agent"], ["--max-changes", "3"], ["--draft-screen", "off"],
    ["--max-aligned-anchors", "0"], ["--compressed-models", PANEL[0]],
])
def test_incompatible_flags_never_change_the_start(guarded, options, capsys):
    seed(guarded, "Generative_AI")
    assert driver.main([*MODEL_ARGS, "--area", "Generative_AI", "--live", "--allow-spend",
                        "--split-plan", "unused", *options]) == 2
    expected = "--single-rule requires" if "--max-changes" in options else "v0.0"
    assert expected in capsys.readouterr().err


def test_original_digit_panel_includes_ties_and_missing_as_misses():
    truth = {str(i): str(i) for i in range(10)}
    votes = [dict(image_id=i, label=i, model_id="a") for i in truth if i != "0"]
    votes.extend([dict(image_id="1", label="2", model_id="b"),
                  dict(image_id="1", label="1", model_id="excluded")])
    result = driver._validation_panel(votes, truth, task=MNIST_MULTICLASS,
                                      system_exclude=frozenset({"excluded"}))
    assert result == dict(n=10, correct=8, undecided=2, recall=.8, fpr=0)


def test_first_reading_is_distinct_from_rechecked_gate(monkeypatch, tmp_path):
    seed(tmp_path, "Generative_AI")
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver.signal, "signal", lambda *_: None)
    manifest = tmp_path / "examples.jsonl"
    manifest.write_text("".join(
        json.dumps(dict(sample_id=f"s{i}", label="ai_generated" if i % 2 else "not_ai_generated",
                        label_int=i % 2, split="dev_golden", truth_tier="gold",
                        repo_rel_path=f"s{i}.jpg")) + "\n" for i in range(32)))
    requests = []

    def read(*, sample_ids, label, models, live, policy_version, judge_prompt, run_id, **kwargs):
        assert not live and policy_version == "v0.0" and judge_prompt == kg_label.BRIEF
        requests.append(label)
        folder = tmp_path / "data/runs" / run_id
        (folder / "scoring").mkdir(parents=True)
        # The draft looks perfect initially. Repeated readings reverse that result.
        correct = len(requests) in (3, 4)
        records = []
        for i in sample_ids:
            positive = int(i[1:]) % 2 == 1
            truth = "gen_ai" if positive else "not_gen_ai"
            guess = "gen_ai" if positive == correct else "not_gen_ai"
            votes = [dict(image_id=i, model_id=m, label=guess, confidence=.7, justification="cue") for m in models]
            records.append(dict(image_id=i, sme_truth=truth, votes=votes))
        (folder / "label_votes.jsonl").write_text("".join(
            json.dumps(v) + "\n" for r in records for v in r["votes"]))
        (folder / "scoring/misalignment.json").write_text(json.dumps({"records": records}))
        return dict(run_id=folder.name, errored_calls=0)

    monkeypatch.setattr(driver, "_run_child", read)
    assert driver.main([*MODEL_ARGS, "--area", "Generative_AI", "--policy-version", "v0.0",
                        "--manifest", str(manifest), "--k-max", "1", "--seed", "2",
                        "--test-n", "10", "--batch-n", "10", "--no-gate-reask-original-groups"]) == 0
    path = next((tmp_path / "data/experiments").glob("*/experiment.json"))
    state = json.loads(path.read_text())
    assert state["cold_start"] and state["base_version"] == state["current_version"] == "v0.0"
    baseline, proposal = state["cycles"]
    assert baseline["validation_panel"] == dict(n=10, correct=0, recall=0, fpr=1, undecided=0)
    assert proposal["validation_panel"] == dict(n=10, correct=10, recall=1, fpr=0, undecided=0)
    assert proposal["gate"]["recall_after"] == 0 and proposal["status"] == "skipped"
    assert len(requests) == 8


@pytest.fixture
def scored_start(monkeypatch, tmp_path):
    """The driver on 20 offline photos. Each judge pass costs $1 and lets one
    judge change its answer on the first image from the second pass on."""
    seed(tmp_path, "Generative_AI")
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver.signal, "signal", lambda *_: None)
    manifest = tmp_path / "examples.jsonl"
    manifest.write_text("".join(
        json.dumps(dict(sample_id=f"s{i}", label="ai_generated" if i % 2 else "not_ai_generated",
                        label_int=i % 2, split="dev_golden", truth_tier="gold",
                        repo_rel_path=f"s{i}.jpg")) + "\n" for i in range(20)))
    passes = []

    def read(*, sample_ids, models, label, run_id, bypass_label_cache=False, **kwargs):
        passes.append(dict(label=label, ids=list(sample_ids), fresh=bypass_label_cache))
        folder = tmp_path / "data/runs" / run_id
        (folder / "scoring").mkdir(parents=True)
        votes, records = [], []
        for i in sample_ids:
            truth = "gen_ai" if int(i[1:]) % 2 else "not_gen_ai"
            other = "not_gen_ai" if truth == "gen_ai" else "gen_ai"
            row = [dict(image_id=i, model_id=m, confidence=.7, justification="cue",
                        label=other if (len(passes) > 1 and m == models[0]
                                        and i == sorted(sample_ids)[0]) else truth)
                   for m in models]
            votes += row
            records.append(dict(image_id=i, sme_truth=truth, votes=row))
        (folder / "label_votes.jsonl").write_text("".join(json.dumps(v) + "\n" for v in votes))
        (folder / "scoring/misalignment.json").write_text(json.dumps({"records": records}))
        return dict(run_id=folder.name, errored_calls=0)

    monkeypatch.setattr(driver, "_run_child", read)
    monkeypatch.setattr(driver, "_run_cost", lambda run_id: 1.0)

    def start(*options):
        code = driver.main([*MODEL_ARGS, "--area", "Generative_AI", "--policy-version", "v0.0",
                            "--manifest", str(manifest), "--seed", "2", "--test-n", "10",
                            "--batch-n", "10", *options])
        path = next((tmp_path / "data/experiments").glob("*/experiment.json"))
        return code, json.loads(path.read_text()), passes
    return start


def test_baseline_reads_the_question_twice_and_drafts_nothing(scored_start):
    code, state, passes = scored_start("--k-max", "0", "--start-readings", "2")
    assert code == 0 and state["status"] == "completed" and len(state["cycles"]) == 1
    assert [p["ids"] for p in passes] == [passes[0]["ids"]] * 2 and passes[1]["fresh"]
    again = state["cycles"][0]["start_readings"]
    assert again["n"] == 10 and [r["reading"] for r in again["readings"]] == [2]
    changed = again["readings"][0]["changed"]
    assert changed.pop(PANEL[0]) == 1 and set(changed.values()) == {0}
    assert again["readings"][0]["validation_panel"]["n"] == 10
    assert state["cost_usd_total"] == 2


def test_spend_cap_stops_before_the_next_pass(scored_start):
    code, state, passes = scored_start("--k-max", "0", "--start-readings", "4",
                                       "--max-cost-usd", "2")
    assert code != 0 and state["status"] == "stopped" and state["stop_reason"] == "cost_cap"
    assert len(passes) == 2 and state["cost_usd_total"] == 2


@pytest.mark.parametrize("options", [["--k-max", "-1"], ["--start-readings", "0"],
                                     ["--start-readings", "6"], ["--max-cost-usd", "0"],
                                     ["--max-cost-usd", "nan"]])
def test_refuse_impossible_baseline_settings(guarded, options, capsys):
    assert driver.main([*MODEL_ARGS, "--area", "Generative_AI", *options]) == 2
    assert options[0] in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--holdout-final", "--validation-final"])
def test_refuse_benchmark_during_growth(guarded, option, capsys):
    assert driver.main([*MODEL_ARGS, "--live", "--allow-spend", "--split-plan", "unused", option]) == 2
    assert "benchmark closed" in capsys.readouterr().err


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("failure", ["missing", "duplicate", "wrong_policy", "abstain", "invalid_score", "error"])
def test_worker_checks_all_baseline_and_candidate_votes(monkeypatch, candidate, failure):
    args = dict(label="validation", area="Generative_AI", policy_version="v0.0",
                sample_ids=["left", "right"], models=list(PANEL))
    if candidate:
        args["policy_label"] = "candidate"
    votes = [dict(image_id=key, model_id=model, labeler_id=model, run_id="example", confidence=.8,
                  label="gen_ai", justification="cast shadows", policy_graph_version=args.get("policy_label", "v0.0"),
                  prompt_version=kg_label.BRIEF) for key in args["sample_ids"] for model in PANEL]
    monkeypatch.setattr(driver.exp, "load_votes", lambda _: votes)
    result = {"run_id": "example"}
    driver._check_live_votes(result, args, task=GENAI_BINARY)
    # A trial asks for the label alone. Its answers never pass for complete ones.
    alone = [{**v, "confidence": None, "justification": "", "prompt_version": kg_label.LABEL_ONLY} for v in votes]
    monkeypatch.setattr(driver.exp, "load_votes", lambda _: alone)
    driver._check_live_votes(result, {**args, "judge_prompt": kg_label.LABEL_ONLY}, task=GENAI_BINARY)
    with pytest.raises(driver.LabelPassFailed):
        driver._check_live_votes(result, args, task=GENAI_BINARY)
    monkeypatch.setattr(driver.exp, "load_votes", lambda _: votes)
    if failure == "missing":
        votes.pop()
    elif failure == "duplicate":
        votes[-1] = votes[0]
    elif failure == "abstain":
        votes[0]["label"] = GENAI_BINARY.abstain
    elif failure == "wrong_policy":
        votes[0]["policy_graph_version"] = "v0.1"
    elif failure == "invalid_score":
        votes[0]["confidence"] = None
    else:
        result["errored_calls"] = 1
    with pytest.raises(driver.LabelPassFailed, match="invalid judge votes") as exc:
        driver._check_live_votes(result, args, task=GENAI_BINARY)
    assert exc.value.run_id == "example"


@pytest.mark.parametrize("images,left_out,errors,accepted", [
    (1000, 20, 20, True), (1000, 21, 21, False), (40, 3, 3, True), (40, 4, 4, False),
    (1000, 2, 0, False)])
def test_a_judge_may_leave_a_few_images_unanswered(monkeypatch, images, left_out, errors, accepted):
    """Gemini refuses some photos. Each such image needs an error on file."""
    args = dict(label="validation", area="Generative_AI", policy_version="v0.0",
                sample_ids=[f"i{n}" for n in range(images)], models=list(PANEL))
    votes = [dict(image_id=key, model_id=model, labeler_id=model, run_id="example", confidence=.8,
                  label="gen_ai", justification="cast shadows", policy_graph_version="v0.0",
                  prompt_version=kg_label.BRIEF) for key in args["sample_ids"] for model in PANEL]
    del votes[:len(PANEL) * left_out:len(PANEL)]
    monkeypatch.setattr(driver.exp, "load_votes", lambda _: votes)
    result = {"run_id": "example", "errored_calls": errors}
    if accepted:
        driver._check_live_votes(result, args, task=GENAI_BINARY)
    else:
        with pytest.raises(driver.LabelPassFailed, match="invalid judge votes"):
            driver._check_live_votes(result, args, task=GENAI_BINARY)


@pytest.mark.parametrize("model, area, basis, accepted", [
    (QWEN, "MNIST_Digits", "all", True), (QWEN, "MNIST_Digits", "common", False),
    (QWEN, "Generative_AI", "all", False), (PANEL[0], "MNIST_Digits", "all", False)])
def test_on_our_own_card_any_number_of_digits_may_be_cut_off(monkeypatch, tmp_path, model, area, basis, accepted):
    """They count as wrong. A policy that makes the model think too long loses at the gate, and the run goes on.

    Where the gate would not see them, only as many may be missing as ever."""
    task, answer = task_for_area(area), {"MNIST_Digits": "4"}.get(area, "gen_ai")
    args = dict(label="validation", area=area, policy_version="v0.0",
                sample_ids=[f"i{n}" for n in range(100)], models=[model])
    votes = [dict(image_id=key, model_id=model, labeler_id=model, run_id="example", confidence=.8,
                  label=answer, justification="cast shadows", policy_graph_version=driver._gen_id(area, "v0.0"),
                  prompt_version=kg_label.BRIEF) for key in args["sample_ids"][60:]]
    monkeypatch.setattr(driver.exp, "load_votes", lambda _: votes)
    monkeypatch.setattr(driver, "_run_dir", lambda _: tmp_path)
    result = {"run_id": "example", "errored_calls": 60}

    def cut(images):
        (tmp_path / "errors.jsonl").write_text("".join(json.dumps(dict(
            image_id=i, model_id=model, reason="parse_failed", record=dict(batch_parse_failure="max_tokens"))) + "\n"
            for i in images))

    cut(args["sample_ids"][:60])
    if accepted:
        driver._check_live_votes(result, args, task=task, gate_basis=basis)
        cut(args["sample_ids"][:56])    # Four are missing for another reason. Three may be.
    said = {PANEL[0]: "invalid judge votes$"}.get(model, f", {56 if accepted else 60} of them cut off at the limit")
    with pytest.raises(driver.LabelPassFailed, match=said):
        driver._check_live_votes(result, args, task=task, gate_basis=basis)


def test_the_gate_sees_a_digit_without_an_answer_and_not_a_photo():
    """Why the check before it lets any number of digits through, and only a few photos."""
    def compared(truth, task, basis="all"):
        votes = [dict(image_id=i, model_id="m", labeler_id="m", label=label) for i, label in truth.items()]
        row = driver.exp.gate_comparison(votes, votes[4:], truth, task=task, basis=basis)
        return row["flips"]["bad"], row["recall_before"], row["recall_after"], row["fpr_after"]

    digits = {str(n): "38"[n % 2] for n in range(20)}
    assert compared(digits, MNIST_MULTICLASS) == (4, 1, .8, 0)
    assert compared(digits, MNIST_MULTICLASS, "common") == (0, 1, 1, 0)
    photos = {str(n): "not_gen_ai" if n < 10 else "gen_ai" for n in range(20)}
    assert compared(photos, GENAI_BINARY) == (0, 1, 1, 0)
