"""Exercise prompt selection, repeat reads and the writer packet without a live call."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pipeline import experiment as exp
from pipeline.drafter_evidence import validate_packet
from pipeline.providers.kg_label import VERSION
from pipeline.web.study import GEMINI, HAIKU, LUNA
from scripts import run_experiment as driver
from tests.test_draft_guard import GOOD, base, worker  # noqa: F401 (shared fixtures)
from tests.test_focused_inputs import ALIGNED, HARD, TRAIN, _image


PANEL = ",".join((LUNA, GEMINI, HAIKU))


@pytest.mark.parametrize("args", [
    ["--area", "MNIST_Digits"],
    ["--models", "unknown"],
    ["--strategy", "impurity_focus"],
    ["--strategy", "top_gradient"],
    ["--label-cache"],
])
def test_incompatible_prompt_stops_before_labeling(args, monkeypatch, capsys):
    monkeypatch.setattr(driver.signal, "signal", lambda *a: None)
    monkeypatch.setattr(driver, "_run_child", lambda **kw: pytest.fail("Unexpected labeling run"))
    assert driver.main(["--models", PANEL, "--area", "Generative_AI",
                        "--judge-prompt", VERSION, *args]) == 2
    assert VERSION in capsys.readouterr().err


@pytest.mark.parametrize("prompt", ["v0.1", VERSION])
def test_cli_sends_prompt_on_every_pass_and_records_the_choice(worker, monkeypatch, prompt):
    assert driver.parse_args(["--models", PANEL]).judge_prompt == "v0.1"
    child = Mock(wraps=driver._run_child)
    monkeypatch.setattr(driver, "_run_child", child)
    state, calls, drafts = worker([GOOD], "--models", PANEL, "--judge-prompt", prompt,
                                   "--gate-objective", "recall_fpr", "--gate-reask", "2",
                                   "--strategy", "majority_first")
    assert state["judge_prompt"] == prompt and state["status"] == "completed"
    assert len(calls) == 8  # baseline, training, screen, candidate and two reads of each side
    assert all(call.kwargs["judge_prompt"] == prompt for call in child.call_args_list)
    assert sum(bool(c.kwargs.get("bypass_label_cache")) for c in child.call_args_list) == 4
    packet = json.loads(drafts[0][1]["content"])
    assert ("judge_output" in packet) == (prompt == VERSION)
    assert packet["misaligned_samples"]


@pytest.mark.parametrize("prompt", ["v0.1", VERSION])
def test_bulk_command_preserves_historical_default_and_selects_compact(prompt, tmp_path, monkeypatch):
    capture = Mock(side_effect=RuntimeError("stopped before dispatch"))
    monkeypatch.setattr(driver, "subprocess", SimpleNamespace(Popen=capture, PIPE=-1))
    with pytest.raises(RuntimeError, match="stopped before dispatch"):
        driver._run_child(
            models=[LUNA, GEMINI, HAIKU], area="Generative_AI", sample_ids=["test"],
            manifest=tmp_path / "unused", concurrency=1, batch_size=10, live=False,
            policy_version="v0.1", judge_prompt=prompt, label="recheck")
    argv = capture.call_args.args[0]
    if prompt == VERSION:
        assert argv[argv.index("--prompt-version") + 1] == VERSION
    else:
        assert "--prompt-version" not in argv


def test_label_only_keeps_images_references_and_votes_without_inferred_reasons():
    anchors = exp.drafting_records(HARD, train_ids=TRAIN)
    controls = exp.drafting_records(ALIGNED, train_ids=TRAIN)
    args = dict(area="Generative_AI", k=1, base_version="v0.1", policy_markdown="Example",
                max_changes=1, single_rule=True, anchors=anchors, aligned_anchors=controls,
                gate_context={"rule": "metric only"}, anchor_images=list(map(_image, HARD)),
                aligned_images=list(map(_image, ALIGNED)),
                contrastive_group=dict(targets=["b"], controls=["e"]))
    original = exp.build_drafter_messages(**args)
    compact = exp.build_drafter_messages(**args, label_only=True)
    assert original[0] == compact[0]
    assert "no explanation" in json.loads(compact[1]["content"][0]["text"])["judge_output"]
    counts = validate_packet(compact, require_images=True, train_ids=TRAIN)
    assert counts["misaligned_images"] == 4 and counts["aligned_images"] == 3
    for name in ("misaligned_samples", "aligned_samples"):
        rows = [json.loads(p[1]["content"][1]["text"])[name] for p in (original, compact)]
        expected = [{**row, "votes": [{k: v[k] for k in ("model", "label")}
                                     for v in row["votes"]]} for row in rows[0]]
        assert rows[1] == expected


def test_no_evidence_does_not_penalize_a_decisive_judge():
    rows = []
    for i in range(20):
        label = "gen_ai" if i % 2 else "not_gen_ai"
        rows.append(dict(image_id=str(i), sme_truth=label, votes=[
            dict(model_id=GEMINI, label=label, confidence=None),
            dict(model_id=LUNA, label="gen_ai", confidence=None),
        ]))
    health = exp.judge_health(rows)
    assert exp.noncompliant_judges(health) == {LUNA}
    assert exp.policy_blame(rows, min_models=1) == []
