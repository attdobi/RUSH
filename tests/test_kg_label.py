"""Offline regression tests for the GenAI label-only prompt and vote format."""
import json
from pathlib import Path

import pytest

from pipeline import persistence
from pipeline.manifest import SampleRecord
from pipeline.providers.kg_label import VERSION
from pipeline.runner import run_labeling
from scripts import luna_prompts, run_bulk_labeling


def test_frozen_prompt_artifact():
    published = Path(__file__).resolve().parents[1] / "web" / "judge-prompts.json"
    assert published.read_text() == json.dumps(luna_prompts.templates(), ensure_ascii=False, indent=2) + "\n"


def test_label_only_schema_stays_separate_from_full_evidence():
    def validate(data):
        return persistence.validate_record(data, persistence.LLM_OUTPUT_SCHEMA)

    compact = {"prompt_version": VERSION, "confidence": None, "label": "gen_ai"}
    assert not validate(compact)
    assert validate({"label": "gen_ai", "confidence": None})
    assert validate(dict(compact, difficulty="low"))
    assert validate(dict(compact, confidence=0))
    assert validate(dict(compact, label="unknown"))
    assert validate(dict(compact, prompt_version="other"))


@pytest.mark.parametrize("size", [1, 2])
def test_label_only_runner_persists_auditable_votes_without_evidence(tmp_path, monkeypatch, size):
    # Use only the deterministic fake. Exercise the live label-cache guard without a database.
    monkeypatch.setattr("pipeline.runner.LabelCache", lambda: pytest.fail("unexpected cache access"))
    samples = [SampleRecord(f"item-{i}", f"image-{i}.jpg", "dev_golden", "ai_generated",
                            "gen_ai", "test", f"{i:064x}", "test") for i in range(3)]
    result = run_labeling(models=["openai/gpt-6-luna-low"], samples=samples, prompt_version=VERSION,
                          runs_root=tmp_path, batch_size=size, label_cache=True, dry_run=False)
    assert result.completed_calls == 3 and result.errored_calls == 0
    root = tmp_path / result.run_id
    manifest = json.loads((root / "run_manifest.json").read_text())
    assert manifest["prompt_version"] == VERSION
    assert manifest["label_cache"]["enabled"] is False
    votes = [json.loads(line) for line in (root / "label_votes.jsonl").read_text().splitlines()]
    outputs = [json.loads(line)["output"] for line in (root / "llm_outputs.jsonl").read_text().splitlines()]
    assert len(votes) == len(outputs) == 3
    for row in votes + outputs:
        assert row["prompt_version"] == VERSION and row["confidence"] is None
        assert not {"is_boundary", "difficulty", "l2_label", "policy_citations", "policy_quotes"} & row.keys()
    assert all(v["justification"] == "" and v["node_ids"] == [] for v in votes)
    assert all("justification" not in out for out in outputs)


def test_wrong_area_rejected_in_plan_only(capsys):
    assert run_bulk_labeling.main(["--area", "MNIST_Digits", "--models", "openai/gpt-6-luna-low",
                                   "--prompt-version", VERSION, "--plan-only"]) == 2
    assert "requires Generative_AI" in capsys.readouterr().err
