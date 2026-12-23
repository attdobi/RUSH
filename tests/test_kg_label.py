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


@pytest.mark.parametrize("patch", [
    {"reasoning": ""}, {"reasoning": "   "}, {"reasoning": ["cue"]},
    {"conf_score": None}, {"conf_score": "0.9"}, {"conf_score": False}, {"conf_score": float("nan")},
    {"conf_score": -0.01}, {"conf_score": 1.01}, {"conf_score": float("inf")}, {"confidence": 0.9},
])
def test_brief_malformed_evidence_has_no_decisive_vote(patch):
    from pipeline.providers import kg_label

    item = {"image_id": "img001", "label": "not_gen_ai", "conf_score": 0.85,
            "reasoning": "The shadow matches the direction of the window light."}
    assert not kg_label.label_fields({**item, **patch}, kg_label.BRIEF)
    for key in item:
        assert not kg_label.label_fields({k: v for k, v in item.items() if k != key}, kg_label.BRIEF)


def test_brief_schema_only_allows_score_and_justification():
    from pipeline.providers.kg_label import BRIEF

    def validate(data):
        return persistence.validate_record(data, persistence.LLM_OUTPUT_SCHEMA)

    brief = {"prompt_version": BRIEF, "confidence": 0, "label": "not_gen_ai", "justification": "Soft edges"}
    assert not validate(brief)
    assert not validate(dict(brief, confidence=1))
    assert validate(dict(brief, confidence=None))
    assert validate(dict(brief, confidence=True))
    assert validate(dict(brief, confidence=2))
    assert validate(dict(brief, difficulty="high"))
    assert validate(dict(brief, justification=" "))
    assert validate(dict(brief, policy_citations=[]))
    assert validate(dict(brief, label="0"))
    assert validate({k: v for k, v in brief.items() if k != "justification"})


def test_common_token_limit_and_unicode_prefix(monkeypatch):
    """Use the real tokenizer when cached. Never fetch the vocabulary for a test."""
    pytest.importorskip("tiktoken")
    from tiktoken import load
    from pipeline.providers import kg_label

    def offline(*_args, **_kwargs):
        raise OSError("tokenizer cache unavailable")

    monkeypatch.setattr(load, "read_file", offline)
    try:
        encoding = kg_label.encoding()
    except RuntimeError as exc:
        if isinstance(exc.__cause__, OSError):
            pytest.skip("Tokenizer vocabulary is not cached")
        raise
    assert encoding.name == "o200k_base"
    for n in (24, 25, 26):
        raw = " ".join(["blue"] * n)
        text, trimmed = kg_label.short_reason(raw)
        assert len(encoding.encode_ordinary(text)) == min(n, 25)
        assert trimmed == (n > 25)
    raw = "The reflection is missing " + " ".join(["水面"] * 50)
    text, trimmed = kg_label.short_reason(raw)
    assert trimmed and text and raw.startswith(text + " ")
    assert len(encoding.encode_ordinary(text)) <= 25
    assert kg_label.short_reason("water" * 100) == ("", True)


def test_brief_preflight_reports_missing_tokenizer_before_resolving_clients(monkeypatch, capsys):
    from pipeline.providers import kg_label

    def unavailable():
        raise RuntimeError("missing o200k_base")

    monkeypatch.setattr(kg_label, "encoding", unavailable)
    monkeypatch.setattr(run_bulk_labeling, "_resolve_factory", lambda **kw: pytest.fail("unexpected provider"))
    assert run_bulk_labeling.main(["--models", "openai/gpt-6-luna-low", "--prompt-version", kg_label.BRIEF]) == 2
    assert "No judge calls made" in capsys.readouterr().err


def test_digit_boundary_prompt_keeps_only_the_task_and_decision(tmp_path):
    from pipeline.experiment import start_digits, materialize_candidate
    from pipeline.manifest import load_policy_markdown
    from pipeline.providers import kg_label
    from pipeline.providers.batch_results import batch_prompt
    from pipeline.providers.ontology import MNIST_ONTOLOGY

    seed = Path(__file__).resolve().parents[1] / "policy-graph/MNIST_Digits/v0.0"
    rule = "Prefer 7 over 1 when the long top stroke meets a diagonal, unless a serif explains it."
    draft = dict(pair="17", title="Top stroke", summary="Inspect the junction.", rule=rule)
    files, removed, _ = start_digits.parse(json.dumps(draft), base_dir=seed)
    grown = materialize_candidate(base_dir=seed, out_dir=tmp_path / "grown", files=files, removed=removed)
    policy = load_policy_markdown(grown)
    system, prompt = batch_prompt(MNIST_ONTOLOGY, policy, kg_label.BRIEF)
    assert prompt == "Review the image and return the digit in the image (0–9).\n\nRules\n- " + rule
    assert (system, prompt) == kg_label.brief_prompt(policy)
    assert system == kg_label.brief_prompt(load_policy_markdown(seed))[0]
    with pytest.raises(ValueError, match="requires Generative_AI"):
        batch_prompt(MNIST_ONTOLOGY, policy, kg_label.VERSION)
    for invalid in (policy.replace("# Read the handwritten digit", "# Modified task"),
                    policy.replace("## Decision rule", "## Unexpected"),
                    policy.replace(rule, rule + "\nOther text."), policy.replace("MD.root.md", "extra.md")):
        with pytest.raises(ValueError):
            batch_prompt(MNIST_ONTOLOGY, invalid, kg_label.BRIEF)


def test_only_digit_brief_defaults_to_ten_images():
    args = ["--models", "openai/gpt-6-luna-low", "--area", "MNIST_Digits"]
    assert run_bulk_labeling.parse_args(args).batch_size == 20
    for version in ("kg-brief-v1", "kg-brief-label-v1"):
        more = [*args, "--prompt-version", version, "--policy-version", "v0.0"]
        assert run_bulk_labeling.parse_args(more).batch_size == 10
        assert run_bulk_labeling.parse_args([*more, "--batch-size", "5"]).batch_size == 5


def test_a_list_of_images_may_come_from_a_file(tmp_path, capsys):
    args = ["--models", "openai/gpt-6-luna-low", "--sample-ids"]
    listed = tmp_path / "images.ids"
    listed.write_text("a,b", encoding="utf-8")
    assert run_bulk_labeling.parse_args([*args, "a,b"]).sample_ids == "a,b"
    assert run_bulk_labeling.parse_args([*args, f"@{listed}"]).sample_ids == "a,b"
    with pytest.raises(SystemExit):
        run_bulk_labeling.parse_args([*args, f"@{tmp_path / 'gone.ids'}"])
    assert "--sample-ids: " in capsys.readouterr().err


def test_digit_schema_is_separate_from_binary_outputs():
    brief = dict(prompt_version="kg-brief-v1", justification="A visible cue.", confidence=.7)
    for area in ("Generative_AI", "MNIST_Digits"):
        labels = list("0123456789") if area == "MNIST_Digits" else ["gen_ai", "not_gen_ai"]
        for label in [*list("0123456789"), "gen_ai", "not_gen_ai", "10", 0, "abstain"]:
            row = dict(brief, area=area, label=label)
            assert bool(persistence.validate_record(row, persistence.LLM_OUTPUT_SCHEMA)) == (label not in labels)
    historical = dict(brief, label="1")
    assert persistence.validate_record(historical, persistence.LLM_OUTPUT_SCHEMA)
    compact = dict(prompt_version="kg-label-v1", area="MNIST_Digits", label="1", confidence=None)
    assert persistence.validate_record(compact, persistence.LLM_OUTPUT_SCHEMA)
    alone = dict(compact, prompt_version="kg-brief-label-v1")
    assert not persistence.validate_record(alone, persistence.LLM_OUTPUT_SCHEMA)
    for more in (dict(confidence=.7), dict(justification="A visible cue.")):
        assert persistence.validate_record({**alone, **more}, persistence.LLM_OUTPUT_SCHEMA)
