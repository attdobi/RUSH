"""An arm of a study starts from the answers that the study has already, and asks only for the rest."""
from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from pipeline.providers import kg_label
from pipeline.providers.kg_label import BRIEF
from pipeline.runner import DeterministicFakeClient, run_labeling
from scripts import run_bulk_labeling, run_experiment
from tests.test_runner_batch import SAMPLES, _read_jsonl

SONNET, HAIKU = "anthropic/claude-sonnet-5-6-low", "anthropic/claude-haiku-5-5-low"
FLASH = "google/gemini-3.5-flash-lite"


@pytest.fixture
def read(tmp_path, monkeypatch):
    """Two judges read some of the samples. The names of the images they are asked about are kept."""
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    asked: list[tuple[str, str]] = []

    class Client(DeterministicFakeClient):
        def label(self, request):
            asked.append((request.model_id, request.image_id))
            return super().label(request)

    def go(samples=SAMPLES, **options):
        asked.clear()
        summary = run_labeling(**{
            "models": [SONNET, HAIKU], "split": "dev_golden", "samples": samples, "runs_root": tmp_path,
            "prompt_version": BRIEF, "client_factory": lambda spec: Client(spec.model_id), "batch_size": 1,
            "policy_graph_version": "Generative_AI.v0.0", **options})
        folder = tmp_path / summary.run_id
        return folder / "label_votes.jsonl", json.loads((folder / "run_manifest.json").read_text()), list(asked)

    return go


def _answers(votes):
    return {(v["model_id"], v["image_id"]): (v["label"], v["confidence"], v["justification"],
                                              v["prepared_image_sha256"]) for v in _read_jsonl(votes)}


def test_only_images_without_a_stored_answer_are_asked(read):
    first, before, everything = read(SAMPLES[:4])
    assert len(everything) == 8 and "stored_answers" not in before
    votes, manifest, asked = read(stored_answers=[first])
    # The last three images go to both judges, and the first four to none.
    assert Counter(asked) == Counter((m, s.sample_id) for m in (SONNET, HAIKU) for s in SAMPLES[4:])
    assert manifest["stored_answers"] == {"runs": [before["run_id"]], "used": 8}
    rows = _read_jsonl(votes)
    assert Counter(row.get("taken_from") for row in rows) == {before["run_id"]: 8, None: 6}
    assert {row["run_id"] for row in rows} == {manifest["run_id"]} and len(rows) == 14
    # They say what they said, and cost nothing more.
    assert _answers(first).items() <= _answers(votes).items()
    costs = _read_jsonl(votes.parent / "costs.jsonl")
    assert {(c["model_id"], c["image_id"]) for c in costs} == set(asked)
    # A second file fills in what the first one leaves out.
    _, manifest, asked = read(stored_answers=[first, votes])
    assert asked == [] and manifest["stored_answers"]["used"] == 14


def test_an_answer_without_a_label_is_asked_again(read, tmp_path):
    first, _, _ = read(SAMPLES[:2])
    rows = _read_jsonl(first)
    rows[0]["label"] = "undecided"
    first.write_text("".join(json.dumps(row) + "\n" for row in rows))
    _, manifest, asked = read(SAMPLES[:2], stored_answers=[first])
    assert asked == [(rows[0]["model_id"], rows[0]["image_id"])] and manifest["stored_answers"]["used"] == 3


def test_answers_to_another_question_are_refused(read):
    first, _, _ = read(SAMPLES[:2])
    with pytest.raises(ValueError, match="given with another policy_graph_version"):
        read(SAMPLES[:2], stored_answers=[first], policy_graph_version="Generative_AI.v0.1")
    # The images of a shared request change each other's answers, so these do not stand for single ones.
    with pytest.raises(ValueError, match="one image per request"):
        read(SAMPLES[:2], stored_answers=[first], batch_size=2)


def test_googles_answers_from_before_the_system_text_are_refused(read):
    first, before, _ = read(SAMPLES[:2], models=[HAIKU, FLASH])
    assert before["google_system_text"] and "google_system_text" not in read(SAMPLES[:2])[1]
    assert "google_system_text" not in read(SAMPLES[:2], models=[HAIKU, FLASH], batch_size=2)[1]
    assert read(SAMPLES[:2], models=[HAIKU, FLASH], stored_answers=[first])[2] == []
    del before["google_system_text"]
    (first.parent / "run_manifest.json").write_text(json.dumps(before))
    with pytest.raises(ValueError, match="given with another google_system_text"):
        read(SAMPLES[:2], models=[HAIKU, FLASH], stored_answers=[first])


def test_the_graph_arm_hands_each_reading_to_the_judges(monkeypatch, tmp_path):
    seen = []

    class Child:
        returncode = 0

        def __init__(self, argv, **_):
            seen.append(argv)
            raise SystemExit

    monkeypatch.setattr(run_experiment.subprocess, "Popen", Child)
    with pytest.raises(SystemExit):
        run_experiment._run_child(
            models=[SONNET], area="Generative_AI", sample_ids=["a"], manifest=tmp_path / "m.jsonl", concurrency=1,
            batch_size=1, live=False, policy_version="v0.0", label="x",
            stored_answers=[tmp_path / "one.jsonl", tmp_path / "two.jsonl"])
    given = run_bulk_labeling.parse_args([a for a in seen[0][seen[0].index("--models"):]])
    assert given.stored_answers == [tmp_path / "one.jsonl", tmp_path / "two.jsonl"]
