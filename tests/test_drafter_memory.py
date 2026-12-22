from __future__ import annotations

from hashlib import sha256
import json

import pytest

from pipeline.experiment import start_empty
from pipeline.providers.base import strip_image_bytes
from scripts import drafter_memory as memory


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "data" / "experiments" / memory.RUN
    (folder / "agents").mkdir(parents=True)
    report = memory._read(memory.ROOT / "web" / "cold-start.json")
    state = dict(experiment_id=memory.RUN, run_number=19, area="Generative_AI", cold_start=True,
                 split_plan=dict(development_only=True, fingerprint=report["plan"]),
                 judge_prompt="kg-brief-v1", label_cache=False, holdout=False, benchmark=False)
    (folder / "experiment.json").write_text(json.dumps(state))
    return folder


def test_prior_scored_history_only(folder):
    report = memory._read(memory.ROOT / "web" / "cold-start.json")
    for k in range(2, 6):
        suffix = memory.reinforcement(folder, k)
        lessons = json.loads(suffix.removeprefix(memory.GUIDANCE))
        expected = [(s, t) for s in report["steps"][:k-1] for t in s["screens"]]
        assert len(lessons) == len(expected)
        for row, (step, screen) in zip(lessons, expected, strict=True):
            assert row["step"] == step["iteration"] < k
            assert row["attempt"] == screen["attempt"]
            assert row["training_fixed"] == screen["fixed"]
            assert row["training_lost"] == screen["newly_wrong"]
            if screen["passed"]:
                assert row["wording"] == screen["text"]
                assert row["development_lost"] == step["validation"]["lost"]
            else:
                assert "wording" not in row and "development_lost" not in row
        assert all(key not in suffix for key in ("image_id", "run_id", "justification", "sample_id"))


def test_reject_other_inputs_and_future_history(folder, monkeypatch):
    for k in (True, 1, 3.0, 6):
        with pytest.raises(ValueError):
            memory.reinforcement(folder, k)
    read = memory._read
    report = read(memory.ROOT / "web" / "cold-start.json")
    report["steps"][0]["iteration"] = 3
    monkeypatch.setattr(memory, "_read", lambda p: report if p.name == "cold-start.json" else read(p))
    with pytest.raises(ValueError, match="Out-of-order"):
        memory.reinforcement(folder, 2)


def test_reject_tampered_request_before_image_access(folder):
    path = folder / "experiment.json"
    state = memory._read(path)
    state["cycles"] = [{}, {}, dict(k=2, anchors=[], aligned_anchors=[], train_ids=[])]
    path.write_text(json.dumps(state))
    messages = [dict(role="system", content=start_empty.SYSTEM), dict(role="user", content="changed")]
    (folder / "agents" / "k2-drafter.json").write_text(json.dumps(dict(role="drafter", k=2, messages=messages)))
    with pytest.raises(ValueError, match="packet"):
        memory.messages_for(folder, 2, True)


def test_private_first_request_restored_when_available():
    folder = memory.ROOT / "data" / "experiments" / memory.RUN
    if not (folder / "experiment.json").is_file():
        pytest.skip("Local run 19 fixture unavailable")
    for k in range(2, 6):
        original = memory._read(folder / "agents" / f"k{k}-drafter.json")["messages"][:2]
        plain = memory.messages_for(folder, k, False)
        revised = memory.messages_for(folder, k, True)
        assert strip_image_bytes(plain) == original
        assert revised[0]["content"] == plain[0]["content"] + memory.reinforcement(folder, k)
        assert revised[1:] == plain[1:]
        urls = [p["image_url"]["url"] for p in plain[1]["content"] if p["type"] == "image_url"]
        assert urls and all(url.startswith("data:image/") and ";base64," in url for url in urls)
