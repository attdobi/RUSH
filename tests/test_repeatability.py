"""Synthetic replay checks and consistency of the published aggregate."""
import json
from pathlib import Path

import pytest
from PIL import Image

from pipeline.experiment import build_drafter_messages
from pipeline.providers.base import strip_image_bytes
from scripts.build_repeatability import WRITER, compare, writer_costs
from scripts.replay_drafter_inputs import _load_anchor_images, paired_inputs


def test_fresh_pricing_neutralizes_warm_replay_advantage():
    base = dict(model_id=WRITER, reasoning_effort="medium", finish_reason="stop",
                input_tokens=22000, output_tokens=500, cached_input_tokens=1887,
                cache_creation_input_tokens=20110)
    fresh = writer_costs(base)
    warm = writer_costs(dict(base, cached_input_tokens=21997, cache_creation_input_tokens=0))
    assert fresh["cost_usd"] == fresh["new_draft_usd"] == warm["new_draft_usd"]
    assert warm["cost_usd"] < warm["uncached_usd"] == fresh["uncached_usd"]
    with pytest.raises(ValueError):
        writer_costs(dict(base, cached_input_tokens=21000))


def test_changes_track_wrong_to_right_and_right_to_wrong():
    truth = {"miss": "gen_ai", "photo": "not_gen_ai", "caught": "gen_ai"}
    a = dict(truth, miss="not_gen_ai")
    b = dict(truth, photo="gen_ai")
    assert compare(a, b, truth) == dict(before=dict(caught=1, false_alarms=0),
                                        after=dict(caught=2, false_alarms=1), fixed=1, newly_wrong=1)
    with pytest.raises(ValueError):
        compare({}, b, truth)


def test_replay_restores_only_the_matching_training_images(tmp_path):
    def sample(name, label):
        Image.new("RGB", (20, 20), "white").save(tmp_path / (name + ".jpg"))
        return dict(image_id=name, repo_rel_path=name + ".jpg", sme_truth="gen_ai",
                    votes=[dict(model_id="judge", label=label)])
    cycle = dict(train_ids=["a1", "a2"], anchors=[sample("a1", "not_gen_ai")],
                 aligned_anchors=[sample("a2", "gen_ai")])
    def load(name):
        return _load_anchor_images(cycle[name], train_ids=cycle["train_ids"], root=tmp_path)
    original = build_drafter_messages(
        policy_markdown="Rule", base_version="v0.1", area="Generative_AI", provider="openai",
        anchors=cycle["anchors"], aligned_anchors=cycle["aligned_anchors"], k=1, max_changes=1,
        anchor_images=load("anchors"), aligned_images=load("aligned_anchors"))
    archive = strip_image_bytes(original)
    options = dict(root=tmp_path, fit_ids=set(cycle["train_ids"]), protected_ids={"sealed-id"})
    result = paired_inputs(archive, cycle, **options)
    assert result["visual"] == original
    assert "<image-bytes-omitted>" in json.dumps(archive)
    text = json.loads(result["text"][1]["content"])
    assert text["policy_markdown"] == "Rule"
    assert text["aligned_samples"][0]["image_id"] == "a2"
    assert text["misaligned_samples"][0]["image_id"] == "a1"
    assert "data:image/" not in json.dumps(text)
    with pytest.raises(ValueError, match="training role"):
        paired_inputs(archive, cycle, **dict(options, protected_ids={"a2"}))
    archive[0]["content"] += " sealed-id"
    with pytest.raises(ValueError, match="protected"):
        paired_inputs(archive, cycle, **options)
    archive[0]["content"] = "system"
    archive[1]["content"][-1]["image_url"]["url"] = "unexpected"
    with pytest.raises(ValueError, match="attachment marker"):
        paired_inputs(archive, cycle, **options)


def test_replay_report_is_complete_and_aggregate_only():
    raw = (Path(__file__).resolve().parents[1] / "web/repeatability.json").read_text()
    report = json.loads(raw)
    assert not any(k in raw for k in ("data:image/", "sample_id", "image_id", "repo_rel_path",
                                      "dev_golden_", "raw_response", "messages", "votes"))
    assert report["area"] == "Generative_AI"
    pairs = report["drafts"]
    assert [(p["run"], p["step"]) for p in pairs] == [(12, i) for i in range(1, 5)] + [(13, 1), (13, 2)]
    assert sum(p["images"] for p in pairs) == report["original"]["images"] == 69
    assert sum(p["majority_errors"] for p in pairs) == 13
    assert sum(p["training_errors"] for p in pairs) == 15
    assert all(p["images"] == p["correct"] + p["errors"] for p in pairs)
    assert len({p["id"] for p in report["passes"]}) == 18
    billed = report["passes"] + report["excluded"]
    assert len(billed) == len({p["id"] for p in billed})
    for p in report["excluded"]:
        assert p["completed"] < 600 and p["replacement"] in {r["id"] for r in report["passes"]}
    assert sum(p["cost_usd"] for p in billed) == pytest.approx(report["judges_usd"])
    drafts = [p[mode] for p in pairs for mode in ("text", "visual")]
    assert {d["validation_run"] for d in drafts} == {p["id"] for p in report["passes"][6:]}
    assert sum(d["cost_usd"] for d in drafts) == pytest.approx(report["writer_usd"])
    assert report["cost_usd"] == pytest.approx(report["judges_usd"] + report["writer_usd"])
