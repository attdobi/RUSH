"""Matched input selection and metadata-safe editing, using only public fixtures."""
from pathlib import Path
import json
import pytest

from pipeline.draft_validation import validate_candidate
from pipeline.experiment import drafter_system_prompt
from pipeline.policy_diff import _proposal_from_llm_json
from scripts.anchor_packets import ARMS, select_four
from scripts.build_anchor_study import summarize

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "policy-graph/Generative_AI/v0.1"
PHOTO = "GA.negative.authentic_photo.md"


def test_focused_keeps_majority_errors_and_both_correct_classes():
    def row(i, truth="gen_ai"):
        return {"image_id": i, "sme_truth": truth}
    hard = [row("split"), row("mistake"), row("misread")]
    correct = [row("yes"), row("also"), row("no", "not_gen_ai")]
    assert select_four(hard, correct, {"mistake", "misread"}) == {"mistake", "misread", "yes", "no"}
    assert select_four(hard, correct, {"misread"}) == {"split", "misread", "yes", "no"}
    with pytest.raises(ValueError):
        select_four(hard, correct[:2], {"misread"})


def test_any_failed_draft_excludes_the_whole_trio_only_from_quality():
    rows = [{"arms": [dict(key=k, valid=True, images=0, cost_usd=0.1, uncached_usd=0.15,
                           caught=70, false_alarms=3) for k in ARMS]} for _ in range(6)]
    rows[0]["arms"][0].update(valid=False, caught=None, false_alarms=None, uncached_usd=.75)
    rows[0]["arms"][1].update(caught=99)
    means, n = summarize(rows)
    assert n == 5 and means[1]["caught"] == 70
    assert means[0]["cost_mean"] == .25 and means[0]["valid"] == 5
    rows[0]["arms"][0].update(caught=45, false_alarms=0)
    with pytest.raises(ValueError):
        summarize(rows)


def response(**overrides):
    item = dict(path=PHOTO, change="modified", body="# Photographs\n\n## Decision rule\nLook at the texture.")
    return json.dumps({"files": [dict(item, **overrides)]})


def test_header_is_copied_by_the_editor_and_body_still_validated():
    prompt = drafter_system_prompt(area="Generative_AI", max_changes=1, body_edits=True)
    assert '"body":' in prompt and '"change":"added"' in prompt
    files, removed = _proposal_from_llm_json(response(), body_base=BASE)
    assert files[PHOTO].partition("\n---\n")[0] == (BASE / PHOTO).read_text().partition("\n---\n")[0]
    assert not validate_candidate(base_dir=BASE, files=files, removed=removed)
    corrupt, removed = _proposal_from_llm_json(response(body="# Photo\n## Decision rule\n<!-- xyz -->"), body_base=BASE)
    assert "hidden_comment" in validate_candidate(base_dir=BASE, files=corrupt, removed=removed)


@pytest.mark.parametrize("data", [dict(change="added"), dict(change="removed"), dict(path="unknown.md"),
                                  dict(content="also a file"), dict(body="---\nversion: bad\n---\n"),
                                  dict(body="# Photo\n---\nnode_type: root\n---\n")])
def test_body_contract_cannot_overwrite_headers_or_create_nodes(data):
    with pytest.raises(ValueError):
        _proposal_from_llm_json(response(**data), body_base=BASE)


def test_study_report_matches_public_aggregates():
    raw = (ROOT / "web/anchor-study.json").read_text()
    assert not any(k in raw for k in ("sample_id", "dev_golden_", "image_id", "raw_response", "data:image/",
                                      "repo_rel_path", "messages", "policy_markdown"))
    report = json.loads(raw)
    assert (report["arms"], report["matched"]) == summarize(report["rows"])
    attempts = [a for row in report["rows"] for a in row["arms"]]
    assert sum(a["cost_usd"] for a in attempts) == pytest.approx(report["writer_usd"])
    assert sum(p["cost_usd"] for p in report["passes"]) == pytest.approx(report["judges_usd"])
    assert len({p["id"] for p in report["passes"]}) == len(report["passes"])
    assert report["cost_usd"] == pytest.approx(report["judges_usd"] + report["writer_usd"] +
                                              report["body_check"]["cost_usd"])
    assert len(report["controls"]) == 2
