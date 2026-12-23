"""One local policy change, one evidence trail. No network or paid calls."""
import json

import pytest

from pipeline import experiment as exp
from pipeline import policy_diff, rule_focus
from scripts import run_experiment as driver
from tests.test_draft_guard import CHILD, ROOT, base, worker  # noqa: F401 (shared fixtures)


SUMMARY = "Unbroken contours favor a physical object over a reflection."
CHANGE = dict(path="GA.root.md", change="modified", before="Inspect the whole image.",
              after="Follow each contour to distinguish a reflection from a physical object.")


def reply(*items, summary=SUMMARY):
    return json.dumps({"summary": summary, "files": list(items)})


def test_local_replacement_preserves_everything_else(base):
    original = ROOT + "\n## Further guidance\nKeep checking for reflections.\n"
    (base / CHANGE["path"]).write_text(original)
    files, removed, focus = rule_focus.parse_rule(reply(CHANGE), base_dir=base)
    assert files == {"GA.root.md": original.replace(CHANGE["before"], CHANGE["after"])}
    assert not removed
    assert focus == {"summary": SUMMARY, "node": "GA.root", "change": "modified"}
    assert (base / CHANGE["path"]).read_text() == original  # staging is a separate step


@pytest.mark.parametrize("fields", [
    dict(path="../GA.root.md"), dict(change="removed"), dict(path="GA.unknown.md"),
    dict(content=ROOT), dict(before="## Decision rule"), dict(before="node_type: root"),
    dict(before="whole"), dict(before="Inspect the whole image.\n"), dict(after=""),
    dict(after="## Changed title"), dict(after=CHANGE["before"]), dict(after="word " * 101),
    dict(after="x" * 751), dict(after="Compare.\nRevise."), dict(after="Consider demo-image."),
    dict(after="<!-- hidden -->"), dict(after="[[GA.missing]]"), dict(after="Gemini voted yes."),
    dict(after="Inspect data:image/png;base64,AAAA"), dict(after="An anchor called demo.png"),
    dict(after="Compare https://example.com"), dict(before=[]), dict(path=None), dict(change={}),
])
def test_rejects_nonlocal_or_invalid_edits(base, fields):
    with pytest.raises(ValueError):
        rule_focus.parse_rule(reply({**CHANGE, **fields}), base_dir=base, reserved=["demo-image"])


@pytest.mark.parametrize("raw", [
    "", "{}", reply(), reply(CHANGE, CHANGE), reply(CHANGE, summary=""),
    reply(CHANGE, summary="x" * 141), reply(CHANGE, summary="Demo\ntext"),
    reply(CHANGE, summary="<b>Describe</b>"), reply(CHANGE, summary="Image demo-image."),
    reply(CHANGE, summary="Haiku misread this."), reply(CHANGE, summary="FPR was 17%."),
    reply(CHANGE, summary="As illustrated in image.jpg"), reply(CHANGE, summary=[]),
    reply(CHANGE).replace('{"summary":', '{"summary":"First", "summary":'),
    reply(CHANGE).replace('"before":', '"before":"First", "before":'),
])
def test_rejects_untrusted_summary_or_multiple_changes(base, raw):
    with pytest.raises(ValueError) as error:
        rule_focus.parse_rule(raw, base_dir=base, reserved=["demo-image"])
    assert "demo-image" not in str(error.value)


def test_ambiguous_excerpt_is_rejected(base):
    (base / CHANGE["path"]).write_text(ROOT + CHANGE["before"])
    with pytest.raises(ValueError):
        rule_focus.parse_rule(reply(CHANGE), base_dir=base)


def test_new_node_must_be_one_connected_rule(base):
    content = CHILD.replace("## Decision rule", "# Contours\n\n## Decision rule")
    added = dict(change="added", path="GA.line.md", content=content)
    files, removed, focus = rule_focus.parse_rule(reply(added), base_dir=base)
    assert not removed and files == {"GA.line.md": content}
    assert focus == dict(node="GA.line", summary=SUMMARY, change="added")
    with pytest.raises(ValueError):
        rule_focus.parse_rule(reply(added), base_dir=base, allow_add=False)
    for bad in (content + "## Second rule\nRepeat.\n", content.replace("GA.root", "GA.other"),
                content.replace(CHANGE["before"], "word " * 101),
                content.replace("edges:", "canonical_examples:\n  - case-note\nedges:"),
                content.replace(CHANGE["before"], "## Not a decision.")):
        with pytest.raises(ValueError):
            rule_focus.parse_rule(reply({**added, "content": bad}), base_dir=base)


@pytest.mark.parametrize("area", ["Generative_AI", "MNIST_Digits"])
def test_prompt_and_fake_draft_have_the_same_contract(base, area):
    args = dict(policy_markdown=ROOT, base_version="v0.1", area=area, anchors=[],
                max_changes=1, k=1, growth_target={"node": "GA.root"})
    messages = exp.build_drafter_messages(**args, single_rule=True)
    system = messages[0]["content"]
    assert rule_focus.REPLY in system and exp.GROWTH_TARGET_GUIDANCE in system
    assert exp._BODY_REPLY not in system and exp._FULL_FILE_REPLY not in system
    assert "DELETING" not in system and "Some records may have text only" in system
    raw = exp.fake_drafter_callable(base)(messages)
    assert rule_focus.parse_rule(raw, base_dir=base)[2]["node"] == "GA.root"
    ordinary = exp.build_drafter_messages(**args, body_edits=True)
    assert exp._BODY_REPLY in ordinary[0]["content"]
    assert rule_focus.REPLY not in ordinary[0]["content"]


def test_cli_conflicts_fail_before_work_starts(monkeypatch):
    monkeypatch.setattr(driver.signal, "signal", lambda *args: None)
    cli = ["--models", "judge-a", "--policy-version", "v0.1"]
    assert driver.parse_args(cli).max_changes == 3 and not driver.parse_args(cli).single_rule
    assert driver.parse_args([*cli, "--single-rule"]).max_changes == 1
    for conflict in ("--max-changes", "--stack-size"):
        assert driver.main([*cli, "--single-rule", conflict, "2"]) == 2


def test_unfocused_draft_is_never_clipped_or_sent_to_judges(worker, tmp_path):
    state, requests, attempts = worker(["private rejected text"], "--single-rule")
    cycle = state["cycles"][1]
    assert state["single_rule"] and state["max_changes"] == 1
    assert cycle["draft_format"] == "single_rule"
    assert len(attempts) == 1 and len(requests) == 2  # baseline and training
    assert cycle["draft_validation"] == [dict(attempt=1, passed=False, errors=["single_rule"])]
    assert cycle["status"] == "skipped" and cycle["n_changes_applied"] == 0
    assert "rule_focus" not in cycle and "private rejected text" not in json.dumps(cycle)
    assert not (tmp_path / "data/policy_proposals").exists()


def test_only_valid_rule_is_scored_and_recorded(worker, monkeypatch):
    replies = iter(["private rejected text", reply(CHANGE)])

    def complete(chat, messages, **kwargs):
        chat(messages)  # Record the request in the offline worker fixture.
        return next(replies)

    monkeypatch.setattr(policy_diff, "_call_chat_with_retries", complete)
    state, requests, attempts = worker([ROOT, ROOT], "--single-rule", "--draft-attempts", "2")
    assert len(attempts) == 2 and len(requests) == 4
    assert "private rejected text" not in json.dumps(attempts[1])
    assert rule_focus.REPAIR in json.loads(attempts[1][-1]["content"])["repairs"]
    cycle = state["cycles"][1]
    assert cycle["status"] == "accepted"
    assert cycle["rule_focus"] == {"summary": SUMMARY, "node": "GA.root", "change": "modified"}
    assert [result["passed"] for result in cycle["draft_validation"]] == [False, True]
    assert cycle["draft_screen"]["screens"][0]["attempt"] == 2


@pytest.mark.parametrize("area", ["Generative_AI", "MNIST_Digits"])
def test_seed_graph_dry_run_and_edit_only_contract(area):
    seed = driver.ROOT / "policy-graph" / area / "v0.1"
    system = exp.drafter_system_prompt(area=area, max_changes=1, body_edits=True)
    edit_only = rule_focus.focus_prompt(system, allow_add=False)
    assert "Only modify an existing node." in edit_only and '"change":"added"' not in edit_only
    raw = rule_focus.fake_reply(seed)
    files, removed, focus = rule_focus.parse_rule(raw, base_dir=seed, allow_add=False)
    assert not removed and list(files) == [focus["node"] + ".md"]


def test_rejected_draft_carries_only_safe_repair_text_to_next_cycle(worker):
    state, requests, attempts = worker(["untrusted note", "untrusted note"], "--single-rule", "--k-max", "2")
    assert len(attempts) == 2 and len(requests) == 3
    assert rule_focus.REPAIR in json.dumps(attempts[1])
    assert "untrusted note" not in json.dumps(attempts[1])
    assert all("rule_focus" not in c for c in state["cycles"])
