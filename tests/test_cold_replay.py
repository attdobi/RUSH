"""Offline checks for separating training diagnostics from promoted GenAI rules."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from pipeline.manifest import load_policy_markdown
from pipeline.providers import kg_label
from scripts import cold_replay as replay


QUESTION = "Is this image AI-generated (made by a generative image model) rather than a real photograph?"
SHADOW = "Conflicting cast shadows suggest generation unless multiple lights explain them."
GLASS = "Broken reflections suggest generation unless the surface is curved."


@pytest.fixture
def study():
    system, user = kg_label.brief_prompt(load_policy_markdown(replay.SEED))
    steps = [dict(iteration=i, kept=False, screens=[]) for i in range(1, 6)]
    for i, text in ((1, SHADOW), (4, GLASS)):
        steps[i - 1]["screens"] = [
            dict(passed=False, text="Never render a failed attempt."),
            dict(passed=True, node="Visible geometry", text=text,
                 polarity="positive", rule="Check the physical relationship."),
        ]
    return dict(schema="rush.cold-start/1", steps=steps, prompts=dict(system=system, user=user))


def test_real_task_seed_renders_question_alone():
    seed = load_policy_markdown(replay.SEED)
    assert kg_label.task_with_rules(QUESTION, []) == QUESTION
    assert kg_label.empty_start_prompt(seed) == QUESTION
    assert kg_label.prompt(seed) == (kg_label.COMPACT, QUESTION)
    assert kg_label.brief_prompt(seed)[1] == QUESTION
    for invalid in ("", seed + seed, seed + "<!-- GA.old.md -->\nOld rule.",
                    seed.replace("GA.root.md", "GA.learned.rule_001.md") + seed):
        with pytest.raises(ValueError):
            kg_label.empty_start_prompt(invalid)


@pytest.mark.parametrize("kept,iterations,rules", [(False, [1, 4], [SHADOW, GLASS]), (True, [4], [GLASS])])
def test_selection_and_candidate_do_not_promote(study, tmp_path, kept, iterations, rules):
    study["steps"][3]["kept"] = kept
    before = deepcopy(study)
    seed = {f.name: f.read_bytes() for f in replay.SEED.iterdir() if f.is_file()}
    official, selected = replay.selected(study)
    assert official is kept and [i for i, _ in selected] == iterations
    folder = tmp_path / "diagnostic"
    graph = replay.prepare(study, folder)
    assert graph == folder / "step-4"
    links = replay.read(graph / "edges.json")
    assert len(links) == len(rules)
    assert {e["source_node_id"] for e in links} == {
        f"GA.learned.rule_{n:03d}" for n in range(1, len(rules) + 1)}
    assert all(e["target_node_id"] == "GA.root" for e in links)
    rendered = QUESTION + "\n\nRules\n- " + "\n- ".join(rules)
    assert kg_label.task_with_rules(QUESTION, rules) == rendered
    policy = load_policy_markdown(graph)
    assert kg_label.empty_start_prompt(policy) == rendered
    assert kg_label.brief_prompt(policy) == (study["prompts"]["system"], rendered)
    assert kg_label.prompt(policy)[1] == rendered
    with pytest.raises(ValueError):
        replay.prepare(study, folder)
    assert study == before
    assert {f.name: f.read_bytes() for f in replay.SEED.iterdir() if f.is_file()} == seed


@pytest.mark.parametrize("bad", ["unfinished", "two passed", "kept failed", "no pass", "out of order"])
def test_invalid_selection_writes_nothing(study, tmp_path, bad):
    steps = study["steps"]
    if bad == "unfinished":
        steps.pop()
    elif bad == "two passed":
        steps[0]["screens"][0]["passed"] = True
    elif bad == "kept failed":
        steps[1]["kept"] = True
    elif bad == "no pass":
        for step in steps:
            step["screens"].clear()
    else:
        steps.reverse()
    with pytest.raises(ValueError):
        replay.prepare(study, tmp_path / "diagnostic")
    assert not list(tmp_path.iterdir())


@pytest.fixture
def receipts(tmp_path, study, monkeypatch):
    folder = tmp_path / "cold" / "replay"
    candidate = replay.prepare(study, folder)
    pair = kg_label.brief_prompt(load_policy_markdown(candidate))
    baseline = kg_label.brief_prompt(load_policy_markdown(replay.SEED))
    sequence = ["question", "rules", "rules", "question"]
    design = dict(sequence=sequence, models=list(replay.PANEL),
                  prompts=dict(question=replay.digest("\n".join(baseline)), rules=replay.digest("\n".join(pair))))
    (folder / "design.json").write_text(json.dumps(design))
    for i, arm in enumerate(sequence):
        receipt = dict(arm=arm, repeat=i // 2 + 1, seconds=1, run_id=str(i))
        (folder / f"pass-{i}.json").write_text(json.dumps(receipt))

    truth = {str(i): "gen_ai" if i % 2 else "not_gen_ai" for i in range(200)}
    monkeypatch.setattr(replay, "frozen_inputs", lambda _: (truth, {}, {}, None))
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))

    def collect(rid, ids, hashes, *, prompt, version, groups):
        assert ids == set(truth) and groups == [list(truth)[i:i+10] for i in range(0, 200, 10)]
        assert prompt == kg_label.BRIEF
        expected = "v0.0" if sequence[int(rid)] == "question" else "Generative_AI.cold." + replay.digest(pair[1])[:16]
        assert version == expected
        votes = [dict(model_id=m, image_id=i, label=y, justification="Visible cue", confidence=.8)
                 for m in replay.PANEL for i, y in truth.items()]
        bill = [dict(model_id=m, cost_usd=.04) for m in replay.PANEL]
        return votes, bill, {}

    monkeypatch.setattr(replay, "collect", collect)
    return folder


def test_replay_is_read_only_and_never_promotes(study, receipts, tmp_path):
    before = deepcopy(study)
    def snapshot():
        return {p: p.read_bytes() for p in receipts.rglob("*") if p.is_file()}
    files = snapshot()
    result = replay.replay(tmp_path, study)
    assert not result["official"] and result["iterations"] == [1, 4]
    assert [r["repeat"] for r in result["comparisons"]] == [1, 2]
    assert result["cost_usd"] == .48
    assert study == before and snapshot() == files


@pytest.mark.parametrize("file,key,value", [
    ("design.json", "models", []), ("design.json", "prompts", {"rules": "changed"}),
    ("pass-2.json", "repeat", 1), ("pass-3.json", "arm", "rules"), ("pass-3.json", "run_id", "0"),
])
def test_replay_requires_frozen_panel_prompts_and_unique_passes(study, receipts, tmp_path, file, key, value):
    path = receipts / file
    path.write_text(json.dumps({**replay.read(path), key: value}))
    with pytest.raises(ValueError):
        replay.replay(tmp_path, study)


def test_replay_rejects_missing_individual_vote_even_if_panel_answers(study, receipts, tmp_path, monkeypatch):
    collect = replay.collect

    def incomplete(*args, **kwargs):
        votes, bill, info = collect(*args, **kwargs)
        return votes[:-1], bill, info

    monkeypatch.setattr(replay, "collect", incomplete)
    with pytest.raises(ValueError, match="Incomplete replay"):
        replay.replay(tmp_path, study)


def test_replay_rejects_rewritten_rule(study, receipts, tmp_path):
    study["steps"][0]["screens"][1]["text"] = "New rule after the fact."
    with pytest.raises(ValueError, match="selected rules changed"):
        replay.replay(tmp_path, study)
