"""Graph drafts can be screened on every training image seen so far, and a kept rule is read again. No paid calls."""
import json

import pytest

from pipeline import experiment as exp
from scripts import run_experiment as driver
from tests.test_draft_guard import ROOT, base  # noqa: F401 - fixture

RULES = [f"{ROOT}Rule {n} looks at the contour.\n" for n in range(4)]


def label(i, right):
    positive = int(i[4:]) % 2 == 1
    return "gen_ai" if positive == right else "not_gen_ai"


@pytest.fixture
def run(tmp_path, monkeypatch, base):  # noqa: F811
    manifest = tmp_path / "examples.jsonl"
    manifest.write_text("".join(json.dumps(dict(
        sample_id=f"seed{i}", label="ai_generated" if i % 2 else "not_ai_generated", label_int=i % 2,
        split="dev_golden", truth_tier="gold", repo_rel_path=f"seed{i}.jpg")) + "\n" for i in range(24)))
    passes, comparisons = [], []
    wrong = {"now": lambda i, name: True}

    def read(*, sample_ids, label: str, models, **_):
        folder = tmp_path / "data/runs" / f"pass{len(passes)}"
        (folder / "scoring").mkdir(parents=True)
        records = []
        for i in sample_ids:
            guess = globals()["label"](i, not wrong["now"](i, label))
            records.append(dict(image_id=i, sme_truth=globals()["label"](i, True),
                                votes=[dict(image_id=i, model_id=m, label=guess) for m in models]))
        passes.append((label, list(sample_ids)))
        (folder / "label_votes.jsonl").write_text("".join(
            json.dumps(v) + "\n" for r in records for v in r["votes"]))
        (folder / "scoring/misalignment.json").write_text(json.dumps({"records": records}))
        return dict(run_id=folder.name, errored_calls=0)

    original = exp.gate_comparison
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "_run_child", read)
    monkeypatch.setattr(driver.signal, "signal", lambda *args: None)
    monkeypatch.setattr(driver, "_run_cost", lambda _: 0.01)
    monkeypatch.setattr(exp, "gate_comparison", lambda b, a, truth, **k: (
        comparisons.append((b, a, truth)), original(b, a, truth, **k))[1])
    replies = iter(RULES)
    monkeypatch.setattr(exp, "fake_drafter_callable", lambda _: lambda messages, **__: json.dumps(
        {"files": [dict(path="GA.root.md", change="modified", content=next(replies))]}))

    def go(is_wrong, *args):
        wrong["now"] = is_wrong
        code = driver.main(["--area", "Generative_AI", "--manifest", str(manifest), "--models", "judge-a",
                            "--policy-version", "v0.1", "--seed", "2", "--k-max", "2", "--batch-n", "4",
                            "--test-n", "8", "--gate-mode", "metric_only", "--gate-reask", "0",
                            "--gate-flip-alpha", "1", "--draft-attempts", "1", *args])
        state = next(iter((tmp_path / "data/experiments").glob("*/experiment.json")), None)
        return code, state and json.loads(state.read_text()), passes, comparisons

    return go


def test_second_draft_is_screened_on_both_batches(run):
    # The start is wrong on every image. The first rule fixes two in three.
    def is_wrong(i, name):
        return "start" in name or "baseline" in name or "k1 train" in name or int(i[4:]) % 3 == 0

    code, state, passes, comparisons = run(is_wrong, "--screen-scope", "seen")
    assert code == 0 and state["screen_scope"] == "seen"
    first, second = (c for c in state["cycles"] if c["k"])
    assert first["status"] == "accepted"
    screens = [ids for name, ids in passes if "screen" in name]
    assert screens == [sorted(first["train_ids"]), sorted(first["train_ids"] + second["train_ids"])]
    # Before votes come from the policy in force, so the first batch is not compared with v0.1.
    before, _, truth = next(c for c in comparisons if set(c[2]) == set(screens[1]))
    assert {v["image_id"]: v["label"] == truth[v["image_id"]] for v in before} == {
        i: int(i[4:]) % 3 != 0 for i in screens[1]}


def test_a_kept_rule_is_read_again_before_the_next_draft(run):
    # The first rule is right about every image in its training check, by luck: a third are wrong later.
    def is_wrong(i, name):
        return "k1 draft screen" not in name and (
            "start" in name or "baseline" in name or "k1 train" in name or int(i[4:]) % 3 == 0)

    _, state, passes, comparisons = run(is_wrong, "--screen-scope", "seen")
    first, second = (c for c in state["cycles"] if c["k"])
    assert first["status"] == "accepted"
    old, new = sorted(first["train_ids"]), sorted(second["train_ids"])
    assert [ids for name, ids in passes if "train batch" in name] == [old, new + old]
    before, _, truth = next(c for c in comparisons if set(c[2]) == {*old, *new})
    assert {v["image_id"] for v in before if v["label"] != truth[v["image_id"]]} == {
        i for i in old + new if int(i[4:]) % 3 == 0}
    # The drafter still learns from the new batch alone.
    assert second["anchor_ids"] and {*second["anchor_ids"], *second["aligned_anchor_ids"]} <= set(new)


@pytest.fixture
def one_kept(run, monkeypatch):
    """The first rule is kept. The next two pass their training check, and validation refuses them."""
    read, cached = driver._run_child, {}

    def is_wrong(i, name):
        if name.startswith(("k2 candidate", "k3 candidate")) or "baseline" in name or "k1 train" in name:
            return True
        return "draft screen" not in name and int(i[4:]) % 3 == 0

    def go(breaks=None):
        def judge(**asked):
            if asked["label"] == breaks:
                raise RuntimeError("lost its connection")
            cached[asked["label"]] = not asked.get("bypass_label_cache")
            return read(**asked)

        monkeypatch.setattr(driver, "_run_child", judge)
        _, state, passes, _ = run(is_wrong, "--screen-scope", "seen", "--k-max", "3")
        # Every reading costs a cent here, and each is in the cost of its step.
        assert .01 + sum(c["cost_usd"] for c in state["cycles"][1:]) == pytest.approx(state["cost_usd_total"])
        return state, {name.split()[0]: sorted(ids) for name, ids in passes if "incumbent" in name}, cached

    return go


def test_a_kept_rule_has_its_validation_images_read_again_once(one_kept):
    # Otherwise the next check would go on from the reading that the rule was kept for.
    state, again, cached = one_kept()
    first, second, third = state["cycles"][1:]
    assert [c["status"] for c in (first, second, third)] == ["accepted", "skipped", "skipped"]
    assert again == {"k2": sorted(state["splits"]["test_ids"])}
    assert not cached["k2 incumbent validation (gate) eval"] and cached["k2 candidate validation (gate) eval"]
    assert [bool(c.get("test_run_id")) for c in state["cycles"]] == [True, False, True, False]
    assert second["cost_usd"] == pytest.approx(third["cost_usd"] + .01)


@pytest.mark.parametrize("breaks, read_in", [("candidate", "k2"), ("incumbent", "k3")])
def test_a_step_that_fails_does_not_pay_for_the_new_reading_twice(one_kept, breaks, read_in):
    state, again, _ = one_kept(f"k2 {breaks} validation (gate) eval")
    assert [c["status"] for c in state["cycles"][1:]] == ["accepted", "failed", "skipped"]
    assert list(again) == [read_in]


def test_default_screens_only_the_batch(run):
    code, state, passes, _ = run(lambda i, name: "screen" not in name and "candidate" not in name)
    batches = [sorted(c["train_ids"]) for c in state["cycles"] if c["k"]]
    assert code == 0 and [ids for name, ids in passes if "screen" in name] == batches


def test_needs_one_screened_draft_per_gate(run):
    assert run(lambda *_: True, "--screen-scope", "seen", "--stack-size", "2")[0] == 2
    assert run(lambda *_: True, "--screen-scope", "seen", "--draft-screen", "off")[0] == 2
