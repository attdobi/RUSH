"""A rule that does nothing has to score zero, whatever was kept before it. No paid calls.

Answers change by chance, and a rule is kept partly because the readings of its checks came out lucky. If the loop
then takes such a reading as the "before" of its next check, every later rule looks worse than it is. The principle is
from a paper on score centering (https://arxiv.org/abs/2609.20807): where nothing can be learned, nothing may seem to
change.

Chance is fair here. The judge gets one image in every ten wrong, another one each time, so any two readings of the
same images have equally many mistakes. A rule that changes nothing then comes out at exactly zero, unless one of the
two was picked for its luck. This is about the graph. In a tree, both sides share every answer but the new question's.
"""
import json
import random

import pytest

from pipeline.experiment import judge_pass
from pipeline.manifest import load_policy_markdown
from pipeline.tree import question_pool
from scripts import run_experiment as graph_cli
from tests.test_equal_arms import grow  # noqa: F401 - fixture
from tests.test_hidden_rule import AREA, reply, sets  # noqa: F401 - fixture
from tests.test_rule_pool import WIDE

# One draft at a time, with every image read once and wide limits, so that the count alone decides. And the loop of the
# growth studies: three writers fill a pool of rules, and images whose answer changed are read three times.
ONE_WRITER = ["--batch-n", "100", "--draft-attempts", "1", "--gate-reask", "0", "--gate-flip-alpha", "0.05",
              "--gate-recall-tol", "0.2", "--gate-fpr-tol", "0.2"]
POOL = [*WIDE, "--writers", "3", "--no-gate-reask-original-groups"]


@pytest.fixture
def later_steps(grow, tmp_path, monkeypatch):  # noqa: F811
    """Keep one rule thanks to lucky readings. The rules after it help on some training images, or on none."""
    truth = grow["truth"]
    flagged = sorted(i for i in truth if truth[i] == "flag")
    # The judge misses every flagged image that no rule covers. The first rule covers two in three.
    covers = {"First rule": {i for n, i in enumerate(flagged) if n % 3}}

    def judge(*, sample_ids, label, models, run_id, policy_version, policy_dir=None, **_):
        rules = load_policy_markdown(policy_dir or tmp_path / "policy-graph" / AREA / policy_version)
        covered = {i for title, images in covers.items() if title in rules for i in images}
        wrong = {i for i in sample_ids if truth[i] == "flag" and i not in covered}
        # The luck: no other mistake in the readings that decide on the first rule.
        if policy_version != "v0.0" or "First rule" not in rules:
            chance = random.Random(label)
            for ten in judge_pass.requests_of(sample_ids):
                wrong.update(chance.sample(right, 1) if (right := [i for i in ten if i not in wrong]) else [])
        records = [dict(image_id=i, sme_truth=truth[i], misalignment_type="all_wrong" if i in wrong else "all_agree",
                        votes=[dict(image_id=i, model_id=m, label=truth[i] if i not in wrong else
                                    "no_flag" if truth[i] == "flag" else "flag") for m in models]) for i in sample_ids]
        folder = tmp_path / "data/runs" / run_id
        (folder / "scoring").mkdir(parents=True)
        (folder / "label_votes.jsonl").write_text("".join(json.dumps(v) + "\n" for r in records for v in r["votes"]))
        (folder / "scoring/misalignment.json").write_text(json.dumps({"records": records}))
        return dict(run_id=run_id, errored_calls=0)

    def go(loop, helps_on):
        helped = set(helps_on(sorted(i for i in truth if "training" in i)))
        covers["Later rule"] = helped.intersection(flagged) - covers["First rule"]
        monkeypatch.setattr(graph_cli, "_run_child", judge)
        state, _, _ = grow["go"](reply(title="First rule"), *(reply(title=f"Later rule {n}") for n in range(20)),
                                 options=["--k-max", "3", *loop])
        first, *later = (c for c in state["cycles"] if c["k"])
        if [c["status"] for c in (first, *later)] != ["accepted", "skipped", "skipped"]:
            raise RuntimeError("the first rule was to be kept, and no other one")
        return later

    return go


def score(good, bad, gain=None):
    """What a check counts for a rule: right answers gained minus those lost, over all readings of changed images."""
    return good - bad if gain is None else gain


@pytest.mark.parametrize("loop, helps_on", [
    (ONE_WRITER, lambda training: ()), (POOL, question_pool.half_to_look_at)], ids=["one writer", "a pool of rules"])
def test_a_rule_that_does_nothing_scores_zero_in_the_training_check(later_steps, loop, helps_on):
    # From the pool, a rule gets here if it helps on the half of the images its writer saw. The check has the others.
    checks = [check for step in later_steps(loop, helps_on) for check in step["draft_screen"]["screens"]]
    assert {score(c["flips_good"], c["flips_bad"], c.get("gain")) for c in checks} == {0}
    assert all(c["flips_good"] for c in checks)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "Known limit: validation goes on from the reading that a rule was kept for (docs/TECHNICAL-REFERENCE.md, section "
    "12). A new reading costs money in every run, so it is the owner's decision."))
@pytest.mark.parametrize("loop", [ONE_WRITER, POOL], ids=["one writer", "a pool of rules"])
def test_a_rule_that_does_nothing_scores_zero_at_validation(later_steps, loop):
    # A rule gets here if it helps on training images.
    checks = [step["gate"]["flips"] for step in later_steps(loop, lambda training: training)]
    assert {score(c["good"], c["bad"], c.get("gain")) for c in checks} == {0}
