"""Offline checks for ranking decisive training errors before disagreements."""
from pipeline import experiment as exp
from pipeline.web import _safety
from scripts import run_experiment


def row(name, labels, truth="gen_ai", confidence=.9):
    return dict(image_id=name, sme_truth=truth, misalignment_type="model_vs_sme",
                votes=[dict(model_id=str(i), label=v, confidence=confidence)
                       for i, v in enumerate(labels)])


def select(records, strategy="majority_first", limit=10):
    anchors = exp.select_anchors(records, seed=2, k=3, max_anchors=limit,
                                 strategy=strategy, train_ids={r["image_id"] for r in records} - {"held"})
    return [r["image_id"] for r in anchors]


def test_majority_priority_ties_filtering_and_order():
    wrong, right = "not_gen_ai", "gen_ai"
    majority = [row("c", [wrong, wrong, right], confidence=.51),
                row("b", [wrong, wrong, "abstain"]), row("a", [wrong, wrong, "abstain"])]
    split = [row("tie", [wrong, right, "abstain"]), row("correct-majority", [right, right, wrong])]
    records = split + majority + [row("held", [wrong] * 3), row("no-vote", ["abstain", "", None]),
                                  row("aligned", [right, right, "abstain"]), row("missing", [wrong], None)]
    expected = select(majority, "top_importance") + select(split, "top_importance")
    assert select(records) == select(records[::-1]) == expected
    assert select(records, limit=2) == ["a", "b"]


def test_wrong_digits_must_agree_on_one_strict_majority():
    extras = [row("tie", ["1", "2", "abstain"], "7"),
              row("plurality", ["1", "1", "2", "3"], "7")]
    majority = row("winner", ["1", "1", "7"], "7", confidence=.51)
    assert select(extras + [majority]) == ["winner", *select(extras, "top_importance")]


def test_removed_judges_do_not_cast_majority_votes():
    records = [row("after", ["1", "1", "7"], "7"),
               row("before", ["7", "1", "1"], "7", confidence=.51)]
    kept = exp.strip_noncompliant_votes(records, {"0"})
    assert select(kept) == ["before", "after"]


def test_cli_and_web_expose_strategy_without_changing_legacy_defaults():
    args = ["--models", "judge", "--policy-version", "v0.1"]
    assert run_experiment.parse_args(args).strategy == "random_misalignment"
    assert run_experiment.parse_args([*args, "--strategy", "majority_first"]).strategy == "majority_first"
    assert _safety._experiment_strategy("majority_first") == "majority_first"
