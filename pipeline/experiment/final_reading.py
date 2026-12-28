"""Score the final reading: every reader under the simple question, the graph and the tree.

Pure functions over answers that other runs already recorded. The runs are
made by ``scripts/run_final_reading.py`` and the verdict comes from
``pipeline.experiment.verdict``. The primary reader may answer every image
several times under each policy. A missing answer is wrong everywhere, as in
the verdict: a missed positive, or a false alarm on a negative image.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import datetime, timezone
import secrets
from statistics import fmean
from typing import Any

from pipeline.experiment import verdict
from pipeline.scoring import _common
from pipeline.scoring.decision_quality_multiclass import compute_multiclass_metrics
from pipeline.scoring.tasks import ScoringTask
from pipeline.scoring.thresholds import is_probability, pick_recall_fpr_cut
from pipeline.tree.trace import hard_label

SIMPLE, SIMPLE_AGAIN = "simple question", "simple question, second reading"
# Two controls that cost nothing, because the simple question is read twice anyway.
TUNED = "simple question, tuned cutoff"
TWICE = "simple question asked twice, one yes is enough"
GRAPH, TREE = "graph", "tree"
# The hidden-rule test only: what the primary reader does when it is told the rule.
TRUE_RULE = "the true rule, written by hand"
# What each arm must also beat before its gain counts as learned. Any added rule changes some
# answers, and so does any second look at an image. For digits the second look is free, see ``once_more``.
NEUTRAL = "simple question with a neutral rule"
ASKED_AGAIN = "simple question, asked again where the tree asks"
NEUTRAL_RULE = ("Consider the whole image before you choose the label, from the main subject to the "
                "background and the edges.")
CONTROL_OF = {GRAPH: NEUTRAL, TREE: ASKED_AGAIN}
# Labeled pictures alone, as many as the graph shows, chosen without any growth: the reader's surest
# mistakes on the training images, known as "Confidence", and pictures drawn by chance with the graph's
# labels. Several draws are several readings of one policy, because one draw can be lucky.
SUREST = "as many pictures: its surest mistakes"
BY_CHANCE = "as many pictures: drawn by chance"
_KEEPS = {GRAPH: "rule", TREE: "question"}
# The three questions that get a verdict.
MAIN = (f"{GRAPH} against {SIMPLE}", f"{TREE} against {SIMPLE}", f"{GRAPH} against {TREE}")

Answers = dict[str, str]
# The images of each request, together.
Requests = Sequence[Sequence[str]]
# A label no task has, so that a missing answer can never count as right.
_MISSING = "__missing__"


def mint_reading_id() -> str:
    return f"final-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{secrets.token_hex(3)}"


def judge_answers(votes: Iterable[Mapping[str, Any]], task: ScoringTask) -> dict[str, Answers]:
    """``{judge: {image: label}}`` from ``label_votes.jsonl`` rows."""
    out: dict[str, Answers] = {}
    for vote in votes:
        if vote.get("label") in task.classes:
            out.setdefault(_common.labeler_id_for(vote), {})[str(vote["image_id"])] = str(vote["label"])
    return out


def judge_scores(votes: Iterable[Mapping[str, Any]], task: ScoringTask, model_id: str
                 ) -> dict[str, float]:
    """``{image: P(positive)}`` from one judge's confidence in the label it chose."""
    out = {}
    for vote in votes:
        score = vote.get("confidence")
        if (_common.labeler_id_for(vote) == model_id and vote.get("label") in task.classes
                and is_probability(score)):
            positive = vote["label"] == task.positive_class
            out[str(vote["image_id"])] = float(score) if positive else 1 - float(score)
    return out


def tree_answers(traces: Iterable[Mapping[str, Any]], task: ScoringTask) -> dict[str, Answers]:
    """``{router: {image: label}}``. A walk with an unanswered question has no label."""
    out: dict[str, Answers] = {}
    for row in traces:
        answers = out.setdefault(str(row["model_id"]), {})
        if (label := hard_label(row)) in task.classes:
            answers[str(row["image_id"])] = label
    return out


def tree_requests(answers: Iterable[Mapping[str, Any]], requests: Requests) -> list[list[str]]:
    """The images that a judge saw together when it last answered, for one walk down a tree.

    ``answers`` are the rows of the walk in the order they came. An image that the tree asked
    nothing stays in the request of its first answer, which is one of ``requests``.
    """
    last = {str(row["image_id"]): str(row["call_id"]) for row in answers if row["phase"] != "root"}
    asked: dict[str, list[str]] = {}
    for image_id, call in last.items():
        asked.setdefault(call, []).append(image_id)
    rest = ([i for i in group if i not in last] for group in requests)
    return [*asked.values(), *(group for group in rest if group)]


def direct_answers(calls: Iterable[Mapping[str, Any]], task: ScoringTask) -> dict[str, Answers]:
    """``{Decisions model: {image: label}}`` from ``calls.jsonl`` rows."""
    out: dict[str, Answers] = {}
    for call in calls:
        answers = out.setdefault(str(call["api"]), {})
        if call.get("pred_plain_rule") in task.classes:
            answers[str(call["image_id"])] = str(call["pred_plain_rule"])
    return out


def score(answers: Mapping[str, str], truth: Mapping[str, str], task: ScoringTask) -> dict[str, Any]:
    """Counts and rates over every image in ``truth``. Digits get macro averages."""
    right = sum(answers.get(i) == label for i, label in truth.items())
    out = {"n": len(truth), "right": right, "missing": sum(i not in answers for i in truth)}
    if task.positive_class is None:
        metrics = compute_multiclass_metrics([answers.get(i, _MISSING) for i in truth],
                                             list(truth.values()), classes=task.classes,
                                             abstain=task.abstain)
        return {**out, "recall": metrics["macro_recall"], "fpr": metrics["macro_fpr"]}
    positive = [i for i, label in truth.items() if label == task.positive_class]
    negative = [i for i in truth if truth[i] != task.positive_class]
    caught = sum(answers.get(i) == truth[i] for i in positive)
    alarms = sum(answers.get(i) != truth[i] for i in negative)
    return {**out, "caught": caught, "positives": len(positive), "false_alarms": alarms,
            "negatives": len(negative), "recall": round(caught / len(positive), 6),
            "fpr": round(alarms / len(negative), 6)}


def rate_ranges(rates: Mapping[str, Any], truth: Mapping[str, str], task: ScoringTask
                ) -> dict[str, list[float] | None]:
    """The 95% range of recall and FPR on these images. The averages over ten digits have none."""
    positives = sum(label == task.positive_class for label in truth.values())
    return {f"{rate}_range": None if task.positive_class is None or rates[rate] is None
            else verdict.rate_range(rates[rate], n)
            for rate, n in (("recall", positives), ("fpr", len(truth) - positives))}


def average(readings: Sequence[Mapping[str, str]], truth: Mapping[str, str], task: ScoringTask
            ) -> dict[str, Any]:
    """The average reading. Counts stay whole images. The ``_each`` lists have one entry per reading.

    ``same_every_time`` counts the images that got one and the same answer in all
    readings. It is None for a single reading.
    """
    each = [score(answers, truth, task) for answers in readings]
    row = {}
    for key, first in each[0].items():
        mean = fmean(one[key] for one in each)
        row[key] = round(mean) if isinstance(first, int) else round(mean, 6)
    same = sum(len({answers.get(i) for answers in readings}) == 1 for i in truth)
    return {**row, **rate_ranges(row, truth, task), "readings": len(each),
            "same_every_time": same if len(each) > 1 else None,
            **{f"{key}_each": [one[key] for one in each] for key in ("right", "recall", "fpr")}}


def tune_cutoff(scores: Mapping[str, float], truth: Mapping[str, str], task: ScoringTask
                ) -> dict[str, Any]:
    """The cutoff control. It must be tuned on training images, never on the ones it is scored on.

    It keeps to the gate's limit, as every learned rule has to. A cutoff that
    may raise FPR further would be a different trade, not a control.
    """
    ids = sorted(set(scores) & set(truth))
    cut = pick_recall_fpr_cut([scores[i] for i in ids],
                              [truth[i] == task.positive_class for i in ids],
                              max_extra_fpr=verdict.MAX_LOSS)
    return {"cutoff": cut, "tuned_on": len(ids),
            "rule": "largest recall minus FPR on training images, with FPR at most "
                    f"{verdict.MAX_LOSS} above the plain answer"}


def at_cutoff(scores: Mapping[str, float], cut: float, task: ScoringTask) -> Answers:
    (negative,) = (c for c in task.classes if c != task.positive_class)
    return {i: str(task.positive_class) if p >= cut else negative for i, p in scores.items()}


def one_yes(first: Mapping[str, str], second: Mapping[str, str], task: ScoringTask) -> Answers:
    """Two readings of one question. An image is positive if either of them says so."""
    return {i: str(task.positive_class) if task.positive_class in (first.get(i), second.get(i))
            else first.get(i, second.get(i)) for i in {**first, **second}}


def _compare(truth: Mapping[str, str], before: Sequence[Answers], after: Sequence[Answers],
             task: ScoringTask, *requests: Requests | None) -> dict[str, Any]:
    """A reading that was stopped can hold more readings of one policy. Compare as many of each.

    With several ways to say which images go together, the one that leaves most to chance counts.
    """
    both = min(len(before), len(after))
    return max((verdict.compare(truth, before[:both], after[:both], positive=task.positive_class,
                                requests=groups) for groups in requests), key=lambda row: row["p"])


def comparisons(truth: Mapping[str, str], by_policy: Mapping[str, Sequence[Answers]],
                task: ScoringTask, requests: Requests | None = None,
                own_requests: Mapping[str, Requests] | None = None) -> dict[str, dict[str, Any]]:
    """Every policy this reader has read against the simple question, and graph against tree."""
    pairs = {f"{policy} against {SIMPLE}": (SIMPLE, policy)
             for policy in by_policy if policy not in (SIMPLE, SIMPLE_AGAIN)}
    pairs[MAIN[-1]] = (TREE, GRAPH)
    return _compare_pairs(truth, by_policy, pairs, task, requests, own_requests or {})


def _compare_pairs(truth: Mapping[str, str], by_policy: Mapping[str, Sequence[Answers]],
                   pairs: Mapping[str, tuple[str, str]], task: ScoringTask, requests: Requests | None,
                   own_requests: Mapping[str, Requests]) -> dict[str, dict[str, Any]]:
    """Both policies of a pair were read in ``requests``, or in the ones a policy has of its own."""
    return {name: _compare(truth, by_policy[before], by_policy[after], task, requests,
                           *(own_requests[p] for p in (before, after) if p in own_requests))
            for name, (before, after) in pairs.items() if before in by_policy and after in by_policy}


def verdicts(truth: Mapping[str, str], by_policy: Mapping[str, Answers], pairs: Mapping[str, tuple[str, str]],
             task: ScoringTask) -> dict[str, dict[str, Any]]:
    """One family of comparisons between policies that one reader has read once, each as (before, after)."""
    return verdict.decide(_compare_pairs(truth, {policy: [answers] for policy, answers in by_policy.items()},
                                         pairs, task, None, {}))


def once_more(first: Answers, again: Answers, labels: Collection[str]) -> Answers:
    """The second reading of the simple question, with the first one's answer wherever it gave ``labels``.

    A grown tree starts from the second reading and asks something after these labels. So this is
    the tree without its questions: the reader only looks at the same images once more.
    """
    return {i: first.get(i, label) if label in labels else label for i, label in again.items()}


def summarize(truth: Mapping[str, str], readings: Sequence[tuple[str, str, Answers]], *,
              task: ScoringTask, primary: str | None = None, tuned: Sequence[Answers] = (),
              grew: Mapping[str, bool] | None = None, requests: Mapping[str, Requests] | None = None,
              max_loss: float = verdict.MAX_LOSS, best_start: str | None = None,
              own_requests: Mapping[str, Requests] | None = None,
              asks_after: Collection[str] = (), draws: int = 1) -> dict[str, Any]:
    """Rows, comparisons and verdicts for ``(policy, reader, answers)`` readings.

    A policy and reader that come up again are a further reading. ``tuned`` holds
    the primary reader's simple question at the tuned cutoff, one per reading.
    The other free control joins its two readings of the simple question. Both
    need a yes/no task. Only ``primary``, the reader named before the runs, gets
    verdicts. Everyone else's comparisons are secondary: counts and
    intervals. ``grew`` says whether each arm kept a rule. An arm that did not
    is not read, and its verdict is "did not grow". ``requests`` has, for each
    reader that reads several images at once, the images that go together.
    ``own_requests`` has them for each policy that the primary reader read in other
    groups, such as a tree that asks a question among the images of one branch.
    ``max_loss`` is the largest drop on one rate that a winner may have, and 1
    leaves only the p value. ``best_start`` is the reader that did best on the
    simple question alone, named before the final images are read. What the
    primary reader has learned is also put against that reader's simple question.
    ``asks_after`` has the digits after which the grown tree asks something, for
    the control that looks at these images once more and costs nothing.
    ``draws`` is how many sets of pictures were drawn by chance. Each reading of
    the graph then stands beside a reading of every set.

    ``same_question_twice`` puts the simple question against itself. A small p
    value there means that whole readings drift, and then no verdict is safe.
    """
    requests, own = requests or {}, own_requests or {}
    by_reader: dict[str, dict[str, list[Answers]]] = {}
    rows = {}
    for policy, reader, answers in readings:
        by_reader.setdefault(reader, {}).setdefault(policy, []).append(answers)
        rows[policy, reader] = by_reader[reader][policy]
    mine = dict(by_reader.get(primary, {}))
    both = list(zip(mine.get(SIMPLE, ()), mine.get(SIMPLE_AGAIN, ())))
    twice = [] if task.positive_class is None else [one_yes(*two, task) for two in both]
    looked = [once_more(*two, asks_after) for two in both] if asks_after else []
    for policy, answers in ((TUNED, tuned), (TWICE, twice), (ASKED_AGAIN, looked)):
        if answers:
            rows[policy, primary] = mine[policy] = answers
    out: dict[str, Any] = {
        "results": [{"policy": policy, "reader": reader, **average(answers, truth, task)}
                    for (policy, reader), answers in rows.items()],
        "comparisons": {reader: comparisons(truth, policies, task, requests.get(reader),
                                            own if reader == primary else None)
                        for reader, policies in by_reader.items()},
        "changed_on_second_reading": {
            reader: sum(p[SIMPLE][0].get(i) != p[SIMPLE_AGAIN][0].get(i) for i in truth)
            for reader, p in by_reader.items() if SIMPLE in p and SIMPLE_AGAIN in p},
        "same_question_twice": {
            reader: _compare(truth, p[SIMPLE], p[SIMPLE_AGAIN], task, requests.get(reader))
            for reader, p in by_reader.items() if SIMPLE in p and SIMPLE_AGAIN in p},
        "verdicts": None,
    }
    if primary is not None:
        asked = out["comparisons"].get(primary, {})
        out["verdicts"] = verdict.decide({name: asked[name] for name in MAIN if name in asked},
                                         max_loss=max_loss)
        for arm, kept in (grew or {}).items():
            if not kept and arm in (GRAPH, TREE):
                out["verdicts"][f"{arm} against {SIMPLE}"] = {
                    "verdict": "did not grow", "why": f"the run kept no {_KEEPS[arm]}"}
        # Not part of the family. Could a cutoff alone have done it, or asking
        # twice? Any extra rule, or any second look? Each question is a family
        # of its own. The last one is what the controls reach alone, by the same rule.
        grown = [arm for arm in (GRAPH, TREE) if arm in mine]
        for name, pairs in (
                ("against_tuned_cutoff", {arm: (TUNED, arm) for arm in grown}),
                ("against_asked_twice", {arm: (TWICE, arm) for arm in grown}),
                ("against_control", {arm: (CONTROL_OF[arm], arm) for arm in grown}),
                ("controls_against_simple",
                 {c: (SIMPLE, c) for c in (TUNED, TWICE, NEUTRAL, ASKED_AGAIN)})):
            if found := _compare_pairs(truth, mine, pairs, task, requests.get(primary), own):
                out[name] = verdict.decide(found, max_loss=max_loss)
        # Does growing choose better pictures than the two ways that need no growth? And is the simpler of
        # the two any better than chance?
        beside = {arm: [one for one in mine[arm] for _ in range(draws)] for arm in (GRAPH, SUREST) if arm in mine}
        for name, policies, pairs in (
                ("against_surest_pictures", mine, {GRAPH: (SUREST, GRAPH)}),
                ("against_random_pictures", {**mine, **beside}, {arm: (BY_CHANCE, arm) for arm in beside})):
            if found := _compare_pairs(truth, policies, pairs, task, requests.get(primary), own):
                out[name] = verdict.decide(found, max_loss=max_loss)
        # Is a judge that has learned better than simply choosing the best model?
        best = by_reader.get(best_start, {})
        if start := [*best.get(SIMPLE, ()), *best.get(SIMPLE_AGAIN, ())]:
            if len(start) == 1:     # A second reader reads once. That stands beside every reading here.
                start *= max((len(mine[arm]) for arm in grown), default=1)
            out["against_best_start"] = verdict.decide(_compare_pairs(
                truth, {**mine, SIMPLE: start}, {arm: (SIMPLE, arm) for arm in grown}, task,
                requests.get(primary), own), max_loss=max_loss)
    return out
