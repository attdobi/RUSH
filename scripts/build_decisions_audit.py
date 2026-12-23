"""Rebuild the public aggregate for the eight 2026-12-21 Decisions runs.

Uses only the Python standard library and the named run directories. No
manifest, images, credentials, model clients, or network are needed. Rows
are alternative replays. Only the eight disjoint call ledgers sum to spend.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from statistics import median
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "178e5a76"
GEN, DIGITS = "Generative_AI", "MNIST_Digits"
POS, NEG = "gen_ai", "not_gen_ai"
APIS = ("decisions/gpt-6-luna", "decisions/gemini-decision-2")
JUDGES = ("openai/gpt-6-luna-low", "google/gemini-3.1-flash-lite")
THIRD = "anthropic/claude-haiku-5-5-low"
DIRECT = {GEN: ("zs-20261221T070153-1c0ba9", "zs-20261221T070209-d3ff2a"),
          DIGITS: ("zs-20261221T070242-8d5577", "zs-20261221T070250-8b74af")}
TREES = {GEN: "texp-20261221T070352-9c08b2", DIGITS: "texp-20261221T070425-a45fac"}
GRAPH = "kgs-20261221T070335"
SIZES = {"validation": 100, "benchmark": 200}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def fingerprint(value):
    check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "bad fingerprint")
    return value


def index(rows, expected=None, *, truth=False):
    by_id = {r["image_id"]: r for r in rows}
    check(len(by_id) == len(rows), "duplicate image in a model and split")
    if expected is not None:
        check(by_id.keys() == expected.keys(), "image sets differ")
        if truth:
            check(all(r["truth"] == expected[i] for i, r in by_id.items()), "truth mismatch")
    return by_id


def accounting(calls):
    costs = [r["cost_usd"] for r in calls]
    check(all(type(c) in (float, int) and math.isfinite(c) and c > 0 for c in costs),
          "missing or invalid live price")
    reasons = [e for r in calls for e in r.get("question_errors", {}).values()]
    reasons.extend("refusal" for r in calls if r.get("error") == "refusal")
    return dict(calls=len(calls), cost_usd=round(math.fsum(costs), 12),
                errors=sum(bool(r.get("error")) for r in calls),
                refusals=reasons.count("refusal"), question_errors=len(reasons),
                safety_blocks=sum(str(r.get("error")).startswith("safety_block:") for r in calls))


def run(run_id, area, kind, calls, recorded_cost, **settings):
    counts = accounting(calls)
    check(counts["cost_usd"] == recorded_cost, "recorded cost disagrees with raw calls")
    source = {"direct": "run_metadata", "tie_break": "runner_commit"}.get(kind, "run_batch")
    return dict(run_id=run_id, area=area, kind=kind, settings=settings, **counts,
                revision="9601d698" if kind == "tie_break" else REVISION, revision_source=source)


def score(truth, pred, calls, *, fallback_negative=False):
    """Missing answers count as wrong except for the two explicit unflagged policies."""
    check(truth.keys() == pred.keys() and truth, "incomplete predictions")
    binary = POS in truth.values()
    classes = [POS] if binary else list("0123456789")
    n = len(truth)
    answered = sum(v is not None for v in pred.values())
    valid_right = sum(pred[i] == t for i, t in truth.items())
    if fallback_negative:
        pred = {i: p if p is not None else NEG for i, p in pred.items()}
    right = sum(pred[i] == t for i, t in truth.items())
    counts = accounting(calls)
    result = dict(n=n, right=right, answered=answered, unanswered=n - answered,
                  coverage=answered / n, accuracy=right / n, valid_right=valid_right,
                  valid_accuracy=valid_right / answered if answered else None, **counts,
                  usd_per_1000=round(counts["cost_usd"] * 1000 / n, 10))
    precisions, recalls, fprs = [], [], []
    for cls in classes:
        tp = sum(pred[i] == t == cls for i, t in truth.items())
        fp = sum(pred[i] == cls and t != cls for i, t in truth.items())
        positives = sum(t == cls for t in truth.values())
        precisions.append(tp / (tp + fp) if tp + fp else 0)
        recalls.append(tp / positives)
        fprs.append(fp / (n - positives))
        if binary:
            result.update(tp=tp, fp=fp, positives=positives, negatives=n - positives)
    for name, values in (("precision", precisions), ("recall", recalls), ("fpr", fprs)):
        result[name] = round(math.fsum(values) / len(values), 10)
    return result


def probability(value):
    check(type(value) in (int, float) and 0 <= value <= 1, "bad probability")
    return value


def tune(pairs):
    """Upper middle of the first longest run of best observed validation thresholds."""
    check(pairs, "no valid scores on validation")
    cuts = sorted({p for p, _ in pairs})
    hits = [sum((p >= cut) == positive for p, positive in pairs) for cut in cuts]
    best = max(hits)
    streak = length = start = 0
    for i, count in enumerate(hits):
        streak = streak + 1 if count == best else 0
        if streak > length:
            start, length = i + 1 - streak, streak
    return cuts[start + length // 2]


def predict(call, threshold):
    if call["error"]:
        return None
    probs = call["probabilities"]
    if threshold is not None:
        return POS if probability(probs["yes"]) >= threshold else NEG
    check(set(probs) == set("0123456789"), "missing digit probabilities")
    choice = call["provider_choice"]
    check(choice in probs and probs[choice] == max(map(probability, probs.values())),
          "provider choice outside maxima")
    return choice


def direct(data, area, truth, runs, rows):
    split = None
    for model, run_id in zip(APIS, DIRECT[area]):
        folder = data / "zero-shot" / run_id
        meta, calls = read(folder / "run.json"), lines(folder / "calls.jsonl")
        # The batch invocation supplies the direct cap and graph concurrency.
        # The runner records the other numeric settings in each run's metadata.
        check(meta["kind"] == "live" and meta["status"] == "finished"
              and meta["sets"] == SIZES and meta["concurrency"] == 8
              and meta["calls_per_image"] == 1 and meta["calls"] == len(calls)
              and meta["git_commit"] == REVISION and meta["api"] == model
              and meta["area"] == area and meta["run_id"] == run_id, "unexpected direct run")
        split = split or fingerprint(meta["split_plan_fingerprint"])
        check(split == meta["split_plan_fingerprint"] and len(calls) == sum(SIZES.values())
              and all(r["api"] == model for r in calls), "bad direct split or calls")
        groups = {s: [r for r in calls if r["set"] == s] for s in SIZES}
        for s, group in groups.items():
            actual = {i: r["truth"] for i, r in index(group).items()}
            vocab = {POS, NEG} if area == GEN else set("0123456789")
            check(len(actual) == SIZES[s] and set(actual.values()) == vocab
                  and len(set(Counter(actual.values()).values())) == 1, "wrong split balance")
            check(truth.setdefault(s, actual) == actual, "direct samples or truth differ")
        check(not truth["validation"].keys() & truth["benchmark"].keys(), "split overlap")
        runs.append(run(run_id, area, "direct", calls, meta["cost_usd"], model=model,
                        questions_per_image=1, concurrency=8, max_cost_usd=0.15))
        rules = [("direct", None)]
        if area == GEN:
            pairs = [(probability(r["probabilities"]["yes"]), r["truth"] == POS)
                     for r in groups["validation"] if not r["error"]]
            rules = [("direct", 0.5), ("tuned", tune(pairs))]
        for method, cut in rules:
            row = dict(run_id=run_id, area=area, model=model, method=method, threshold=cut)
            for s, group in groups.items():
                pred = {r["image_id"]: predict(r, cut) for r in group}
                row[s] = score(truth[s], pred, group)
                rule = "plain_rule" if method == "direct" else "cut_from_validation"
                saved = meta["scores"][s][rule]
                check(row[s]["right"] == saved["right"] and saved.get("cut", cut) == cut,
                      "direct replay differs from saved scores")
            rows.append(row)
    return split


def hard_label(nodes, answers):
    """An unknown question abstains only if reached by this image."""
    node = nodes["r"]
    while node["kind"] == "question":
        answer = answers[node["question_id"]]
        if answer["error"] or answer["probability"] is None:
            return None
        yes = probability(answer["probability"]) >= 0.5
        check(answer["answer"] == ("yes" if yes else "no"), "answer disagrees with probability")
        node = nodes[node["node_id"] + (".y" if yes else ".n")]
    return node["label"]


def tree_rows(data, area, split, truth, runs, rows):
    run_id = TREES[area]
    folder = data / "tree-experiments" / run_id
    meta, tree = read(folder / "experiment.json"), read(folder / "trees/t0.json")
    check(meta["experiment_id"] == run_id and meta["area"] == area and not meta["dry_run"]
          and meta["status"] == "completed" and meta["split_plan"]["fingerprint"] == split
          and meta["config"]["concurrency"] == 6 and meta["config"]["max_cost_usd"] == 0.6
          and tuple(meta["judge_models"]) == APIS and meta["config"]["validation_final"]
          and meta["k_max"] == 0 and meta["config"]["ask_scope"] == "tree"
          and tree["fingerprint"] == meta["current_tree"]["fingerprint"], "unexpected tree")
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    questions = {node["question_id"] for node in nodes.values() if node["kind"] == "question"}
    calls = lines(folder / "calls.jsonl")
    check(len(calls) == len(APIS) * sum(SIZES.values()), "wrong number of tree calls")
    runs.append(run(run_id, area, "tree", calls, meta["cost_usd_total"], models=APIS,
                    tree_fingerprint=fingerprint(tree["fingerprint"]), ask_scope="tree",
                    questions_per_image=len(questions), k_max=0, concurrency=6, max_cost_usd=0.6))
    by_model = {m: dict(run_id=run_id, area=area, model=m, method="tree", threshold=0.5)
                for m in APIS}
    tuned = {}
    for s, phase, filename in (("validation", "gate", "answers.jsonl"),
                               ("benchmark", "validation", "answers.validation.jsonl")):
        answers = defaultdict(dict)
        for r in lines(folder / filename):
            group = answers[r["call_id"]]
            check(r["question_id"] not in group, "duplicate tree answer")
            group[r["question_id"]] = r
        traces = lines(folder / "traces" / f"{phase}-t0.jsonl")
        for model in APIS:
            group = [r for r in calls if r["model_id"] == model and r["phase"] == phase]
            trace = index([r for r in traces if r["model_id"] == model], truth[s], truth=True)
            pred = {}
            for i, call in index(group, truth[s]).items():
                observed = answers.pop(call["call_id"], {})
                check(observed.keys() == questions == set(call["question_ids"])
                      and len(call["question_ids"]) == len(questions) and call["source"] == "live"
                      and all(a["image_id"] == i and a["model_id"] == model
                              and a["phase"] == phase and a["source"] == "live"
                              and a["error"] == call["question_errors"].get(q, call["error"])
                              for q, a in observed.items()),
                      "tree answer mismatch")
                pred[i] = hard_label(nodes, observed)
                check(trace[i]["tree_fingerprint"] == tree["fingerprint"]
                      and pred[i] == (None if trace[i]["n_defaulted"] else trace[i]["label"]),
                      "tree path replay differs from trace")
            by_model[model][s] = score(truth[s], pred, group)
            if area == GEN:
                # Use the same persisted soft probabilities as tree_cascade_report.
                probs = {i: probability(t["soft"]["label_probs"][POS]) for i, t in trace.items()
                         if t["soft"]["complete"] and not t["n_defaulted"]}
                if s == "validation":
                    cut = tune([(p, truth[s][i] == POS) for i, p in probs.items()])
                    tuned[model] = dict(run_id=run_id, area=area, model=model,
                                        method="tree_tuned", threshold=cut)
                cut = tuned[model]["threshold"]
                replay = {i: None if i not in probs else POS if probs[i] >= cut else NEG for i in trace}
                tuned[model][s] = score(truth[s], replay, group)
        check(not answers and len(traces) == len(APIS) * SIZES[s], "unexpected tree rows")
    rows.extend(by_model.values())
    rows.extend(tuned.values())


def graph_rows(data, split, truth, runs, rows):
    folder = data / "kg-subgraph" / GRAPH
    meta = read(folder / "summary.json")
    routes, labels = lines(folder / "routing.jsonl"), lines(folder / "labels.jsonl")
    check(meta["live"] and meta["role"] == "validation" and meta["area"] == GEN
          and meta["max_cost_usd"] == 2.5 and meta["run_id"] == GRAPH
          and meta["split_plan_fingerprint"] == split and meta["policy_version"] == "v0.1"
          and meta["threshold"] == 0.2 and len(labels) == 4 * len(truth), "wrong graph run")
    index(routes, truth)
    check(all(r["router"] == APIS[1] and len(r["probabilities"]) == 10 for r in routes),
          "unexpected routing model or questions")
    votes, full, sub = [], [], []
    for judge in JUDGES:
        for arm in ("full", "subgraph"):
            group = [r for r in labels if r["judge"] == judge and r["arm"] == arm]
            pred = {i: r["label"] if not r["error"] and r["label"] in (POS, NEG) else None
                    for i, r in index(group, truth, truth=True).items()}
            routed = arm == "subgraph"
            if routed:
                sub.extend(group)
            else:
                votes.append(pred)
                full.extend(group)
            rows.append(dict(run_id=GRAPH, area=GEN, method=arm, model=judge,
                             threshold=0.2 if routed else None, validation=None,
                             benchmark=score(truth, pred, group + (routes if routed else []))))
    runs.append(run(GRAPH, GEN, "graph", routes + labels, meta["spend_usd"],
                    judges=JUDGES, router=APIS[1], policy_version="v0.1", threshold=0.2,
                    router_calls=len(routes), router_questions=10 * len(routes),
                    router_cost_usd=accounting(routes)["cost_usd"], concurrency=6, max_cost_usd=2.5,
                    full_pair_cost_usd=accounting(full)["cost_usd"],
                    subgraph_pair_cost_usd=accounting(sub + routes)["cost_usd"]))

    folder = data / "tie-breaks" / GRAPH
    tie, calls = read(folder / "summary.json"), lines(folder / "calls.jsonl")
    check(tie["source"] == GRAPH and tie["split_plan_fingerprint"] == split
          and tuple(tie["judges"]) == JUDGES and tie["tiebreaker"] == THIRD
          and tie["max_cost_usd"] == 0.25 and not tie["stop"], "wrong tie run")
    a, b = votes
    ties = {i for i in truth if a[i] and b[i] and a[i] != b[i]}
    check(index(calls).keys() == ties, "third votes must cover exactly the valid disagreements")
    first = {i: a[i] if a[i] == b[i] else None for i in truth}
    after = first.copy()
    for call in calls:
        check(call["label"] in (POS, NEG, None), "bad third vote")
        after[call["image_id"]] = call["label"]
        if not call["label"]:
            call["error"] = "invalid_or_missing"
    tie_id = "tie-" + GRAPH
    for method, run_id, model, pred, ledger in (
            ("consensus", GRAPH, "two_judges", first, full),
            ("tie_break", tie_id, THIRD, after, full + calls)):
        metrics = score(truth, pred, ledger, fallback_negative=True)
        saved = tie["before" if method == "consensus" else "after"]
        check(metrics["right"] == saved["right"], "graph policy replay mismatch")
        rows.append(dict(run_id=run_id, area=GEN, method=method, model=model,
                         threshold=None, validation=None, benchmark=metrics))
    # Include invalid replies in elapsed times. Compare only full-policy calls,
    # since these produced the disagreements on which the third votes were cast.
    latency = {}
    for model, records in [(j, [r for r in full if r["judge"] == j]) for j in JUDGES] + [(THIRD, calls)]:
        times = [r.get("latency_ms") for r in records]
        if times and all(isinstance(t, (int, float)) and math.isfinite(t) and t >= 0 for t in times):
            latency[model] = median(times)
    runs.append(run(tie_id, GEN, "tie_break", calls, tie["known_cost_usd"],
                    median_call_ms=latency,
                    source=GRAPH, judges=JUDGES, tiebreaker=THIRD, max_cost_usd=0.25,
                    ties=len(ties), invalid_primary=sum(not a[i] or not b[i] for i in truth),
                    unresolved_ties=sum(after[i] is None for i in ties),
                    gained=sum(after[i] == truth[i] == POS for i in ties),
                    lost=sum(after[i] == POS and truth[i] == NEG for i in ties)))


def build(data):
    runs, rows, splits = [], [], {}
    for area in (GEN, DIGITS):
        truth = {}
        split = direct(data, area, truth, runs, rows)
        splits[area] = dict(fingerprint=split, validation_n=SIZES["validation"],
                            benchmark_n=SIZES["benchmark"],
                            rates="positive" if area == GEN else "macro_10_digits")
        tree_rows(data, area, split, truth, runs, rows)
        if area == GEN:
            graph_rows(data, split, truth["benchmark"], runs, rows)
    return dict(schema="rush.decisions-audit/1", revision=REVISION,
                total_cost_usd=round(math.fsum(r["cost_usd"] for r in runs), 12),
                total_calls=sum(r["calls"] for r in runs), splits=splits, runs=runs, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "web" / "decisions-audit.json")
    args = parser.parse_args()
    report = build(args.data)
    args.out.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n",
                        encoding="utf-8")
    print(f"{len(report['runs'])} runs, {len(report['rows'])} comparisons, "
          f"{report['total_calls']} calls, ${report['total_cost_usd']}")


if __name__ == "__main__":
    main()
