"""Replay the chat judges' plain, initial and retained graph prompts offline.

Read only the named working runs. Export aggregate allowlisted fields, never
messages, images, sample IDs, individual labels or provider error strings.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
GEN, DIGITS = "Generative_AI", "MNIST_Digits"
JUDGES = ("openai/gpt-6-luna-low", "google/gemini-3.1-flash-lite")
EXPERIMENTS = ("exp-20261220T053027-ae3254", "exp-20261220T203715-1b5796",
               "exp-20261220T210144-9cc0f1")
PLAIN = {GEN: "20261221T042653-41a64db9", DIGITS: "20261221T042849-2a14a703"}
# Only the reference labels are read from these archived working-split logs.
TRUTH = {GEN: "zs-20261221T040705-f5a1b6", DIGITS: "zs-20261221T040725-519bbf"}
TREE = "texp-20261221T150502-954cfa"
TREE_FEEDBACK = "texp-20261221T152028-e25a84"
TREE_MODELS = ("decisions/gpt-6-luna", "decisions/gemini-decision-2")
FRESH = "exp-20261221T151534-722bba"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    check(value is None or type(value) in (int, float), "invalid numeric field")
    return value


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def measures(pred, truth):
    """Every benchmark item counts, unanswered ones are wrong."""
    n = len(truth)
    check(pred.keys() == truth.keys() and n, "mismatched sample")
    right = sum(pred[i] == t for i, t in truth.items())
    answered = sum(v is not None for v in pred.values())
    classes = ["gen_ai"] if "gen_ai" in truth.values() else sorted(set(truth.values()))
    binary = classes == ["gen_ai"]
    totals = []
    for cls in classes:
        tp = sum(pred[i] == cls == t for i, t in truth.items())
        fp = sum(pred[i] == cls != t for i, t in truth.items())
        pos = sum(t == cls for t in truth.values())
        totals.append((tp, fp, tp / pos, fp / (n - pos)))
    return dict(n=n, answered=answered, unanswered=n-answered, coverage=answered/n,
                right=right, accuracy=right/n, valid_accuracy=right/answered if answered else None,
                tp=sum(r[0] for r in totals), fp=sum(r[1] for r in totals),
                tn=right-totals[0][0] if binary else None,
                fn=sum(pred[i] != t == "gen_ai" for i, t in truth.items()) if binary else None,
                recall=round(sum(r[2] for r in totals)/len(classes), 10),
                fpr=round(sum(r[3] for r in totals)/len(classes), 10))


def paired(old, new, truth):
    check(old.keys() == new.keys() == truth.keys(), "mismatched comparison")
    gained = sum(old[i] != t == new[i] for i, t in truth.items())
    lost = sum(old[i] == t != new[i] for i, t in truth.items())
    common = [i for i in truth if old[i] is not None and new[i] is not None]
    return dict(n=len(truth), gained=gained, lost=lost, delta=gained-lost,
                changed=sum(old[i] != new[i] for i in truth), both_answered=len(common),
                common_gained=sum(old[i] != truth[i] == new[i] for i in common),
                common_lost=sum(old[i] == truth[i] != new[i] for i in common))


def labels(data, run_id, area, policy, truth, hashes):
    check(re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{8}", run_id), "invalid label run")
    folder = data / "runs" / run_id
    m = read(folder / "run_manifest.json")
    check(m["area"] == area and m["policy_version"] == policy and m["run_id"] == run_id
          and not m["dry_run"] and m["status"] == "completed", "unexpected label run")
    check(len(m["sample_ids"]) == len(truth) and set(m["sample_ids"]) == truth.keys(),
          "benchmark IDs differ")
    out = {j: {} for j in JUDGES}
    errors = folder / "errors.jsonl"
    failed = {(r["model_id"], r["image_id"]) for r in lines(errors)} if errors.exists() else set()
    # A recheck may contain only positives. Both possible answers still count.
    valid_classes = {"gen_ai", "not_gen_ai"} if area == GEN else set("0123456789")
    for r in lines(folder / "label_votes.jsonl"):
        j, i = r["model_id"], r["image_id"]
        check(all(r[key] == m[key] for key in ("run_id", "prompt_version", "policy_graph_version")),
              "vote provenance differs from manifest")
        check(j in out and i in truth and i not in out[j], "unexpected or duplicate vote")
        sha = r["prepared_image_sha256"]
        check(re.fullmatch("[a-f0-9]{64}", sha) and hashes.setdefault(i, sha) == sha,
              "image content differs")
        out[j][i] = r["label"] if r["label"] in valid_classes else None
    for j in JUDGES:
        for i in truth.keys() - out[j].keys():
            check((j, i) in failed, "missing vote without a recorded error")
            out[j][i] = None
    batches = {j: number((m.get("batch_size_overrides") or {}).get(j, m["batch_size"]))
               for j in JUDGES}
    check(m.get("batch_order") in (None, "mixed"), "unexpected batch ordering")
    return out, batches, m.get("batch_order") or "legacy"


def image_count(messages, anchors, evidence=None):
    """Distinguish stored JPEG bytes from newer redaction markers."""
    images = []
    markers = 0
    for m in messages:
        if m["role"] != "user" or not isinstance(m["content"], list):
            continue
        parts = m["content"]
        for n, part in enumerate(parts):
            if part.get("type") != "image_url":
                continue
            images.append(parts[n-1]["text"])
            url = part["image_url"]["url"]
            if url == "<image-bytes-omitted>":
                markers += 1
                continue
            header, encoded = url.split(",", 1)
            raw = base64.b64decode(encoded, validate=True)
            check(header == "data:image/jpeg;base64" and raw.startswith(b"\xff\xd8")
                  and raw.endswith(b"\xff\xd9"), "bad JPEG attachment")
    if images:
        check(images == [f"anchor {a['image_id']} — SME truth: {a['sme_truth']}" for a in anchors],
              "attachment order or label differs")
    if markers:
        check(markers == len(images) and evidence, "unconfirmed image markers")
    if evidence:
        check(evidence["misaligned_images"] + evidence["aligned_images"] == len(images),
              "recorded image count differs from transcript")
    return len(images), "redacted" if markers else "archived" if images else "none"


def gate_result(c):
    gate = c.get("gate")
    if not gate:
        return None
    comparison = gate.get("comparison") or {}
    reask = c.get("gate_reask") or {}
    flips = (comparison.get("flips") or reask.get("after_reask") or gate.get("flips") or {})
    first = reask.get("first_reading") or flips
    accepted = gate["decision"] == "accept"
    b, a = gate.get("recall_before"), gate.get("recall_after")
    fb, fa = gate.get("fpr_before"), gate.get("fpr_after")
    decided_by = gate.get("decided_by")
    check(decided_by in ("metric_rule", "gate_agent", "gate_agent_veto", "override_guard"),
          "unknown gate decision source")
    metric_passed = gate.get("metric_pass")
    check(type(metric_passed) is bool, "missing gate metric verdict")
    reviewer = gate.get("gate_model")
    check(reviewer in (None, "openai/gpt-5.5"), "unexpected reviewer")
    verdict = None
    if reviewer and gate.get("raw_response") and not gate.get("error"):
        try:
            response = json.loads(gate["raw_response"])
        except json.JSONDecodeError:
            response = {}
        if isinstance(response, dict) and response.get("decision") in ("accept", "skip"):
            verdict = response["decision"]
    if accepted:
        reason = "The gate accepted the edit."
    elif decided_by == "gate_agent_veto":
        reason = "The reviewer declined the edit after the metric check passed."
    elif None not in (a, b, fa, fb) and a <= b and fa >= fb:
        reason = "Neither recall nor the false positive rate improved."
    elif flips.get("sign_p") is not None and flips["sign_p"] > (gate.get("flip_alpha") or 1):
        reason = "The paired changes did not pass the chance check."
    elif fa is not None and fb is not None and fa > fb:
        reason = "The false positive rate rose."
    else:
        reason = "The gate rejected the edit."
    return dict(accepted=accepted, reason=reason, before_recall=number(b), after_recall=number(a),
                before_fpr=number(fb), after_fpr=number(fa), gained=number(flips.get("good")),
                lost=number(flips.get("bad")), p=number(flips.get("sign_p")),
                first_gained=number(first.get("good")), first_lost=number(first.get("bad")),
                rechecks=number(reask.get("repeats", 0)), decided_by=decided_by,
                metric_passed=metric_passed, reviewer_model=reviewer, reviewer_decision=verdict)


def history(folder, state, fit):
    cycles = state["cycles"][1:]
    stacks = {i: (c["k"], c["stack_gate"]["cycles"]) for c in cycles
              if c.get("stack_gate") for i in c["stack_gate"]["cycles"]}
    result = []
    for c in cycles:
        k = number(c["k"])
        errors, aligned = c.get("anchors", []), c.get("aligned_anchors", [])
        anchors = errors + aligned
        check({a["image_id"] for a in anchors} <= set(c["train_ids"]) <= fit,
              "example outside training set")
        path = folder / "agents" / f"k{k}-drafter.json"
        messages = read(path)["messages"] if path.exists() else []
        images, source = image_count(messages, anchors, c.get("drafter_evidence"))
        check(not anchors or state["drafter_context"] != "text_and_images" or images,
              "missing drafter attachments")

        def correct(row):
            return sum(v["label"] == row["sme_truth"] for v in row["votes"])

        gate = gate_result(c)
        at, members = stacks.get(k, (k if gate else None, [k] if gate else []))
        if c.get("stack_gate"):
            at, members = k, c["stack_gate"]["cycles"]
        check(all(type(i) is int and 0 < i <= at for i in members), "bad stack")
        outcome = c.get("stack_outcome") or c["status"]
        passed = (c.get("draft_screen") or {}).get("passed")
        check(passed is None or type(passed) is bool, "invalid screen result")
        screen = ((c.get("draft_screen") or {}).get("screens") or [{}])[-1]
        status = ("kept" if outcome == "accepted" else "rejected" if outcome == "rejected"
                  else "screen_failed" if passed is False else "rejected" if gate else "skipped")
        good = [a for a in aligned if a["votes"] and correct(a) == len(a["votes"])]
        gen = state["area"] == GEN
        result.append(dict(k=k, training=len(c["train_ids"]), misaligned=len(errors),
                           aligned=len(aligned), images=images, image_source=source,
                           both_wrong=sum(len(a["votes"]) == 2 and not correct(a) for a in errors),
                           split_votes=sum(len(a["votes"]) == 2 and correct(a) == 1 for a in errors),
                           single_vote=sum(len(a["votes"]) == 1 for a in anchors),
                           aligned_correct=len(good),
                           aligned_gen_ai=sum(a["sme_truth"] == "gen_ai" for a in good) if gen else None,
                           aligned_not_gen_ai=sum(a["sme_truth"] == "not_gen_ai" for a in good) if gen else None,
                           drafter_calls=number((c.get("drafter") or {}).get("n_calls", 0)),
                           training_gained=number(screen.get("flips_good")),
                           training_lost=number(screen.get("flips_bad")),
                           screen_passed=passed, stack=members, gated_at=at,
                           outcome=status, gate=gate))
    return result


def verify_plan(plan, state):
    """Recompute the hashes the experiment recorded for each role's sorted IDs."""
    summary = state["split_plan"]
    check(plan["fingerprint"] == summary["fingerprint"]
          and re.fullmatch("[a-f0-9]{64}", plan["fingerprint"])
          and plan["area"] == state["area"] and plan["seed"] == 42
          and plan["leak_checks"]["sha256_disjoint"] is True, "unexpected split")
    roles = []
    for key, n in (("fit", 100), ("gate", summary["gate_n"]), ("validation", 200)):
        ids = plan[key + "_ids"]
        digest = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
        check(digest == summary[key + "_ids_sha256"] and len(ids) == len(set(ids)) == n,
              "split IDs disagree with recorded roles")
        roles.append(set(ids))
    fit, gate, bench = roles
    check(gate == set(state["splits"]["test_ids"]) and not (fit & gate or (fit | gate) & bench),
          "wrong gate or overlapping samples")
    return fit, bench


def compare(legacy, data, exp_id):
    check(re.fullmatch(r"exp-\d{8}T\d{6}-[0-9a-f]{6}", exp_id), "unexpected experiment ID")
    folder = data / "experiments" / exp_id
    state = read(folder / "experiment.json")
    area = state["area"]
    check(state["experiment_id"] == exp_id and area in PLAIN and not state["dry_run"]
          and state["status"] == "completed", "experiment must be finished")
    gate_n = state["split_plan"]["gate_n"]
    check(gate_n in (100, 200), "unexpected gate size")
    plan = read(legacy / "split-plans" / f"{area}.seed42.fit100.gate{gate_n}.val200.json")
    fit, bench = verify_plan(plan, state)
    refs = [r for r in lines(legacy / "zero-shot" / TRUTH[area] / "calls.jsonl")
            if r["set"] == "benchmark"]
    truth = {r["image_id"]: r["truth"] for r in refs}
    classes = {"gen_ai", "not_gen_ai"} if area == GEN else set("0123456789")
    check(truth.keys() == bench and len(refs) == 200 and set(truth.values()) == classes
          and len(set(Counter(truth.values()).values())) == 1, "wrong reference set")
    hashes = {}
    plain, pb, po = labels(legacy, PLAIN[area], area, "zero-shot", truth, hashes)
    b, a = state["benchmark"]["start"], state["benchmark"]["final"]
    check(b["version"] == "v0.1" and a["version"] == state["current_version"]
          and (b["run_id"] != a["run_id"] or b["version"] == a["version"])
          and re.fullmatch(r"v\d+\.\d+", a["version"]), "wrong policy version")
    before, bb, bo = labels(data, b["run_id"], area, b["version"], truth, hashes)
    same = a["run_id"] == b["run_id"]
    after, ab, ao = ((before, bb, bo) if same else
                     labels(data, a["run_id"], area, a["version"], truth, hashes))
    check(bo == ao and po == "mixed", "unexpected batch order change")
    check(len(set(hashes.values())) == len(bench), "missing or duplicate prepared images")
    check(state["gate_mode"] in ("metric_only", "agent")
          and state["gate_objective"] == "recall_fpr"
          and state["drafter_context"] in ("text_only", "text_and_images")
          and state["drafter_model"] == "openai/gpt-6.3-astra-medium", "unexpected configuration")
    judges = []
    for j in JUDGES:
        judges.append(dict(model=j, plain=measures(plain[j], truth),
                           plain_batch=pb[j], before_batch=bb[j], after_batch=ab[j],
                           before=measures(before[j], truth), after=measures(after[j], truth),
                           after_vs_before=paired(before[j], after[j], truth),
                           after_vs_plain=paired(plain[j], after[j], truth),
                           before_vs_plain=paired(plain[j], before[j], truth)))
    cycles = history(folder, state, fit)
    return dict(area=area, experiment_id=exp_id, run_number=number(state["run_number"]),
                cost_usd=number(state["cost_usd_total"]), revision="04aa5d7" if exp_id == FRESH else None,
                matched_ids=len(bench), matched_hashes=len(hashes), splits_disjoint=True,
                base_version=b["version"], final_version=a["version"], same_read=same,
                plain_run_id=PLAIN[area], before_run_id=b["run_id"], after_run_id=a["run_id"],
                accepted_cycles=[c["k"] for c in cycles if c["outcome"] == "kept"],
                gate_n=gate_n, training_n=len(fit), benchmark_n=len(bench),
                split_fingerprint=plan["fingerprint"], gate_mode=state["gate_mode"],
                gate_objective=state["gate_objective"], drafter_model=state["drafter_model"],
                drafter_context=state["drafter_context"], gate_alpha=number(state.get("gate_flip_alpha")),
                historical_gate=exp_id == EXPERIMENTS[0],
                batch_order=bo, plain_batch_order=po,
                cycles=cycles, judges=judges)


def tree_scores(stage):
    rows = []
    for model in TREE_MODELS:
        m = stage["metrics"][model]
        check(m["n"] == 200 and m["n_abstained"] == 0, "unexpected tree benchmark")
        right = round(200 * number(m["accuracy"]))
        check(right / 200 == m["accuracy"], "invalid tree accuracy")
        rows.append(dict(model=model, n=200, right=right, accuracy=m["accuracy"]))
    return rows


def tree_memo(data, tree_id=TREE):
    state = read(data / "tree-experiments" / tree_id / "experiment.json")
    check(tree_id in (TREE, TREE_FEEDBACK) and state["experiment_id"] == tree_id
          and state["status"] == "completed" and state["area"] == GEN
          and not state["dry_run"], "unexpected tree")
    changed = state["base_tree"]["fingerprint"] != state["current_tree"]["fingerprint"]
    check(changed == bool(state["n_accepted"]), "inconsistent retained tree")
    rules = {"chance guard": "chance", "a child would": "small_child",
             "gain ": "low_gain", "both children": "same_label"}
    cycles = []
    accepted = []
    for c in state["cycles"][1:]:
        reasons = Counter()
        for split in c["splits"]:
            status = split["status"]
            check(status in ("accepted", "skipped", "no_valid_split"), "unknown tree attempt")
            for row in split["candidates"]:
                if row["valid"]:
                    chosen = row["question_id"] == split["chosen"]["question_id"]
                    cause = ("not_chosen" if not chosen else
                             "kept" if status == "accepted" else "gate_skipped")
                else:
                    cause = next((v for k, v in rules.items()
                                  if row["reject_reason"].startswith(k)), None)
                check(cause, "unrecognized rejection")
                reasons[cause] += 1
        check(reasons["kept"] == c["n_accepted"], "accepted split count differs")
        if c["n_accepted"]:
            accepted.append(number(c["k"]))
        status = ("accepted" if reasons["kept"] else
                  "skipped" if reasons["gate_skipped"] else "no_valid_split")
        cycles.append(dict(k=number(c["k"]), status=status, reasons=dict(reasons),
                           candidates=sum(reasons.values())))
    quality = state["drafter_quality"]
    check(sum(c["candidates"] for c in cycles) == quality["n_candidates"]
          and sum(c["reasons"].get("kept", 0) for c in cycles) == state["n_accepted"],
          "inconsistent candidate counts")
    hit_rate = {k: number(quality[k]) for k in ("hit_rate", "n_candidates", "n_hits")}
    hit_rate.update({k: number(quality["rule"][k])
                     for k in ("min_abs_separation", "min_router_agreement")})
    return dict(experiment_id=tree_id, area=GEN, accepted_cycles=accepted, cycles=cycles,
                revision="a53773f" if tree_id == TREE else "831af0c",
                cost_usd=number(state["cost_usd_total"]), drafter_quality=hit_rate,
                before=tree_scores(state["benchmark"]["start"]),
                after=tree_scores(state["benchmark"]["final"]))


def judge_changes(before, after, truth):
    """Keep unlike changes visible even when the combined decision is unchanged."""
    return [dict(model=j, before=measures(before[j], truth), after=measures(after[j], truth),
                 changes=paired(before[j], after[j], truth)) for j in JUDGES]


def validation_readers(data, state, plan, cycles):
    """Reproduce the two-reader development comparisons, including selective rechecks."""
    gate = set(plan["gate_ids"])
    classes = {"ai_generated": "gen_ai", "not_ai_generated": "not_gen_ai"}
    truth = {r["sample_id"]: classes[r["label"]] for r in lines(
        data / "images/genai-classification/manifests/combined_labels.portable.jsonl")
        if r["sample_id"] in gate}
    check(Counter(truth.values()) == {"gen_ai": 50, "not_gen_ai": 50}, "wrong gate mix")
    hashes = {}

    def read_labels(run_id, ids):
        return labels(data, run_id, GEN, "v0.1", {i: truth[i] for i in ids}, hashes)[0]

    for cycle, row in zip(state["cycles"][1:], cycles):
        if not row["gate"]:
            continue
        check(not cycle["gate"].get("system_exclude"), "different development panel")
        repeat = cycle["gate_reask"]
        sides = []
        for side, run_id in (("current", state["cycles"][0]["test_run_id"]),
                             ("candidate", cycle["candidate_run_id"])):
            result = read_labels(run_id, gate)
            again = [read_labels(r["run_id"], repeat["ids"]) for r in repeat["runs"]
                     if r["side"] == side]
            check(len(again) == 2, "expected two additional readings")
            for model in JUDGES:
                for i in repeat["ids"]:
                    a, b = (votes[model][i] for votes in again)
                    if a is not None and a == b:
                        result[model][i] = a
            panel = {i: "gen_ai" if all(result[j][i] == "gen_ai" for j in JUDGES)
                     else "not_gen_ai" for i in gate}
            summary = measures(panel, truth)
            prefix = "before" if side == "current" else "after"
            check(all(summary[k] == row["gate"][prefix + "_" + k] for k in ("recall", "fpr")),
                  "validation reconstruction disagrees with recorded decision")
            sides.append(result)
        row["gate"]["judges"] = judge_changes(*sides, truth)


def development(data, legacy, archives):
    """Run 8 stopped intentionally after the fifth verdict. No benchmark leg."""
    folder = data / "experiments" / FRESH
    state = read(folder / "experiment.json")
    check(state["experiment_id"] == FRESH and state["area"] == GEN and not state["dry_run"]
          and state["status"] == "stopped" and state["run_number"] == 8
          and state["base_version"] == state["current_version"] == "v0.1"
          and not any(k in (state.get("benchmark") or {}) for k in ("start", "final"))
          and not state.get("holdout"), "expected development-only result")
    plan = read(legacy / "split-plans" / f"{GEN}.seed42.fit100.gate100.val200.json")
    fit, bench = verify_plan(plan, state)
    cycles = history(folder, state, fit)
    validation_readers(data, state, plan, cycles)
    check(len(cycles) == 5 and all(c["outcome"] in ("rejected", "screen_failed") for c in cycles)
          and {i for c in state["cycles"][1:] for i in c["train_ids"]} == fit,
          "incomplete development run")
    check(state["gate_mode"] == "agent" and state["gate_objective"] == "recall_fpr"
          and state["batch_n"] == 20 and state["max_anchors"] == 10
          and state["max_aligned_anchors"] == 5, "unexpected growth settings")
    # Count prior role changes in the archived experiments available at this run.
    trained, validated = set(), set()
    for root in (legacy, data, *archives):
        for path in sorted(root.rglob("experiment.json")):
            prior = read(path)
            if (prior.get("area") != GEN or prior.get("dry_run")
                    or prior["started_at"] >= state["started_at"]):
                continue
            trained.update(i for c in prior["cycles"] for i in c.get("train_ids", []))
            validated.update(prior["splits"]["test_ids"])
    check(not bench & (trained | validated), "pilot images previously used during growth")
    check(len(set(plan["gate_ids"]) & trained) == 12 and len(fit & validated) == 2,
          "include the historical archive for the published role audit")
    return dict(area=GEN, experiment_id=FRESH, run_number=8, revision="04aa5d7",
                status="stopped_before_benchmark", cost_usd=number(state["cost_usd_total"]),
                gate_n=100, training_n=100, batch_n=20, draft_max_errors=10, draft_max_correct=5,
                base_version="v0.1", final_version="v0.1", gate_mode="agent",
                gate_objective="recall_fpr", gate_alpha=.1, accepted_cycles=[], cycles=cycles,
                split_fingerprint=plan["fingerprint"], overlap_fit=len(fit & validated),
                overlap_count=len(set(plan["gate_ids"]) & trained))


def build(data, extra_root=None, extra_id=None, archives=()):
    runs = [compare(data, data, eid) for eid in EXPERIMENTS]
    extra = (extra_root or ROOT) / "data"
    result = dict(schema="rush.apo-comparison/1", runs=runs)
    if extra_id:
        check(extra_id == FRESH, "unknown development run")
        result["development"] = [development(extra, data, archives)]
    for key, tree_id in (("tree", TREE), ("tree_with_feedback", TREE_FEEDBACK)):
        path = extra / "tree-experiments" / tree_id / "experiment.json"
        if path.is_file() and read(path)["status"] == "completed":
            state = read(path)
            plan = read(data / "split-plans" / f"{GEN}.seed42.fit100.gate100.val200.json")
            fit, _ = verify_plan(plan, state)
            check(all(set(c["train_ids"]) <= fit for c in state["cycles"][1:]),
                  "tree example outside training set")
            result[key] = tree_memo(extra, tree_id)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="Legacy data directory")
    parser.add_argument("--extra-root", type=Path, help="Checkout containing the new run")
    parser.add_argument("--extra-id")
    parser.add_argument("--history-data", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=ROOT / "web/apo-comparison.json")
    args = parser.parse_args()
    report = build(args.data, args.extra_root, args.extra_id, args.history_data)
    args.out.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n",
                        encoding="utf-8")
    for run in report["runs"]:
        print(run["area"], run["run_number"],
              [(r["plain"]["right"], r["before"]["right"], r["after"]["right"])
               for r in run["judges"]])


if __name__ == "__main__":
    main()
