"""Rebuild the two GenAI training schedules from local records, without API calls.

Only publish reviewed summaries and aggregate counts. The three named runs
are the Haiku format check and the two December 21 development schedules.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp
from pipeline.experiment.split_plan import development_batches
from pipeline.io_paths import is_valid_run_id
from pipeline.manifest import load_records
from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.web import study
from scripts.build_apo_comparison import check, history, lines, read
from scripts.summarize_image_batching import MODELS, counts

CHECK = "20261221T195818-9825bd13"
RUNS = {20: "exp-20261221T195943-21fe75", 40: "exp-20261221T200010-ee6164"}
# Hand-reviewed paraphrases. Never emit a raw proposal or a training example.
RULES = {
    (20, 1): "Check whether parts connect plausibly even when the lighting looks photographic. Look for fused or abruptly ending edges at the joint.",
    (20, 2): "Add a rule for physical continuity. Trace nearby grid lines and both sides of a joint. Separate impossible breaks from normal perspective or obstruction.",
    (20, 3): "Separate style from structure in illustrations and game renders. Check whether repeated parts have plausible origins and architectural details follow their supporting surfaces.",
    (20, 4): "Compare repeated details with the structure and motion of the whole object. Check that the pattern makes physical sense even when the surface looks photographic.",
    (40, 1): "Trace in-focus joints and contact points. Look for a structural break supported by unnatural texture before overriding a photographic appearance.",
    (40, 2): "Compare textures at the same focus. Repeated stamped marks or strands merging into other surfaces can indicate generation. Check for lens blur and retouching first.",
}
TAKEAWAY = ("No edits kept in six attempts. Two drafts from groups of 20 reached validation. "
            "Both fell short after rechecks. Neither draft from groups of 40 passed training.")


def check_plan(state, plan, size):
    expected = study.settings("Generative_AI", size)
    check(state["area"] == "Generative_AI" and state["experiment_id"] == RUNS[size]
          and not state["dry_run"] and state["status"] == "completed"
          and not state["holdout"] and not state["benchmark"] and state["splits"]["holdout_locked"]
          and state["split_plan"]["fingerprint"] == study.FINGERPRINT == plan["fingerprint"]
          and state["split_plan"]["development_only"] and plan["development_only"]
          and plan["leak_checks"]["sha256_disjoint"], "unexpected study or benchmark use")
    check(state["base_version"] == "v0.1" and state["batch_size"] == 10
          and not state["batch_size_for"] and state["judge_models"] == list(MODELS)
          and state["draft_attempts"] == 1 and state["drafter_feedback"] == "on"
          and state["draft_screen"] == "on" and state["stack_size"] == 1
          and state["gate_basis"] == "all" and state["gate_reask"] == 2
          and state["gate_flip_alpha"] == .1 and state["anthropic_prompt_cache"] == "on"
          and all(state[k] == expected[k] for k in (
              "batch_n", "seed", "k_max", "test_n", "test_mode", "concurrency",
              "drafter_context", "drafter_model", "max_changes", "max_anchors", "max_aligned_anchors",
              "strategy", "label_cache", "gate_objective", "gate_mode", "gate_fpr_tol", "gate_recall_tol",
          )), "study controls differ")
    fit, gate, benchmark = (set(plan[key + "_ids"]) for key in ("fit", "gate", "validation"))
    batches = development_batches(plan, batch_n=size, steps=80 // size, seed=42)
    check(len(fit) == 80 and len(gate) == 200 and not (gate & fit or benchmark & (gate | fit))
          and set(state["splits"]["test_ids"]) == gate
          and [c["train_ids"] for c in state["cycles"][1:]] == batches,
          "training order or role mismatch")


def read_pass(data, rid, ids, hashes, models=MODELS):
    """Read one worker run, preserving missing votes and checking all inputs."""
    check(is_valid_run_id(rid), "bad run ID")
    p = data / "runs" / rid
    m = read(p / "run_manifest.json")
    check(m["run_id"] == rid and not m["dry_run"] and m["status"] == "completed"
          and m["split"] == "dev_golden" and m["area"] == "Generative_AI"
          and m["batch_size"] == 10 and m["batch_order"] == "mixed"
          and {r["model_id"] for r in m["models"]} == set(models)
          and len(m["sample_ids"]) == len(ids) and set(m["sample_ids"]) == ids,
          "wrong sample or request settings")
    votes = exp.load_votes(p)
    errors = lines(p / "errors.jsonl") if (p / "errors.jsonl").exists() else []
    check(Counter((r["model_id"], r["image_id"]) for r in votes + errors)
          == Counter((model, i) for model in models for i in ids), "duplicate or missing audit row")
    for v in votes:
        sha = v["prepared_image_sha256"]
        check(v["label"] in GENAI_BINARY.classes and sha and hashes.setdefault(v["image_id"], sha) == sha,
              "invalid label or changed image")
    pricing = m["cost"]["per_model"]
    bill = sum(row["cost_usd"] for row in lines(p / "costs.jsonl"))
    check(math.isclose(bill, m["cost"]["total_cost_usd"], abs_tol=.000001), "cost mismatch")
    return votes, dict(run_id=rid, images=len(ids), cost_usd=round(bill, 9), errors=len(errors),
                       requests={model: pricing[model]["request_size_histogram"] for model in models})


def scores(votes, truth):
    """Match the gate. Use every scheduled positive/negative as the denominator."""
    panel = exp.system_decisions(votes, truth, task=GENAI_BINARY)
    return [dict(model="panel", **counts(truth, panel))] + [
        dict(model=model, **counts(truth, {v["image_id"]: v["label"] for v in votes
                                           if v["model_id"] == model})) for model in MODELS
    ]


def between_starts(data, runs, truth):
    """An unchanged-policy comparison, with the same images grouped together."""
    def load(rid):
        p = data / "runs" / rid
        groups = {(v["model_id"], v["image_id"]): v["batch_index"] for v in lines(p / "costs.jsonl")}
        return groups, exp.system_decisions(exp.load_votes(p), truth, task=GENAI_BINARY)

    first, second = (r["passes"][0]["run_id"] for r in runs)
    grouping, a = load(first)
    other, b = load(second)
    check(grouping == other and a.keys() == b.keys() == truth.keys(), "baseline groups or coverage differ")
    changed = {i for i in truth if a[i] != b[i]}
    return dict(n=len(truth), changed=len(changed), fixed=sum(b[i] == truth[i] for i in changed),
                newly_wrong=sum(a[i] == truth[i] for i in changed))


def schedule(data, plan, size, truth, hashes):
    folder = data / "experiments" / RUNS[size]
    state = read(folder / "experiment.json")
    check_plan(state, plan, size)
    fit, gate = set(plan["fit_ids"]), set(plan["gate_ids"])
    validation = {i: truth[i] for i in gate}
    steps, audit = [], []

    def collect(rid, ids, k, role):
        votes, row = read_pass(data, rid, ids, hashes)
        audit.append(dict(iteration=k, role=role, **row))
        return votes

    current = collect(state["cycles"][0]["test_run_id"], gate, 0, "starting policy")
    start = scores(current, validation)
    summaries = history(folder, state, fit)
    for c, summary in zip(state["cycles"][1:], summaries, strict=True):
        k = c["k"]
        train = set(c["train_ids"])
        check(c["drafter"]["n_calls"] == 1 and summary["images"] == summary["misaligned"] + summary["aligned"]
              and summary["aligned_correct"] == summary["aligned"]
              and c["drafter_evidence"]["mode"] == "text_and_images", "missing drafter evidence")
        check(len(c["draft_screen"]["screens"]) == 1, "unexpected draft count")
        screen = c["draft_screen"]["screens"][0]
        before = collect(c["train_run_id"], train, k, "training")
        after = collect(screen["run_id"], train, k, "training with edit")
        batch = {i: truth[i] for i in train}
        review = exp.gate_comparison(before, after, batch, task=GENAI_BINARY, basis="all")
        good, bad = screen["flips_good"], screen["flips_bad"]
        check((good, bad) == (review["flips"]["good"], review["flips"]["bad"])
              and screen["pass"] == bool(summary["gate"]), "training comparison mismatch")
        stage = dict(fixed=good, newly_wrong=bad, passed=screen["pass"],
                     before=scores(before, batch), after=scores(after, batch))
        if screen["pass"]:
            reason = "The edit improved the training batch. "
        elif not good and not bad:
            reason = "The edit changed no majority decisions in training, so it stopped before validation."
        else:
            reason = "The edit introduced more training errors than it fixed, so it stopped before validation."
        step = dict(iteration=k, kept=summary["outcome"] == "kept", reason=reason,
                    rules=[RULES[size, k]], cost_usd=c["cost_usd"],
                    anchors=dict(errors=summary["misaligned"], correct=summary["aligned"]),
                    feedback_steps=c["drafter_feedback"]["edit_history_rows"],
                    training=stage, rows=[])
        if summary["gate"]:
            g = summary["gate"]
            check(not c["gate"].get("system_exclude") and g["accepted"] == step["kept"],
                  "changed panel or gate")
            candidate = collect(c["candidate_run_id"], gate, k, "validation with edit")
            recheck = c.get("gate_reask") or {}
            changed = set(recheck.get("ids", []))
            initial = exp.gate_comparison(current, candidate, validation, task=GENAI_BINARY, basis="all")
            check(changed == set(exp.flipped_ids(initial)), "changed images differ")
            sides = []
            for side, original in (("current", current), ("candidate", candidate)):
                again = [collect(r["run_id"], changed, k, side + " recheck")
                         for r in recheck.get("runs", []) if r["side"] == side]
                check(len(again) == (2 if changed else 0), "missing recheck")
                sides.append(scores(exp.majority_over_readings(original, again, changed), validation))
            for name, rows in zip(("before", "after"), sides, strict=True):
                check(rows[0]["caught"] / 100 == g[name + "_recall"]
                      and rows[0]["false_alarms"] / 100 == g[name + "_fpr"], "gate comparison mismatch")
            step.update(baseline=sides[0], rows=sides[1], rechecked=len(changed),
                        initial_baseline=scores(current, validation), first_reading=scores(candidate, validation),
                        initial_fixed=g["first_gained"], initial_wrong=g["first_lost"], fixed=g["gained"],
                        newly_wrong=g["lost"], sign_p=g["p"])
            if g["p"] is not None and g["p"] > state["gate_flip_alpha"] and g["gained"] > g["lost"]:
                step["reason"] += (f'On validation, the gain was too small to pass the paired sign test '
                                   f'(p = {g["p"]} against a limit of {state["gate_flip_alpha"]}).')
            else:
                step["reason"] += "On validation, " + g["reason"][0].lower() + g["reason"][1:]
            if step["kept"]:
                current = candidate
        steps.append(step)
    cost = state["cost_usd_total"]
    agents = sum(r["cost_usd"] for r in lines(folder / "costs.jsonl"))
    check(math.isclose(sum(p["cost_usd"] for p in audit) + agents, cost, abs_tol=.00005),
          "reported total differs from ledger")
    return dict(experiment_id=RUNS[size], run_number=state["run_number"], train_batch=size, cost_usd=cost,
                start=start, final=scores(current, validation), steps=steps, passes=audit,
                drafter_cost_usd=round(agents, 9), final_version=state["current_version"])


def build(data=ROOT / "data"):
    records = load_records(study.GENAI_PORTABLE_MANIFEST)
    plan = study.load_split_plan(study.PLAN, records)
    hashes = {}
    gate = set(plan["gate_ids"])
    truth = {r.sample_id: r.sme_label for r in records if r.sample_id in gate | set(plan["fit_ids"])}
    check(Counter(truth[i] for i in gate) == {"gen_ai": 100, "not_gen_ai": 100}, "validation mix differs")
    votes, probe = read_pass(data, CHECK, gate, hashes, models=[study.HAIKU])
    check(probe["requests"][study.HAIKU] == {"10": 20}, "wrong reliability check groups")
    runs = [schedule(data, plan, n, truth, hashes) for n in RUNS]
    check(len(hashes) == len(set(hashes.values())) == 280, "image count or duplicates")
    return dict(schema="rush.kg-schedules/1", area="Generative_AI", takeaway=TAKEAWAY,
                plan=study.FINGERPRINT, haiku=dict(n=200, unanswered=200 - len(votes), **probe),
                between_starts=between_starts(data, runs, {i: truth[i] for i in gate}), runs=runs)


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, allow_nan=False))
