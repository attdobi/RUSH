"""Rebuild the aggregate GenAI prompt and graph study without provider calls.

Run python -m scripts.build_brief_study <study-directory> [--controls-only].
Use the frozen development package and the locally cached o200k_base tokenizer.
Inputs, votes, reasons, image IDs and writer transcripts stay private.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from pipeline import experiment as exp
from pipeline.experiment.focused_training import load_schedule, screen_contrasts, shown_roles, writer_templates
from pipeline.io_paths import DEFAULT_POLICY_GRAPH_DIR as SEED, REPO_ROOT, is_valid_run_id
from pipeline.labeling.image_prep import prepare_image_for_labeling
from pipeline.manifest import load_policy_markdown, load_records
from pipeline.providers import kg_label
from pipeline.runner import _chunked, _mixed_order
from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.web import study
from scripts.build_apo_comparison import check, gate_result, image_count, lines, read
from scripts.build_kg_growth import diff, size
from scripts.build_kg_schedules import read_pass
from scripts.build_luna_audit import frozen_inputs
from scripts.luna_prompts import QUESTION, prompts as luna_prompts
from scripts.replay_kg_edits import changes, digest as graph_digest
from scripts.run_experiment import original_gate_groups
from scripts.summarize_image_batching import NEG, POS, counts, digest, majority, paired

DATA = REPO_ROOT / "data"
PANEL = (study.LUNA, study.GEMINI_35, study.HAIKU)
RUNS = {17: ("focused", "exp-20261222T024222-342ad7", kg_label.BRIEF),
        18: ("labels", "exp-20261222T024546-0cfe3f", kg_label.VERSION)}
CONTROLS = ["label", "old", "plain", "brief", "brief", "plain", "old", "label"]


def prompts(policy):
    return {
        "label": kg_label.prompt(policy),
        "plain": (kg_label.COMPACT, QUESTION.instructions),
        "brief": kg_label.brief_prompt(policy),
        "bare": (kg_label.brief_prompt("")[0], QUESTION.instructions),
        "attached": luna_prompts("compact_kg", policy),
    }


def public_prompts(pairs):
    result = {}
    for arm, (system, user) in pairs.items():
        prefix, marker, _ = user.partition("[POLICY DOCUMENT]")
        result[arm] = dict(system=system, user=prefix + marker)
    return result


def rates(truth, labels):
    scores = counts(truth, labels)
    p, n = Counter(truth.values())[POS], Counter(truth.values())[NEG]
    return dict(**scores, recall=scores["caught"] / p if p else None,
                fpr=scores["false_alarms"] / n if n else None)


def evidence(votes, brief):
    lengths = []
    shortened = 0
    for v in votes:
        cue = v.get("justification") or ""
        score = v.get("confidence")
        trimmed = v.get("justification_too_long", False)
        check(type(trimmed) is bool and not v.get("node_ids") and not v.get("policy_citations"),
              "Unexpected judge fields")
        if brief:
            check(type(score) in (int, float) and 0 <= score <= 1 and (cue or trimmed),
                  "Missing confidence or visual cue")
            if cue:
                length = len(kg_label.encoding().encode_ordinary(cue))
                check(0 < length <= kg_label.MAX_REASON_TOKENS, "Visual cue exceeds the token cap")
                lengths.append(length)
            shortened += trimmed
        else:
            check(not cue and score is None and not trimmed, "Evidence on a label-only vote")
    return dict(cues=len(lengths), shortened=shortened, max_tokens=max(lengths, default=0))


def verify_groups(bill, models, groups):
    """Match billed inputs by model and original group, including recheck peers."""
    check({r["model_id"] for r in bill} == set(models), "Missing or unexpected model")
    for model in models:
        found = defaultdict(list)
        for r in bill:
            if r["model_id"] == model:
                found[r["batch_index"]].append(r["image_id"])
        check([sorted(found[i]) for i in sorted(found)] == [sorted(g) for g in groups],
              "Request membership changed")


def collect(rid, ids, hashes, *, prompt, version, groups, models=PANEL):
    check(is_valid_run_id(rid), "Invalid run ID")
    folder = DATA / "runs" / rid
    m = read(folder / "run_manifest.json")
    check(m["prompt_version"] == prompt and m["policy_graph_version"] == version
          and not any(m.get(k) for k in ("compressed_policy_models", "batch_size_overrides", "label_cache"))
          and m["concurrency"] == 4 and ids <= hashes.keys(), "Unexpected policy or inputs")
    votes, info = read_pass(DATA, rid, ids, hashes, models=models)
    check(all(v["run_id"] == rid and v["prompt_version"] == prompt and not v.get("label_cache")
              for v in votes), "Wrong judge prompt or vote source")
    bill = lines(folder / "costs.jsonl")
    check(all(r["run_id"] == rid and math.isfinite(r["cost_usd"]) and r["cost_usd"] >= 0
              for r in bill), "Invalid cost ledger")
    verify_groups(bill, models, groups)
    expected = Counter(str(len(g)) for g in groups)
    check(all(info["requests"][m] == expected for m in models), "Request counts differ")
    for model in models:
        cost = math.fsum(r["cost_usd"] for r in bill if r["model_id"] == model)
        check(math.isclose(cost, m["cost"]["per_model"][model]["total_cost_usd"], abs_tol=1e-8),
              "Per-judge cost differs from the worker ledger")
    return votes, bill, dict(**info, **evidence(votes, prompt == kg_label.BRIEF))


def score_pass(truth, votes, bill, models, brief):
    """Only three-reader trials get a panel. Two matching votes are required."""
    selected = {m: [v for v in votes if v["model_id"] == m] for m in models}
    labels = {m: {v["image_id"]: v["label"] for v in vs} for m, vs in selected.items()}
    if len(models) == 3:
        labels = {"panel": majority(truth, labels), **labels}
    rows = []
    for model, predictions in labels.items():
        cost = math.fsum(r["cost_usd"] for r in bill if model == "panel" or r["model_id"] == model)
        rows.append(dict(model=model, **rates(truth, predictions), cost_usd=round(cost, 9),
                         **evidence(selected.get(model, votes), brief)))
    return rows, labels


def compare(truth, before, after, repeat, votes):
    rows = []
    lhs, rhs = votes[before, repeat], votes[after, repeat]
    check(lhs.keys() == rhs.keys(), "Changed comparison panel")
    for model in lhs:
        result = paired(truth, lhs[model], rhs[model])
        rows.append(dict(model=model, fixed=result["fixed"], lost=result["broken"],
                         common=result["both_answered"]))
    return dict(before=before, after=after, repeat=repeat, rows=rows)


def controls(home, truth, hashes, pins):
    groups = [list(truth)[i:i+10] for i in range(0, len(truth), 10)]
    pairs = prompts(load_policy_markdown(SEED))
    fingerprints = {arm: digest("\n".join(pair)) for arm, pair in pairs.items()}
    fingerprints["old"] = fingerprints["label"]
    plans = [("controls", CONTROLS), ("plainbrief", ["bare", "bare"]), ("attached", ["attached"] * 2)]
    contrasts = [("plain", "label"), ("bare", "brief"), ("plain", "attached")]
    passes, results = [], {}
    for folder, sequence in plans:
        root = home / folder
        design = read(root / "design.json")
        check(design["models"] == list(PANEL) and design["sequence"] == sequence
              and all(design[k] == v for k, v in pins.items())
              and all(design["prompts"][a] == fingerprints[a] for a in sequence), "Changed design")
        records = _mixed_order(load_records(root / "gate-only.jsonl"))
        check([r.sample_id for r in records] == list(truth)
              and all(r.split == "dev_golden" and r.sme_label == truth[r.sample_id] for r in records),
              "Wrong development examples")
        check(len(list(root.glob("pass-*.json"))) == len(sequence), "Incomplete control series")
        for i, arm in enumerate(sequence):
            meta = read(root / f"pass-{i}.json")
            repeat, rid = sequence[:i+1].count(arm), meta["run_id"]
            check(meta["arm"] == arm and meta["index"] == i and meta["repeat"] == repeat
                  and meta["size"] == 10 and math.isfinite(meta["seconds"]) and meta["seconds"] > 0,
                  "Unfinished pass or incorrect order")
            models = (study.GEMINI,) if arm == "old" else PANEL
            brief = arm in ("brief", "bare")
            votes, bill, info = collect(rid, set(truth), hashes, groups=groups, models=models,
                                        prompt=kg_label.BRIEF if brief else kg_label.VERSION,
                                        version="v0.1")
            rows, results[arm, repeat] = score_pass(truth, votes, bill, models, brief)
            passes.append(dict(**info, arm=arm, repeat=repeat, seconds=meta["seconds"], rows=rows))
    comparisons = [compare(truth, a, b, r, results) for a, b in contrasts for r in (1, 2)]
    return passes, comparisons, public_prompts(pairs)


# Reviewed paraphrases pinned to edited file contents. Never publish the
# original proposal text, image records, raw responses or a model-generated title.
RULES = {
    (17, 1, 1): ("04095eb5fec27de1", "Animal limbs",
                 "Trace the joints where fur crosses two limbs. Check whether overlap explains the join."),
    (17, 2, 1): ("9c9a3f6be0d98b5f", "Animal limbs",
                 "Check where fins or limbs join the body. Allow for rotation and partial submersion."),
    (18, 1, 1): ("00f64d4f607f3f28", "Scene geometry",
                 "Trace the handle into its joint. Check if reflections explain a gap in the outline."),
    (18, 1, 2): ("6bb1b2f092f70fd9", "Scene geometry",
                 "Compare cast shadows with the lit sides of objects. Allow for multiple light sources."),
    (18, 2, 1): ("7845d30f23313aee", "Animal limbs",
                 "Compare where paired limbs attach. Account for rotation and perspective."),
    (18, 2, 2): ("f00d2be2ab24fd4e", "Repeated details",
                 "Check whether repeated specks of spray vary in focus and size like nearby droplets."),
    (18, 3, 2): ("1655e533872de920", "Scene geometry",
                 "Look for local bends or breaks in a rigid grid. Check whether perspective explains them."),
    (18, 4, 2): ("180b05915ef3d776", "Digital art",
                 "Check where detailed patterns lose structure. Allow for deliberate simplification in shade."),
}


def scored(votes, truth):
    panel = exp.system_decisions(votes, truth, task=GENAI_BINARY)
    return [dict(model="panel", **rates(truth, panel))] + [
        dict(model=m, **rates(truth, {v["image_id"]: v["label"] for v in votes if v["model_id"] == m}))
        for m in PANEL]


def verify_packet(folder, cycle, train, votes, truth, brief, *, system):
    """Match the writer request to the attached training images and scored votes."""
    hard, correct = cycle["anchors"], cycle["aligned_anchors"]
    shown = hard + correct
    check(len(hard) <= 10 and len(correct) <= 5 and len({r["image_id"] for r in shown}) == len(shown)
          and all(r["image_id"] in train and r["sme_truth"] == truth[r["image_id"]] for r in shown),
          "Wrong writer training examples")
    messages = read(folder / "agents" / f"k{cycle['k']}-drafter.json")["messages"]
    check([m["content"] for m in messages if m["role"] == "system"] == [system],
          "Unexpected drafter prompt")
    evidence = cycle["drafter_evidence"]
    check(evidence["misaligned_images"] == len(hard) and evidence["aligned_images"] == len(correct)
          and image_count(messages, shown, evidence) == (len(shown), "redacted"), "Missing images")
    packet = json.loads(messages[1]["content"][1]["text"])
    items = packet["misaligned_samples"] + packet["aligned_samples"]
    roles = (shown_roles(cycle["focused_training"], cycle["anchor_ids"], cycle["aligned_anchor_ids"])
             if "focused_training" in cycle else {})
    check({i["image_id"]: i["training_role"] for i in items if i.get("training_role")} == roles,
          "Unexpected target or control role")
    check([i["image_id"] for i in items] == [r["image_id"] for r in shown], "Unexpected writer sample")
    source = {(v["image_id"], v["model_id"]): v for v in votes}
    fields = {"label", "confidence", "justification"} if brief else {"label"}
    for i, item in enumerate(items):
        key = item["image_id"]
        check(item["sme_truth"] == truth[key] and Counter(v["model"] for v in item["votes"]) == Counter(PANEL)
              and (i < len(hard)) == any(v["label"] != truth[key] for v in item["votes"]),
              "Unexpected training role")
        for v in item["votes"]:
            original = source[key, v["model"]]
            check(set(v) == fields | {"model"} and all(v[k] == original[k] for k in fields),
                  "Writer evidence differs from judge output")
    wrong = Counter(v["image_id"] for v in votes if v["label"] != truth[v["image_id"]])
    mistakes = sum(wrong[row["image_id"]] >= 2 for row in hard)
    anchors = dict(errors=len(hard), correct=len(correct), panel_errors=mistakes,
                   minority_errors=len(hard) - mistakes)
    return anchors, messages, packet


class Growth:
    """Recompute each screening and validation decision from the underlying votes."""
    train_batch = 16
    planned_steps = 5

    def __init__(self, home, number, truth, hashes):
        directory, self.run, self.prompt = RUNS[number]
        check((home / directory / "id").read_text().strip() == self.run, "Unknown experiment")
        self.number, self.version = number, SEED
        plan = study.load_split_plan(study.PLAN)
        self.training, key = load_schedule(home / "schedule.json", plan, steps=5, batch_n=16)
        self.initialize(plan, truth, hashes, contrastive_drafter=True, focused_training_sha256=key)

    def initialize(self, plan, truth, hashes, *, fingerprint=study.FINGERPRINT, records=None, **settings):
        self.folder = DATA / "experiments" / self.run
        self.state = s = read(self.folder / "experiment.json")
        self.validation = truth
        self.gate = set(truth)
        self.hashes = hashes.copy()
        expected = dict(experiment_id=self.run, run_number=self.number, area="Generative_AI",
                        base_version=self.version.name,
                        k_max=self.planned_steps, batch_n=self.train_batch, seed=42, test_n=200,
                        test_mode="fixed", batch_size=10,
                        strategy="majority_first", judge_models=list(PANEL), judge_prompt=self.prompt,
                        max_anchors=10, max_aligned_anchors=5, draft_attempts=2, draft_screen="on",
                        single_rule=True, max_changes=1, stack_size=1, drafter_images="all", drafter_feedback="on",
                        drafter_model="openai/gpt-6.3-astra-medium", drafter_context="text_and_images",
                        drafter_effort="medium", **settings,
                        gate_mode="metric_only", gate_objective="recall_fpr", gate_basis="all",
                        gate_rel_tol=0, gate_abs_tol=0, gate_recall_tol=.03, gate_fpr_tol=.03, gate_min_items=1,
                        gate_flip_alpha=.1, gate_reask=2, gate_reask_original_groups=True)
        check(all(s[k] == v for k, v in expected.items())
              and not any(s[k] for k in ("benchmark", "holdout", "dry_run", "corrupt_labels", "label_cache"))
              and s["split_plan"]["fingerprint"] == fingerprint == plan["fingerprint"]
              and s["split_plan"]["development_only"] and s["splits"]["holdout_locked"]
              and Counter(s["splits"]["test_ids"]) == Counter(self.gate) == Counter(plan["gate_ids"]),
              "Unexpected experiment settings or split")
        fit = set(plan["fit_ids"])
        self.records = records if records is not None else [
            r for r in load_records(study.GENAI_PORTABLE_MANIFEST) if r.sample_id in self.gate | fit]
        self.truth = {r.sample_id: r.sme_label for r in self.records}
        check(set(self.truth) == self.gate | fit and not fit & self.gate
              and len(fit) == self.train_batch * self.planned_steps and len(self.gate) == 200
              and all(self.truth[i] == truth[i] for i in self.gate), "Wrong development records")
        for r in self.records:
            if r.sample_id in fit:
                check(r.split == "dev_golden", "Training split changed")
                self.hashes[r.sample_id] = prepare_image_for_labeling(
                    r.absolute_path, digits_as_they_are=True).sha256
        check(len(set(self.hashes.values())) == len(self.records) == len(self.truth), "Repeated image")
        check(s["cycles"] and s["cycles"][0]["status"] == "baseline", "Missing baseline")
        self.passes = []
        self.initial = self.current = self.read(s["cycles"][0]["test_run_id"], 0, "Starting policy")

    def read(self, rid, k, role, *, train=None, changed=None, tag=None):
        if train is not None:
            items = [r.sample_id for r in _mixed_order([r for r in self.records if r.sample_id in train])]
            groups = _chunked(items, 10)
        else:
            groups = original_gate_groups(self.records, list(self.gate),
                                          list(self.gate if changed is None else changed))
        ids = {i for g in groups for i in g}
        votes, bill, row = collect(rid, ids, self.hashes, prompt=self.prompt,
                                   version=tag or self.version.name, groups=groups)
        if k == 0:
            self.start_bill = bill
        self.passes.append(dict(iteration=k, role=role, **row))
        return votes

    def training_pass(self, k, train, before, entry):
        attempt = entry["attempt"]
        after = self.read(entry["run_id"], k, f"Training with draft {attempt}", train=train,
                          tag=f"Generative_AI.{self.run}.k{k}.screen{attempt}")
        result = exp.screen_draft_rule(diff(before, after, {i: self.truth[i] for i in train}),
                                       rel_tol=0, abs_tol=0, min_items=1, recall_tol=.03, fpr_tol=.03)
        check(all(result[key] == entry[key] for key in ("flips_good", "flips_bad", "pass",
                                                        "recall_before", "recall_after", "fpr_before", "fpr_after")),
              "Training decision differs")
        return result, after

    def screen(self, cycle, train, before, entry):
        k, attempt = cycle["k"], entry["attempt"]
        path = self.folder / "candidates" / f"k{k}-screen{attempt}"
        _, old, new = changes(self.version, path)
        pin, node, rule = RULES[self.number, k, attempt]
        check(digest(new).startswith(pin), "Draft differs from reviewed rule")
        result, _ = self.training_pass(k, train, before, entry)
        contrasts = screen_contrasts(result, cycle)
        check(contrasts == entry["contrasts"], "Target outcomes differ")
        return dict(attempt=attempt, added=old is None, node=node, rule=rule,
                    contrasts=contrasts,
                    fixed=result["flips_good"], newly_wrong=result["flips_bad"], passed=result["pass"])

    def validate(self, c, gate, step):
        k = c["k"]
        attempt = step["screens"][-1]["attempt"]
        path = self.folder / "candidates" / f"k{k}"
        check(not c["gate"].get("system_exclude") and gate["decided_by"] == "metric_rule"
              and graph_digest(path) == graph_digest(path.with_name(f"k{k}-screen{attempt}")),
              "Changed validation panel or proposal")
        tag = f"Generative_AI.{self.run}.k{k}"
        candidate = self.read(c["candidate_run_id"], k, "Validation with draft", tag=tag)
        first = diff(self.current, candidate, self.validation)
        changed = set(exp.flipped_ids(first))
        repeat = c.get("gate_reask") or {}
        check(set(repeat.get("ids", [])) == changed, "Recheck selection differs")
        sides = []
        for side, original in (("current", self.current), ("candidate", candidate)):
            again = [self.read(r["run_id"], k, f"Recheck {side} · reading {r['reading']}",
                               changed=changed, tag=tag if side == "candidate" else None)
                     for r in repeat.get("runs", []) if r["side"] == side]
            check(len(again) == (2 if changed else 0), "Unexpected recheck count")
            sides.append(exp.majority_over_readings(original, again, changed) if changed else original)
        final = diff(*sides, self.validation)
        anchor = final if self.current is self.initial else diff(self.initial, sides[1], self.validation)
        rule = exp.recall_fpr_rule(final, recall_tol=.03, fpr_tol=.03, min_items=1,
                                   rel_tol=0, abs_tol=0, flip_alpha=.1, anchor=anchor)
        check(rule == c["gate"]["rule"]
              and rule["pass"] == step["kept"] == gate["metric_passed"] and rule["flip_p"] == gate["p"]
              and all(final[m + "_" + x] == gate[x + "_" + m]
                      for x in ("before", "after") for m in ("recall", "fpr"))
              and final["flips"]["good"] == gate["gained"] and final["flips"]["bad"] == gate["lost"],
              "Gate replay differs")
        step["baseline"], step["rows"] = self.score_pair(*sides, self.validation)
        step["validation"] = dict(before=step["baseline"][0], after=step["rows"][0], fixed=gate["gained"],
                                  lost=gate["lost"], sign_p=gate["p"], rechecked=len(changed))

        if step["kept"]:
            check(c["new_version"] == f"v{self.number}.{k}", "Unexpected accepted version")
            self.version = self.version.parent / c["new_version"]
            check(graph_digest(path) == graph_digest(self.version), "Installed policy differs from draft")
            self.current = candidate

    @staticmethod
    def score_pair(before, after, truth):
        return scored(before, truth), scored(after, truth)

    def writer_context(self, c, group, train, before):
        check(all(c["focused_training"][key] == group[key] for key in ("targets", "controls")),
              "Training roles changed")
        anchors, _, _ = verify_packet(self.folder, c, train, before, self.truth, self.prompt == kg_label.BRIEF,
                                      system=writer_templates()["contrastive"])
        role_counts = Counter(shown_roles(c["focused_training"], c["anchor_ids"], c["aligned_anchor_ids"]).values())
        return dict(anchors=anchors, contrastive_prompt_verified=True,
                    targets_shown=role_counts["target"], matched_controls_shown=role_counts["matched_control"])

    def step(self, c):
        k, group = c["k"], self.training[c["k"] - 1]
        check(c["generator_before"] == self.version.name and c["train_ids"] == group["train_ids"]
              and c["status"] in ("accepted", "skipped", "stopped"),
              "Unexpected training batch, policy or status")
        train = set(c["train_ids"])
        before = self.read(c["train_run_id"], k, "Training", train=train)
        context = dict(iteration=k, **self.writer_context(c, group, train, before),
                       feedback_steps=c["drafter_feedback"]["edit_history_rows"])
        valid = c["draft_validation"]
        if c["status"] == "stopped":
            return self.interrupted(c, train, context)
        screens = [self.screen(c, train, before, r) for r in (c.get("draft_screen") or {}).get("screens", [])]
        check(len(valid) == c["drafter"]["n_calls"] <= 2 and
              [r["attempt"] for r in valid if r["passed"]] == [r["attempt"] for r in screens],
              "Unaccounted draft or invalid draft scored")
        last = screens[-1] if screens else None
        gate, kept = gate_result(c), c["status"] == "accepted"
        check(bool(gate) == bool(last and last["passed"]) and kept == bool(gate and gate["accepted"]),
              "Missing gate or outcome mismatch")
        if gate:
            reason = gate["reason"]
        elif not valid[-1]["passed"]:
            reason = "The final proposal failed structural checks before validation."
        elif last["fixed"] == last["newly_wrong"] == 0:
            reason = "No panel decisions changed on the training batch."
        elif last["fixed"] <= last["newly_wrong"]:
            reason = "The edit broke at least as many training decisions as it fixed."
        else:
            reason = "A training rate slipped beyond tolerance."
        step = dict(**context, kept=kept, reason=reason, rule=last["rule"] if last else None, screens=screens,
                    attempts=len(valid), invalid_attempts=len(valid) - len(screens),
                    training=dict(fixed=last["fixed"], lost=last["newly_wrong"]) if last else None,
                    baseline=[], rows=[], validation=None, cost_usd=c["cost_usd"])
        if gate:
            self.validate(c, gate, step)
        return step

    def interrupted(self, c, train, context):
        """Both runs stopped during a draft. Charge every child without scoring a partial cycle."""
        k = c["k"]
        attempts = c["drafter"]["n_calls"]
        check(not c.get("gate") and not c.get("new_version")
              and len(c["draft_validation"]) == attempts, "Unexpected interrupted cycle")
        for attempt in range(1, attempts + 1):
            title = f"k{k} draft screen {attempt}"
            for item in self.state["judge_requests"]:
                if item["label"] in (title, title + " (interrupted)"):
                    self.read(item["run_id"], k, f"Stopped cycle · training with draft {attempt}",
                              train=train, tag=f"Generative_AI.{self.run}.k{k}.screen{attempt}")
        return dict(**context, status="stopped", attempts=attempts)

    def report(self):
        s = self.state
        stop = {17: 3, 18: 5}[self.number]
        check(s["status"] == "stopped" and [c["k"] for c in s["cycles"]] == list(range(stop+1))
              and [c["status"] for c in s["cycles"][1:]] == ["skipped"] * (stop-1) + ["stopped"],
              "Unexpected study endpoint")
        steps = [self.step(c) for c in s["cycles"][1:-1]]
        interrupted = self.step(s["cycles"][-1])
        return self.summary(SEED, steps, interrupted=interrupted)

    def summary(self, seed, steps, *, interrupted=None, partial=False):
        s = self.state
        ids = [p["run_id"] for p in self.passes]
        expected = [r["run_id"] for r in s["judge_requests"]]
        check(len(set(ids)) == len(ids) and
              ((partial and Counter(expected[:len(ids)]) == Counter(ids)) or
               (s["current_version"] == self.version.name and Counter(expected) == Counter(ids))),
              "Missing reading or wrong final policy")
        cycles = steps + ([interrupted] if interrupted else [])
        ledger_file = self.folder / "costs.jsonl"
        ledger = lines(ledger_file) if any(c["attempts"] for c in cycles) or ledger_file.exists() else []
        if partial:
            ledger = [v for v in ledger if v["batch_index"] <= len(steps)]
        check(Counter(v["batch_index"] for v in ledger) == Counter({r["iteration"]: r["attempts"] for r in cycles})
              and all(v["run_id"] == self.run and v["model_id"] == s["drafter_model"]
                      and math.isfinite(v["cost_usd"]) and v["cost_usd"] >= 0 for v in ledger),
              "Missing writer charge")
        for cycle in cycles:
            k = cycle["iteration"]
            drafts = math.fsum(v["cost_usd"] for v in ledger if v["batch_index"] == k)
            subtotal = drafts + math.fsum(v["cost_usd"] for v in self.passes if v["iteration"] == k)
            check(math.isclose(cycle.get("cost_usd", subtotal), subtotal, abs_tol=.00005), "Cycle cost mismatch")
            cycle.update(cost_usd=round(subtotal, 9), drafter_cost_usd=round(drafts, 9))
        writer = math.fsum(v["cost_usd"] for v in ledger)
        total = writer + math.fsum(v["cost_usd"] for v in self.passes)
        check(partial or math.isclose(total, s["cost_usd_total"], abs_tol=.00005), "Experiment cost mismatch")
        start_nodes, start_edges = size(seed)
        final_nodes, final_edges = size(self.version)
        return dict(area=s["area"], experiment_id=self.run, run_number=self.number, train_batch=self.train_batch,
                    status=s["status"], interrupted=interrupted, planned_steps=s["k_max"],
                    start_nodes=start_nodes, start_edges=start_edges, final_nodes=final_nodes, final_edges=final_edges,
                    final_version=self.version.name, steps=steps, start=scored(self.initial, self.validation),
                    final=scored(self.current, self.validation), passes=self.passes,
                    cost_usd=round(total, 9), drafter_cost_usd=round(writer, 9))


def build(home, *, controls_only=False):
    truth, hashes, pins, _ = frozen_inputs(home)
    growth, labels_growth = (None, None) if controls_only else [
        Growth(home, number, truth, hashes).report() for number in RUNS]
    studies = [g for g in (growth, labels_growth) if g]
    passes, comparisons, texts = controls(home, truth, hashes, pins)
    ids = [p["run_id"] for p in passes] + [p["run_id"] for g in studies for p in g["passes"]]
    check(len(ids) == len(set(ids)), "Duplicate worker ID")
    cost = math.fsum(p["cost_usd"] for p in passes)
    return dict(schema="rush.brief-study/1", area="Generative_AI", n=len(truth), **pins,
                controls_cost_usd=round(cost, 9),
                cost_usd=round(cost + sum(g["cost_usd"] for g in studies), 9),
                prompts=texts, passes=passes, comparisons=comparisons, growth=growth, labels_growth=labels_growth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.directory, controls_only=args.controls_only), indent=2, allow_nan=False))
