"""Audit MNIST development batches offline and export reviewed aggregates.

python -m scripts.build_digit_start local-notes/brief-20261221
python -m scripts.build_digit_start local-notes/tree-20261221 --expanded

The matrix is indexed by true digit, then predicted digit. A three-way tie
sits outside the ten columns. The acceptance gate counts it as a miss, while
the run's descriptive panel metrics omit it. Report both denominators.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pipeline import experiment as exp, rule_focus
from pipeline.experiment import start_digits
from pipeline.experiment.split_plan import development_batches, load_split_plan, plan_summary, validate_split_plan
from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, REPO_ROOT, is_valid_run_id
from pipeline.labeling.image_prep import prepare_image_for_labeling
from pipeline.manifest import _coerce, load_policy_markdown
from pipeline.policy_iterator import load_policy_markdown as writer_markdown
from pipeline.providers import kg_label
from pipeline.runner import _chunked, _mixed_order
from pipeline.scoring.tasks import MNIST_MULTICLASS as TASK
from scripts.build_apo_comparison import check, lines, read
from scripts.build_brief_study import DATA, Growth, PANEL, evidence, verify_groups, verify_packet
from scripts.build_kg_growth import size
from scripts.replay_kg_edits import changes, digest as graph_digest
from scripts.run_experiment import original_gate_groups
from scripts.summarize_image_batching import digest

AREA = "MNIST_Digits"
# Runs 14 and 15 predate the single-node seed. Retain the exact graph given
# to their drafter outside the registry of startable policies.
BASE = REPO_ROOT / "scripts/fixtures/mnist-label-inventory/v0.0"
ARCHIVE_DIGEST = "665f9bcf6b518dd919c81b736b8c7cbd02ebe1a8e34a63da26a6c0ce1d151310"
DIGITS = TASK.classes
PLAN = "58b1b99df4a91cee95a1ae73bfc8991dd6dff759bea936198ca8ecba9334298d"
RUN = "exp-20261222T031536-3899d2"
EXPANDED_PLAN = "9b26f17b1f022024944c946827c5bf81d8657caf5e726b58631cd4d0979390eb"
EXPANDED_RUN = "exp-20261222T041315-4cb6a0"
# Public export is closed until the full four-field response has been reviewed.
REVIEWED = {
    (1, 1): "c093221212707073e1552970186dabab9159037ca58f42465d9ecbd78eb206a3",
    (2, 1): "4d9eb7b91bb34d2bc088f5b8a60f52026287bf4c3c47abe1c57401d56d7a08b9",
}
EXPANDED_REVIEWED = {
    (1, 1): "f6799c3fe0d9dfe0911c82f735256f3e3adabfb06a4a55df255c986890b21359",
    (2, 1): "2736da193df8950a02eaea978c12ab09275a9cb8b84caeecb9f2314ab8f61fc7",
    (3, 1): "22eb77b21bb7ba5128b633a5a4cfd98c2d0f167ac38b6f04f20f02be3593dd2e",
    (3, 2): "ba9aa35e1acac2e8ee3befa132d8f35dd5aa945a1122eb9a4cded923ea6d0fc6",
    (4, 1): "10e01020a271cb03e611eb8608928817c8946643c212c2d26339810034d4057a",
    (4, 2): "60787f4c25832f41d1a9ccdbb5873fb33b9e08fc890f8f3479bb2959d0439fc4",
    (5, 1): "f45709e71df5c76178f19408838f54897f01403b42f4d7f97acdbc95e628a6e2",
    (5, 2): "81adbf1db6f05d5cc4cd55d645f491c07820e2dc169bbe61d924f179338730c7",
}
TOLERANCE = dict(rel_tol=0, abs_tol=0, min_items=1, recall_tol=.03, fpr_tol=.03)


def check_plan(plan, *, expanded=False):
    check(plan["fingerprint"] == (EXPANDED_PLAN if expanded else PLAN) and plan["development_only"] is True
          and plan["seed"] == 42 and plan["area"] == AREA and plan["pool_split"] == "dev_golden"
          and plan["leak_checks"]["sha256_disjoint"] is True, "Wrong MNIST development plan")
    validate_split_plan(plan)
    if expanded:
        # The fingerprint authenticates the three ID sets. The historical
        # overlap checks are separate metadata and must also match.
        history = plan["leak_checks"]
        check(history.get("base") == PLAN and history.get("id_and_source_history") is True
              and history.get("retained_gate") == 148 and history.get("retained_original_fit") == 38
              and all(history.get(k) == 0 for k in ("historical_fit_in_gate", "historical_gate_in_fit",
                                                    "protected_role_overlap")), "Historical role check failed")
    check(len(plan["fit_ids"]) == (200 if expanded else 80) and len(plan["gate_ids"]) == 200
          and len(plan["validation_ids"]) == 1000, "Unexpected split sizes")


def development_inputs(plan, *, expanded=False):
    check_plan(plan, expanded=expanded)
    fit, gate = set(plan["fit_ids"]), set(plan["gate_ids"])
    locked = set(plan["validation_ids"])
    # Only split membership and hashes from the locked split may enter this audit.
    records, integrity = [], []
    with MNIST_SAMPLE_MANIFEST.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            i = row["sample_id"]
            if i in locked:
                integrity.append(SimpleNamespace(sample_id=i, split=row["split"], sha256=row["sha256"]))
            elif i in fit or i in gate:
                check(row["split"] == "dev_golden", "Unexpected split")
                records.append(_coerce(row))
    validate_split_plan(plan, records + integrity)
    check(len(integrity) == len(locked) and all(r.sha256 for r in integrity)
          and len(records) == len({r.sha256 for r in records}) == len(fit) + len(gate), "Repeated or unverified image")
    for ids, per_digit in ((fit, 20 if expanded else 8), (gate, 20)):
        check(Counter(r.sme_label for r in records if r.sample_id in ids) ==
              {d: per_digit for d in DIGITS}, "Unexpected class balance")
    hashes = {}
    for r in records:
        path = r.absolute_path.resolve()
        check(path.is_relative_to(MNIST_SAMPLE_MANIFEST.parents[1].resolve())
              and sha256(path.read_bytes()).hexdigest() == r.sha256, "Development image mismatch")
        hashes[r.sample_id] = prepare_image_for_labeling(path, digits_as_they_are=True).sha256
    check(len(set(hashes.values())) == len(records), "Repeated model input")
    return records, hashes


def archived_prompt(folder):
    """The original renderer discarded the ten exact output stubs for judges."""
    check(graph_digest(BASE) == ARCHIVE_DIGEST, "Unexpected archived label inventory")
    policy = load_policy_markdown(folder)
    for digit in DIGITS:
        name = f"MD.digit.{digit}.md"
        stub = f"<!-- {name} -->\n{(BASE / name).read_text().rstrip()}\n\n"
        check(policy.count(stub) == 1, "Unexpected historical digit node")
        policy = policy.replace(stub, "")
    return kg_label.brief_prompt(policy)


def seed_prompts(base):
    check(graph_digest(base) == ARCHIVE_DIGEST, "Unexpected historical seed")
    system, user = archived_prompt(base)
    check(user == kg_label.MNIST_QUESTION, "Unexpected initial question")
    return dict(system=system, user=user, writer=start_digits.SYSTEM)


def archived_rule(raw, base, reserved):
    """Rebuild the historical pair of links solely for the offline replay."""
    pair, title, summary, rule, ids = start_digits._fields(raw, reserved)
    key = f"MD.boundary.{pair[0]}_vs_{pair[1]}"
    header = start_digits._node(key, title, "boundary", f"MD.digit.{pair[0]}",
                                [("confused_with", f"MD.digit.{d}") for d in pair])
    node = dict(path=f"{key}.md", change="added", content=header + "\n## Decision rule\n\n" + rule + "\n")
    return rule_focus.parse_rule(json.dumps(dict(summary=summary, files=[node])), base_dir=base, reserved=ids)


def reviewed_rule(folder, base, k, attempt, reserved, *, expanded=False):
    transcript = read(folder / "agents" / f"k{k}-drafter.json")
    responses = [m["content"] for m in transcript["messages"] if m["role"] == "assistant"]
    responses.append(transcript["raw_response"])
    pins = EXPANDED_REVIEWED if expanded else REVIEWED
    check(1 <= attempt <= len(responses) and digest(responses[attempt - 1]) == pins.get((k, attempt)),
          f"Unreviewed digit boundary at step {k}, attempt {attempt}")
    raw = responses[attempt - 1]
    files, removed, _ = archived_rule(raw, base, reserved)
    path = folder / "candidates" / f"k{k}-screen{attempt}"
    name, old, new = changes(base, path)
    check(old is None and not removed and files == {name: new}, "Scored rule differs from reviewed rule")
    d = json.loads(raw)
    previous = archived_prompt(base)[1]
    expected = previous + ("\n\nRules" if previous == kg_label.MNIST_QUESTION else "") + "\n- " + d["rule"]
    check(archived_prompt(path)[1] == expected, "Judge rule changed")
    return dict(node=d["title"], pair=d["pair"], rule=d["summary"], text=d["rule"], added=True)


def decisions(votes, truth):
    check(Counter((v["image_id"], v["model_id"]) for v in votes) ==
          Counter((i, m) for m in PANEL for i in truth) and all(v["label"] in DIGITS for v in votes),
          "Incomplete, duplicate or invalid digit vote")
    panel = exp.system_decisions(votes, truth, task=TASK)
    result = {"panel": panel}
    for model in PANEL:
        result[model] = {v["image_id"]: v["label"] for v in votes if v["model_id"] == model}
    return result


def scores(votes, truth, *, stored=None, costs=None):
    predictions = decisions(votes, truth)
    measured = exp.panel_metrics(votes, truth, task=TASK)
    if stored is not None:
        check(measured == stored, "Saved experiment metrics differ from the votes")
    rows = []
    for model, labels in predictions.items():
        decided = measured.get(exp.SYSTEM_SCORER if model == "panel" else model, {})
        metrics = exp.compute_multiclass_metrics(
            [labels.get(i, exp.UNDECIDED) for i in truth], list(truth.values()), classes=DIGITS, abstain=TASK.abstain)
        matrix = metrics["confusion_matrix"]
        cells = [[matrix[t][p] for p in DIGITS] for t in DIGITS]
        ties = [matrix[t].get(exp.UNDECIDED, 0) for t in DIGITS]
        correct = sum(row[i] for i, row in enumerate(cells))
        row = dict(model=model, correct=correct, answered=len(labels), unanswered=sum(ties), ties=sum(ties),
                   matrix=cells, ties_by_digit=ties, recall=metrics["macro_recall"], fpr=metrics["macro_fpr"],
                   answered_recall=decided.get("macro_recall"), answered_fpr=decided.get("macro_fpr"))
        if costs is not None:
            row["cost_usd"] = costs[model]
        rows.append(row)
    return rows


def comparison(before, after, truth):
    return exp.gate_comparison(before, after, truth, task=TASK, basis="all")


def score_pair(before, after, truth, before_costs=None, after_costs=None):
    left, right = decisions(before, truth), decisions(after, truth)
    rows = scores(after, truth, costs=after_costs)
    for row in rows:
        model = row["model"]
        a, b = left[model], right[model]
        row.update(fixed=sum(a.get(i) != t == b.get(i) for i, t in truth.items()),
                   lost=sum(a.get(i) == t != b.get(i) for i, t in truth.items()),
                   common=len(truth), both_answered=len(a.keys() & b.keys()))
    return scores(before, truth, costs=before_costs), rows


def child_pass(rid, groups, hashes, version, request):
    ids = {i for g in groups for i in g}
    check(is_valid_run_id(rid) and ids <= hashes.keys() and request["run_id"] == rid, "Wrong child")
    folder = DATA / "runs" / rid
    m = read(folder / "run_manifest.json")
    check(m["run_id"] == rid and m["status"] == "completed" and not m["dry_run"] and m["area"] == AREA
          and m["split"] == "dev_golden" and Path(m["sample_manifest_path"]).resolve() == MNIST_SAMPLE_MANIFEST.resolve()
          and m["batch_order"] == "mixed" and m["batch_size"] == 10 and m["concurrency"] == 4
          and m["policy_graph_version"] == version and m["prompt_version"] == kg_label.BRIEF
          and not any(m.get(k) for k in ("batch_size_overrides", "compressed_policy_models", "label_cache"))
          and Counter(r["model_id"] for r in m["models"]) == Counter(PANEL)
          and Counter(m["sample_ids"]) == Counter(ids), "Unexpected child configuration or split")
    votes = exp.load_votes(folder)
    bill = lines(folder / "costs.jsonl")
    check(not (folder / "errors.jsonl").exists() or not lines(folder / "errors.jsonl"), "Errored readings")
    check(Counter((v["model_id"], v["image_id"]) for v in votes) == Counter((m, i) for m in PANEL for i in ids)
          and all(v["run_id"] == rid and v["model_id"] == v["labeler_id"]
                  and v["label"] in DIGITS and v["prepared_image_sha256"] == hashes[v["image_id"]]
                  and v["prompt_version"] == kg_label.BRIEF and v["policy_graph_version"] == version
                  and not v.get("label_cache") for v in votes), "Altered or incomplete vote")
    check(all(r["run_id"] == rid and math.isfinite(r["cost_usd"]) and r["cost_usd"] >= 0 for r in bill),
          "Invalid judge price")
    verify_groups(bill, PANEL, groups)
    hist = Counter(str(len(g)) for g in groups)
    costs = {model: math.fsum(v["cost_usd"] for v in bill if v["model_id"] == model) for model in PANEL}
    check(set(request["models"]) == set(costs) == set(m["cost"]["per_model"]), "Unexpected charge")
    for model in PANEL:
        usage = m["cost"]["per_model"][model]
        check(usage["request_size_histogram"] == hist and usage["priced_images"] == len(ids)
              and usage["physical_requests"] == len(groups) and usage["unverified_request_groups"] == 0
              and math.isclose(costs[model], usage["total_cost_usd"], abs_tol=1e-8)
              and all(usage[k] == v for k, v in request["models"][model].items()), "Model ledger mismatch")
    costs["panel"] = math.fsum(costs.values())
    check(math.isclose(costs["panel"], m["cost"]["total_cost_usd"], abs_tol=1e-8), "Pass price mismatch")
    costs = {k: round(v, 9) for k, v in costs.items()}
    return votes, dict(run_id=rid, images=len(ids), errors=0, cost_usd=costs["panel"], costs=costs,
                       requests={model: dict(hist) for model in PANEL}, **evidence(votes, True))


class DigitStart(Growth):
    def __init__(self, home, *, expanded=False):
        self.expanded = expanded
        self.run, self.number, self.planned_steps = (EXPANDED_RUN, 15, 5) if expanded else (RUN, 14, 2)
        check((home / "digits" / "id").read_text().strip() == self.run, "Wrong experiment")
        self.folder = DATA / "experiments" / self.run
        self.version = BASE
        self.prompts = seed_prompts(BASE)
        self.state = s = read(self.folder / "experiment.json")
        plan = load_split_plan(home / "digits-plan.json")
        self.records, self.hashes = development_inputs(plan, expanded=expanded)
        self.fingerprint = plan["fingerprint"]
        self.truth = {r.sample_id: r.sme_label for r in self.records}
        batches = development_batches(plan, batch_n=40, steps=self.planned_steps, seed=42)
        self.training = [dict(train_ids=ids) for ids in batches]
        self.gate = set(plan["gate_ids"])
        self.validation = {r.sample_id: r.sme_label for r in _mixed_order(self.records) if r.sample_id in self.gate}
        expected = dict(experiment_id=self.run, run_number=self.number, area=AREA, base_version=BASE.name, cold_start=True,
                        k_max=self.planned_steps, batch_n=40, seed=42, test_n=200, test_mode="fixed", batch_size=10, batch_size_for={},
                        strategy="majority_first", judge_models=list(PANEL), judge_prompt=kg_label.BRIEF,
                        max_anchors=10, max_aligned_anchors=5, draft_attempts=2, draft_screen="on", aligned_mode="contrast",
                        single_rule=True, max_changes=1, stack_size=1, drafter_images="all", drafter_feedback="on",
                        drafter_model="openai/gpt-6.3-astra-medium", drafter_context="text_and_images",
                        drafter_effort="medium", gate_mode="metric_only", gate_objective="recall_fpr", gate_basis="all",
                        gate_rel_tol=0, gate_abs_tol=0, gate_recall_tol=.03, gate_fpr_tol=.03, gate_min_items=1,
                        gate_flip_alpha=.1, gate_reask=2, gate_reask_original_groups=True)
        check(all(s[k] == v for k, v in expected.items()) and s["split_plan"] == plan_summary(plan)
              and not any(s.get(k) for k in ("benchmark", "holdout", "dry_run", "corrupt_labels", "label_cache",
                                            "focused_training_sha256", "contrastive_drafter", "compressed_models"))
              and s["splits"]["holdout_locked"] and s["splits"]["train_pool_n"] == 40 * self.planned_steps
              and Counter(s["splits"]["test_ids"]) == Counter(self.gate), "Unexpected experiment settings or split")
        base = s["cycles"][0]
        check(base["status"] == "baseline" and base["k"] == 0 and base["generator_before"] == self.tag,
              "Wrong baseline")
        self.requests = {r["run_id"]: r for r in s["judge_requests"]}
        self.passes = []
        self.initial = self.current = self.read(base["test_run_id"], 0, "Starting policy")
        self.start = self.final = scores(self.initial, self.validation, stored=base["metrics"]["test"],
                                         costs=self.passes[0]["costs"])
        self.feedback_row = self.start[0]

    @property
    def tag(self):
        return f"{AREA}.{self.version.name}"

    def read(self, rid, k, role, *, train=None, changed=None, tag=None):
        if train is None:
            groups = original_gate_groups(self.records, sorted(self.gate),
                                          sorted(self.gate if changed is None else changed))
        else:
            groups = _chunked([r.sample_id for r in _mixed_order(self.records) if r.sample_id in train], 10)
        check(rid in self.requests, "Unreported child pass")
        votes, audit = child_pass(rid, groups, self.hashes, tag or self.tag, self.requests[rid])
        self.passes.append(dict(iteration=k, role=role, **audit))
        return votes

    def writer_context(self, c, group, train, before):
        anchors, messages, packet = verify_packet(self.folder, c, train, before, self.truth, True,
                                                 system=start_digits.SYSTEM)
        static = json.loads(messages[1]["content"][0]["text"])
        feedback = c["drafter_feedback"]
        check(static["policy_markdown"] == writer_markdown(self.version) and packet["cycle_k"] == c["k"]
              and packet["base_version"] == self.version.name
              and packet.get("edit_history", []) == exp.drafter_edit_history(self.state["cycles"][:c["k"]])
              and len(packet.get("edit_history", [])) == feedback["edit_history_rows"]
              and packet["error_mix"] == feedback["error_mix"]
              and all(packet["gate_context"][k] == feedback[k] for k in ("current_recall", "current_fpr")),
              "Unexpected writer policy or feedback")
        items = packet["misaligned_samples"] + packet["aligned_samples"]
        shown = {i["image_id"] for i in items}
        votes = [v for v in before if v["image_id"] in shown]
        wrong = sum(v["label"] != self.truth[v["image_id"]] for v in votes)
        for i in items:
            n = sum(v["label"] == i["sme_truth"] for v in i["votes"])
            check(i["decision_counts"] == dict(right=n, wrong=len(PANEL)-n), "Wrong vote counts")
        # Two incorrect votes need not agree on the same wrong digit.
        panel = exp.system_decisions(votes, self.truth, task=TASK)
        errors = sum(self.truth[i] != label for i, label in panel.items())
        ties = len(shown) - len(panel)
        anchors.update(images=len(items), wrong_votes=wrong, correct_votes=len(votes)-wrong,
                       confidence_scores=len(votes), panel_errors=errors, ties=ties,
                       minority_errors=anchors["errors"] - errors - ties, **evidence(votes, True))
        scores(before, {i: self.truth[i] for i in train}, stored=c["metrics"]["train"])
        check(all(feedback["current_" + key] == self.feedback_row[key] for key in ("recall", "fpr")),
              "Writer feedback differs from current validation rates")
        self.train_costs = self.passes[-1]["costs"]
        return dict(anchors=anchors, writer_prompt_verified=True, feedback_verified=True)


    def screen(self, cycle, train, before, entry):
        k, attempt = cycle["k"], entry["attempt"]
        rule = reviewed_rule(self.folder, self.version, k, attempt, train, expanded=self.expanded)
        after = self.read(entry["run_id"], k, f"Training with draft {attempt}", train=train,
                          tag=f"{AREA}.{self.run}.k{k}.screen{attempt}")
        truth = {i: self.truth[i] for i in train}
        result = exp.screen_draft_rule(comparison(before, after, truth), **TOLERANCE)
        check(all(entry[k] == value for k, value in result.items())
              and math.isclose(self.passes[-1]["cost_usd"], entry["cost_usd"], abs_tol=1e-6),
              "Training screen or cost differs")
        baseline, rows = score_pair(before, after, truth, self.train_costs, self.passes[-1]["costs"])
        fixed, lost = rows[0]["fixed"], rows[0]["lost"]
        check((fixed, lost) == (entry["flips_good"], entry["flips_bad"]), "Changed training decisions")
        if result["pass"]:
            reason = "The draft passed the training checks and advanced to development validation."
        elif baseline[0]["correct"] == len(train):
            reason = (f"The panel started at {len(train)}/{len(train)} on this training batch. "
                      "No draft could improve on that score, as required to reach validation.")
        elif fixed == lost == 0:
            reason = "The draft did not change which training digits the panel got right."
        elif fixed <= lost:
            reason = "The draft made at least as many training answers wrong as it corrected."
        else:
            reason = "The draft failed the training checks for recall and false positives."
        return dict(**rule, attempt=attempt, baseline=baseline, rows=rows, passed=result["pass"],
                    fixed=fixed, newly_wrong=lost, run_id=entry["run_id"], reason=reason)

    def validate(self, c, gate, step):
        k = c["k"]
        path = self.folder / "candidates" / f"k{k}"
        attempt = step["screens"][-1]["attempt"]
        tag = f"{AREA}.{self.run}.k{k}"
        check(not c["gate"].get("system_exclude") and gate["decided_by"] == "metric_rule"
              and c["candidate_generator"] == tag and graph_digest(path) == graph_digest(path.with_name(f"k{k}-screen{attempt}")),
              "Unexpected validation panel or rule")
        candidate = self.read(c["candidate_run_id"], k, "Validation with draft", tag=tag)
        costs = self.passes[-1]["costs"]
        scores(candidate, self.validation, stored=c["metrics"]["test_candidate"])
        first = comparison(self.current, candidate, self.validation)
        current_costs = {r["model"]: r["cost_usd"] for r in self.final}
        step["initial_baseline"], step["first_reading"] = score_pair(self.current, candidate, self.validation,
                                                                    current_costs, costs)
        changed = set(exp.flipped_ids(first))
        repeat = c.get("gate_reask") or {}
        check(set(repeat.get("ids", [])) == changed and not repeat.get("label_cache")
              and len(repeat.get("runs", [])) == (4 if changed else 0), "Unexpected recheck selection")
        sides = []
        for side, original in (("current", self.current), ("candidate", candidate)):
            runs = [r for r in repeat.get("runs", []) if r["side"] == side]
            check([r["reading"] for r in runs] == ([2, 3] if changed else []), "Incomplete rechecks")
            again = []
            for r in runs:
                again.append(self.read(r["run_id"], k, f"Recheck {side} · reading {r['reading']}",
                                       changed=changed, tag=tag if side == "candidate" else None))
                check(math.isclose(self.passes[-1]["cost_usd"], r["cost_usd"], abs_tol=1e-6), "Recheck price mismatch")
            sides.append(exp.majority_over_readings(original, again, changed) if changed else original)
        final = comparison(*sides, self.validation)
        anchor = final if self.current is self.initial else comparison(self.initial, sides[1], self.validation)
        rule = exp.recall_fpr_rule(final, **TOLERANCE, flip_alpha=.1, anchor=anchor)
        check(rule["pass"] == step["kept"] == gate["metric_passed"] and rule["flip_p"] == gate["p"]
              and all(final[m + "_" + x] == gate[x + "_" + m]
                      for x in ("before", "after") for m in ("recall", "fpr"))
              and final["flips"]["good"] == gate["gained"] and final["flips"]["bad"] == gate["lost"],
              "Recomputed gate differs")
        step["baseline"], step["rows"] = score_pair(*sides, self.validation, current_costs, costs)
        step["validation"] = dict(before=step["baseline"][0], after=step["rows"][0], fixed=gate["gained"],
                                  lost=gate["lost"], sign_p=gate["p"], rechecked=len(changed))
        # Feedback uses the latest rechecked rates, while the saved score
        # remains the full original reading of the retained policy.
        self.feedback_row = (step["rows"] if step["kept"] else step["baseline"])[0]
        if step["kept"]:
            check(c["new_version"] == f"v{self.number}.{k}", "Unexpected accepted version")
            self.version = REPO_ROOT / "policy-graph" / AREA / c["new_version"]
            check(graph_digest(path) == graph_digest(self.version), "Installed policy differs from draft")
            self.current = candidate
            self.final = scores(candidate, self.validation, costs=costs)

    def step(self, c):
        check(c["generator_before"] == self.tag and c["status"] in ("accepted", "skipped"),
              "Unexpected starting graph or incomplete batch")
        # The shared step verifier expects the bare version (GenAI convention).
        step = super().step(dict(c, generator_before=self.version.name))
        check(c["generator_after"] == self.tag, "Unexpected retained graph")
        scores(self.current, self.validation, stored=c["metrics"]["test"])
        if step["screens"]:
            step["panel_errors_before"] = 40 - step["screens"][0]["baseline"][0]["correct"]
            if not step["validation"] and step["screens"][-1]["attempt"] == step["attempts"]:
                step["reason"] = step["screens"][-1]["reason"]
        return step

    def report(self):
        s = self.state
        check(s["status"] == "completed" and [c["k"] for c in s["cycles"]] == list(range(self.planned_steps + 1))
              and all(j["compliant"] for c in s["cycles"] for j in c["judge_health"]),
              "Incomplete growth run or excluded judge")
        steps = [self.step(c) for c in s["cycles"][1:]]
        ids = [p["run_id"] for p in self.passes]
        check(s["current_version"] == self.version.name and len(set(ids)) == len(ids)
              and Counter(ids) == Counter(r["run_id"] for r in s["judge_requests"]), "Missing or repeated child run")
        ledger = lines(self.folder / "costs.jsonl")
        check(Counter(v["batch_index"] for v in ledger) == Counter({r["iteration"]: r["attempts"] for r in steps})
              and all(v["run_id"] == self.run and v["model_id"] == s["drafter_model"]
                      and math.isfinite(v["cost_usd"]) and v["cost_usd"] >= 0 for v in ledger),
              "Invalid writer charge")
        for step in steps:
            k = step["iteration"]
            writer = math.fsum(v["cost_usd"] for v in ledger if v["batch_index"] == k)
            subtotal = writer + math.fsum(p["cost_usd"] for p in self.passes if p["iteration"] == k)
            check(math.isclose(writer, s["cycles"][k]["drafter"]["cost_usd"], abs_tol=2e-6)
                  and math.isclose(subtotal, step["cost_usd"], abs_tol=.00001), "Cycle price mismatch")
            step.update(cost_usd=round(subtotal, 9), drafter_cost_usd=round(writer, 9))
        writer = math.fsum(v["cost_usd"] for v in ledger)
        panel = math.fsum(p["cost_usd"] for p in self.passes)
        check(math.isclose(panel + writer, s["cost_usd_total"], abs_tol=.00001), "Experiment cost mismatch")
        start_nodes, start_edges = size(BASE)
        final_nodes, final_edges = size(self.version)
        check(final_nodes == start_nodes + sum(step["kept"] for step in steps), "Unexpected graph growth")
        return dict(schema="rush.digit-start/1", area=AREA, experiment_id=self.run, run_number=self.number, train_batch=40,
                    n=200, status=s["status"], planned_steps=self.planned_steps, digits=list(DIGITS), models=list(PANEL),
                    plan=self.fingerprint, order=digest("\n".join(self.validation)), policy=digest(load_policy_markdown(BASE)),
                    prompts=self.prompts, judge_prompt=s["judge_prompt"], drafter_model=s["drafter_model"],
                    base_version=BASE.name, final_version=self.version.name,
                    start_nodes=start_nodes, start_edges=start_edges, final_nodes=final_nodes, final_edges=final_edges,
                    start_rules=0, final_rules=final_nodes-start_nodes, start=self.start, final=self.final,
                    steps=steps, passes=self.passes, cost_usd=round(writer + panel, 9), drafter_cost_usd=round(writer, 9),
                    judge_cost_usd=round(panel, 9),
                    gate={k: s["gate_" + k] for k in ("mode", "objective", "basis", "reask", "recall_tol",
                                                      "fpr_tol", "min_items", "flip_alpha")})


def build(home, *, expanded=False):
    # tiktoken normally fetches the vocabulary on cache miss. Require a local copy.
    with patch("tiktoken.load.read_file", side_effect=RuntimeError("Offline audit requires the cached tokenizer")):
        kg_label.encoding()
        return DigitStart(home, expanded=expanded).report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expanded", action="store_true", help="Audit run 15 with five batches of 40.")
    args = parser.parse_args()
    print(json.dumps(build(args.directory, expanded=args.expanded), indent=2, allow_nan=False))
