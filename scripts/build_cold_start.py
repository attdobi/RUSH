"""Audit GenAI runs 19 and 20 offline. The initial graph has a task question and zero rules.

python -m scripts.build_cold_start local-notes/brief-20261221
Use --wide for run 20 (two 40-image training batches). Only run 19 has a replay.
Use --completed-only during a run for closed cycles and their costs only.
No raw judge cues, sample identifiers or training messages enter the output.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from pipeline.experiment import drafter_edit_history, start_empty
from pipeline.experiment.split_plan import development_batches
from pipeline.io_paths import REPO_ROOT
from pipeline.labeling.image_prep import prepare_image_for_labeling
from pipeline.manifest import iter_records, load_policy_markdown
from pipeline.policy_iterator import load_policy_markdown as writer_markdown
from pipeline.providers import kg_label
from pipeline.runner import _mixed_order
from pipeline.web import study
from scripts.build_apo_comparison import check, read
from scripts.build_brief_study import Growth, PANEL, SEED, evidence, score_pass, verify_packet
from scripts.luna_prompts import QUESTION
from scripts.replay_kg_edits import changes
from scripts.summarize_image_batching import NEG, POS, digest, paired

BASE = SEED.parent / "v0.0"
RUN = "exp-20261222T025216-d458d7"
WIDE_RUN = "exp-20261222T031108-90a9ed"

# Only reviewed drafts may appear publicly. Pin the complete four-field
# response so changing a summary or title blocks export just like changing a rule.
REVIEWED = {
    (1, 1): "c14d727035e71062d6eb140ec98e80aab89bc334f8198bf68057936d9fc047ed",
    (1, 2): "ddb9e0e6d148b785cbb80cc133f34bb89942c8f8048ab0c2f012d604e3c0c348",
    (2, 1): "49766a397889abebacdcd73a80d9ac5722a2a7caba83687881b602c7336d3b04",
    (2, 2): "34d2ca0c4413d207b55e230553c42d087153c09441cc403e2c64f6d9cb241d9a",
    (3, 1): "4c8556742eb8b2b2da2b6a6fc25be86dc3b891233839486ff717e2396be75c8c",
    (4, 1): "e313141dc7500fa128b2bce6f13468d1579c42396a371b74777c5f446e18bd3d",
    (4, 2): "21f80b3b4a8328e46dae8eef818f250333d96f72ec7325672f8bc7625519aa1c",
    (5, 1): "1f9f3262f2c8d908dc01a15809bb9a54e740e4ff1546749f2872265caeb0cf56",
    (5, 2): "e95372f890f6a95f76fb1a0c20a7f935efecebb31905522898872078e8378fc3",
}
WIDE_REVIEWED = {
    (1, 1): "7c0148db925acc82c677bdf14b69e6bf6e8551cfc94e072cebba04c3a3fd6397",
    (2, 1): "b02c11b93e3e2c232205d66492c80aa85d4e85c9cde8c28bfd107dad547d96a0",
    (2, 2): "abd54de6a8368abe2ae388857fc02ed8af7867dcc56288dee48a01ef10e7cb9f",
}


def seed_prompts(base):
    check({p.name for p in base.glob("*.md")} == {"GA.root.md"}
          and (base / "GA.root.md").read_text() == start_empty.ROOT and read(base / "edges.json") == [],
          "The starting graph must contain only the task root")
    system, user = kg_label.brief_prompt(load_policy_markdown(base))
    check(user == QUESTION.instructions, "Unexpected initial instructions")
    return dict(system=system, user=user, writer=start_empty.SYSTEM)


def development_inputs(plan):
    fit, gate = set(plan["fit_ids"]), set(plan["gate_ids"])
    check(plan["fingerprint"] == study.FINGERPRINT and plan["development_only"]
          and plan["leak_checks"]["sha256_disjoint"] and len(fit) == 80 and len(gate) == 200
          and not fit & gate and not set(plan["validation_ids"]) & (fit | gate),
          "Inconsistent development split")
    records = [r for r in iter_records(study.GENAI_PORTABLE_MANIFEST) if r.sample_id in gate | fit]
    hashes = {}
    for r in records:
        path = r.absolute_path.resolve()
        check(r.split == "dev_golden" and path.is_relative_to(REPO_ROOT)
              and sha256(path.read_bytes()).hexdigest() == r.sha256, "Unexpected development image")
        if r.sample_id in gate:
            hashes[r.sample_id] = prepare_image_for_labeling(path).sha256
    truth = {r.sample_id: r.sme_label for r in _mixed_order([r for r in records if r.sample_id in gate])}
    check(len(records) == len({r.sha256 for r in records}) == 280
          and Counter(truth.values()) == {POS: 100, NEG: 100}, "Unexpected development set")
    return truth, hashes


def reviewed_rule(folder, base, k, attempt, *, wide=False):
    transcript = read(folder / "agents" / f"k{k}-drafter.json")
    raws = [m["content"] for m in transcript["messages"] if m["role"] == "assistant"]
    raws.append(transcript["raw_response"])
    approved = WIDE_REVIEWED if wide else REVIEWED
    matches = [raw for raw in raws if digest(raw) == approved.get((k, attempt))]
    check(len(matches) == 1, f"Unreviewed rule at step {k}, attempt {attempt}")
    raw = matches[0]
    files, removed, _ = start_empty.parse(raw, base_dir=base)
    path = folder / "candidates" / f"k{k}-screen{attempt}"
    name, old, new = changes(base, path)
    check(old is None and not removed and files == {name: new}, "Scored rule differs from reviewed rule")
    d = json.loads(raw)
    previous = kg_label.brief_prompt(load_policy_markdown(base))[1]
    expected = previous + ("\n\nRules" if previous == QUESTION.instructions else "") + "\n- " + d["rule"]
    check(kg_label.brief_prompt(load_policy_markdown(path))[1] == expected, "Judge rule differs")
    return dict(node=d["title"], rule=d["summary"], text=d["rule"], polarity=d["polarity"], added=True)


def training_reason(screen):
    """Use the whole training batch, including images the writer did not see."""
    if screen["passed"]:
        return "The training screen passed. The rule advanced to development validation."
    lost, fixed = screen["newly_wrong"], screen["fixed"]
    loss = f"{lost} new training error" + ("" if lost == 1 else "s")
    if screen["panel_errors_before"] == 0:
        start = "The panel started with every training answer correct."
        if lost:
            return f"{start} The draft introduced {loss}."
        return f"{start} There were no panel errors to fix."
    if lost > fixed:
        return f"The draft introduced {loss} and fixed {fixed or 'none'}."
    if lost == fixed:
        return ("No panel decisions changed on the training batch." if not lost else
                "The draft fixed as many training errors as it introduced.")
    return "The draft failed the training checks for recall and false positives."


class ColdStart(Growth):
    def __init__(self, home, *, wide=False):
        directory, self.number, self.run = ("wide", 20, WIDE_RUN) if wide else ("cold", 19, RUN)
        check((home / directory / "id").read_text().strip() == self.run, "Unknown cold start")
        self.train_batch, self.planned_steps = (40, 2) if wide else (16, 5)
        self.version, self.prompt = BASE, kg_label.BRIEF
        self.prompts = seed_prompts(BASE)
        plan = study.load_split_plan(study.PLAN)
        batches = development_batches(plan, batch_n=self.train_batch, steps=self.planned_steps, seed=42)
        self.training = [dict(train_ids=ids) for ids in batches]
        truth, hashes = development_inputs(plan)
        self.initialize(plan, truth, hashes, cold_start=True, aligned_mode="contrast", batch_size_for={})

    def writer_context(self, c, group, train, before):
        anchors, messages, packet = verify_packet(self.folder, c, train, before, self.truth, True,
                                                 system=start_empty.SYSTEM)
        static = json.loads(messages[1]["content"][0]["text"])
        feedback = c["drafter_feedback"]
        check(static["policy_markdown"] == writer_markdown(self.version)
              and packet["cycle_k"] == c["k"] and packet["base_version"] == self.version.name
              and packet.get("edit_history", []) == drafter_edit_history(self.state["cycles"][:c["k"]])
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
            check(i["decision_counts"] == dict(right=n, wrong=len(PANEL)-n), "Wrong vote weights")
        anchors.update(images=len(items), wrong_votes=wrong, correct_votes=len(votes)-wrong,
                       confidence_scores=len(votes), **evidence(votes, True))
        context = dict(anchors=anchors, writer_prompt_verified=True, feedback_verified=True)
        if self.train_batch == 40:
            # A cap on writer images must never cap the count of errors in the full batch.
            panel = score_pass({i: self.truth[i] for i in train}, before, [], PANEL, True)[0][0]
            check(panel["unanswered"] == 0, "Incomplete training panel")
            context["panel_errors_before"] = len(train) - panel["correct"]
        return context

    @staticmethod
    def score_pair(before, after, truth):
        baseline, a = score_pass(truth, before, [], PANEL, True)
        rows, b = score_pass(truth, after, [], PANEL, True)
        for row in baseline + rows:
            row.pop("cost_usd")
        for row in rows:
            model = row["model"]
            flips = paired(truth, a[model], b[model])
            row.update(fixed=flips["fixed"], lost=flips["broken"], common=flips["both_answered"])
        return baseline, rows

    def screen(self, cycle, train, before, entry):
        k, attempt = cycle["k"], entry["attempt"]
        rule = reviewed_rule(self.folder, self.version, k, attempt, wide=self.number == 20)
        result, after = self.training_pass(k, train, before, entry)
        baseline, rows = self.score_pair(before, after, {i: self.truth[i] for i in train})
        check(rows[0]["fixed"] == result["flips_good"] and rows[0]["lost"] == result["flips_bad"],
              "Panel changes differ from training screen")
        screen = dict(**rule, attempt=attempt, baseline=baseline, rows=rows, passed=result["pass"],
                      fixed=result["flips_good"], newly_wrong=result["flips_bad"], run_id=entry["run_id"])
        if self.number == 20:
            screen["panel_errors_before"] = len(train) - baseline[0]["correct"]
            screen["reason"] = training_reason(screen)
        return screen

    def step(self, c):
        if self.number == 20 and c["status"] == "no_misalignments":
            k = c["k"]
            check(c["train_ids"] == self.training[k-1]["train_ids"] and c["generator_before"] == self.version.name
                  and not any(c.get(key) for key in ("anchors", "drafter", "gate", "draft_screen")),
                  "Unexpected edit on a unanimous batch")
            train = set(c["train_ids"])
            votes = self.read(c["train_run_id"], k, "Training", train=train)
            check(len(votes) == len(train) * len(PANEL)
                  and all(v["label"] == self.truth[v["image_id"]] for v in votes),
                  "Unverified unanimous training result")
            anchors = dict(errors=0, correct=0, panel_errors=0, minority_errors=0, images=0,
                           wrong_votes=0, correct_votes=0, confidence_scores=0, cues=0, shortened=0, max_tokens=0)
            return dict(iteration=k, panel_errors_before=0, kept=False, screens=[], attempts=0,
                        anchors=anchors, writer_prompt_verified=False, feedback_verified=False, feedback_steps=0,
                        rule=None, invalid_attempts=0, training=None, baseline=[], rows=[], validation=None,
                        reason="All three judges were correct on every training image. No rule was requested.")
        step = super().step(c)
        if (self.number == 20 and not step["validation"] and step["screens"]
                and step["screens"][-1]["attempt"] == step["attempts"]):
            step["reason"] = step["screens"][-1]["reason"]
        return step

    def report(self, *, completed_only=False):
        s = self.state
        partial = s["status"] == "running" and completed_only
        cycles = s["cycles"][1:]
        if partial and cycles and cycles[-1]["status"] == "open":
            cycles = cycles[:-1]
        check((partial or s["status"] == "completed" and len(cycles) == s["k_max"])
              and [c["k"] for c in cycles] == list(range(1, len(cycles)+1))
              and all(c["status"] in ("accepted", "skipped", "no_misalignments") for c in cycles),
              "Unfinished growth study")
        check(not any(s.get(k) for k in ("focused_training_sha256", "contrastive_drafter"))
              and all(all(j["compliant"] for j in c["judge_health"])
                      for c in [s["cycles"][0], *cycles]), "Unexpected training group or judge exclusion")
        steps = [self.step(c) for c in cycles]
        report = self.summary(BASE, steps, partial=partial)
        report["start"], _ = score_pass(self.validation, self.initial, self.start_bill, PANEL, True)
        check(report["start"][0]["cost_usd"] == self.passes[0]["cost_usd"], "Start ledger mismatch")
        report.update(schema="rush.cold-start/1", n=len(self.gate), plan=study.FINGERPRINT,
                      order=digest("\n".join(self.validation)), policy=digest(load_policy_markdown(BASE)),
                      prompts=self.prompts, models=list(PANEL), judge_prompt=self.prompt,
                      drafter_model=s["drafter_model"], base_version=BASE.name,
                      gate={k: s["gate_" + k] for k in ("mode", "objective", "reask", "recall_tol",
                                                       "fpr_tol", "min_items", "flip_alpha")})
        return report


def build(home, *, completed_only=False, replay=False, wide=False):
    check(not (wide and replay), "The diagnostic replay belongs to run 19 only")
    report = ColdStart(home, wide=wide).report(completed_only=completed_only)
    if replay:
        from scripts.cold_replay import replay as add_replay
        check(report["status"] == "completed", "Replay requires a completed run")
        report["replay"] = add_replay(home, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--completed-only", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.directory, completed_only=args.completed_only, replay=args.replay, wide=args.wide),
                     indent=2, allow_nan=False))
