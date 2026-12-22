"""Offline audit of the five-step GenAI KG experiment and its unpromoted replay."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp
from pipeline.draft_validation import validate_candidate
from pipeline.experiment.split_plan import development_batches
from pipeline.io_paths import DEFAULT_POLICY_GRAPH_DIR as BASE
from pipeline.manifest import load_policy_markdown, load_records
from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.web import study
from scripts.build_apo_comparison import check, gate_result, image_count, lines, read
from scripts.build_kg_schedules import MODELS, read_pass, scores
from scripts.build_repeatability import WRITER, compare, panel, repeat_pair
from scripts.replay_kg_edits import RUN, changes, digest, replay
from scripts.run_experiment import original_gate_groups
from scripts.summarize_image_batching import digest as policy_digest


# Manually reviewed paraphrases. Never export messages, examples or generated files.
RULES = {
    (1, 2): "Check whether hair melts into nearby features at the same focal depth when skin looks waxy.",
    (2, 1): "Check whether repeated scales, feathers or hairs follow real anatomical contours.",
    (2, 2): "Trace each limb from its attachment to its tip. Look for impossible joints or fused branches.",
    (3, 1): "Trace both edges of a rigid part. Look for fusion on only one side after ruling out occlusion or blur.",
    (3, 2): "Check for incompatible edges or branching grid lines across an uninterrupted surface.",
    (4, 1): "Separate digital art from generated images by checking whether repeated motifs fit their underlying structure.",
    (4, 2): "Look for the same detailed shape replacing parts with different functions or attachments.",
    (5, 1): "Distinguish retouching and lens blur from smooth skin accompanied by hair fusing into ears or clothing.",
    (5, 2): "Check for sharp freckles over uniformly smooth skin. Look for matching fine texture across the face.",
}


NODES = {
    "GA.surface_texture": "Surface texture",
    "GA.surface_texture.plastic_skin": "Waxy skin",
    "GA.surface_texture.portrait_edge_fusion": "Fused portrait edges",
    "GA.visual_artifacts.repeated_details": "Repeated details",
    "GA.visual_artifacts.repeated_details.biological_patterns": "Animal patterns",
    "GA.visual_artifacts.repeated_details.shape_substitution": "Reused shapes",
    "GA.negative.authentic_photo": "Authentic photo",
    "GA.scene_geometry.inconsistent_perspective": "Inconsistent perspective",
    "GA.scene_geometry.edge_continuity": "Edge continuity",
    "GA.boundary.cgi_game_render": "Digital art and game renders",
}


def location(before, after, name, added, names=NODES):
    key = name.removesuffix(".md")
    edges = read(before / "edges.json")
    updated = read(after / "edges.json")
    extra = [e for e in updated if e not in edges]
    check(len(extra) == int(added) and all(e in updated for e in edges), "unexpected link changes")
    if added:
        edge = extra[0]
        check(edge["source_node_id"] == key and edge["edge_type"] == "subtype_of", "wrong link")
        return dict(node=names[key], parent=names[edge["target_node_id"]])
    return dict(node=names[key], parent=None)


def size(path):
    return len(list(path.glob("*.md"))), len(read(path / "edges.json"))


def check_settings(s, plan, *, run=RUN, number=14, batches=None):
    check(s["experiment_id"] == run and s["run_number"] == number and s["status"] == "completed"
          and s["area"] == "Generative_AI" and s["base_version"] == "v0.1"
          and not any(s[k] for k in ("benchmark", "holdout", "label_cache", "dry_run", "corrupt_labels"))
          and s["split_plan"]["fingerprint"] == plan["fingerprint"] == study.FINGERPRINT
          and s["splits"]["holdout_locked"] and s["split_plan"]["development_only"]
          and plan["leak_checks"]["sha256_disjoint"], "unexpected experiment or data source")
    settings = dict(strategy="majority_first", k_max=5, batch_n=16, seed=42, test_n=200, test_mode="fixed",
                    max_anchors=10, max_aligned_anchors=5, draft_attempts=2, draft_screen="on",
                    single_rule=True, max_changes=1, stack_size=1, drafter_images="all", drafter_feedback="on",
                    drafter_model=WRITER, drafter_context="text_and_images", drafter_effort="medium",
                    gate_mode="metric_only", gate_objective="recall_fpr", gate_basis="all",
                    gate_rel_tol=0, gate_abs_tol=0, gate_recall_tol=.03, gate_fpr_tol=.03, gate_min_items=1, gate_flip_alpha=.1,
                    gate_reask=2, gate_reask_original_groups=True, judge_models=list(MODELS), batch_size=10)
    check(all(s[k] == v for k, v in settings.items()) and not s["batch_size_for"], "settings changed")
    if batches is None:
        batches = development_batches(plan, batch_n=16, steps=5, seed=42)
    check([c["train_ids"] for c in s["cycles"][1:]] == batches and set(s["splits"]["test_ids"]) ==
          set(plan["gate_ids"]) and len({i for group in batches for i in group}) == 80, "wrong samples")


def diff(a, b, truth):
    return exp.gate_comparison(a, b, truth, task=GENAI_BINARY, basis="all")


def check_blocks(rows, groups):
    for model in MODELS:
        observed = {}
        for r in rows:
            if r["model_id"] == model:
                observed.setdefault(r["batch_index"], set()).add(r["image_id"])
        check([observed[i] for i in sorted(observed)] == [set(g) for g in groups],
              "a validation request changed group membership")


class Audit:
    def __init__(self, *, run=RUN, number=14, rules=RULES, names=NODES):
        self.run, self.number = run, number
        self.rules, self.names = rules, names
        self.data = ROOT / "data"
        self.folder = self.data / "experiments" / run
        self.state = read(self.folder / "experiment.json")
        self.records = load_records(study.GENAI_PORTABLE_MANIFEST)
        plan = study.load_split_plan(study.PLAN, self.records)
        self.plan = plan
        self.fit, self.gate, sealed = (set(plan[k + "_ids"]) for k in ("fit", "gate", "validation"))
        check(study.archived_available("Generative_AI") and not self.fit & self.gate
              and not sealed & (self.fit | self.gate), "role overlap")
        self.truth = {r.sample_id: r.sme_label for r in self.records if r.sample_id in self.fit | self.gate}
        self.validation = {i: self.truth[i] for i in self.gate}
        check(Counter(self.validation.values()) == {"gen_ai": 100, "not_gen_ai": 100}, "unexpected balance")
        self.hashes = {}
        self.passes = []
        self.version = BASE
        self.initial = self.collect(self.state["cycles"][0]["test_run_id"], self.gate, 0, "Starting policy")
        self.current = self.initial

    def collect(self, rid, ids, k, role, changed=None, *, policy=None):
        meta = read(self.data / "runs" / rid / "run_manifest.json")
        check(meta["policy_graph_version"] == (policy or self.version.name), "wrong judge policy")
        votes, row = read_pass(self.data, rid, ids, self.hashes)
        self.verify_responses(row, k, changed)
        if ids & self.gate:
            groups = original_gate_groups(self.records, sorted(self.gate),
                                          sorted(changed if changed is not None else self.gate))
            check({i for g in groups for i in g} == ids, "wrong validation images")
            check_blocks(lines(self.data / "runs" / rid / "costs.jsonl"), groups)
        self.passes.append(dict(iteration=k, role=role, **row))
        return votes

    def verify_responses(self, row, k, changed):
        check(not row["errors"], "missing judge response")

    def screen(self, c, before, train, screen):
        k, attempt = c["k"], screen["attempt"]
        path = self.folder / "candidates" / f"k{k}-screen{attempt}"
        name, old, new = changes(self.version, path)
        check(not validate_candidate(base_dir=self.version, files={name: new}, removed=[]), "invalid draft")
        after = self.collect(screen["run_id"], train, k, f"Training with draft {attempt}",
                             policy=f"Generative_AI.{self.run}.k{k}.screen{attempt}")
        y = {i: self.truth[i] for i in train}
        result = exp.screen_draft_rule(diff(before, after, y))
        check(all(result[key] == screen[key] for key in ("flips_good", "flips_bad", "pass")),
              "screen mismatch")
        nodes, edges = size(path)
        return dict(attempt=attempt, rule=self.rules[k, attempt], nodes=nodes, edges=edges,
                    **location(self.version, path, name, old is None, self.names),
                    added=old is None, fixed=result["flips_good"], newly_wrong=result["flips_bad"],
                    passed=result["pass"], before=scores(before, y), after=scores(after, y))

    def writer_exclusions(self, c):
        return frozenset()

    def step(self, c):
        k = c["k"]
        check(c["generator_before"] == self.version.name and c["status"] in ("accepted", "skipped"),
              "missing step or wrong parent")
        train = set(c["train_ids"])
        before = self.collect(c["train_run_id"], train, k, "Training")
        hard, aligned = c["anchors"], c["aligned_anchors"]
        selected = hard + aligned
        check(len(hard) <= 10 and len(aligned) <= 5 and len({r["image_id"] for r in selected}) == len(selected)
              and all(r["image_id"] in train and r["sme_truth"] == self.truth[r["image_id"]] for r in selected),
              "non-training example, label mismatch or duplicate")
        # A small-batch health flag can change only the writer's input. The
        # training screen and validation below keep the baseline panel.
        excluded = self.writer_exclusions(c)
        active = [v for v in before if v["model_id"] not in excluded]
        remaining = len(MODELS) - len(excluded)
        check(remaining >= 2 and all(len(r["votes"]) == remaining for r in selected),
              "writer panel changed unexpectedly")
        wrong = Counter(v["image_id"] for v in active if v["label"] != self.truth[v["image_id"]])
        counts = [wrong[r["image_id"]] for r in hard]
        # Within each majority/split tier, importance and optional preferences
        # can rank two votes ahead of three. Only the tier order is fixed.
        tiers = [n >= 2 for n in counts]
        check(all(counts) and tiers == sorted((n >= 2 for n in wrong.values()), reverse=True)[:10]
              and all(not wrong[r["image_id"]] for r in aligned),
              "wrong prioritization or mislabeled controls")
        full = Counter(v["image_id"] for v in before if v["label"] != self.truth[v["image_id"]])
        panel_errors = sum(full[r["image_id"]] >= 2 for r in hard)
        evidence = c["drafter_evidence"]
        check(evidence["misaligned_images"] == len(hard) and evidence["aligned_images"] == len(aligned),
              "missing anchor or control images")
        packet = read(self.folder / "agents" / f"k{k}-drafter.json")
        check(image_count(packet["messages"], selected, c["drafter_evidence"])[0] == len(selected)
              and c["drafter_evidence"]["mode"] == "text_and_images", "missing images")
        drafter = c["drafter"]
        attempts = drafter["n_calls"]
        validity = c["draft_validation"]
        check(len(validity) == attempts <= 2, "unexpected draft count")
        process = c.get("draft_screen") or {"screens": []}
        screens = [self.screen(c, before, train, screen) for screen in process["screens"]]
        check([r["attempt"] for r in validity if r["passed"]] == [s["attempt"] for s in screens],
              "structurally invalid edit reached scoring")
        last = screens[-1] if screens else None
        g = gate_result(c)
        kept = c["status"] == "accepted"
        check(bool(g) == bool(last and last["passed"]) and kept == bool(g and g["accepted"]),
              "gate missing or outcome mismatch")
        if g:
            reason = g["reason"]
        elif not validity[-1]["passed"]:
            reason = "The final draft failed structural checks and did not go to validation."
        elif last["fixed"] == last["newly_wrong"] == 0:
            reason = "The proposed rule changed no panel decisions on the training batch."
        elif last["fixed"] <= last["newly_wrong"]:
            reason = "The rule introduced at least as many training errors as it corrected."
        else:
            reason = "One training rate slipped beyond the allowed tolerance."
        step = dict(iteration=k, kept=kept, reason=reason, rules=[last["rule"]] if last else [],
                    cost_usd=c["cost_usd"], drafter_cost_usd=drafter["cost_usd"], attempts=attempts,
                    invalid_attempts=sum(not r["passed"] for r in validity),
                    anchors=dict(errors=len(hard), correct=len(aligned), panel_errors=panel_errors,
                                 minority_errors=len(hard) - panel_errors), screens=screens,
                    feedback_steps=c["drafter_feedback"]["edit_history_rows"], training=last, rows=[],
                    candidate_nodes=last["nodes"] if last else None, candidate_edges=last["edges"] if last else None)
        if g:
            self.measure(c, g, step)
        check(c["generator_after"] == self.version.name, "unexpected policy update")
        return dict(**step, version=self.version.name)

    def measure(self, c, g, step):
        k = c["k"]
        check(not c["gate"].get("system_exclude") and not c["gate"]["comparison"].get("system_exclude"),
              "unexpected judge exclusions")
        path = self.folder / "candidates" / f"k{k}"
        attempt = step["training"]["attempt"]
        check(digest(path) == digest(path.with_name(f"k{k}-screen{attempt}")), "validation draft differs")
        tag = f"Generative_AI.{self.run}.k{k}"
        candidate = self.collect(c["candidate_run_id"], self.gate, k, "Validation with candidate", policy=tag)
        first = diff(self.current, candidate, self.validation)
        changed = set(exp.flipped_ids(first))
        repeat = c.get("gate_reask") or {}
        check(set(repeat.get("ids", [])) == changed, "incorrect recheck selection")
        groups = original_gate_groups(self.records, sorted(self.gate), sorted(changed)) if changed else []
        ids = {i for group in groups for i in group}
        sides = []
        for side, original in (("current", self.current), ("candidate", candidate)):
            again = [self.collect(r["run_id"], ids, k, f"Recheck {side} · reading {r['reading']}", changed,
                                  policy=tag if side == "candidate" else self.version.name)
                     for r in repeat.get("runs", []) if r["side"] == side]
            check(len(again) == (2 if changed else 0), "unexpected repeats")
            sides.append(exp.majority_over_readings(original, again, changed) if changed else original)
        final = diff(*sides, self.validation)
        anchor = final if self.current is self.initial else diff(self.initial, sides[1], self.validation)
        rule = exp.recall_fpr_rule(final, recall_tol=.03, fpr_tol=.03, min_items=1,
                                   rel_tol=0, abs_tol=0, flip_alpha=.1, anchor=anchor)
        check(rule["pass"] == step["kept"] == c["gate"]["metric_pass"] and rule["flip_p"] == g["p"],
              "gate decision or paired test mismatch")
        for result, prefix in ((first, "first_"), (final, "")):
            check(result["flips"]["good"] == g[prefix + "gained"] and result["flips"]["bad"] == g[prefix + "lost"],
                  "paired changes mismatch")
        for metric in ("recall", "fpr"):
            for side in ("before", "after"):
                check(final[metric + "_" + side] == g[side + "_" + metric], "gate rate mismatch")
        step.update(baseline=scores(sides[0], self.validation), rows=scores(sides[1], self.validation),
                    initial_baseline=scores(self.current, self.validation), first_reading=scores(candidate, self.validation),
                    rechecked=len(changed), recheck_group_images=len(ids), initial_fixed=g["first_gained"],
                    initial_wrong=g["first_lost"], fixed=g["gained"], newly_wrong=g["lost"], sign_p=g["p"])
        if step["kept"]:
            check(c["new_version"] == f"v{self.number}.{k}", "unexpected version")
            self.version = BASE.parent / c["new_version"]
            check(digest(self.version) == digest(self.folder / "candidates" / f"k{k}"), "adopted text differs")
            self.current = candidate

    def replay_report(self, folder, summary):
        with TemporaryDirectory() as temp:
            frozen = Path(temp) / "frozen"
            recipes = replay(self.folder, frozen)
            check(recipes == read(folder / "prefixes.json"), "replay differs from frozen plan")
            first_idx = len(self.passes)
            votes = self.initial
            steps = []
            path = BASE
            for r in recipes:
                k = r["iteration"]
                if r["applied"]:
                    path = frozen / r["folder"]
                    votes = self.read_replay(folder, path, path.name, k, "Cumulative replay")
                nodes, edges = size(path)
                title = RULES.get((k, r["attempt"]), "No compatible edit was available.")
                steps.append(dict(iteration=k, applied=r["applied"], rule=title, nodes=nodes,
                                  source_attempt=r["attempt"], policy_fingerprint=r["fingerprint"],
                                  edges=edges, rows=scores(votes, self.validation)))
            pairs = [(self.initial, votes)]
            for i in (2, 3):
                pairs.append((self.read_replay(folder, BASE, f"start-{i}", 0, f"Starting policy · reading {i}"),
                              self.read_replay(folder, path, f"end-{i}", 5, f"Final replay · reading {i}")))
            checks = []
            for before, after in pairs:
                d = compare(panel(before, self.validation), panel(after, self.validation), self.validation)
                checks.append(dict(start=scores(before, self.validation), final=scores(after, self.validation),
                                   fixed=d["fixed"], newly_wrong=d["newly_wrong"]))
            # Each reader votes across its three readings of the same image first.
            # This is a sensitivity check on the same examples, not an extra sample.
            starts, ends = zip(*pairs)
            majority = repeat_pair(starts, ends, self.validation, self.gate)
            passes = self.passes[first_idx:]
            check(Counter(r["run_id"] for r in passes)
                  == Counter(read(p)["run_id"] for p in folder.glob("*.pass.json")), "unaccounted replay")
            return dict(steps=steps, passes=passes, summary=summary, checks=checks, majority=majority,
                        cost_usd=round(sum(p["cost_usd"] for p in passes), 7))

    def read_replay(self, directory, path, key, k, name):
        tag = "v0.1" if path == BASE else "Generative_AI.replay." + path.name
        fingerprint = policy_digest(load_policy_markdown(path))
        for suffix in ("", "-retry"):
            label = key + suffix
            item = read(directory / (label + ".pass.json"))
            check(item["key"] == label and item["complete"] and item["tag"] == tag
                  and item["policy"] == fingerprint, "unverified replay")
            rid = item["run_id"]
            if item["completed"] == 600:
                return self.collect(rid, self.gate, k, name + (" · full retry" if suffix else ""), policy=tag)
            # Never mix individual answers from a partial pass into its replacement.
            folder = self.data / "runs" / rid
            failures = lines(folder / "errors.jsonl")
            check(not suffix and failures and len(failures) + item["completed"] == 600
                  and all(e["reason"] == "batch_id_mismatch" for e in failures)
                  and read(folder / "run_manifest.json")["policy_graph_version"] == tag,
                  "unexpected missing answers")
            _, row = read_pass(self.data, rid, self.gate, self.hashes)
            check_blocks(lines(folder / "costs.jsonl"),
                         original_gate_groups(self.records, sorted(self.gate), sorted(self.gate)))
            self.passes.append(dict(iteration=k, role=f"{name} · excluded, {len(failures)} unmatched image IDs",
                                    excluded=True, **row))
        raise ValueError("missing complete replay")



def build(summary, replay_dir=None, replay_summary=""):
    a = Audit()
    s = a.state
    check_settings(s, a.plan)
    report = audit_steps(a, summary)
    if replay_dir:
        check(sum(step["kept"] for step in report["steps"]) < 2, "replay condition not met")
        report["replay"] = a.replay_report(replay_dir, replay_summary)
    check(len({p["run_id"] for p in a.passes}) == len(a.passes), "duplicate pass")
    return report


def audit_steps(a, summary):
    """Account for a complete five-step run before adding any study-specific comparisons."""
    s = a.state
    steps = [a.step(c) for c in s["cycles"][1:]]
    check(a.version.name == s["current_version"] and len(set(a.hashes.values())) == len(a.hashes) == 280,
          "wrong final version or duplicate content")
    check(Counter(r["run_id"] for r in s["judge_requests"]) == Counter(r["run_id"] for r in a.passes),
          "unaccounted pass")
    agents = lines(a.folder / "costs.jsonl")
    check(len(agents) == sum(step["attempts"] for step in steps), "unaccounted writer call")
    writer = sum(r["cost_usd"] for r in agents)
    total = writer + sum(r["cost_usd"] for r in a.passes)
    check(math.isclose(total, s["cost_usd_total"], abs_tol=.00005), "cost mismatch")
    start_nodes, start_edges = size(BASE)
    final_nodes, final_edges = size(a.version)
    report = dict(schema="rush.kg-growth/1", area="Generative_AI", experiment_id=a.run, run_number=a.number,
                  plan=study.FINGERPRINT, summary=summary, start_nodes=start_nodes, start_edges=start_edges,
                  final_nodes=final_nodes, final_edges=final_edges, steps=steps, train_batch=16,
                  start=scores(a.initial, a.validation), final=scores(a.current, a.validation), passes=a.passes.copy(),
                  final_version=a.version.name, drafter_cost_usd=round(writer, 7), cost_usd=round(total, 7))
    check(len({p["run_id"] for p in a.passes}) == len(a.passes), "duplicate pass")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path)
    parser.add_argument("--summary", default="")
    parser.add_argument("--replay-summary", default="")
    args = parser.parse_args()
    print(json.dumps(build(args.summary, args.replay_dir, args.replay_summary), indent=2, allow_nan=False))
