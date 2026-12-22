"""Offline replay audit. Read private ledgers and emit only aggregate GenAI results.

Use the experiment directory holding design.json, *.pass.json, *.usage.json
and the local candidate bundles. This script never calls a provider.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp
from pipeline.io_paths import DEFAULT_POLICY_GRAPH_DIR
from pipeline.manifest import load_policy_markdown, load_records
from pipeline.providers.pricing import compute_call_cost
from pipeline.scoring.tasks import GENAI_BINARY
from pipeline.web import study
from scripts.build_apo_comparison import check, lines, read
from scripts.build_kg_schedules import MODELS, RUNS, read_pass, scores
from scripts.replay_drafter_inputs import paired_inputs
from scripts.run_experiment import original_gate_groups
from scripts.summarize_image_batching import digest

WRITER = "openai/gpt-6.3-astra-medium"


def writer_costs(usage):
    """Use realized usage, common ordinary rates and a matched fresh-write scenario."""
    check(usage["model_id"] == WRITER and usage["reasoning_effort"] == "medium"
          and usage["finish_reason"] == "stop", "unexpected writer settings")
    inputs = usage["input_tokens"]
    outputs = usage["output_tokens"]
    cached = usage["cached_input_tokens"]
    writes = usage["cache_creation_input_tokens"]
    check(all(type(i) is int and i >= 0 for i in (inputs, outputs, cached, writes))
          and cached + writes <= inputs and inputs > 1890, "invalid writer usage")

    def priced(reads, created):
        return round(compute_call_cost(WRITER, inputs, outputs, image_count=0,
                                       cached_input_tokens=reads, cache_creation_input_tokens=created), 7)

    # Text-only replays read the shared 1,887-token prefix, write the remaining
    # input except three ordinary tokens. Apply that same split to both arms.
    return dict(input_tokens=inputs, output_tokens=outputs, cached_tokens=cached, written_tokens=writes,
                cost_usd=priced(cached, writes), uncached_usd=priced(0, 0),
                new_draft_usd=priced(1887, inputs - 1890))


def compare(a, b, truth):
    check(a.keys() == b.keys() == truth.keys(), "incomplete majority")
    def row(pred):
        return dict(caught=sum(v == "gen_ai" and truth[i] == v for i, v in pred.items()),
                    false_alarms=sum(v == "gen_ai" and truth[i] != v for i, v in pred.items()))
    return dict(before=row(a), after=row(b),
                fixed=sum(a[i] != truth[i] == b[i] for i in truth),
                newly_wrong=sum(a[i] == truth[i] != b[i] for i in truth))


def panel(votes, truth):
    return exp.system_decisions(votes, truth, task=GENAI_BINARY)


def repeat_pair(a, b, truth, selected):
    """Re-read each judge first, then combine the three judges into one decision."""
    check(len(a) == len(b) == 3 and set(selected) <= truth.keys(), "wrong reading count or roles")
    def combine(readings):
        merged = exp.majority_over_readings(readings[0], readings[1:], selected)
        return panel(merged, truth)
    return compare(combine(a), combine(b), truth)


def baseline_disagreement(readings, truth):
    labels = [panel(v, truth) for v in readings]
    check(all(p.keys() == truth.keys() for p in labels), "incomplete starting policy")
    return dict(changed=[sum(a[i] != b[i] for i in truth) for a, b in combinations(labels, 2)],
                readings=[scores(v, truth)[0] for v in readings])


class Audit:
    def __init__(self, directory):
        self.directory = directory
        self.data = ROOT / "data"
        design = read(directory / "design.json")
        self.records = load_records(study.GENAI_PORTABLE_MANIFEST)
        self.plan = plan = study.load_split_plan(study.PLAN, self.records)
        check(study.archived_available("Generative_AI") and plan["development_only"]
              and plan["fingerprint"] == design["plan"] == study.FINGERPRINT
              and design["models"] == list(MODELS) and plan["leak_checks"]["sha256_disjoint"],
              "study fingerprint mismatch")
        self.fit = set(plan["fit_ids"])
        self.gate = set(plan["gate_ids"])
        self.sealed = set(plan["validation_ids"])
        check(len(self.fit) == 80 and len(self.gate) == 200 and not self.fit & self.gate
              and not self.sealed & (self.gate | self.fit), "overlapping examples")
        self.truth = {r.sample_id: r.sme_label for r in self.records if r.sample_id in self.gate}
        check(Counter(self.truth.values()) == {"gen_ai": 100, "not_gen_ai": 100}, "wrong validation mix")
        self.groups = original_gate_groups(self.records, sorted(self.gate), sorted(self.gate))
        check([len(group) for group in self.groups] == [10] * 20, "incorrect original groups")
        self.hashes = {}
        self.passes = []
        self.excluded = []
        self.previous = read(ROOT / "web/kg-schedules.json")
        self.folders = {n: self.data / "experiments" / rid for n, rid in RUNS.items()}
        self.states = {n: read(p / "experiment.json") for n, p in self.folders.items()}

    def full_pass(self, rid):
        votes, audit = read_pass(self.data, rid, self.gate, self.hashes)
        check(audit["errors"] == 0 and len(votes) == 600, "incomplete judge pass")
        path = self.data / "runs" / rid
        manifest = read(path / "run_manifest.json")
        check(manifest["concurrency"] == 4 and not manifest.get("label_cache")
              and manifest["policy_version"] == "v0.1", "unexpected settings")
        log = lines(path / "costs.jsonl")
        # The runner sorts by the same ID hash inside each provider. Verify
        # membership and call order separately for every model using the bill.
        for model in MODELS:
            groups = {}
            for r in log:
                if r["model_id"] == model:
                    groups.setdefault(r["batch_index"], set()).add(r["image_id"])
            check([groups[k] for k in sorted(groups)] == [set(g) for g in self.groups],
                  "a request changed groups")
        check(len(log) == 600, "unexpected duplicate or missing charges")
        return votes, audit["cost_usd"], manifest["policy_graph_version"]

    def new_pass(self, key, folder, tag, label):
        item = read(self.directory / (key + ".pass.json"))
        check(item["complete"] and item["completed"] == 600 and item["key"] == key
              and item["policy"] == digest(load_policy_markdown(folder)), "policy or pass mismatch")
        votes, cost, actual_tag = self.full_pass(item["run_id"])
        check(actual_tag == item["tag"] == tag and math.isclose(cost, item["cost_usd"], abs_tol=.000001),
              "audit id or cost differs")
        skipped = self.directory / ("incomplete-" + key + ".pass.json")
        if skipped.exists():
            partial = read(skipped)
            old_votes, old = read_pass(self.data, partial["run_id"], self.gate, self.hashes)
            check(partial["key"] == key and partial["policy"] == item["policy"]
                  and partial["tag"] == tag and old["errors"] > 0
                  and len(old_votes) == partial["completed"] == 600 - old["errors"],
                  "excluded pass is not an incomplete attempt at this policy")
            self.excluded.append(dict(id=old["run_id"], role=label, cost_usd=old["cost_usd"],
                                      completed=len(old_votes), replacement=item["run_id"]))
        self.passes.append(dict(id=item["run_id"], role=label, cost_usd=cost))
        return votes

    def rechecks(self):
        state = self.states[20]
        readings = {}
        for k in (0, 2, 3):
            c = state["cycles"][k]
            folder = self.folders[20] / "candidates" / f"k{k}" if k else DEFAULT_POLICY_GRAPH_DIR
            name = f"Run 12 step {k}" if k else "Starting KG"
            original = c["candidate_run_id"] if k else c["test_run_id"]
            first, _, tag = self.full_pass(original)
            readings[k] = [first] + [self.new_pass(
                f"control-{k}-{r}", folder, tag, f"{name} · reading {r}") for r in (2, 3)]
        rows = []
        for k in (2, 3):
            c = state["cycles"][k]
            a, b = readings[0], readings[k]
            check(not c["gate"]["comparison"].get("system_exclude") and not c["gate"].get("system_exclude"),
                  "unexpected judge exclusions")
            start, candidate = panel(a[0], self.truth), panel(b[0], self.truth)
            changed = {i for i in self.gate if start[i] != candidate[i]}
            old = c["gate_reask"]
            check(changed == set(old["ids"]) and len(changed) == 15, "changed set differs")
            previous = []
            for side, first in (("current", a[0]), ("candidate", b[0])):
                repeats = [read_pass(self.data, r["run_id"], changed, self.hashes)[0]
                           for r in old["runs"] if r["side"] == side]
                previous.append([first, *repeats])
            regrouped = repeat_pair(*previous, self.truth, changed)
            check(regrouped["fixed"] == old["after_reask"]["good"]
                  and regrouped["newly_wrong"] == old["after_reask"]["bad"], "original audit differs")
            affected = [g for g in self.groups if changed.intersection(g)]
            peers = set().union(*affected)
            # Allocate the actual charges from the two full repeats to the
            # affected groups. This is a subset estimate, never billed twice.
            preserved_cost = sum(
                row["cost_usd"] for side in (0, k) for r in (2, 3)
                for rid in [read(self.directory / f"control-{side}-{r}.pass.json")["run_id"]]
                for row in lines(self.data / "runs" / rid / "costs.jsonl") if row["image_id"] in peers)
            regrouped_cost = sum(row["cost_usd"] for run in old["runs"]
                                 for row in lines(self.data / "runs" / run["run_id"] / "costs.jsonl"))
            rows.append(dict(step=k, groups=len(affected), initial=compare(start, candidate, self.truth),
                             regrouped_usd=round(regrouped_cost, 7),
                             preserved_subset_usd=round(preserved_cost, 7),
                             regrouped=regrouped, preserved=repeat_pair(a, b, self.truth, changed),
                             full=repeat_pair(a, b, self.truth, self.gate),
                             per_reading=[compare(panel(x, self.truth), panel(y, self.truth), self.truth)
                                          for x, y in zip(a, b, strict=True)]))
        return rows, baseline_disagreement(readings[0], self.truth)

    def packets(self):
        """Reconfirm the six frozen inputs and identify real panel errors."""
        out = []
        fit_truth = {r.sample_id: r.sme_label for r in self.records if r.sample_id in self.fit}
        paths = {r["sample_id"]: r["repo_rel_path"] for r in lines(study.GENAI_PORTABLE_MANIFEST)
                 if r["sample_id"] in self.fit}
        used = set()
        for size, s in self.states.items():
            check(s["base_version"] == s["current_version"] == "v0.1"
                  and s["split_plan"]["fingerprint"] == study.FINGERPRINT
                  and s["drafter_model"] == WRITER and not s["benchmark"] and not s["holdout"],
                  "wrong writer inputs")
            for c in s["cycles"][1:]:
                k, ids = c["k"], set(c["train_ids"])
                check(len(ids) == size and ids <= self.fit, "unexpected training inputs")
                archive = read(self.folders[size] / "agents" / f"k{k}-drafter.json")
                for a in c["anchors"] + c["aligned_anchors"]:
                    i = a["image_id"]
                    check(i in ids and paths[i] == a["repo_rel_path"] and fit_truth[i] == a["sme_truth"],
                          "anchor does not match the training manifest")
                paired_inputs(archive["messages"], c, root=ROOT, fit_ids=self.fit,
                              protected_ids=self.gate | self.sealed)
                training, _ = read_pass(self.data, c["train_run_id"], ids, self.hashes)
                actual = panel(training, {i: fit_truth[i] for i in ids})
                check(actual.keys() == ids, "missing training decisions")
                errors = {i for i in ids if actual[i] != fit_truth[i]}
                selected = {a["image_id"] for a in c["anchors"]}
                aligned = {a["image_id"] for a in c["aligned_anchors"]}
                check(not (aligned & errors or aligned & selected), "mislabeled control")
                used |= selected | aligned
                out.append(dict(run=s["run_number"], step=k, images=len(selected | aligned),
                                errors=len(selected), correct=len(aligned),
                                majority_errors=len(selected & errors), training_errors=len(errors)))
        check(len(out) == 6, "expected six matching opportunities")
        original = dict(n=len(out), images=sum(r["images"] for r in out), distinct_images=len(used),
                        cost_usd=round(sum(r["drafter_cost_usd"] for r in self.previous["runs"]), 7))
        return out, original

    def drafts(self):
        rows, original = self.packets()
        for item in rows:
            n = 20 if item["run"] == 12 else 40
            for mode in ("text", "visual"):
                key = f'pair-{n}-{item["step"]}-{mode}'
                raw = read(self.directory / (key + ".usage.json"))
                priced = writer_costs(raw["usage"])
                check(raw["key"] == key and abs(raw["cost_usd"] - priced["cost_usd"]) < .000001,
                      "writer billing mismatch")
                if mode == "text":
                    check(priced["cached_tokens"] == 1887
                          and priced["written_tokens"] == priced["input_tokens"] - 1890, "new cost basis")
                else:
                    recorded = self.states[n]["cycles"][item["step"]]["drafter"]
                    check(recorded["input_tokens"] == priced["input_tokens"], "replayed images differ")
                desc = "text + images" if mode == "visual" else "text only"
                votes = self.new_pass(key, self.directory / key, "Generative_AI.repeatability." + key,
                                      f'Run {item["run"]} step {item["step"]} · {desc}')
                majority, *judges = scores(votes, self.truth)
                check(not majority["unanswered"], "incomplete draft score")
                item[mode] = dict(**priced, caught=majority["caught"], false_alarms=majority["false_alarms"],
                                  judges=judges, validation_run=self.passes[-1]["id"])
        return rows, original


TAKEAWAY = ("Neither edit cleared the evidence threshold. Keeping the original groups gave two net "
            "fixes for physical continuity and none for stylized images. The readings happened at "
            "different times, so grouping alone may not explain the difference.")
SUMMARY = ("Images added about $0.11 per fresh draft. Across six pairs, average recall rose from "
           "71.7% to 74.0% and the false positive rate fell from 2.0% to 1.7%. "
           "Most of the gain came from one pair.")
CAUTION = ("Both drafts in run 12 step 2 contained a model-specific comment visible to the judges. "
           "Without this pair, recall was 72.6% with text and 73.2% with images. "
           "False positives stayed at 1.8%. The same issue affects the original step 2 recheck.")


def build(directory):
    audit = Audit(directory)
    rechecks, control = audit.rechecks()
    drafts, original = audit.drafts()
    check(len(set(audit.hashes.values())) == len(audit.hashes) == 280, "duplicate photos")
    check(len(set(p["id"] for p in audit.passes)) == len(audit.passes) == 18, "duplicate passes")
    writers = sum(d[mode]["cost_usd"] for d in drafts for mode in ("text", "visual"))
    billed = audit.passes + audit.excluded
    check(len(set(p["id"] for p in billed)) == len(billed), "duplicate charge")
    judges = sum(p["cost_usd"] for p in billed)
    return dict(schema="rush.repeatability/1", area="Generative_AI", plan=study.FINGERPRINT,
                takeaway=TAKEAWAY, draft_summary=SUMMARY, writer=WRITER,
                excluded=audit.excluded, caution=CAUTION,
                original=original, control=control, rechecks=rechecks, drafts=drafts,
                cost_usd=round(writers + judges, 7), writer_usd=round(writers, 7),
                judges_usd=round(judges, 7), passes=audit.passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.directory), indent=2, allow_nan=False))
