"""Audit two GenAI training schedules offline. Emit aggregate counts and reviewed rule descriptions only."""
from __future__ import annotations

from collections import Counter
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp
from pipeline.experiment.focused_training import load_schedule
from pipeline.scoring.tasks import GENAI_BINARY
from scripts.build_kg_growth import (
    Audit, NODES, RUN, audit_steps, check, check_blocks, check_settings, lines, original_gate_groups, read, read_pass,
)
from scripts.build_kg_schedules import RUNS

ARMS = {
    "mixed": (15, "exp-20261222T000613-8d0f53"),
    "focused": (16, "exp-20261222T000716-a6f543"),
}

# Topics and matches were chosen manually from training evidence before the runs.
# The judge and writer prompts never receive these annotations.
TOPICS = [
    ("Everyday objects", "The pair shows a cup and a pan. Controls include a teapot and metal flask."),
    ("Animals in moving water", "Controls include waterbirds and a sailboat. Only the dolphin was a repeated miss."),
    ("Rigid edges and grids", "Compare wooden parts and solar panels with aircraft struts and street geometry."),
    ("Illustrated animals", "Weaker match. The training pool lacked a comparable hand-drawn illustration."),
    ("Fine animal detail", "The bee and fish have small repeated features. Controls include a weevil and dogs."),
]
NAMES = {
    **NODES,
    "GA.visual_artifacts.anatomy.hands": "Hands and limb continuity",
    "GA.scene_geometry.local_continuity": "Local edge continuity",
    "GA.surface_texture.painterly_detail": "Painterly detail",
}
# Qualitative review of the last scored draft in each focused batch, independent of adoption.
FIT = {
    1: "No. The draft discussed facial texture. A change on an object image cannot establish that this rule caused the fix.",
    2: "Partly. It addressed fused legs and paws, without a test for limbs obscured by moving water.",
    3: "Yes. It checked the geometry of repeated structures across neighboring intersections.",
    4: "Yes. It distinguished deliberate illustration from inconsistent patterns in scales or feathers.",
    5: "Yes. It examined whether scales, fins or other repeated structures follow real anatomy.",
}
RULES = {
    15: {
        (1, 1): "Compare fine detail near smooth skin with nearby sharp edges at the same depth.",
        (1, 2): "Trace small parts back to their supports and check for unexplained gaps or fusion.",
        (2, 2): "Check for animal markings that repeatedly merge into nearby structures despite sharp detail.",
        (3, 1): "Trace junctions for broken contours even when texture and lighting look photographic.",
        (3, 2): "Check continuity at grid intersections and along object edges before accepting a photo.",
        (4, 2): "Follow each animal limb to its tip and check for fusion into unrelated structures.",
        (5, 1): "Check whether pores or creases reappear outside bright reflections before flagging smooth skin.",
    },
    16: {
        (1, 1): "Compare smooth skin with repeated texture in nearby sharply focused areas.",
        (2, 2): "Distinguish real overlap from legs that merge or lose their joints despite sharp surroundings.",
        (3, 1): "Follow rigid edges through junctions. Check for forks or fusion unexplained by perspective.",
        (3, 2): "Check neighboring grid lines for unexplained drift, sudden spacing changes or fusion.",
        (4, 1): "Distinguish intentional brushwork from fine details breaking down across different materials.",
        (4, 2): "Check individual feather and scale structures for repeated breaks within detailed illustrations.",
        (5, 2): "Trace scales, fin rays and hairs back to their attachments. Check for fusion or duplication.",
    },
}


def history(audit):
    """Recover only the *training* readings from the three prior runs."""
    outcomes = []
    for run in (RUNS[20], RUNS[40], RUN):
        state = read(audit.data / "experiments" / run / "experiment.json")
        check(state["split_plan"]["fingerprint"] == audit.plan["fingerprint"], "prior plan changed")
        tally = {}
        for c in state["cycles"][1:]:
            ids = set(c["train_ids"])
            check(ids <= audit.fit and not ids.intersection(tally) and c["generator_before"] == "v0.1",
                  "prior evidence must be training-only from the start policy")
            votes, info = read_pass(audit.data, c["train_run_id"], ids, audit.hashes)
            check(not info["errors"], "incomplete training history")
            wrong = Counter(v["image_id"] for v in votes if v["label"] != audit.truth[v["image_id"]])
            tally.update({i: wrong[i] for i in ids})
        check(set(tally) == audit.fit, "incomplete prior training coverage")
        outcomes.append(tally)
    earlier, later, last = outcomes
    targets = {i for i in audit.fit if last[i] >= 2}
    recurring = {i for i in targets if max(earlier[i], later[i]) >= 2}
    check(len(targets) == 10 and len(recurring) == 9 and all(audit.truth[i] == "gen_ai" for i in targets),
          "historical error definitions changed")
    return targets, recurring, {i for i in audit.fit if not last[i]}


class BatchAudit(Audit):
    def __init__(self, kind, schedule):
        self.kind = kind
        number, run = ARMS[kind]
        super().__init__(run=run, number=number, names=NAMES, rules=RULES[number])
        self.groups, fingerprint = load_schedule(schedule, self.plan, batch_n=16, steps=5)
        self.targets, self.recurring, prior_correct = history(self)
        check({i for b in self.groups for i in b["targets"]} == self.targets and
              all(len(b["targets"]) == 2 and len(b["controls"]) == 4 and set(b["controls"]) <= prior_correct
                  for b in self.groups), "wrong targets or controls")
        check(self.state.get("focused_training_sha256") == (fingerprint if kind == "focused" else None),
              "training schedule mismatch")
        self.batches = [g["train_ids"] for g in self.groups] if kind == "focused" else None
        check(self.state["aligned_mode"] == "contrast" and self.state["compliance_deweight"]
              and not exp.noncompliant_judges(self.state["cycles"][0]["judge_health"]),
              "changed panel or control settings")

    def collect(self, rid, ids, k, role, changed=None, *, policy=None):
        votes = super().collect(rid, ids, k, role, changed, policy=policy)
        if ids <= self.fit:
            check_blocks(lines(self.data / "runs" / rid / "costs.jsonl"),
                         original_gate_groups(self.records, sorted(ids), sorted(ids)))
        return votes

    def verify_responses(self, row, k, changed):
        if not row["errors"]:
            return
        # Preceding vote agreement makes one missing third reading immaterial.
        # Reject any other gap. Never substitute a vote in the actual run.
        rid = row["run_id"]
        check(self.kind == "focused" and k == 4 and rid == "20261222T002444-6171b64a"
              and row["errors"] == 8 and changed, "unexpected missing vote")
        errors = lines(self.data / "runs" / rid / "errors.jsonl")
        check(all(e["reason"] == "batch_id_mismatch" and e["model_id"] == "openai/gpt-6-luna-low"
                  for e in errors), "unexpected failure type")
        scored = [e for e in errors if e["image_id"] in changed]
        check(len(scored) == 1, "wrong number of affected votes")
        error = scored[0]
        c = self.state["cycles"][k]
        runs = {r["reading"]: r["run_id"] for r in c["gate_reask"]["runs"] if r["side"] == "candidate"}
        check(runs[3] == rid, "missing vote is not from the third reading")
        first, second, last = [exp.load_votes(self.data / "runs" / run)
                               for run in (c["candidate_run_id"], runs[2], runs[3])]
        def affected(rows):
            return [v for v in rows if v["image_id"] == error["image_id"] and v["model_id"] == error["model_id"]]
        original, previous = affected(first), affected(second)
        check(len(original) == len(previous) == 1 and original[0]["label"] == previous[0]["label"],
              "missing vote could break tie")
        def consensus(third):
            return {(v["model_id"], v["image_id"]): v["label"]
                    for v in exp.majority_over_readings(first, [second, third], changed)}
        actual = consensus(last)
        for label in GENAI_BINARY.classes:
            check(consensus(last + [dict(original[0], label=label)]) == actual, "outcome depends on missing vote")
        row.update(missing_scored=1, missing_context=7, majority_invariant=True)

    def decisions(self, rid, train):
        votes = exp.load_votes(self.data / "runs" / rid)
        return exp.system_decisions(votes, {i: self.truth[i] for i in train}, task=GENAI_BINARY)

    def writer_exclusions(self, c):
        if not self.state["compliance_deweight"]:
            return frozenset()
        return frozenset(m for row in self.state["cycles"][1:c["k"] + 1]
                         for m in exp.noncompliant_judges(row["judge_health"]))

    def step(self, c):
        result = super().step(c)
        k = c["k"]
        group = self.groups[k - 1]
        focused = self.kind == "focused"
        train = set(c["train_ids"])
        targets = self.targets & train
        before = self.decisions(c["train_run_id"], train)
        errors = {i for i in train if before[i] != self.truth[i]}
        aligned = set(c["aligned_anchor_ids"])
        selected = set(c["anchor_ids"])
        check(not (errors - selected), "a current majority error was omitted")
        correct = set(group["controls"]) & aligned if focused else set()
        votes = exp.load_votes(self.data / "runs" / c["train_run_id"])
        all_wrong = {v["image_id"] for v in votes if v["label"] != self.truth[v["image_id"]]}
        active_wrong = Counter(v["image_id"] for v in votes if v["model_id"] not in self.writer_exclusions(c)
                               and v["label"] != self.truth[v["image_id"]])
        result.update(writer_excluded=sorted(self.writer_exclusions(c)),
                      unanimous_controls=len(aligned - all_wrong),
                      unanimous_matches=len(correct - all_wrong) if focused else None)
        if focused:
            check(c["focused_training"] == {key: group[key] for key in ("targets", "controls")},
                  "changed schedule inside run")
            check(len(correct) >= len(set(group["controls"]) - active_wrong.keys()) - 1,
                  "matched controls bypassed beyond the one class-balance slot")
            for tier in (True, False):
                flags = [i in targets for i in c["anchor_ids"] if (active_wrong[i] >= 2) == tier]
                check(flags == sorted(flags, reverse=True), "current target priority mismatch")
        for s in result["screens"]:
            entry = next(s0 for s0 in c["draft_screen"]["screens"] if s0["attempt"] == s["attempt"])
            after = self.decisions(entry["run_id"], train)
            fixed = {i for i in errors if after[i] == self.truth[i]}
            lost = {i for i in train - errors if after[i] != self.truth[i]}
            check((len(fixed), len(lost)) == (s["fixed"], s["newly_wrong"]), "training flips differ")
            s.update(target_fixed=len(fixed & targets), target_lost=len(lost & targets),
                     control_errors=len(lost & aligned), matched_errors=len(lost & correct))
        topic, note = TOPICS[k - 1] if focused else (None, None)
        if focused and result["screens"]:
            result["rule_fit"] = FIT[k]
        result.update(topic=topic, match_note=note, matched_controls=len(correct) if focused else None,
                      prior_misses=len(targets), recurring=len(targets & self.recurring),
                      target_errors=len(errors & targets), target_shown=len(targets & selected),
                      target_controls=len(targets & aligned), target_absent=len(targets - selected - aligned),
                      target_fixed=result["training"]["target_fixed"] if result["training"] else None,
                      train_positive=sum(self.truth[i] == "gen_ai" for i in train))
        return result


def build(schedule, summary):
    audits = [BatchAudit(kind, schedule) for kind in ARMS]
    arms = []
    for a in audits:
        check_settings(a.state, a.plan, run=a.run, number=a.number, batches=a.batches)
        report = audit_steps(a, "")
        report.pop("schema")
        report.pop("summary")
        arms.append(dict(kind=a.kind, **report))
    check(audits[0].hashes == audits[1].hashes, "different images across arms")
    starts = [exp.system_decisions(a.initial, a.validation, task=GENAI_BINARY) for a in audits]
    start_delta = sum(starts[0][i] != starts[1][i] for i in audits[0].gate)
    check([s["train_positive"] for s in arms[0]["steps"]] ==
          [s["train_positive"] for s in arms[1]["steps"]], "class balance differs")
    ids = [p["run_id"] for arm in arms for p in arm["passes"]]
    check(len(set(ids)) == len(ids), "pass reused across arms")
    return dict(schema="rush.focused-batches/1", area="Generative_AI", arms=arms,
                summary=summary, cost_usd=round(sum(a["cost_usd"] for a in arms), 7),
                starting_disagreements=start_delta, schedule_sha256=audits[1].state["focused_training_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.schedule, args.summary), indent=2, allow_nan=False))
