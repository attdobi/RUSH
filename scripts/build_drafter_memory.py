"""Audit a paired writer pilot offline with only the four selected training batches.

Run python -m scripts.build_drafter_memory local-notes/brief-20261221.
Both writers get the original training packet from the same cold-start cycle.
All reported outcomes are descriptive training scores. No rule is promoted.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from pipeline.draft_validation import validate_candidate
from pipeline.experiment import start_empty
from pipeline.experiment.split_plan import development_batches
from pipeline.io_paths import REPO_ROOT, is_valid_run_id
from pipeline.labeling.image_prep import prepare_image_for_labeling
from pipeline.manifest import iter_records, load_policy_markdown
from pipeline.providers import kg_label
from pipeline.providers.base import strip_image_bytes
from pipeline.runner import _mixed_order
from pipeline.web import study
from scripts.build_apo_comparison import check, lines, read
from scripts.build_brief_study import DATA, PANEL, collect, score_pass
from scripts.build_cold_start import BASE, RUN, ColdStart, seed_prompts
from scripts.replay_kg_edits import changes
from scripts.summarize_image_batching import NEG, POS, digest, paired

WRITER = "openai/gpt-6.3-astra-medium"
STEPS = (2, 3, 4, 5)
ARMS = ("control", "memory")

# Only reviewed text may enter the public file. A changed title or summary
# blocks publication along with a changed decision rule or instruction.
SUFFIXES = {
    2: "1f94c8a67b2f8fe6f285ebcdff4fd7eb4525ffa20254ddd0a5322d703e0bcbc9",
    3: "0630589c8a209a554b1209f5fed62d3bfb398701402113ec23a136200ff4ef11",
    4: "c904b2eed78602e8bfd6392de8510a1d7a2cce40ed31860af534f98e35d79944",
    5: "c4da3544c15f2fd2c83dff7c5d18456cfcb8ddea6a94d8a80e3951d5f5b4a5b2",
}
REVIEWED = {
    (2, "control"): "8da9ecf5b7ccde983a6bb8ea641de3bb01f95bd1d01dafd5c9dbf2096641b607",
    (2, "memory"): "e9728aaa455aa64142014692e1b5bfd38f76ebb28c03a3a26e0ece56062cb905",
    (3, "memory"): "8a1c7525f4407ddb7052e710e80c78d7edb77e0a392f4556b01a0ac3052cb66d",
    (3, "control"): "eb47c1af87a50a3780b879c0f05b6ccd27ac50fea4d37cde15b4ce1fecf2ab1d",
    (4, "control"): "526728290ae16dcc8508b4536572f1be1dc5af53ef2c127a82bc5b9a32e3154e",
    (4, "memory"): "95f96fc9e3f5a515bd93dffd2c11c1e09c22ad0f2880b275a852178aaab42dfe",
    (5, "memory"): "c1666539574255593dffdc1c730e9336f9995c955613bb921bd4206365743ebe",
    (5, "control"): "89b5ffbb75725401a2c9bfffb8f02478f589d957d9b3147cf67598c982acaea0",
}


def sequence(k):
    return ARMS if k % 2 == 0 else ARMS[::-1]


def bill_for_writer(folder, k):
    ledger = lines(folder / "costs.jsonl")
    check(len(ledger) == 1, "Expected one writer request")
    row = ledger[0]
    check(row["run_id"] == RUN and row["model_id"] == WRITER and row["batch_index"] == k
          and row["image_id"] == f"k{k}-drafter-0" and math.isfinite(row["cost_usd"]) and row["cost_usd"] > 0,
          "Wrong writer or missing cost")
    tokens = {k: row[k] for k in ("input_tokens", "cached_input_tokens", "output_tokens")}
    check(all(type(v) is int and v >= 0 for v in tokens.values())
          and tokens["cached_input_tokens"] <= tokens["input_tokens"], "Invalid writer usage")
    return dict(drafter_cost_usd=round(row["cost_usd"], 9), **tokens)


def proposal(raw, path, k, arm, valid, reserved):
    try:
        files, removed, _ = start_empty.parse(raw, base_dir=BASE, reserved=reserved)
    except ValueError:
        ok = False
    else:
        ok = not validate_candidate(base_dir=BASE, files=files, removed=removed)
    check(ok is valid, "Proposal status does not match structural checks")
    if not ok:
        return {}
    check(digest(raw) == REVIEWED.get((k, arm)), f"Unreviewed rule at step {k}, {arm}")
    name, old, new = changes(BASE, path)
    check(old is None and not removed and files == {name: new}, "Scored proposal changed")
    d = json.loads(raw)
    question = seed_prompts(BASE)["user"]
    instructions = kg_label.brief_prompt(load_policy_markdown(path))[1]
    check(instructions == kg_label.task_with_rules(question, [d["rule"]]), "Unexpected judge prompt")
    return dict(node=d["title"], rule=d["summary"], text=d["rule"], polarity=d["polarity"])


def compare(truth, a, b):
    rows = []
    for model in ("panel", *PANEL):
        pair = paired(truth, a[model], b[model])
        check(pair["both_answered"] == len(truth), "Incomplete paired comparison")
        rows.append(dict(model=model, fixed=pair["fixed"], lost=pair["broken"], common=pair["both_answered"]))
    return rows


def scores(truth, samples):
    """Pool counts across disjoint batches, preserving each model and the panel."""
    result, predictions = {}, {}
    for arm in ("before", *ARMS):
        if samples.get(arm) is None:
            result[arm] = None
            continue
        votes, bill = samples[arm]
        check(Counter((v["image_id"], v["model_id"]) for v in votes)
              == Counter((i, m) for i in truth for m in PANEL), "Missing, duplicate or unexpected vote")
        rows, predictions[arm] = score_pass(truth, votes, bill, PANEL, True)
        if arm != "before":
            for row, delta in zip(rows, compare(truth, predictions["before"], predictions[arm])):
                row.update(delta)
        result[arm] = rows
    result["comparison"] = (compare(truth, predictions["control"], predictions["memory"])
                            if all(arm in predictions for arm in ARMS) else None)
    return result


def pooled(batches):
    """An invalid arm removes that batch from both sides of the paired summary."""
    all_truth = {}
    all_samples = {a: ([], []) for a in ("before", *ARMS)}
    for truth, samples in batches:
        if any(samples.get(a) is None for a in ARMS):
            continue
        check(not all_truth.keys() & truth.keys(), "Training images repeated")
        all_truth.update(truth)
        for arm, (votes, bill) in samples.items():
            all_samples[arm][0].extend(votes)
            all_samples[arm][1].extend(bill)
    return dict(n=len(all_truth), positives=sum(v == POS for v in all_truth.values()),
                negatives=sum(v == NEG for v in all_truth.values()),
                **(scores(all_truth, all_samples) if all_truth else {}))


class Pilot(ColdStart):
    """Load original training votes and messages only, without a validation pass."""
    def __init__(self, home):
        check((home / "cold" / "id").read_text().strip() == RUN, "Wrong source experiment")
        self.version = BASE
        self.folder = DATA / "experiments" / RUN
        self.root = home / "memory"
        design = read(self.root / "design.json")
        check(design["experiment_id"] == RUN and design["model"] == WRITER and
              design["orders"] == [[k, a, n] for k in STEPS for n, a in enumerate(sequence(k), 1)],
              "Changed writer or trial order")
        self.state = s = read(self.folder / "experiment.json")
        plan = study.load_split_plan(study.PLAN)
        check(s["experiment_id"] == RUN and s["run_number"] == 19 and s["status"] == "completed"
              and s["judge_models"] == list(PANEL) and s["judge_prompt"] == kg_label.BRIEF
              and s["drafter_model"] == WRITER and s["cold_start"] and s["current_version"] == BASE.name
              and s["base_version"] == BASE.name and s["splits"]["holdout_locked"]
              and not s["holdout"] and not s["benchmark"] and s["split_plan"]["development_only"]
              and plan["fingerprint"] == study.FINGERPRINT == s["split_plan"]["fingerprint"]
              and plan["leak_checks"]["sha256_disjoint"], "Invalid source experiment or data split")
        order = development_batches(plan, seed=42, batch_n=16, steps=5)
        self.batches = {k: order[k-1] for k in STEPS}
        allowed = {i for group in self.batches.values() for i in group}
        check(len(allowed) == 64 and allowed <= set(plan["fit_ids"])
              and not allowed.intersection(plan["gate_ids"]) and not allowed.intersection(plan["validation_ids"]),
              "Expected four disjoint training batches")
        self.records = {r.sample_id: r for r in iter_records(study.GENAI_PORTABLE_MANIFEST) if r.sample_id in allowed}
        self.hashes = {}
        for i, r in self.records.items():
            path = r.absolute_path.resolve()
            check(r.split == "dev_golden" and path.is_relative_to(REPO_ROOT)
                  and sha256(path.read_bytes()).hexdigest() == r.sha256, "Training file differs")
            self.hashes[i] = prepare_image_for_labeling(path).sha256
        self.truth = {i: r.sme_label for i, r in self.records.items()}
        check(len(set(self.hashes.values())) == 64 and Counter(self.truth.values()) == {POS: 30, NEG: 34},
              "Wrong training pool")

    def reading(self, rid, train, version):
        items = [r.sample_id for r in _mixed_order([self.records[i] for i in train])]
        votes, bill, info = collect(rid, set(train), self.hashes, prompt=kg_label.BRIEF,
                                    version=version, groups=[items[:10], items[10:]])
        check(not info["errors"], "Incomplete training pass")
        return votes, bill

    def arm(self, k, arm, train):
        from scripts.drafter_memory import messages_for

        folder = self.root / f"k{k}-{arm}"
        meta = read(folder / "receipt.json")
        version = f"Generative_AI.cold.k{k}.{arm}"
        rid = meta["run_id"]
        check(meta["iteration"] == k and meta["arm"] == arm and meta["model"] == WRITER
              and meta["order"] == 1 + sequence(k).index(arm) and type(meta["valid"]) is bool
              and math.isfinite(meta["seconds"]) and meta["seconds"] > 0
              and ((meta["valid"] and isinstance(rid, str) and is_valid_run_id(rid) and meta["version"] == version)
                   or (not meta["valid"] and rid is None)), "Wrong pilot receipt")
        transcript = read(folder / "agents" / f"k{k}-drafter.json")
        expected = messages_for(self.folder, k, arm == "memory")
        check(transcript["k"] == k and transcript["role"] == "drafter"
              and transcript["messages"] == strip_image_bytes(expected), "Writer input changed")
        rule = proposal(transcript["raw_response"], folder / "candidate", k, arm, meta["valid"], train)
        writer = bill_for_writer(folder, k)
        sample = self.reading(rid, train, version) if meta["valid"] else None
        judge = math.fsum(v["cost_usd"] for v in sample[1]) if sample else 0
        return dict(run_id=rid, **rule, order=meta["order"], seconds=meta["seconds"], valid=meta["valid"],
                    **writer, judge_cost_usd=round(judge, 9),
                    cost_usd=round(writer["drafter_cost_usd"] + judge, 9)), sample

    def batch(self, k):
        from scripts.drafter_memory import reinforcement

        c, train = self.state["cycles"][k], self.batches[k]
        check(c["k"] == k and c["train_ids"] == train and c["generator_before"] == BASE.name
              and c["status"] == "skipped", "Original training packet changed")
        truth = {i: self.truth[i] for i in train}
        samples = {"before": self.reading(c["train_run_id"], train, BASE.name)}
        context = self.writer_context(c, {}, set(train), samples["before"][0])
        suffix = reinforcement(self.folder, k)
        check(digest(suffix) == SUFFIXES.get(k), f"Unreviewed reinforcement at step {k}")
        step = dict(iteration=k, before_run_id=c["train_run_id"], positives=sum(y == POS for y in truth.values()),
                    negatives=sum(y == NEG for y in truth.values()), reinforcement=suffix, **context)
        for arm in ARMS:
            step[arm], samples[arm] = self.arm(k, arm, train)
        rows = scores(truth, samples)
        step.update(before=rows["before"], comparison=rows["comparison"])
        for arm in ARMS:
            step[arm]["rows"] = rows[arm]
        for key in ("cost_usd", "drafter_cost_usd", "judge_cost_usd"):
            step[key] = round(math.fsum(step[a][key] for a in ARMS), 9)
        return step, (truth, samples)

    def report(self):
        steps, batches = zip(*(self.batch(k) for k in STEPS))
        ids = [s[a]["run_id"] for s in steps for a in ARMS if s[a]["valid"]]
        original = {r["run_id"] for r in self.state["judge_requests"]}
        check(len(set(ids)) == len(ids) and not original.intersection(ids), "Reused judge pass")
        costs = {key: round(math.fsum(s[key] for s in steps), 9)
                 for key in ("cost_usd", "drafter_cost_usd", "judge_cost_usd")}
        by_arm = {
            a: {key: round(sum(s[a][key] for s in steps), 9)
                for key in (*costs, "input_tokens", "cached_input_tokens", "output_tokens")}
            for a in ARMS
        }
        return dict(schema="rush.drafter-memory/1", area="Generative_AI", n=len(self.truth), train_batch=16,
                    experiment_id=RUN, run_number=19, base_version=BASE.name, models=list(PANEL),
                    drafter_model=WRITER, judge_prompt=kg_label.BRIEF, steps=list(steps), totals=pooled(batches),
                    training_only=True, promoted=False, plan=study.FINGERPRINT, costs_by_arm=by_arm,
                    before_cost_usd=round(math.fsum(s["before"][0]["cost_usd"] for s in steps), 9), **costs)


def build(home):
    return Pilot(home).report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.directory), indent=2, allow_nan=False))
