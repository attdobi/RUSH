"""Rebuild the anchor study from private logs. No provider calls or raw examples."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.io_paths import DEFAULT_POLICY_GRAPH_DIR
from pipeline.manifest import load_policy_markdown
from scripts.anchor_packets import ARMS, LABELS, ORDERS, SOURCES, check_draft, packets
from scripts.build_apo_comparison import check, read
from scripts.build_kg_schedules import read_pass, scores
from scripts.build_repeatability import Audit, WRITER, writer_costs
from scripts.summarize_image_batching import digest


def summarize(rows):
    """Average quality only over complete matched triples, cost over every attempt."""
    check(len(rows) == len(SOURCES), "missing source")
    matched = []
    attempts = {key: [] for key in ARMS}
    for r in rows:
        check(tuple(a["key"] for a in r["arms"]) == ARMS, "arm order changed")
        for a in r["arms"]:
            billed = a["caught"] is not None
            check(billed == (a["false_alarms"] is not None) and (not billed or a["valid"]),
                  "unusable draft included")
            attempts[a["key"]].append(a)
        if all(a["caught"] is not None for a in r["arms"]):
            matched.append(r)
    def avg(group, field):
        return round(mean(a[field] for a in group), 7) if group else None

    out = []
    for i, key in enumerate(ARMS):
        tries = attempts[key]
        complete = [r["arms"][i] for r in matched]
        out.append(dict(key=key, label=LABELS[key], total=len(tries),
                        valid=sum(a["valid"] for a in tries), images_mean=avg(tries, "images"),
                        cost_mean=avg(tries, "uncached_usd"), recorded_mean=avg(tries, "cost_usd"),
                        caught=avg(complete, "caught"), false_alarms=avg(complete, "false_alarms")))
    return out, len(matched)


def signature(messages):
    return sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


class Study(Audit):
    def charge(self, key, path, tag, name):
        votes = self.new_pass(key, path, tag, name)
        self.passes[-1]["completed"] = len(votes)
        panel, *judges = scores(votes, self.truth)
        check(not any(j["unanswered"] for j in [panel, *judges]), "missing answer")
        return dict(caught=panel["caught"], false_alarms=panel["false_alarms"],
                    judges=judges, validation_run=self.passes[-1]["id"])

    def inputs(self, size, step, *, body_edits=False, hard_limit=2):
        c = self.states[size]["cycles"][step]
        training, audit = read_pass(self.data, c["train_run_id"], set(c["train_ids"]), self.hashes)
        check(not audit["errors"], "incomplete training majority")
        archived = read(self.folders[size] / "agents" / f"k{step}-drafter.json")["messages"]
        return packets(archived, c, root=ROOT, fit_ids=self.fit, protected_ids=self.gate | self.sealed,
                       train_votes=training, body_edits=body_edits, hard_limit=hard_limit)

    def body_check(self):
        path = self.directory / "body"
        design = read(path / "design.json")
        rows = []
        for size, step in SOURCES:
            spec = self.inputs(size, step, body_edits=True)["focused"]
            key = f"body-{size}-{step}"
            bill = read(path / (key + ".usage.json"))
            raw = (path / (key + ".response")).read_text()
            check(bill["key"] == key and bill["input_hash"] == design["hashes"][key] == signature(spec["messages"])
                  and bill["response_hash"] == sha256(raw.encode()).hexdigest(), "repair check changed")
            prices = writer_costs(bill["usage"])
            check(math.isclose(prices["cost_usd"], bill["cost_usd"], abs_tol=1e-6), "repair cost mismatch")
            check("body" in json.loads(raw)["files"][0] and spec["images"] == 4, "unexpected repair input")
            _, errors = check_draft(raw, base_dir=DEFAULT_POLICY_GRAPH_DIR, body_edits=True,
                                    reserved=self.fit | self.gate | self.sealed)
            rows.append(dict(run=self.states[size]["run_number"], step=step,
                             cost_usd=prices["cost_usd"], valid=not errors, issues=errors))
        check(len(list(path.glob("*.usage.json"))) == len(rows) and not list(path.glob("*.pass.json")),
              "unexpected additional billing")
        return dict(rows=rows, valid=sum(r["valid"] for r in rows), total=len(rows),
                    cost_usd=round(sum(r["cost_usd"] for r in rows), 7))

    def row(self, size, step, design):
        inputs = self.inputs(size, step)
        run = self.states[size]["run_number"]
        arms = []
        for mode, spec in inputs.items():
            key = f"trio-{size}-{step}-{mode}"
            messages = spec["messages"]
            bill = read(self.directory / (key + ".usage.json"))
            raw = (self.directory / (key + ".response")).read_text()
            check(bill["key"] == key and bill["input_hash"] == design["input_hashes"][key] == signature(messages)
                  and bill["response_hash"] == sha256(raw.encode()).hexdigest(), "draft input or output changed")
            costs = writer_costs(bill["usage"])
            costs.pop("new_draft_usd")  # The shared prefix here differs from the historical replay.
            check(math.isclose(costs["cost_usd"], bill["cost_usd"], abs_tol=1e-6), "writer cost mismatch")
            files, issues = check_draft(raw, base_dir=DEFAULT_POLICY_GRAPH_DIR,
                                        reserved=self.fit | self.gate | self.sealed)
            receipt = read(self.directory / (key + ".checked.json"))
            check(issues == receipt["issues"], "structural check changed")
            metrics = dict(caught=None, false_alarms=None)
            if issues:
                check(not (self.directory / (key + ".pass.json")).exists(), "invalid edit reached judges")
            else:
                path = self.directory / key
                original = {p.name: p.read_bytes() for p in DEFAULT_POLICY_GRAPH_DIR.iterdir() if p.is_file()}
                original.update({k: v.encode() for k, v in files.items()})
                check({p.name: p.read_bytes() for p in path.iterdir() if p.is_file()} == original
                      and receipt["sha"] == digest(load_policy_markdown(path)), "unexpected policy content")
                metrics = self.charge(key, path, "Generative_AI.focus." + key,
                                      f"Run {run} step {step} · {LABELS[mode]}")
            arms.append(dict(key=mode, label=LABELS[mode], images=spec["images"], correct=spec["correct"],
                             majority_errors=spec["majority_errors"], valid=not issues, issues=issues,
                             **metrics, **costs))
        return dict(run=run, step=step, arms=arms)


def build(directory, summary, detail):
    audit = Study(directory)
    design = read(directory / "design.json")
    order = [f"trio-{n}-{k}-{m}" for n, k in SOURCES for m in ORDERS[n, k]]
    check(design["writer"] == WRITER and design["order"] == order
          and {p.name for p in directory.glob("*.usage.json")} == {k + ".usage.json" for k in order},
          "unaccounted draft or wrong writer")
    audit.packets()
    controls = [audit.charge(f"unchanged-{i}", DEFAULT_POLICY_GRAPH_DIR, "v0.1",
                             f"Starting policy · reading {i}") for i in (1, 2)]
    rows = [audit.row(size, step, design) for size, step in SOURCES]
    body_check = audit.body_check()
    arms, matched = summarize(rows)
    check(len(set(audit.hashes.values())) == len(audit.hashes) == 280, "duplicate content")
    billed = audit.passes + audit.excluded
    ids = Counter(p["id"] for p in billed)
    check(max(ids.values()) == 1 and ids == Counter(read(p)["run_id"] for p in directory.glob("*.pass.json")),
          "missing or duplicate judging record")
    writers = sum(a["cost_usd"] for r in rows for a in r["arms"])
    judges = sum(p["cost_usd"] for p in billed)
    return dict(schema="rush.anchor-study/1", area="Generative_AI", plan=design["plan"],
                summary=summary, detail=detail, writer=WRITER, matched=matched, arms=arms, rows=rows,
                controls=controls, passes=billed, body_check=body_check,
                cost_usd=round(writers + judges + body_check["cost_usd"], 7),
                writer_usd=round(writers, 7), judges_usd=round(judges, 7))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--summary", default="")
    parser.add_argument("--detail", default="")
    args = parser.parse_args()
    print(json.dumps(build(args.directory, args.summary, args.detail), indent=2, allow_nan=False))
