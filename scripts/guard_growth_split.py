"""Build a local GenAI pilot split that respects earlier training and gate roles."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from pipeline.experiment.split_plan import (plan_fingerprint, save_split_plan,
                                             stratified_sample, validate_split_plan)
from pipeline.manifest import load_records


def history(roots):
    fit, gate, seen = set(), set(), set()
    for root in roots:
        for source in sorted(root.rglob("experiment.json")):
            d = json.loads(source.read_text())
            if d.get("area") != "Generative_AI" or d.get("dry_run"):
                continue
            seen.add(d["experiment_id"])
            for cycle in d["cycles"]:
                fit.update(cycle.get("train_ids", []))
            gate.update(d["splits"]["test_ids"])
    if not seen or not fit or not gate:
        raise ValueError("Missing training or validation history")
    return fit, gate, len(seen)


def guarded(base, records, trained, validated, *, fit_n=80, gate_n=200):
    validate_split_plan(base, records)
    old_fit, old_gate, bench = (set(base[k + "_ids"]) for k in ("fit", "gate", "validation"))
    if base["area"] != "Generative_AI" or bench & (trained | validated):
        raise ValueError("Wrong area or benchmark touched during development")
    if fit_n % 2 or gate_n % 2:
        raise ValueError("Use even role sizes for this binary pilot")
    by_id = {r.sample_id: r for r in records}
    if any(not r.sha256 for r in records if r.split == "dev_golden" or r.sample_id in bench):
        raise ValueError("Missing content hash for a development or pilot image")

    def aliases(ids):
        sha = {by_id[i].sha256 for i in ids if i in by_id and by_id[i].sha256}
        return set(ids) | {r.sample_id for r in records if r.sha256 in sha}

    avoid_fit = aliases(validated | old_gate)
    avoid_gate = aliases(trained | old_fit)
    if bench & (avoid_fit | avoid_gate):
        raise ValueError("A benchmark file occurred in development")
    fit = stratified_sample([r for r in records if r.sample_id in old_fit - avoid_fit],
                            fit_n, tag="guarded:fit")
    # Retain eligible gate examples. Replace former training examples from
    # unused development data of the same class in a deterministic order.
    gate = set(old_gate) - avoid_gate
    unused = [r for r in records if r.split == "dev_golden" and r.sample_id not in
              (avoid_gate | validated | old_gate | old_fit)]
    labels = {by_id[i].sme_label for i in old_fit | old_gate}
    if len(labels) != 2:
        raise ValueError("Expected two classes")
    for label in sorted(labels):
        n = gate_n // 2 - sum(by_id[i].sme_label == label for i in gate)
        gate.update(stratified_sample([r for r in unused if r.sme_label == label],
                                      n, tag="guarded:gate"))
    if (set(fit) & avoid_fit or gate & avoid_gate or len(gate) != gate_n or
            set(Counter(by_id[i].sme_label for i in fit).values()) != {fit_n // 2}):
        raise ValueError("Unbalanced plan or a role changed across runs")
    audit = {"historical_fit_in_old_gate": len(trained & old_gate),
             "historical_gate_in_old_fit": len(validated & old_fit),
             "historical_fit_in_gate": len(trained & gate),
             "historical_gate_in_fit": len(validated & set(fit)),
             "historical_development_in_benchmark": len(bench & (trained | validated))}
    plan = {k: base[k] for k in ("schema", "area", "seed", "manifest", "pool_split",
                                  "validation_split", "validation_ids")}
    plan.update(development_only=True, fit_ids=sorted(fit), gate_ids=sorted(gate),
                counts={"fit": len(fit), "gate": len(gate), "validation": len(bench)},
                leak_checks={"sha256_disjoint": True, "history": audit})
    plan["fingerprint"] = plan_fingerprint(plan)
    validate_split_plan(plan, records)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Use a new file for each frozen plan")
    base = json.loads(args.base.read_text())
    records = load_records(Path(base["manifest"]))
    train, validation, n = history(args.data)
    plan = guarded(base, records, train, validation)
    plan["leak_checks"]["history"]["runs"] = n
    save_split_plan(plan, args.out)
    print(plan["counts"], plan["leak_checks"], plan["fingerprint"])


if __name__ == "__main__":
    main()
