"""Freeze nested training pools with one validation set from a local role archive.

Run as `python -m scripts.strict_role_plan --base PLAN --archive JSON --out-dir DIR`.
Keep inputs and outputs private. The archive contains the following fields.

* area matches the base development-only plan.
* manifests maps a version name to rows with sample_id, split, sha256,
  optional source_sha256 and a label only for current dev_golden rows.
  "current" is the version used by the base. Include protected identities
  and hashes without labels so that aliases can be excluded.
* roles contains one row per historical plan or non-dry experiment, including
  partial runs. Each row gives its manifest version in "manifest", fit_ids
  (training IDs across cycles), gate_ids (development test_ids), and optional
  after_freeze boolean. Later records check for new conflicts without changing
  the frozen draw. Include every prior role assignment, even on old versions.

No image files or predictions are required. The check cannot cover missing
history or detect near-duplicates. The original benchmark stays locked.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

from pipeline.experiment.split_plan import POOL_SPLIT, load_split_plan, plan_fingerprint, validate_split_plan


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identities(rows):
    result = {}
    for row in rows:
        key = row["sample_id"]
        file_hash = row["sha256"]
        source = row.get("source_sha256", file_hash)
        require(isinstance(key, str) and key and key not in result, "Duplicate or missing ID")
        require(all(isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h)
                    for h in (file_hash, source)), "Missing or invalid identity hash")
        result[key] = SimpleNamespace(sample_id=key, sha256=file_hash, source=source,
                                      split=row["split"], label=row.get("label"))
    return result


def build_plans(base, archive):
    """Return the 80/200 and 200/200 plans or reject an incomplete study."""
    require(base.get("development_only") is True and base.get("pool_split") == POOL_SPLIT
            and base.get("fingerprint") and base["area"] == archive["area"], "Wrong study")
    classes = {"Generative_AI": 2, "MNIST_Digits": 10}.get(base["area"])
    require(classes and archive["roles"], "Unknown area or missing history")
    versions = {name: identities(rows) for name, rows in archive["manifests"].items()}
    current = versions["current"]
    records = list(current.values())
    validate_split_plan(base, records)
    dev = {i for i, r in current.items() if r.split == POOL_SPLIT}
    labels = {current[i].label for i in dev}
    require(len(labels) == classes and all(isinstance(v, str) and v for v in labels),
            "Missing development classes")
    original_fit, original_gate = set(base["fit_ids"]), set(base["gate_ids"])
    require(len(original_fit) == 80 and len(original_gate) == 200, "Expected an 80/200 base")

    # A version can rename a source, reuse an ID or re-encode an image.
    by_hash = {}
    for i in dev:
        for digest in (current[i].source, current[i].sha256):
            require(by_hash.setdefault(digest, i) == i, "Duplicate development identity")

    def aliases(r):
        return {r.sample_id, by_hash.get(r.sha256), by_hash.get(r.source)} & dev

    eligible = dev.copy()
    for version in versions.values():
        for row in version.values():
            if row.split != POOL_SPLIT:
                eligible.difference_update(aliases(row))

    trained, validated = original_fit.copy(), original_gate.copy()
    later_fit, later_gate = set(), set()
    for role in archive["roles"]:
        version = versions.get(role["manifest"])
        later = role.get("after_freeze", False)
        require(version and type(later) is bool and role["gate_ids"], "Incomplete role history")
        fit, gate = (later_fit, later_gate) if later else (trained, validated)
        for key, destination in (("fit_ids", fit), ("gate_ids", gate)):
            require(isinstance(role[key], list), "Expected a role list")
            for i in role[key]:
                require(i in version and version[i].split == POOL_SPLIT, "Unknown or protected role")
                destination.update(aliases(version[i]))

    def rank(i):
        return sha256(f"{base['seed']}:strict-v1:{i}".encode()).hexdigest()

    # Retain eligible validation rows, then reuse prior validation before
    # drawing from unused examples. Preserve safe training rows in both sizes.
    selected_gate = set()
    for label in labels:
        choices = [i for i in eligible - trained if current[i].label == label]
        choices.sort(key=lambda i: (i not in original_gate, i not in validated, rank(i)))
        selected_gate.update(choices[:200 // classes])
    require(len(selected_gate) == 200, "Insufficient clean validation capacity")
    allowed = eligible - validated - selected_gate
    ranked = [sorted((i for i in allowed if current[i].label == label),
                     key=lambda i: (i not in original_fit, i in trained, rank(i)))
              for label in labels]
    require(min(map(len, ranked)) >= 200 // classes, "Insufficient balanced training capacity")
    details = dict(base=base["fingerprint"], id_and_source_history=True, sha256_disjoint=True,
                   retained_gate=len(selected_gate & original_gate), protected_role_overlap=0,
                   retained_original_fit=len(original_fit & allowed), historical_gate_in_fit=0,
                   historical_fit_in_gate=0)
    outputs = {}
    for n in (80, 200):
        selected_fit = {i for group in ranked for i in group[:n // classes]}
        require(original_fit & allowed <= selected_fit, "Could not retain safe original training")
        require(not (selected_fit & later_gate or selected_gate & later_fit), "Post-freeze role reversal")
        plan = dict(base, fit_ids=sorted(selected_fit), gate_ids=sorted(selected_gate),
                    counts=dict(fit=n, gate=200, validation=len(base["validation_ids"])),
                    leak_checks=details.copy())
        plan["fingerprint"] = plan_fingerprint(plan)
        validate_split_plan(plan, records)
        outputs[n] = plan
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    plans = build_plans(load_split_plan(args.base), json.loads(args.archive.read_text(encoding="utf-8")))
    # Require a new directory. A previous freeze is never overwritten.
    args.out_dir.mkdir(mode=0o700)
    for n, plan in plans.items():
        with (args.out_dir / f"fit{n}-gate200.json").open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, sort_keys=True, indent=1)
            stream.write("\n")
        print(n, plan["fingerprint"], plan["leak_checks"])


if __name__ == "__main__":
    main()
