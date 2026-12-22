"""Audit training against validation locally. Emit aggregate counts only.

Run from the repository root with
`python -m scripts.check_development_overlap --plan <development-plan.json>`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from pipeline.experiment.near_duplicates import dhash, hamming
from pipeline.io_paths import REPO_ROOT

DATA = Path("data/images/genai-classification")
MANIFEST = DATA / "manifests/combined_labels.portable.jsonl"


def audit(plan: dict, *, root: Path = REPO_ROOT) -> dict:
    """Read images only for the two development roles of a GenAI portable plan."""
    if (plan.get("development_only") is not True or plan.get("area") != "Generative_AI"
            or plan.get("pool_split") != "dev_golden" or plan.get("manifest") != str(MANIFEST)):
        raise ValueError("Expected a GenAI development-only plan using the portable manifest")
    fit, gate = plan["fit_ids"], plan["gate_ids"]
    wanted = set(fit) | set(gate)
    if not fit or not gate or len(wanted) != len(fit) + len(gate):
        raise ValueError("Training and validation must be nonempty with distinct IDs")

    # Resolve every requested row and verify its split before opening any image.
    rows = {}
    with (root / MANIFEST).open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] != "dev_golden" or row["sample_id"] not in wanted:
                continue
            if row["sample_id"] in rows or not row.get("source_sha256"):
                raise ValueError("Repeated development record or missing source hash")
            rows[row["sample_id"]] = row
    if rows.keys() != wanted:
        raise ValueError("Some requested IDs are missing from the development split")

    sample_root = (root / DATA / "sample").resolve()
    hashes = {}
    for item, row in rows.items():
        path = (root / row["repo_rel_path"]).resolve()
        if not path.is_relative_to(sample_root):
            raise ValueError("Image outside the portable sample directory")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != row["portable_sha256"] or actual != row["sha256"]:
            raise ValueError("Portable image differs from the manifest")
        hashes[item] = dhash(path)

    def breakdown(ids):
        counts = {}
        for item in ids:
            row = rows[item]
            counts.setdefault(row["dataset"], Counter())[row["label"]] += 1
        return {"n": len(ids), "labels": Counter(rows[i]["label"] for i in ids),
                "labels_by_source": counts}

    distances = Counter(hamming(hashes[a], hashes[b]) for a in fit for b in gate)
    return {
        "training": breakdown(fit),
        "validation": breakdown(gate),
        "pairs_compared": len(fit) * len(gate),
        "exact_pairs": sum(rows[a]["sha256"] == rows[b]["sha256"] for a in fit for b in gate),
        "source_hash_pairs": sum(rows[a]["source_sha256"] == rows[b]["source_sha256"]
                                 for a in fit for b in gate),
        "dhash": {
            "method": "64-bit horizontal dHash, 9x8 grayscale Lanczos, Hamming distance",
            "minimum_distance": min(distances),
            "pairs_at_most_5": sum(n for d, n in distances.items() if d <= 5),
            "pairs_at_most_8": sum(n for d, n in distances.items() if d <= 8),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    plan = json.loads(parser.parse_args().plan.read_text(encoding="utf-8"))
    print(json.dumps(audit(plan), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
