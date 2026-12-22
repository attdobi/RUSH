"""Read a private, training-only grouping of examples for the GenAI graph writer."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

SCHEMA = "rush.focused-training/1"


def load_schedule(path: Path, plan: dict, *, steps: int, batch_n: int) -> tuple[list[dict], str]:
    """A schedule permutes the fit pool. It cannot introduce labels, instructions or extra images."""
    data = path.read_bytes()
    doc = json.loads(data)
    if (not plan.get("development_only") or plan.get("area") != "Generative_AI"
            or not isinstance(doc, dict) or set(doc) != {"schema", "split", "batches"}
            or doc["schema"] != SCHEMA or not plan.get("fingerprint")
            or doc["split"] != plan["fingerprint"]):
        raise ValueError("The focused schedule needs its original GenAI development plan")
    fit = set(plan["fit_ids"])
    if fit.intersection(plan["gate_ids"]) or fit.intersection(plan["validation_ids"]):
        raise ValueError("Training overlaps evaluation")
    groups = doc["batches"]
    if not isinstance(groups, list) or len(groups) != steps or steps * batch_n != len(fit):
        raise ValueError("Focused batches must cover the training pool exactly once")
    remaining = fit.copy()
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"train_ids", "targets", "controls"}:
            raise ValueError("Expected training IDs, targets and controls")
        for ids in group.values():
            if (not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids)
                    or len(ids) != len(set(ids))):
                raise ValueError("Each list must contain distinct training IDs")
        batch, targets, controls = (set(group[k]) for k in ("train_ids", "targets", "controls"))
        if len(batch) != batch_n or not batch <= remaining:
            raise ValueError("Repeated or non-training example in a focused batch")
        if targets & controls or not (targets | controls) <= batch:
            raise ValueError("Targets and controls must be separate and in their own training batch")
        remaining.difference_update(batch)
    return groups, sha256(data).hexdigest()
