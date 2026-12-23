"""Frozen training (fit) / validation (gate) / benchmark (test) split plans shared by every policy arm.

Comparing a knowledge-graph policy with a decision-tree policy is only fair
when both arms see the same items in the same roles. A split plan freezes
three disjoint id lists for one (area, seed):

* ``fit``        — items the optimizer may learn from (the drafter sees them).
* ``gate``       — validation (the gate): items that accept or reject an edit (older code says "test").
* ``validation`` — the benchmark (test): locked items, scored once under the start and the final
  policy and never shown to a drafter, a gate or a growth step.

``fit`` and ``gate`` come from ``dev_golden``. ``validation`` comes from a
locked split: the manifest's ``validation`` split when it has one (MNIST),
otherwise ``holdout`` (the portable GenAI manifest). The gate list is drawn
with :func:`pipeline.experiment.partition_test_train`, so a plan with the
same seed and gate size reproduces the test partition the knowledge-graph
driver would have drawn on its own.

The plan is a small JSON file with a fingerprint over the three sorted id
lists; both drivers record that fingerprint so a comparison can prove its
arms used identical items.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "rush-split-plan/1"
POOL_SPLIT = "dev_golden"
LOCKED_SPLITS = ("validation", "holdout")
ROLES = ("fit", "gate", "validation")
# Reader-facing names of the roles; the plan's keys (fit_ids, gate_ids, validation_ids) stay.
ROLE_LABELS = {"fit": "training", "gate": "validation", "validation": "benchmark (test)"}


def _ids_hash(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def plan_fingerprint(plan: Mapping[str, Any]) -> str:
    """sha256 over the area, seed and the three sorted id lists."""
    blob = json.dumps(
        {
            "area": plan.get("area"),
            "seed": plan.get("seed"),
            "fit": sorted(plan.get("fit_ids") or []),
            "gate": sorted(plan.get("gate_ids") or []),
            "validation": sorted(plan.get("validation_ids") or []),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def stratified_sample(records: Sequence[Any], n: int, *, tag: str) -> list[str]:
    """Seeded, label-stratified draw of ``n`` sample ids from ``records``.

    Each class gets ``n / n_classes`` (the lexically-first classes absorb the
    remainder); a class that runs short is back-filled from the rest. Drawn
    from sample_id-sorted pools with one RNG per (tag, label), so any piece
    is reproducible on its own.
    """
    pool = sorted(records, key=lambda r: r.sample_id)
    if n < 0 or n > len(pool):
        raise ValueError(f"cannot draw {n} items from a pool of {len(pool)}")
    if n == 0:
        return []
    by_label: dict[str, list[str]] = defaultdict(list)
    for rec in pool:
        by_label[str(rec.sme_label)].append(rec.sample_id)
    labels = sorted(by_label)
    base, remainder = divmod(n, len(labels))
    picked: list[str] = []
    for idx, label in enumerate(labels):
        quota = min(base + (1 if idx < remainder else 0), len(by_label[label]))
        picked.extend(random.Random(f"{tag}:{label}").sample(by_label[label], quota))
    if len(picked) < n:
        taken = set(picked)
        leftover = [r.sample_id for r in pool if r.sample_id not in taken]
        picked.extend(random.Random(f"{tag}:backfill").sample(leftover, n - len(picked)))
    return sorted(picked)


def build_split_plan(
    records: Sequence[Any],
    *,
    area: str,
    seed: int,
    gate_n: int,
    fit_n: int | None = None,
    validation_n: int | None = None,
    validation_split: str | None = None,
    manifest: str | None = None,
    exclude_validation_ids: Iterable[str] = (),
    leak_checks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Draw a frozen plan from manifest ``records`` (``SampleRecord``-like).

    ``fit_n=None`` keeps every non-gate ``dev_golden`` item as the fit pool;
    ``validation_n=None`` keeps the whole locked split.
    ``exclude_validation_ids`` are locked items that must not be drawn (for
    example near-duplicates of the learning pool); ``leak_checks`` is stored
    on the plan as the record of what was checked.
    """
    from pipeline.experiment import partition_test_train

    gate_ids, rest_ids = partition_test_train(
        records, seed=seed, test_n=gate_n, pool_split=POOL_SPLIT
    )
    rest = set(rest_ids)
    rest_records = [r for r in records if r.sample_id in rest]
    if fit_n is None or fit_n >= len(rest_records):
        fit_ids = sorted(rest_ids)
    else:
        if fit_n < 1:
            raise ValueError(f"fit_n (the training pool size) must be >= 1, got {fit_n}")
        fit_ids = stratified_sample(rest_records, fit_n, tag=f"{seed}:fit")

    available = {r.split for r in records}
    chosen_split = validation_split or next(
        (s for s in LOCKED_SPLITS if s in available), None
    )
    if chosen_split is None:
        raise ValueError(
            "the manifest has no locked split to draw the benchmark (test) from "
            f"(looked for {', '.join(LOCKED_SPLITS)})"
        )
    if chosen_split not in LOCKED_SPLITS:
        raise ValueError(
            f"the benchmark (test) must come from a locked split ({', '.join(LOCKED_SPLITS)}); "
            f"got {chosen_split!r}"
        )
    excluded = {str(i) for i in exclude_validation_ids}
    locked = [
        r for r in records if r.split == chosen_split and r.sample_id not in excluded
    ]
    if not locked:
        raise ValueError(f"the manifest has no usable {chosen_split!r} items")
    if validation_n is None or validation_n >= len(locked):
        validation_ids = sorted(r.sample_id for r in locked)
    else:
        if validation_n < 1:
            raise ValueError(f"validation_n (the benchmark (test) size) must be >= 1, got {validation_n}")
        validation_ids = stratified_sample(locked, validation_n, tag=f"{seed}:validation")

    plan: dict[str, Any] = {
        "schema": SCHEMA,
        "area": area,
        "seed": int(seed),
        "manifest": manifest,
        "pool_split": POOL_SPLIT,
        "validation_split": chosen_split,
        "fit_ids": fit_ids,
        "gate_ids": sorted(gate_ids),
        "validation_ids": validation_ids,
        "counts": {
            "fit": len(fit_ids),
            "gate": len(gate_ids),
            "validation": len(validation_ids),
        },
    }
    if excluded:
        plan["excluded_validation_ids"] = sorted(excluded)
    if leak_checks:
        plan["leak_checks"] = dict(leak_checks)
    plan["fingerprint"] = plan_fingerprint(plan)
    validate_split_plan(plan, records)
    return plan


def extend_gate(
    base: Mapping[str, Any],
    records: Sequence[Any],
    *,
    gate_n: int,
    seed: int,
    manifest: str | None = None,
    leak_checks: Mapping[str, Any] | None = None,
    base_label: str | None = None,
) -> dict[str, Any]:
    """A bigger validation (gate) set on top of a frozen plan (2026-12-20).

    Keeps ``base``'s training (fit) ids, gate ids and benchmark
    (``validation_ids``) unchanged and adds ``gate_n - len(gate)`` gate items,
    label-stratified and seeded, from the ``dev_golden`` items the base plan
    does not use. Runs on the new plan then read the same training batches
    and the same benchmark as runs on the base plan, with every old gate
    item still in the gate, so the two gates compare pair by pair.
    """
    validate_split_plan(base, records)
    old_gate = [str(i) for i in base["gate_ids"]]
    extra_n = gate_n - len(old_gate)
    if extra_n < 1:
        raise ValueError(f"gate_n {gate_n} must exceed the base plan's gate ({len(old_gate)})")
    used = set(old_gate) | {str(i) for i in base["fit_ids"]}
    spare = [r for r in records if r.split == POOL_SPLIT and r.sample_id not in used]
    if extra_n > len(spare):
        raise ValueError(f"only {len(spare)} unused {POOL_SPLIT} items; cannot add {extra_n}")
    extra = stratified_sample(spare, extra_n, tag=f"{seed}:gate-extend")
    gate_ids = sorted(old_gate + extra)
    plan: dict[str, Any] = {
        "schema": SCHEMA,
        "area": base["area"],
        "seed": int(seed),
        "manifest": manifest if manifest is not None else base.get("manifest"),
        "pool_split": POOL_SPLIT,
        "validation_split": base["validation_split"],
        "fit_ids": list(base["fit_ids"]),
        "gate_ids": gate_ids,
        "validation_ids": list(base["validation_ids"]),
        "counts": {
            "fit": len(base["fit_ids"]),
            "gate": len(gate_ids),
            "validation": len(base["validation_ids"]),
        },
        "extends_gate_of": {"plan": base_label, "fingerprint": base.get("fingerprint"),
                            "n_gate_before": len(old_gate), "n_gate_added": len(extra)},
    }
    if base.get("excluded_validation_ids"):
        plan["excluded_validation_ids"] = list(base["excluded_validation_ids"])
    checks = dict(base.get("leak_checks") or {})
    checks.update(dict(leak_checks or {}))
    if checks:
        plan["leak_checks"] = checks
    plan["fingerprint"] = plan_fingerprint(plan)
    validate_split_plan(plan, records)
    return plan


def validate_split_plan(plan: Mapping[str, Any], records: Sequence[Any] | None = None) -> None:
    """Raise ``ValueError`` unless ``plan`` is well-formed and leak-free.

    Always checked: schema, non-empty roles, pairwise-disjoint roles, no
    duplicates, fingerprint. With ``records``: every id exists, fit and gate
    sit in ``dev_golden``, validation sits in the plan's locked split, and no
    two roles share a file (the same sha256 under two sample ids).
    """
    if plan.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} document: schema={plan.get('schema')!r}")
    lists = {role: list(plan.get(f"{role}_ids") or []) for role in ROLES}
    for role, ids in lists.items():
        if not ids:
            raise ValueError(f"split plan has no {role}_ids ({ROLE_LABELS[role]})")
        if len(set(ids)) != len(ids):
            raise ValueError(f"split plan repeats ids inside {role}_ids ({ROLE_LABELS[role]})")
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1 :]:
            overlap = set(lists[a]) & set(lists[b])
            if overlap:
                raise ValueError(
                    f"split plan leaks: {len(overlap)} id(s) in both {a}_ids ({ROLE_LABELS[a]}) and {b}_ids ({ROLE_LABELS[b]}) "
                    f"(first: {sorted(overlap)[0]})"
                )
    if plan.get("validation_split") not in LOCKED_SPLITS:
        raise ValueError(
            f"validation_split (the locked split the benchmark (test) is drawn from) must be one of {LOCKED_SPLITS}, got "
            f"{plan.get('validation_split')!r}"
        )
    if plan.get("fingerprint") and plan["fingerprint"] != plan_fingerprint(plan):
        raise ValueError("split plan fingerprint does not match its id lists")
    if records is None:
        return
    split_of = {r.sample_id: r.split for r in records}
    expected = {
        "fit": plan.get("pool_split") or POOL_SPLIT,
        "gate": plan.get("pool_split") or POOL_SPLIT,
        "validation": plan["validation_split"],
    }
    for role, ids in lists.items():
        for image_id in ids:
            if image_id not in split_of:
                raise ValueError(f"split plan {role}_ids ({ROLE_LABELS[role]}) id not in the manifest: {image_id}")
            if split_of[image_id] != expected[role]:
                raise ValueError(
                    f"split plan {role}_ids ({ROLE_LABELS[role]}) id {image_id} is in split "
                    f"{split_of[image_id]!r}, expected {expected[role]!r}"
                )
    sha_of = {r.sample_id: getattr(r, "sha256", "") for r in records}
    role_of_sha: dict[str, str] = {}
    for role, ids in lists.items():
        for image_id in ids:
            sha = sha_of.get(image_id) or ""
            if not sha:
                continue
            other = role_of_sha.setdefault(sha, role)
            if other != role:
                raise ValueError(
                    f"split plan leaks: the same file (sha256 {sha[:12]}) is in both "
                    f"{other}_ids ({ROLE_LABELS[other]}) and {role}_ids ({ROLE_LABELS[role]}) ({image_id})"
                )


def save_split_plan(plan: Mapping[str, Any], path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(plan), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return out


def load_split_plan(path: Path | str, records: Sequence[Any] | None = None, *,
                    score_benchmark: bool = False) -> dict[str, Any]:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if score_benchmark and plan.get("development_only"):
        raise ValueError("Development-only plan cannot score a benchmark during growth")
    validate_split_plan(plan, records)
    return plan


def development_batches(plan: Mapping[str, Any], *, batch_n: int, steps: int, seed: int,
                        first_n: int | None = None) -> list[list[str]]:
    """Partition one fixed permutation so 40-image steps pair 20-image steps.

    ``first_n`` gives the first step its own number of images.
    """
    if not plan.get("development_only") or seed != plan["seed"]:
        raise ValueError("Use the development plan's frozen seed")
    ids = sorted(plan["fit_ids"])
    first = batch_n if first_n is None else first_n
    if min(batch_n, first, steps) <= 0 or first + batch_n * (steps - 1) > len(ids):
        raise ValueError("Development schedule would repeat training examples")
    random.Random(f"{seed}:fixed-training-order").shuffle(ids)
    ends = [first + batch_n * i for i in range(steps)]
    return [ids[start:end] for start, end in zip([0, *ends], ends)]


def plan_summary(plan: Mapping[str, Any]) -> dict[str, Any]:
    """The compact record a driver stores in its experiment state."""
    return {
        "fingerprint": plan.get("fingerprint") or plan_fingerprint(plan),
        "area": plan.get("area"),
        "seed": plan.get("seed"),
        "pool_split": plan.get("pool_split"),
        "validation_split": plan.get("validation_split"),
        **({"development_only": True} if plan.get("development_only") else {}),
        "fit_n": len(plan.get("fit_ids") or []),
        "gate_n": len(plan.get("gate_ids") or []),
        "validation_n": len(plan.get("validation_ids") or []),
        "fit_ids_sha256": _ids_hash(plan.get("fit_ids") or []),
        "gate_ids_sha256": _ids_hash(plan.get("gate_ids") or []),
        "validation_ids_sha256": _ids_hash(plan.get("validation_ids") or []),
    }


__all__ = [
    "LOCKED_SPLITS",
    "POOL_SPLIT",
    "ROLES",
    "SCHEMA",
    "build_split_plan",
    "load_split_plan",
    "plan_fingerprint",
    "plan_summary",
    "save_split_plan",
    "stratified_sample",
    "validate_split_plan",
]
