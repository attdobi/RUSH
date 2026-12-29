#!/usr/bin/env python3
"""Run one seeded, numbered policy optimization study.

Choose the judge panel, initialize the generator (the policy prompt at
k=0), then run k_max cycles of

    label N seeded train images  ->  prioritize panel errors
    ->  draft and screen one proposed rule
    ->  evaluate candidate on the FIXED seeded validation (gate) partition
    ->  default gate: recall and false positive rate with paired checks
        (legacy offline fixtures can also simulate a reviewer)
    ->  accept: the candidate becomes the next policy-graph version, and all
        images are read again under it before a later rule is checked
        skip:   the proposal is archived, the version stays

while recording accuracy / F1 / precision / recall / FPR / FNR — per judge
AND for the system of judges, on training and validation (gate) — at every cycle, plus every
gate decision (for later SME review = RLHF data for the critic agent).

Live runs use a frozen split plan. Only development items enter training and
validation. The benchmark stays locked during growth. Development-only plans
refuse any benchmark readout.

Everything a fresh clone needs lives in data/experiments/<id>/; the Postgres
rush schema mirrors it best-effort for cross-experiment analysis.

Examples
--------

Offline dry run (no network, deterministic fake judges — exercises the whole
loop shape; fake labels are policy-independent so every gate skips)::

    python scripts/run_experiment.py --area MNIST_Digits \
        --models openai/gpt-6-luna-low,google/gemini-3.5-flash-lite,anthropic/claude-haiku-5-5-low \
        --policy-version v0.0 --seed 42 --k-max 2 --batch-n 8 --test-n 20

Live growth starts from the task question alone. A frozen split plan fixes
the training, validation and benchmark roles. Earlier versions are available
only for explicitly selected offline comparisons. Dry runs default to v0.0.

Live crank (spends money)::

    python scripts/run_experiment.py --area MNIST_Digits \
        --models openai/gpt-6-luna-low,google/gemini-3.5-flash-lite,anthropic/claude-haiku-5-5-low \
        --split-plan path/to/frozen-plan.json --k-max 5 --batch-n 40 \
        --live --allow-spend --concurrency 4
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline import rule_focus  # noqa: E402
from pipeline.draft_validation import ERROR_HINTS, validate_candidate  # noqa: E402
from pipeline.experiment import (  # noqa: E402
    focused_training, graph_themes, judge_pass, rule_clusters, rule_pool, rule_writer,
)
from pipeline.experiment import store as exp_store  # noqa: E402
from pipeline.experiment.spend import UsageLog, graph_spend, own_usage  # noqa: E402
from pipeline.io_paths import (  # noqa: E402
    MNIST_SAMPLE_MANIFEST,
    genai_manifest_default,
    mint_run_id,
)
from pipeline.labeling.image_prep import prepare_image  # noqa: E402
from pipeline.manifest import SampleRecord, load_records, select_samples  # noqa: E402
from pipeline.policy_diff import (  # noqa: E402
    DRAFT_RETRIES,
    _call_chat_with_retries,
    _proposal_from_llm_json,
    call_and_parse_with_reask,
    _version_dir,
    accept_proposal,
    candidate_contents,
    get_proposal,
    propose_diff,
    reject_proposal,
)
from pipeline.providers import anthropic_files, decisions, kg_label, retries  # noqa: E402
from pipeline.providers.registry import local_reasoning_default, own_card_on_record  # noqa: E402
from pipeline.runner import DEFAULT_PROMPT_VERSION, reads_alone  # noqa: E402
from pipeline.scoring.tasks import ScoringTask, task_for_area  # noqa: E402
from pipeline.stored_answers import given_up, in_words  # noqa: E402
from pipeline.tree import question_pool  # noqa: E402
from pipeline.web.demo_area import (  # noqa: E402
    DEFAULT_POLICY_AREA, DIGIT_IMAGE_AREAS, FLAG_POLICY_AREA, MNIST_POLICY_AREA,
)
from scripts import upload_photos  # noqa: E402

CHILD = "scripts/run_bulk_labeling.py"
# Replies the drafter may give before one draft counts as failed for its format or wording.
DRAFT_REPLIES = 3

# The judge passes that run now. Small ones run side by side.
_CHILDREN: list[subprocess.Popen] = []
_STOP_REQUESTED = False
# Comma-separated judge ids labeling under the compressed policy render;
# set once in main() and appended to every child argv (see _run_child).
_COMPRESSED_MODELS_ARG: str = ""
_BATCH_SIZE_FOR_ARG: str = ""
_ANTHROPIC_PROMPT_CACHE = "on"
# Cross-run label cache for ordinary live reads. Rechecking a changed
# decision requires fresh votes on both sides of the comparison.
_LABEL_CACHE_ARG: bool = False


def _forward_signal(signum: int, _frame: object) -> None:  # pragma: no cover - signal path
    """Stop the in-flight children and let the loop finalize state as 'stopped'."""
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    retries.stopping.set()
    children = [child for child in list(_CHILDREN) if child.poll() is None]
    for child in children:
        child.terminate()
    for child in children:
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()


def _python() -> str:
    venv = ROOT / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def _last_json_object(text: str) -> dict | None:
    depth = 0
    start = None
    last: dict | None = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    last = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    pass
    return last


def _run_dir(run_id: str) -> Path:
    return ROOT / "data" / "runs" / run_id


def _votes_by_image(run_id: str, image_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """One pass's votes for each image, with an empty list where every call failed."""
    out: dict[str, list[dict[str, Any]]] = {i: [] for i in image_ids}
    for vote in exp.load_votes(_run_dir(run_id)):
        if vote.get("image_id") in out:
            out[vote["image_id"]].append(vote)
    return out


def _run_manifest(run_id: str) -> dict:
    path = _run_dir(run_id) / "run_manifest.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _run_cost(run_id: str) -> float:
    """Include paid failures and preserve recorded spend if a child was interrupted."""
    manifest = _run_manifest(run_id)
    amount = (manifest.get("cost") or {}).get("total_cost_usd")
    if amount is None:
        amount = ((manifest.get("per_model_timing") or {}).get("total") or {}).get("total_cost_usd")
    if amount is None or not manifest.get("finished_at"):
        amount = max(amount or 0, _sum_jsonl_cost(_run_dir(run_id) / "costs.jsonl"))
    return round(float(amount), 6)


def _request_record(run_id: str, label: str) -> dict | None:
    """Only aggregate provider evidence, scoped to one pass. No per-image records."""
    cost = _run_manifest(run_id).get("cost") or {}
    keys = ("physical_requests", "request_size_histogram", "unverified_request_groups",
            "total_cached_input_tokens", "total_cache_write_tokens", "total_cost_usd",
            "priced_images", "images")
    models = {m: {k: row.get(k) for k in keys}
              for m, row in (cost.get("per_model") or {}).items()
              if "request_size_histogram" in row}
    if models:
        return {"run_id": run_id, "label": label, "models": models}
    return None


class ExperimentStopped(Exception):
    """Operator stop. ``run_id`` carries a terminated child's run for cost capture."""

    def __init__(self, label: str, run_id: str | None = None):
        super().__init__(label)
        self.run_id = run_id


class LabelPassFailed(RuntimeError):
    """A failed pass may still contain chargeable usage."""

    def __init__(self, message: str, run_id: str):
        super().__init__(message)
        self.run_id = run_id


class CostCapReached(ExperimentStopped):
    """The run's own spend cap. Finished steps stand and the run ends ``stopped``."""


class BillingRefused(ExperimentStopped):
    """A provider refused for money or access (out of credit, billing off, bad
    key). Stops the whole run at once, like an operator stop, so no further
    paid call is made; the run ends ``stopped`` with ``stop_reason``
    ``billing_refusal`` and exit code 4."""

    def __init__(self, label: str, detail: str, run_id: str | None = None):
        super().__init__(label, run_id=run_id)
        self.detail = detail


def _raise_if_billing(exc: BaseException, label: str) -> None:
    """Turn an agent call's billing refusal into a run stop."""
    from pipeline.providers.base import is_billing_refusal

    if is_billing_refusal(exc):
        if _STOP_REQUESTED:  # Its wait for credit ended because the run was stopped.
            raise ExperimentStopped(label) from exc
        raise BillingRefused(label, f"{type(exc).__name__}: {exc}"[:300]) from exc


def _count_jsonl_lines(path: Path) -> int:
    try:
        with path.open("rb") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0


def _sum_jsonl_cost(path: Path) -> float:
    total = 0.0
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    total += float(json.loads(line).get("cost_usd") or 0.0)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
    except OSError:
        return 0.0
    return total


def original_gate_groups(
    records: list[SampleRecord], gate_ids: list[str], flipped_ids: list[str],
) -> list[list[str]]:
    """Select complete mixed groups of ten from the original gate pass.

    Order the full gate before selecting any groups. The worker reorders the
    subset by the same stable hash, so even the position in each call stays
    fixed. Use its actual tail balancing (21 images become 10, 9 and 2).
    """
    from pipeline.runner import _chunked, _mixed_order

    gate = set(gate_ids)
    changed = set(flipped_ids)
    if not gate or len(gate) != len(gate_ids) or not changed <= gate or len(changed) != len(flipped_ids):
        raise ValueError("Expected unique gate IDs and a unique subset of changed IDs")
    selected = select_samples(records, sample_ids=gate_ids)
    if (len(selected) != len(gate) or {r.sample_id for r in selected} != gate
            or any(r.split != "dev_golden" for r in selected)):
        raise ValueError("Each gate ID must occur exactly once and belong to development")
    ordered = _mixed_order(selected)
    groups = [[r.sample_id for r in block] for block in _chunked(ordered, 10)]
    return [group for group in groups if changed.intersection(group)]


def _original_group_counts(
    groups: list[list[str]], *, flips: int, judges: int, repeats: int,
) -> dict[str, Any]:
    """Scheduled overhead across both policies, before any provider retries."""
    sizes = [len(group) for group in groups]
    per_pass = sum(sizes)
    readings = 2 * judges * repeats
    return {
        "grouping": "original_mixed",
        "original_group_sizes": sizes,
        "scored_images": flips,
        "images_per_pass": per_pass,
        "context_images_per_pass": per_pass - flips,
        "extra_scheduled_judgments": readings * (per_pass - flips),
        "extra_scheduled_requests": readings * (len(groups) - (flips + 9) // 10),
    }


def reask_flipped_gate(
    comparison: dict[str, Any],
    reask_ids: list[str],
    *,
    repeats: int,
    votes_before: list[dict[str, Any]],
    votes_after: list[dict[str, Any]],
    read: Callable[[str, int], dict[str, Any]],
    compare: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]],
    summed: Callable[[list[list[dict[str, Any]]], list[list[dict[str, Any]]]], dict[str, Any]] | None = None,
    run_all: Callable[[Sequence[Callable[[], Any]]], list[Any]] = lambda calls: [call() for call in calls],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Re-read the flipped gate images ``repeats`` more times under the current
    (``read("current", n)``) and candidate (``read("candidate", n)``) versions,
    take each judge's majority over all readings, and compare again.

    With ``summed`` (:func:`exp.summed_comparison`, ``--sum-readings``) there is
    no majority. It adds up the right answers of all readings of each side, and
    the vote lists stay as they were.

    ``read`` returns ``{run_id, votes, cost_usd, errored_calls}``. ``run_all``
    makes these calls, one after another unless the caller runs them side by
    side. Returns the new comparison, both vote lists as counted and the
    cycle's ``gate_reask`` record.
    """
    first_flips = comparison.get("flips") or {}
    again: dict[str, list[list[dict[str, Any]]]] = {"current": [], "candidate": []}
    runs: list[dict[str, Any]] = []
    asked = [(side, r + 1) for r in range(1, repeats + 1) for side in again]
    for (side, reading), got in zip(asked, run_all([partial(read, *one) for one in asked])):
        again[side].append(got["votes"])
        runs.append({"side": side, "reading": reading, "run_id": got["run_id"],
                     "errored_calls": got.get("errored_calls") or 0,
                     "cost_usd": round(float(got.get("cost_usd") or 0.0), 6)})
    if summed is None:
        votes_before = exp.majority_over_readings(votes_before, again["current"], reask_ids)
        votes_after = exp.majority_over_readings(votes_after, again["candidate"], reask_ids)
        new = compare(votes_before, votes_after)
    else:
        new = summed([votes_before, *again["current"]], [votes_after, *again["candidate"]])
    after_flips = new.get("flips") or {}
    record = {
        "repeats": repeats,
        "counts": "majority" if summed is None else "sum",
        "ids": list(reask_ids),
        "first_reading": {key: first_flips.get(key) for key in ("good", "bad", "sign_p")},
        "after_reask": {key: after_flips[key] for key in exp.FLIP_TOTALS if key in after_flips},
        "runs": runs,
        "cost_usd": round(sum(run["cost_usd"] for run in runs), 6),
    }
    return new, votes_before, votes_after, record


def with_further_tries(one_pass: Callable[[], dict], *, pauses: Sequence[float],
                       note: Callable[[str], None]) -> dict:
    """Run a judge pass, and once more after each pause if it failed.

    A lost connection or a busy provider must not end a run of some hours. A
    stop or a refusal for money is no failure of the pass and goes on at once.
    """
    for pause in pauses:
        try:
            return one_pass()
        except LabelPassFailed as exc:
            note(f"a judge pass failed and starts again in {pause} seconds: {exc}"[:400])
            judge_pass.wait(pause, stopped=lambda: _STOP_REQUESTED)
    return one_pass()


def _run_child(
    *,
    models: list[str],
    area: str,
    sample_ids: list[str],
    manifest: Path,
    concurrency: int,
    batch_size: int,
    live: bool,
    policy_version: str,
    policy_dir: Path | None = None,
    policy_label: str | None = None,
    allow_holdout: bool = False,
    bypass_label_cache: bool = False,
    batch_order: str | None = None,
    judge_prompt: str = DEFAULT_PROMPT_VERSION,
    stored_answers: Sequence[Path] = (),
    label: str,
    on_progress: Callable[[int, int, float], None] | None = None,
    run_id: str | None = None,
) -> dict:
    """One scoped labeling run (a training mini-batch or a gate/benchmark eval).

    The child's run id is pre-minted here so its ``label_votes.jsonl`` can be
    watched WHILE it labels; ``on_progress(done, expected, cost_usd)`` fires
    whenever the completed-call count moves (the web status line shows it).
    """
    child_run_id = run_id or mint_run_id()
    listed = judge_pass.Listed(sample_ids)
    argv = [
        _python(), "-u", CHILD,
        "--area", area,
        "--models", ",".join(models),
        "--policy-version", policy_version,
        "--manifest", str(manifest),
        "--sample-ids", listed.argument,
        "--concurrency", str(concurrency),
        "--batch-size", str(batch_size),
        "--run-id", child_run_id,
    ]
    if batch_order is not None:
        argv += ["--batch-order", batch_order]
    if judge_prompt != DEFAULT_PROMPT_VERSION:
        argv += ["--prompt-version", judge_prompt]
    if policy_dir is not None:
        argv += [
            "--policy-dir", str(policy_dir),
            "--policy-graph-version-label", str(policy_label),
        ]
    for path in stored_answers:
        argv += ["--stored-answers", str(path)]
    if live:
        argv += ["--live", "--allow-spend"]
    if allow_holdout:
        argv += ["--allow-holdout"]
    if _BATCH_SIZE_FOR_ARG:
        # Images per call per judge (2026-12-20): Gemini 3.1 Flash-Lite reads
        # worse with more images in a call, Luna better.
        argv += ["--batch-size-for", _BATCH_SIZE_FOR_ARG]
    if _COMPRESSED_MODELS_ARG:
        # Per-judge policy render (policy-rendering × judge-scale axis): the
        # flagged judges label under the deterministic digest in EVERY child
        # pass — train, candidate eval, holdout, benchmark — so a run's
        # render assignment is constant end to end.
        argv += ["--compressed-models", _COMPRESSED_MODELS_ARG]
    if _LABEL_CACHE_ARG and live and not bypass_label_cache:
        # Live-only by contract: dry children must never touch Postgres.
        argv += ["--label-cache"]

    # A stop requested during a non-child phase (drafter/gate/scoring) must
    # not launch — and pay for — the next labeling run.
    if _STOP_REQUESTED:
        raise ExperimentStopped(label)

    print(f"[experiment] {label}: {len(sample_ids)} images x {len(models)} judges", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        argv, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "RUSH_ANTHROPIC_PROMPT_CACHE": _ANTHROPIC_PROMPT_CACHE},
    )
    _CHILDREN.append(proc)
    if _STOP_REQUESTED:  # The stop came while this child was starting.
        proc.terminate()
    # Reader threads keep the pipes drained (a chatty child must never block
    # on a full pipe buffer) while the main thread polls vote-file growth.
    captured: dict[str, str] = {"out": "", "err": ""}

    def _drain(stream: Any, key: str) -> None:
        try:
            captured[key] = stream.read() or ""
        except Exception:  # noqa: BLE001 - a broken pipe just ends capture
            pass

    readers = [
        threading.Thread(target=_drain, args=(proc.stdout, "out"), daemon=True),
        threading.Thread(target=_drain, args=(proc.stderr, "err"), daemon=True),
    ]
    for reader in readers:
        reader.start()
    expected_calls = len(sample_ids) * len(models)
    votes_path = _run_dir(child_run_id) / "label_votes.jsonl"
    last_done = -1
    try:
        while True:
            try:
                proc.wait(timeout=2.0)
                break
            except subprocess.TimeoutExpired:
                pass
            if on_progress is not None:
                done = _count_jsonl_lines(votes_path)
                if done != last_done:
                    last_done = done
                    try:
                        on_progress(done, expected_calls, _sum_jsonl_cost(votes_path))
                    except Exception:  # noqa: BLE001 - progress is cosmetic
                        pass
        for reader in readers:
            reader.join(timeout=10)
    finally:
        _CHILDREN.remove(proc)
    stdout, stderr = captured["out"], captured["err"]
    if _STOP_REQUESTED:
        # Surface the terminated child's run id so its partial spend still
        # lands in the experiment's cost total.
        partial = _last_json_object(stdout) or {}
        raise ExperimentStopped(label, run_id=partial.get("run_id") or child_run_id)
    refusals = judge_pass.billing_refusals(votes_path.parent)
    if refusals:
        raise BillingRefused(label, f"{len(refusals)} refusal(s), first {refusals[0]}",
                             run_id=child_run_id)
    payload = _last_json_object(stdout)
    if payload is None or not payload.get("run_id"):
        sys.stderr.write(stdout[-1500:] + "\n" + stderr[-1500:] + "\n")
        raise LabelPassFailed(
            f"[experiment] child '{label}' produced no run payload (exit {proc.returncode})",
            child_run_id,
        )
    if payload.get("fatal_error"):
        raise LabelPassFailed(
            f"[experiment] child '{label}' failed fatally: {payload['fatal_error']}",
            child_run_id,
        )
    payload["_wall_s"] = round(time.monotonic() - t0, 1)
    return payload


def _gen_id(area: str, version: str) -> str:
    """The policy_graph_version convention used across the repo/store."""
    return f"{area}.{version}" if area != DEFAULT_POLICY_AREA else version


def _text_call_cost(model_id: str, usage_rows: list[dict[str, Any]]) -> float:
    from pipeline.providers.pricing import compute_call_cost

    total = 0.0
    for row in usage_rows:
        cost = compute_call_cost(
            row.get("model_id") or model_id,
            row.get("input_tokens"),
            row.get("output_tokens"),
            image_count=0,
            cached_input_tokens=row.get("cached_input_tokens"),
            cache_creation_input_tokens=row.get("cache_creation_input_tokens"),
        )
        total += cost or 0.0
    return round(total, 6)


def _sum_usage_field(usage_rows: list[dict[str, Any]], field: str) -> int | None:
    """Sum a token field across agent usage rows; None when never reported."""
    values = [row.get(field) for row in usage_rows if row.get(field) is not None]
    if not values:
        return None
    return int(sum(int(v) for v in values))


def _append_agent_cost(
    exp_dir: Path, *, experiment_id: str, k: int, role: str, model_id: str,
    usage_rows: list[dict[str, Any]],
) -> None:
    """Ledger drafter/gate text-call spend (the chat stack only logs it)."""
    from pipeline.scoring.cost_ledger import build_cost_row

    path = exp_dir / "costs.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        for idx, row in enumerate(usage_rows):
            ledger = build_cost_row(
                run_id=experiment_id,
                batch_index=k,
                image_id=f"k{k}-{role}-{idx}",
                model_id=row.get("model_id") or model_id,
                input_tokens=row.get("input_tokens"),
                output_tokens=row.get("output_tokens"),
                recorded_at=exp.utcnow_iso(),
                image_count=0,
                cached_input_tokens=row.get("cached_input_tokens"),
                cache_creation_input_tokens=row.get("cache_creation_input_tokens"),
            )
            ledger["reasoning_effort"] = row.get("reasoning_effort")
            fh.write(json.dumps(ledger, sort_keys=True) + "\n")


def _draft_repairs(errors: list[str]) -> list[str]:
    """Trusted suggestions only. Never send text from a rejected file back as feedback."""
    return [rule_focus.REPAIR if code == "single_rule" else ERROR_HINTS[code] for code in errors]


def _load_misalignment(run_id: str) -> list[dict[str, Any]]:
    path = _run_dir(run_id) / "scoring" / "misalignment.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("records", [])


def _load_anchor_images(anchors: list[dict[str, Any]], *, train_ids: list[str],
                        root: Path) -> list[dict[str, Any]]:
    """Require every selected training image or stop before calling the drafter."""
    allowed = set(train_ids)
    images = []
    for anchor in anchors:
        if anchor.get("image_id") not in allowed:
            raise ValueError("Drafter anchor outside the current training batch")
        rel = anchor.get("repo_rel_path")
        if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError("Missing or invalid training image path for visual drafting")
        try:
            prepared = prepare_image(root / rel)
        except Exception:
            raise ValueError("A selected training image could not be prepared for visual drafting") from None
        images.append({"image_id": anchor["image_id"], "sme_truth": anchor["sme_truth"],
                       "mime_type": prepared.mime_type, "b64": prepared.to_base64()})
    return images


def _persist_agent_exchange(
    exp_dir: Path, *, k: int, role: str, messages: list[dict], raw: str
) -> None:
    """Keep local audit text and image positions, without duplicating the pixels."""
    from pipeline.providers.base import strip_image_bytes
    messages = strip_image_bytes(messages)
    out = exp_dir / "agents"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"k{k}-{role}.json").write_text(
        json.dumps({"k": k, "role": role, "messages": messages, "raw_response": raw},
                   indent=1) + "\n",
        encoding="utf-8",
    )


def _partners(records: Iterable[SampleRecord], ids: Iterable[str]) -> dict[str, str]:
    """For images that come in pairs, the other one of each, if both are among these."""
    wanted, first, other = set(ids), {}, {}
    for record in records:
        if record.pair and record.sample_id in wanted:
            if record.pair in first:
                one, two = first.pop(record.pair), record.sample_id
                other |= {one: two, two: one}
            else:
                first[record.pair] = record.sample_id
    return other


def _explained(vote: dict, prompt: str, classes: Collection[str]) -> bool:
    """Whether a vote says how sure its judge was, and why. Decisions models give all probabilities instead."""
    if prompt == kg_label.LABEL_ONLY:
        return True
    score = vote.get("confidence")
    if decisions.is_decision_model(vote["model_id"]):
        scores = vote.get("probabilities") or {}
        return scores.keys() == set(classes) and scores[vote["label"]] == score
    return type(score) in (float, int) and 0 <= score <= 1 and bool((vote.get("justification") or "").strip())


def _check_live_votes(result: dict, request: dict, *, task: ScoringTask,
                      gate_basis: str = exp.DEFAULT_GATE_BASIS) -> None:
    """Reject incomplete or mismatched judge batches before they change a rule.

    A judge may leave a few images unanswered, for example photos that Gemini
    refuses to read. Each was asked again and has an error on file. They stay
    undecided, and the gate counts them against the policy.

    With digits, any number of answers may be ``given_up``. They are wrong there,
    so a policy that makes the model think too long or miss the form loses at the gate. Where the
    gate could not see that, they count like all others that are missing: on a
    yes/no question it takes them for a no, and on images that both policies
    decided (``gate_basis``) it leaves them out.
    """
    run_id = result["run_id"]
    lost = given_up(_run_dir(run_id))
    lost_at_the_gate = task.positive_class is None and gate_basis == "all"
    pairs = {(model, image) for model in request["models"] for image in request["sample_ids"]}
    version = request.get("policy_label") or _gen_id(request["area"], request["policy_version"])
    prompt = request.get("judge_prompt", kg_label.BRIEF)
    try:
        for vote in exp.load_votes(_run_dir(run_id)):
            if (vote.get("run_id") != run_id or vote.get("prompt_version") != prompt
                    or vote.get("policy_graph_version") != version or vote.get("label_cache")
                    or vote.get("labeler_id") != vote.get("model_id") or vote.get("label") not in task.classes
                    or not _explained(vote, prompt, task.classes)):
                raise ValueError
            pairs.remove((vote["model_id"], vote["image_id"]))
        unanswered = Counter(model for model, _ in (pairs - lost.keys() if lost_at_the_gate else pairs))
        allowed = exp.allowed_unanswered(len(request["sample_ids"]))
        if (len(pairs) != (result.get("errored_calls") or 0)
                or any(n > allowed for n in unanswered.values())):
            raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        raise LabelPassFailed(f"{request['label']}: missing, duplicate or invalid judge votes" + (
            f". Of these {in_words(lost)}" if lost else ""), run_id) from None


def _validation_panel(
    votes: list[dict[str, Any]], truth: dict[str, str], *, task: ScoringTask,
    system_exclude: frozenset[str],
) -> dict[str, Any]:
    """First reading on all gate items, before the paired flip rechecks.

    Use the baseline panel throughout. Ties and missing decisions count as
    misses for their true class without flagging a different class.
    """
    labels = exp.system_decisions(votes, truth, task=task, system_exclude=system_exclude)
    metrics = exp.compute_multiclass_metrics(
        [labels.get(i, exp.UNDECIDED) for i in truth], list(truth.values()),
        classes=task.classes, abstain=task.abstain,
    )
    rates = exp.gate_rates(metrics, task)
    return {"n": len(truth), "correct": sum(labels.get(i) == t for i, t in truth.items()),
            "undecided": len(truth) - len(labels), "recall": rates["recall"], "fpr": rates["fpr"]}


def _reread_start(
    first: list[dict[str, Any]], truth: dict[str, str], *, task: ScoringTask,
    system_exclude: frozenset[str], repeats: int, read: Callable[[int], dict[str, Any]],
) -> dict[str, Any]:
    """Ask the starting question again and count the answers that change.

    This is the noise a learned rule has to beat. A missing answer in either
    reading counts as a change for that judge.
    """
    def answers(votes: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for vote in votes:
            if str(vote.get("image_id")) in truth:
                out.setdefault(str(vote["model_id"]), {})[str(vote["image_id"])] = vote.get("label")
        out[exp.SYSTEM_SCORER] = exp.system_decisions(
            votes, truth, task=task, system_exclude=system_exclude)
        return out

    before = answers(first)
    readings = []
    for reading in range(2, repeats + 2):
        again = read(reading)
        votes = again.pop("votes")
        after = answers(votes)
        readings.append({
            "reading": reading, **again,
            "validation_panel": _validation_panel(
                votes, truth, task=task, system_exclude=system_exclude),
            "changed": {scorer: sum(before.get(scorer, {}).get(i) != after.get(scorer, {}).get(i)
                                    for i in truth)
                        for scorer in sorted({*before, *after})},
        })
    return {"n": len(truth), "readings": readings}


def _chat_model(model: str, *providers: str) -> bool:
    """Whether the registry has this model from one of these providers."""
    from pipeline.providers.registry import MODEL_REGISTRY

    return model in MODEL_REGISTRY and MODEL_REGISTRY[model].provider in providers


def _hosted(model: str) -> bool:
    """Whether this is a chat model that is asked over the internet."""
    return _chat_model(model, "anthropic", "gemini", "openai")


def _start_defaults(args: argparse.Namespace) -> None:
    """Resolve an omitted version independently of the newest saved map.

    Apply defaults only for omitted options. The worker checks explicit
    conflicts before starting a job and never substitutes another seed.
    """
    if args.policy_version is None:
        args.policy_version = "v0.0"
    cold = args.policy_version == "v0.0"
    if args.judge_prompt is None:
        args.judge_prompt = kg_label.BRIEF if cold else DEFAULT_PROMPT_VERSION
    if args.strategy is None:
        args.strategy = "majority_first" if cold else exp.DEFAULT_STRATEGY
    if args.gate_mode is None:
        args.gate_mode = "metric_only" if cold else "agent"
    if args.drafter_model is None:
        args.drafter_model = "openai/gpt-6.3-astra-medium" if cold else exp.DEFAULT_DRAFTER_MODEL
    if args.batch_n is None:
        args.batch_n = (40 if args.area in DIGIT_IMAGE_AREAS else 16) if cold else 20
    if args.concurrency is None:
        args.concurrency = 4 if cold else 8
    if cold:
        if args.drafter_effort is None and args.drafter_model == "openai/gpt-6.3-astra-medium":
            args.drafter_effort = "medium"
        args.single_rule = True
        if args.drafter_context is None:
            args.drafter_context = "text_and_images"
    if args.max_changes is None:
        args.max_changes = 1 if args.single_rule else 3
    if args.gate_reask_original_groups is None:
        args.gate_reask_original_groups = (
            cold and args.gate_reask > 0 and args.batch_size == 10 and not args.batch_size_for.strip()
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--area", choices=(MNIST_POLICY_AREA, DEFAULT_POLICY_AREA, FLAG_POLICY_AREA),
                    default=MNIST_POLICY_AREA)
    ap.add_argument("--models", required=True,
                    help="Judge panel, comma-separated registry ids (2-5 recommended). A Decisions model can "
                         "learn as well: decisions/gpt-6-luna, decisions/gemini-decision-2, or "
                         "decisions/local/<name> on a server of your own. The last two read one image per "
                         "request, so they need --batch-size 1.")
    ap.add_argument("--judge-prompt", choices=(DEFAULT_PROMPT_VERSION, *kg_label.VERSIONS),
                    help="Use kg-brief-v1 for the simple start. v0.1 keeps evidence and citations. "
                         "kg-label-v1 asks for labels alone. kg-brief-v1 adds self-reported "
                         "confidence and a visual cue of up to 25 tokens.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Master seed for the whole run (default: random, recorded).")
    ap.add_argument("--experiment-id", default=None,
                    help="Name of the new run, exp-<UTC time>-<6 hex digits> (default: made here).")
    ap.add_argument("--k-max", type=int, default=5, help="Crank turns (cycles). 0 only scores the start.")
    ap.add_argument("--batch-n", type=int, help="Training images per cycle (v0.0 GenAI 16, MNIST 40).")
    ap.add_argument("--first-batch-n", type=int, default=None, metavar="N",
                    help="Training images of the first cycle, on a development plan (default: --batch-n).")
    ap.add_argument("--start-readings", type=int, default=1,
                    help="Times the starting policy reads the validation images (default 1). "
                         "Later readings measure how many answers change by themselves.")
    ap.add_argument("--start-answers", type=Path, action="append", nargs="+", default=[], metavar="FILE",
                    help="With one image per request: the label_votes.jsonl of one earlier reading of the "
                         "starting question, given once for each reading. The run then starts from these "
                         "answers and asks only for the images they leave out.")
    ap.add_argument("--max-cost-usd", type=float,
                    help="Stop before the next judge pass or draft once the run has spent this much.")
    ap.add_argument("--test-n", type=int, default=100,
                    help="Fixed seeded validation (gate) set size.")
    ap.add_argument("--test-mode", choices=["fixed", "resample"], default="fixed",
                    help="fixed (default): one seeded validation (gate) partition for the whole "
                         "run (required for recall_fpr), read again before the first candidate "
                         "after a kept rule. resample (macro_f1 only): re-draw the "
                         "gate partition every cycle from the not-yet-trained-on "
                         "pool and RE-EVALUATE the incumbent on it before the "
                         "candidate (paired eval on the same fresh images) — "
                         "removes fixed-partition overfitting at ~+1 gate eval "
                         "per cycle; the cross-run benchmark stays the honest "
                         "comparison.")
    ap.add_argument("--compliance-deweight", choices=["on", "off"], default="on",
                    help="on (default): a judge flagged non-compliant (near-"
                         "constant output — it is not conditioning on the policy) "
                         "is DEWEIGHTED: its votes leave the system majority vote "
                         "and the drafter's anchor/blame signal (per-judge rows "
                         "still reported). off: votes count everywhere regardless.")
    # The drafter's image mix defaults to up to 10 misaligned and 5 aligned
    # examples. Both limits are configurable.
    ap.add_argument("--max-anchors", type=int, default=exp.DEFAULT_MAX_MISALIGNED_ANCHORS,
                    help="Max MISALIGNED anchors per edit (the panel's errors; default 10).")
    ap.add_argument("--aligned-mode", choices=list(exp.ALIGNED_MODES),
                    default=exp.DEFAULT_ALIGNED_MODE,
                    help="How the aligned anchors are picked: contrast (default since "
                         "2026-12-20: favour correct calls of the other class than most "
                         "errors, citing the nodes the wrong votes cited) or random (the "
                         "earlier seeded sample). See docs/drafter-acceptance-review.md.")
    ap.add_argument("--drafter-feedback", choices=["on", "off"], default="on",
                    help="on (default since 2026-12-20): the drafter packet carries the "
                         "gate rule and the current gate recall and FPR, this run's "
                         "earlier edits with their gate results, and the error mix by "
                         "class. off: the earlier packet and prompt exactly.")
    ap.add_argument("--drafter-effort", choices=["low", "medium", "high", "xhigh"],
                    default=None,
                    help="Reasoning effort for an OpenAI drafter, overriding the effort its "
                         "id pins (gpt-6.3-astra-medium sends medium). Default: the id's. "
                         "Each cycle records the drafter's reasoning tokens, so a run shows "
                         "whether the drafter reasoned at all.")
    ap.add_argument("--draft-screen", choices=list(exp.DRAFT_SCREEN_MODES),
                    default=exp.DEFAULT_DRAFT_SCREEN,
                    help="All edits undergo structural checks. With the screen on (default), "
                         "judges read the cycle's training batch under each draft; a "
                         "draft that does not fix more of those images than it breaks, "
                         "within the rate tolerances, goes back to the drafter with the "
                         "numbers (--draft-attempts drafts per cycle), and a cycle whose "
                         "last draft still fails skips the gate. off: one structurally valid "
                         "draft goes straight to the gate.")
    ap.add_argument("--draft-attempts", type=int, default=exp.DEFAULT_DRAFT_ATTEMPTS,
                    help="Drafts per cycle with --draft-screen on (default 2: the draft "
                         "and one redraft). Structurally invalid drafts consume an attempt "
                         "but incur no additional training or validation calls.")
    ap.add_argument("--redraft-images", type=int, default=0, metavar="N",
                    help="After a draft fails its training screen, show the drafter up to N "
                         "training images it broke and has not seen, with the judges' answers "
                         "under that draft (default 0: their IDs only).")
    ap.add_argument("--screen-scope", choices=("batch", "seen"), default="batch",
                    help="Training images each draft is screened on: this cycle's batch "
                         "(default), or every training image read so far in the run, as "
                         "trees do. A small batch holds few mistakes, so a useful rule often "
                         "fixes none of them and is dropped. After a kept rule all these images "
                         "are read again.")
    ap.add_argument("--count-runs-in", type=Path, action="append", default=[],
                    metavar="CHECKOUT",
                    help="Another RUSH checkout whose runs this run's number must pass "
                         "(repeatable). Its experiment records and its policy version "
                         "folders named v<run>.<cycle> count, so a run copied to that "
                         "checkout never reuses a version name it holds. The path is not "
                         "written into the run record.")
    ap.add_argument("--stack-size", type=int, default=exp.DEFAULT_STACK_SIZE,
                    help="Screened drafts the gate judges together (default 1: every "
                         "draft goes to the gate alone). With K > 1, a draft that passes "
                         "its training screen joins a working candidate; later cycles "
                         "read and draft against it, and the gate judges the K edits "
                         "together (or what is waiting at the last cycle). Needs "
                         f"--draft-screen on; 1-{exp.MAX_STACK_SIZE}.")
    ap.add_argument("--max-aligned-anchors", type=int,
                    default=exp.DEFAULT_MAX_ALIGNED_ANCHORS,
                    help="Max ALIGNED anchors per edit — a sample of correctly-classified "
                         "images so the drafter also learns from correct calls (default 5; "
                         "0 disables). The misaligned to aligned mix is a hyperparameter.")
    ap.add_argument("--single-rule", action="store_true",
                    help="Test one short passage replacement or new graph node per batch (automatic for v0.0). "
                         "Requires --max-changes 1 and --stack-size 1.")
    ap.add_argument("--max-changes", type=int, default=None,
                    help=f"Clip: max node-file changes per policy update "
                         f"(1-{exp.MAX_CHANGES_HARD_CAP}, default 3, or 1 with --single-rule).")
    ap.add_argument("--epsilon", type=float, default=0.0,
                    help="--gate-objective macro_f1 only: accept iff validation (gate) system macro-F1 "
                         "> before + epsilon.")
    ap.add_argument("--gate-objective", choices=list(exp.GATE_OBJECTIVES),
                    default=exp.DEFAULT_GATE_OBJECTIVE,
                    help="recall_fpr (default): recall and false positive rate are the two "
                         "gates, each with a tolerance, and one must improve. macro_f1: the "
                         "old single-number rule.")
    ap.add_argument("--gate-recall-tol", type=float, default=exp.DEFAULT_GATE_RECALL_TOL,
                    help="recall_fpr: how far recall may fall in one step (and against the "
                         "run's start) while FPR improves (default 0.03).")
    ap.add_argument("--gate-fpr-tol", type=float, default=exp.DEFAULT_GATE_FPR_TOL,
                    help="recall_fpr: how far FPR may rise in one step (and against the "
                         "run's start) while recall improves (default 0.03).")
    ap.add_argument("--gate-rel-tol", type=float, default=exp.DEFAULT_GATE_REL_TOL,
                    help="recall_fpr: optional extra allowance as a share of the value "
                         "before (default 0, off).")
    ap.add_argument("--gate-abs-tol", type=float, default=exp.DEFAULT_GATE_ABS_TOL,
                    help="recall_fpr: absolute floor of that allowance (default 0; 0.02 is "
                         "one image among 50 negatives).")
    ap.add_argument("--gate-min-items", type=int, default=exp.DEFAULT_GATE_MIN_ITEMS,
                    help="recall_fpr: the allowance is at least this many images' worth of "
                         "each rate on the compared items (default 1; 0 turns it off).")
    ap.add_argument("--gate-flip-alpha", type=float, default=exp.DEFAULT_GATE_FLIP_ALPHA,
                    help="recall_fpr: the gate images an edit changed must lean right: "
                         "good flips (wrong to right) outnumber bad flips (right to wrong) "
                         "with a one-sided sign test p at or below this (default 0.10; "
                         "4 good and 0 bad pass, 3 and 0 do not). 1 turns it off.")
    ap.add_argument("--gate-reask", type=int, default=exp.DEFAULT_GATE_REASK,
                    help="recall_fpr: re-ask the gate images an edit flipped this many more "
                         "times under both versions, and count each judge's majority over "
                         "all readings before the rule decides (default 2; 0 turns it off). "
                         "Only flipped images are scored on rechecks.")
    ap.add_argument("--sum-readings", action="store_true",
                    help="Answers move by chance. Add up the right answers of all readings of each "
                         "changed image, instead of counting images by their majority. The edit must "
                         "gain more than --gate-flip-alpha allows for chance, judged by request of "
                         "ten. Applies to the training screen and the gate, with --gate-reask extra "
                         "readings of each side. The gate also holds the first reading, the one of "
                         "all images, to its limits. The training batch is read as often, and the "
                         "drafter sees only wrong answers that a judge gave every time.")
    ap.add_argument("--screen-alpha", type=float, default=1.0, metavar="P",
                    help="With --sum-readings: a draft passes the training screen when chance would "
                         "give its gain with at most this probability, divided by the number of "
                         "drafts this cycle has screened, on images its writer was not shown. "
                         "Recall and FPR are then limited at the gate only. The tree worker has "
                         "the same option (default 1, off).")
    ap.add_argument("--draft-scope", choices=("batch", "seen"), default="batch",
                    help="With --sum-readings and --screen-scope seen: draft from this cycle's "
                         "training images (batch, the default) or from every training image so far, "
                         "as the tree worker does.")
    ap.add_argument("--writers", type=int, default=0, metavar="N",
                    help="With --screen-alpha and a start from the question alone: N drafters work side "
                         "by side, each on one kind of mistake and with right answers next to it. The "
                         "judges try every rule out on the requests that hold those mistakes, in the "
                         "half of the training images that the writers may look at. The best ones go "
                         "through the training check on the other half, up to --draft-attempts a cycle, "
                         "and the first that passes goes to validation. A rule is tested on the answers "
                         "that change to or from the label it speaks for. All training images are there "
                         "from the first cycle. The tree worker has the same option (default 0, off). "
                         "With --rules-by-example, a graph can also grow without any writer.")
    ap.add_argument("--pool-min-net", type=int, default=3, metavar="N",
                    help="With --writers: a rule is worth a training check when it sets at least N more "
                         "answers right than wrong when it is tried out, and new rules are written when "
                         "none is (default %(default)s).")
    ap.add_argument("--short-trials", action=argparse.BooleanOptionalAction, default=False,
                    help="With --writers: the judges name the label alone when a rule is tried out, and "
                         "once without a new rule as well. This only ranks the rules, every check keeps the "
                         "score and the reason. Compare both forms for a new area first: digits take half "
                         "the time, but with photos and a rule Haiku thinks before a short answer.")
    ap.add_argument("--example-pictures", type=int, default=0, metavar="N",
                    help="With --writers or --rules-by-example: the judges see each new rule together with "
                         "labeled training images, N mistakes and N right answers from its writer's sheet "
                         "(default %(default)s).")
    ap.add_argument("--rules-by-example", type=int, default=0, metavar="N",
                    help="With --example-pictures: N more drafts per round that need no writer and say nothing. "
                         "Half of them show both labels of one kind of mistake, the others mistakes of several "
                         "kinds. Images that come in pairs are shown as pairs if the judges read one image per "
                         "request (default %(default)s).")
    ap.add_argument("--surest-mistakes", action=argparse.BooleanOptionalAction, default=False,
                    help="With --rules-by-example of two or more: one of these drafts shows the mistakes that the "
                         "judge was surest of, one for each label in turn. That is the simplest way to choose "
                         "pictures, and a graph should do better than that alone.")
    ap.add_argument("--sure-by", choices=(rule_pool.CONFIDENCE, rule_pool.THINKING), default=rule_pool.CONFIDENCE,
                    help="With --surest-mistakes: how sure the judge was, as it says itself, or by its thinking, "
                         "where the shortest counts as the surest. The second needs one judge that thinks on a "
                         "card of our own (default %(default)s).")
    ap.add_argument("--max-pictures", type=int, default=0, metavar="N",
                    help="With --example-pictures: a graph never shows more than N labeled pictures. New rules "
                         "get the room that is left, and with --clusters they share it (default %(default)s, no "
                         "limit).")
    ap.add_argument("--rules-by-count", action=argparse.BooleanOptionalAction, default=False,
                    help="With --writers, one judge and a yes/no question: also try rules that say how sure "
                         "the judge must be before it gives a label. The program counts on the training "
                         "images which numbers would help, so these rules need no writer.")
    ap.add_argument("--idle-rounds", type=int, default=question_pool.MAX_IDLE_ROUNDS, metavar="N",
                    help="With --writers: growth ends after N rounds of writers in a row that gave no kept rule "
                         "(default %(default)s).")
    ap.add_argument("--trial-part", type=int, default=rule_pool.TRIAL_PART, metavar="N",
                    help="With --writers: a rule is tried out on one in N of the training images that writers "
                         "look at, and on all that it should set right (default %(default)s).")
    ap.add_argument("--clusters", type=int, default=0, metavar="N",
                    help="With --writers or --rules-by-example: the graph grows in up to N places at once. "
                         "The mistakes of a step are sorted into N clusters: one true label read as another, "
                         "divided further by a word of the judges' reasons if there are fewer kinds. Each "
                         "cluster gets drafts of its own and a node in the graph. Up to N drafts that set "
                         "different mistakes right go through the training check side by side, in place of "
                         "--draft-attempts one after another, and those that pass go to validation together. "
                         "On average, a share of up to --screen-alpha of these may be there by chance "
                         "(default %(default)s, off: one rule a step, below the root).")
    ap.add_argument("--themes", action="store_true",
                    help="The graph grows with themes, findings and links. Each step makes one change: a rule under "
                         "a theme, an exception to a rule, or a split of a rule into two. The judges read the whole "
                         "graph, theme by theme. Off by default: every rule stands right below the question.")
    ap.add_argument("--gate-reask-original-groups", action=argparse.BooleanOptionalAction, default=None,
                    help="Re-read each affected group of ten with the same peers and order. "
                         "Default for v0.0 with a shared ten-image batch size. "
                         "Only flipped images receive new votes for scoring. This can cost "
                         "up to two full validation passes per repeat. Requires fixed "
                         "recall_fpr, positive --gate-reask and hosted judges at size 10.")
    ap.add_argument("--gate-basis", choices=list(exp.GATE_BASES),
                    default=exp.DEFAULT_GATE_BASIS,
                    help="recall_fpr: all (default) counts every gate item, undecided as "
                         "not flagged; common counts only items both versions decided. "
                         "The judges the gate counts are fixed at the baseline either way.")
    ap.add_argument("--policy-version",
                    help="Live runs require the rule-free v0.0 task. Other versions are "
                         "for explicit offline reproduction only. Default v0.0.")
    ap.add_argument("--gate-model", default=exp.DEFAULT_GATE_MODEL)
    ap.add_argument("--gate-persona", choices=sorted(exp.GATE_PERSONAS),
                    default=exp.DEFAULT_GATE_PERSONA,
                    help="Gate-agent stance appended to its system prompt: lenient "
                         "(default — a flat metric on a small validation set is noise, skip "
                         "only clear defects), moderate, or strict (any regression or "
                         "unmeasured value skips).")
    ap.add_argument("--gate-mode", choices=["agent", "agent_only", "metric_only", "off"],
                    help="Default metric_only for v0.0, agent for historical starts. "
                         "agent: metric rule + gate-agent veto | agent_only: the critic "
                         "agent's verdict alone decides (metric recorded as advisory, "
                         "never enforced; agent failure falls back to the metric rule) | "
                         "metric_only: rule alone | "
                         "off: accept EVERY clipped edit (metric recorded, never enforced "
                         "— shows unfiltered policy drift; requires --live).")
    ap.add_argument("--compressed-models", default=None,
                    help="Comma-separated judge ids that label under the "
                         "deterministic structural digest of the policy "
                         "bundle instead of the full render — the "
                         "policy-rendering × judge-scale knob (small judges "
                         "collapse under the full bundle; see "
                         "pipeline/policy_render.py). Subset of --models.")
    ap.add_argument("--label-cache", action="store_true",
                    help="Reuse matching image, prompt and model votes from the "
                         "Postgres label cache on live runs. Gate rechecks always "
                         "request fresh votes for both policies.")
    ap.add_argument("--drafter-model", help="Defaults to Astra medium for v0.0.")
    ap.add_argument("--drafter-context", choices=["text_and_images", "text_only"],
                    default=None,
                    help="What the drafter (optimizer) receives per anchor. "
                         "text_and_images (default since 2026-12-20) = the judges' text "
                         "output plus the anchor images, so the drafter sees the pixels "
                         "the judges got wrong and right | text_only = the judges' "
                         "label/confidence/justification text only (cheaper). Gemini "
                         "drafters default to text_only (images not wired there).")
    ap.add_argument("--drafter-images", choices=["all", "focused", "scaled"], default="all",
                    help="Keep all selected text. Attach all images, or for GenAI choose "
                         "focused (up to two difficult and two correct images) or scaled "
                         "(one more difficult image per five training images beyond 20, "
                         "up to eight total).")
    ap.add_argument("--strategy", choices=list(exp.STRATEGIES),
                    help="Anchor selection (majority_first for v0.0): random_misalignment (S1, unbiased), "
                         "top_gradient (most-important-first: panel avg |g| desc), "
                         "top_importance, majority_first (one wrong class wins over "
                         "half the decisive votes, then other disagreements, by importance), "
                         "or impurity_focus (grow at the policy node "
                         "with the largest weighted error mass across judges: its "
                         "errors and correct calls become the anchors and the "
                         "drafter is told to split, narrow or broaden that node; see "
                         "docs/DESIGN-impurity-guided-growth.md).")
    ap.add_argument("--fp-cost", type=float, default=1.0,
                    help="Weight of a negative (a possible false positive) in the "
                         "per-node purity table and the impurity_focus target, "
                         "relative to a positive. 1 = neutral; 2 makes nodes whose "
                         "errors are false alarms rank first. The gate is unchanged.")
    ap.add_argument("--corrupt-labels", type=float, default=0.0,
                    help="Protocol A (sim/label-noise): flip this fraction of "
                         f"golden labels [0..{exp.CORRUPT_LABELS_MAX}] IN MEMORY "
                         "for the run's training + validation (gate) partitions — the label "
                         "store, adjudication log, locked benchmark (holdout) and cross-run benchmark "
                         "never see a flipped label. Seed-derived, recorded "
                         "(corrupt_seed, n_flipped, flipped_ids) for the "
                         "corrupted-vs-clean twin analysis.")
    ap.add_argument("--corrupt-mode", choices=list(exp.CORRUPT_MODES), default="random",
                    help="random (default): flips drawn uniformly over the dev "
                         "pool, applied BEFORE the k=0 baseline. anchors: pool "
                         "restricted to images the panel already misaligned on "
                         "in the k=0 baseline (tier-1/2 style targets) — flips "
                         "necessarily apply AFTER the baseline pass, so k=0 "
                         "metrics are pre-corruption (noted in the record).")
    ap.add_argument("--concurrency", type=int,
                    help="Calls in flight per provider (4 for v0.0, 8 for offline legacy runs).")
    ap.add_argument("--batch-size", type=int, default=10,
                    help="Images per provider batch inside child runs.")
    ap.add_argument("--anthropic-prompt-cache", choices=("on", "off"), default="on",
                    help="Cache the shared Anthropic instructions and policy prefix for judge requests.")
    ap.add_argument("--batch-size-for", default="",
                    help="Images per call for named judges, overriding --batch-size: "
                         "model=N[,model=N]. Measured 2026-12-20 on 200 development images "
                         "in mixed batches: Gemini 3.1 Flash-Lite 168 right at 1 per call, "
                         "154 at 10; Luna 118 at 1, 153 at 10. So "
                         "google/gemini-3.1-flash-lite=1 with --batch-size 10.")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--allow-spend", action="store_true")
    ap.add_argument("--holdout-final", action="store_true",
                    help="Offline fixtures only. Score the LOCKED benchmark (the holdout pool) under start + final versions at the end.")
    ap.add_argument("--validation-final", action="store_true",
                    help="Offline fixtures only. Score the FIXED cross-run benchmark (test) set (split='validation', "
                         "same images every run) under start + final versions — the "
                         "benchmark numbers for comparing run numbers/strategies.")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--focused-training", type=Path,
                    help="Private schedule of training-only GenAI error groups and matching controls. "
                         "Requires a frozen development plan, majority_first and contrast.")
    ap.add_argument("--contrastive-drafter", action="store_true",
                    help="Mark selected training targets and matched controls, ask for a shared "
                         "mechanism and counterexample, and return rule-level feedback. "
                         "Use with --focused-training, --single-rule and the metric-only rate gate.")
    ap.add_argument("--split-plan", type=Path, default=None,
                    help="Frozen training / validation (gate) / benchmark (test) plan. Required for live v0.0. "
                         "The plan's gate_ids become the validation (gate) set, its fit_ids the "
                         "training pool and its validation_ids (the benchmark items) the --validation-final "
                         "readout, so this run and a tree run "
                         "(scripts/run_tree_experiment.py) see the same items in the "
                         "same roles. Overrides --test-n; the seed defaults to the "
                         "plan's seed.")
    args = ap.parse_args(argv)
    _start_defaults(args)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, _forward_signal)
    signal.signal(signal.SIGINT, _forward_signal)

    live = bool(args.live and args.allow_spend)
    if args.live and not args.allow_spend:
        print("[experiment] refusing --live without --allow-spend", file=sys.stderr)
        return 2
    if live and args.policy_version != "v0.0":
        print("[experiment] live growth must start at v0.0. Other versions are for offline replay only.",
              file=sys.stderr)
        return 2
    if live and (args.holdout_final or args.validation_final):
        print("[experiment] live growth uses development data only. Keep the benchmark closed.",
              file=sys.stderr)
        return 2
    if args.focused_training is not None and (
        args.split_plan is None or args.area != "Generative_AI"
        or args.validation_final or args.holdout_final or args.corrupt_labels
        or args.strategy != "majority_first" or args.aligned_mode != "contrast"
    ):
        print("[experiment] focused training requires GenAI development data, majority_first, "
              "contrast, unmodified labels and no final evaluation", file=sys.stderr)
        return 2
    if args.gate_objective == "recall_fpr" and args.test_mode == "resample":
        # The starting policy was scored once. On a fresh sample its missing
        # predictions would count as undecided in the cumulative drift check.
        print("[experiment] --gate-objective recall_fpr requires --test-mode fixed "
              "to compare with the starting policy on the same images. "
              "Only macro_f1 supports resample.", file=sys.stderr)
        return 2
    if args.gate_mode == "off" and not live:
        # A dry run with the gate off would mint REAL policy-graph versions
        # out of fake-label no-op edits every single cycle.
        print("[experiment] --gate-mode off requires --live --allow-spend", file=sys.stderr)
        return 2
    if args.single_rule and (args.max_changes != 1 or args.stack_size != 1):
        print("[experiment] --single-rule requires --max-changes 1 and --stack-size 1", file=sys.stderr)
        return 2
    if not 1 <= args.max_changes <= exp.MAX_CHANGES_HARD_CAP:
        print(f"[experiment] --max-changes must be 1..{exp.MAX_CHANGES_HARD_CAP}", file=sys.stderr)
        return 2
    if args.k_max < 0 or args.batch_n < 1:
        print("[experiment] --batch-n must be >= 1 and --k-max >= 0 (0 only scores the start)",
              file=sys.stderr)
        return 2
    if not 1 <= args.start_readings <= 5:
        print("[experiment] --start-readings must be 1..5", file=sys.stderr)
        return 2
    import math

    if args.max_cost_usd is not None and not (
            math.isfinite(args.max_cost_usd) and args.max_cost_usd > 0):
        print("[experiment] --max-cost-usd must be a positive number", file=sys.stderr)
        return 2

    tols = (args.gate_rel_tol, args.gate_abs_tol, args.gate_recall_tol, args.gate_fpr_tol)
    if not (all(math.isfinite(t) and t >= 0 for t in tols)
            and args.gate_min_items >= 0):
        print("[experiment] the --gate-*-tol options and --gate-min-items must be "
              "finite and >= 0",
              file=sys.stderr)
        return 2
    if not (math.isfinite(args.gate_flip_alpha) and 0 < args.gate_flip_alpha <= 1):
        print("[experiment] --gate-flip-alpha must be in (0, 1]", file=sys.stderr)
        return 2
    if not 0 <= args.gate_reask <= 5:
        print("[experiment] --gate-reask must be 0..5", file=sys.stderr)
        return 2
    missing = [str(path) for path in args.count_runs_in if not path.is_dir()]
    if missing:
        print("[experiment] --count-runs-in: not a folder: " + ", ".join(missing),
              file=sys.stderr)
        return 2
    if not 1 <= args.stack_size <= exp.MAX_STACK_SIZE:
        print(f"[experiment] --stack-size must be 1..{exp.MAX_STACK_SIZE}", file=sys.stderr)
        return 2
    if args.stack_size > 1 and args.draft_screen != "on":
        print("[experiment] --stack-size above 1 needs --draft-screen on (only screened "
              "drafts join a stack)", file=sys.stderr)
        return 2
    if args.screen_scope == "seen" and (
            args.draft_screen != "on" or args.stack_size > 1 or args.contrastive_drafter):
        print("[experiment] --screen-scope seen needs --draft-screen on, and one draft per gate "
              "without --contrastive-drafter", file=sys.stderr)
        return 2
    if args.sum_readings and (
            args.gate_objective != "recall_fpr" or args.gate_reask < 1 or args.draft_screen != "on"
            or args.stack_size > 1 or args.test_mode != "fixed" or args.contrastive_drafter):
        print("[experiment] --sum-readings needs the recall_fpr gate on fixed images, --gate-reask of "
              "at least 1, --draft-screen on, and one draft per gate without --contrastive-drafter",
              file=sys.stderr)
        return 2
    if not 0 < args.screen_alpha <= 1 or (args.first_batch_n is not None and args.first_batch_n < 1):
        print("[experiment] --screen-alpha must be in (0, 1] and --first-batch-n at least 1",
              file=sys.stderr)
        return 2
    if (args.screen_alpha < 1 or args.draft_scope == "seen") and not (
            args.sum_readings and args.screen_scope == "seen"):
        print("[experiment] --screen-alpha and --draft-scope seen need --sum-readings and "
              "--screen-scope seen", file=sys.stderr)
        return 2
    # Growth from a pool of drafts: by many writers, or by example and by count alone.
    pooled = args.writers > 0 or args.rules_by_example > 0
    if args.writers < 0 or args.pool_min_net < 1 or (pooled and not (
            args.screen_alpha < 1 and args.draft_scope == "seen" and args.policy_version == "v0.0"
            and args.focused_training is None and not args.redraft_images)):
        print("[experiment] --writers and --rules-by-example need --screen-alpha below 1, --draft-scope seen and "
              "the start from the question alone, without --redraft-images or --focused-training, and "
              "--pool-min-net must be at least 1", file=sys.stderr)
        return 2
    if min(args.trial_part, args.idle_rounds) < 1:
        print("[experiment] --trial-part and --idle-rounds must be at least 1", file=sys.stderr)
        return 2
    if min(args.example_pictures, args.rules_by_example) < 0 or (args.example_pictures and not (
            pooled and args.judge_prompt == kg_label.BRIEF)) or (
            args.rules_by_example and not args.example_pictures):
        print("[experiment] --example-pictures needs --writers or --rules-by-example and the brief judge prompt, and "
              "--rules-by-example needs --example-pictures", file=sys.stderr)
        return 2
    if args.max_pictures < 0 or (args.max_pictures and not args.example_pictures):
        print("[experiment] --max-pictures needs --example-pictures and must not be below 0", file=sys.stderr)
        return 2
    if args.clusters and (args.clusters < 2 or max(args.writers, args.rules_by_example) < args.clusters):
        print("[experiment] --clusters needs at least two, and --writers or --rules-by-example with a draft for "
              "each of them", file=sys.stderr)
        return 2
    if args.themes and (pooled or args.policy_version != "v0.0"):
        print("[experiment] --themes needs the start from the question alone and one writer per step, without "
              "--writers or --rules-by-example", file=sys.stderr)
        return 2
    if args.surest_mistakes and (args.rules_by_example < 2 or args.clusters):
        print("[experiment] --surest-mistakes needs --rules-by-example of two or more, and no --clusters: these "
              "mistakes are of several kinds", file=sys.stderr)
        return 2
    if args.rules_by_count and not (pooled and task_for_area(args.area).positive_class
                                    and len(args.models.split(",")) == 1):
        print("[experiment] --rules-by-count needs --writers or --rules-by-example, one judge and a yes/no "
              "question", file=sys.stderr)
        return 2
    if args.start_answers and (args.batch_size != 1 or args.policy_version != "v0.0"):
        print("[experiment] --start-answers needs one image per request and the start from the question alone",
              file=sys.stderr)
        return 2
    if not math.isfinite(args.epsilon) or args.epsilon < 0:
        # Same contract as the web validator: a negative epsilon would accept
        # equal-or-worse candidates — including dry-run no-op edits.
        print("[experiment] --epsilon must be a finite non-negative number", file=sys.stderr)
        return 2
    if not (math.isfinite(args.corrupt_labels)
            and 0 <= args.corrupt_labels <= exp.CORRUPT_LABELS_MAX):
        # Same contract as the web validator; past 0.6 a "corrupted run" is
        # mostly noise labeling itself.
        print(f"[experiment] --corrupt-labels must be in [0, {exp.CORRUPT_LABELS_MAX}]",
              file=sys.stderr)
        return 2

    area = args.area
    task = task_for_area(area)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if live and len(set(models)) != len(models):
        print("[experiment] choose distinct judges", file=sys.stderr)
        return 2
    if args.sure_by == rule_pool.THINKING and not (
            args.surest_mistakes and len(models) == 1 and _chat_model(models[0], "local")
            and local_reasoning_default(models[0]) != "none"):
        print("[experiment] --sure-by thinking needs --surest-mistakes and one judge that thinks on a card of our own",
              file=sys.stderr)
        return 2
    label_only = args.judge_prompt == kg_label.VERSION
    brief_evidence = args.judge_prompt == kg_label.BRIEF
    deciding = [m for m in models if decisions.is_decision_model(m)]
    if deciding and not brief_evidence:
        print("[experiment] Decisions models answer the simple question. Use --judge-prompt kg-brief-v1.",
              file=sys.stderr)
        return 2
    if args.short_trials and not decisions.gives_reasons(models):
        print("[experiment] --short-trials leaves out the judges' reasons, and these judges give none",
              file=sys.stderr)
        return 2
    if args.judge_prompt in kg_label.VERSIONS:
        digit_start = area in DIGIT_IMAGE_AREAS and brief_evidence and args.policy_version == "v0.0"
        # The brief prompt suits a chat model on a card of our own too. The older one was only checked with hosted ones.
        ours = [m for m in models if brief_evidence and _chat_model(m, "local")]
        if (area != "Generative_AI" and not digit_start) or not all(
                m in deciding or m in ours or _hosted(m) for m in models):
            print(f"[experiment] {args.judge_prompt} is for AI photos, or for digits at v0.0 with brief output, "
                  "and for judges of the registry (a local one needs kg-brief-v1)", file=sys.stderr)
            return 2
        if args.strategy == "impurity_focus" or (label_only and args.strategy == "top_gradient"):
            print(f"[experiment] {args.judge_prompt} lacks evidence for {args.strategy}. "
                  "Use --strategy majority_first for simple-prompt growth.", file=sys.stderr)
            return 2
        if args.label_cache:
            print(f"[experiment] {args.judge_prompt} requires fresh votes. Remove --label-cache.",
                  file=sys.stderr)
            return 2
        if live and brief_evidence and decisions.gives_reasons(models):
            try:
                kg_label.encoding()
            except (ImportError, OSError, RuntimeError, ValueError):
                print("[experiment] kg-brief-v1 requires the o200k_base tokenizer. "
                      "No judge calls made.", file=sys.stderr)
                return 2
    if not 1 <= len(models) <= 5:
        print("[experiment] use 1 to 5 judges", file=sys.stderr)
        if not models:
            return 2
    if len(models) == 1:
        # Leaving out the only judge would leave no decision to score.
        args.compliance_deweight = "off"
    compressed_models = sorted(
        m.strip() for m in (args.compressed_models or "").split(",") if m.strip()
    )
    unknown_compressed = [m for m in compressed_models if m not in models]
    if unknown_compressed:
        print("[experiment] --compressed-models must be a subset of --models; "
              f"unknown: {', '.join(unknown_compressed)}", file=sys.stderr)
        return 2
    global _COMPRESSED_MODELS_ARG
    _COMPRESSED_MODELS_ARG = ",".join(compressed_models)
    batch_size_for: dict[str, int] = {}
    if args.batch_size_for.strip():
        # A hosted runner with a single batch size can still use the gate.
        from pipeline import runner

        if not hasattr(runner, "parse_batch_size_for"):
            print("[experiment] this runner does not support --batch-size-for", file=sys.stderr)
            return 2
        try:
            batch_size_for = runner.parse_batch_size_for(args.batch_size_for)
        except ValueError as exc:
            print(f"[experiment] --batch-size-for: {exc}", file=sys.stderr)
            return 2
    unknown_batch = sorted(set(batch_size_for) - set(models))
    if unknown_batch:
        print("[experiment] --batch-size-for names judges outside --models: "
              + ", ".join(unknown_batch), file=sys.stderr)
        return 2
    one_by_one = [m for m in models
                  if brief_evidence and reads_alone(m) and batch_size_for.get(m, args.batch_size) != 1]
    if one_by_one:
        print("[experiment] these judges read one image per request, so they need --batch-size 1: "
              + ", ".join(one_by_one), file=sys.stderr)
        return 2
    if args.gate_reask_original_groups:
        if (args.gate_objective != "recall_fpr" or args.test_mode != "fixed" or not args.gate_reask
                or len(set(models)) != len(models)
                or any(not (m in deciding or _hosted(m))
                       or batch_size_for.get(m, args.batch_size) != 10 for m in models)):
            print("[experiment] --gate-reask-original-groups requires fixed recall_fpr, positive "
                  "--gate-reask and distinct hosted judges at 10 images per request", file=sys.stderr)
            return 2
    global _BATCH_SIZE_FOR_ARG, _ANTHROPIC_PROMPT_CACHE
    _ANTHROPIC_PROMPT_CACHE = args.anthropic_prompt_cache
    _BATCH_SIZE_FOR_ARG = ",".join(f"{m}={n}" for m, n in sorted(batch_size_for.items()))
    global _LABEL_CACHE_ARG
    _LABEL_CACHE_ARG = bool(args.label_cache)
    if args.drafter_context is None:
        args.drafter_context = exp.default_drafter_context(args.drafter_model)
    if args.contrastive_drafter and (
        args.focused_training is None or not args.single_rule or args.draft_screen != "on"
        or args.gate_mode != "metric_only" or args.gate_objective != "recall_fpr"
        or args.drafter_feedback != "on" or args.drafter_context != "text_and_images"
        or args.drafter_images != "all" or args.max_anchors < 1 or args.max_aligned_anchors < 1
    ):
        print("[experiment] --contrastive-drafter requires focused training, single-rule drafts, "
              "feedback and training screens on, all selected images with room for errors and "
              "controls, and the metric_only recall_fpr gate", file=sys.stderr)
        return 2
    if args.drafter_images != "all" and (
        area != "Generative_AI" or args.drafter_context != "text_and_images"
    ):
        print(f"[experiment] --drafter-images {args.drafter_images} requires --area Generative_AI "
              "and --drafter-context text_and_images", file=sys.stderr)
        return 2
    if (args.drafter_model.startswith("google/")
            and args.drafter_context == "text_and_images"):
        # Mirror of the web validator: the gemini text transport would
        # silently drop the anchor images.
        print("[experiment] gemini drafters support --drafter-context "
              "text_only (anchor images are not wired for the gemini "
              "transport yet)", file=sys.stderr)
        return 2
    if area == FLAG_POLICY_AREA and args.manifest is None:
        print(f"[experiment] {area} has no default images. Name them with --manifest.", file=sys.stderr)
        return 2
    manifest = args.manifest or (
        MNIST_SAMPLE_MANIFEST if area == MNIST_POLICY_AREA else genai_manifest_default()
    )

    base_version = args.policy_version
    try:
        seed_dir = _version_dir(ROOT, base_version, area)
    except (ValueError, OSError):
        seed_dir = None
    if seed_dir is None or not seed_dir.is_dir():
        print(f"[experiment] no such policy version: {area}/{base_version}", file=sys.stderr)
        return 2

    cold_start = base_version == "v0.0"
    writer = (graph_themes.ThemeWriter if args.themes else rule_writer.RuleWriter)(
        area, reasons=decisions.gives_reasons(models))
    if cold_start:
        if live and args.split_plan is None:
            print("[experiment] live v0.0 growth requires a frozen --split-plan", file=sys.stderr)
            return 2
        try:
            seed_valid = ({p.name: p.read_text(encoding="utf-8")
                           for p in seed_dir.glob("*.md")} == writer.start_nodes
                          and json.loads((seed_dir / "edges.json").read_text(encoding="utf-8")) == [])
        except (ValueError, OSError):
            seed_valid = False
        if (not seed_valid or compressed_models or not brief_evidence or not args.single_rule
                or args.draft_screen != "on"
                or args.drafter_feedback != "on" or args.drafter_context != "text_and_images"
                or args.drafter_images != "all" or args.focused_training or args.contrastive_drafter
                or args.max_anchors < 1 or args.max_aligned_anchors < 1
                or args.gate_mode != "metric_only" or args.gate_objective != "recall_fpr"):
            print("[experiment] v0.0 requires the unmodified task template without compression, "
                  "kg-brief-v1, single rule, "
                  "images, controls, training screens, feedback and the recall/FPR metric gate",
                  file=sys.stderr)
            return 2

    # ---- frozen split plan (required for live growth). Validated
    # BEFORE any state is written so a bad plan never leaves a run record.
    split_plan: dict[str, Any] | None = None
    if args.split_plan is not None:
        from pipeline.experiment.split_plan import POOL_SPLIT, load_split_plan

        if args.test_mode == "resample":
            print("[experiment] --split-plan fixes the gate items; it cannot be "
                  "combined with --test-mode resample", file=sys.stderr)
            return 2
        if args.holdout_final:
            print("[experiment] --split-plan: use --validation-final (the plan's locked "
                  "benchmark ids); --holdout-final would also score the reserve",
                  file=sys.stderr)
            return 2
        try:
            split_plan = load_split_plan(args.split_plan, load_records(manifest), score_benchmark=args.validation_final)
        except (OSError, ValueError) as exc:
            print(f"[experiment] bad --split-plan: {exc}", file=sys.stderr)
            return 2
        if live and split_plan.get("development_only") is not True:
            print("[experiment] live growth requires a development-only --split-plan", file=sys.stderr)
            return 2
        if cold_start and split_plan.get("pool_split", POOL_SPLIT) != POOL_SPLIT:
            print("[experiment] v0.0 training and gate items must come from dev_golden", file=sys.stderr)
            return 2
        if split_plan.get("area") != area:
            print(f"[experiment] the split plan is for area {split_plan.get('area')!r}, "
                  f"not {area!r}", file=sys.stderr)
            return 2
        args.test_n = len(split_plan["gate_ids"])

    import secrets as _secrets

    if args.seed is not None:
        seed = args.seed
    elif split_plan is not None:
        seed = int(split_plan["seed"])
    else:
        seed = _secrets.randbits(32)
    focused = None
    if args.focused_training is not None and not (split_plan and split_plan.get("development_only")):
        print("[experiment] focused training requires a frozen development plan", file=sys.stderr)
        return 2
    fixed_batches = None
    if pooled:
        if not (split_plan and split_plan.get("development_only")):
            print("[experiment] --writers and --rules-by-example need a development plan", file=sys.stderr)
            return 2
        fixed_batches = [sorted(split_plan["fit_ids"])]
    elif split_plan and split_plan.get("development_only"):
        from pipeline.experiment.split_plan import development_batches
        try:
            fixed_batches = [] if args.k_max == 0 else development_batches(
                split_plan, batch_n=args.batch_n, steps=args.k_max, seed=seed,
                first_n=args.first_batch_n)
            if args.focused_training is not None:
                focused, schedule_hash = focused_training.load_schedule(
                    args.focused_training, split_plan, steps=args.k_max, batch_n=args.batch_n)
                fixed_batches = [group["train_ids"] for group in focused]
        except (OSError, ValueError) as exc:
            print(f"[experiment] {exc}", file=sys.stderr)
            return 2
    experiment_id = args.experiment_id or exp.mint_experiment_id()
    try:
        exp_dir = exp.experiment_dir(ROOT, experiment_id)
        exp_dir.mkdir(parents=True)
    except (ValueError, FileExistsError):
        print(f"[experiment] {experiment_id!r} is not the name of a new run", file=sys.stderr)
        return 2

    records = load_records(manifest)
    if split_plan is not None:
        # Same items, same roles as the tree arm: gate -> test, fit -> train pool.
        test_ids = sorted(split_plan["gate_ids"])
        train_pool = sorted(split_plan["fit_ids"])
    else:
        try:
            test_ids, train_pool = exp.partition_test_train(
                records, seed=seed, test_n=args.test_n
            )
        except ValueError as exc:
            # E.g. --test-n 100 against the 40-image GenAI dev_golden pool. Exit
            # cleanly BEFORE any state/spend so a UI launch surfaces a real error
            # instead of a driver traceback with no experiment record.
            print(f"[experiment] invalid --test-n for area {area}: {exc}", file=sys.stderr)
            return 2
    holdout_ids = sorted(r.sample_id for r in records if r.split == "holdout")
    if split_plan is not None:
        planned_validation = set(split_plan["validation_ids"])
        validation_records = [r for r in records if r.sample_id in planned_validation]
        validation_split_name = str(split_plan["validation_split"])
    else:
        validation_records = [r for r in records if r.split == "validation"]
        validation_split_name = "validation"
    validation_ids = sorted(r.sample_id for r in validation_records)
    if args.validation_final:
        if not validation_ids:
            print("[experiment] --validation-final: manifest has no benchmark (test) split (split='validation'); "
                  "mint it once with scripts/build_mnist_validation_split.py", file=sys.stderr)
            return 2
        # Fail fast BEFORE any spend if the benchmark images aren't on disk
        # (e.g. a clone whose manifest was committed without the payloads).
        missing = [r.sample_id for r in validation_records
                   if not (ROOT / r.repo_rel_path).exists()]
        if missing:
            print(f"[experiment] --validation-final: {len(missing)} benchmark images "
                  f"missing on disk (first: {missing[0]}); re-run "
                  "scripts/build_mnist_validation_split.py or unpack_mnist.py",
                  file=sys.stderr)
            return 2

    # ---- Protocol A label corruption (sim/label-noise, run knob). The plan
    # exists ONLY in this process's memory: the manifest on disk, the label
    # store, the adjudication log, and the holdout/benchmark readouts never
    # see a flipped label. mode=random draws uniformly over the dev pool
    # here, BEFORE the k=0 baseline; mode=anchors needs the baseline's
    # misalignments and draws after that pass (k=0 metrics pre-corruption).
    corrupt_overrides: dict[str, str] = {}
    corrupt_plan: dict[str, Any] | None = None
    dev_truth: dict[str, str] = {}
    if args.corrupt_labels > 0:
        dev_truth = exp.load_truth_labels(
            manifest, task=task, restrict_ids=[*test_ids, *train_pool]
        )
        if args.corrupt_mode == "random":
            corrupt_plan = exp.plan_label_corruption(
                dev_truth, seed=seed, fraction=args.corrupt_labels, task=task,
                mode="random",
            )
            corrupt_overrides = corrupt_plan["overrides"]
            print(f"[experiment] Protocol A: flipping "
                  f"{corrupt_plan['n_flipped']}/{len(dev_truth)} dev golden "
                  f"labels in memory (mode random, rho {args.corrupt_labels})",
                  flush=True)

    state: dict[str, Any] = {
        "experiment_id": experiment_id,
        "run_number": exp.next_run_number(ROOT, area, also_count=args.count_runs_in),
        "area": area,
        "seed": seed,
        "k_max": args.k_max,
        "batch_n": args.batch_n,
        "test_n": args.test_n,
        "max_anchors": args.max_anchors,
        "max_aligned_anchors": args.max_aligned_anchors,
        "max_changes": args.max_changes,
        "single_rule": args.single_rule,
        "cold_start": cold_start,
        "epsilon": args.epsilon,
        "gate_objective": args.gate_objective,
        "gate_rel_tol": args.gate_rel_tol,
        "gate_abs_tol": args.gate_abs_tol,
        "gate_recall_tol": args.gate_recall_tol,
        "gate_fpr_tol": args.gate_fpr_tol,
        "gate_min_items": args.gate_min_items,
        "gate_flip_alpha": args.gate_flip_alpha,
        "gate_reask": args.gate_reask,
        "gate_reask_original_groups": args.gate_reask_original_groups,
        "sum_readings": args.sum_readings,
        "screen_alpha": args.screen_alpha, "draft_scope": args.draft_scope,
        "first_batch_n": args.first_batch_n,
        "writers": args.writers, "pool_min_net": args.pool_min_net if pooled else None,
        "example_pictures": args.example_pictures, "rules_by_example": args.rules_by_example,
        "rules_by_count": args.rules_by_count, "idle_rounds": args.idle_rounds if pooled else None,
        **({"surest_mistakes": True, "sure_by": args.sure_by} if args.surest_mistakes else {}),
        **({"max_pictures": args.max_pictures} if args.max_pictures else {}),
        "short_trials": args.short_trials, "trial_part": args.trial_part if pooled else None,
        **({"clusters": args.clusters} if args.clusters else {}),
        **({"themes": True} if args.themes else {}),
        "start_readings": args.start_readings,
        "start_answers": [sorted({path.parent.name for path in files}) for files in args.start_answers],
        "max_cost_usd": args.max_cost_usd,
        "batch_size": args.batch_size,
        "batch_size_for": batch_size_for,
        "anthropic_prompt_cache": args.anthropic_prompt_cache,
        "gate_basis": args.gate_basis if args.gate_objective == "recall_fpr" else "common",
        "strategy": args.strategy,
        "fp_cost": args.fp_cost,
        "aligned_mode": args.aligned_mode,
        "drafter_feedback": args.drafter_feedback,
        "draft_screen": args.draft_screen,
        "screen_scope": args.screen_scope,
        "draft_attempts": args.draft_attempts,
        "redraft_images": args.redraft_images,
        "drafter_effort": args.drafter_effort,
        "stack_size": args.stack_size,
        "judge_models": models,
        "judge_prompt": args.judge_prompt,
        "gate_model": args.gate_model,
        "gate_mode": args.gate_mode,
        "gate_persona": args.gate_persona,
        "drafter_model": args.drafter_model,
        "drafter_context": args.drafter_context,
        "drafter_images": args.drafter_images,
        "compressed_models": compressed_models,
        "label_cache": bool(args.label_cache),
        "test_mode": args.test_mode,
        "compliance_deweight": args.compliance_deweight == "on",
        # Protocol A record: enough to rerun the twin analysis (ids only —
        # the flipped labels themselves are never persisted anywhere).
        "corrupt_labels": args.corrupt_labels,
        "corrupt_mode": args.corrupt_mode,
        "corrupt_seed": corrupt_plan["corrupt_seed"] if corrupt_plan else None,
        "n_flipped": corrupt_plan["n_flipped"] if corrupt_plan else 0,
        "flipped_ids": corrupt_plan["flipped_ids"] if corrupt_plan else [],
        "corrupt_note": None,
        "base_version": base_version,
        "base_generator": _gen_id(area, base_version),
        "current_version": base_version,
        "concurrency": args.concurrency,
        "dry_run": not live,
        **anthropic_files.on_record(), **kg_label.order_on_record(), **own_card_on_record(models),
        "splits": {
            "pool_split": "dev_golden",
            "test_ids": test_ids,
            "train_pool_n": len(train_pool),
            "holdout_n": len(holdout_ids),
            "holdout_locked": True,
        },
        "split_plan": None,
        "status": "running",
        "phase": "initializing",
        "started_at": exp.utcnow_iso(),
        "finished_at": None,
        "cost_usd_total": 0.0,
        "cycles": [],
        "holdout": None,
        "benchmark": None,
        "readjudication": None,
    }
    if split_plan is not None:
        from pipeline.experiment.split_plan import plan_summary

        state["split_plan"] = plan_summary(split_plan)
        if focused:
            state["focused_training_sha256"] = schedule_hash
            state["contrastive_drafter"] = args.contrastive_drafter
        state["splits"]["validation_split"] = validation_split_name
        state["splits"]["validation_n"] = len(validation_ids)
    exp.write_state(ROOT, state)
    print(
        f"[experiment] {experiment_id} (run #{state['run_number']}, seed {seed}): "
        f"panel {', '.join(models)} | {base_version} -> k_max {args.k_max} | "
        f"validation (gate) {len(test_ids)} / training pool {len(train_pool)} | "
        f"{'LIVE' if live else 'dry-run'}",
        flush=True,
    )

    # Judge passes that run side by side all note their progress and cost here.
    noting = threading.RLock()

    def _write_state() -> None:
        with noting:
            state["spend"] = graph_spend(exp_dir, ROOT / "data" / "runs", state)
            # The web review endpoint writes into the same file from another
            # process; fold its reviews in before every wholesale rewrite.
            exp.merge_disk_reviews(ROOT, state)
            exp.write_state(ROOT, state)

    def _phase(text: str) -> None:
        with noting:
            state["phase"] = text
            _write_state()
        print(f"[experiment] {text}", flush=True)

    def _add_cost(amount: float) -> None:
        with noting:
            state["cost_usd_total"] = round(state["cost_usd_total"] + (amount or 0.0), 6)

    def _progress_phase(base: str) -> Callable[[int, int, float], None]:
        # Live sub-phase while a child labels: "<base> · 137/500 judgments · $0.42".
        def _cb(done: int, total: int, cost: float) -> None:
            note = f"{base} · {done}/{total} judgments"
            if live and cost > 0:
                note += f" · ${cost:.2f}"
            _phase(note)
        return _cb

    def _sync() -> None:
        # Dry runs never touch the store: fake verdicts and placeholder
        # experiments would pollute the real cross-run analysis layer.
        exp.merge_disk_reviews(ROOT, state)
        state["store_synced"] = exp_store.try_sync_state(state) if live else False
        _write_state()

    def _check_cap(label: str) -> None:
        if args.max_cost_usd is not None and state["cost_usd_total"] >= args.max_cost_usd:
            raise CostCapReached(f"{label}: spent ${state['cost_usd_total']:.2f} of the "
                                 f"${args.max_cost_usd:.2f} cap")

    def _label_pass(**asked) -> dict:
        return with_further_tries(partial(_one_pass, **asked), note=_phase,
                                  pauses=judge_pass.PAUSES_S if live else ())

    def _one_pass(*, step: int, stage: str, start_reading: int | None = None, **kwargs) -> dict:
        """``start_reading`` numbers the readings that may take over what ``--start-answers`` holds."""
        _check_cap(kwargs["label"])
        # Noted before the first paid call, so a pass that dies midway still
        # shows up in the run's spend.
        launched = {"run_id": mint_run_id(), "step": step, "stage": stage}
        with noting:
            state.setdefault("passes", []).append(launched)
            _write_state()
        kwargs["run_id"] = launched["run_id"]
        if start_reading and kwargs["policy_version"] == base_version and "policy_dir" not in kwargs:
            kwargs["stored_answers"] = (args.start_answers[start_reading - 1:] or [()])[0]
        # A recheck must use the same instructions as both original readings.
        kwargs.setdefault("judge_prompt", args.judge_prompt)
        if args.gate_reask_original_groups:
            kwargs["batch_order"] = "mixed"  # Pin the full readings and their rechecks together.
        try:
            result = _run_child(**kwargs)
            if live:
                _check_live_votes(result, kwargs, task=task, gate_basis=state["gate_basis"])
        except (LabelPassFailed, ExperimentStopped) as exc:
            if exc.run_id:
                _note_requests(exc.run_id, kwargs["label"] + " (interrupted)")
                _add_cost(_run_cost(exc.run_id))
            raise
        with noting:
            launched["run_id"] = result["run_id"]
        _note_requests(result["run_id"], kwargs["label"])
        return result

    def _note_requests(run_id: str, label: str) -> None:
        record = _request_record(run_id, label)
        if record:
            with noting:
                state.setdefault("judge_requests", []).append(record)

    def _side_by_side(passes: Sequence[Callable[[], Any]]) -> list[Any]:
        """Run these judge passes at the same time. All of them end before an error goes on."""
        with ThreadPoolExecutor(max_workers=len(passes)) as pool:
            ran = [pool.submit(one) for one in passes]
        errors = [error for one in ran if (error := one.exception())]
        if errors:
            # A stop ends the run, and a failed pass only this step.
            raise next((e for e in errors if isinstance(e, ExperimentStopped)), errors[0])
        return [one.result() for one in ran]

    def _ingest(run_id: str) -> None:
        if live:
            exp_store.try_ingest_run(ROOT, run_id)

    usage_drafter = UsageLog()
    usage_gate: list[dict[str, Any]] = []
    if live:
        from pipeline.providers.registry import get_chat_callable

        drafter_chat = get_chat_callable(args.drafter_model, usage_sink=usage_drafter)
        gate_chat = (
            get_chat_callable(args.gate_model, usage_sink=usage_gate)
            if args.gate_mode in {"agent", "agent_only"}
            else None
        )
    else:
        drafter_chat = None  # rebuilt per cycle against the current version dir
        gate_chat = (
            exp.fake_gate_callable() if args.gate_mode in {"agent", "agent_only"} else None
        )

    used_train_ids: set[str] = set()
    seen_votes: dict[str, list[dict[str, Any]]] = {}
    # --sum-readings: how often a changed image is asked on each side, the images
    # that share a request on the validation set, and the comparison of the last
    # kept edit, where the gate's rates go on.
    readings = 1 + args.gate_reask if args.sum_readings else 1
    # What the judges said about the training images under the current policy:
    # the scored records of the first reading, and the votes of each further one.
    seen_records: dict[str, dict[str, Any]] = {}
    seen_again: list[dict[str, list[dict[str, Any]]]] = [{} for _ in range(readings - 1)]
    # The answers to images that share a request can change together.
    gate_requests = (None if not args.sum_readings else original_gate_groups(records, test_ids, test_ids)
                     if args.batch_size == 10 else judge_pass.requests_of(test_ids, args.batch_size))
    standing: dict[str, Any] | None = None
    # Did a rule pass on the validation reading that the next gate would compare with? Then it is a lucky one.
    picked = False
    last_run_id: str | None = None
    exit_status = 0
    # Track the staged-but-undecided proposal so failure/stop paths can
    # archive it instead of leaving a human-acceptable orphan pending.
    inflight_proposal: dict[str, str | None] = {"id": None}

    def _archive_inflight_proposal(reason: str) -> None:
        proposal_id = inflight_proposal["id"]
        if not proposal_id:
            return
        inflight_proposal["id"] = None
        try:
            reject_proposal(repo_root=ROOT, proposal_id=proposal_id)
            print(f"[experiment] archived pending proposal {proposal_id} ({reason})",
                  file=sys.stderr, flush=True)
        except Exception as exc:  # noqa: BLE001 - best effort on teardown
            print(f"[experiment] warning: could not archive proposal {proposal_id}: {exc}",
                  file=sys.stderr, flush=True)

    def _corrupted(truth: dict[str, str]) -> dict[str, str]:
        """The run's operative truth view: golden labels + planted flips.

        Training/gate legs only — the locked (holdout) and cross-run benchmark readouts keep
        scoring against the clean manifest truth directly.
        """
        if not corrupt_overrides:
            return truth
        return {i: corrupt_overrides.get(i, label) for i, label in truth.items()}

    def _dev_panel_metrics(
        run_dir: Path, restrict_ids: list[str],
        system_exclude: frozenset[str] = frozenset(),
    ) -> dict[str, dict[str, Any]]:
        """load_run_panel_metrics for training/gate legs, under the run's ruler."""
        truth = _corrupted(
            exp.load_truth_labels(manifest, task=task, restrict_ids=restrict_ids)
        )
        return exp.panel_metrics(
            exp.load_votes(run_dir), truth, task=task, system_exclude=system_exclude
        )

    # Golden truth for the test partition — the gate's fixed ruler (with this
    # run's planted flips overlaid when Protocol A corruption is on).
    test_truth = _corrupted(
        exp.load_truth_labels(manifest, task=task, restrict_ids=test_ids)
    )

    try:
        # ---- k=0 baseline: score the starting generator on the test partition
        _phase(f"cycle 0/{args.k_max}: baseline eval of {base_version} on the validation (gate) set ({len(test_ids)})")
        baseline = _label_pass(
            models=models, area=area, sample_ids=test_ids, manifest=manifest,
            concurrency=args.concurrency, batch_size=args.batch_size, live=live,
            policy_version=base_version, label="baseline validation (gate) eval",
            step=0, stage="start", start_reading=1,
            on_progress=_progress_phase(
                f"cycle 0/{args.k_max}: baseline eval of {base_version} on the validation (gate) set"
            ),
        )
        last_run_id = baseline["run_id"]
        _add_cost(_run_cost(baseline["run_id"]))
        judge_pass.must_answer_most(given_up(_run_dir(baseline["run_id"])), len(test_ids))
        # Compliance flag from the k=0 eval itself: a non-compliant judge is
        # known BEFORE the first drafter call, and (when deweighting is on)
        # its votes leave the system majority + the optimization signal from
        # the very first measurement.
        baseline_health = exp.judge_health(exp.corrupt_misalignment_records(
            _load_misalignment(baseline["run_id"]), corrupt_overrides
        ))
        noncompliant: set[str] = set(exp.noncompliant_judges(baseline_health))
        deweight = args.compliance_deweight == "on"

        def _sys_excl() -> frozenset[str]:
            return frozenset(noncompliant) if deweight else frozenset()

        # The gate counts the same judges all run long: those flagged on the
        # baseline (100 gate items) are left out, later flags from a small
        # training batch are not. A judge dropped mid-run changed the gate's
        # basis from both judges to one (exp-20261220T053027-ae3254, where a
        # 20-image batch with 12 real images flagged Luna at 18 of 20).
        gate_exclude = frozenset(noncompliant) if deweight else frozenset()
        gate_basis = state["gate_basis"]

        for h in baseline_health:
            if not h["compliant"]:
                _phase(
                    f"cycle 0/{args.k_max}: WARNING judge {h['model']} "
                    f"non-compliant — {h['top_share']:.0%} of votes are "
                    f"'{h['top_label']}'"
                    + ("; deweighted from the system vote" if deweight else "")
                )
        state["noncompliant_judges"] = sorted(noncompliant)
        current_test_metrics = _dev_panel_metrics(
            _run_dir(baseline["run_id"]), test_ids, gate_exclude
        )
        current_test_run_id = baseline["run_id"]
        # The run's starting policy on the gate items: the 2D gate checks that
        # small allowed regressions do not add up over the cycles.
        anchor_test_run_id = baseline["run_id"]
        _ingest(baseline["run_id"])
        state["cycles"].append(
            {
                "k": 0,
                "kind": "baseline",
                "cycle_seed": exp.cycle_seed(seed, 0),
                "generator_before": _gen_id(area, base_version),
                "generator_after": _gen_id(area, base_version),
                "test_run_id": baseline["run_id"],
                "errored_calls": baseline.get("errored_calls") or 0,
                "judge_health": baseline_health,
                "metrics": {"test": current_test_metrics},
                "status": "baseline",
                "started_at": state["started_at"],
                "closed_at": exp.utcnow_iso(),
            }
        )
        if args.corrupt_labels > 0 and args.corrupt_mode == "anchors":
            # Anchors mode: the flip pool is what the panel ALREADY misses at
            # k=0 (tier-1/2 style targets), so the plan can only be drawn now
            # — the k=0 metrics above are pre-corruption by construction.
            pool = [str(r.get("image_id"))
                    for r in _load_misalignment(baseline["run_id"])
                    if r.get("misalignment_type") != "all_agree"]
            corrupt_plan = exp.plan_label_corruption(
                dev_truth, seed=seed, fraction=args.corrupt_labels, task=task,
                pool=pool, mode="anchors",
            )
            corrupt_overrides = corrupt_plan["overrides"]
            test_truth = _corrupted(test_truth)
            state["corrupt_seed"] = corrupt_plan["corrupt_seed"]
            state["n_flipped"] = corrupt_plan["n_flipped"]
            state["flipped_ids"] = corrupt_plan["flipped_ids"]
            state["corrupt_note"] = ("k=0 baseline metrics are pre-corruption "
                                     "(anchors mode flips after the baseline pass)")
            _phase(f"Protocol A: flipped {corrupt_plan['n_flipped']}/{len(pool)} "
                   f"k=0-misaligned labels in memory (mode anchors, "
                   f"rho {args.corrupt_labels})")

        def _read_start_again(reading: int) -> dict[str, Any]:
            note = f"reading the starting question again, {reading} of {args.start_readings}"
            _phase(note)
            run = _label_pass(
                models=models, area=area, sample_ids=test_ids, manifest=manifest,
                concurrency=args.concurrency, batch_size=args.batch_size, live=live,
                bypass_label_cache=True,
                policy_version=base_version, label=f"baseline reading {reading}",
                step=0, stage="start", start_reading=reading, on_progress=_progress_phase(note),
            )
            run_cost = _run_cost(run["run_id"])
            _add_cost(run_cost)
            return {"run_id": run["run_id"], "cost_usd": run_cost,
                    "errored_calls": run.get("errored_calls") or 0,
                    "votes": exp.load_votes(_run_dir(run["run_id"])),
                    "metrics": _dev_panel_metrics(_run_dir(run["run_id"]), test_ids, gate_exclude)}

        # Give the first draft the same aggregate rates the rule will use,
        # including ties when the configured basis is all gate examples.
        starting_rates = {}
        report_panel = cold_start and not args.corrupt_labels and args.test_mode == "fixed"
        if args.drafter_feedback == "on":
            baseline_votes = exp.load_votes(_run_dir(anchor_test_run_id))
            if report_panel:
                state["cycles"][0]["validation_panel"] = _validation_panel(
                    baseline_votes, test_truth, task=task, system_exclude=gate_exclude)
            if args.start_readings > 1:
                state["cycles"][0]["start_readings"] = _reread_start(
                    baseline_votes, test_truth, task=task, system_exclude=gate_exclude,
                    repeats=args.start_readings - 1, read=_read_start_again)
            initial = exp.gate_comparison(
                baseline_votes, baseline_votes, test_truth, task=task,
                system_exclude=gate_exclude, basis=gate_basis,
            )
            starting_rates = {"current_recall": initial.get("recall_before"),
                              "current_fpr": initial.get("fpr_before")}

        _sync()
        # ---- the crank
        # Stacked drafts (--stack-size): screened edits waiting for the gate,
        # the working candidate that holds them, and their anchors for the
        # gate agent.
        stack_size = int(args.stack_size)
        stack: list[dict[str, Any]] = []
        stack_anchors: list[dict[str, Any]] = []
        work_dir: Path | None = None
        # A pool of rules: the halves of the training images to look at and to check on,
        # every rule written so far, how many sheets each pair of labels has had,
        # and the rounds of new rules since the last kept one.
        look_ids: list[str] = []
        check_ids: list[str] = []
        if pooled:
            partner = _partners(records, fixed_batches[0]) if args.batch_size == 1 else {}
            look = question_pool.half_to_look_at(
                fixed_batches[0], partner, args.batch_size if args.batch_size > 1 else judge_pass.PER_REQUEST)
            look_ids, check_ids = sorted(look), sorted(set(fixed_batches[0]) - look)
            look_truth = exp.load_truth_labels(manifest, task=task, restrict_ids=look_ids)
            files_to_look_at = {r.sample_id: r.repo_rel_path for r in records if r.sample_id in look}
        rules: list[rule_pool.Rule] = []
        # The judges' answers by the label alone, per version, for the images that writers look at.
        short_answers: dict[str, dict[str, str]] = {}
        sheets_had: Counter[tuple[str, ...]] = Counter()
        examples_had: Counter[tuple[str, ...]] = Counter()
        # --clusters: the training check of each rule, by version and name, so that it is paid for once. And the
        # best of several rules that validation refused together: it goes there by itself in the next step.
        checked: dict[tuple[str, str], tuple[Any, ...]] = {}
        alone: rule_pool.Rule | None = None
        idle_rounds = 0
        nothing_left = False
        for k in range(1, args.k_max + 1):
            if _STOP_REQUESTED:
                raise ExperimentStopped(f"before cycle {k}")
            if pooled and (nothing_left or idle_rounds >= args.idle_rounds and not
                           rule_pool.worth_a_check(rules, under=state["current_version"],
                                                   min_net=args.pool_min_net)):
                drafts = f"{args.writers} writers" if args.writers else "drafts by example"
                why = ("no kind of mistake was left with two lasting mistakes" if nothing_left else
                       f"{idle_rounds} round{'s' * (idle_rounds != 1)} of {drafts} in a row gave no "
                       "rule that was kept")
                state["growth_stopped"] = f"Growth ended after iteration {k - 1}: {why}."
                _phase(state["growth_stopped"])
                break
            cycle: dict[str, Any] = {
                "k": k,
                "cycle_seed": exp.cycle_seed(seed, k),
                "generator_before": _gen_id(area, state["current_version"]),
                "status": "open",
                "started_at": exp.utcnow_iso(),
                "metrics": {},
            }
            state["cycles"].append(cycle)
            base_dir = _version_dir(ROOT, state["current_version"], area)
            # With a stack open, the cycle reads and drafts against the working
            # candidate (accepted version + the waiting edits), not base_dir.
            draft_base = work_dir if (stack and work_dir is not None) else base_dir
            under = state["current_version"]
            if draft_base != base_dir:
                cycle["stack_open"] = [entry["k"] for entry in stack]
                under = (f"{state['current_version']} + {len(stack)} stacked "
                         f"edit{'s' if len(stack) != 1 else ''}")

            def _read_again(ids: list[str], side: str, reading: int, *, what: str, label: str,
                            stage: str, passes: int, note: str = "", **policy: Any) -> dict[str, Any]:
                """One more reading of some images. It never comes from the label cache.

                It is one of ``passes`` that run side by side and share the open requests.
                """
                text = (f"cycle {k}/{args.k_max}: re-asking {what}, {side} version, "
                        f"reading {reading}{note}")
                _phase(text)
                run = _label_pass(
                    models=models, area=area, sample_ids=ids, manifest=manifest,
                    concurrency=max(1, args.concurrency // passes),
                    batch_size=args.batch_size, live=live,
                    bypass_label_cache=True, policy_version=state["current_version"],
                    label=f"k{k} {label} {side} r{reading}", step=k, stage=stage,
                    on_progress=_progress_phase(text), **policy,
                )
                cost = _run_cost(run["run_id"])
                _add_cost(cost)
                return {"run_id": run["run_id"], "cost_usd": cost,
                        "errored_calls": run.get("errored_calls") or 0,
                        "votes": exp.load_votes(_run_dir(run["run_id"]))}

            def _summed_gate(before: list[list[dict[str, Any]]], after: list[list[dict[str, Any]]],
                             changed: list[str]) -> dict[str, Any]:
                return exp.summed_comparison(
                    before, after, changed, gate_truth, task=task, requests=gate_requests, about=about,
                    standing=standing, system_exclude=gate_exclude, basis=gate_basis)

            # The label that the rule under test speaks for, if it comes from the pool.
            about: str | None = None

            # 1. seeded train mini-batch under the current policy
            if pooled:
                # Every image is there from the start. A kept rule calls for new answers.
                train_ids = [i for i in fixed_batches[0] if i not in seen_votes]
            else:
                train_ids = fixed_batches[k - 1] if fixed_batches else exp.sample_train_batch(
                    train_pool, used_train_ids, seed=seed, k=k, batch_n=args.batch_n
                )
            if focused:
                cycle["focused_training"] = {name: focused[k - 1][name] for name in ("targets", "controls")}
            used_train_ids.update(train_ids)
            cycle["train_ids"] = train_ids
            screen_ids = (check_ids if pooled else
                          sorted(used_train_ids) if args.screen_scope == "seen" else train_ids)
            # After a kept rule, the images of earlier steps have no answer under the new policy yet.
            to_read = train_ids + sorted(set(screen_ids) - seen_votes.keys() - set(train_ids))
            if to_read:
                _phase(f"cycle {k}/{args.k_max}: labeling train batch ({len(to_read)}) "
                       f"under {under}")
                train_run = _label_pass(
                    models=models, area=area, sample_ids=to_read, manifest=manifest,
                    concurrency=args.concurrency, batch_size=args.batch_size, live=live,
                    policy_version=state["current_version"], label=f"k{k} train batch",
                    step=k, stage="training", start_reading=1,
                    on_progress=_progress_phase(
                        f"cycle {k}/{args.k_max}: labeling train batch under {under}"
                    ),
                    **({"policy_dir": draft_base,
                        "policy_label": f"{area}.{experiment_id}.k{k}.stack"}
                       if draft_base != base_dir else {}),
                )
                last_run_id = cycle["train_run_id"] = train_run["run_id"]
                train_cost = _run_cost(train_run["run_id"])
                _add_cost(train_cost)
                _ingest(train_run["run_id"])
                if train_run.get("errored_calls"):
                    cycle["train_errored_calls"] = train_run["errored_calls"]
                # The current policy's own votes on every training image read so far.
                seen_votes.update(_votes_by_image(train_run["run_id"], to_read))
                cycle["metrics"]["train"] = _dev_panel_metrics(
                    _run_dir(train_run["run_id"]), train_ids, _sys_excl()
                )

                # 2. S1: random misalignment anchors. A missing misalignment
                # artifact means the child's auto-scoring failed — that is a
                # skipped cycle with an error, NOT "panel fully aligned".
                mis_path = _run_dir(train_run["run_id"]) / "scoring" / "misalignment.json"
                if not mis_path.exists():
                    cycle["status"] = "skipped"
                    cycle["error"] = "train run scoring failed (no misalignment artifact)"
                    cycle["metrics"]["test"] = current_test_metrics
                    cycle["generator_after"] = cycle["generator_before"]
                    cycle["closed_at"] = exp.utcnow_iso()
                    _phase(f"cycle {k}/{args.k_max}: train scoring failed — cycle skipped")
                    _sync()
                    continue
                # Protocol A: overlay the run's planted flips (sme_truth +
                # re-derived misalignment_type) on the drafter/blame/health view.
                # The on-disk artifact — what the store ingests and the SME queue
                # rebuilds from — stays clean-truth.
                mis_records = exp.corrupt_misalignment_records(
                    _load_misalignment(train_run["run_id"]), corrupt_overrides
                )
                if args.draft_scope == "batch":
                    drafted_from = set(train_ids)
                    mis_records = [r for r in mis_records if str(r["image_id"]) in drafted_from]
            else:
                # No rule was kept since the last reading, so its answers still stand.
                train_cost, mis_records = 0.0, []
                cycle["train_run_id"] = train_run["run_id"]
                cycle["metrics"]["train"] = state["cycles"][-2]["metrics"]["train"]
            draft_ids = train_ids
            if args.draft_scope == "seen":
                draft_ids = look_ids if pooled else screen_ids
                seen_records.update((str(r["image_id"]), r) for r in mis_records)
                mis_records = [seen_records[i] for i in draft_ids if i in seen_records]
            # Per-node citation stats: which nodes votes cited, wrong vs
            # right, with wrong_share + an advisory edit-type hint (split /
            # remove / clarify). The FULL table (every cited node, incl.
            # single-model rows) is recorded on the cycle for audit and node
            # health-tracking; the AGENTS get only the cross-model (>=2
            # judges) top rows — model-agnostic by construction: one judge's
            # quirks never steer the policy, a clause that misleads several
            # gets fixed once and helps them all.
            # Judge self-health for this batch: a near-constant judge has no
            # policy-text gradient — record it, tell the drafter, warn the
            # operator (measured: qwen byte-flat across three accepted edits
            # in GenAI run 5 while every reading judge improved). The flag is
            # STICKY for the run: once non-compliant, deweighted until done.
            cycle["judge_health"] = exp.judge_health(mis_records)
            newly = exp.noncompliant_judges(cycle["judge_health"]) - noncompliant
            noncompliant.update(newly)
            state["noncompliant_judges"] = sorted(noncompliant)
            for h in cycle["judge_health"]:
                if not h["compliant"]:
                    _phase(
                        f"cycle {k}/{args.k_max}: WARNING judge {h['model']} "
                        f"non-compliant — {h['top_share']:.0%} of votes are "
                        f"'{h['top_label']}'; policy edits cannot fix this judge"
                        + ("; deweighted from the system vote" if deweight else "")
                    )
            # Deweight (weight 0) non-compliant votes in the OPTIMIZATION
            # signal: blame, anchors, and eligibility are computed as if the
            # non-compliant judge never voted (run artifacts untouched).
            opt_records = exp.drafting_records(
                exp.strip_noncompliant_votes(mis_records, _sys_excl()),
                train_ids=draft_ids, abstain=task.abstain,
            )
            cycle["n_without_decision"] = len(set(draft_ids) - {r["image_id"] for r in opt_records})
            if args.sum_readings:
                # Every image that has not been read again under this policy, right or
                # wrong, so that a request holds the usual mix of ten.
                todo = [i for i in draft_ids if any(i not in votes for votes in seen_again)]
                again = _side_by_side([
                    partial(_read_again, todo, "current", n, what=f"{len(todo)} training images",
                            label="train batch", stage="training", passes=args.gate_reask, start_reading=n)
                    for n in range(2, readings + 1)]) if todo else []
                for votes, run in zip(seen_again, again):
                    votes.update(_votes_by_image(run["run_id"], todo))
                n_first = sum(bool(exp.wrong_votes(r, task.abstain)) for r in opt_records)
                opt_records = exp.drafting_records(
                    exp.drop_wavering(opt_records, [[v for i in draft_ids for v in votes[i]]
                                                    for votes in seen_again], task.abstain),
                    train_ids=draft_ids, abstain=task.abstain)
                cycle["repeated_mistakes"] = {
                    "readings": readings, "wrong_once": n_first,
                    "wrong_every_time": sum(bool(exp.wrong_votes(r, task.abstain)) for r in opt_records),
                    "runs": [{key: r[key] for key in ("run_id", "errored_calls")} for r in again],
                    "cost_usd": round(sum(r["cost_usd"] for r in again), 6)}
                train_cost += cycle["repeated_mistakes"]["cost_usd"]
            cycle["policy_blame"] = exp.policy_blame(
                opt_records, min_models=1, top_n=None
            )
            blame = [r for r in cycle["policy_blame"]
                     if r["n_models_wrong"] >= 2][:8]
            blamed_node_ids = frozenset(r["node"] for r in blame)
            # Record each node's label mix and the votes citing that node
            # on every training batch. With impurity_focus, the node with
            # the largest weighted error mass across judges becomes the
            # growth target for this cycle.
            from pipeline.experiment import purity as _purity

            purity_table = _purity.graph_node_purity(
                opt_records, classes=task.classes, positive_class=task.positive_class,
                fp_cost=args.fp_cost, abstain=task.abstain, image_ids=draft_ids,
            )
            cycle["node_purity"] = _purity.compact_purity_table(purity_table)
            growth_target = None
            focus_nodes: frozenset[str] | None = None
            if args.strategy == "impurity_focus":
                growth_target = _purity.graph_growth_target(purity_table)
                if growth_target:
                    growth_target["fp_cost"] = args.fp_cost
                    focus_nodes = frozenset({growth_target["node"]})
                cycle["growth_target"] = growth_target
            from pipeline.policy_iterator import load_policy_markdown

            def _feedback(anchors: list[dict[str, Any]]) -> dict[str, Any]:
                """What a drafter is told about the gate, this run's edits and these errors
                (docs/drafter-acceptance-review.md)."""
                if args.drafter_feedback != "on":
                    return {}
                decided = [c for c in state["cycles"]
                           if int(c.get("k") or 0) > 0
                           and c.get("status") in ("accepted", "skipped", "stacked")]
                gate_context: dict[str, Any] = {
                    "rule": exp.gate_rule_text(
                        args.gate_objective, rel_tol=args.gate_rel_tol,
                        abs_tol=args.gate_abs_tol, epsilon=args.epsilon,
                        recall_tol=args.gate_recall_tol, fpr_tol=args.gate_fpr_tol,
                        min_items=args.gate_min_items, basis=gate_basis,
                        flip_alpha=args.gate_flip_alpha, area=area, readings=readings,
                        drafter=True,
                    ),
                    "validation_images": len(test_ids),
                    **starting_rates,
                }
                if pooled:
                    with_it = min(2 * args.example_pictures, room)
                    gate_context["training_check"] = rule_pool.HOW_RULES_ARE_CHOSEN + (
                        rule_pool.SHOWN_WITH_A_RULE.format(n=with_it) if with_it else "")
                elif args.screen_alpha < 1:
                    gate_context["training_check"] = (
                        "Before validation, the policy with your rule is read on every training "
                        "image so far. It must fix more images than it breaks, by more than chance "
                        "explains, on the images you were not shown. Recall and FPR are limited at "
                        "validation only.")
                waiting = exp.stack_context(stack, stack_size=stack_size)
                if waiting:
                    gate_context["stack"] = waiting
                # Single-attempt runs can still learn from the last structural
                # rejection. These checks carry no labels or validation cases.
                previous = decided[-1].get("draft_validation") if decided else None
                if previous and previous[-1]["errors"]:
                    gate_context["previous_draft_repairs"] = (
                        [writer.repair] if cold_start else _draft_repairs(previous[-1]["errors"]))
                gated = [c for c in decided if c.get("gate")]
                if gated:
                    last_gate = gated[-1].get("gate") or {}
                    kept = gated[-1].get("status") == "accepted"
                    gate_context["current_recall"] = last_gate.get(
                        "recall_after" if kept else "recall_before")
                    gate_context["current_fpr"] = last_gate.get(
                        "fpr_after" if kept else "fpr_before")
                history = (focused_training.contrastive_history(decided)
                           if args.contrastive_drafter else exp.drafter_edit_history(decided))
                return {
                    "gate_context": gate_context,
                    "edit_history": history or None,
                    "error_mix": exp.drafter_error_mix(anchors, opt_records,
                                                       train_ids=draft_ids),
                }

            policy = load_policy_markdown(draft_base)
            # So many more labeled pictures may join. Rules that are kept in the same step share the room.
            room = (max(0, args.max_pictures - len(kg_label.example_pictures(policy))) // (args.clusters or 1)
                    if args.max_pictures else sys.maxsize)
            bundle = kg_label.name_examples_by_label(policy)
            body_edits = "\nnode_type:" in bundle
            drafter_provider = ("anthropic" if args.drafter_model.startswith("anthropic/")
                                else "openai")

            def _packet(anchors: list[dict[str, Any]], aligned_anchors: list[dict[str, Any]],
                        feedback: dict[str, Any], *, with_images: bool
                        ) -> tuple[list[dict[str, Any]], Callable[..., str], dict[str, Any] | None]:
                """The drafter's request about these examples, how to send it, and what it holds."""
                focus = None
                image_anchors, image_controls = anchors, aligned_anchors
                if live and with_images and args.drafter_images != "all":
                    from pipeline.drafter_evidence import select_focused_images

                    focus = select_focused_images(
                        anchors, aligned_anchors, train_ids=train_ids,
                        train_votes=exp.load_votes(_run_dir(train_run["run_id"])),
                        selection=args.drafter_images,
                    )
                    image_anchors = [anchors[i] for i in focus.misaligned_image_positions]
                    image_controls = [aligned_anchors[i] for i in focus.aligned_image_positions]
                anchor_images, aligned_images = (
                    _load_anchor_images(rows, train_ids=draft_ids, root=ROOT) if live and with_images else []
                    for rows in (image_anchors, image_controls))
                messages = exp.build_drafter_messages(
                    policy_markdown=bundle, body_edits=body_edits, single_rule=args.single_rule,
                    base_version=state["current_version"],
                    area=area,
                    anchors=anchors,
                    aligned_anchors=aligned_anchors,
                    max_changes=args.max_changes,
                    k=k,
                    anchor_images=anchor_images or None,
                    aligned_images=aligned_images or None,
                    provider=drafter_provider,
                    policy_blame=blame or None,
                    judge_health=cycle["judge_health"] or None,
                    **feedback,
                    growth_target=growth_target,
                    contrastive_group=cycle["focused_training"] if args.contrastive_drafter else None,
                    label_only=label_only,
                    brief_evidence=brief_evidence,
                )
                if cold_start:
                    # Keep shared image, vote and feedback assembly, replacing the
                    # old graph's domain examples and Markdown editing contract.
                    messages[0]["content"] = writer.system
                evidence = None
                if live and not gate_stack_now:
                    from pipeline.drafter_evidence import validate_packet

                    evidence = validate_packet(
                        messages, require_images=with_images, train_ids=draft_ids, focus=focus,
                    )
                chat = drafter_chat or exp.fake_drafter_callable(draft_base)
                if focus is not None or (live and (args.contrastive_drafter or cold_start)):
                    from pipeline.drafter_evidence import guard_drafter_retries

                    chat = guard_drafter_retries(chat, messages, train_ids=sorted({*draft_ids, *screen_ids}))
                return messages, chat, evidence

            drafter_request: dict[str, Any] = {
                "model_id": args.drafter_model,
                "reasoning_effort": "high", "timeout_s": 300.0, "retries": DRAFT_RETRIES,
                "backoff_s": 2.0,
                **({"reasoning_effort_override": args.drafter_effort}
                   if args.drafter_effort else {}),
                # OpenAI cache routing: the drafter prefix (system + policy
                # bundle) repeats across cycles while the policy is unchanged.
                "prompt_cache_key": (
                    f"rush:drafter:{args.area}:{state['current_version']}"
                    if args.drafter_model.startswith("openai/") else None
                ),
            }
            n_drafter_calls = len(usage_drafter)

            def _close_drafter_cost(cycle: dict[str, Any], n_before: int) -> float:
                # The optimizer's per-cycle spend — ledgered and recorded on
                # the cycle whether the draft parsed or not (retries of a
                # failing drafter still bill).
                rows = usage_drafter[n_before:]
                cost = _text_call_cost(args.drafter_model, rows) if rows else 0.0
                if rows:
                    _add_cost(cost)
                    _append_agent_cost(
                        exp_dir, experiment_id=experiment_id, k=k, role="drafter",
                        model_id=args.drafter_model, usage_rows=rows,
                    )
                cycle["drafter"] = {
                    "model": args.drafter_model,
                    "context": args.drafter_context,
                    "n_calls": len(rows),
                    "cost_usd": round(cost, 6),
                    "input_tokens": _sum_usage_field(rows, "input_tokens"),
                    "output_tokens": _sum_usage_field(rows, "output_tokens"),
                    "cached_input_tokens": _sum_usage_field(rows, "cached_input_tokens"),
                    "reasoning_tokens": _sum_usage_field(rows, "reasoning_tokens"),
                    "reasoning_effort": sorted({str(r["reasoning_effort"]) for r in rows
                                                if r.get("reasoning_effort")}) or None,
                    "finish_reasons": [r.get("finish_reason") for r in rows],
                }
                return cost

            gate_stack_now = False

            def _note_pool() -> None:
                state["pool"] = [rule.record() for rule in rules]

            def _placed(rule: rule_pool.Rule, base: Path | None = None) -> tuple[dict[str, str], list[str], dict]:
                """The rule and its example pictures as the next node of the current policy, or of ``base``."""
                base = base or draft_base
                files, removed, about = writer.place(
                    rule.doc, base_dir=base, reserved=look_truth,
                    examples=[(label, files_to_look_at[i]) for label, i in rule.examples])
                if isinstance(rule.kind, rule_clusters.Cluster):
                    files = rule_clusters.under_its_cluster(
                        files, rule.kind, base_dir=base, prefix=writer.prefix, area=area)
                return files, removed, about

            def _try_out(some: list[rule_pool.Rule]) -> float:
                """The judges read each rule on some of the images that writers look at.

                This only ranks the rules. With short trials the judges name the label alone. They do
                that once without a new rule, too: a rule is not blamed for what the shorter answer
                changes.
                """
                asked = [(rule, ids) for rule in some if (ids := rule_pool.trial_images(
                    rule, look_requests, lasting, look_truth, part=args.trial_part,
                    said=answers[0] if args.clusters else None))]
                if not asked:
                    return 0.0
                if live:
                    upload_photos.examples(
                        (ROOT / files_to_look_at[i] for rule, _ in asked for _, i in rule.examples), area)
                version = state["current_version"]
                short = {"judge_prompt": kg_label.LABEL_ONLY} if (
                    args.short_trials and args.judge_prompt == kg_label.BRIEF) else {}
                cost = 0.0
                if short and version not in short_answers:
                    _phase(f"cycle {k}/{args.k_max}: the judges answer without a new rule, by the label alone")
                    run = _label_pass(
                        models=models, area=area, sample_ids=look_ids, manifest=manifest,
                        concurrency=args.concurrency, batch_size=args.batch_size, live=live, policy_version=version,
                        label=f"k{k} answers without a new rule", step=k, stage="draft_check", **short)
                    cost = _run_cost(run["run_id"])
                    _add_cost(cost)
                    short_answers[version] = _answers(exp.load_votes(_run_dir(run["run_id"])), look_ids)
                before = [*answers, *([short_answers[version]] if short else [])]
                _phase(f"cycle {k}/{args.k_max}: trying out {len(asked)} rules on training images")

                def read(rule: rule_pool.Rule, ids: list[str]) -> float:
                    files, removed, _ = _placed(rule)
                    if validate_candidate(base_dir=draft_base, files=files, removed=removed):
                        rule.outcome(k, "invalid")
                        return 0.0
                    folder = exp.materialize_candidate(
                        base_dir=draft_base, out_dir=exp_dir / "candidates" / f"k{k}-{rule.name}",
                        files=files, removed=removed)
                    run = _label_pass(
                        models=models, area=area, sample_ids=ids, manifest=manifest,
                        concurrency=max(1, args.concurrency // len(asked)),
                        batch_size=args.batch_size, live=live, policy_version=version,
                        policy_dir=folder, policy_label=f"{area}.{experiment_id}.k{k}.{rule.name}",
                        label=f"k{k} rule {rule.name} tried out", step=k, stage="draft_check", **short)
                    cost = _run_cost(run["run_id"])
                    _add_cost(cost)
                    read_in = _run_dir(run["run_id"])
                    # An answer that this rule made too long or unreadable is a wrong one.
                    after = {**{i: exp.UNDECIDED for _, i in given_up(read_in)},
                             **_answers(exp.load_votes(read_in), ids)}
                    rule.trial = {"step": k, "run_id": run["run_id"], "cost_usd": round(cost, 6),
                                  **rule_pool.tried_out(rule, before, after, look_truth,
                                                        both_ways=bool(args.clusters))}
                    rule.under = version
                    return cost

                cost += sum(_side_by_side([partial(read, *one) for one in asked]))
                _note_pool()
                return cost

            def _write_rules() -> list[rule_pool.Rule]:
                """One round of new rules. The writers work side by side, each on its own kind of mistake."""
                wrong, right = rule_pool.sorted_answers(answers[0], answers[0], lasting, look_truth)
                labels = {label: label for label in task.classes}
                kinds = every_kind = question_pool.kinds_of_mistakes(wrong, labels, look_truth)
                clusters = bool(args.clusters)
                if clusters:
                    reasons = {i: " ".join(v.get("justification") or "" for v in seen_votes.get(i, [])
                                           if v.get("label") == answers[0][i]) for i in lasting}
                    every_kind = rule_clusters.clusters(kinds, {}, len(kinds))
                    kinds = rule_clusters.clusters(kinds, reasons, args.clusters, task=kg_label.task_of(area),
                                                   used={r.kind.pair for r in rules if r.status == "kept"},
                                                   had=sheets_had + examples_had)
                sheets, to_improve = [], []
                for n, (kind, turn) in enumerate(question_pool.share_out(
                        kinds, args.writers, sheets_had, each=clusters), start=1):
                    found = None if turn is None else rule_pool.to_improve(
                        rules, kind, [i for ids in right.values() for i in ids], turn)
                    to_improve.append(found)
                    sheets.append(question_pool.sheet(kind, right, labels, seed=f"{seed}:sheet:{k}:{n}", **(
                        {"wrong": found[1], "right_here": found[2]} if found else {})))
                cycle["pool"] = {"sheets": [], "n_rules": 0}
                if clusters:
                    cycle["pool"]["clusters"] = [{"cluster": one.title, "n_mistakes": len(one.mistakes)} for one in kinds]
                if not kinds:
                    return []

                def write(n: int, one: question_pool.Sheet, found: tuple[rule_pool.Rule, list[str], list[str]] | None
                          ) -> tuple[dict[str, Any], rule_pool.Rule | None]:
                    shown = {"wrong_ids": list(one.wrong), "right_ids": list(one.right_here),
                             "right_elsewhere_ids": list(one.right_elsewhere)}
                    improves = found[0].name if found else None
                    row = {"writer": n, "label": one.kind.label, "true": one.kind.true,
                           "n_mistakes": len(one.kind.mistakes), "improves": improves, **shown}
                    anchors = [look_records[i] for i in one.wrong]
                    feedback = _feedback(anchors)
                    if earlier := rule_pool.earlier(rules, one.kind):
                        feedback["gate_context"]["earlier_rules_for_these_mistakes"] = earlier
                    if found:
                        feedback["gate_context"]["rule_to_improve"] = rule_pool.improvement(found, one.right_here)
                    messages, chat, _ = _packet(
                        anchors, [look_records[i] for i in (*one.right_here, *one.right_elsewhere)],
                        feedback, with_images=args.drafter_context == "text_and_images")
                    refused: list[str] = []

                    def read(text: str) -> dict[str, str]:
                        try:
                            return writer.read(text, reserved=look_truth)
                        except ValueError as exc:
                            refused.append(str(exc))
                            raise

                    used = own_usage(usage_drafter)
                    try:
                        raw, doc, messages = call_and_parse_with_reask(
                            chat, messages, parse=read, parse_attempts=DRAFT_REPLIES, **drafter_request)
                    except Exception as exc:  # noqa: BLE001 - the other writers go on
                        _raise_if_billing(exc, f"k{k} writer {n}")
                        return {**row, "refused": refused, "error": f"{type(exc).__name__}: {exc}"[:400]}, None
                    _persist_agent_exchange(exp_dir, k=k, role=f"writer{n}", messages=messages, raw=raw)
                    rule = rule_pool.Rule(doc, one.kind, k, n, shown, improves, examples=rule_pool.pictures(
                        one, args.example_pictures, look_truth, seed=f"{seed}:pictures:{k}:{n}"))
                    return {**row, "rule_id": rule.name, "refused": refused, "error": None,
                            "cost_usd": round(_text_call_cost(args.drafter_model, used()), 6)}, rule

                found: list[rule_pool.Rule] = []
                if sheets:
                    _phase(f"cycle {k}/{args.k_max}: {len(sheets)} writers draft rules side by side")
                    written = _side_by_side([partial(write, n, *one) for n, one in
                                             enumerate(zip(sheets, to_improve), start=1)])
                    found = [rule for _, rule in written if rule is not None]
                    cycle["pool"]["sheets"] = [row for row, _ in written]
                    if not found:
                        raise ExperimentStopped(f"all {len(sheets)} writers of cycle {k} failed, the first "
                                                f"with {written[0][0]['error']}")
                # A set shows mistakes of several kinds, so it has no place in a cluster.
                of_one_kind = args.rules_by_example if clusters else (args.rules_by_example + 1) // 2
                known = {i for ids in right.values() for i in ids}
                beside = {i: other for i, other in partner.items() if other in known}
                found += [rule_pool.by_example(
                    question_pool.sheet(kind, right, labels, seed=f"{seed}:example:{k}:{n}"),
                    k, n, args.example_pictures, look_truth, seed=f"{seed}:example:{k}:{n}", beside=beside)
                    for n, (kind, _) in enumerate(question_pool.share_out(
                        kinds, of_one_kind, examples_had, each=clusters), start=1)]
                found += [rule_pool.a_set(kinds, k, n, args.example_pictures, seed=f"{seed}:example:{k}:{n}")
                          for n in range(of_one_kind + 1, args.rules_by_example + 1)]
                if args.surest_mistakes:
                    sure = {i: [one for v in seen_votes[i] if v.get("label") == answers[0][i]
                                and (one := rule_pool.sureness(v, args.sure_by)) is not None] for i in lasting}
                    surest = rule_pool.the_surest({i: (answers[0][i], fmean(sure[i] or [0.0])) for i in lasting},
                                                  look_truth, k, args.rules_by_example, args.example_pictures)
                    if not any(rule.examples == surest.examples[:room] for rule in rules):
                        found[-1] = surest    # It takes the place of the last set, so a round costs the same.
                if args.rules_by_count:
                    found += rule_pool.by_count(
                        every_kind, {i: (v["label"], v.get("confidence")) for i in look_ids
                                for v in seen_votes.get(i, []) if v.get("label") in task.classes},
                        k, look_truth, known={r.doc["rule"] for r in rules if r.under == state["current_version"]})
                found = rule_pool.that_fit(found, room)
                cycle["pool"]["n_rules"] = len(found)
                return found

            def _to_check() -> list[rule_pool.Rule]:
                """The rules worth a check, the best first. With clusters, those that can be checked side by side."""
                asked = dict(under=state["current_version"], min_net=args.pool_min_net)
                return (rule_pool.for_different_mistakes(rules, most=args.clusters, **asked) if args.clusters else
                        rule_pool.worth_a_check(rules, **asked))

            to_check: list[rule_pool.Rule] = []
            trial_cost = 0.0
            if pooled:
                version = state["current_version"]
                look_records = {str(r["image_id"]): r for r in opt_records}
                look_requests = judge_pass.requests_of(look_ids, args.batch_size)

                def _answers(votes: list[dict[str, Any]], ids: Sequence[str]) -> dict[str, str]:
                    wanted = {i: look_truth[i] for i in ids}
                    return {i: label for i, label in exp.system_decisions(
                        votes, wanted, task=task, system_exclude=gate_exclude).items() if label in task.classes}

                answers = [_answers([v for i in look_ids for v in votes.get(i, [])], look_ids)
                           for votes in (seen_votes, *seen_again)]
                lasting = {i for i in look_ids if i in look_records
                           and all(one.get(i) not in (None, look_truth[i]) for one in answers)}
                cycle["repeated_mistakes"]["to_look_at"] = len(lasting)
                try:
                    if alone:
                        to_check, alone = [alone], None
                    else:
                        trial_cost = _try_out(rule_pool.that_fit(rule_pool.to_read_again(
                            rules, under=version, most=args.writers or args.rules_by_example), room))
                        to_check = _to_check()
                        # One rule is enough for a step. With clusters, new ones are written while there is room.
                        if len(to_check) < (args.clusters or 1) and idle_rounds < args.idle_rounds:
                            idle_rounds += 1
                            written = _write_rules()
                            nothing_left = not (written or to_check)
                            rules += written
                            trial_cost += _try_out(written)
                            to_check = _to_check()
                except BaseException:
                    _close_drafter_cost(cycle, n_drafter_calls)
                    raise
                _note_pool()

            if pooled:
                def _examples(sheet: dict[str, list[str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
                    """What the writer of a rule saw. A mistake that no longer lasts has no record any more."""
                    def rows(*names: str) -> list[dict[str, Any]]:
                        return [look_records.get(i) or {"image_id": i} for name in names for i in sheet.get(name, ())]
                    return rows("wrong_ids"), rows("right_ids", "right_elsewhere_ids")

                # The rule that is checked first. None, if no rule is worth it.
                anchors, aligned_anchors = _examples(to_check[0].sheet if to_check else {})
            else:
                max_anchors = args.max_anchors
                if args.screen_alpha < 1:
                    max_anchors = min(max_anchors, exp.mistakes_to_show(
                        cycle["repeated_mistakes"]["wrong_every_time"]))
                anchors = exp.select_anchors(
                    opt_records, seed=seed, k=k, max_anchors=max_anchors,
                    train_ids=draft_ids, strategy=args.strategy,
                    blamed_nodes=blamed_node_ids or None, focus_nodes=focus_nodes,
                    preferred_errors=focused[k - 1]["targets"] if focused else (),
                )
                # Include correct calls alongside errors so the drafter can
                # preserve cases the policy already handles.
                if focus_nodes:
                    # --strategy impurity_focus: the growth target's correct calls
                    # first (the other side of its boundary), whatever the
                    # aligned mode.
                    aligned_anchors = exp.select_aligned_anchors(
                        opt_records, seed=seed, k=k, max_aligned=args.max_aligned_anchors,
                        train_ids=draft_ids, focus_nodes=focus_nodes,
                    )
                elif args.aligned_mode == "contrast":
                    aligned_anchors = exp.select_contrast_aligned_anchors(
                        opt_records, anchors, seed=seed, k=k,
                        max_aligned=args.max_aligned_anchors, train_ids=draft_ids,
                        preferred_controls=focused[k - 1]["controls"] if focused else (),
                    )
                else:
                    aligned_anchors = exp.select_aligned_anchors(
                        opt_records, seed=seed, k=k, max_aligned=args.max_aligned_anchors,
                        train_ids=draft_ids,
                    )
                if args.aligned_mode == "contrast":
                    aligned_anchors = exp.diverse_controls(aligned_anchors, opt_records, train_ids=draft_ids)
            eligible = [
                r for r in opt_records
                if r.get("misalignment_type") != "all_agree"
                and str(r.get("image_id")) in set(draft_ids)
            ]
            cycle["n_misaligned"] = len(eligible)
            # Compact anchor records so the ledger can show WHICH images drove
            # the edit (thumbnail path, truth, each judge's wrong/right vote).
            def _compact(anchor: dict[str, Any]) -> dict[str, Any]:
                return {
                    "image_id": anchor.get("image_id"),
                    "repo_rel_path": anchor.get("repo_rel_path"),
                    "sme_truth": anchor.get("sme_truth"),
                    "misalignment_type": anchor.get("misalignment_type"),
                    "severity": anchor.get("severity"),
                    "votes": [
                        {
                            "model": v.get("labeler_id") or v.get("model_id"),
                            "label": v.get("label"),
                            "confidence": v.get("confidence"),
                        }
                        for v in (anchor.get("votes") or [])
                    ],
                }

            def _note_examples(anchors: list[dict[str, Any]], aligned_anchors: list[dict[str, Any]]) -> None:
                cycle["anchor_ids"] = [str(a.get("image_id")) for a in anchors]
                cycle["aligned_anchor_ids"] = [str(a.get("image_id")) for a in aligned_anchors]
                cycle["anchors"] = [_compact(a) for a in anchors]
                cycle["aligned_anchors"] = [_compact(a) for a in aligned_anchors]

            _note_examples(anchors, aligned_anchors)
            # With a stack open, a batch the working candidate reads without a
            # mistake is the moment to judge the stack: it goes to the gate
            # now instead of waiting for a draft that has nothing to fix.
            gate_stack_now = not anchors and bool(stack)
            if not anchors and not stack and not pooled:
                cycle["status"] = "no_misalignments" if opt_records else "skipped"
                if not opt_records:
                    cycle["error"] = "No eligible training votes after exclusions"
                cycle["metrics"]["test"] = current_test_metrics
                cycle["generator_after"] = cycle["generator_before"]
                cycle["closed_at"] = exp.utcnow_iso()
                _phase(f"cycle {k}/{args.k_max}: no eligible errors on this batch — no edit")
                _sync()
                continue

            # 3. drafter: one clipped edit from the anchors
            cycle["aligned_mode"] = args.aligned_mode
            cycle["draft_format"] = ("single_rule" if args.single_rule else
                                     "markdown_body" if body_edits else "full_file")
            messages: list[dict[str, Any]] = []
            if not pooled:
                if not gate_stack_now:
                    _phase(f"cycle {k}/{args.k_max}: drafting edit from {len(anchors)} misaligned "
                           f"+ {len(aligned_anchors)} aligned anchors "
                           f"(max {args.max_changes} changes)")
                feedback = _feedback(anchors)
                if feedback:
                    cycle["drafter_feedback"] = {
                        "edit_history_rows": len(feedback["edit_history"] or []),
                        "error_mix": feedback["error_mix"],
                        "current_recall": feedback["gate_context"].get("current_recall"),
                        "current_fpr": feedback["gate_context"].get("current_fpr"),
                    }
                messages, chat, evidence = _packet(
                    anchors, aligned_anchors, feedback,
                    with_images=args.drafter_context == "text_and_images" and not gate_stack_now)
                if evidence is not None:
                    cycle["drafter_evidence"] = evidence

            # 3b. draft screen (docs/drafter-acceptance-review.md, fix C): the
            # judges read this cycle's training batch under each draft; a draft
            # that does not fix more of its own images than it breaks goes back
            # to the drafter with the numbers, up to --draft-attempts drafts.
            screen_on = args.draft_screen == "on"
            draft_attempts = max(1, int(args.draft_attempts)) if screen_on else 1
            screens: list[dict[str, Any]] = []
            screen_cost = trial_cost
            train_truth = _corrupted(
                exp.load_truth_labels(manifest, task=task, restrict_ids=screen_ids)
            ) if screen_on else {}

            def _shown_so_far() -> set[str]:
                return {*cycle["anchor_ids"], *cycle["aligned_anchor_ids"],
                        *(i for screen in screens for i in screen.get("counterexample_ids") or [])}

            def _read_draft(clip: dict[str, Any], attempt: int, *, about: str | None, share: int = 1, what: str = ""
                            ) -> tuple[dict[str, Any], dict[str, Any], Callable[[float | None], dict[str, Any]]]:
                """What the judges say with a draft, next to what they said before.

                Returns what goes on record about the reading, the comparison, and the verdict for a chance
                level. ``share``: so many drafts are read at the same time and share the open requests.
                """
                screen_dir = exp.materialize_candidate(
                    base_dir=draft_base,
                    out_dir=exp_dir / "candidates" / f"k{k}-screen{attempt}",
                    files=clip["files"], removed=clip["removed"],
                )
                note = (f"cycle {k}/{args.k_max}: {what or f'screening draft {attempt}/{draft_attempts}'} "
                        f"on the training {'images so far' if args.screen_scope == 'seen' else 'batch'}"
                        f" ({len(screen_ids)})")
                _phase(note)
                run = _label_pass(
                    models=models, area=area, sample_ids=screen_ids, manifest=manifest,
                    concurrency=max(1, args.concurrency // share), batch_size=args.batch_size, live=live,
                    policy_version=state["current_version"], policy_dir=screen_dir,
                    policy_label=f"{area}.{experiment_id}.k{k}.screen{attempt}",
                    label=f"k{k} draft screen {attempt}",
                    step=k, stage="draft_check",
                    on_progress=_progress_phase(note),
                )
                run_cost = _run_cost(run["run_id"])
                _add_cost(run_cost)

                def _compare(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[str, Any]:
                    return exp.gate_comparison(before, after, train_truth, task=task,
                                               system_exclude=gate_exclude, basis=gate_basis)

                # The level is shared between the drafts, and a draft suits the images it was
                # written from anyway, so only the others say whether it works.
                asked = dict(requests=judge_pass.requests_of(screen_ids, args.batch_size),
                             shown=_shown_so_far(), about=about) if args.screen_alpha < 1 else {}
                votes_before = [vote for i in screen_ids for vote in seen_votes.get(i, [])]
                votes_after = exp.load_votes(_run_dir(run["run_id"]))
                comparison = _compare(votes_before, votes_after)
                first = comparison if args.sum_readings else None
                changed = exp.flipped_ids(comparison) if args.sum_readings else []
                reask: dict[str, Any] = {}
                if changed:
                    draft_policy = {"policy_dir": screen_dir,
                                    "policy_label": f"{area}.{experiment_id}.k{k}.screen{attempt}"}
                    comparison, _, _, reask = reask_flipped_gate(
                        comparison, changed, repeats=args.gate_reask, votes_before=votes_before,
                        votes_after=votes_after, compare=_compare,
                        read=lambda side, n: _read_again(
                            changed, side, n, what=f"{len(changed)} changed training images",
                            label=f"draft screen {attempt} re-ask", stage="draft_check",
                            passes=2 * args.gate_reask * share,
                            **(draft_policy if side == "candidate" else {})),
                        run_all=_side_by_side,
                        summed=lambda before, after: exp.summed_comparison(
                            before, after, changed, train_truth, task=task,
                            system_exclude=gate_exclude, basis=gate_basis, **asked))
                    run_cost += reask["cost_usd"]

                def verdict(chance_level: float | None) -> dict[str, Any]:
                    return exp.screen_draft_rule(
                        comparison, rel_tol=args.gate_rel_tol, abs_tol=args.gate_abs_tol,
                        min_items=args.gate_min_items, recall_tol=args.gate_recall_tol,
                        fpr_tol=args.gate_fpr_tol, first=first, chance_level=chance_level)

                return ({"attempt": attempt, "run_id": run["run_id"],
                         "cost_usd": round(run_cost, 6),
                         "errored_calls": run.get("errored_calls") or 0,
                         "n_changes": clip["n_applied"], "edit_summary": clip["changes"],
                         **({"reask_runs": reask["runs"]} if reask else {}),
                         "learned": exp.learned_from_edit(clip, accepted=False)}, comparison, verdict)

            def _screen_draft(clip: dict[str, Any], attempt: int) -> dict[str, Any]:
                """One draft after another. The chance level is shared between the drafts of a step."""
                read, _, verdict = _read_draft(clip, attempt, about=about)
                return {**read, **verdict(args.screen_alpha / (len(screens) + 1) if args.screen_alpha < 1 else None)}

            def _added(files: dict[str, str]) -> dict[str, Any]:
                """What ``clip_changes`` returns, for files that the program placed. No budget cuts them."""
                changes = [{"change": "added", "path": name} for name in files]
                return {"files": files, "removed": [], "n_proposed": len(files), "n_applied": len(files),
                        "clipped": False, "dropped": [], "changes": changes}

            def _placed_together(some: Sequence[rule_pool.Rule]) -> dict[str, str]:
                """The files of several rules, each placed on the policy that holds the ones before it."""
                files: dict[str, str] = {}
                folder = draft_base
                for rule in some:
                    files.update(_placed(rule, folder)[0])
                    folder = exp.materialize_candidate(
                        base_dir=draft_base, out_dir=exp_dir / "candidates" / f"k{k}-together", files=files, removed=[])
                return files

            def _check_side_by_side(some: list[rule_pool.Rule]) -> tuple[list[rule_pool.Rule], dict[str, Any]]:
                """Each rule by itself on the half that no writer saw, all at the same time, then those that passed together.

                Returns the rules that go to validation, the best one first, and their files. The last of
                ``screens`` is the reading of exactly these rules.
                """
                version = state["current_version"]
                new = {n: (rule, _added(_placed(rule)[0])) for n, rule in enumerate(some, start=1)
                       if (version, rule.name) not in checked}
                read = _side_by_side([partial(_read_draft, clip, n, about=rule.label, share=len(new))
                                      for n, (rule, clip) in new.items()]) if new else []
                for (rule, clip), found in zip(new.values(), read):
                    checked[version, rule.name] = clip, *found
                found = [checked[version, rule.name] for rule in some]
                flips = [comparison["flips"] for _, _, comparison, _ in found]
                level = rule_clusters.shared_level(
                    [one["sign_p"] if (one.get("gain") or 0) > 0 else 1.0 for one in flips], args.screen_alpha)
                passed = []
                for n, (rule, (clip, row, _, verdict)) in enumerate(zip(some, found), start=1):
                    # A check from an earlier step was paid for there.
                    screens.append({**row, "attempt": n, **({} if n in new else {"cost_usd": 0.0}),
                                    **verdict(level), "rule_id": rule.name})
                    if screens[-1]["pass"]:
                        passed.append((rule, clip, screens[-1]))
                    else:
                        rule.outcome(k, "refused in training")
                _note_pool()
                _phase(f"cycle {k}/{args.k_max}: {len(passed)} of {len(some)} rules passed the training check")
                if not passed:
                    return [], found[-1][0]
                passed.sort(key=lambda one: -one[2]["gain"])
                rules_together, best = [rule for rule, _, _ in passed], passed[0]
                if len(passed) > 1:
                    clip = _added(_placed_together(rules_together))
                    row, _, verdict = _read_draft(clip, len(some) + 1, about=None,
                                                  what=f"screening {len(passed)} rules together")
                    screen = {**row, **verdict(args.screen_alpha), "rule_ids": [rule.name for rule in rules_together]}
                    screens.append(screen)
                    if screen["pass"] and screen["gain"] > best[2]["gain"]:
                        return rules_together, clip
                    screen["pass"] = False
                    screen["reason"] += f". The best rule alone sets {best[2]['gain']} more answers right"
                # What goes to validation was read last.
                screens.remove(best[2])
                screens.append(best[2])
                return [best[0]], best[1]

            def _broken_records(screen: dict[str, Any], attempt: int) -> list[dict[str, Any]]:
                """The images this draft broke that the drafter gets to see, with the
                judges' answers under the draft."""
                records = {str(r["image_id"]): r for r in _load_misalignment(screen["run_id"])}
                screen["counterexample_ids"] = exp.pick_broken(
                    records.keys() & screen["bad_ids"], train_truth, limit=args.redraft_images,
                    shown=_shown_so_far(), seed=seed, k=k, attempt=attempt)
                return [records[i] for i in screen["counterexample_ids"]]

            clip: dict[str, Any] | None = None
            draft_exc: Exception | None = None
            draft_errors: list[str] = []
            refused: list[str] = []

            def _exchange(rule: rule_pool.Rule) -> tuple[list[dict[str, Any]], str]:
                """What its writer was sent and what came back. Nothing for a rule that has no writer."""
                if rule.by_example or rule.by_count:
                    return [], ""
                written = json.loads((exp_dir / "agents" / f"k{rule.step}-writer{rule.writer}.json").read_text(
                    encoding="utf-8"))
                return written["messages"], written["raw_response"]

            def _parse_draft(text: str) -> tuple[dict[str, str], list[str]]:
                if not args.single_rule:
                    return _proposal_from_llm_json(text, body_base=draft_base if body_edits else None)
                try:
                    parse_one = writer.parse if cold_start else rule_focus.parse_rule
                    files, removed, cycle["rule_focus"] = parse_one(
                        text, base_dir=draft_base, reserved=(r.sample_id for r in records),
                    )
                except ValueError as exc:
                    if cold_start:
                        # Say what was wrong and ask again. This does not use a draft.
                        refused.append(str(exc))
                        if len(refused) < DRAFT_REPLIES:
                            raise
                    # Use the structural repair path with fixed hints and no
                    # rejected text echoed to the writer.
                    draft_errors.append(exc.code if isinstance(exc, rule_focus.StructuralError)
                                        else "single_rule")
                    return {}, []
                return files, removed

            # The rules of the pool that go to validation in this step.
            group: list[rule_pool.Rule] = []
            try:
                if pooled:
                    draft_attempts = len(to_check) if args.clusters else min(draft_attempts, len(to_check))
                if args.clusters and to_check:
                    group, clip = _check_side_by_side(to_check)
                    screen_cost += sum(screen["cost_usd"] for screen in screens)
                    if group:
                        about = group[0].label if len(group) == 1 else None
                        cycle["rule_ids"] = [rule.name for rule in group]
                        cycle["rule_focus"] = _placed(group[0])[2] if len(group) == 1 else {
                            "summary": f"{len(group)} rules at once: " + "; ".join(r.doc["title"] for r in group),
                            "change": "added"}
                        draft_errors = validate_candidate(base_dir=draft_base, files=clip["files"], removed=[])
                        cycle["draft_validation"] = [{"attempt": 1, "passed": not draft_errors, "errors": draft_errors}]
                        messages, raw = _exchange(group[0])
                        _persist_agent_exchange(exp_dir, k=k, role="drafter", messages=messages, raw=raw)
                        anchors, aligned_anchors = _examples({
                            name: sorted({i for rule in group for i in rule.sheet.get(name, ())})
                            for name in ("wrong_ids", "right_ids", "right_elsewhere_ids")})
                        _note_examples(anchors, aligned_anchors)
                for attempt in range(1, (0 if gate_stack_now or args.clusters else draft_attempts) + 1):
                    _check_cap(f"k{k} draft {attempt}")
                    cycle.pop("rule_focus", None)
                    draft_errors = []
                    refused = []
                    if pooled:
                        # The rule was written before. Its writer's exchange goes on record here.
                        rule = to_check[attempt - 1]
                        group, about = [rule], rule.label
                        proposed_files, removed, cycle["rule_focus"] = _placed(rule)
                        messages, raw = _exchange(rule)
                        _note_examples(*_examples(rule.sheet))
                    else:
                        try:
                            # Other single-rule drafts use only the configured draft attempts.
                            # Legacy syntax retries stay unchanged.
                            raw, (proposed_files, removed), messages = call_and_parse_with_reask(
                                chat, messages, parse=_parse_draft,
                                parse_attempts=1 if args.single_rule and not cold_start else DRAFT_REPLIES,
                                on_parse_retry=lambda attempt, exc: _phase(
                                    f"cycle {k}/{args.k_max}: drafter reply unparseable "
                                    f"(attempt {attempt}/3: {str(exc)[:80]}) — re-asking"
                                ),
                                **drafter_request,
                            )
                        except Exception as exc:  # noqa: BLE001 - a bad draft skips the cycle
                            _raise_if_billing(exc, f"k{k} drafter")
                            draft_exc = exc
                            break
                    _persist_agent_exchange(exp_dir, k=k, role="drafter", messages=messages,
                                            raw=raw)
                    # One change of a graph with themes can touch several files. The program names them.
                    clip = exp.clip_changes(
                        proposed_files, removed, base_dir=draft_base,
                        max_changes=exp.MAX_CHANGES_HARD_CAP if args.themes else args.max_changes,
                    )
                    if not draft_errors and clip["n_applied"] == 0:
                        break
                    # Check the actual clipped overlay, including references to
                    # edits dropped by the file budget. Even unscreened edits and
                    # gate-off runs must pass before any judge sees a draft.
                    draft_errors = draft_errors or validate_candidate(
                        base_dir=draft_base, files=clip["files"], removed=clip["removed"],
                    )
                    cycle.setdefault("draft_validation", []).append({
                        "attempt": attempt, "passed": not draft_errors, "errors": draft_errors,
                        **({"refused": refused} if refused else {}),
                    })
                    if draft_errors:
                        _phase(f"cycle {k}/{args.k_max}: draft {attempt} failed structural "
                               f"validation ({', '.join(draft_errors)})")
                        if attempt == draft_attempts:
                            break
                        # Spend only an already configured attempt. Avoid echoing
                        # rejected policy content or diagnostic comments.
                        messages = messages + [{"role": "user", "content": json.dumps({
                            "cycle_k": k, "redraft_attempt": attempt + 1,
                            "instruction": "The previous edit failed structural validation. "
                                           "Draft a corrected change from the original policy. "
                                           "Return only JSON in the original format.",
                            "repairs": ([refused[-1] if refused else writer.repair] if cold_start
                                        else _draft_repairs(draft_errors)),
                        })}]
                        continue
                    if not screen_on:
                        break
                    screen = _screen_draft(clip, attempt)
                    if args.contrastive_drafter:
                        screen["rule_summary"] = cycle["rule_focus"]["summary"]
                        screen["contrasts"] = focused_training.screen_contrasts(screen, cycle)
                    if pooled:
                        screen["rule_id"] = rule.name
                        if not screen["pass"]:
                            rule.outcome(k, "refused in training")
                            _note_pool()
                    screen_cost += screen["cost_usd"]
                    screens.append(screen)
                    _phase(f"cycle {k}/{args.k_max}: draft {attempt} screen "
                           f"{'passed' if screen['pass'] else 'failed'} ({screen['reason']})")
                    if screen["pass"] or attempt == draft_attempts:
                        break
                    if pooled:
                        continue
                    broken = _broken_records(screen, attempt)
                    feedback_text = exp.rule_redraft_message(
                        screen, k=k, attempt=attempt, attempts=draft_attempts,
                        every_image_so_far=args.screen_scope == "seen",
                        seen_ids=_shown_so_far(), broken=broken, readings=readings,
                    ) if cold_start and not args.contrastive_drafter else exp.drafter_screen_message(
                        screen, k=k, attempt=attempt, attempts=draft_attempts,
                        shown_ids=(set(cycle["anchor_ids"] + cycle["aligned_anchor_ids"])
                                   if args.contrastive_drafter else None),
                        broken=broken, readings=readings)
                    parts = [{"type": "text", "text": feedback_text}]
                    if live:
                        exp.append_image_parts(
                            parts, _load_anchor_images(broken, train_ids=screen_ids, root=ROOT),
                            provider=drafter_provider, lead=exp.BROKEN_LEAD)
                    messages = messages + [
                        {"role": "assistant", "content": (raw or "")[:12000]},
                        {"role": "user", "content": parts if len(parts) > 1 else feedback_text},
                    ]
            finally:
                # Invalid edits and interrupted screens still incur writer charges.
                drafter_cost = _close_drafter_cost(cycle, n_drafter_calls)
            if screen_on and not gate_stack_now:
                cycle["draft_screen"] = {
                    # The reading of several rules together is no further draft.
                    "attempts": draft_attempts, "n_drafts": len(to_check) if args.clusters else len(screens),
                    "passed": bool(screens and screens[-1]["pass"]),
                    "cost_usd": round(screen_cost, 6), "screens": screens,
                }
            screen_failed = bool(screens) and not screens[-1]["pass"]
            own_error: str | None = None
            if gate_stack_now:
                own_error = ("nothing misaligned in the training batch under the "
                             "stacked edits")
            elif draft_exc is not None:
                own_error = (f"drafter_error: {type(draft_exc).__name__}: "
                             f"{draft_exc}")[:400]
            elif pooled and not to_check:
                own_error = (f"no rule set {args.pool_min_net} more answers right than wrong when it "
                             "was tried out")
            else:
                assert clip is not None
                cycle["n_changes_proposed"] = clip["n_proposed"]
                cycle["n_changes_applied"] = 0 if draft_errors else clip["n_applied"]
                cycle["edit_summary"] = clip["changes"]
                cycle["edit_clipped"] = clip["clipped"]
                if draft_errors:
                    own_error = "Draft failed structural validation (" + ", ".join(draft_errors) + ")"
                elif clip["n_applied"] == 0 or screen_failed:
                    own_error = (
                        "drafter proposed no effective changes" if clip["n_applied"] == 0
                        else f"no draft passed the training screen in {len(screens)} "
                             f"attempt(s): {screens[-1]['reason']}"
                    )[:400]
            own_learned = (screens[-1]["learned"]
                           if screen_failed and draft_exc is None and not draft_errors else None)
            # The last cycle still takes a waiting stack to the gate when its
            # own draft does not join it.
            flush_stack = own_error is not None and bool(stack) and (
                k == args.k_max or gate_stack_now)
            if own_error is not None and not flush_stack:
                cycle["status"] = "skipped"
                cycle["error"] = own_error
                if own_learned is not None:
                    cycle["learned"] = own_learned
                cycle["metrics"]["test"] = current_test_metrics
                cycle["generator_after"] = cycle["generator_before"]
                cycle["cost_usd"] = round(
                    train_cost + drafter_cost + screen_cost, 6)
                cycle["closed_at"] = exp.utcnow_iso()
                _phase(f"cycle {k}/{args.k_max}: "
                       + ("drafter failed" if draft_exc is not None
                          else "draft failed structural validation" if draft_errors
                          else "no effective changes" if clip and clip["n_applied"] == 0
                          else "no draft passed the training screen") + " — cycle skipped")
                _sync()
                continue
            if flush_stack:
                cycle["own_draft"] = {"error": own_error, "learned": own_learned or []}
                _phase(f"cycle {k}/{args.k_max}: "
                       + ("nothing misaligned under the stacked edits"
                          if gate_stack_now else
                          f"this cycle's draft did not join the stack ({str(own_error)[:80]})")
                       + f"; taking the {len(stack)} waiting "
                       f"edit{'s' if len(stack) != 1 else ''} to the gate")

            # 3c. stacked drafts (--stack-size): a screened edit joins the
            # working candidate; the gate judges the stack once it is full or
            # at the last cycle.
            if stack_size > 1 and own_error is None:
                assert clip is not None
                work_dir = exp_dir / "candidates" / f"k{k}-screen{screens[-1]['attempt']}"
                stack.append({"k": k, "changes": clip["changes"]})
                stack_anchors.extend(anchors)
                cycle["learned"] = exp.learned_from_edit(clip, accepted=False)
                cycle["stack"] = {"size": stack_size, "position": len(stack),
                                  "cycles": [entry["k"] for entry in stack]}
                if len(stack) < stack_size and k < args.k_max:
                    cycle["status"] = "stacked"
                    cycle["metrics"]["test"] = current_test_metrics
                    cycle["generator_after"] = cycle["generator_before"]
                    cycle["cost_usd"] = round(
                        train_cost + drafter_cost + screen_cost, 6)
                    cycle["closed_at"] = exp.utcnow_iso()
                    _phase(f"cycle {k}/{args.k_max}: draft passed its screen and joined the "
                           f"stack ({len(stack)}/{stack_size} waiting for the gate)")
                    _sync()
                    continue
            stack_ks: list[int] = []
            if stack_size > 1:
                assert work_dir is not None
                stack_ks = [entry["k"] for entry in stack]
                gate_files, gate_removed = exp.policy_dir_changes(base_dir, work_dir)
                gate_changes = (
                    [{"change": "modified" if (base_dir / name).exists() else "added",
                      "path": name} for name in gate_files]
                    + [{"change": "removed", "path": name} for name in gate_removed]
                )
                gate_anchors = list(stack_anchors)
                cycle["stack_gate"] = {"cycles": stack_ks, "n_changes": len(gate_changes),
                                       "changes": gate_changes}
                if not gate_changes:
                    exp.resolve_stack(state["cycles"], stack_ks, outcome="cancelled out",
                                      gated_at=k)
                    stack.clear()
                    stack_anchors.clear()
                    work_dir = None
                    cycle["status"] = "skipped"
                    cycle["error"] = "the stacked edits cancel out: nothing to gate"
                    cycle["metrics"]["test"] = current_test_metrics
                    cycle["generator_after"] = cycle["generator_before"]
                    cycle["cost_usd"] = round(
                        train_cost + drafter_cost + screen_cost, 6)
                    cycle["closed_at"] = exp.utcnow_iso()
                    _phase(f"cycle {k}/{args.k_max}: the stacked edits cancel out — "
                           "cycle skipped")
                    _sync()
                    continue
                _phase(f"cycle {k}/{args.k_max}: taking the stack of cycles "
                       f"{', '.join(str(x) for x in stack_ks)} ({len(gate_changes)} "
                       f"file change{'s' if len(gate_changes) != 1 else ''}) to the gate")
            else:
                assert clip is not None
                gate_files, gate_removed = clip["files"], clip["removed"]
                gate_changes = clip["changes"]
                gate_anchors = anchors

            # 4-6. stage -> candidate eval -> gate rule. Contained per cycle:
            # a failure here archives the pending proposal, marks the CYCLE
            # failed, and moves on — it never abandons the whole experiment.
            incumbent_cost = 0.0
            try:
                from pipeline.policy_diff import ALLOWED_POLICY_MODELS

                if stack_ks:
                    # Revalidate the cumulative edit relative to the actual
                    # incumbent, including when a previous stack is flushed.
                    errors = validate_candidate(base_dir=base_dir, files=gate_files, removed=gate_removed)
                    if errors:
                        cycle["stack_gate"]["validation_errors"] = errors
                        raise ValueError("Stack failed structural validation (" + ", ".join(errors) + ")")

                proposal = propose_diff(
                    repo_root=ROOT,
                    run_id=train_run["run_id"],
                    base_version=state["current_version"],
                    domain=area,
                    model_id=(
                        args.drafter_model
                        if args.drafter_model in ALLOWED_POLICY_MODELS
                        else None
                    ),
                    proposed_files=gate_files,
                    files_removed=gate_removed,
                )
                cycle["proposal_id"] = inflight_proposal["id"] = proposal["proposal_id"]

                # 5. candidate eval on the gate partition. Fixed mode: the
                # run-long seeded partition (the stable yardstick). Resample
                # mode (--test-mode resample): a FRESH seeded partition each
                # cycle, drawn from the pool minus every train image used so
                # far (no optimization->test leakage), with the INCUMBENT
                # re-evaluated on it first — a paired eval on the same fresh
                # images, at ~+1 test eval per cycle. K-folds-over-parallel-
                # runs remains the cross-run variant of the same idea.
                gate_test_ids, gate_truth = test_ids, test_truth
                fresh_images = False
                if args.test_mode == "resample":
                    eligible_test = [
                        r for r in records
                        if r.split == "dev_golden"
                        and r.sample_id not in used_train_ids
                    ]
                    fresh_images = len(eligible_test) > args.test_n
                    if fresh_images:
                        gate_test_ids, _rest = exp.partition_test_train(
                            eligible_test, seed=exp.cycle_seed(seed, k),
                            test_n=args.test_n,
                        )
                        gate_truth = _corrupted(exp.load_truth_labels(
                            manifest, task=task, restrict_ids=gate_test_ids
                        ))
                        cycle["test_ids"] = gate_test_ids
                    else:
                        _phase(
                            f"cycle {k}/{args.k_max}: resample pool too small "
                            f"({len(eligible_test)} <= test_n, the validation (gate) size) — falling back to "
                            "the fixed partition"
                        )
                if fresh_images or picked:
                    # The gate's last reading of the current policy is of other images, or it is the one that
                    # let a rule in. That rule passed partly because the reading came out high, and next to
                    # its luck this candidate would look worse than it is.
                    which = "fresh validation (gate) images" if fresh_images else (
                        "the validation (gate) images again, after a kept rule")
                    _phase(f"cycle {k}/{args.k_max}: re-evaluating incumbent {state['current_version']} "
                           f"on {which} ({len(gate_test_ids)})")
                    incumbent_run = _label_pass(
                        models=models, area=area, sample_ids=gate_test_ids, manifest=manifest,
                        concurrency=args.concurrency, batch_size=args.batch_size, live=live,
                        bypass_label_cache=not fresh_images,
                        policy_version=state["current_version"],
                        label=f"k{k} incumbent validation (gate) eval",
                        step=k, stage="validation",
                        on_progress=_progress_phase(
                            f"cycle {k}/{args.k_max}: re-evaluating incumbent on {which}"),
                    )
                    if standing:
                        standing = exp.read_again(
                            standing, *(exp.load_votes(_run_dir(i)) for i in (
                                current_test_run_id, incumbent_run["run_id"])),
                            gate_truth, task=task, system_exclude=gate_exclude, basis=gate_basis)
                    last_run_id = cycle["test_run_id"] = current_test_run_id = incumbent_run["run_id"]
                    picked = False
                    incumbent_cost = _run_cost(current_test_run_id)
                    _add_cost(incumbent_cost)
                    _ingest(current_test_run_id)
                    if fresh_images:
                        current_test_metrics = _dev_panel_metrics(
                            _run_dir(current_test_run_id), gate_test_ids, gate_exclude)
                candidate_gen = f"{area}.{experiment_id}.k{k}"
                cycle["candidate_generator"] = candidate_gen
                candidate_dir = exp.materialize_candidate(
                    base_dir=base_dir,
                    out_dir=exp_dir / "candidates" / f"k{k}",
                    files=gate_files,
                    removed=gate_removed,
                )
                scored_candidate = candidate_contents(candidate_dir)
                _phase(f"cycle {k}/{args.k_max}: evaluating candidate on the validation (gate) set ({len(gate_test_ids)})")
                cand_run = _label_pass(
                    models=models, area=area, sample_ids=gate_test_ids, manifest=manifest,
                    concurrency=args.concurrency, batch_size=args.batch_size, live=live,
                    policy_version=state["current_version"],
                    policy_dir=candidate_dir, policy_label=candidate_gen,
                    label=f"k{k} candidate validation (gate) eval",
                    step=k, stage="validation",
                    on_progress=_progress_phase(
                        f"cycle {k}/{args.k_max}: evaluating candidate on the validation (gate) set"
                    ),
                )
                last_run_id = cycle["candidate_run_id"] = cand_run["run_id"]
                _add_cost(_run_cost(cand_run["run_id"]))
                _ingest(cand_run["run_id"])
                if cand_run.get("errored_calls"):
                    cycle["candidate_errored_calls"] = cand_run["errored_calls"]
                candidate_metrics = _dev_panel_metrics(
                    _run_dir(cand_run["run_id"]), gate_test_ids, gate_exclude
                )
                cycle["metrics"]["test_candidate"] = candidate_metrics

                # 6. the PPO gate — before/after computed over the SAME
                # images (intersection of decided system verdicts), so
                # errored calls or majority ties can't flip the gate on
                # coverage alone. Non-compliant judges are deweighted from
                # BOTH sides' system verdicts (same rule, fair comparison).
                gate_votes_before = exp.load_votes(_run_dir(current_test_run_id))
                gate_votes_after = exp.load_votes(_run_dir(cand_run["run_id"]))
                if report_panel:
                    cycle["validation_panel"] = _validation_panel(
                        gate_votes_after, gate_truth, task=task, system_exclude=gate_exclude)
                comparison = exp.gate_comparison(
                    gate_votes_before,
                    gate_votes_after,
                    gate_truth,
                    task=task,
                    system_exclude=gate_exclude,
                    basis=gate_basis,
                )
                # The one comparison that covers every image. The rule holds it to the limits too.
                first_reading = comparison if args.sum_readings else None
                # Only flips get new scored votes. In original-group mode,
                # their peers are re-read as context and billed as usual.
                reask_ids = (
                    exp.flipped_ids(comparison)
                    if args.gate_objective == "recall_fpr" and args.gate_reask else []
                )
                if reask_ids:
                    read_ids = reask_ids
                    group_counts = {}
                    if args.gate_reask_original_groups:
                        groups = original_gate_groups(records, gate_test_ids, reask_ids)
                        read_ids = [i for group in groups for i in group]
                        group_counts = _original_group_counts(
                            groups, flips=len(reask_ids), judges=len(models), repeats=args.gate_reask,
                        )

                    candidate_policy = {"policy_dir": candidate_dir, "policy_label": candidate_gen}
                    comparison, gate_votes_before, gate_votes_after, cycle["gate_reask"] = (
                        reask_flipped_gate(
                            comparison, reask_ids, repeats=args.gate_reask,
                            votes_before=gate_votes_before, votes_after=gate_votes_after,
                            read=lambda side, n: _read_again(
                                read_ids, side, n, what=f"{len(reask_ids)} flipped gate images",
                                label="gate re-ask", stage="recheck", passes=2 * args.gate_reask,
                                note=(f" ({len(read_ids)} images including context)"
                                      if group_counts else ""),
                                **(candidate_policy if side == "candidate" else {})),
                            compare=lambda b, a: exp.gate_comparison(
                                b, a, gate_truth, task=task, system_exclude=gate_exclude,
                                basis=gate_basis),
                            run_all=_side_by_side,
                            summed=(lambda before, after: _summed_gate(before, after, reask_ids))
                            if args.sum_readings else None,
                        )
                    )
                    cycle["gate_reask"].update(group_counts)
                    cycle["gate_reask"]["label_cache"] = False
                    last_run_id = cycle["gate_reask"]["runs"][-1]["run_id"]
                elif args.sum_readings:
                    # Nothing changed, so the rates stay where the last kept edit left them.
                    comparison = _summed_gate([gate_votes_before], [gate_votes_after], [])
                anchor_comparison = None
                if args.sum_readings:
                    anchor_comparison = exp.since_start(comparison)
                elif args.gate_objective == "recall_fpr":
                    anchor_comparison = (
                        comparison if current_test_run_id == anchor_test_run_id
                        else exp.gate_comparison(
                            exp.load_votes(_run_dir(anchor_test_run_id)),
                            gate_votes_after,
                            gate_truth, task=task, system_exclude=gate_exclude,
                            basis=gate_basis,
                        )
                    )
            except ExperimentStopped:
                _archive_inflight_proposal("experiment stopped")
                raise
            except Exception as cycle_exc:  # noqa: BLE001 - contain to this cycle
                _archive_inflight_proposal("cycle failed")
                if stack_ks:
                    exp.resolve_stack(state["cycles"], stack_ks, outcome="failed",
                                      gated_at=k)
                    stack.clear()
                    stack_anchors.clear()
                    work_dir = None
                cycle["status"] = "failed"
                cycle["error"] = f"{type(cycle_exc).__name__}: {cycle_exc}"[:400]
                cycle["metrics"]["test"] = current_test_metrics
                cycle["generator_after"] = cycle["generator_before"]
                cand_cost = (
                    _run_cost(cycle["candidate_run_id"])
                    if cycle.get("candidate_run_id") else 0.0
                )
                cycle["cost_usd"] = round(
                    train_cost + drafter_cost + incumbent_cost + cand_cost + screen_cost
                    + float((cycle.get("gate_reask") or {}).get("cost_usd") or 0.0), 6
                )
                cycle["closed_at"] = exp.utcnow_iso()
                _phase(f"cycle {k}/{args.k_max}: FAILED ({cycle['error']}) — continuing")
                _sync()
                continue

            value_before = comparison["value_before"]
            value_after = comparison["value_after"]
            gate_rule = None
            if args.gate_objective == "recall_fpr":
                gate_rule = exp.recall_fpr_rule(
                    comparison, rel_tol=args.gate_rel_tol, abs_tol=args.gate_abs_tol,
                    recall_tol=args.gate_recall_tol, fpr_tol=args.gate_fpr_tol,
                    min_items=args.gate_min_items, anchor=anchor_comparison,
                    first=first_reading, flip_alpha=args.gate_flip_alpha,
                )
                metric_pass = gate_rule["pass"]
            else:
                metric_pass = exp.metric_passes(value_before, value_after, epsilon=args.epsilon)
            rates_text = (
                f"recall {comparison.get('recall_before')} -> {comparison.get('recall_after')}, "
                f"FPR {comparison.get('fpr_before')} -> {comparison.get('fpr_after')}"
            )
            # Measured prompt mass — the bundle is every judge's context (a
            # 7B collapses under a bloated one; 2026-07-09 probe). Recorded on
            # every cycle (policy size over k = the parameter-count analog)
            # and handed to the gate agent as bloat-watch evidence.
            from pipeline.policy_iterator import load_policy_markdown as _lpm
            try:
                bundle_before = len(_lpm(base_dir))
                bundle_after = len(_lpm(candidate_dir))
            except Exception:  # noqa: BLE001 - evidence only, never block the gate
                bundle_before = bundle_after = None
            cycle["policy_bundle_chars"] = {
                "before": bundle_before, "candidate": bundle_after,
            }
            agent_verdict = None
            gate_error = None
            gate_raw = ""
            gate_cost = 0.0
            if gate_chat is not None:
                _phase(f"cycle {k}/{args.k_max}: gate review "
                       f"({rates_text}, F1 {value_before} -> {value_after} on "
                       f"{comparison['n_common']} common, rule "
                       f"{'pass' if metric_pass else 'fail'})")
                reviewed_cycles = set(stack_ks or [k])
                gate_messages = exp.build_gate_messages(
                    metric=("test_system_recall_fpr" if gate_rule else exp.GATE_METRIC),
                    rule_result=gate_rule,
                    training_screens=[
                        {**rows[-1], "cycle_k": row["k"]} for row in state["cycles"]
                        if row["k"] in reviewed_cycles
                        and (rows := (row.get("draft_screen") or {}).get("screens"))
                    ],
                    value_before=value_before,
                    value_after=value_after, epsilon=args.epsilon,
                    metric_pass=metric_pass,
                    metrics_before=_dev_panel_metrics(
                        _run_dir(current_test_run_id), gate_test_ids, gate_exclude),
                    metrics_after=candidate_metrics,
                    diffs=get_proposal(repo_root=ROOT, proposal_id=proposal["proposal_id"])
                    .get("diffs", []),
                    anchors=gate_anchors, k=k, comparison=comparison,
                    agent_is_sole_gate=args.gate_mode == "agent_only",
                    persona=args.gate_persona,
                    bundle_chars_before=bundle_before,
                    bundle_chars_after=bundle_after,
                    policy_blame=blame or None,
                    rule_text=exp.gate_rule_text(
                        args.gate_objective, rel_tol=args.gate_rel_tol,
                        abs_tol=args.gate_abs_tol, epsilon=args.epsilon,
                        recall_tol=args.gate_recall_tol, fpr_tol=args.gate_fpr_tol,
                        min_items=args.gate_min_items, basis=gate_basis,
                        flip_alpha=args.gate_flip_alpha, area=area, readings=readings,
                    ),
                )
                n_gate_calls = len(usage_gate)
                try:
                    gate_raw = _call_chat_with_retries(
                        gate_chat, gate_messages, model_id=args.gate_model,
                        reasoning_effort="high", timeout_s=120.0, retries=2, backoff_s=2.0,
                        # Gate packets are mostly unique per cycle; the shared
                        # prefix is the system prompt — still worth routing.
                        prompt_cache_key=(
                            f"rush:gate:{args.area}"
                            if args.gate_model.startswith("openai/") else None
                        ),
                    )
                    agent_verdict = exp.parse_gate_response(gate_raw)
                    _persist_agent_exchange(
                        exp_dir, k=k, role="gate", messages=gate_messages, raw=gate_raw
                    )
                except Exception as gate_exc:  # noqa: BLE001 - rule carries the decision
                    _raise_if_billing(gate_exc, f"k{k} gate agent")
                    gate_error = f"{type(gate_exc).__name__}: {gate_exc}"[:400]
                if usage_gate[n_gate_calls:]:
                    gate_cost = _text_call_cost(args.gate_model, usage_gate[n_gate_calls:])
                    _add_cost(gate_cost)
                    _append_agent_cost(
                        exp_dir, experiment_id=experiment_id, k=k, role="gate",
                        model_id=args.gate_model, usage_rows=usage_gate[n_gate_calls:],
                    )

            if args.gate_mode in {"off", "agent_only"} and value_after is None:
                # Even without the metric rule enforced, an edit whose candidate
                # eval produced no decided system verdicts is unmeasurable —
                # never applied (the critic cannot outvote missing evidence).
                outcome = {
                    "decision": "skip",
                    "decided_by": "metric_rule",
                    "rationale": f"gate mode {args.gate_mode}, but the candidate "
                                 "produced no decided system verdicts on validation (gate) — an "
                                 "unmeasurable edit is never applied",
                    "risk_flags": [],
                }
            else:
                outcome = exp.resolve_gate_decision(
                    metric_pass=metric_pass, agent=agent_verdict,
                    gate_off=args.gate_mode == "off",
                    agent_only=args.gate_mode == "agent_only",
                    rule_reason=(gate_rule or {}).get("reason"),
                )
            cycle["gate"] = {
                "metric": (exp.GATE_METRIC if args.gate_objective == "macro_f1"
                           else "test_system_recall_fpr"),
                "objective": args.gate_objective,
                "scorer": exp.SYSTEM_SCORER,
                "rule": gate_rule,
                "rel_tol": args.gate_rel_tol,
                "abs_tol": args.gate_abs_tol,
                "recall_tol": args.gate_recall_tol,
                "fpr_tol": args.gate_fpr_tol,
                "min_items": args.gate_min_items,
                "flip_alpha": args.gate_flip_alpha,
                "flips": comparison.get("flips"),
                "reask": args.gate_reask,
                "basis": gate_basis,
                "system_exclude": sorted(gate_exclude),
                "recall_before": comparison.get("recall_before"),
                "recall_after": comparison.get("recall_after"),
                "fpr_before": comparison.get("fpr_before"),
                "fpr_after": comparison.get("fpr_after"),
                "value_before": value_before,
                "value_after": value_after,
                "comparison": comparison,
                "epsilon": args.epsilon,
                "metric_pass": metric_pass,
                "decision": outcome["decision"],
                "decided_by": outcome["decided_by"],
                "rationale": outcome["rationale"],
                "risk_flags": outcome["risk_flags"],
                "gate_model": args.gate_model if gate_chat is not None else None,
                "persona": args.gate_persona if gate_chat is not None else None,
                "cost_usd": round(gate_cost, 6),
                "error": gate_error,
                "raw_response": gate_raw[:2000],
            }

            # 7. apply or archive. accept_proposal failures (e.g. a human
            # accepted a web proposal mid-run and moved the latest version)
            # stay experiment-fatal: the premise of the run is broken.
            inflight_proposal["id"] = None
            if outcome["decision"] == "accept":
                accepted = accept_proposal(
                    repo_root=ROOT, proposal_id=proposal["proposal_id"],
                    # Fixed-k=0 runs branch from the constant baseline, so the
                    # stale-base guard would otherwise abort run #2's first
                    # accept once run #1 minted a newer version.
                    allow_branch=True,
                    expected_candidate=scored_candidate,
                    # v<run>.<k> identifies the accepting run and cycle.
                    # Use the global version sequence on a name collision.
                    new_version=f"v{state['run_number']}.{k}",
                )
                state["current_version"] = accepted["new_version"]
                cycle["new_version"] = accepted["new_version"]
                cycle["generator_after"] = _gen_id(area, accepted["new_version"])
                cycle["status"] = "accepted"
                current_test_metrics = candidate_metrics
                current_test_run_id = cand_run["run_id"]
                # A gate that is off keeps every edit, so its readings are not picked for their luck.
                picked = args.gate_mode != "off"
                if args.sum_readings:
                    standing = comparison
                # The training check has a reading under the new policy already. It is not kept: the
                # rule passed partly because that reading came out high, and later drafts would look
                # worse next to its luck. So the next step reads all training images again.
                for stored in (seen_votes, seen_records, *seen_again):
                    stored.clear()
                _phase(
                    f"cycle {k}/{args.k_max}: ACCEPTED -> {accepted['new_version']} "
                    f"({rates_text}, system F1 {value_before} -> {value_after}, "
                    f"{len(gate_changes)} change{'s' if len(gate_changes) != 1 else ''})"
                )
            else:
                try:
                    reject_proposal(repo_root=ROOT, proposal_id=proposal["proposal_id"])
                except Exception as reject_exc:  # noqa: BLE001 - archive is best effort
                    print(f"[experiment] warning: reject_proposal failed: {reject_exc}",
                          file=sys.stderr, flush=True)
                cycle["generator_after"] = cycle["generator_before"]
                cycle["status"] = "skipped"
                _phase(
                    f"cycle {k}/{args.k_max}: skipped ({outcome['decided_by']}; "
                    f"{rates_text}, system F1 {value_before} -> {value_after})"
                )
            if own_error is None:
                assert clip is not None
                cycle["learned"] = exp.learned_from_edit(
                    clip, accepted=outcome["decision"] == "accept"
                )
            if pooled:
                kept = outcome["decision"] == "accept"
                if kept or len(group) == 1:
                    for rule in group:
                        rule.outcome(k, "kept" if kept else "refused at validation")
                else:
                    # One of them may be to blame. The best goes there by itself next, the others stay in the pool.
                    alone = group[0]
                    for rule in group:
                        rule.tried.append({"step": k, "outcome": "refused at validation", "rules": len(group)})
                _note_pool()
                if kept:
                    idle_rounds = 0
            if stack_ks:
                exp.resolve_stack(
                    state["cycles"], stack_ks,
                    outcome="kept" if outcome["decision"] == "accept" else "rejected",
                    gated_at=k,
                )
                stack.clear()
                stack_anchors.clear()
                work_dir = None
            cycle["metrics"]["test"] = current_test_metrics
            cycle["cost_usd"] = round(
                train_cost + _run_cost(cand_run["run_id"])
                + incumbent_cost + drafter_cost + gate_cost + screen_cost
                + float((cycle.get("gate_reask") or {}).get("cost_usd") or 0.0), 6
            )
            cycle["closed_at"] = exp.utcnow_iso()
            _sync()

        if pooled:
            state.setdefault("growth_stopped", f"All {args.k_max} iterations ran.")
        if stack:
            # A stack the gate never judged (the last cycle stopped before its
            # draft: scoring failed or nothing was misaligned).
            left = [entry["k"] for entry in stack]
            exp.resolve_stack(state["cycles"], left, outcome="not gated", gated_at=None)
            state["stack_not_gated"] = left
            _phase(f"the run ended with {len(left)} stacked edit"
                   f"{'s' if len(left) != 1 else ''} the gate never judged "
                   f"(cycles {', '.join(str(x) for x in left)})")
            stack.clear()
            _sync()

        # ---- optional locked-holdout before/after readout
        if args.holdout_final and holdout_ids:
            holdout: dict[str, Any] = {"n": len(holdout_ids)}
            # Bind into state BEFORE the legs run: a stop/failure between the
            # 'start' and 'final' passes must not discard the paid readout.
            state["holdout"] = holdout
            plan = [("start", base_version)]
            if state["current_version"] != base_version:
                plan.append(("final", state["current_version"]))
            for tag, version in plan:
                _phase(f"locked benchmark readout: {version} on the holdout pool ({len(holdout_ids)})")
                run = _label_pass(
                    models=models, area=area, sample_ids=holdout_ids, manifest=manifest,
                    concurrency=args.concurrency, batch_size=args.batch_size, live=live,
                    policy_version=version, allow_holdout=True,
                    label=f"locked benchmark (holdout) eval {version}",
                    step=len(state["cycles"]) - 1, stage="benchmark",
                    on_progress=_progress_phase(f"locked benchmark readout: {version}"),
                )
                last_run_id = run["run_id"]
                _add_cost(_run_cost(run["run_id"]))
                _ingest(run["run_id"])
                holdout[tag] = {
                    "version": version,
                    "run_id": run["run_id"],
                    "metrics": exp.load_run_panel_metrics(
                        _run_dir(run["run_id"]), manifest, task=task,
                        restrict_ids=holdout_ids,
                    ),
                }
            if "final" not in holdout:
                # No accepted edits: final == start, no second spend needed.
                holdout["final"] = holdout["start"]

        # ---- optional FIXED cross-run benchmark readout (same images every
        # run; the numbers that compare run numbers / strategies fairly).
        if args.validation_final and validation_ids:
            benchmark: dict[str, Any] = {"n": len(validation_ids),
                                         "split": validation_split_name}
            # Same partial-persistence contract as the holdout block above.
            state["benchmark"] = benchmark
            plan = [("start", base_version)]
            if state["current_version"] != base_version:
                plan.append(("final", state["current_version"]))
            for tag, version in plan:
                _phase(f"benchmark readout: {version} on the fixed benchmark set "
                       f"({len(validation_ids)})")
                run = _label_pass(
                    models=models, area=area, sample_ids=validation_ids, manifest=manifest,
                    concurrency=args.concurrency, batch_size=args.batch_size, live=live,
                    policy_version=version, allow_holdout=True,
                    label=f"benchmark eval {version}",
                    step=len(state["cycles"]) - 1, stage="benchmark",
                    on_progress=_progress_phase(f"benchmark readout: {version}"),
                )
                last_run_id = run["run_id"]
                _add_cost(_run_cost(run["run_id"]))
                _ingest(run["run_id"])
                benchmark[tag] = {
                    "version": version,
                    "run_id": run["run_id"],
                    "metrics": exp.load_run_panel_metrics(
                        _run_dir(run["run_id"]), manifest, task=task,
                        restrict_ids=validation_ids,
                    ),
                }
            if "final" not in benchmark:
                benchmark["final"] = benchmark["start"]

        state["status"] = "completed"
    except ExperimentStopped as stop_exc:
        state["status"] = "stopped"
        if isinstance(stop_exc, BillingRefused):
            # The store's status list has no billing value, so the reason
            # rides beside "stopped".
            state["stop_reason"] = "billing_refusal"
            state["error"] = f"billing refusal at {stop_exc}: {stop_exc.detail}"[:600]
            print(f"[experiment] STOPPED, provider billing or access refused: "
                  f"{state['error']}", file=sys.stderr, flush=True)
        elif isinstance(stop_exc, CostCapReached):
            state["stop_reason"] = "cost_cap"
            state["error"] = f"stopped before {stop_exc}"[:600]
            print(f"[experiment] STOPPED {state['error']}", file=sys.stderr, flush=True)
        _archive_inflight_proposal("experiment stopped")
        if state["cycles"] and state["cycles"][-1].get("status") == "open":
            state["cycles"][-1]["status"] = "stopped"
            state["cycles"][-1]["closed_at"] = exp.utcnow_iso()
        exit_status = 4 if isinstance(stop_exc, BillingRefused) else 130
    except Exception as exc:  # noqa: BLE001 - finalize state, then re-raise info
        state["status"] = "failed"
        state["error"] = f"{type(exc).__name__}: {exc}"[:600]
        _archive_inflight_proposal("experiment failed")
        if state["cycles"] and state["cycles"][-1].get("status") == "open":
            state["cycles"][-1]["status"] = "failed"
            state["cycles"][-1]["error"] = state["error"]
            state["cycles"][-1]["closed_at"] = exp.utcnow_iso()
        print(f"[experiment] FAILED: {state['error']}", file=sys.stderr, flush=True)
        exit_status = 1

    state["finished_at"] = exp.utcnow_iso()
    accepted_cycles = [c for c in state["cycles"] if c.get("status") == "accepted"]
    state["phase"] = (
        f"{state['status']}: {len(accepted_cycles)} accepted / "
        f"{max(0, len(state['cycles']) - 1)} cycles, "
        f"{state['base_version']} -> {state['current_version']}"
    )
    # SME re-adjudication queue: every image whose latest evaluation in this
    # run is still misaligned (train under the cycle's policy in force,
    # test/holdout/benchmark under the final policy), with the consensus /
    # confidence / difficulty / gradient rank signals the queue tab sorts by.
    try:
        state["readjudication"] = exp.build_readjudication(
            state, load_misalignment=_load_misalignment,
            sha_by_image={r.sample_id: r.sha256 for r in records},
        )
        print(f"[experiment] flagged {state['readjudication']['n_flagged']} "
              "image(s) for SME re-adjudication", flush=True)
    except Exception as exc:  # noqa: BLE001 - flagging must never mask run status
        print(f"[experiment] re-adjudication flagging failed: {exc}",
              file=sys.stderr, flush=True)
        state["readjudication"] = None
    # End-of-run analysis record: per-scorer baseline/final/delta test metrics
    # + run metadata, for writing cross-run analyses without re-opening cycles.
    state["summary"] = exp.build_run_summary(state)
    _sync()

    # Human-readable summary
    print(f"\n=== RUSH experiment {experiment_id} (run #{state['run_number']}, seed {seed}) ===")
    gate_desc = "OFF (structural checks still enforced)" if args.gate_mode == "off" \
        else f"{args.gate_model} ({args.gate_mode}, {args.gate_persona})"
    print(f"panel: {', '.join(models)} | gate: {gate_desc}")
    print(f"policy: {state['base_version']} -> {state['current_version']} "
          f"({len(accepted_cycles)} accepted, "
          f"{sum(1 for c in state['cycles'] if c.get('status') == 'skipped')} skipped)")
    if state.get("corrupt_labels"):
        print(f"Protocol A: rho {state['corrupt_labels']} ({state['corrupt_mode']}) — "
              f"{state['n_flipped']} label(s) flipped in memory, never persisted; "
              "NOT a clean baseline")
    for cycle in state["cycles"]:
        if cycle.get("k") == 0:
            f1 = (cycle["metrics"]["test"].get(exp.SYSTEM_SCORER) or {}).get("macro_f1")
            print(f"  k=0 baseline: validation (gate) system F1 {f1}")
            continue
        gate = cycle.get("gate") or {}
        rates = ""
        if gate.get("recall_before") is not None:
            rates = (f"recall {gate.get('recall_before')} -> {gate.get('recall_after')}, "
                     f"FPR {gate.get('fpr_before')} -> {gate.get('fpr_after')}, ")
        print(
            f"  k={cycle['k']}: {cycle.get('status')} "
            f"({rates}F1 {gate.get('value_before')} -> {gate.get('value_after')}, "
            f"{cycle.get('n_changes_applied', 0)} changes, "
            f"{cycle.get('n_misaligned', 0)} misaligned)"
        )
    print(f"total cost: ${state['cost_usd_total']:.4f} | state: "
          f"{exp.state_path(ROOT, experiment_id).relative_to(ROOT)}")

    # Machine-readable trailer (web job monitor picks the last JSON object)
    print(json.dumps({
        "kind": "experiment",
        "experiment_id": experiment_id,
        "run_id": last_run_id,
        "status": state["status"],
        "base_version": state["base_version"],
        "final_version": state["current_version"],
        "accepted": len(accepted_cycles),
        "cost_usd_total": state["cost_usd_total"],
    }))
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())
