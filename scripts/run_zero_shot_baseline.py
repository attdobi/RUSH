#!/usr/bin/env python3
"""Zero-shot Decisions API baseline: one question per image, no tree.

The out-of-the-box test the tree and the knowledge graph have to beat. Each
image of a frozen split plan's validation (gate) and benchmark sets is sent
to a Decisions API with ONE question and nothing else. ``--policy-dir`` adds
the rules of a learned graph to that question:

* binary areas (Generative_AI): a yes/no question, "Is this image
  AI-generated ... rather than a real photograph?", answered as P(yes);
* MNIST_Digits: a choice question over the digits 0 to 9, answered as a
  probability per digit plus a separate provider confidence.

The image is prepared exactly as for a judge or a tree walk
(``prepare_image_for_labeling`` with the area's size cap), one call per image.
Scores per set: accuracy at the plain rule (P(yes) >= 0.5, or the chosen digit),
recall and false-positive rate (macro over digits for MNIST), and for a
binary area the probability cut picked on the validation images and then
applied unchanged to the benchmark, plus the rank AUC. Cost is priced from
the usage each API returned, at list rates (the providers' billing pages are
the invoice).

Each API gets its own run record in ``data/zero-shot/<run id>/``:
``run.json`` (settings, question, scores, cost, time, status) and
``calls.jsonl`` (one line per image: truth, probabilities, answer, tokens,
cost, time, error).

An image that the provider's safety filter refuses stays unanswered, and the
run goes on. Such a refusal is an HTTP error without usage, and is not billed.
A call without a reply is asked once more after all the others, and has a line
of its own in ``calls.jsonl``. If that one is lost as well, the run stops.

    # free rehearsal (no call is made, answers are hash noise)
    python scripts/run_zero_shot_baseline.py --area MNIST_Digits \\
        --split-plan data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json \\
        --apis decisions/gemini-decision-2,decisions/gpt-6-luna --dry-run
    # paid, about $0.05 per API per 300 images
    python scripts/run_zero_shot_baseline.py --area MNIST_Digits --split-plan ... \\
        --apis decisions/gemini-decision-2,decisions/gpt-6-luna \\
        --live --allow-spend --max-cost-usd 0.30

Exit codes: 0 finished, 2 bad arguments, 3 stopped at the spend cap,
4 billing/access refusal, 5 missing usage, 6 incomplete answers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.code_version import code_commit  # noqa: E402
from pipeline.experiment.split_plan import load_split_plan  # noqa: E402
from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, genai_manifest_default  # noqa: E402
from pipeline.manifest import load_policy_markdown, load_records  # noqa: E402
from pipeline.providers import kg_label  # noqa: E402
from pipeline.providers.decisions import (  # noqa: E402
    DECISIONS_APIS,
    INPUT_TEXT,
    YES,
    DecisionQuestion,
    DecisionResult,
    DecisionsClient,
    zero_shot_question,
)
from pipeline.scoring.tasks import ScoringTask, task_for_area  # noqa: E402
from pipeline.scoring.thresholds import is_probability, pick_cut  # noqa: E402
from pipeline.web.demo_area import FLAG_POLICY_AREA, MNIST_POLICY_AREA  # noqa: E402

TAG = "[zero-shot]"
SETS = {"validation": "gate_ids", "benchmark": "validation_ids"}
# Before the first answer, a call is assumed to cost this much when checking
# the cap (a 1024-px image is about 1,300 input tokens at $0.10 per 1M).
FIRST_CALL_BOUND_USD = 0.0005
# How many calls without a reply a run asks again. More of them are an outage.
LOST_CALLS = 20


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _public_path(path: Path | str | None) -> str | None:
    """Repository-relative or ``~``-relative, never absolute (public repo)."""
    if path is None:
        return None
    p = Path(path).expanduser()
    if not p.is_absolute():
        return str(path)
    for base, prefix in ((ROOT, ""), (Path.home(), "~/")):
        try:
            return prefix + str(p.resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return p.name


# ---------------------------------------------------------------------------
# Scores


def predict(probabilities: dict[str, float], task: ScoringTask, cut: float = 0.5,
            *, provider_choice: str | None = None) -> str | None:
    """Use P(yes) for binary decisions and the provider's choice for digits."""
    if not probabilities or not all(is_probability(p) for p in probabilities.values()):
        return None
    if task.positive_class is not None:
        if YES not in probabilities:
            return None
        negative = next(c for c in task.classes if c != task.positive_class)
        return task.positive_class if probabilities[YES] >= cut else negative
    if not all(c in task.classes for c in probabilities):
        return None
    if provider_choice is not None:
        return provider_choice if provider_choice in probabilities else None
    best = max(probabilities.values())
    winners = [k for k, p in probabilities.items() if p == best]
    return winners[0] if len(winners) == 1 else None


def _prediction(row: dict[str, Any], task: ScoringTask, cut: float = 0.5) -> str | None:
    if row.get("error"):
        return None
    # Historical logs retained only the scorer's digit. Preserve it on replay
    # without claiming it was an explicit choice from the service.
    return predict(row["probabilities"], task, cut,
                   provider_choice=row.get("provider_choice", row.get("pred_plain_rule")))


def rates(truths: Sequence[str], preds: Sequence[str | None], task: ScoringTask) -> dict[str, Any]:
    """Accuracy, recall and FPR. Binary: on the positive class. Multiclass:
    macro means over the classes present in ``truths`` (one class against
    the rest). An unanswered image counts as wrong."""
    n = len(truths)
    right = sum(1 for t, p in zip(truths, preds) if p == t)
    out: dict[str, Any] = {"n": n, "right": right, "accuracy": right / n if n else None,
                           "unanswered": sum(1 for p in preds if p is None)}
    classes = [task.positive_class] if task.positive_class is not None else sorted(set(truths))
    recalls, fprs = [], []
    for c in classes:
        pos = [p for t, p in zip(truths, preds) if t == c]
        neg = [p for t, p in zip(truths, preds) if t != c]
        if pos:
            recalls.append(sum(1 for p in pos if p == c) / len(pos))
        if neg:
            fprs.append(sum(1 for p in neg if p == c) / len(neg))
    out["recall"] = sum(recalls) / len(recalls) if recalls else None
    out["fpr"] = sum(fprs) / len(fprs) if fprs else None
    out["recall_fpr_kind"] = "positive class" if task.positive_class else "macro over digits"
    return out


def rank_auc(scores: Sequence[float], positives: Sequence[bool]) -> float | None:
    """Probability that a random positive outscores a random negative (ties
    count half)."""
    pos = [s for s, y in zip(scores, positives) if y]
    neg = [s for s, y in zip(scores, positives) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return wins / (len(pos) * len(neg))


def _blocked(row: dict[str, Any]) -> bool:
    """Whether a safety filter refused the image."""
    return str(row.get("error")).startswith("safety_block:")


def _unpriced(rows: Sequence[dict[str, Any]]) -> int:
    """The calls that may have cost something nobody knows."""
    return sum(r.get("cost_usd") is None and not _blocked(r) for r in rows)


def score_run(rows: list[dict[str, Any]], task: ScoringTask) -> dict[str, Any]:
    """Scores per set; for a binary area the cut is picked on validation and
    applied unchanged to the benchmark."""
    out: dict[str, Any] = {}
    by_set = {s: [r for r in rows if r["set"] == s] for s in SETS}
    cut = None
    if task.positive_class is not None:
        val = [r for r in by_set["validation"] if _prediction(r, task) is not None]
        cut = pick_cut([r["probabilities"][YES] for r in val], [r["truth"] for r in val], task)
    for name, items in by_set.items():
        if not items:
            continue
        truths = [r["truth"] for r in items]
        block: dict[str, Any] = {"plain_rule": rates(truths, [_prediction(r, task)
                                                             for r in items], task)}
        answered = [r for r in items if _prediction(r, task) is not None]
        if task.positive_class is not None:
            scores = [r["probabilities"][YES] for r in answered]
            block["auc"] = rank_auc(scores, [r["truth"] == task.positive_class for r in answered])
            if cut is not None:
                block["cut_from_validation"] = {
                    "cut": cut,
                    **rates(truths, [_prediction(r, task, cut) for r in items], task)}
        conf = [r["confidence"] for r in answered if is_probability(r.get("confidence"))]
        block["mean_confidence"] = sum(conf) / len(conf) if conf else None
        bands = []
        for lo, hi in ((0.9, 1.01), (0.7, 0.9), (0.0, 0.7)):
            band = [r for r in answered if is_probability(r.get("confidence"))
                    and lo <= r["confidence"] < hi]
            bands.append({"confidence": f"{lo:.1f} to {min(hi, 1.0):.1f}", "n": len(band),
                          "right": sum(1 for r in band if _prediction(r, task)
                                       == r["truth"])})
        block["by_confidence"] = bands
        costs = [r["cost_usd"] for r in items if r.get("cost_usd") is not None]
        tokens = [r["input_tokens"] for r in items if r.get("input_tokens") is not None]
        lat = [r["latency_ms"] for r in items if r.get("latency_ms")]
        block["coverage"] = len(answered) / len(items)
        block["refusals"] = sum(r.get("error") == "refusal" for r in items)
        block["safety_blocks"] = sum(map(_blocked, items))
        block["unpriced_calls"] = _unpriced(items)
        block["known_cost_usd"] = round(sum(costs), 12)
        block["cost_usd"] = None if block["unpriced_calls"] else block["known_cost_usd"]
        block["usd_per_1000_images"] = (None if block["unpriced_calls"] else
                                         round(1000 * sum(costs) / len(items), 4))
        block["mean_input_tokens"] = round(sum(tokens) / len(tokens), 1) if tokens else None
        block["mean_call_s"] = round(sum(lat) / len(lat) / 1000, 3) if lat else None
        block["errors"] = sum(1 for r in items if r.get("error"))
        out[name] = block
    return out


# ---------------------------------------------------------------------------
# Calls


class FakeDecisions:
    """Offline stand-in: hash-noise probabilities, cost 0. For rehearsals."""

    def __init__(self, api: str) -> None:
        self.api = api

    def ask(self, image_path: Path, question: DecisionQuestion, *,
            max_image_size: tuple[int, int] = (1024, 1024)) -> DecisionResult:
        digest = hashlib.sha256(f"{self.api}|{image_path.name}".encode()).digest()
        raw = [b + 1 for b in digest[: len(question.options)]]
        total = float(sum(raw))
        probs = {o: r / total for o, r in zip(question.options, raw)}
        if question.kind == "yes_no":
            probs = {YES: raw[0] / 256.0, "no": 1.0 - raw[0] / 256.0}
        top = max(probs, key=lambda k: probs[k])
        return DecisionResult(api=self.api, probabilities=probs, top=top,
                              confidence=probs[top], input_tokens=0, cost_usd=0.0,
                              latency_ms=1)


def run_one(api: str, client: Any, items: list[dict[str, Any]], question: DecisionQuestion,
            task: ScoringTask, *, concurrency: int, max_cost_usd: float | None,
            max_image_size: tuple[int, int], calls_path: Path) -> dict[str, Any]:
    """Ask every item once; stop sending at the cap or on a billing refusal.

    A call without a reply is asked once more, after all the others.
    """
    rows: list[dict[str, Any]] = []
    spent = 0.0
    max_call = 0.0
    status = "finished"
    stop_detail = None
    started = time.monotonic()
    pending = list(items)
    lost: list[dict[str, Any]] = []
    asked_again = 0
    in_flight: dict[Future, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool, \
            calls_path.open("a", encoding="utf-8") as log:
        while pending or in_flight or lost:
            if not pending and not in_flight:
                pending, lost, asked_again = lost, [], len(lost)
            while pending and len(in_flight) < max(1, concurrency) and status == "finished":
                bound = max(max_call, FIRST_CALL_BOUND_USD)
                if max_cost_usd is not None and spent + (len(in_flight) + 1) * bound > max_cost_usd:
                    if in_flight:  # release unused reservations before deciding to stop
                        break
                    status, stop_detail = "stopped_budget", (
                        f"next call could pass the ${max_cost_usd:.2f} cap "
                        f"(spent ${spent:.4f}, {len(in_flight)} in flight)")
                    break
                item = pending.pop(0)
                in_flight[pool.submit(client.ask, item["path"], question,
                                      max_image_size=max_image_size)] = item
            if not in_flight:
                break
            done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
            for fut in done:
                item = in_flight.pop(fut)
                res: DecisionResult = fut.result()
                row = {
                    "image_id": item["image_id"], "set": item["set"], "truth": item["truth"],
                    "api": api, "probabilities": res.probabilities, "top": res.top,
                    "confidence": res.confidence,
                    "provider_choice": res.provider_choice,
                    "confidence_source": res.confidence_source,
                    "input_tokens": res.input_tokens, "cached_tokens": res.cached_tokens,
                    "cache_write_tokens": res.cache_write_tokens, "cost_usd": res.cost_usd,
                    "latency_ms": res.latency_ms, "attempts": res.attempts, "error": res.error,
                    "at": _utcnow(),
                }
                row["pred_plain_rule"] = _prediction(row, task)
                no_reply = str(res.error).startswith("provider_error:") and not res.billing
                if again := (no_reply and status == "finished" and not asked_again
                             and len(lost) < LOST_CALLS):
                    lost.append(item)
                else:
                    rows.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if res.cost_usd is not None:
                    spent += res.cost_usd
                    max_call = max(max_call, res.cost_usd)
                if res.billing and status != "stopped_billing":
                    status, stop_detail = "stopped_billing", f"{api}: {res.error}"
                elif _unpriced([row]) and not again and status != "stopped_billing":
                    status, stop_detail = "stopped_unpriced", f"{api}: missing or invalid usage"
                if status != "finished":
                    pending.clear()
                    lost.clear()
    if status == "finished" and any(r["pred_plain_rule"] is None for r in rows):
        status, stop_detail = "incomplete", "one or more questions unanswered"
    return {"rows": rows, "status": status, "stop_detail": stop_detail, "asked_again": asked_again,
            "spent_usd": round(spent, 12), "wall_s": round(time.monotonic() - started, 2)}


# ---------------------------------------------------------------------------
# CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--area", required=True)
    ap.add_argument("--split-plan", type=Path, required=True)
    ap.add_argument("--apis", required=True,
                    help=f"Comma-separated, any of {', '.join(sorted(DECISIONS_APIS))}.")
    ap.add_argument("--policy-dir", type=Path, default=None,
                    help="A graph grown from v0.0. Its rules follow the question, as the judges "
                         "get them. Default: the question alone.")
    ap.add_argument("--sets", default="validation,benchmark",
                    help="validation (the plan's gate images) and/or benchmark.")
    ap.add_argument("--limit", type=int, default=None,
                    help="First N images of each set only (smoke test).")
    ap.add_argument("--concurrency", type=int, default=16, help="Calls in flight per API.")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--image-root", type=Path, default=ROOT,
                    help="Folder the manifest's image paths are relative to (default: this "
                         "checkout). Lets a second worktree read a checkout's local images.")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Default data/zero-shot (live) or a temporary folder (dry run).")
    ap.add_argument("--dry-run", action="store_true", help="No calls; hash-noise answers.")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--allow-spend", action="store_true")
    ap.add_argument("--max-cost-usd", type=float, default=None,
                    help="Estimated spend cap over all APIs of this command (required with --live).")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.live == args.dry_run:
        print(f"{TAG} pass exactly one of --dry-run or --live", file=sys.stderr)
        return 2
    if args.live and (not args.allow_spend or args.max_cost_usd is None):
        print(f"{TAG} --live needs --allow-spend and --max-cost-usd", file=sys.stderr)
        return 2
    apis = [a.strip() for a in args.apis.split(",") if a.strip()]
    unknown = [a for a in apis if a not in DECISIONS_APIS]
    if not apis or unknown:
        print(f"{TAG} unknown API(s): {unknown or '(none given)'}", file=sys.stderr)
        return 2
    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    if not sets or any(s not in SETS for s in sets):
        print(f"{TAG} --sets takes validation and/or benchmark", file=sys.stderr)
        return 2

    if (len(set(sets)) != len(sets) or len(set(apis)) != len(apis)
            or args.concurrency <= 0 or (args.limit is not None and args.limit <= 0)
            or (args.max_cost_usd is not None and
                (not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0))):
        print(f"{TAG} require unique sets/APIs and positive finite limits", file=sys.stderr)
        return 2
    area = args.area
    task = task_for_area(area)
    if area == FLAG_POLICY_AREA and args.manifest is None:
        print(f"{TAG} {area} has no default images. Name them with --manifest.", file=sys.stderr)
        return 2
    manifest = args.manifest or (
        MNIST_SAMPLE_MANIFEST if area == MNIST_POLICY_AREA else genai_manifest_default())
    records = load_records(manifest)
    try:
        plan = load_split_plan(args.split_plan, records)
    except (OSError, ValueError) as exc:
        print(f"{TAG} bad --split-plan: {exc}", file=sys.stderr)
        return 2
    if plan.get("area") != area:
        print(f"{TAG} plan area {plan.get('area')!r} is not {area!r}", file=sys.stderr)
        return 2
    by_id = {r.sample_id: r for r in records}
    wanted = {s: list(plan[SETS[s]])[: args.limit] if args.limit else list(plan[SETS[s]])
              for s in sets}
    ids = [i for s in sets for i in wanted[s]]
    truth = exp.load_truth_labels(manifest, task=task, restrict_ids=ids)
    if any(not wanted[s] for s in sets) or any(truth.get(i) not in task.classes for i in ids):
        print(f"{TAG} empty split or missing/invalid reference label", file=sys.stderr)
        return 2
    items = [{"image_id": i, "set": s, "truth": truth[i],
              "path": args.image_root / by_id[i].repo_rel_path}
             for s in sets for i in wanted[s]]
    if args.live:
        missing = [it["image_id"] for it in items if not Path(it["path"]).is_file()]
        if missing:
            print(f"{TAG} {len(missing)} image(s) missing on disk (first: {missing[0]}); "
                  "nothing was called", file=sys.stderr)
            return 2
    from pipeline.providers.ontology import get_ontology

    max_image_size = tuple(get_ontology(area).max_image_size)
    question = zero_shot_question(task.classes, task.positive_class)
    rules: list[str] = []
    if args.policy_dir is not None:
        try:
            rules = kg_label.learned_rules(load_policy_markdown(args.policy_dir), area)
        except (OSError, ValueError) as exc:
            print(f"{TAG} bad --policy-dir: {exc}", file=sys.stderr)
            return 2
        question = replace(question, instructions=kg_label.task_with_rules(question.instructions, rules))
    out_root = args.out_dir
    if out_root is None:
        if args.dry_run:
            import tempfile

            out_root = Path(tempfile.mkdtemp(prefix="zero-shot-dry-"))
        else:
            out_root = ROOT / "data" / "zero-shot"

    remaining = args.max_cost_usd
    exit_code = 0
    for api in apis:
        run_id = f"zs-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{secrets.token_hex(3)}"
        folder = out_root / run_id
        folder.mkdir(parents=True, exist_ok=True)
        client: Any = FakeDecisions(api) if args.dry_run else DecisionsClient(api)
        started_at = _utcnow()
        result = run_one(api, client, items, question, task, concurrency=args.concurrency,
                         max_cost_usd=remaining, max_image_size=max_image_size,
                         calls_path=folder / "calls.jsonl")
        scores = score_run(result["rows"], task)
        n = len(result["rows"])
        for name, requested in wanted.items():
            block = scores.setdefault(name, {})
            block["planned"] = len(requested)
            block["attempted"] = sum(r["set"] == name for r in result["rows"])
            block["unsubmitted"] = block["planned"] - block["attempted"]
            block["coverage"] = (block["attempted"] - block.get("plain_rule", {}).get(
                "unanswered", 0)) / block["planned"]
        unpriced = _unpriced(result["rows"])
        record = {
            "schema": "rush.zero_shot_baseline/1",
            "run_id": run_id,
            "kind": "dry run (no call was made)" if args.dry_run else "live",
            "status": result["status"],
            "stop_detail": result["stop_detail"],
            "started_at": started_at,
            "finished_at": _utcnow(),
            "git_commit": code_commit(),
            "area": area,
            "api": api,
            "provider_model": DECISIONS_APIS[api]["model"],
            "price_input_per_mtok_usd": DECISIONS_APIS[api]["input_per_mtok"],
            "split_plan": _public_path(args.split_plan),
            "split_plan_fingerprint": plan.get("fingerprint"),
            "manifest": _public_path(manifest),
            "sets": {s: len(wanted[s]) for s in sets},
            "limit": args.limit,
            "question": {"name": question.name, "kind": question.kind,
                         "instructions": question.instructions,
                         "choices": [{"value": v, "description": d}
                                     for v, d in question.choices]},
            "policy": {"version": args.policy_dir.name if args.policy_dir else None, "rules": len(rules)},
            "input_text": INPUT_TEXT,
            "image_prep": {"function": "prepare_image_for_labeling",
                           "max_image_size": list(max_image_size)},
            "calls_per_image": 1,
            "concurrency": args.concurrency,
            "plain_rule": ("yes when P(yes) >= 0.5" if task.positive_class
                           else "provider choice or unique highest probability"),
            "calls": n,
            "asked_again": result["asked_again"],
            "unpriced_calls": unpriced,
            "known_cost_usd": result["spent_usd"],
            "cost_usd": None if unpriced else result["spent_usd"],
            "usd_per_1000_images": round(1000 * result["spent_usd"] / n, 4) if n and not unpriced else None,
            "wall_s": result["wall_s"],
            "wall_s_per_1000_images": round(1000 * result["wall_s"] / n, 1) if n else None,
            "scores": scores,
            "pricing_note": "List rates applied to the usage each API returned; the "
                            "providers' billing pages are the invoice.",
        }
        (folder / "run.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        bench = scores.get("benchmark", {}).get("plain_rule", {})
        price = "unknown cost" if unpriced else f"${record['cost_usd']:.4f}"
        print(f"{TAG} {api}: {record['status']}, {n}/{len(items)} calls, {price}, "
              f"benchmark {bench.get('right')} of {bench.get('n')} -> "
              f"{_public_path(folder) if not args.dry_run else folder}")
        if remaining is not None:
            remaining = max(0.0, remaining - result["spent_usd"])
        if result["status"] == "stopped_billing":
            exit_code = 4
            print(f"{TAG} STOPPED, provider billing or access refused: "
                  f"{result['stop_detail']}", file=sys.stderr)
            break
        if result["status"] == "stopped_unpriced":
            exit_code = 5
            break
        if result["status"] == "incomplete":
            exit_code = 6
        if result["status"] == "stopped_budget":
            exit_code = 3
            break
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
