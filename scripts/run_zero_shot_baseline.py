#!/usr/bin/env python3
"""Zero-shot Decisions API baseline: one question per image, no policy, no tree.

The out-of-the-box test the tree and the knowledge graph have to beat. Each
image of a frozen split plan's validation (gate) and benchmark sets is sent
to a Decisions API with ONE question and nothing else:

* binary areas (Generative_AI): a yes/no question, "Is this image
  AI-generated ... rather than a real photograph?", answered as P(yes);
* MNIST_Digits: a choice question over the digits 0 to 9, answered as a
  probability per digit plus a confidence (the winning probability).

The image is prepared exactly as for a judge or a tree walk
(``prepare_image_for_labeling`` with the area's size cap), one call per image.
Scores per set: accuracy at the plain rule (P(yes) >= 0.5, or the top digit),
recall and false-positive rate (macro over digits for MNIST), and for a
binary area the probability cut picked on the validation images and then
applied unchanged to the benchmark, plus the rank AUC. Cost is priced from
the usage each API returned, at list rates (the providers' billing pages are
the invoice).

Each API gets its own run record in ``data/zero-shot/<run id>/``:
``run.json`` (settings, question, scores, cost, time, status) and
``calls.jsonl`` (one line per image: truth, probabilities, answer, tokens,
cost, time, error).

    # free rehearsal (no call is made, answers are hash noise)
    python scripts/run_zero_shot_baseline.py --area MNIST_Digits \\
        --split-plan data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json \\
        --apis decisions/gemini-decision-2,decisions/gpt-6-luna --dry-run
    # paid, about $0.05 per API per 300 images
    python scripts/run_zero_shot_baseline.py --area MNIST_Digits --split-plan ... \\
        --apis decisions/gemini-decision-2,decisions/gpt-6-luna \\
        --live --allow-spend --max-cost-usd 0.30

Exit codes: 0 finished, 2 bad arguments, 3 stopped at the spend cap,
4 stopped on a billing or access refusal (nothing more is sent).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment.split_plan import load_split_plan  # noqa: E402
from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, genai_manifest_default  # noqa: E402
from pipeline.manifest import load_records  # noqa: E402
from pipeline.providers.decisions import (  # noqa: E402
    DECISIONS_APIS,
    INPUT_TEXT,
    YES,
    DecisionQuestion,
    DecisionResult,
    DecisionsClient,
    zero_shot_question,
)
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS, ScoringTask  # noqa: E402
from pipeline.web.demo_area import MNIST_POLICY_AREA  # noqa: E402

TAG = "[zero-shot]"
SETS = {"validation": "gate_ids", "benchmark": "validation_ids"}
# Before the first answer, a call is assumed to cost this much when checking
# the cap (a 1024-px image is about 1,300 input tokens at $0.10 per 1M).
FIRST_CALL_BOUND_USD = 0.0005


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


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------------
# Scores


def predict(probabilities: dict[str, float], task: ScoringTask, cut: float = 0.5) -> str | None:
    """The label at a cut (binary: positive when P(yes) >= cut) or the top
    class. ``None`` when the call gave no usable answer."""
    if not probabilities:
        return None
    if task.positive_class is not None:
        negative = next(c for c in task.classes if c != task.positive_class)
        return task.positive_class if probabilities.get(YES, 0.0) >= cut else negative
    return max(probabilities, key=lambda k: probabilities[k])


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


def pick_cut(scores: Sequence[float], truths: Sequence[str], task: ScoringTask) -> float | None:
    """The P(yes) cut with the best accuracy on these items; among tied cuts
    in a row, the middle one. Candidates are the observed scores."""
    if task.positive_class is None or not scores:
        return None
    candidates = sorted(set(scores))
    negative = next(c for c in task.classes if c != task.positive_class)
    accs = []
    for c in candidates:
        preds = [task.positive_class if s >= c else negative for s in scores]
        accs.append(sum(1 for p, t in zip(preds, truths) if p == t))
    best = max(accs)
    runs: list[list[int]] = []
    for i, a in enumerate(accs):
        if a == best:
            if runs and runs[-1][-1] == i - 1:
                runs[-1].append(i)
            else:
                runs.append([i])
    longest = max(runs, key=len)
    return candidates[longest[len(longest) // 2]]


def score_run(rows: list[dict[str, Any]], task: ScoringTask) -> dict[str, Any]:
    """Scores per set; for a binary area the cut is picked on validation and
    applied unchanged to the benchmark."""
    out: dict[str, Any] = {}
    by_set = {s: [r for r in rows if r["set"] == s] for s in SETS}
    cut = None
    if task.positive_class is not None:
        val = [r for r in by_set["validation"] if r["probabilities"]]
        cut = pick_cut([r["probabilities"][YES] for r in val], [r["truth"] for r in val], task)
    for name, items in by_set.items():
        if not items:
            continue
        truths = [r["truth"] for r in items]
        block: dict[str, Any] = {"plain_rule": rates(truths, [predict(r["probabilities"], task)
                                                             for r in items], task)}
        answered = [r for r in items if r["probabilities"]]
        if task.positive_class is not None:
            scores = [r["probabilities"][YES] for r in answered]
            block["auc"] = rank_auc(scores, [r["truth"] == task.positive_class for r in answered])
            if cut is not None:
                block["cut_from_validation"] = {
                    "cut": cut,
                    **rates(truths, [predict(r["probabilities"], task, cut) for r in items], task)}
        conf = [r["confidence"] for r in answered if r.get("confidence") is not None]
        block["mean_confidence"] = sum(conf) / len(conf) if conf else None
        bands = []
        for lo, hi in ((0.9, 1.01), (0.7, 0.9), (0.0, 0.7)):
            band = [r for r in answered if r.get("confidence") is not None
                    and lo <= r["confidence"] < hi]
            bands.append({"confidence": f"{lo:.1f} to {min(hi, 1.0):.1f}", "n": len(band),
                          "right": sum(1 for r in band if predict(r["probabilities"], task)
                                       == r["truth"])})
        block["by_confidence"] = bands
        costs = [r["cost_usd"] for r in items if r.get("cost_usd") is not None]
        tokens = [r["input_tokens"] for r in items if r.get("input_tokens") is not None]
        lat = [r["latency_ms"] for r in items if r.get("latency_ms")]
        block["cost_usd"] = round(sum(costs), 6)
        block["usd_per_1000_images"] = round(1000 * sum(costs) / len(items), 4) if items else None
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
    """Ask every item once; stop sending at the cap or on a billing refusal."""
    rows: list[dict[str, Any]] = []
    lock = threading.Lock()
    spent = 0.0
    max_call = 0.0
    status = "finished"
    stop_detail = None
    started = time.monotonic()
    pending = list(items)
    in_flight: dict[Future, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool, \
            calls_path.open("a", encoding="utf-8") as log:
        while pending or in_flight:
            while pending and len(in_flight) < max(1, concurrency) and status == "finished":
                bound = max(max_call, FIRST_CALL_BOUND_USD)
                if max_cost_usd is not None and spent + (len(in_flight) + 1) * bound > max_cost_usd:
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
                    "pred_plain_rule": predict(res.probabilities, task),
                    "input_tokens": res.input_tokens, "cached_tokens": res.cached_tokens,
                    "cache_write_tokens": res.cache_write_tokens, "cost_usd": res.cost_usd,
                    "latency_ms": res.latency_ms, "attempts": res.attempts, "error": res.error,
                    "at": _utcnow(),
                }
                with lock:
                    rows.append(row)
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    if res.cost_usd is not None:
                        spent += res.cost_usd
                        max_call = max(max_call, res.cost_usd)
                if res.billing and status != "stopped_billing":
                    status, stop_detail = "stopped_billing", f"{api}: {res.error}"
                    pending.clear()
    return {"rows": rows, "status": status, "stop_detail": stop_detail,
            "spent_usd": round(spent, 6), "wall_s": round(time.monotonic() - started, 2)}


# ---------------------------------------------------------------------------
# CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--area", required=True)
    ap.add_argument("--split-plan", type=Path, required=True)
    ap.add_argument("--apis", required=True,
                    help=f"Comma-separated, any of {', '.join(sorted(DECISIONS_APIS))}.")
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
                    help="Hard cap over all APIs of this command (required with --live).")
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

    area = args.area
    task = MNIST_MULTICLASS if area == MNIST_POLICY_AREA else GENAI_BINARY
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
    items = [{"image_id": i, "set": s, "truth": truth[i],
              "path": args.image_root / by_id[i].repo_rel_path}
             for s in sets for i in wanted[s] if i in truth]
    if args.live:
        missing = [it["image_id"] for it in items if not Path(it["path"]).is_file()]
        if missing:
            print(f"{TAG} {len(missing)} image(s) missing on disk (first: {missing[0]}); "
                  "nothing was called", file=sys.stderr)
            return 2
    from pipeline.providers.ontology import get_ontology

    max_image_size = tuple(get_ontology(area).max_image_size)
    question = zero_shot_question(task.classes, task.positive_class)
    out_root = args.out_dir
    if out_root is None:
        if args.dry_run:
            import tempfile

            out_root = Path(tempfile.mkdtemp(prefix="zero-shot-dry-"))
        else:
            out_root = ROOT / "data" / "zero-shot"

    remaining = args.max_cost_usd
    exit_code = 0
    summary = []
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
        record = {
            "schema": "rush.zero_shot_baseline/1",
            "run_id": run_id,
            "kind": "dry run (no call was made)" if args.dry_run else "live",
            "status": result["status"],
            "stop_detail": result["stop_detail"],
            "started_at": started_at,
            "finished_at": _utcnow(),
            "git_commit": _git_commit(),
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
            "input_text": INPUT_TEXT,
            "image_prep": {"function": "prepare_image_for_labeling",
                           "max_image_size": list(max_image_size)},
            "calls_per_image": 1,
            "concurrency": args.concurrency,
            "plain_rule": ("yes when P(yes) >= 0.5" if task.positive_class
                           else "the digit with the highest probability"),
            "calls": n,
            "cost_usd": result["spent_usd"],
            "usd_per_1000_images": round(1000 * result["spent_usd"] / n, 4) if n else None,
            "wall_s": result["wall_s"],
            "wall_s_per_1000_images": round(1000 * result["wall_s"] / n, 1) if n else None,
            "scores": scores,
            "pricing_note": "List rates applied to the usage each API returned; the "
                            "providers' billing pages are the invoice.",
        }
        (folder / "run.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        bench = scores.get("benchmark", {}).get("plain_rule", {})
        print(f"{TAG} {api}: {record['status']}, {n} calls, ${record['cost_usd']:.4f}, "
              f"benchmark {bench.get('right')} of {bench.get('n')} -> "
              f"{_public_path(folder) if not args.dry_run else folder}")
        summary.append(record)
        if remaining is not None:
            remaining = max(0.0, remaining - result["spent_usd"])
        if result["status"] == "stopped_billing":
            exit_code = 4
            print(f"{TAG} STOPPED, provider billing or access refused: "
                  f"{result['stop_detail']}", file=sys.stderr)
            break
        if result["status"] == "stopped_budget":
            exit_code = 3
            break
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
