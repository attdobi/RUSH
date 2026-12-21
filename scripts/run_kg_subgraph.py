#!/usr/bin/env python3
"""Knowledge graph with a router: the judge sees only the policy nodes that apply.

A router (the OpenAI Decisions API by default) answers one
applicability question per routed policy node for each
image ("Are any hands visible?"), all in one call. The judge then labels the
image under that sub-graph instead of the whole policy, which cuts its input
tokens. This script measures what that saves and what it costs in quality,
against the full policy, on the same images and with the same judges, one
image per judge call (a per-image prompt cannot share a batch).

Arms (``--arms``)
    full                 the whole policy bundle (the graph arm's prompt)
    subgraph             only the routed nodes (see pipeline/policy_graph/subgraph.py)
    compressed           the whole bundle in the compressed render
    subgraph_compressed  the routed nodes in the compressed render

Outputs in ``--out`` (default ``data/kg-subgraph/<id>/``): ``routing.jsonl``
(per image: every question's P(yes), the selected nodes and why, prompt
characters per arm), ``labels.jsonl`` (per image, judge and arm: label,
truth, tokens, cost, cited nodes), ``summary.json`` and ``summary.md``.

Examples
    # free: plan and assumed cost
    python scripts/run_kg_subgraph.py --split-plan data/split-plans/<plan>.json --estimate
    # free: dry run with simulated router and judges
    python scripts/run_kg_subgraph.py --split-plan data/split-plans/<plan>.json --limit 6
    # paid
    python scripts/run_kg_subgraph.py --split-plan data/split-plans/<plan>.json \\
        --live --allow-spend --max-cost-usd 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment.split_plan import load_split_plan  # noqa: E402
from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, genai_manifest_default  # noqa: E402
from pipeline.manifest import load_policy_markdown, load_records  # noqa: E402
from pipeline.policy_graph import subgraph as sg  # noqa: E402
from pipeline.policy_render import compress_policy_markdown  # noqa: E402
from pipeline.providers.base import LabelRequest  # noqa: E402
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS  # noqa: E402
from pipeline.tree.answers import (  # noqa: E402
    DECISIONS_MODELS,
    FakeRouter,
    ImageRef,
    Question,
    build_router,
    is_billing_error,
)
from pipeline.tree.crank import USD_DIGITS, router_call_counts  # noqa: E402
from pipeline.tree.model import question_id  # noqa: E402
from pipeline.tree.trace import label_metrics  # noqa: E402
from pipeline.web.demo_area import MNIST_POLICY_AREA  # noqa: E402

ARMS = ("full", "subgraph", "compressed", "subgraph_compressed")
DEFAULT_JUDGES = "openai/gpt-6-luna-low,google/gemini-3.1-flash-lite"
PROMPT_VERSION = "v0.1"
# Reader-facing names of the split-plan roles (the --role values stay as they are).
ROLE_NAMES = {"validation": "benchmark (test)", "gate": "validation (gate)", "fit": "training"}
# Prompt text that is not policy (instructions, schema) and the image, in
# tokens, for the estimate only; measured runs report real usage.
EST_NON_POLICY_TOKENS = 1_600
EST_CHARS_PER_TOKEN = 3.6
EST_ROUTER_INPUT_TOKENS = 1_800
EST_SUBGRAPH_SHARE = 0.65


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Spend:
    cap: float | None
    total: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)
    unknown_cost_calls: int = 0
    stopped_status: str | None = None

    def add(self, cost: float | None, *, error: str | None = None,
            unpriced: bool = False) -> float | None:
        """Book all replies, including those in flight when another call stopped the run."""
        with self.lock:
            if is_billing_error(error):
                self.stopped_status = "stopped_billing"
            elif unpriced and not self.stopped_status:
                self.stopped_status = "stopped_router_errors"
            if unpriced or cost is None or not math.isfinite(cost) or cost < 0:
                self.unknown_cost_calls += 1
                return None
            self.total = round(self.total + cost, USD_DIGITS)
            return cost

    def exceeded(self) -> bool:
        with self.lock:
            return self.cap is not None and self.total >= self.cap

    def skip_reason(self) -> str | None:
        with self.lock:
            if self.stopped_status:
                return f"skipped: {self.stopped_status}"
            if self.cap is not None and self.total >= self.cap:
                return "skipped: spend cap reached"
            return None


@dataclass
class Policy:
    version: str
    markdown: str
    chunks: dict[str, str]
    meta: dict[str, sg.NodeMeta]
    edges: list[dict[str, str]]
    routing: sg.Routing

    def questions(self) -> list[tuple[str, Question]]:
        return [(node_id, Question(question_id(text), text))
                for node_id, text in self.routing.applies_when.items()]


def load_policy(area: str, version: str, routing_path: Path) -> Policy:
    policy_dir = ROOT / "policy-graph" / area / version
    markdown = load_policy_markdown(policy_dir)
    chunks = sg.split_bundle(markdown)
    meta = sg.node_meta(chunks)
    routing = sg.Routing.load(routing_path)
    if routing.area != area or routing.policy_version != version:
        raise ValueError(f"{routing_path.name} routes {routing.area} {routing.policy_version}, "
                         f"not {area} {version}")
    unknown = [n for n in [*routing.always, *routing.applies_when] if n not in meta]
    if unknown:
        raise ValueError(f"routing names nodes the policy does not have: {unknown}")
    return Policy(version, markdown, chunks, meta, sg.load_edges(policy_dir), routing)


def arm_markdown(policy: Policy, selected: Sequence[str]) -> dict[str, str]:
    sub = sg.subgraph_markdown(policy.chunks, selected)
    return {
        "full": policy.markdown,
        "subgraph": sub,
        "compressed": compress_policy_markdown(policy.markdown),
        "subgraph_compressed": compress_policy_markdown(sub),
    }


# ---------------------------------------------------------------------------
# Dry-run stand-ins (no provider call)


def simulated_router(truth: Mapping[str, str], seed: int = 7, *,
                     model_id: str = "decisions/gpt-6-luna") -> FakeRouter:
    """Router whose P(yes) is a stable hash per (image, question)."""

    def _strategy(model_id: str, image: ImageRef, q: Question) -> float:
        digest = hashlib.sha256(f"{seed}|{image.key}|{q.question_id}".encode()).digest()
        return round(digest[0] / 255, 2)

    return FakeRouter(model_id, strategy=_strategy)


class SimulatedJudge:
    """Answers the truth unless the prompt is short and a hash says otherwise;
    reports input tokens from the prompt length, costs nothing."""

    def __init__(self, model_id: str, truth: Mapping[str, str], classes: Sequence[str]):
        self.model_id, self.truth, self.classes = model_id, truth, list(classes)

    def label(self, request: LabelRequest) -> Any:
        from pipeline.providers.base import LabelResponse

        right = self.truth[request.image_id]
        digest = hashlib.sha256(f"{self.model_id}|{request.image_id}".encode()).digest()
        label = right if digest[0] % 5 else next(c for c in self.classes if c != right)
        tokens = int(len(request.policy_markdown) / EST_CHARS_PER_TOKEN) + EST_NON_POLICY_TOKENS
        return LabelResponse(
            image_id=request.image_id, model_id=self.model_id, label=label, l2_label="",
            justification="simulated", confidence=0.8, difficulty="low", is_boundary=False,
            raw_provider_payload={}, error=None, latency_ms=0, attempts=1,
            input_tokens=tokens, output_tokens=200, cost_usd=0.0,
            policy_citations=["GA.root"],
        )


# ---------------------------------------------------------------------------
# The run


def route_images(policy: Policy, router: Any, images: Sequence[ImageRef], *,
                 threshold: float, spend: Spend, concurrency: int) -> list[dict[str, Any]]:
    pairs = policy.questions()
    questions = list({q.question_id: q for _, q in pairs}.values())

    def _one(image: ImageRef) -> dict[str, Any]:
        if reason := spend.skip_reason():
            return {"image_id": image.image_id, "error": reason}
        call = router.ask(image, questions)
        unpriced = bool(router_call_counts(call)["unpriced_calls"])
        cost = spend.add(call.cost_usd, error=call.error, unpriced=unpriced)
        errors = {node: call.question_errors[q.question_id] for node, q in pairs
                  if q.question_id in call.question_errors}
        # A failed question keeps its node. Valid siblings still use their own probability.
        probs = {node: None if node in errors else call.probabilities.get(q.question_id)
                 for node, q in pairs}
        selection = sg.select_nodes(probs, policy.routing, policy.meta, policy.edges,
                                    threshold=threshold)
        texts = arm_markdown(policy, selection.selected)
        return {
            "image_id": image.image_id, "router": call.model_id,
            "probabilities": probs, "threshold": threshold,
            "selected": selection.selected, "reasons": selection.reasons,
            "n_nodes": len(selection.selected), "n_nodes_total": len(policy.chunks),
            "policy_chars": {arm: len(t) for arm, t in texts.items()},
            "input_tokens": call.input_tokens, "cached_input_tokens": call.cached_input_tokens,
            "cache_write_tokens": call.cache_creation_input_tokens,
            "cost_usd": cost, "latency_ms": call.latency_ms, "error": call.error,
            "question_errors": errors, "unpriced": unpriced,
        }

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(_one, images))


def label_images(policy: Policy, routes: Sequence[Mapping[str, Any]], images: Mapping[str, ImageRef],
                 truth: Mapping[str, str], *, judges: Sequence[str], arms: Sequence[str],
                 client_for: Callable[[str], Any], area: str, spend: Spend,
                 concurrency: int) -> list[dict[str, Any]]:
    jobs: dict[str, list[tuple[Mapping[str, Any], str]]] = {j: [] for j in judges}
    for route in routes:
        if str(route.get("error") or "").startswith("skipped") or "selected" not in route:
            continue
        for judge in judges:
            for arm in arms:
                jobs[judge].append((route, arm))

    def _one(judge: str, client: Any, route: Mapping[str, Any], arm: str) -> dict[str, Any]:
        image_id = route["image_id"]
        base = {"image_id": image_id, "judge": judge, "arm": arm, "truth": truth[image_id]}
        if reason := spend.skip_reason():
            return {**base, "error": reason}
        text = arm_markdown(policy, route["selected"])[arm]
        request = LabelRequest(
            image_path=images[image_id].path, image_id=image_id, policy_markdown=text,
            policy_graph_version=f"{area}.{policy.version}+{arm}",
            prompt_version=PROMPT_VERSION, model_id=judge, area=area,
        )
        start = time.monotonic()
        if reason := spend.skip_reason():
            return {**base, "error": reason}
        response = client.label(request)
        cost = spend.add(response.cost_usd, error=response.error)
        return {
            **base, "label": response.label, "correct": response.label == truth[image_id],
            "policy_chars": len(text), "input_tokens": response.input_tokens,
            "cached_input_tokens": response.cached_input_tokens,
            "cache_write_tokens": response.cache_creation_input_tokens,
            "output_tokens": response.output_tokens, "cost_usd": cost,
            "latency_ms": response.latency_ms or int((time.monotonic() - start) * 1000),
            "citations": list(response.policy_citations or []),
            "confidence": response.confidence, "error": response.error,
        }

    results: list[dict[str, Any]] = []
    lock = threading.Lock()

    def _lane(judge: str) -> None:
        client = None if spend.skip_reason() or not jobs[judge] else client_for(judge)
        workers = 1 if judge.startswith("local/") else max(1, concurrency)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(lambda job: _one(judge, client, *job), jobs[judge]))
        with lock:
            results.extend(rows)

    threads = [threading.Thread(target=_lane, args=(j,)) for j in judges]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    order = {(r["image_id"]): i for i, r in enumerate(routes)}
    return sorted(results, key=lambda r: (order.get(r["image_id"], 0), r["judge"], r["arm"]))


def _mean(values: Sequence[float | int | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def _costs(calls: Sequence[Mapping[str, Any]]) -> tuple[float | None, float | None, int]:
    """Unknown charges invalidate totals and rates. Skipped work isn't a call."""
    unknown = sum(r.get("cost_usd") is None for r in calls)
    if unknown:
        return None, None, unknown
    total = round(math.fsum(r["cost_usd"] for r in calls), USD_DIGITS)
    return total, round(total / len(calls) * 1000, 8) if calls else None, 0


def summarize(policy: Policy, routes: Sequence[Mapping[str, Any]],
              labels: Sequence[Mapping[str, Any]], classes: Sequence[str]) -> dict[str, Any]:
    routed = [r for r in routes if "selected" in r]
    n_img = len(routed)
    router_cost, router_per_1k, unknown_costs = _costs(routed)
    errors = [e for r in routed for e in (r.get("question_errors") or {}).values()]
    share = {node: round(sum(1 for r in routed if node in r["selected"]) / n_img, 3)
             for node in policy.chunks} if n_img else {}
    selected_of = {r["image_id"]: set(r["selected"]) for r in routed}

    rows: list[dict[str, Any]] = []
    for judge in sorted({lab["judge"] for lab in labels}):
        full_cites = {lab["image_id"]: lab.get("citations") or [] for lab in labels
                      if lab["judge"] == judge and lab["arm"] == "full" and not lab.get("error")}
        full_label = {lab["image_id"]: lab.get("label") for lab in labels
                      if lab["judge"] == judge and lab["arm"] == "full"}
        for arm in ARMS:
            mine = [lab for lab in labels if lab["judge"] == judge and lab["arm"] == arm]
            if not mine:
                continue
            done = [lab for lab in mine if not lab.get("error") and lab.get("label")]
            metrics = label_metrics([(lab["label"], lab["truth"]) for lab in done], classes)
            attempted = [lab for lab in mine if not str(lab.get("error")).startswith("skipped:")]
            cost, per_1k, unknown = _costs(attempted)
            routed_arm = arm.startswith("subgraph")
            total_per_1k = per_1k
            if routed_arm:
                total_per_1k = (round(per_1k + router_per_1k, 8)
                                if per_1k is not None and router_per_1k is not None else None)
            row = {
                "judge": judge, "arm": arm, "n": len(mine), "errors": len(mine) - len(done),
                "n_attempted": len(attempted), "n_skipped": len(routes) - len(attempted),
                "unknown_cost_calls": unknown,
                "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                "accuracy_all_items": (round(sum(1 for lab in done if lab["correct"]) / len(routes), 4)
                                       if routes else None),
                "mean_policy_chars": _mean([lab.get("policy_chars") for lab in mine]),
                # Token means are per billed call, over every call (an empty
                # reply is billed too); a call that reported input but no
                # cached count read nothing from the cache. Accuracy is over
                # answered images (n_answered), accuracy_all_items over all.
                "n_answered": len(done),
                "mean_input_tokens": _mean([lab.get("input_tokens") for lab in mine]),
                "mean_cached_input_tokens": _mean([
                    (lab.get("cached_input_tokens") or 0)
                    if lab.get("input_tokens") is not None else None for lab in mine
                ]),
                "mean_output_tokens": _mean([lab.get("output_tokens") for lab in mine]),
                "judge_cost_usd": cost, "judge_cost_per_1k_usd": per_1k,
                "router_cost_per_1k_usd": router_per_1k if routed_arm else 0.0,
                "total_cost_per_1k_usd": total_per_1k,
                "mean_latency_ms": _mean([lab.get("latency_ms") for lab in done]),
            }
            if arm != "full" and full_label:
                same = [lab for lab in done if full_label.get(lab["image_id"]) is not None]
                row["same_label_as_full"] = (round(sum(
                    1 for lab in same if lab["label"] == full_label[lab["image_id"]]) / len(same), 4)
                    if same else None)
            if routed_arm and full_cites:
                cited = [(image_id, node) for image_id, nodes in full_cites.items()
                         for node in nodes if node in policy.chunks]
                kept = sum(1 for image_id, node in cited if node in selected_of.get(image_id, ()))
                row["full_arm_citations_kept"] = round(kept / len(cited), 4) if cited else None
            rows.append(row)
    return {
        "n_images": n_img, "n_requested": len(routes),
        "router": {
            "model": routed[0].get("router") if routed else None,
            "errors": sum(1 for r in routed if r.get("error")),
            "n_skipped": len(routes) - n_img,
            "question_errors": len(errors), "refusals": errors.count("refusal"),
            "safety_blocks": sum(str(r.get("error")).startswith("safety_block:") for r in routed),
            "unpriced_calls": sum(bool(r.get("unpriced")) for r in routed),
            "unknown_cost_calls": unknown_costs,
            "mean_input_tokens": _mean([r.get("input_tokens") for r in routed]),
            "cost_usd": router_cost, "cost_per_1k_usd": router_per_1k,
            "mean_nodes": _mean([r["n_nodes"] for r in routed]),
            "n_nodes_total": len(policy.chunks),
            "mean_policy_chars": {arm: _mean([r["policy_chars"][arm] for r in routed])
                                  for arm in ARMS},
            "node_selected_share": share,
        },
        "arms": rows,
    }


def render_markdown(summary: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    def num(v: Any, fmt: str = "{:.3f}") -> str:
        return "n/a" if v is None else fmt.format(v)

    r = summary["router"]
    chars = r["mean_policy_chars"]
    lines = [
        f"# Knowledge graph with a router: {meta['area']} {meta['policy_version']}, "
        f"{summary['n_images']} {ROLE_NAMES.get(meta['role'], meta['role'])} images",
        "",
        f"Router `{r['model']}`, one call per image with {meta['n_questions']} applicability "
        f"questions, node kept at P(yes) >= {meta['threshold']}. Mean {num(r['mean_nodes'], '{:.1f}')} "
        f"of {r['n_nodes_total']} nodes kept; policy characters per prompt: full "
        f"{num(chars['full'], '{:,.0f}')}, sub-graph {num(chars['subgraph'], '{:,.0f}')}, "
        f"compressed {num(chars['compressed'], '{:,.0f}')}, sub-graph compressed "
        f"{num(chars['subgraph_compressed'], '{:,.0f}')}. Router cost {num(r['cost_per_1k_usd'], '${:.4f}')} "
        f"per 1,000 images, {r['errors']} call errors and {r['question_errors']} question errors "
        f"including {r['refusals']} refusals. Unanswered nodes stay in the prompt.",
        "",
        f"Status `{meta['status']}`. Routed {summary['n_images']} of {summary['n_requested']} "
        f"requested images. {meta['unknown_cost_calls']} calls have unknown costs. "
        f"Known spend is ${meta['known_spend_usd']:.8f}.",
        "",
        "| Judge | Arm | Answered | Accuracy | Macro F1 | Input tokens | Judge $/1k | With router $/1k | "
        "Same label as full | Full arm's cited nodes kept |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary["arms"]:
        lines.append(
            f"| {row['judge']} | {row['arm']} | {row['n_answered']}/{summary['n_requested']} | "
            f"{num(row['accuracy'])} | {num(row['macro_f1'])} | "
            f"{num(row['mean_input_tokens'], '{:,.0f}')} | {num(row['judge_cost_per_1k_usd'], '${:.4f}')} | "
            f"{num(row['total_cost_per_1k_usd'], '${:.4f}')} | {num(row.get('same_label_as_full'))} | "
            f"{num(row.get('full_arm_citations_kept'))} |"
        )
    lines += [
        "",
        "One image per judge call in every arm, so the arms compare like for like. A batched "
        "full-policy run shares one policy prompt across several images and pays less per image "
        "than the full arm here. Accuracy covers answered images; errors are counted per row in "
        "summary.json.",
        "",
        "## How often each node was kept",
        "",
        "| Node | Kept |",
        "| --- | --- |",
    ]
    for node, kept in sorted(r["node_selected_share"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {node} | {kept:.0%} |")
    return "\n".join(lines) + "\n"


def estimate(policy: Policy, n_images: int, judges: Sequence[str], arms: Sequence[str],
             router_model: str) -> dict[str, Any]:
    from pipeline.providers.pricing import compute_call_cost, estimate_output_tokens_for

    full_tokens = len(policy.markdown) / EST_CHARS_PER_TOKEN
    comp_tokens = len(compress_policy_markdown(policy.markdown)) / EST_CHARS_PER_TOKEN
    policy_tokens = {"full": full_tokens, "subgraph": full_tokens * EST_SUBGRAPH_SHARE,
                     "compressed": comp_tokens,
                     "subgraph_compressed": comp_tokens * EST_SUBGRAPH_SHARE}
    rate = (DECISIONS_MODELS.get(router_model) or {}).get("input_per_mtok")
    router_cost = n_images * EST_ROUTER_INPUT_TOKENS * rate / 1e6 if rate is not None else None
    judge_cost = {}
    for judge in judges:
        for arm in arms:
            tokens = int(policy_tokens[arm] + EST_NON_POLICY_TOKENS)
            per_call = compute_call_cost(judge, tokens, estimate_output_tokens_for(judge),
                                         image_count=1)
            judge_cost[f"{judge} {arm}"] = (round(per_call * n_images, USD_DIGITS)
                                            if per_call is not None else None)
    total = (None if router_cost is None or None in judge_cost.values()
             else round(router_cost + sum(judge_cost.values()), USD_DIGITS))
    return {"images": n_images, "router_calls": n_images,
            "judge_calls": n_images * len(judges) * len(arms),
            "assumed_usd": {"router": router_cost, **judge_cost, "total": total},
            "note": "Assumed: no cache discount, sub-graph at 65% of the policy. "
                    "Measured runs report real usage."}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--area", default="Generative_AI")
    ap.add_argument("--policy-version", default="v0.1")
    ap.add_argument("--routing", type=Path, default=None,
                    help="Default data/policy-routing/<area>.<version>.json")
    ap.add_argument("--split-plan", type=Path, required=True)
    ap.add_argument("--role", choices=["validation", "gate", "fit"], default="validation",
                    help="Which split-plan ids to route and label: validation = the locked benchmark "
                         "(test) items (validation_ids, the default), gate = the validation (gate) "
                         "items (gate_ids), fit = the training items (fit_ids).")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--judges", default=DEFAULT_JUDGES)
    ap.add_argument("--router", default="decisions/gpt-6-luna")
    ap.add_argument("--threshold", type=float, default=sg.DEFAULT_THRESHOLD,
                    help="Keep a routed node when its P(yes) is at least this (default 0.2).")
    ap.add_argument("--arms", default="full,subgraph")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--allow-spend", action="store_true")
    ap.add_argument("--max-cost-usd", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None,
         *, router: Any | None = None, client_for: Callable[[str], Any] | None = None) -> int:
    args = parse_args(argv)
    tag = "[kg-subgraph]"
    live = bool(args.live and args.allow_spend)
    if args.live and not args.allow_spend:
        print(f"{tag} refusing --live without --allow-spend", file=sys.stderr)
        return 2
    if live and (args.max_cost_usd is None or not math.isfinite(args.max_cost_usd)
                 or args.max_cost_usd < 0):
        print(f"{tag} a live run needs a finite, non-negative --max-cost-usd", file=sys.stderr)
        return 2
    if not 0 <= args.threshold <= 1:
        print(f"{tag} --threshold must be between 0 and 1", file=sys.stderr)
        return 2
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ARMS for a in arms):
        print(f"{tag} --arms must be a subset of {', '.join(ARMS)}", file=sys.stderr)
        return 2
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    area = args.area
    task = MNIST_MULTICLASS if area == MNIST_POLICY_AREA else GENAI_BINARY
    routing_path = args.routing or ROOT / "data" / "policy-routing" / f"{area}.{args.policy_version}.json"
    try:
        policy = load_policy(area, args.policy_version, routing_path)
    except (OSError, ValueError, KeyError) as exc:
        print(f"{tag} {exc}", file=sys.stderr)
        return 2

    manifest = MNIST_SAMPLE_MANIFEST if area == MNIST_POLICY_AREA else genai_manifest_default()
    records = load_records(manifest)
    try:
        plan = load_split_plan(args.split_plan, records)
    except (OSError, ValueError) as exc:
        print(f"{tag} bad --split-plan: {exc}", file=sys.stderr)
        return 2
    ids = list(plan[f"{args.role}_ids"])[: args.limit] if args.limit else list(plan[f"{args.role}_ids"])
    if args.estimate:
        print(json.dumps(estimate(policy, len(ids), judges, arms, args.router), indent=1))
        return 0

    truth = exp.load_truth_labels(manifest, task=task, restrict_ids=ids)
    by_id = {r.sample_id: r for r in records}
    from pipeline.providers.ontology import get_ontology

    size = get_ontology(area).max_image_size
    images = {i: ImageRef(image_id=i, path=ROOT / by_id[i].repo_rel_path,
                          sha256=by_id[i].sha256, max_image_size=size) for i in ids}
    if live:
        missing = [i for i in ids if not images[i].path.is_file()]  # type: ignore[union-attr]
        if missing:
            print(f"{tag} {len(missing)} image(s) missing on disk (first: {missing[0]}); "
                  "nothing was called", file=sys.stderr)
            return 2
        from pipeline.providers.registry import build_client

        router = router or build_router(args.router)
        client_for = client_for or (lambda judge: build_client(judge))
    else:
        router = router or simulated_router(truth, model_id=args.router)
        client_for = client_for or (lambda judge: SimulatedJudge(judge, truth, task.classes))

    run_id = "kgs-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    out = args.out or ROOT / "data" / "kg-subgraph" / run_id
    out.mkdir(parents=True, exist_ok=True)
    spend = Spend(cap=args.max_cost_usd if live else None)
    meta = {
        "schema": "rush-kg-subgraph/1", "run_id": run_id, "started_at": _utcnow(),
        "live": live, "area": area, "policy_version": args.policy_version,
        "routing": policy.routing.source, "split_plan": args.split_plan.name,
        "split_plan_fingerprint": plan.get("fingerprint"), "role": args.role,
        "n_images": len(ids), "judges": judges, "arms": arms, "router": args.router,
        "threshold": args.threshold, "n_questions": len(policy.routing.applies_when),
        "max_cost_usd": args.max_cost_usd,
    }
    print(f"{tag} {run_id}: routing {len(ids)} {ROLE_NAMES.get(args.role, args.role)} images", file=sys.stderr)
    routes = route_images(policy, router, [images[i] for i in ids], threshold=args.threshold,
                          spend=spend, concurrency=args.concurrency)
    _write_jsonl(out / "routing.jsonl", routes)
    print(f"{tag} labeling: {len(judges)} judge(s) x {len(arms)} arm(s), "
          f"known spend so far ${spend.total:.8f}", file=sys.stderr)
    labels = label_images(policy, routes, images, truth, judges=judges, arms=arms,
                          client_for=client_for, area=area, spend=spend,
                          concurrency=args.concurrency)
    _write_jsonl(out / "labels.jsonl", labels)
    summary = summarize(policy, routes, labels, task.classes)
    skipped = sum(str(row.get("error") or "").startswith("skipped:") for row in [*routes, *labels])
    stopped_by_cap = bool(skipped and spend.exceeded() and not spend.stopped_status)
    partial = (summary["router"]["errors"] or summary["router"]["question_errors"]
               or any(row["n_answered"] < len(ids) for row in summary["arms"])
               or len(labels) < len(ids) * len(judges) * len(arms) or spend.unknown_cost_calls)
    status = spend.stopped_status or ("stopped_budget" if stopped_by_cap
                                      else "partial" if partial else "completed")
    meta.update({"finished_at": _utcnow(), "status": status,
                 "spend_usd": None if spend.unknown_cost_calls else spend.total,
                 "known_spend_usd": spend.total, "unknown_cost_calls": spend.unknown_cost_calls,
                 "stopped_by_cap": stopped_by_cap, "n_skipped": skipped})
    (out / "summary.json").write_text(
        json.dumps({**meta, **summary}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    markdown = render_markdown(summary, meta)
    (out / "summary.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"{tag} wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out.name} "
          f"({status}, known spend ${spend.total:.8f})", file=sys.stderr)
    return 4 if spend.stopped_status else 3 if stopped_by_cap else 0


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
