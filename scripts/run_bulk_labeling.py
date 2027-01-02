#!/usr/bin/env python3
"""CLI wrapper around ``pipeline.runner.run_labeling`` (X2).

Defaults are intentionally safe:
    * ``--dry-run`` is ON unless you pass ``--live`` AND ``--allow-spend``.
    * ``--allow-holdout`` is required to touch a locked benchmark (test) split (holdout or validation).
    * Live mode requires X1's provider clients to be wired (currently NotImplemented).

Examples
--------

Dry run (offline, no provider calls), 5 dev_golden samples × 1 model:

    python scripts/run_bulk_labeling.py \
        --models openai/gpt-5.5 \
        --split dev_golden --limit 5

Print the run plan without writing anything:

    python scripts/run_bulk_labeling.py --models openai/gpt-5.5 --plan-only
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

# Make `pipeline` importable when running the script directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.io_paths import (  # noqa: E402  (after sys.path edit)
    DEFAULT_RUNS_ROOT,
    DEFAULT_SAMPLE_MANIFEST,
    MNIST_SAMPLE_MANIFEST,
    genai_manifest_default,
)
from pipeline.manifest import HOLDOUT_SPLITS, load_records, select_samples  # noqa: E402
from pipeline.policy_render import parse_compressed_models  # noqa: E402
from pipeline.providers import decisions, kg_label  # noqa: E402
from pipeline.providers._config import resolve_temperature  # noqa: E402
from pipeline.runner import parse_batch_size_for  # noqa: E402
from pipeline.runner import (  # noqa: E402
    DEFAULT_PROMPT_VERSION,
    ClientFactory,
    ModelSpec,
    RunSummary,
    deterministic_fake_factory,
    run_completed_with_results,
    run_labeling,
)
from pipeline.web.demo_area import (  # noqa: E402
    DEFAULT_POLICY_AREA, DIGIT_IMAGE_AREAS, FLAG_POLICY_AREA, MNIST_POLICY_AREA, normalize_policy_area,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a bulk-labeling pass across N images × M models.",
    )
    parser.add_argument(
        "--models",
        required=True,
        help="Comma-separated model ids (e.g. openai/gpt-5.5,anthropic/claude-opus-4-6).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Path to combined_labels.jsonl. Default: auto-selects the MNIST "
            "manifest for area=MNIST_Digits; for Generative_AI uses the "
            "portable manifest when RUSH_PORTABLE=1 or the full source image "
            f"tree is absent, otherwise {DEFAULT_SAMPLE_MANIFEST}."
        ),
    )
    parser.add_argument("--split", choices=["dev_golden", "holdout", "validation", "all"],
                        default="dev_golden")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-ids", default=None,
                        help="Comma-separated sample_ids (overrides --split/--limit filtering), or "
                             "@FILE for a file with them.")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--run-id", default=None,
                        help="Pre-minted run id (names data/runs/<id>). Lets a parent "
                             "process — e.g. the experiment driver — watch progress "
                             "live instead of waiting for the exit trailer.")
    parser.add_argument("--prompt-version", default=DEFAULT_PROMPT_VERSION,
                        help=f"Use {kg_label.VERSION} for label-only GenAI judgments with the policy. "
                             f"Use {kg_label.BRIEF} for a score and a short cue, and "
                             f"{kg_label.LABEL_ONLY} for the same prompt without them. "
                             "Other versions use the full evidence prompt.")
    parser.add_argument(
        "--policy-version",
        default="v0.1",
        help="Policy graph version directory to label against (default: v0.1).",
    )
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=None,
        help=(
            "Explicit policy bundle directory (overrides policy-graph/<area>/"
            "<policy-version>). Used by the experiment crank to evaluate STAGED "
            "candidate policies that are not accepted versions yet. Requires "
            "--policy-graph-version-label."
        ),
    )
    parser.add_argument(
        "--policy-graph-version-label",
        default=None,
        help=(
            "Generator id recorded in the run manifest when --policy-dir is "
            "given (e.g. 'MNIST_Digits.exp-...k3-cand'). Ignored otherwise."
        ),
    )
    parser.add_argument(
        "--area",
        default=DEFAULT_POLICY_AREA,
        help="Policy/demo area selecting ontology + policy graph (default: Generative_AI).",
    )
    parser.add_argument("--concurrency", type=int, default=1,
                        help="In-flight provider calls per provider (default 1; max recommended: 4).")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Images per logical provider batch (10 for MNIST brief, otherwise 20).")
    parser.add_argument("--batch-size-for", default="",
                        help="Images per call for named judges, overriding --batch-size: "
                             "model=N[,model=N]. Example: "
                             "google/gemini-3.1-flash-lite=1 keeps Gemini at one image per "
                             "call while the others batch.")
    parser.add_argument("--batch-order", choices=["mixed", "id"], default="mixed",
                        help="Which images share a multi-image call: mixed (default; a "
                             "fixed hash of the id, so batches are not grouped by source "
                             "or class) or id (sorted ids, the order before 2026-12-20).")
    parser.add_argument("--reasoning-effort", choices=["high", "xhigh"], default="xhigh",
                        help="OpenAI gpt-5.5 reasoning effort for this run (default: xhigh).")
    parser.add_argument(
        "--local-reasoning",
        default=None,
        help=(
            "Comma-separated local model reasoning settings, e.g. "
            "local/qwen3.8-27b=off,local/inkling-2-mini=minimal. on and off "
            "are the web toggle (off sends none; on sends low to Qwen and "
            "medium to others); none, minimal, low, medium, high or xhigh "
            "send that effort."
        ),
    )
    parser.add_argument(
        "--compressed-models",
        default=None,
        help=(
            "Comma-separated judge ids that label under the deterministic "
            "structural digest of the policy bundle instead of the full "
            "render (small judges collapse under the full bundle — see "
            "pipeline/policy_render.py). Must be a subset of --models."
        ),
    )
    parser.add_argument(
        "--label-cache",
        action="store_true",
        help=(
            "Serve (image, prompt, model) keys already sampled enough times "
            "from the Postgres label cache instead of re-calling the provider "
            "(3 live rounds for temp!=0 judges, 1 for temp==0; see "
            "pipeline/label_cache.py). Live runs only; fail-open if the "
            "database is unavailable."
        ),
    )
    parser.add_argument("--stored-answers", type=Path, action="append", default=[], metavar="FILE",
                        help="A label_votes.jsonl of an earlier run with the same policy, prompt and one image "
                             "per request. Its answers are taken over at no cost, and only the other images "
                             "are asked. Can be given more than once (pipeline/stored_answers.py).")
    parser.add_argument("--parts", type=Path, metavar="FILE",
                        help="Labeled training pictures and lines for each image, in its request alone. Needs one "
                             "image per request (pipeline/experiment/look_again.py).")
    parser.add_argument("--half-price", action="store_true",
                        help="Half the price for a run that can wait, with a brief prompt. Claude gets all requests "
                             "in batches and takes up to an hour, rarely a day "
                             "(pipeline/providers/anthropic_batches.py). Google's models answer on the flex tier, "
                             "mostly within 15 minutes (pipeline/providers/gemini_client.py).")
    parser.add_argument("--allow-holdout", action="store_true",
                        help="Required to dispatch against a locked benchmark (test) split (holdout or validation).")
    parser.add_argument("--live", action="store_true",
                        help="Use real provider clients (requires X1's pipeline.providers).")
    parser.add_argument("--allow-spend", action="store_true",
                        help="Confirms intentional spend; required alongside --live.")
    parser.add_argument("--plan-only", action="store_true",
                        help="Print the dispatch plan and exit without touching disk.")
    parser.add_argument("--no-score", action="store_true",
                        help="Skip automatic scoring after a successful labeling run.")
    args = parser.parse_args(argv)
    if (args.sample_ids or "").startswith("@"):
        try:
            args.sample_ids = Path(args.sample_ids[1:]).read_text(encoding="utf-8")
        except OSError as exc:
            parser.error(f"--sample-ids: {exc}")
    if args.batch_size is None:
        args.batch_size = 10 if args.area.strip() in DIGIT_IMAGE_AREAS and args.prompt_version in (
            kg_label.BRIEF, kg_label.LABEL_ONLY) else 20
    return args


def _parse_local_reasoning_arg(raw: str | None) -> dict[str, bool | str]:
    """Parse ``model=on|off|<effort>`` CSV into a local model reasoning map.

    ``on``/``off`` become booleans (the web toggle); an explicit effort from
    ``LOCAL_REASONING_EFFORTS`` stays a string.
    """
    if raw is None or not raw.strip():
        return {}

    try:
        from pipeline.providers.registry import (  # type: ignore
            LOCAL_REASONING_EFFORTS,
            MODEL_REGISTRY,
        )
    except Exception as exc:  # noqa: BLE001 - explicit operator-facing error
        raise ValueError(
            "local reasoning validation requires pipeline.providers.registry.MODEL_REGISTRY"
        ) from exc

    out: dict[str, bool | str] = {}
    for item in raw.split(","):
        part = item.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError("--local-reasoning entries must use model=on|off|<effort>")
        model_id, state = [s.strip() for s in part.split("=", 1)]
        if not model_id.startswith("local/"):
            raise ValueError("--local-reasoning model ids must start with local/")
        reg_spec = MODEL_REGISTRY.get(model_id)
        if reg_spec is None or reg_spec.provider != "local":
            raise ValueError(f"--local-reasoning unknown local model_id: {model_id}")
        state = state.lower()
        if state in {"on", "off"}:
            out[model_id] = state == "on"
        elif state in LOCAL_REASONING_EFFORTS:
            out[model_id] = state
        else:
            raise ValueError(
                "--local-reasoning values must be on, off or one of "
                + ", ".join(LOCAL_REASONING_EFFORTS)
            )
    return out


def _local_reasoning_runtime_params(model_id: str, setting: bool | str) -> dict[str, int | str]:
    """Request params a local reasoning setting adds to the run's recorded spec.

    Same mapping as the client (``registry.local_reasoning_params``), so the
    run record says what was sent.
    """
    from pipeline.providers.registry import MODEL_REGISTRY, local_reasoning_params

    effort, max_tokens = local_reasoning_params(MODEL_REGISTRY[model_id], setting)
    return {"reasoning_effort": effort, "max_completion_tokens": max_tokens}


def _resolve_sample_manifest(area: str, manifest: Path | None) -> Path:
    """Resolve the effective sample manifest while preserving explicit overrides."""
    if manifest is not None:
        return manifest
    if area == MNIST_POLICY_AREA:
        return MNIST_SAMPLE_MANIFEST
    if area == FLAG_POLICY_AREA:
        raise ValueError(f"{area} has no default images. Name them with --manifest.")
    return genai_manifest_default()


def _resolve_factory(
    use_live: bool,
    *,
    reasoning_effort: str | None = None,
    local_reasoning: dict[str, bool | str] | None = None,
):
    """Return a client factory.

    In dry-run mode we use the deterministic fake. In live mode we lazy-import
    X1's registry (``pipeline.providers.registry.build_client``) and adapt it
    into the runner's ``(ModelSpec) -> LabelClient`` factory shape.
    """
    if not use_live:
        return deterministic_fake_factory

    try:
        from pipeline.providers.registry import build_client  # type: ignore
    except Exception as exc:  # noqa: BLE001 - explicit operator-facing error
        raise SystemExit(
            "[X2] --live requires pipeline.providers.registry.build_client "
            f"(X1's slice). Import failed: {type(exc).__name__}: {exc}"
        )

    local_reasoning = local_reasoning or {}

    def _factory(spec: ModelSpec):
        return build_client(
            spec.model_id,
            reasoning_effort=reasoning_effort,
            local_reasoning_on=local_reasoning.get(spec.model_id),
        )

    return _factory


def _label_on_googles_flex_tier(options: dict[str, Any]) -> RunSummary:
    """The same run as always, with requests that can wait."""
    from pipeline.providers.gemini_client import Flex
    from pipeline.providers.registry import build_client

    flex = Flex()
    return run_labeling(**options, client_factory=lambda spec: build_client(spec.model_id, flex=flex),
                        half_price=flex.record)


def _label_at_half_price(options: dict[str, Any], folder: Path) -> RunSummary:
    """Write all requests down, have them answered in batches, and label with those answers."""
    from pipeline.providers import anthropic_batches, anthropic_files
    from pipeline.providers.registry import build_client

    def through(stand_in: Any) -> ClientFactory:
        return lambda spec: build_client(spec.model_id, client=stand_in)

    # To keep a photo costs more than half price saves, and in a batch the next request may not find it.
    os.environ[anthropic_files.ONCE_VAR] = "1"
    # Both passes have to send every photo in the same way, by its file id or in full.
    os.environ[anthropic_files.UNTIL_VAR] = str(time.time() + anthropic_batches.ANSWERED_WITHIN_S)
    # A run that is stopped leaves the block below, which cancels its batches.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("[X2] stopped"))
    sdk = build_client(options["models"][0].model_id)._ensure_client()
    with anthropic_batches.HalfPrice(sdk, folder) as batches:
        # One after the other, so that the same images always make the same batches.
        run_labeling(**{**options, "runs_root": batches.scratch, "concurrency": 1},
                     client_factory=through(batches.keeping))
        batches.send()
        batches.wait()
        return run_labeling(**options, client_factory=through(batches.answering),
                            half_price=batches.on_record())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        local_reasoning = _parse_local_reasoning_arg(args.local_reasoning)
    except ValueError as exc:
        print(f"[X2] {exc}", file=sys.stderr)
        return 2

    try:
        area = normalize_policy_area(args.area)
        if args.prompt_version == kg_label.VERSION and area != DEFAULT_POLICY_AREA:
            raise ValueError(f"{args.prompt_version} requires {DEFAULT_POLICY_AREA}")
    except ValueError as exc:
        print(f"[X2] {exc}", file=sys.stderr)
        return 2

    try:
        args.manifest = _resolve_sample_manifest(area, args.manifest)
    except ValueError as exc:
        print(f"[X2] {exc}", file=sys.stderr)
        return 2

    if args.live and not args.allow_spend:
        print("[X2] refusing to dispatch live calls without --allow-spend", file=sys.stderr)
        return 2

    if args.split in HOLDOUT_SPLITS and not args.allow_holdout:
        print(f"[X2] refusing to use split={args.split} without --allow-holdout", file=sys.stderr)
        return 2

    if args.batch_size < 1:
        print(f"[X2] --batch-size must be >= 1 (got {args.batch_size})", file=sys.stderr)
        return 2
    try:
        batch_size_overrides = parse_batch_size_for(args.batch_size_for)
    except ValueError as exc:
        print(f"[X2] --batch-size-for: {exc}", file=sys.stderr)
        return 2

    if args.run_id is not None:
        # It names a directory under runs-root: keep it filesystem-safe.
        rid = args.run_id.strip()
        if not rid or len(rid) > 80 or not all(c.isalnum() or c in "._-" for c in rid):
            print(f"[X2] --run-id must be 1-80 chars of [A-Za-z0-9._-] (got {args.run_id!r})",
                  file=sys.stderr)
            return 2
        args.run_id = rid

    # If X1's registry is importable, enrich each ModelSpec with phase + params
    # so they show up in run_manifest.json. Stays optional for dry-run/CI.
    requested_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    enriched: list[ModelSpec] = []
    try:
        from pipeline.providers.registry import MODEL_REGISTRY, local_max_tokens  # type: ignore
    except Exception:
        MODEL_REGISTRY = {}  # type: ignore[assignment]
    for mid in requested_ids:
        reg_spec = MODEL_REGISTRY.get(mid)  # type: ignore[union-attr]
        if reg_spec is not None:
            params = dict(reg_spec.params)
            if mid == "openai/gpt-5.5":
                params["reasoning_effort"] = args.reasoning_effort
            if mid in local_reasoning:
                params.update(_local_reasoning_runtime_params(mid, local_reasoning[mid]))
            if reg_spec.provider == "local":
                params["max_completion_tokens"] = local_max_tokens(params["max_completion_tokens"])
            enriched.append(
                ModelSpec(
                    model_id=mid,
                    phase=f"phase-{reg_spec.phase}",
                    params=params if params else None,
                    resolved_temperature=resolve_temperature(reg_spec.provider_model_name),
                )
            )
        else:
            enriched.append(ModelSpec(model_id=mid, resolved_temperature=resolve_temperature(mid)))
    model_specs = enriched
    half_price_from = {spec.provider for spec in model_specs} if args.half_price else set()
    if args.half_price and not (args.live and args.prompt_version in kg_label.VERSIONS
                                and half_price_from in ({"anthropic"}, {"google"})):
        print("[X2] --half-price needs --live, a brief prompt, and either Claude or Google's models alone",
              file=sys.stderr)
        return 2
    sample_ids = (
        [s.strip() for s in args.sample_ids.split(",") if s.strip()]
        if args.sample_ids
        else None
    )

    if args.plan_only:
        records = load_records(args.manifest)
        selected = select_samples(records, split=args.split, limit=args.limit, sample_ids=sample_ids)
        n_calls = len(selected) * len(model_specs)
        effective_batches = sum(
            (len(selected) + args.batch_size - 1) // args.batch_size
            for _ in model_specs
        )
        plan = {
            "models": [m.model_id for m in model_specs],
            "split": args.split,
            "limit": args.limit,
            "area": area,
            "policy_version": args.policy_version,
            "prompt_version": args.prompt_version,
            "batch_size": args.batch_size,
            "effective_batches": effective_batches,
            "n_samples": len(selected),
            "n_calls": n_calls,
            "sample_ids_head": [r.sample_id for r in selected[:5]],
            "dry_run": not args.live,
        }
        json.dump(plan, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0

    if args.prompt_version == kg_label.BRIEF and decisions.gives_reasons(requested_ids):
        try:
            kg_label.encoding()
        except RuntimeError as exc:
            print(f"[X2] {exc}. No judge calls made.", file=sys.stderr)
            return 2

    if args.policy_dir is not None:
        # Experiment-crank path: evaluate a staged candidate bundle that is not
        # (yet) an accepted policy-graph version. The explicit label keeps the
        # run manifest / label store honest about which generator produced it.
        if not args.policy_graph_version_label:
            print("[X2] --policy-dir requires --policy-graph-version-label", file=sys.stderr)
            return 2
        policy_graph_dir = args.policy_dir
        if not policy_graph_dir.is_dir():
            print(f"[X2] --policy-dir is not a directory: {policy_graph_dir}", file=sys.stderr)
            return 2
        policy_graph_version = args.policy_graph_version_label
    else:
        policy_graph_dir = ROOT / "policy-graph" / area / args.policy_version
        if not policy_graph_dir.is_dir():
            print(f"[X2] unknown policy version directory: {policy_graph_dir}", file=sys.stderr)
            return 2
        policy_graph_version = (
            f"{area}.{args.policy_version}" if area != DEFAULT_POLICY_AREA else args.policy_version
        )

    if area in DIGIT_IMAGE_AREAS and args.prompt_version in (kg_label.BRIEF, kg_label.LABEL_ONLY):
        from pipeline.manifest import load_policy_markdown
        try:
            kg_label.check_start(load_policy_markdown(policy_graph_dir), area)
        except (OSError, ValueError) as exc:
            print(f"[X2] {exc}. No judge calls made.", file=sys.stderr)
            return 2

    options = dict(
        models=model_specs,
        sample_manifest_path=args.manifest,
        split=args.split,
        limit=args.limit,
        sample_ids=sample_ids,
        runs_root=args.runs_root,
        run_id=args.run_id,
        policy_graph_dir=policy_graph_dir,
        policy_graph_version=policy_graph_version,
        policy_version=args.policy_version,
        area=area,
        prompt_version=args.prompt_version,
        concurrency=args.concurrency,
        batch_size=args.batch_size,
        batch_order=args.batch_order,
        batch_size_overrides=batch_size_overrides,
        allow_holdout=args.allow_holdout,
        dry_run=not args.live,
        reasoning_effort=args.reasoning_effort,
        compressed_models=parse_compressed_models(args.compressed_models),
        label_cache=args.label_cache,
        stored_answers=args.stored_answers,
        parts=args.parts,
    )
    if half_price_from == {"google"}:
        summary = _label_on_googles_flex_tier(options)
    elif args.half_price:
        from pipeline.experiment.judge_pass import REFUSED_FOR_MONEY
        from pipeline.providers.anthropic_batches import RefusedForMoney

        try:
            summary = _label_at_half_price(options, args.runs_root.parent / "half-price")
        except RefusedForMoney as exc:
            print(f"[X2] {exc}", file=sys.stderr)
            return REFUSED_FOR_MONEY
    else:
        summary = run_labeling(**options, client_factory=_resolve_factory(
            use_live=args.live, reasoning_effort=args.reasoning_effort, local_reasoning=local_reasoning))

    completed_with_errors = summary.errored_calls > 0 and run_completed_with_results(summary)
    fatal_error = summary.fatal_error

    scoring_result = None
    if not args.no_score and run_completed_with_results(summary):
        try:
            from pipeline.scoring.run_scoring import run_scoring  # noqa: PLC0415

            scoring_result = run_scoring(summary.run_id, ROOT, runs_root=args.runs_root)
        except Exception as exc:  # noqa: BLE001 - keep successful labeling runs successful
            print(
                f"[X2] warning: automatic scoring failed for run {summary.run_id}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

    payload = {
        "run_id": summary.run_id,
        "run_dir": str(summary.paths.root),
        "expected_calls": summary.expected_calls,
        "completed_calls": summary.completed_calls,
        "errored_calls": summary.errored_calls,
        "completed_with_errors": completed_with_errors,
        "fatal_error": fatal_error,
        "batch_size": summary.batch_size,
        "prompt_version": args.prompt_version,
        "effective_batches": summary.effective_batches,
        "started_at": summary.started_at,
        "finished_at": summary.finished_at,
        "dry_run": summary.dry_run,
        "scoring": scoring_result,
    }
    if args.label_cache:
        payload["label_cache"] = {
            "hits": summary.label_cache_hits,
            "misses": summary.label_cache_misses,
            "stored": summary.label_cache_stored,
        }
    json.dump(payload, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if fatal_error is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
