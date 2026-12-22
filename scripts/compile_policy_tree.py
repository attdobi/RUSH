#!/usr/bin/env python3
"""Rewrite an existing policy bundle as a seed decision tree.

The knowledge-graph arm starts from a hand-written bundle such as ``v0.1``.
For a like-for-like start the tree arm can begin from the SAME text written
as a tree. One text-only model call reads the bundle and returns nested
yes/no questions with a label at every leaf. No labeled item and no image is
sent, so the seed tree carries what the bundle carries and nothing from the
golden sets.

SAFE BY DEFAULT. Without ``--live --allow-spend`` nothing is sent: the script
prints what it would send and exits. Two paths need no model at all:

    # show the prompt that a live call would send
    python scripts/compile_policy_tree.py --area Generative_AI --print-prompt

    # validate a hand-written nested tree and save it as a seed tree
    python scripts/compile_policy_tree.py --area Generative_AI \
        --from-json my_tree.json --out data/seed-trees/Generative_AI.hand.tree.json

Live (one drafter-class call, a few cents):

    python scripts/compile_policy_tree.py --area Generative_AI --policy-version v0.1 \
        --live --allow-spend

Then start the tree run from it:

    python scripts/run_tree_experiment.py ... --init-tree data/seed-trees/<file>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.manifest import load_policy_markdown  # noqa: E402
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS  # noqa: E402
from pipeline.tree.compiler import (  # noqa: E402
    build_compile_messages,
    parse_compiled_tree,
    tree_from_nested,
)
from pipeline.web.demo_area import MNIST_POLICY_AREA  # noqa: E402


def seed_trees_root(repo_root: Path | str = ROOT) -> Path:
    return Path(repo_root) / "data" / "seed-trees"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--area", required=True, help="Generative_AI or MNIST_Digits.")
    ap.add_argument("--policy-version", default="v0.1")
    ap.add_argument("--model", default=exp.DEFAULT_DRAFTER_MODEL,
                    help="Text model that rewrites the bundle (default: the drafter).")
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--max-leaves", type=int, default=16)
    ap.add_argument("--allow-label-questions", action="store_true")
    ap.add_argument("--from-json", type=Path, default=None,
                    help="A hand-written nested tree ({question, yes, no} / {label}); "
                         "validated and saved without any model call.")
    ap.add_argument("--print-prompt", action="store_true",
                    help="Print the messages a live call would send, then exit.")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--allow-spend", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tag = "[compile-tree]"
    area = args.area
    task = MNIST_MULTICLASS if area == MNIST_POLICY_AREA else GENAI_BINARY
    limits: dict[str, Any] = {
        "area": area, "classes": task.classes, "version": "t0",
        "max_depth": args.max_depth, "max_leaves": args.max_leaves,
        "allow_label_questions": args.allow_label_questions,
    }

    if args.from_json is not None:
        try:
            nested = json.loads(args.from_json.read_text(encoding="utf-8"))
            nested = nested.get("tree", nested) if isinstance(nested, dict) else nested
            tree = tree_from_nested(
                nested, meta={"init": "hand_written", "source": str(args.from_json)}, **limits
            )
        except (OSError, ValueError) as exc:
            print(f"{tag} {exc}", file=sys.stderr)
            return 2
        out = args.out or seed_trees_root() / f"{area}.hand.tree.json"
        tree.save(out)
        print(f"{tag} wrote {out}: {tree.n_leaves} leaves, depth {tree.max_depth} "
              "(no model was called)")
        return 0

    policy_dir = ROOT / "policy-graph" / area / args.policy_version
    try:
        policy_markdown = load_policy_markdown(policy_dir)
    except FileNotFoundError as exc:
        print(f"{tag} {exc}", file=sys.stderr)
        return 2
    messages = build_compile_messages(
        policy_markdown=policy_markdown, area=area, classes=task.classes,
        max_depth=args.max_depth, max_leaves=args.max_leaves,
    )
    if args.print_prompt:
        print(json.dumps(messages, indent=1))
        return 0

    live = bool(args.live and args.allow_spend)
    if args.live and not args.allow_spend:
        print(f"{tag} refusing --live without --allow-spend", file=sys.stderr)
        return 2
    if not live:
        chars = sum(len(str(m["content"])) for m in messages)
        print(f"{tag} dry run: nothing was sent. A live call would send the "
              f"{area}/{args.policy_version} bundle ({len(policy_markdown)} characters, "
              f"about {chars // 4} tokens in total) to {args.model} once, with no "
              "labels and no images. Pass --live --allow-spend to compile, "
              "--print-prompt to read the prompt, or --from-json to save a "
              "hand-written tree.")
        return 0

    from pipeline.policy_diff import call_and_parse_with_reask
    from pipeline.providers.pricing import compute_call_cost
    from pipeline.providers.registry import MODEL_REGISTRY, get_chat_callable

    if args.model not in MODEL_REGISTRY:
        print(f"{tag} unknown --model {args.model}", file=sys.stderr)
        return 2
    usage: list[dict[str, Any]] = []
    chat = get_chat_callable(args.model, usage_sink=usage)
    meta = {"init": "compiled", "source_version": args.policy_version, "compiler": args.model}
    try:
        raw, tree, _ = call_and_parse_with_reask(
            chat, messages, parse=lambda text: parse_compiled_tree(text, meta=meta, **limits),
            parse_attempts=3, model_id=args.model, reasoning_effort="high",
            timeout_s=300.0, retries=2, backoff_s=2.0,
        )
    except Exception as exc:  # noqa: BLE001 - report and exit cleanly
        print(f"{tag} compile failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    cost = sum(
        compute_call_cost(
            row.get("model_id") or args.model, row.get("input_tokens"),
            row.get("output_tokens"), image_count=0,
            cached_input_tokens=row.get("cached_input_tokens"),
            cache_creation_input_tokens=row.get("cache_creation_input_tokens"),
        ) or 0.0
        for row in usage
    )
    tree.meta["compile_cost_usd"] = round(cost, 6)
    tree.meta["compile_calls"] = len(usage) or 1
    out = args.out or seed_trees_root() / f"{area}.{args.policy_version}.tree.json"
    tree.save(out)
    out.with_suffix(".raw.txt").write_text(raw, encoding="utf-8")
    print(f"{tag} wrote {out}: {tree.n_leaves} leaves, depth {tree.max_depth}, "
          f"{len(usage) or 1} call(s), ${cost:.4f}")
    print(tree.render_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
