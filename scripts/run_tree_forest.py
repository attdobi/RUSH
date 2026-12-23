#!/usr/bin/env python3
"""Grow several independent trees, then merge them and measure convergence.

Use ``pipeline/tree/forest.py`` to measure agreement across independently
grown trees and evaluate the merged tree.

Every option this script does not know goes to ``run_tree_experiment.py``
unchanged, once per tree, with ``--seed <seed-base + i>``, its own
``--experiment-id`` and a share of the cap. The seed changes the order of
training batches, the drafter's examples and the chance test's shuffles;
nothing passes between trees. A tree that finished in an earlier call is
kept, so the run can go in pieces. Then one readout asks every tree's
questions on training and validation images. Live runs require a frozen
development-only plan. Historical offline replays of other plans can also
score their benchmark. Decision and path agreement are benchmark-only.

    # estimate (no call)
    python scripts/run_tree_forest.py --trees 5 --forest-id <id> --estimate \\
        --area Generative_AI --models <m1,m2> --split-plan <plan> --drafter-model <d> \\
        --k-max 5 --batch-n 20 --drafter-feedback on --examples-mode contrast \\
        --candidate-batching per_image --screen-min-yes 10 --screen-min-agreement 0.7 \\
        --candidates 8
    # live: add --live --allow-spend --max-cost-usd 15 [--per-tree-max-cost-usd 3.5]

Writes ``data/tree-forests/<forest-id>/`` (``trees/<forest-id>-tN/`` per
tree, ``answers.jsonl``, ``merge.fit.json``, ``merge.llm.json``,
``forest.json``).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_tree_experiment as rte  # noqa: E402

from pipeline.experiment.spend import forest_spend  # noqa: E402
from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, genai_manifest_default  # noqa: E402
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS  # noqa: E402
from pipeline.tree import forest  # noqa: E402
from pipeline.tree.answers import (  # noqa: E402
    Answer,
    AnswerStore,
    FakeRouter,
    ImageRef,
    RATE_LIMIT_RETRIES,
    ProviderGuard,
    Question,
    RouterBilling,
    RouterRateLimited,
    TRANSIENT,
    answers_by_pair,
    ask_stream,
    valid_digit_answer,
)
from pipeline.tree.crank import (  # noqa: E402
    ERROR_COUNTS,
    USD_DIGITS,
    RouterFailing,
    router_call_counts,
    router_call_record,
    stop_status,
)
from pipeline.tree.model import DecisionTree  # noqa: E402
from pipeline.web.demo_area import MNIST_POLICY_AREA  # noqa: E402

TAG = "[forest]"
DIGIT_MERGE_SKIP = "The model merger supports binary trees only. The fitted merge keeps the digit root."
RESERVED = ("--seed", "--experiment-id", "--out-root", "--max-cost-usd", "--mode",
            "--validation-final", "--document-final", "--flip-repeats", "--estimate")
READOUT_CHUNK = 8           # questions per readout call: the candidate screen's
                            # size (8 or 9), whose replies fit Luna's 2,000 tokens
MIN_TREE_BUDGET = 0.5       # do not start a tree with less than this left
# A tree stopped by its cap is still a tree: its last accepted version is saved.
USABLE = ("completed", "stopped_budget", "stopped_rate_limited", "stopped_billing",
          "stopped_router_errors", "stopped_provider_unavailable")
# A tree stopped by a provider (rate limits past every pause, or a billing,
# credit or permission refusal) keeps its last accepted version, but the
# forest stops there: no further tree, no readout, no merge. Run the same
# command again once the cause is fixed; finished trees are kept.
STOP_AFTER = ("stopped_rate_limited", "stopped_billing", "stopped_router_errors",
              "stopped_provider_unavailable")
# A tree whose process was killed keeps status "running"; its last accepted
# version (trees/<version>.json) is still a usable tree, and its money spent.
INTERRUPTED = "running"
SPEND_LEDGER = "forest.spend.json"   # readout and merge spend across calls


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _save_record(forest_dir: Path, record: dict[str, Any]) -> None:
    record["spend"] = forest_spend(forest_dir, record)
    (forest_dir / "forest.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


def mint_forest_id() -> str:
    import secrets

    return f"fexp-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(3)}"


def parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--trees", type=int, default=5, help="Trees to grow (default 5).")
    ap.add_argument("--seed-base", type=int, default=101,
                    help="Tree i gets --seed seed-base + i (default 101).")
    ap.add_argument("--forest-id", default=None)
    ap.add_argument("--forest-root", type=Path, default=None,
                    help="Default data/tree-forests.")
    ap.add_argument("--max-cost-usd", type=float, default=None,
                    help="Hard cap for the whole forest (trees, readout and merge).")
    ap.add_argument("--per-tree-max-cost-usd", type=float, default=None,
                    help="Cap per tree (default: the whole cap split evenly).")
    ap.add_argument("--reserve-usd", type=float, default=2.5,
                    help="Part of the cap no tree may use: kept for the shared readout "
                         "and the merge call (a tree can overrun its own cap by one "
                         "drafter exchange, so this also absorbs that).")
    ap.add_argument("--merge-model", default="openai/gpt-6.3-astra-medium")
    ap.add_argument("--merge-effort", default="high", choices=["medium", "high", "xhigh"])
    ap.add_argument("--no-llm-merge", action="store_true")
    ap.add_argument("--readout-only", action="store_true",
                    help="Grow nothing; read out and merge the trees already there.")
    ap.add_argument("--readout-chunk", type=int, default=READOUT_CHUNK,
                    help="Most questions per readout call (default 8); the questions an "
                         "image still needs are split into equal parts (17: 6, 6, 5).")
    ap.add_argument("--readout-seed", choices=["training", "all", "none"], default="training",
                    help="Which of the trees' own answers the readout reuses. Default "
                         "training: validation answers all come from the "
                         "readout's own calls, one call shape for every tree and merge "
                         "(a judge can answer differently asked one question at a time "
                         "than several in one call). all: reuse every answer (cheapest). "
                         "none: ask everything again, so every readout answer comes from "
                         "the same balanced calls (training images reused from the trees "
                         "need only their leftovers, which can be a call of 1 or 2).")
    ap.add_argument("--analyse-only", action="store_true",
                    help="Free: no call at all. Re-score a finished forest from its stored "
                         "answers and reuse its stored model merge.")
    ap.add_argument("--run-ended", action="store_true",
                    help="With --analyse-only: the run's process is known to have ended, "
                         "so a record still saying growing may be re-analysed.")
    ap.add_argument("--estimate", action="store_true")
    args, rest = ap.parse_known_args(argv)
    bad = [a for a in rest if a.split("=")[0] in RESERVED]
    if bad:
        ap.error(f"set by the forest, not per tree: {', '.join(bad)}")
    if args.readout_chunk < 1:
        ap.error("--readout-chunk must be positive")
    if args.trees < 2:
        ap.error("--trees must be at least 2")
    for name in ("max_cost_usd", "per_tree_max_cost_usd", "reserve_usd"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            ap.error(f"--{name.replace('_', '-')} must be non-negative and finite")
    return args, rest


def _tree_args(rest: list[str]) -> argparse.Namespace:
    return rte.parse_args(rest)


def _benchmark_ids(plan):
    """Keep the benchmark sealed in every phase, including offline replay."""
    return [] if plan.get("development_only") else plan["validation_ids"]


def _setup(targs: argparse.Namespace, *, live: bool | None = None,
           previous: dict[str, Any] | None = None) -> dict[str, Any]:
    area = targs.area
    task = MNIST_MULTICLASS if area == MNIST_POLICY_AREA else GENAI_BINARY
    manifest = targs.manifest or (
        MNIST_SAMPLE_MANIFEST if area == MNIST_POLICY_AREA else genai_manifest_default())
    if live is None:
        live = bool(targs.live and targs.allow_spend)
    plan, records = rte.tree_plan(targs, manifest, live=live)
    if previous is not None:
        development = bool(plan.get("development_only"))
        prior = previous.get("split_plan_fingerprint")
        if (bool(previous.get("development_only")) != development
                or ((prior or development) and prior != plan.get("fingerprint"))):
            raise ValueError("The forest's frozen plan changed. Use a new --forest-id.")
    models = [m.strip() for m in targs.models.split(",") if m.strip()]
    planned = [*plan["fit_ids"], *plan["gate_ids"], *_benchmark_ids(plan)]
    truth = rte.tree_truth(manifest, task, plan, planned)
    by_id = {r.sample_id: r for r in records}
    from pipeline.providers.ontology import get_ontology

    max_image_size = get_ontology(area).max_image_size
    images = {i: ImageRef(image_id=i, path=ROOT / by_id[i].repo_rel_path,
                          sha256=by_id[i].sha256, max_image_size=max_image_size)
              for i in planned}
    return {"area": area, "task": task, "plan": plan, "models": models, "truth": truth,
            "images": images, "manifest": manifest}


def _forest_facts(targs: argparse.Namespace, args: argparse.Namespace) -> dict[str, Any]:
    """What a reader needs without parsing tree_args (no folders: the split
    plan is named by its file name only)."""
    task = MNIST_MULTICLASS if targs.area == MNIST_POLICY_AREA else GENAI_BINARY
    return {
        "area": targs.area,
        "classes": list(task.classes),
        "positive_class": task.positive_class,
        "models": [m.strip() for m in targs.models.split(",") if m.strip()],
        "drafter_model": targs.drafter_model,
        "merge_model": None if args.no_llm_merge else args.merge_model,
        "split_plan": Path(targs.split_plan).name if targs.split_plan else None,
        "k_max": targs.k_max,
        "max_depth": targs.max_depth,
        "max_leaves": targs.max_leaves,
        "per_tree_max_cost_usd": args.per_tree_max_cost_usd,
        "reserve_usd": args.reserve_usd,
        "readout_seed": args.readout_seed,
        "readout_chunk": args.readout_chunk,
    }


def _tree_state(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "experiment.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _call_tree(argv: list[str]) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = rte.main(argv)
    return rc, out.getvalue()


def estimate(args: argparse.Namespace, rest: list[str]) -> int:
    cap = ["--max-cost-usd", str(args.max_cost_usd)] if args.max_cost_usd is not None else []
    rc, text = _call_tree([*rest, "--estimate", *cap])
    if rc != 0:
        print(text)
        return rc
    one = json.loads(text)
    targs = _tree_args(rest)
    # Costing needs only the counts. Never load the benchmark labels for an estimate.
    models = one["models"]
    n_images = one["items"]["fit"] + one["items"]["gate"]
    if not one["development_only"]:
        n_images += one["items"]["validation"]
    # The digit question is shared by all trees and always asked alone.
    seed_questions = one["start_questions"]
    digit = int(bool(one.get("root_options")))
    per_tree_q = seed_questions - digit + min(
        max(0, targs.max_leaves - one["start_leaves"]), targs.k_max * targs.splits_per_cycle)
    predicates = args.trees * per_tree_q
    n_questions = predicates + digit
    calls_per_pair = digit + -(-predicates // args.readout_chunk)
    readout_calls = n_images * len(models) * calls_per_pair
    base_tokens = int((one.get("assumptions") or {}).get("router_input_tokens_per_call") or 2000)
    per_call = {m: rte._router_call_cost(
        m, input_tokens=base_tokens + rte.EST_QUESTION_TOKENS * (args.readout_chunk - 1),
        extra_output_tokens=rte.EST_ANSWER_TOKENS * (args.readout_chunk - 1))["assumed"] or 0.0
        for m in models}
    readout_cost = sum(per_call[m] * n_images * (calls_per_pair - digit) for m in models)
    if digit:
        readout_cost += sum(n_images * (rte._router_call_cost(
            m, input_tokens=base_tokens)["assumed"] or 0.0) for m in models)
    merge_cost = 0.0 if digit or args.no_llm_merge else 1.0
    tree_assumed = float(one.get("total_cost_usd_assumed") or 0.0)
    tree_bound = float(one.get("total_cost_usd_upper_bound") or 0.0)
    print(json.dumps({
        "kind": "forest estimate (no call was made)",
        "development_only": one["development_only"],
        "trees": args.trees,
        "per_tree": {"tree_start": one["tree_start"], "start_questions": seed_questions,
                     "start_leaves": one["start_leaves"], "root_options": one["root_options"],
                     "total_cost_usd_assumed": tree_assumed,
                     "total_cost_usd_upper_bound": tree_bound,
                     "worst_case_router_calls": one.get("worst_case_router_calls"),
                     "worst_case_drafter_calls": one.get("worst_case_drafter_calls")},
        "readout": {"router_calls_worst_case": readout_calls, "images": n_images,
                    "questions_assumed": n_questions,
                    "cost_usd_assumed": round(readout_cost, 4),
                    "note": "answers the trees already hold are not asked again"},
        "merge_call_usd_allowance": merge_cost,
        **({"merge_skipped": DIGIT_MERGE_SKIP} if digit else {}),
        "total_cost_usd_assumed": round(args.trees * tree_assumed + readout_cost + merge_cost, 2),
        "total_cost_usd_upper_bound": round(args.trees * tree_bound + 2 * readout_cost
                                            + merge_cost, 2),
        # What a live run can spend: the caps stop it first (plus at most one
        # call's overrun per tree, readout block and merge attempt).
        "max_cost_usd": args.max_cost_usd,
        "per_tree_max_cost_usd": args.per_tree_max_cost_usd,
        "reserve_usd_for_readout_and_merge": args.reserve_usd,
        "capped_total_usd": (None if args.max_cost_usd is None else round(min(
            float(args.max_cost_usd),
            args.trees * tree_assumed + readout_cost + merge_cost), 2)),
    }, indent=1))
    return 0


def grow(args: argparse.Namespace, rest: list[str], forest_dir: Path, live: bool,
         on_tree: Any = None) -> list[dict[str, Any]]:
    """Grow the trees one after another. ``on_tree(rows)`` is called after
    each finished or kept tree (the runner rewrites forest.json there)."""
    trees_dir = forest_dir / "trees"
    trees_dir.mkdir(parents=True, exist_ok=True)
    per_tree = args.per_tree_max_cost_usd
    if live and per_tree is None:
        per_tree = max(0.0, float(args.max_cost_usd) - float(args.reserve_usd)) / args.trees
    rows: list[dict[str, Any]] = []
    for i in range(1, args.trees + 1):
        tree_id = f"{forest_dir.name}-t{i}"
        run_dir = trees_dir / tree_id
        state = _tree_state(run_dir)
        paid = _ledger(forest_dir)
        spent = (sum(float(r.get("cost_usd") or 0.0) for r in rows)
                 + _paid_beside_trees(paid))
        if (state is not None and state.get("status") in STOP_AFTER
                and not args.readout_only):
            # A provider cut this tree short: set it aside (its spend stays
            # on the books) and grow it again, so a short tree never enters
            # the convergence numbers.
            aside = trees_dir / f"{tree_id}.stopped-{_utcnow().replace(':', '')}"
            run_dir.rename(aside)
            if live or state.get("live"):
                _ledger_add(forest_dir, "stopped_trees_usd",
                            float(state.get("cost_usd_total") or 0.0), state.get("ledger_total"))
            paid = _ledger(forest_dir)
            spent = (sum(float(r.get("cost_usd") or 0.0) for r in rows)
                     + _paid_beside_trees(paid))
            print(f"{TAG} tree {i}: ended {state.get('status')} earlier; set aside as "
                  f"{aside.name} and grown again", flush=True)
            state = None
        if state is not None:
            rows.append({**_tree_row(i, tree_id, state, args), "kept": True})
            print(f"{TAG} tree {i}: kept from an earlier call ({state.get('status')})",
                  flush=True)
            if on_tree is not None:
                on_tree(rows)
            continue
        if args.readout_only:
            continue
        cap: list[str] = []
        if live:
            left = float(args.max_cost_usd) - spent
            budget = min(float(per_tree), left - float(args.reserve_usd))
            if budget < MIN_TREE_BUDGET:
                print(f"{TAG} stopping before tree {i}: ${left:.2f} left of the cap",
                      flush=True)
                break
            cap = ["--max-cost-usd", str(budget)]
        seed = args.seed_base + i
        print(f"{TAG} tree {i}/{args.trees}: seed {seed} -> {tree_id}", flush=True)
        rc = rte.main([*rest, "--seed", str(seed), "--experiment-id", tree_id,
                       "--out-root", str(trees_dir), *cap])
        state = _tree_state(run_dir)
        # The tree runner exits 3 when a tree stops on its cap: that tree is
        # still usable, so judge by the saved status, not the exit code.
        if state is None or (rc != 0 and state.get("status") not in USABLE):
            print(f"{TAG} tree {i} failed (exit {rc}, status "
                  f"{None if state is None else state.get('status')}); stopping", flush=True)
            if state is not None:
                rows.append(_tree_row(i, tree_id, state, args))
                if on_tree is not None:
                    on_tree(rows)
            break
        rows.append(_tree_row(i, tree_id, state, args))
        if on_tree is not None:
            on_tree(rows)
        if state.get("status") not in USABLE or state.get("status") in STOP_AFTER:
            print(f"{TAG} tree {i} ended {state.get('status')}; stopping", flush=True)
            break
    return rows


def _tree_row(i: int, tree_id: str, state: dict[str, Any], args: argparse.Namespace,
              ) -> dict[str, Any]:
    return {"tree": f"t{i}", "experiment_id": tree_id, "seed": args.seed_base + i,
            "status": state.get("status"), "cost_usd": state.get("cost_usd_total"),
            **{key: (state.get("ledger_total") or {}).get(key, 0) for key in ERROR_COUNTS},
            "n_accepted": (state.get("summary") or {}).get("n_accepted"),
            "tree_version": (state.get("current_tree") or {}).get("version"),
            "error": state.get("error"),
            "rate_limit_pauses": state.get("rate_limit_pauses", 0),
            "rate_limited_unknown_answers": state.get("rate_limited_unknown_answers", 0),
            "drafter_quality": state.get("drafter_quality")}


def tree_file(run_dir: Path, row: dict[str, Any]) -> Path | None:
    """The tree a run left: tree.final.json, or for a run killed mid-growth
    its last accepted version under trees/."""
    final = run_dir / "tree.final.json"
    if final.is_file():
        return final
    version = row.get("tree_version")
    if row.get("status") == INTERRUPTED and version:
        path = run_dir / "trees" / f"{version}.json"
        if path.is_file():
            return path
    return None


def _trees_key(rows: list[dict[str, Any]], trees_dir: Path) -> list[tuple[str, ...]]:
    """Which trees, at which versions, a forest's merge was made from."""
    return sorted((str(r.get("tree")), str(r.get("experiment_id")), str(r.get("tree_version")))
                  for r in rows if usable(r, trees_dir))


def usable(row: dict[str, Any], trees_dir: Path) -> bool:
    if row.get("status") in USABLE:
        return tree_file(trees_dir / row["experiment_id"], row) is not None
    return (row.get("status") == INTERRUPTED
            and tree_file(trees_dir / row["experiment_id"], row) is not None)


def _ledger(forest_dir: Path) -> dict[str, float]:
    path = forest_dir / SPEND_LEDGER
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return {**{key: int(data.get(key) or 0) for key in ERROR_COUNTS},
            **{key: float(data.get(key) or 0.0)
               for key in ("readout_usd", "merge_usd", "stopped_trees_usd")}}


def _paid_beside_trees(paid: dict[str, float]) -> float:
    """Spend not in any current tree's record: readouts, merges and trees a
    provider stopped that were set aside and grown again."""
    return paid["readout_usd"] + paid["merge_usd"] + paid["stopped_trees_usd"]


def _ledger_add(forest_dir: Path, key: str, usd: float,
                counts: dict[str, Any] | None = None) -> dict[str, float]:
    data = _ledger(forest_dir)
    data[key] = round(data[key] + float(usd or 0.0), USD_DIGITS)
    for name in ERROR_COUNTS:
        data[name] += int((counts or {}).get(name) or 0)
    (forest_dir / SPEND_LEDGER).write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def _error_totals(rows: list[dict[str, Any]], paid: dict[str, float]) -> dict[str, int]:
    """Current trees plus live readout attempts and archived trees, including prior runs."""
    return {key: int(paid[key] + sum(r.get(key, 0) for r in rows)) for key in ERROR_COUNTS}


def _terminal(error: str | None) -> bool:
    return error == "refusal" or (error or "").startswith("safety_block:")


def balanced_chunks(items: list[Any], size: int) -> list[list[Any]]:
    """``items`` in the fewest calls of at most ``size``, as equal as possible
    (17 at 8 a call: 6, 6, 5; 9: 5, 4), so no question is left alone or in a
    small remainder call."""
    n = len(items)
    parts = -(-n // max(1, size)) if n else 0
    out: list[list[Any]] = []
    start = 0
    for i in range(parts):
        width = n // parts + (1 if i < n % parts else 0)
        out.append(items[start:start + width])
        start += width
    return out


def readout(setup: dict[str, Any], trees: dict[str, DecisionTree], tree_dirs: list[Path],
            forest_dir: Path, *, live: bool, targs: argparse.Namespace,
            budget: float | None, ask: bool = True, chunk: int = READOUT_CHUNK,
            seed_from: str = "training") -> tuple[AnswerStore, dict[str, Any]]:
    """Every tree's questions on every planned image, reusing the trees'
    answers for the images ``seed_from`` names (training, all or none).
    With ``ask`` False nothing is asked (a free re-analysis)."""
    plan = setup["plan"]
    order = [*plan["fit_ids"], *plan["gate_ids"], *_benchmark_ids(plan)]
    if (live and _benchmark_ids(plan)) or set(setup["images"]) != set(order):
        raise ValueError("Forest readout includes images outside the permitted split")
    digit_root = forest.digit_seed(trees)
    root = digit_root.node("r") if digit_root else None
    if live and setup.get("area") == MNIST_POLICY_AREA and (
            root is None or root.question != rte.simple_mnist_tree().node("r").question):
        raise ValueError("Live MNIST readout requires the direct digit question")
    store = AnswerStore(forest_dir / "answers.jsonl")
    seeded = 0
    seed_ids = ({*plan["fit_ids"]} if seed_from == "training"
                else set(setup["images"]) if seed_from == "all" else set())
    for run_dir in tree_dirs:
        if not seed_ids:
            break
        path = run_dir / "answers.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = Answer(**json.loads(line))
            except json.JSONDecodeError:
                continue          # a torn line from a killed tree; asked again
            if (root and row.question_id == root.question_id and not row.error
                    and not valid_digit_answer(row, require_live=live)):
                continue
            if ((row.error and not _terminal(row.error)) or row.image_id not in seed_ids
                    or store.has(row.image_key, row.question_id, row.model_id)):
                continue
            store.put(row)
            seeded += 1
    questions = forest.union_questions(trees)
    models = setup["models"]
    if live:
        routers = {m: rte.build_router(m) for m in models}
    else:
        strategy = None
        if targs.simulate_accuracy is not None:
            from pipeline.tree.simulate import simulated_strategy

            strategy = simulated_strategy(setup["truth"], setup["task"].classes,
                                          accuracy=targs.simulate_accuracy,
                                          seed=int(setup["plan"]["seed"]))
        routers = {m: FakeRouter(m, strategy=strategy) for m in models}
    jobs = []
    # Fit first, then gate. Retry failed calls on resume except explicit
    # refusals and safety blocks, which remain unknown.
    for image_id in order:
        image = setup["images"][image_id]
        for m in models:
            need = []
            for q, text in questions.items():
                prior = store.get(image.key, q, m)
                if root and q == root.question_id:
                    if (not valid_digit_answer(prior, require_live=live)
                            and not (prior and _terminal(prior.error))):
                        jobs.append((routers[m], image, [Question(q, text, options=root.options)]))
                elif prior is None or (prior.error and not _terminal(prior.error)):
                    need.append(Question(q, text))
            for part in balanced_chunks(need, chunk):
                jobs.append((routers[m], image, part))
    spent = 0.0
    n_calls = 0
    counts = dict.fromkeys(ERROR_COUNTS, 0)
    stopped = None
    if not ask:
        jobs = []
    class _ReadoutCap(Exception):
        pass

    guard = ProviderGuard(log=lambda text: print(f"{TAG} {text}", flush=True))
    stamps: dict[int, int] = {}
    tries: dict[int, int] = {}
    stopped_status = None

    def _before_submit() -> None:
        if counts["unpriced_calls"]:
            raise RouterFailing("Decisions response without usable billing data")
        if budget is not None and spent >= budget:
            raise _ReadoutCap
        guard.check()

    unbooked, n_unbooked = 0.0, 0
    pending = dict.fromkeys(ERROR_COUNTS, 0)
    try:
        # A rolling pool, one lane per judge, kept in step so a cap that
        # binds leaves both judges with the same images read; the cap is
        # checked before every submit, so only calls in flight can pass it.
        for _index, call in ask_stream(jobs, concurrency=int(targs.concurrency),
                                       before_submit=_before_submit,
                                       max_lead=int(targs.concurrency),
                                       on_submit=lambda i: stamps.__setitem__(i, guard.stamp())):
            kind = guard.note(call, stamps.get(_index, 0))
            store.put_call(call, phase="forest_readout")
            with (forest_dir / "calls.jsonl").open("a", encoding="utf-8") as fh:
                record = router_call_record(call, phase="forest_readout", stage="final")
                fh.write(json.dumps(record, sort_keys=True) + "\n")
            events = router_call_counts(call)
            for key, count in events.items():
                counts[key] += count
                pending[key] += count
            retryable = (kind in (*TRANSIENT, "error") and not _terminal(call.error)
                         and not call.question_errors)
            if retryable and tries.get(_index, 0) < (
                    RATE_LIMIT_RETRIES if kind in TRANSIENT else 1):
                # Asked again at the end of its judge's queue; a later answer
                # replaces the failed one. What still fails is asked by the
                # next readout of this forest.
                tries[len(jobs)] = tries.get(_index, 0) + 1
                jobs.append(jobs[_index])
            cost = 0.0 if events["unpriced_calls"] else float(call.cost_usd or 0.0)
            spent = round(spent + cost, USD_DIGITS)
            unbooked = round(unbooked + cost, USD_DIGITS)
            n_unbooked += 1
            n_calls += 1
            if live and (n_unbooked >= 40 or events["unpriced_calls"]):
                # Booked every 40 calls, so an abnormal stop leaves the books
                # right to within one block.
                _ledger_add(forest_dir, "readout_usd", unbooked, pending)
                unbooked, n_unbooked = 0.0, 0
                pending = dict.fromkeys(ERROR_COUNTS, 0)
    except _ReadoutCap:
        stopped = f"readout stopped at ${spent:.2f}, the cap left for it"
    except (RouterRateLimited, RouterBilling, RouterFailing) as exc:
        stopped = f"readout stopped: {exc}"
        stopped_status = stop_status(exc)
    finally:
        if live and n_unbooked:
            _ledger_add(forest_dir, "readout_usd", unbooked, pending)
    if counts["unpriced_calls"]:  # includes the final batch, after the last submit
        stopped_status = "stopped_router_errors"
        stopped = "Decisions returned a response without usable billing data"
    # Include partial failures and terminal errors retained from earlier calls.
    # A successful retry replaces the original failure in the store.
    image_keys = {image.key for image in setup["images"].values()}
    failed = {row.call_id or (row.image_key, row.model_id, row.question_id)
              for row in store.rows() if (row.error or (
                  root and row.question_id == root.question_id
                  and not valid_digit_answer(row, require_live=live))) and row.image_key in image_keys
              and row.model_id in models and row.question_id in questions}
    return store, {"seeded_answers": seeded, "seeded_from": seed_from,
                   "questions_per_call": chunk, "chunks": "balanced",
                   "calls": n_calls, **counts,
                   "cost_usd": spent, "questions": len(questions),
                   "stopped": stopped, "stopped_status": stopped_status,
                   "failed_calls_left": len(failed),
                   "rate_limit_pauses": guard.pauses_total}


def analyse(setup: dict[str, Any], trees: dict[str, DecisionTree], store: AnswerStore,
            forest_dir: Path, *, targs: argparse.Namespace, args: argparse.Namespace,
            live: bool, budget: float | None,
            reuse_llm: dict[str, Any] | None = None) -> dict[str, Any]:
    plan, truth, task, models = setup["plan"], setup["truth"], setup["task"], setup["models"]
    images = setup["images"]
    answers = answers_by_pair(store, images.values(), models)
    fit_ids, gate_ids, bench_ids = plan["fit_ids"], plan["gate_ids"], _benchmark_ids(plan)
    if live and bench_ids:
        raise ValueError("Live forest analysis cannot score the benchmark")

    def roles():
        yield "training", fit_ids
        yield "validation", gate_ids
        if not plan.get("development_only"):
            yield "benchmark", bench_ids
    questions = forest.union_questions(trees)
    digit_root = forest.digit_seed(trees)
    root_id = digit_root.node("r").question_id if digit_root else None
    # An image counts only when every judge answered every question: a
    # readout cut short leaves later (benchmark) images unread, and an unread
    # answer would send them down default branches.
    def _read(image_id: str, model: str, qid: str) -> bool:
        row = store.get(images[image_id].key, qid, model)
        if qid == root_id:
            return valid_digit_answer(row, require_live=live)
        if digit_root:
            return bool(row and not row.error and row.answer in ("yes", "no"))
        return row is not None and not row.error     # a failed call is not an answer

    complete = {i for i in images
                if all(_read(i, m, q) for m in models for q in questions)}
    coverage = {role: {"n": len(ids), "complete": sum(1 for i in ids if i in complete)}
                for role, ids in roles()}
    # Require the choice for coverage, but never count it as a learned rule.
    if digit_root:
        del questions[root_id]
    fit_ids = [i for i in fit_ids if i in complete]
    gate_ids = [i for i in gate_ids if i in complete]
    bench_ids = [i for i in bench_ids if i in complete]
    fit_answers = {k: v for k, v in answers.items() if k[0] in set(fit_ids)}
    rule_of, pairs = forest.equivalence_clusters(list(questions), fit_answers)

    def _scores(tree: DecisionTree) -> dict[str, Any]:
        return {role: forest.score(forest.decide(tree, ids, models, truth, answers),
                                   truth, task=task)
                for role, ids in roles()}

    tree_scores = {n: _scores(t) for n, t in trees.items()}
    # These agreement fields are benchmark measures. Never substitute the
    # development gate when the benchmark stays sealed.
    def benchmark(tree):
        return forest.decide(tree, bench_ids, models, truth, answers) if bench_ids else {}

    bench = {n: benchmark(t) for n, t in trees.items()}
    conv = forest.convergence(trees, bench, rule_of)
    best = sorted(trees, key=lambda n: (-(tree_scores[n]["validation"]["accuracy"] or 0), n))[0]
    best_gate = forest.decide(trees[best], gate_ids, models, truth, answers)
    common = dict(area=setup["area"], classes=list(task.classes), criterion=targs.criterion,
                  max_depth=targs.max_depth, max_leaves=targs.max_leaves,
                  min_leaf=targs.min_leaf, min_gain=targs.min_gain,
                  alpha=targs.chance_alpha, permutations=targs.permutations, digit_root=digit_root)
    merges: dict[str, Any] = {}
    fit_tree, fit_log = forest.fit_tree(questions, fit_ids, models, truth, answers,
                                        seed="merge-fit", version="m-fit", **common)
    fit_tree.save(forest_dir / "merge.fit.json")
    merges["fit"] = {"tree": fit_tree.to_dict(), "splits": fit_log,
                     "scores": _scores(fit_tree),
                     "gate_vs_best": forest.gate_verdict(
                         forest.decide(fit_tree, gate_ids, models, truth, answers),
                         best_gate, truth, task=task,
                         baseline=forest.decide(digit_root, gate_ids, models, truth, answers)
                         if digit_root else None)}
    # Split halves: two merges from disjoint sets of trees. If the method
    # converges, they agree with each other more than single trees do.
    names = list(trees)
    halves = [names[0::2], names[1::2]]
    half_trees = {}
    for h, part in enumerate(halves, start=1):
        qs = forest.union_questions({n: trees[n] for n in part})
        half_trees[f"half{h}"], _ = forest.fit_tree(qs, fit_ids, models, truth, answers,
                                                    seed=f"merge-half{h}",
                                                    version=f"m-half{h}", **common)
    half_bench = {h: benchmark(t) for h, t in half_trees.items()}
    half_rules = forest.convergence(half_trees, half_bench, rule_of)
    merges["split_halves"] = {"trees": {h: part for h, part in zip(half_trees, halves)},
                              "convergence": {k: half_rules[k] for k in (
                                  "mean_rule_jaccard", "mean_decision_agreement",
                                  "mean_path_agreement", "same_root_share")},
                              "scores": {h: _scores(t) for h, t in half_trees.items()}}
    if digit_root:
        merges["llm"] = {"skipped": DIGIT_MERGE_SKIP, "calls": 0, "cost_usd": 0.0}
    elif not args.no_llm_merge:
        merges["llm"] = _llm_merge(setup, trees, questions, rule_of, answers, tree_scores,
                                   forest_dir, targs=targs, args=args, live=live,
                                   budget=budget, best_gate=best_gate, scores_fn=_scores,
                                   fit_ids=fit_ids, gate_ids=gate_ids, reuse=reuse_llm)
    return {
        "questions": [{"question_id": q, "question": t, **rule_of[q]}
                      for q, t in questions.items()],
        "equivalence": {"min_agreement": forest.EQUIV_MIN_AGREEMENT,
                        "min_overlap": forest.EQUIV_MIN_OVERLAP,
                        "pairs_close": [p for p in pairs if p["agreement"] >= 0.8
                                        or p["agreement"] <= 0.2]},
        "trees": {n: {"tree": t.to_dict(), "scores": tree_scores[n]} for n, t in trees.items()},
        "best_single_by_validation_accuracy": best,
        "trees_without_splits": [n for n, tr in trees.items() if tr.n_questions == int(bool(digit_root))],
        **({"baseline": {"tree": digit_root.to_dict(), "scores": _scores(digit_root)}}
           if digit_root else {}),
        "coverage": coverage,
        "convergence": conv,
        "merges": merges,
    }


def _llm_merge(setup, trees, questions, rule_of, answers, tree_scores, forest_dir, *,
               targs, args, live, budget, best_gate, scores_fn, fit_ids, gate_ids,
               reuse=None) -> dict[str, Any]:
    from pipeline.policy_diff import call_and_parse_with_reask
    from pipeline.providers.pricing import compute_call_cost

    truth, task, models = setup["truth"], setup["task"], setup["models"]
    if reuse is not None:
        # A free re-analysis: keep the model's merged tree and what it cost,
        # score and gate it again on the current answers.
        out = {k: v for k, v in reuse.items() if k not in ("scores", "gate_vs_best")}
        out["reused"] = True
        if reuse.get("tree"):
            tree = DecisionTree.from_dict(reuse["tree"])
            out.update({"scores": scores_fn(tree), "gate_vs_best": forest.gate_verdict(
                forest.decide(tree, gate_ids, models, truth, answers), best_gate, truth,
                task=task)})
        return out
    table = forest.question_table(questions, rule_of, trees, answers, truth, fit_ids)
    messages = forest.merge_messages(
        trees, table, classes=task.classes, max_depth=targs.max_depth,
        max_leaves=targs.max_leaves,
        scores={n: {k: s["validation"][k] for k in ("accuracy", "recall", "fpr")}
                for n, s in tree_scores.items()})
    usage: list[dict[str, Any]] = []
    if live:
        if budget is not None and budget < 0.5:
            return {"skipped": f"only ${budget:.2f} left of the cap"}
        from pipeline.providers.registry import get_chat_callable

        paid_chat = get_chat_callable(args.merge_model, usage_sink=usage)
    else:
        paid_chat = forest.fake_merge_chat(trees)
    replies: list[Any] = []

    def _usage_cost() -> float:
        return sum(compute_call_cost(r.get("model_id") or args.merge_model,
                                     r.get("input_tokens"), r.get("output_tokens"),
                                     image_count=0) or 0.0 for r in usage)

    def chat(messages_in, **kw):
        # No new attempt once the attempts so far have used the budget; each
        # reply is kept for the audit trail.
        if live and budget is not None and replies and _usage_cost() >= budget - 0.25:
            raise RuntimeError(f"merge stopped: ${_usage_cost():.2f} of ${budget:.2f} used")
        reply = paid_chat(messages_in, **kw)
        replies.append(reply if isinstance(reply, (str, dict, list)) else str(reply))
        return reply
    kwargs = dict(questions=questions, area=setup["area"], classes=task.classes,
                  max_depth=targs.max_depth, max_leaves=targs.max_leaves)
    error = None
    tree = rationale = None
    try:
        _raw, (tree, rationale), _convo = call_and_parse_with_reask(
            chat, messages, parse=lambda raw: forest.parse_merge(raw, **kwargs),
            parse_attempts=3, model_id=args.merge_model, reasoning_effort=args.merge_effort,
            reasoning_effort_override=args.merge_effort, timeout_s=600.0, retries=2,
            backoff_s=2.0)
    except Exception as exc:  # noqa: BLE001 - recorded, the rest of the readout stands
        error = f"{type(exc).__name__}: {exc}"[:400]
    cost = _usage_cost()
    (forest_dir / "merge.llm.messages.json").write_text(json.dumps(messages, indent=1),
                                                        encoding="utf-8")
    (forest_dir / "merge.llm.replies.json").write_text(json.dumps(replies, indent=1,
                                                                  default=str),
                                                       encoding="utf-8")
    out: dict[str, Any] = {"model": args.merge_model, "effort": args.merge_effort,
                           "calls": len(usage) or 1, "cost_usd": round(cost, USD_DIGITS),
                           "usage": usage, "error": error}
    if tree is not None:
        tree.save(forest_dir / "merge.llm.json")
        out.update({"tree": tree.to_dict(), "rationale": rationale,
                    "scores": scores_fn(tree),
                    "gate_vs_best": forest.gate_verdict(
                        forest.decide(tree, gate_ids, models, truth, answers),
                        best_gate, truth, task=task)})
    return out


def main(argv: list[str] | None = None) -> int:
    args, rest = parse_args(argv)
    if args.estimate:
        return estimate(args, rest)
    targs = _tree_args(rest)
    live = bool(targs.live and targs.allow_spend)
    if targs.live and not targs.allow_spend and not args.analyse_only:
        print(f"{TAG} refusing --live without --allow-spend", file=sys.stderr)
        return 2
    if live and args.max_cost_usd is None and not args.analyse_only:
        print(f"{TAG} a live forest needs --max-cost-usd", file=sys.stderr)
        return 2
    if targs.mode != "tree":
        print(f"{TAG} the forest grows single trees (--mode tree)", file=sys.stderr)
        return 2
    forest_id = args.forest_id or mint_forest_id()
    root = args.forest_root or (ROOT / "data" / "tree-forests")
    forest_dir = root / forest_id
    prev_path = forest_dir / "forest.json"
    prev = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.is_file() else None
    if args.analyse_only:
        if prev is None or not prev.get("runs"):
            print(f"{TAG} --analyse-only needs a forest with finished trees in {forest_id}",
                  file=sys.stderr)
            return 2
        return reanalyse(args, rest, targs, forest_dir, prev)
    if prev is not None and live and not prev.get("live"):
        print(f"{TAG} cannot add live calls to a simulated forest. Use a new --forest-id.",
              file=sys.stderr)
        return 2
    if prev is not None and prev.get("live") and not live:
        print(f"{TAG} {forest_id} was grown live: a call without --live --allow-spend would "
              "mix simulated answers into it. Use --analyse-only for a free re-analysis.",
              file=sys.stderr)
        return 2
    if live and (_ledger(forest_dir)["unpriced_calls"] or any(
            ((_tree_state(path.parent) or {}).get("ledger_total") or {}).get("unpriced_calls")
            for path in (forest_dir / "trees").glob("*/experiment.json"))):
        print(f"{TAG} {forest_id} has unpriced Decisions calls. Reconcile usage before "
              "resuming paid work. --analyse-only remains available.", file=sys.stderr)
        return 4
    # A forest can resume across a change in defaults. Do not silently mix
    # previously grown constant-label trees with simple-prompt starts.
    if live or not args.readout_only:
        try:
            seed_tree, _ = rte.starting_tree(targs)
            if seed_tree.node("r").options:
                args.no_llm_merge = True
                if targs.max_depth < seed_tree.max_depth or targs.max_leaves < seed_tree.n_leaves:
                    raise ValueError("The digit question requires depth one and ten leaves")
        except ValueError as exc:
            print(f"{TAG} {exc}", file=sys.stderr)
            return 2
        for i in range(1, args.trees + 1):
            run = _tree_state(forest_dir / "trees" / f"{forest_id}-t{i}")
            if run and run.get("base_tree", {}).get("fingerprint") != seed_tree.fingerprint():
                print(f"{TAG} tree {i} started from a different policy. Use a new --forest-id "
                      "or replay the prior forest offline with --analyse-only.", file=sys.stderr)
                return 2
    try:
        setup = _setup(targs, live=live, previous=prev)
    except (OSError, ValueError, KeyError) as exc:
        print(f"{TAG} bad --split-plan: {exc}", file=sys.stderr)
        return 2
    if (setup["plan"].get("development_only") and prev is None
            and forest_dir.exists() and any(forest_dir.iterdir())):
        print(f"{TAG} prior forest has no recorded plan. Use a new --forest-id.", file=sys.stderr)
        return 2
    prev = prev or {}
    forest_dir.mkdir(parents=True, exist_ok=True)
    started = _utcnow()
    record: dict[str, Any] = {
        "schema": "rush.tree_forest.v1", "forest_id": forest_id, "started_at": started,
        "live": live, "status": "growing", **_forest_facts(targs, args),
        "development_only": bool(setup["plan"].get("development_only")),
        "split_plan_fingerprint": setup["plan"].get("fingerprint"),
        "trees_requested": args.trees, "seed_base": args.seed_base,
        "tree_args": rest, "max_cost_usd": args.max_cost_usd, "runs": [],
    }

    def _write(rows: list[dict[str, Any]]) -> None:
        record["runs"] = rows
        paid = _ledger(forest_dir)
        record["error_totals"] = _error_totals(rows, paid)
        record["cost_usd_total"] = round(sum(float(r.get("cost_usd") or 0.0) for r in rows)
                                         + _paid_beside_trees(paid), USD_DIGITS)
        _save_record(forest_dir, record)

    _write([])
    rows = grow(args, rest, forest_dir, live, on_tree=_write)
    trees_dir = forest_dir / "trees"
    done = [r for r in rows if usable(r, trees_dir)]
    # Trees' own spend plus what earlier calls paid for readouts and merges,
    # so the cap holds when a forest is resumed.
    earlier = _ledger(forest_dir)
    spent = (sum(float(r.get("cost_usd") or 0.0) for r in rows)
             + _paid_beside_trees(earlier))
    record["runs"] = rows
    record["interrupted_trees"] = [r["tree"] for r in done if r["status"] == INTERRUPTED]
    halted = next((r for r in rows if r.get("status") in STOP_AFTER and not r.get("kept")),
                  None)
    if halted is not None:
        # A provider stopped a tree: the readout and merge would hit it too.
        record.update({"status": halted["status"],
                       "stopped_by": {"tree": halted["tree"], "error": halted.get("error")},
                       "cost_usd_total": round(spent, USD_DIGITS), "finished_at": _utcnow()})
        _save_record(forest_dir, record)
        print(f"{TAG} STOPPED: tree {halted['tree']} ended {halted['status']} "
              f"({halted.get('error')}); no readout or merge. Fix the cause and run the "
              "same command again: finished trees are kept.", file=sys.stderr, flush=True)
        return 4
    if len(done) < 2:
        record["status"] = "too few trees to merge"
        record["cost_usd_total"] = round(spent, USD_DIGITS)
        _save_record(forest_dir, record)
        print(f"{TAG} {len(done)} tree(s) completed; nothing to merge", flush=True)
        return 0
    trees = {r["tree"]: DecisionTree.load(tree_file(trees_dir / r["experiment_id"], r))
             for r in done}
    if forest.digit_seed(trees):
        record["merge_model"] = None
        args.no_llm_merge = True
    left = None if args.max_cost_usd is None else float(args.max_cost_usd) - spent
    readout_budget = None if left is None else max(0.0, left - (0 if args.no_llm_merge else 1.0))
    print(f"{TAG} readout: {len(forest.union_questions(trees))} questions from "
          f"{len(trees)} trees on {len(setup['images'])} images", flush=True)
    store, read = readout(setup, trees, [trees_dir / r["experiment_id"] for r in done],
                          forest_dir, live=live, targs=targs, budget=readout_budget,
                          chunk=args.readout_chunk, seed_from=args.readout_seed)
    spent += read["cost_usd"]          # booked in the ledger block by block
    if read.get("stopped") or read.get("failed_calls_left"):
        # A provider stopped the readout, or calls still failed: no paid
        # merge on a half-read forest (on a billing stop it would be refused
        # too). The next run of the same command asks what is missing.
        args.no_llm_merge = True
    merge_budget = None if args.max_cost_usd is None else float(args.max_cost_usd) - spent
    # The same trees and no new answer since the last run of this command:
    # its model merge stands (a rerun never pays for the same merge twice).
    prev_llm = (prev.get("merges") or {}).get("llm") or {}
    reuse = (prev_llm if prev_llm.get("tree") and read["calls"] == 0
             and _trees_key(prev.get("runs") or [], trees_dir) == _trees_key(done, trees_dir)
             else None)
    result = analyse(setup, trees, store, forest_dir, targs=targs, args=args, live=live,
                     budget=merge_budget, reuse_llm=reuse)
    llm = result["merges"].get("llm") or {}
    llm_cost = 0.0 if llm.get("reused") else float(llm.get("cost_usd") or 0.0)
    if live:
        _ledger_add(forest_dir, "merge_usd", llm_cost)
    record["spend_ledger"] = _ledger(forest_dir)
    record["error_totals"] = _error_totals(rows, record["spend_ledger"])
    record.update({"status": (read.get("stopped_status") or (
                       "readout_incomplete" if read["stopped"] or read.get("failed_calls_left")
                       else "completed")),
                   "readout": read, **result,
                   "cost_usd_total": round(spent + llm_cost, USD_DIGITS),
                   "finished_at": _utcnow()})
    _save_record(forest_dir, record)
    _print_summary(record)
    if read.get("stopped_status") or read.get("failed_calls_left"):
        why = read.get("stopped") or f"{read['failed_calls_left']} readout call(s) still failed"
        print(f"{TAG} STOPPED: {why}; no model merge. Review calls.jsonl before retrying. "
              "Refusals and safety blocks are retained.", file=sys.stderr, flush=True)
        return 4
    if read["stopped"]:
        return 3                        # the cap cut the readout short
    return 0


def reanalyse(args: argparse.Namespace, rest: list[str], targs: argparse.Namespace,
              forest_dir: Path, prev: dict[str, Any]) -> int:
    """Re-score a finished forest from its stored answers: no call, no spend.
    The record before the first re-analysis is kept as forest.original.json."""
    if prev.get("status") == "growing" and not args.run_ended:
        print(f"{TAG} the forest's record says growing: let the run end. If its process "
              "died, add --run-ended to re-analyse what it left", file=sys.stderr)
        return 2
    # The forest's own shape comes from the record, not this command line.
    if prev.get("trees_requested") is not None:
        args.trees = int(prev["trees_requested"])
    if prev.get("seed_base") is not None:
        args.seed_base = int(prev["seed_base"])
    paid_flags = {"--live", "--allow-spend"}
    stored = [a for a in (prev.get("tree_args") or []) if a not in paid_flags]
    given = [a for a in rest if a not in paid_flags]
    if stored and stored != given:
        print(f"{TAG} --analyse-only needs the run's own tree arguments "
              f"(tree_args in forest.json), apart from --live and --allow-spend",
              file=sys.stderr)
        return 2
    try:
        setup = _setup(targs, live=False, previous=prev)
    except (OSError, ValueError, KeyError) as exc:
        print(f"{TAG} bad --split-plan: {exc}", file=sys.stderr)
        return 2
    args.readout_only = True
    rows = grow(args, rest, forest_dir, live=False)
    trees_dir = forest_dir / "trees"
    done = [r for r in rows if usable(r, trees_dir)]
    if len(done) < 2:
        print(f"{TAG} {len(done)} usable tree(s); nothing to re-analyse", file=sys.stderr)
        return 2
    original = forest_dir / "forest.original.json"
    if not original.is_file():
        original.write_text(json.dumps(prev, indent=1), encoding="utf-8")
    trees = {r["tree"]: DecisionTree.load(tree_file(trees_dir / r["experiment_id"], r))
             for r in done}
    # Seed as the run did: its readout block, else (a run that died before
    # its readout) the seed it was started with; only records older than
    # both reused every answer.
    seed_from = ((prev.get("readout") or {}).get("seeded_from")
                 or prev.get("readout_seed") or "all")
    store, read = readout(setup, trees, [trees_dir / r["experiment_id"] for r in done],
                          forest_dir, live=False, targs=targs, budget=None, ask=False,
                          seed_from=seed_from)
    reuse = (prev.get("merges") or {}).get("llm")
    # Never a new (or fake) merge call here; a stored one is always kept.
    args.no_llm_merge = not reuse
    result = analyse(setup, trees, store, forest_dir, targs=targs, args=args, live=False,
                     budget=None, reuse_llm=reuse or None)
    record = dict(prev)
    record.update({**_forest_facts(targs, args), "runs": rows, **result,
                   "interrupted_trees": [r["tree"] for r in done
                                         if r["status"] == INTERRUPTED],
                   "reanalysed_at": _utcnow(),
                   "reanalysis": {"seeded_answers": read["seeded_answers"], "calls": 0}})
    for key in ("live", "max_cost_usd", "merge_model", "per_tree_max_cost_usd",
                "reserve_usd"):
        if key in prev:
            record[key] = prev[key]     # what the run itself used
    if prev.get("status") == "growing":
        # Its process died before the end: the stored total is from the last
        # per-tree write, so add up the trees and the ledger again.
        paid = _ledger(forest_dir)
        record["status"] = "ended_early"
        record["spend_ledger"] = paid
        record["error_totals"] = _error_totals(rows, paid)
        record["cost_usd_total"] = round(
            sum(float(r.get("cost_usd") or 0.0) for r in rows)
            + _paid_beside_trees(paid), USD_DIGITS)
    _save_record(forest_dir, record)
    _print_summary(record)
    return 0


def _print_summary(record: dict[str, Any]) -> None:
    conv = record["convergence"]
    print(f"{TAG} {record['forest_id']}: {conv['n_trees']} trees, {conv['n_questions']} "
          f"questions, {conv['n_rules']} rules; recurring question share "
          f"{conv['recurring_question_share']}; mean rule Jaccard {conv['mean_rule_jaccard']}; "
          f"decision agreement {conv['mean_decision_agreement']}; path agreement "
          f"{conv['mean_path_agreement']}; same root {conv['same_root_share']}")
    role = "validation" if record.get("development_only") else "benchmark"
    for name, row in record["trees"].items():
        s = row["scores"]
        label = "benchmark sealed" if role == "validation" else f"benchmark acc {s[role]['accuracy']}"
        print(f"  {name}: validation acc {s['validation']['accuracy']} | {label} | "
              f"{role} recall {s[role]['recall']} fpr {s[role]['fpr']}")
    for kind in ("fit", "llm"):
        m = record["merges"].get(kind) or {}
        if "scores" in m:
            g = m["gate_vs_best"]
            print(f"  merge {kind}: {role} acc {m['scores'][role]['accuracy']} | "
                  f"gate vs best single: {'PASS' if g['pass'] else 'fail'} ({g['reason']})")
        elif m:
            print(f"  merge {kind}: {m.get('error') or m.get('skipped')}")
    halves = record["merges"]["split_halves"]["convergence"]
    print(f"  split-half merges: decision agreement {halves['mean_decision_agreement']}, "
          f"rule Jaccard {halves['mean_rule_jaccard']}")
    cov = record.get("coverage") or {}
    if any(c["complete"] < c["n"] for c in cov.values()):
        print("  NOTE: scored only on fully read images: " + ", ".join(
            f"{role} {c['complete']} of {c['n']}" for role, c in cov.items()))
    print(f"{TAG} spend ${record['cost_usd_total']:.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
