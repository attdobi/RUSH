#!/usr/bin/env python3
"""Does a judge answer a yes/no question the same way asked alone as when it
shares one call with other questions?

The first MNIST forest (20 December) suggested not: on its root candidates
Luna said yes on 19% of training answers in shared calls (8 or 9 questions a
call, the candidate screen) but 46% at the gate (one question a call), while
Gemini stayed near 20% both ways. The two kinds of call covered different
images, so this script asks the SAME questions on the SAME images both ways:

* alone: one question per call;
* shared: ``--shared-size`` questions per call (8, the screen's size).

For each judge and shape it reports the yes rate, how often the two shapes
agree, how often the two judges agree, and how well each question separates
the classes (``drafter_quality.candidate_quality``: one class against the
rest on MNIST). The last tells which shape is more informative, not only
whether they differ.

Questions come from finished tree runs (``--questions-from``): every
question that reached a gate, or with ``--all-candidates`` every drafted
candidate. Images are ``--images`` training images of the split plan, picked
by a seeded hash. Tree runner options (``--area``, ``--models``,
``--split-plan``, ``--live --allow-spend``, ``--simulate-accuracy``) pass
through.

    python scripts/call_shape_check.py --questions-from <tree run dirs> \\
        --area MNIST_Digits --models openai/gpt-6-luna-low,google/gemini-3.1-flash-lite \\
        --split-plan data/split-plans/MNIST_Digits.seed42.fit100.gate100.val200.json \\
        --drafter-model openai/gpt-6.3-astra-medium --images 40 --estimate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_tree_experiment as rte  # noqa: E402
import run_tree_forest as rtf  # noqa: E402

from pipeline.tree.answers import (  # noqa: E402
    AnswerStore,
    FakeRouter,
    ProviderGuard,
    Question,
    RouterBilling,
    RouterRateLimited,
    ask_stream,
)
from pipeline.tree.drafter_quality import candidate_quality  # noqa: E402

TAG = "[shape]"
BASE_INPUT_TOKENS = 2000     # one image and the instructions, as the forest estimate


def questions_from(run_dirs: list[Path], *, all_candidates: bool) -> dict[str, str]:
    """``{question_id: text}`` of questions that reached a gate in the runs
    (or every drafted candidate), first seen first."""
    out: dict[str, str] = {}
    for run_dir in run_dirs:
        state = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
        for cycle in state.get("cycles") or []:
            for split in cycle.get("splits") or []:
                rows = (split.get("candidates") or []) if all_candidates else (
                    [split["chosen"]] if split.get("gate") and split.get("chosen") else [])
                for row in rows:
                    qid, text = row.get("question_id"), row.get("question")
                    if qid and text and qid not in out:
                        out[str(qid)] = str(text)
    return out


def pick_images(ids: list[str], n: int, seed: int) -> list[str]:
    key = lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()  # noqa: E731
    return sorted(sorted(ids, key=key)[:n])


def parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions-from", type=Path, nargs="+", required=True,
                    help="Finished tree run folders (each with experiment.json).")
    ap.add_argument("--all-candidates", action="store_true")
    ap.add_argument("--max-questions", type=int, default=16)
    ap.add_argument("--images", type=int, default=40)
    ap.add_argument("--shared-size", type=int, default=8)
    ap.add_argument("--image-seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=None,
                    help="Output folder (default data/shape-checks/<UTC stamp>).")
    ap.add_argument("--max-cost-usd", type=float, default=None)
    ap.add_argument("--estimate", action="store_true")
    return ap.parse_known_args(argv)


def _jobs(routers, images, ids, questions, models, shared_size):
    """Per image: every judge's alone calls, then its shared calls, so a run
    cut short by the cap still has both shapes on the images it reached."""
    qs = [Question(q, t) for q, t in questions.items()]
    out = []
    for image_id in ids:
        image = images[image_id]
        for m in models:
            out.extend(("alone", (routers[m], image, [q])) for q in qs)
            out.extend(("shared", (routers[m], image, qs[s:s + shared_size]))
                       for s in range(0, len(qs), shared_size))
    return out


def analyse(stores, ids, images, questions, models, truth) -> dict[str, Any]:
    def ans(shape, m, i, q):
        row = stores[shape].get(images[i].key, q, m)
        return None if row is None or row.error else row.answer

    report: dict[str, Any] = {"by_judge": {}, "by_question": {}, "judges_agree": {}}
    for m in models:
        row: dict[str, Any] = {}
        for shape in ("alone", "shared"):
            got = [ans(shape, m, i, q) for i in ids for q in questions]
            got = [a for a in got if a is not None]
            row[shape] = {"answers": len(got),
                          "yes_rate": round(sum(a == "yes" for a in got) / len(got), 4)
                          if got else None,
                          "unknown_rate": round(sum(a == "unknown" for a in got) / len(got), 4)
                          if got else None}
        both = [(ans("alone", m, i, q), ans("shared", m, i, q)) for i in ids for q in questions]
        both = [(a, b) for a, b in both if a is not None and b is not None]
        row["same_answer_both_shapes"] = (round(sum(a == b for a, b in both) / len(both), 4)
                                          if both else None)
        report["by_judge"][m] = row
    for shape in ("alone", "shared"):
        pairs = [[ans(shape, m, i, q) for m in models] for i in ids for q in questions]
        pairs = [p for p in pairs if None not in p]
        report["judges_agree"][shape] = (round(sum(len(set(p)) == 1 for p in pairs)
                                               / len(pairs), 4) if pairs else None)
    for q, text in questions.items():
        row = {"question": text}
        for m in models:
            for shape in ("alone", "shared"):
                yes: dict[str, int] = {}
                no: dict[str, int] = {}
                for i in ids:
                    a = ans(shape, m, i, q)
                    if a == "yes":
                        yes[truth[i]] = yes.get(truth[i], 0) + 1
                    elif a == "no":
                        no[truth[i]] = no.get(truth[i], 0) + 1
                qual = candidate_quality(yes, no, positive_class=None, router_agreement=None)
                row[f"{m}|{shape}"] = {"n_yes": qual["n_yes"],
                                       "separation": qual["separation"],
                                       "separation_class": qual.get("separation_class")}
        report["by_question"][q] = row
    for m in models:
        for shape in ("alone", "shared"):
            seps = [abs(r[f"{m}|{shape}"]["separation"]) for r in report["by_question"].values()
                    if r[f"{m}|{shape}"]["separation"] is not None]
            report["by_judge"][m][shape]["median_abs_separation"] = (
                round(statistics.median(seps), 4) if seps else None)
    return report


def main(argv: list[str] | None = None) -> int:
    args, rest = parse_args(argv)
    targs = rtf._tree_args(rest)
    setup = rtf._setup(targs)
    models, images, truth = setup["models"], setup["images"], setup["truth"]
    questions = questions_from(args.questions_from, all_candidates=args.all_candidates)
    questions = dict(list(questions.items())[:args.max_questions])
    if not questions:
        print(f"{TAG} no question found in {args.questions_from}", file=sys.stderr)
        return 2
    ids = pick_images(list(setup["plan"]["fit_ids"]), args.images, args.image_seed)
    nq, k = len(questions), max(1, args.shared_size)
    shared_calls = -(-nq // k)
    cost = {}
    for m in models:
        alone = rte._router_call_cost(m, input_tokens=BASE_INPUT_TOKENS)["assumed"] or 0.0
        shared = rte._router_call_cost(
            m, input_tokens=BASE_INPUT_TOKENS + rte.EST_QUESTION_TOKENS * (min(k, nq) - 1),
            extra_output_tokens=rte.EST_ANSWER_TOKENS * (min(k, nq) - 1))["assumed"] or 0.0
        cost[m] = len(ids) * (nq * alone + shared_calls * shared)
    plan = {"questions": nq, "images": len(ids), "judges": models,
            "calls": len(ids) * len(models) * (nq + shared_calls),
            "cost_usd_assumed": round(sum(cost.values()), 4),
            "by_judge_usd": {m: round(c, 4) for m, c in cost.items()}}
    if args.estimate:
        print(json.dumps(plan, indent=1))
        return 0
    live = bool(targs.live and targs.allow_spend)
    if live and args.max_cost_usd is None:
        print(f"{TAG} a live check needs --max-cost-usd", file=sys.stderr)
        return 2
    out = args.out or ROOT / "data" / "shape-checks" / rtf._utcnow().replace(":", "")
    out.mkdir(parents=True, exist_ok=True)
    if live:
        routers = {m: rte.build_router(m) for m in models}
    else:
        strategy = None
        if targs.simulate_accuracy is not None:
            from pipeline.tree.simulate import simulated_strategy

            strategy = simulated_strategy(truth, setup["task"].classes,
                                          accuracy=targs.simulate_accuracy,
                                          seed=int(setup["plan"]["seed"]))
        routers = {m: FakeRouter(m, strategy=strategy) for m in models}
    stores = {s: AnswerStore(out / f"answers.{s}.jsonl") for s in ("alone", "shared")}
    jobs = _jobs(routers, images, ids, questions, models, k)
    spent, n_calls, n_errors, stopped = 0.0, 0, 0, None
    class _Cap(Exception):
        pass

    guard = ProviderGuard(log=lambda text: print(f"{TAG} {text}", flush=True))
    stamps: dict[int, int] = {}

    def _before_submit() -> None:
        if args.max_cost_usd is not None and spent >= float(args.max_cost_usd):
            raise _Cap
        guard.check()

    try:
        for index, call in ask_stream([job for _, job in jobs],
                                      concurrency=int(targs.concurrency),
                                      before_submit=_before_submit,
                                      max_lead=int(targs.concurrency),
                                      on_submit=lambda i: stamps.__setitem__(i, guard.stamp())):
            guard.note(call, stamps.get(index, 0))
            shape = jobs[index][0]
            stores[shape].put_call(call, phase=f"shape_check_{shape}")
            spent += float(call.cost_usd or 0.0)
            n_calls += 1
            n_errors += 1 if call.error else 0
    except _Cap:
        stopped = f"stopped at ${spent:.2f}, the cap"
    except (RouterRateLimited, RouterBilling) as exc:
        stopped = f"stopped: {exc}"
    report = analyse(stores, ids, images, questions, models, truth)
    record = {"schema": "rush.call_shape_check.v1", "live": live, "area": setup["area"],
              "split_plan": Path(targs.split_plan).name, "image_ids": ids,
              "shared_size": k, "plan": plan, "calls": n_calls, "errors": n_errors,
              "cost_usd": round(spent, 6), "stopped": stopped,
              "questions_from": [p.name for p in args.questions_from], **report}
    (out / "shape_check.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for m, row in report["by_judge"].items():
        print(f"{TAG} {m}: yes alone {row['alone']['yes_rate']} vs shared "
              f"{row['shared']['yes_rate']}; same answer both ways "
              f"{row['same_answer_both_shapes']}; median |separation| alone "
              f"{row['alone']['median_abs_separation']} vs shared "
              f"{row['shared']['median_abs_separation']}")
    print(f"{TAG} judges agree: alone {report['judges_agree']['alone']}, shared "
          f"{report['judges_agree']['shared']}")
    print(f"{TAG} {n_calls} calls, {n_errors} errors, ${spent:.4f}"
          + (f" ({stopped})" if stopped else "") + f"; record: {out / 'shape_check.json'}")
    if not live:
        print(f"{TAG} NOTE: simulated or fake answers. These numbers are not measurements.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
