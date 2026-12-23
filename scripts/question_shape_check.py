#!/usr/bin/env python3
"""How should a judge be asked a tree's yes/no question?

The hidden-rule test of 22 December offered a tree the right question, and Luna
answered it badly: one image per call, it said yes to 3 of 8 zeros. In the
graph's requests, ten images at a time, it had flagged none of them. This
script asks the same questions about the same training images in several shapes:

* ``one``: one image per call, as trees did until then;
* ``one_short``: one image in the judges' short format, with a reason;
* ``ten``: ten images per request in that format, as judges read a policy.

Every shape is read ``--readings`` times. The record gives the yes rate per
class and how often two readings agree. Without ``--allow-spend`` the answers
are made up and nothing is called.

    python scripts/question_shape_check.py --area Flagged_Digits \\
        --split-plan <plan> --manifest <manifest> \\
        --question "Is the handwritten digit one of 3, 5, or 8?" \\
        --allow-spend --max-cost-usd 0.50
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from call_shape_check import pick_images  # noqa: E402

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment import judge_pass  # noqa: E402
from pipeline.experiment.split_plan import load_split_plan  # noqa: E402
from pipeline.manifest import load_records  # noqa: E402
from pipeline.providers.ontology import get_ontology  # noqa: E402
from pipeline.scoring.tasks import task_for_area  # noqa: E402
from pipeline.tree.answers import (  # noqa: E402
    AnswerStore, FakeRouter, ImageGroup, ImageRef, ProviderGuard, Question, ask_stream, build_router)
from pipeline.tree.model import question_id  # noqa: E402

TAG = "[question shape]"
SHAPES = ("one", "one_short", "ten")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--area", required=True)
    ap.add_argument("--split-plan", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--models", default="openai/gpt-6-luna-low")
    ap.add_argument("--question", action="append", required=True)
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--readings", type=int, default=2)
    ap.add_argument("--per-class", type=int, default=100, help="Training images per class.")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--allow-spend", action="store_true")
    ap.add_argument("--max-cost-usd", type=float, required=True)
    ap.add_argument("--out", type=Path, default=None,
                    help="Output folder (default data/shape-checks/<UTC stamp>).")
    return ap.parse_args(argv)


def calls(shape: str, router: Any, question: Question, images: dict[str, Any]) -> list[tuple]:
    if shape == "one":
        return [(router, image, [question]) for image in images.values()]
    groups = [[i] for i in images] if shape == "one_short" else judge_pass.requests_of(images)
    return [(router, ImageGroup(tuple(images[i] for i in group)), [question]) for group in groups]


def report(stores: dict[tuple[str, int], AnswerStore], images: dict[str, Any], truth: dict[str, str],
           questions: list[Question], models: list[str], shapes: list[str]) -> list[dict[str, Any]]:
    rows = []
    for question, model, shape in itertools.product(questions, models, shapes):
        readings = [{i: row.answer for i, image in images.items()
                     if (row := store.get(image.key, question.question_id, model)) and not row.error}
                    for (name, _), store in stores.items() if name == shape]
        yes = {}
        for label in sorted(set(truth.values())):
            given = [answers[i] == "yes" for answers in readings for i in answers if truth[i] == label]
            yes[label] = round(sum(given) / len(given), 4) if given else None
        same = [a[i] == b[i] for a, b in itertools.combinations(readings, 2) for i in a if i in b]
        rows.append({"question": question.text, "model": model, "shape": shape,
                     "answers": [len(answers) for answers in readings], "yes_rate": yes,
                     "same_answer_on_reread": round(sum(same) / len(same), 4) if same else None})
    return rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    shapes, models = args.shapes.split(","), args.models.split(",")
    if set(shapes) - set(SHAPES) or args.readings < 1:
        print(f"{TAG} shapes are {', '.join(SHAPES)}, with at least one reading", file=sys.stderr)
        return 2
    records = load_records(args.manifest)
    plan = load_split_plan(args.split_plan, records)
    known = exp.load_truth_labels(args.manifest, task=task_for_area(args.area),
                                  restrict_ids=plan["fit_ids"])
    by_class: dict[str, list[str]] = {}
    for i, label in known.items():
        by_class.setdefault(label, []).append(i)
    ids = [i for label in sorted(by_class) for i in pick_images(by_class[label], args.per_class, 7)]
    truth, by_id = {i: known[i] for i in ids}, {r.sample_id: r for r in records}
    images = {i: ImageRef(image_id=i, path=ROOT / by_id[i].repo_rel_path, sha256=by_id[i].sha256,
                          max_image_size=get_ontology(args.area).max_image_size) for i in ids}
    questions = [Question(question_id(text), text) for text in args.question]
    live = args.allow_spend
    routers = [build_router(m) if live else FakeRouter(m) for m in models]
    out = args.out or (ROOT / "data" / "shape-checks"
                       / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=True)
    stores = {(shape, n): AnswerStore(out / f"answers.{shape}.r{n}.jsonl")
              for shape in shapes for n in range(1, args.readings + 1)}
    # The cheapest shape first, so that a cap costs the least information.
    jobs, places = [], []
    for (shape, n), router, question in itertools.product(reversed(list(stores)), routers, questions):
        new = calls(shape, router, question, images)
        jobs += new
        places += [(shape, n)] * len(new)
    guard, stamps = ProviderGuard(log=lambda text: print(f"{TAG} {text}", flush=True)), {}
    spent, by_shape, stopped = 0.0, dict.fromkeys(shapes, 0.0), None

    def before() -> None:
        if spent >= args.max_cost_usd:
            raise RuntimeError(f"stopped at ${spent:.4f}, the cap")
        guard.check()

    try:
        for index, call in ask_stream(jobs, concurrency=args.concurrency, before_submit=before,
                                      on_submit=lambda i: stamps.__setitem__(i, guard.stamp())):
            guard.note(call, stamps[index])
            for part in call.members or [call]:
                stores[places[index]].put_call(part, phase="shape_check")
            spent += call.cost_usd or 0.0
            by_shape[places[index][0]] += call.cost_usd or 0.0
    except RuntimeError as exc:
        stopped = str(exc)
    rows = report(stores, images, truth, questions, models, shapes)
    record = {"schema": "rush.question_shape_check.v1", "live": live, "area": args.area,
              "split_plan": args.split_plan.name, "image_ids": ids, "stopped": stopped,
              "calls": len(jobs), "cost_usd": round(spent, 6),
              "cost_by_shape_usd": {s: round(c, 6) for s, c in by_shape.items()}, "rows": rows}
    (out / "question_shape_check.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for row in rows:
        print(f"{TAG} {row['shape']:9} yes {row['yes_rate']}, same on re-read "
              f"{row['same_answer_on_reread']}: {row['question']}")
    print(f"{TAG} ${spent:.4f} {record['cost_by_shape_usd']}{f' ({stopped})' if stopped else ''}; "
          f"record: {out / 'question_shape_check.json'}")
    if not live:
        print(f"{TAG} NOTE: these answers are made up. They measure nothing.")
    if not any(sum(row["answers"]) for row in rows):
        print(f"{TAG} no request was answered", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
