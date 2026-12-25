#!/usr/bin/env python3
"""Learn and score a second look from readings already paid for (no model call).

A cheap reader labels every image. A trust tree, learned from that reader's
right and wrong answers on training images, says where its answer stands and
where a stronger reader looks again (:mod:`pipeline.tree.second_look`).

    # 0. which training images the stronger readers have to read first
    python scripts/second_look.py doubt --plan <plan.json> --role fit \\
        --first <run>:<model> --second <run>:<model> --out <folder>

    # 1. learn on training images: who looks again, and where
    python scripts/second_look.py learn --area MNIST_Digits \\
        --manifest <manifest.jsonl> --plan <plan.json> --role fit \\
        --first data/runs/<run>:openai/gpt-6-luna-low \\
        --second data/runs/<run>:anthropic/claude-haiku-5-5-low \\
        --looker sol=data/runs/<run>:openai/gpt-6.2-sol-medium \\
        --looker "two=data/runs/<run_a>:<model_a>+data/runs/<run_b>:<model_b>" \\
        --out <folder>

    # 2. which validation images need the second look (for --sample-ids)
    python scripts/second_look.py pick --policy <folder>/policy.json \\
        --plan <plan.json> --role gate --first <run>:<model> --second <run>:<model>

    # 3. after the looker has read them: the policy against the first reader alone
    python scripts/second_look.py score --area MNIST_Digits --policy <folder>/policy.json \\
        --manifest <manifest.jsonl> --plan <plan.json> --role gate \\
        --first <run>:<model> --second <run>:<model> --looker <run>:<model>

A reading is a run folder or a ``label_votes.jsonl``, with ``:<model id>`` when
the file holds several readers. ``+`` between readings makes a panel that
answers with its majority. ``&`` between readings makes one reader that answers
only where all of them give the same answer: as ``--second`` it lets the policy
trust the first reader only when every other cheap reading agrees with it.
``|`` between runs joins several runs of one reader, for a reading that was cut
off and finished later: an image takes the first run that answered it.
``--sample N`` learns on N of the plan's images, drawn by ``--sample-seed``,
when the stronger readers can read only a part of a large training set.
``doubt --table 0.5:0.95:0.05`` prints what each level of doubt would take.
``--leave-out <file>`` takes the images listed in a text file out of ``doubt``
and ``learn``, after the sample is drawn: a labelled example that the readers
are shown in their prompt has not been read by them.
Several ``--first`` (with as many ``--second``) are
several readings of the same images: ``score`` prints each and their sum. It
takes one ``--looker`` for all of them, or one for each ``--first`` when the
looker is a panel with that reading's own cheap readers in it. Name the cheaper
looker first: it wins a tie. ``--answer-questions`` lets the trust tree also
ask which answer the first reader gave. ``--role`` picks the plan's images:
``fit`` (training) or ``gate`` (validation). The benchmark images are refused
unless ``--allow-benchmark`` is given.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment import judge_pass  # noqa: E402
from pipeline.scoring._common import ABSTAIN, load_label_votes  # noqa: E402
from pipeline.scoring.tasks import GENAI_BINARY, MNIST_MULTICLASS  # noqa: E402
from pipeline.tree import second_look as sl  # noqa: E402

ROLES = {"fit": "fit_ids", "gate": "gate_ids", "benchmark": "validation_ids"}


def _one_reading(spec: str) -> dict[str, sl.Reading]:
    path, _, model = spec.rpartition(":")
    if "/" not in model or not path:
        path, model = spec, ""
    file = Path(path)
    file = file / "label_votes.jsonl" if file.is_dir() else file
    found = sl.readings_from_votes(load_label_votes(file), model or None)
    if not found:
        raise SystemExit(f"no answers of {model or 'any reader'} in {file.name}")
    return found


def _runs(spec: str) -> dict[str, sl.Reading]:
    """One reader's answers from one run, or from several joined by ``|``: an
    image takes the first run that answered it, and a request that failed in
    one run (``abstain``) is no answer."""
    joined: dict[str, sl.Reading] = {}
    for one in spec.split("|"):
        for image_id, found in _one_reading(one).items():
            if image_id not in joined or joined[image_id].label == ABSTAIN:
                joined[image_id] = found
    return joined


def reading(spec: str) -> dict[str, sl.Reading]:
    """One reader's answers. ``+`` joins several into their majority, and ``&``
    into one reader that answers only where all of them agree."""
    parts = []
    for part in spec.split("+"):
        same = [_runs(one) for one in part.split("&")]
        parts.append(same[0] if len(same) == 1 else sl.agreed(*same))
    return parts[0] if len(parts) == 1 else sl.panel(*parts)


def _ids(args: argparse.Namespace) -> list[str]:
    if args.role == "benchmark" and not args.allow_benchmark:
        raise SystemExit("refusing to read benchmark images without --allow-benchmark")
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    ids = [str(i) for i in plan[ROLES[args.role]]]
    take = getattr(args, "sample", 0)
    if take:
        if take > len(ids):
            raise SystemExit(f"the plan has only {len(ids)} images for a sample of {take}")
        ids = sorted(random.Random(f"{args.sample_seed}:sample").sample(sorted(ids), take))
    closed = _listed(getattr(args, "leave_out", None) or [])
    if closed:
        kept = [i for i in ids if i not in closed]
        print(f"{len(ids) - len(kept)} of the {len(closed)} listed images left out",
              file=sys.stderr)
        args.left_out, ids = len(ids) - len(kept), kept
    return ids


def _listed(paths: list[str]) -> set[str]:
    """The image ids in text files: separated by spaces, commas or new lines."""
    ids: set[str] = set()
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.lstrip().startswith("#"):
                ids.update(line.replace(",", " ").split())
    return ids


def _task(args: argparse.Namespace):
    return MNIST_MULTICLASS if args.area == "MNIST_Digits" else GENAI_BINARY


def _truth(args: argparse.Namespace, ids: list[str]) -> dict[str, str]:
    return exp.load_truth_labels(Path(args.manifest), task=_task(args), restrict_ids=ids)


def _levels(text: str) -> list[float]:
    """``0.5:0.86:0.01`` (from, to, step) or ``0.6,0.7,0.8``."""
    if ":" in text:
        low, high, step = (float(part) for part in text.split(":"))
        count = int(round((high - low) / step))
        return [round(low + k * step, 4) for k in range(count + 1)]
    return [float(part) for part in text.split(",") if part]


def _share(right: int, n: int) -> str:
    return f"{right} of {n} ({100 * right / n:.2f}%)" if n else "0 of 0"


def doubt(args: argparse.Namespace) -> dict[str, Any]:
    ids = _ids(args)
    first = reading(args.first[0])
    first = {i: first[i] for i in ids if i in first}
    second = reading(args.second[0]) if args.second else None
    if args.table:
        return _doubt_table(args, ids, first, second)
    chosen = sl.doubtful(first, second, level=args.level, controls=args.controls,
                         seed=args.seed)
    report = {"schema": "rush-second-look-doubt/1", "role": args.role, "images": len(ids),
              "left_out": getattr(args, "left_out", 0), "read_by_first": len(first), **chosen}
    line = (f"{len(chosen['doubtful'])} of {len(first)} images are doubtful (score "
            f"{args.level:.2f} or lower, or the second reader differs), "
            f"{len(chosen['controls'])} controls drawn from the rest")
    if args.manifest:
        truth = _truth(args, ids)
        wrong = {i for i in first if first[i].label != str(truth[i])}
        report["first_wrong"] = len(wrong)
        report["first_wrong_among_doubtful"] = len(wrong & set(chosen["doubtful"]))
        line += (f"; they hold {report['first_wrong_among_doubtful']} of the first reader's "
                 f"{len(wrong)} mistakes")
    print(line)
    if not args.out:
        raise SystemExit("doubt needs --out for its list of images")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "doubt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _doubt_table(args: argparse.Namespace, ids: list[str], first: dict[str, sl.Reading],
                 second: dict[str, sl.Reading] | None) -> dict[str, Any]:
    """How many images each level of doubt takes, and how many mistakes it holds.

    It needs the true labels, so it is for training images, and it writes nothing.
    """
    if not args.manifest:
        raise SystemExit("--table needs --manifest: it counts the first reader's mistakes")
    truth = _truth(args, ids)
    wrong = {i for i in first if first[i].label != str(truth[i])}
    print(f"{len(first)} images, the first reader is wrong on {len(wrong)}")
    rows = []
    for level in _levels(args.table):
        chosen = set(sl.doubtful(first, second, level=level, controls=0)["doubtful"])
        rows.append({"level": level, "doubtful": len(chosen), "mistakes": len(wrong & chosen)})
        print(f"score {level:.2f} or lower, or another answer: {len(chosen)} doubtful "
              f"({100 * len(chosen) / len(first):.1f}%), {len(wrong & chosen)} of the mistakes")
    return {"images": len(first), "first_wrong": len(wrong), "levels": rows}


def learn(args: argparse.Namespace) -> dict[str, Any]:
    ids = _ids(args)
    truth = _truth(args, ids)
    first, second = reading(args.first[0]), reading(args.second[0]) if args.second else None
    first = {i: first[i] for i in ids if i in first}
    lookers = {}
    for spec in args.looker:
        name, _, source = spec.partition("=")
        lookers[name] = reading(source)
    options = dict(levels=_levels(args.levels), second_levels=_levels(args.second_levels),
                   answer_labels=_task(args).classes if args.answer_questions else (),
                   min_leaf=args.min_leaf, max_depth=args.max_depth,
                   min_coverage=args.min_coverage, min_gain=args.min_gain, within=args.within)
    policy = sl.learn(truth, first, second, lookers, area=args.area, **options)
    requests = judge_pass.requests_of(ids)
    checked = sl.cross_validate(truth, first, second, lookers, requests=requests,
                                folds=args.folds, seed=args.seed, **options)
    report = {"schema": "rush-second-look-learned/1", "area": args.area, "role": args.role,
              "images": len(ids), "left_out": getattr(args, "left_out", 0),
              "read_by_first": len(first),
              "lookers": {name: len([i for i in ids if i in answers])
                          for name, answers in lookers.items()},
              "training": policy.training, "leaves": policy.leaves, "cross_validation": checked}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "policy.json").write_text(json.dumps(policy.to_dict(), indent=2) + "\n",
                                     encoding="utf-8")
    (out / "learned.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    t = policy.training
    print(f"first reader alone: {_share(t['first_right'], t['n'])}")
    print(f"with a second look by {policy.looker}: {_share(t['right'], t['n'])}, "
          f"{t['looked']} images looked at again")
    print(f"on images left out while learning: {_share(checked['right'], checked['n'])}, "
          f"{checked['looked']} looked at again, lookers {checked['lookers']}")
    positive = _task(args).positive_class
    if positive is not None and policy.looker:
        _print_rates(sl.score(policy, truth, first, second, lookers[policy.looker],
                              positive=positive))
    print(policy.tree.render_markdown().split("## Leaves")[0].split("## Decision procedure")[1])
    for row in policy.leaves:
        print(row)
    return report


def _print_rates(result: dict[str, Any]) -> None:
    was, now = result["first_rates"], result["rates"]
    print(f"  recall {was['recall']} to {now['recall']}, "
          f"false positive rate {was['fpr']} to {now['fpr']}")


def pick(args: argparse.Namespace) -> list[str]:
    policy = sl.Policy.from_dict(json.loads(Path(args.policy).read_text(encoding="utf-8")))
    ids = _ids(args)
    wanted: set[str] = set()
    seconds = args.second or [None] * len(args.first)
    for spec, other in zip(args.first, seconds, strict=True):
        first = reading(spec)
        decided = sl.decide(policy, {i: first[i] for i in ids if i in first},
                            reading(other) if other else None, None)
        wanted |= {i for i, row in decided.items() if row["source"] != sl.TRUST}
    chosen = sorted(wanted)
    print(f"{len(chosen)} of {len(ids)} images need the second look", file=sys.stderr)
    print(",".join(chosen))
    return chosen


def score(args: argparse.Namespace) -> dict[str, Any]:
    policy = sl.Policy.from_dict(json.loads(Path(args.policy).read_text(encoding="utf-8")))
    ids = _ids(args)
    truth = _truth(args, ids)
    requests = judge_pass.requests_of(ids)
    seconds = args.second or [None] * len(args.first)
    lookers = args.looker or [None]
    lookers = lookers * len(args.first) if len(lookers) == 1 else lookers
    stored = []
    for spec, other, looker in zip(args.first, seconds, lookers, strict=True):
        first = reading(spec)
        stored.append(({i: first[i] for i in ids if i in first},
                       reading(other) if other else None, reading(looker) if looker else None))
    readings = [sl.score(policy, truth, *one, requests=requests,
                         positive=_task(args).positive_class) for one in stored]
    summed = sl.score_summed(policy, truth, stored, requests=requests)
    report = {"schema": "rush-second-look-score/1", "area": args.area, "role": args.role,
              "looker": policy.looker, "readings": readings, "summed": summed}
    for n, result in enumerate(readings, 1):
        print(f"reading {n}: first reader alone {_share(result['first_right'], result['n'])}, "
              f"with the second look {_share(result['right'], result['n'])}; "
              f"{result['looked']} looked at again ({result['not_read']} not read), "
              f"{result['better']} better, {result['worse']} worse, p {result['p']}")
        if "rates" in result:
            _print_rates(result)
    if len(readings) > 1:
        print(f"all {summed['readings']} readings summed: first reader alone "
              f"{_share(summed['first_right'], summed['n'])}, with the second look "
              f"{_share(summed['right'], summed['n'])}; {summed['better']} images better, "
              f"{summed['worse']} worse, p {summed['p']}")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"score-{args.role}.json").write_text(json.dumps(report, indent=2) + "\n",
                                                     encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, run in (("doubt", doubt), ("learn", learn), ("pick", pick), ("score", score)):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--plan", required=True)
        p.add_argument("--role", choices=sorted(ROLES),
                       default="fit" if name in ("doubt", "learn") else "gate")
        p.add_argument("--allow-benchmark", action="store_true")
        p.add_argument("--first", action="append", required=True)
        p.add_argument("--second", action="append", default=[])
        if name != "pick":
            p.add_argument("--area", default="MNIST_Digits")
            p.add_argument("--manifest", required=name != "doubt")
            p.add_argument("--out", required=name == "learn")
        if name in ("learn", "score"):
            p.add_argument("--looker", action="append", default=[])
        if name in ("pick", "score"):
            p.add_argument("--policy", required=True)
        if name in ("doubt", "learn"):
            p.add_argument("--sample", type=int, default=0,
                           help="work on this many of the plan's images, drawn by --sample-seed")
            p.add_argument("--sample-seed", default="0")
            p.add_argument("--leave-out", action="append", default=[],
                           help="a text file of image ids to take out, after the sample is "
                                "drawn: the labelled examples shown in the readers' prompt")
        if name == "doubt":
            p.add_argument("--level", type=float, default=0.86)
            p.add_argument("--controls", type=int, default=100)
            p.add_argument("--seed", default="0")
            p.add_argument("--table", default="",
                           help="print what each of these levels would take (0.5:0.95:0.05) "
                                "and stop: needs --manifest, writes nothing")
        if name == "learn":
            p.add_argument("--levels", default="0.5:0.95:0.05")
            p.add_argument("--second-levels", default="")
            p.add_argument("--answer-questions", action="store_true")
            p.add_argument("--min-leaf", type=int, default=20)
            p.add_argument("--max-depth", type=int, default=3)
            p.add_argument("--min-coverage", type=float, default=0.98)
            p.add_argument("--min-gain", type=int, default=1)
            p.add_argument("--within", type=int, default=0,
                           help="a looker named earlier wins if it is at most this many "
                                "training images behind the best: name the cheaper ones first")
            p.add_argument("--folds", type=int, default=5)
            p.add_argument("--seed", default="0")
    args = parser.parse_args(argv)
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
