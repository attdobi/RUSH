#!/usr/bin/env python3
"""What a second look at an image changes, for every step of a study with ``look_again``.

    python -m scripts.compare_looks STUDY_ID --plans DIR [--data DIR] [--hard FILE --hard-share 0.07]

It reads the stored answers and asks no model. All steps look again at the same images and start from the same
first answers, so a difference between two of them comes from the pictures. An image without an answer is wrong.

If the plan drew more hard images than there are, ``--hard`` names the file with their ids, and ``--hard-share``
says how many of all images are hard ones. Then the last figure is what a second look changes in 1,000 images
drawn by chance. An image in a branch without pictures keeps its first answer there.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import itertools
import json
from pathlib import Path

from pipeline import experiment as exp
from pipeline.experiment import look_again
from pipeline.experiment.split_plan import load_split_plan
from pipeline.io_paths import REPO_ROOT
from pipeline.scoring.tasks import task_for_area


def changes(before: Mapping[str, str], after: Mapping[str, str], truth: Mapping[str, str], images: Iterable[str]
            ) -> dict[str, float]:
    """How many of these images were wrong and are right now, and the other way around."""
    images = list(images)
    was, now = ([said.get(i) == truth[i] for i in images] for said in (before, after))
    repaired, spoiled = sum(n > w for w, n in zip(was, now)), sum(w > n for w, n in zip(was, now))
    return {"images": len(images), "wrong_before": was.count(False), "wrong_after": now.count(False),
            "repaired": repaired, "spoiled": spoiled,
            "p": round(min(1.0, 2 * exp.sign_test_p(max(repaired, spoiled), min(repaired, spoiled))), 4)}


def compare(study: Mapping, data: Path, plans: Path, *, hard: frozenset[str] = frozenset(), hard_share: float | None = None
            ) -> dict[str, dict]:
    """By way of picking the pictures: all images, the hard and the other ones, each branch, and each pair of ways."""
    found, second = {}, {}
    for step in study["steps"]:
        if not (look := step.get("look_again")):
            continue
        labels = task_for_area(step["area"]).classes
        plan = load_split_plan(plans / step["plan"])
        truth = exp.load_truth_labels(plans / plan["manifest"], task=task_for_area(step["area"]))
        first, again = (look_again.answers([data / "runs" / run for run in runs], labels)
                        for runs in (look["first_answers"], [run["id"] for run in step["records"]]))
        shown = data / "studies" / study["study_id"] / look["pictures"]
        images = [json.loads(line)["image_id"] for line in shown.read_text(encoding="utf-8").splitlines()]
        second[look["way"]] = again, images, truth
        parts = {"hard": [i for i in images if i in hard], "other": [i for i in images if i not in hard]}
        one = {"all": changes(first, again, truth, images), **{
            name: changes(first, again, truth, some) for name, some in parts.items() if hard}}
        one["branches"] = {branch: changes(first, again, truth, [i for i in images if first[i] == branch])
                           for branch in sorted({first[i] for i in images})}
        if hard and hard_share is not None:
            drawn = {"hard": sum(i in hard for i in plan["gate_ids"]), "other": sum(i not in hard for i in plan["gate_ids"])}
            one["fewer_mistakes_per_1000"] = round(sum(
                1000 * share * (one[name]["repaired"] - one[name]["spoiled"]) / drawn[name]
                for name, share in (("hard", hard_share), ("other", 1 - hard_share)) if drawn[name]), 2)
        found[look["way"]] = one
    for a, b in itertools.combinations(second, 2):
        (mine, images, truth), (other, *_) = second[a], second[b]
        found[f"{b} in place of {a}"] = {"all": changes(mine, other, truth, images)}
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study")
    parser.add_argument("--plans", type=Path, required=True, help="The folder with the plans of the study")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data", help="The folder with studies/ and runs/")
    parser.add_argument("--hard", type=Path, metavar="FILE", help="A JSON list with the ids of the hard images")
    parser.add_argument("--hard-share", type=float, help="Their share among all images")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    study = json.loads((args.data / "studies" / args.study / "study.json").read_text(encoding="utf-8"))
    hard = frozenset(json.loads(args.hard.read_text(encoding="utf-8"))) if args.hard else frozenset()
    found = compare(study, args.data, args.plans, hard=hard, hard_share=args.hard_share)
    if args.json:
        print(json.dumps(found, indent=1))
        return 0
    for way, one in found.items():
        print(f"\n{way}" + (f": {one['fewer_mistakes_per_1000']:+.1f} right in 1,000 images"
                            if "fewer_mistakes_per_1000" in one else ""))
        for name, row in [(n, one[n]) for n in ("all", "hard", "other") if n in one] + [
                (f"branch {b}", r) for b, r in one.get("branches", {}).items()]:
            print(f"  {name}: {row['images']} images, wrong {row['wrong_before']} before and {row['wrong_after']} after, "
                  f"{row['repaired']} repaired, {row['spoiled']} spoiled, p {row['p']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
