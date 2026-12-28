#!/usr/bin/env python3
"""What a second look at the images in doubt changes, for every step of a study with ``look_again``.

    python -m scripts.compare_looks STUDY_ID --plans DIR [--data DIR] [--json]

It reads the stored answers and asks no model. ``pipeline/experiment/look_results.py`` says what it counts. The study's
record has the same numbers under ``looks``, without the single pairs of labels.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path

from pipeline.experiment import look_results
from pipeline.io_paths import REPO_ROOT


def compare(study: Mapping, data: Path, plans: Path) -> dict[str, dict]:
    """The first answers, each way with the two labels in doubt, and each pair of ways."""
    return look_results.compare(look_results.read(study, data, plans))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study")
    parser.add_argument("--plans", type=Path, required=True, help="The folder with the plans of the study")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data", help="The folder with studies/ and runs/")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    study = json.loads((args.data / "studies" / args.study / "study.json").read_text(encoding="utf-8"))
    found = compare(study, args.data, args.plans)
    if args.json:
        print(json.dumps(found, indent=1))
        return 0

    def line(name: str, row: Mapping) -> str:
        return (f"{name}: {row['images']} images, wrong {row['wrong_before']} before and {row['wrong_after']} after, "
                f"{row['repaired']} repaired, {row['spoiled']} spoiled, p {row['p']:.3f}")

    first = found["first"]
    print(f"{first['images']} images, {first['wrong']} of them wrong at the first answer. "
          f"In doubt are {first['in_doubt']}, with {first['wrong_in_doubt']} of the mistakes. "
          f"For {first['in_reach']} of these the right label is one of the two.")
    for way, one in found["ways"].items():
        print(f"\n{line(way, one)}. Right of all: {one['right_of_all']}. Mistakes left in reach of words: "
              f"{one['in_reach']}, {one['in_reach'] / one['images']:.1%} of the images in doubt")
        for pair, row in sorted(one["pairs"].items(), key=lambda item: -item[1]["images"]):
            if row["images"] >= 10:     # --json has all of them.
                print(f"  {line(pair, row)}")
    print()
    for name, row in found["against"].items():
        print(line(name, row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
