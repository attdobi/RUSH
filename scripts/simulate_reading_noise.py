#!/usr/bin/env python3
"""How often does chance fool our checks, and how often do they see a real gain?

Judges change some answers when they are asked again. This makes up answers with
the noise that Luna had in the baseline of 22 December 2026 and puts them
through the real checks: the screen on training images, the gate and the final
verdict. The two tables in ``docs/graph-vs-tree-rule.md`` come from here. It
reads no image, calls no model and needs about two minutes::

    python -m scripts.simulate_reading_noise

A made-up rule repairs a share of the AI images the reader misses and may break
a share of the real photos. A graph reads its rules on every image, so all
answers can move by chance as well.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import math
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import experiment as exp  # noqa: E402
from pipeline.experiment import verdict  # noqa: E402

# How often Luna is right about one image: a beta distribution per class. Together they
# give the baseline's accuracy (79.5% on AI images, 95.8% on real photos) and the share of
# answers that changed when it was asked again (12.2% and 2.4%).
AI, REAL = (.475, .1226), (.407, .018)
# Answers of one request of ten lean the same way. With this share of common luck, the net
# change per request varies 1.3 times as much as without it, as it did in the baseline.
SHARED = .3
STEPS, BATCH, DRAFTS, VALIDATION, FINAL = 5, 80, 3, 1000, 1000
EFFECTS = ((0, 0), (.05, 0), (.1, 0), (.15, 0), (.2, 0), (.3, 0), (.1, .01), (.2, .01), (.3, .02))
_normal = np.vectorize(lambda x: .5 * math.erfc(-x / math.sqrt(2)))


class World:
    """``n`` images, half of them AI, in fixed requests of ten. ``read`` gives which answers are right."""

    def __init__(self, rng: np.random.Generator, n: int) -> None:
        self.rng, self.n, self.ai = rng, n, np.arange(n) % 2 == 0
        self.start = np.where(self.ai, rng.beta(*AI, n), rng.beta(*REAL, n))
        self.request = rng.permutation(n) // 10

    def edited(self, repair: float, harm: float) -> np.ndarray:
        """A rule that always works: what it repairs stays right and what it breaks stays wrong."""
        moved = self.rng.random(self.n)
        return np.where(self.ai & (moved < repair), 1., np.where(~self.ai & (moved < harm), 0., self.start))

    def read(self, p: np.ndarray) -> np.ndarray:
        shared, own = self.rng.standard_normal(self.n)[self.request], self.rng.standard_normal(self.n)
        return _normal(math.sqrt(SHARED) * shared + math.sqrt(1 - SHARED) * own) < p


def _comparison(ai: np.ndarray, fixed: np.ndarray, broken: np.ndarray) -> dict:
    """What the checks read, as changes from a starting point of no matter."""
    n_ai, n_real, good, bad = ai.sum(), (~ai).sum(), int(fixed.sum()), int(broken.sum())
    return {"recall_before": .5, "recall_after": .5 + ((fixed & ai).sum() - (broken & ai).sum()) / n_ai,
            "fpr_before": .5, "fpr_after": .5 + ((broken & ~ai).sum() - (fixed & ~ai).sum()) / n_real,
            "recall_unit": 1 / n_ai, "fpr_unit": 1 / n_real,
            "flips": {"good": good, "bad": bad, "sign_p": exp.sign_test_p(good, bad)}}


def _changes(world: World, before: np.ndarray, p: np.ndarray, *, readings: int, repeated: bool,
             n: int | None = None) -> dict:
    """Read the edited policy and compare it with ``before``, the saved reading of the current one.

    Each side is then read until it has ``readings`` readings. A change counts by
    the majority of them, or only when it is in all of them.
    """
    old = np.stack([before] + [world.read(world.start) for _ in range(readings - 1)]).sum(0)
    first = world.read(p)
    new = np.stack([first] + [world.read(p) for _ in range(readings - 1)]).sum(0)
    if repeated:
        fixed, broken = (old == 0) & (new == readings), (old == readings) & (new == 0)
    else:
        asked = first != before
        fixed, broken = (asked & (2 * a < readings) & (2 * b > readings) for a, b in ((old, new), (new, old)))
    seen = np.arange(world.n) < (n or world.n)
    return _comparison(world.ai[seen], fixed[seen], broken[seen])


def grow(effect: tuple[float, float], repeated: bool, seed: int) -> bool:
    """One run whose drafts are all rules of the same kind. Did it keep one?

    Not ``repeated`` is the hidden-rule test: one reading in the training check
    and the majority of three at the gate.
    """
    rng = np.random.default_rng(seed)
    training, validation = World(rng, STEPS * BATCH), World(rng, VALIDATION)
    seen, start = training.read(training.start), validation.read(validation.start)
    for step in range(1, STEPS + 1):
        for _ in range(DRAFTS):
            check = _changes(training, seen, training.edited(*effect), readings=3 if repeated else 1,
                             repeated=repeated, n=step * BATCH)
            if exp.screen_draft_rule(check)["pass"]:
                gate = _changes(validation, start, validation.edited(*effect), readings=3, repeated=repeated)
                if exp.recall_fpr_rule(gate)["pass"]:
                    return True
                break
    return False


def judge(effect: tuple[float, float], readings: int, seed: int) -> str:
    """The verdict on one learned policy, in a family with one that does nothing."""
    world = World(np.random.default_rng(seed), FINAL)
    names = [f"{'ai' if ai else 'real'}{i}" for i, ai in enumerate(world.ai)]
    truth = {name: name.rstrip("0123456789") for name in names}
    wrong = {"ai": "real", "real": "ai"}
    requests = [[names[i] for i in np.flatnonzero(world.request == g)] for g in range(FINAL // 10)]

    def read(p: np.ndarray) -> list[dict[str, str]]:
        return [{name: truth[name] if ok else wrong[truth[name]] for name, ok in zip(names, world.read(p))}
                for _ in range(readings)]

    simple, learned, idle = (read(p) for p in (world.start, world.edited(*effect), world.start))
    rows = {name: verdict.compare(truth, a, b, positive="ai", requests=requests)
            for name, a, b in (("learned", simple, learned), ("idle", simple, idle), ("pair", idle, learned))}
    return verdict.decide(rows)["learned"]["verdict"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--runs", type=int, default=400, help="Made-up runs per number (default 400).")
    args = ap.parse_args(argv)
    seeds = range(args.runs)
    with get_context("spawn").Pool() as pool:
        print("Repaired, broken | kept a rule: majority, only what repeats | better, and better, not proven: "
              "one reading, five readings")
        for effect in EFFECTS:
            kept = [np.mean(pool.map(partial(grow, effect, repeated), seeds)) for repeated in (False, True)]
            found = [Counter(pool.map(partial(judge, effect, n), seeds)) for n in (1, 5)]
            print(f"{effect[0]:4.0%}, {effect[1]:3.0%} |", ", ".join(f"{share:4.0%}" for share in kept), "|",
                  ", ".join(f"{one[v] / args.runs:4.0%} and {one[w] / args.runs:4.0%}"
                            for one in found for v, w in ((verdict.BETTER, verdict.MAYBE_BETTER),)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
