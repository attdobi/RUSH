#!/usr/bin/env python3
"""How often does chance fool our checks, and how often do they see a real gain?

Judges change some answers when they are asked again. This makes up answers with
the noise that Luna had in the baseline of 22 December 2026 and puts them
through the real checks: the screen on training images, the gate and the final
verdict. The two tables in ``docs/graph-vs-tree-rule.md`` come from here, and so
do the numbers there on what a kept rule did to the next one before the graph
read its validation images again. It reads no image, calls no model and needs a
few minutes::

    python -m scripts.simulate_reading_noise

A made-up rule repairs a share of the AI images the reader misses and may break
a share of the real photos. A *firm* rule repairs some images for good and does
nothing for the others. A *thin* rule makes every missed image a little more
likely to be right, and none of them certain. Nobody knows yet which kind a
written rule is. A graph reads its rules on every image, so all answers can
move by chance as well.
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
from pipeline.experiment.verdict import flip_p  # noqa: E402

# How often Luna is right about one image: a beta distribution per class. Together they
# give the baseline's accuracy (79.5% on AI images, 95.8% on real photos) and the share of
# answers that changed when it was asked again (12.2% and 2.4%).
AI, REAL = (.475, .1226), (.407, .018)
# Answers of one request of ten lean the same way. With this share of common luck, the net
# change per request varies 1.3 times as much as without it, as it did in the baseline.
SHARED = .3
STEPS, BATCH, DRAFTS, VALIDATION, FINAL = 5, 80, 3, 1000, 1000
# Three ways to count changed images, with the gate's limit for chance. The hidden-rule
# study takes the majority of three readings and the growth studies the sum of right
# answers. Counting only what repeats in all three was built and dropped before any run.
MAJORITY, REPEATED, SUM = "majority", "repeated", "sum"
ALPHA = {MAJORITY: .1, REPEATED: .1, SUM: .05}
EFFECTS = ((0, 0), (.05, 0), (.1, 0), (.15, 0), (.2, 0), (.3, 0), (.1, .01), (.2, .01), (.3, .02))
RULES = tuple((*effect, False) for effect in EFFECTS) + tuple(
    (*effect, True) for effect in EFFECTS if effect[0] and effect[0] != .15) + ((.3, .06, True),)
NOTHING, FIRM, THIN = (0, 0, False), (.1, 0, False), (.1, 0, True)
# The normal distribution, read from a fine table.
_X = np.linspace(-8, 8, 16001)
_NORMAL = np.array([.5 * math.erfc(-x / math.sqrt(2)) for x in _X])


class World:
    """``n`` images, half of them AI, in fixed requests of ten. ``read`` gives which answers are right."""

    def __init__(self, rng: np.random.Generator, n: int) -> None:
        self.rng, self.n, self.ai = rng, n, np.arange(n) % 2 == 0
        self.start = np.where(self.ai, rng.beta(*AI, n), rng.beta(*REAL, n))
        self.request = rng.permutation(n) // 10

    def edited(self, repair: float, harm: float, thin: bool = False) -> np.ndarray:
        """How often each image is right under a rule. What a firm one moves is always right or wrong."""
        if thin:
            return np.where(self.ai, self.start + repair * (1 - self.start), self.start * (1 - harm))
        moved = self.rng.random(self.n)
        return np.where(self.ai & (moved < repair), 1., np.where(~self.ai & (moved < harm), 0., self.start))

    def read(self, p: np.ndarray) -> np.ndarray:
        shared, own = self.rng.standard_normal(self.n)[self.request], self.rng.standard_normal(self.n)
        return np.interp(math.sqrt(SHARED) * shared + math.sqrt(1 - SHARED) * own, _X, _NORMAL) < p


def _changes(world: World, before: np.ndarray, p: np.ndarray, *, readings: int, count: str,
             n: int | None = None) -> dict:
    """Read the edited policy and compare it with ``before``, the saved reading of the current one.

    Images whose answer changed are then asked until each side has ``readings``
    readings, and counted by one of the three ways above. The rates are changes
    from a point of no matter. ``first`` has those of the first reading alone,
    and ``answers`` is that reading.
    """
    old = np.stack([before] + [world.read(world.start) for _ in range(readings - 1)]).sum(0)
    first = world.read(p)
    new = np.stack([first] + [world.read(p) for _ in range(readings - 1)]).sum(0)
    asked = (first != before) & (np.arange(world.n) < (n or world.n))
    summed = count == SUM
    moved = np.where(asked, {
        MAJORITY: (2 * new > readings).astype(int) - (2 * old > readings),
        REPEATED: (new - old) // readings * (new >= old) - (old - new) // readings * (new < old),
        SUM: new - old}[count], 0)
    good, bad = int((moved > 0).sum()), int((moved < 0).sum())
    flips = {"good": good, "bad": bad, "sign_p": exp.sign_test_p(good, bad)}
    if summed:
        sums = np.bincount(world.request, weights=moved).astype(int).tolist()
        flips.update(gain=sum(sums), readings=readings, sign_p=flip_p(sums) / 2 if sum(sums) > 0 else 1)
    n_ai, n_real = world.ai[:n].sum(), (~world.ai[:n]).sum()

    def rates(change: np.ndarray, share: int = 1) -> dict:
        return {"recall_before": .5, "recall_after": .5 + change[world.ai].sum() / share / n_ai,
                "fpr_before": .5, "fpr_after": .5 - change[~world.ai].sum() / share / n_real,
                "recall_unit": 1 / n_ai, "fpr_unit": 1 / n_real}

    return {**rates(moved, readings if summed else 1), "flips": flips, "answers": first,
            "first": rates(np.where(asked, first.astype(int) - before, 0))}


def _passes(gate: dict, count: str) -> bool:
    return exp.recall_fpr_rule(gate, first=gate["first"] if count == SUM else None,
                               flip_alpha=ALPHA[count])["pass"]


def _first_kept(rule: tuple, count: str, rng: np.random.Generator) -> tuple[World, np.ndarray] | None:
    """Try drafts of one kind until the gate keeps one: the validation images under it, and the reading it passed on."""
    training, validation = World(rng, STEPS * BATCH), World(rng, VALIDATION)
    seen, start = training.read(training.start), validation.read(validation.start)
    for step in range(1, STEPS + 1):
        for _ in range(DRAFTS):
            check = _changes(training, seen, training.edited(*rule), count=count, n=step * BATCH,
                             readings=1 if count == MAJORITY else 3)
            if exp.screen_draft_rule(check)["pass"]:
                edited = validation.edited(*rule)
                gate = _changes(validation, start, edited, readings=3, count=count)
                if _passes(gate, count):
                    validation.start = edited
                    return validation, gate["answers"]
                break
    return None


def grow(rule: tuple, count: str, seed: int) -> bool:
    """One run whose drafts are all rules of the same kind. Did it keep one?

    With the majority, the check on training images uses one reading.
    """
    return _first_kept(rule, count, np.random.default_rng(seed)) is not None


def next_rule(kept: tuple, rule: tuple, seed: int) -> list[tuple[float, bool]] | None:
    """The gate's look at another rule after it kept one: the right answers it seems to gain, and whether it passes.

    First next to the reading that the kept rule passed on, as in the graph's loop until 25 December 2026. That one was
    picked, partly because it came out high. Then next to a new reading of the same policy, as the loop does it now.
    ``None`` if the run kept nothing.
    """
    found = _first_kept(kept, SUM, np.random.default_rng(seed))
    if found is None:
        return None
    world, picked = found
    edited = world.edited(*rule)
    gates = [_changes(world, before, edited, readings=3, count=SUM) for before in (picked, world.read(world.start))]
    return [(gate["flips"]["gain"] / 3, _passes(gate, SUM)) for gate in gates]


def judge(rule: tuple, readings: int, seed: int) -> str:
    """The verdict on one learned policy, in a family with one that does nothing."""
    world = World(np.random.default_rng(seed), FINAL)
    names = [f"{'ai' if ai else 'real'}{i}" for i, ai in enumerate(world.ai)]
    truth = {name: name.rstrip("0123456789") for name in names}
    wrong = {"ai": "real", "real": "ai"}
    requests = [[names[i] for i in np.flatnonzero(world.request == g)] for g in range(FINAL // 10)]

    def read(p: np.ndarray) -> list[dict[str, str]]:
        return [{name: truth[name] if ok else wrong[truth[name]] for name, ok in zip(names, world.read(p))}
                for _ in range(readings)]

    simple, learned, idle = (read(p) for p in (world.start, world.edited(*rule), world.start))
    rows = {name: verdict.compare(truth, a, b, positive="ai", requests=requests)
            for name, a, b in (("learned", simple, learned), ("idle", simple, idle), ("pair", idle, learned))}
    return verdict.decide(rows)["learned"]["verdict"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--runs", type=int, default=400, help="Made-up runs per number (default 400).")
    args = ap.parse_args(argv)
    seeds = range(args.runs)
    with get_context("spawn").Pool() as pool:
        print("Repaired, broken | kept a rule: majority, all three alike, sum | better, and better, not "
              "proven: one reading, five readings")
        for rule in RULES:
            kept = [np.mean(pool.map(partial(grow, rule, count), seeds)) for count in ALPHA]
            found = [Counter(pool.map(partial(judge, rule, n), seeds)) for n in (1, 5)]
            print(f"{'thin' if rule[2] else 'firm'} {rule[0]:4.0%}, {rule[1]:3.0%} |",
                  ", ".join(f"{share:4.0%}" for share in kept), "|",
                  ", ".join(f"{one[v] / args.runs:4.0%} and {one[w] / args.runs:4.0%}"
                            for one in found for v, w in ((verdict.BETTER, verdict.MAYBE_BETTER),)), flush=True)
        print(f"Kept rule, next rule | right answers of {VALIDATION} it seems to gain, and how often it passes: "
              "next to the reading that the kept rule passed on, next to a new one")
        for kept in (FIRM, THIN):
            for rule in (NOTHING, FIRM, THIN):
                rows = np.array([row for row in pool.map(partial(next_rule, kept, rule), seeds) if row], float)
                print(", ".join("nothing" if one is NOTHING else f"{'thin' if one[2] else 'firm'} {one[0]:.0%}"
                                for one in (kept, rule)), "|",
                      ", ".join(f"{gain:+.1f} and {share:.0%}" for gain, share in rows.mean(0)) if len(rows) else "-",
                      flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
