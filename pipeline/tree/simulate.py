"""Offline stand-in routers for dry runs and tests. NOT a measurement.

A dry run with the default :class:`~pipeline.tree.answers.FakeRouter` answers
every question by a hash that is unrelated to the labels, so no split ever
clears the guards. That proves the plumbing and nothing else. To watch the
loop actually grow a tree without a paid call, :func:`simulated_strategy`
plants a synthetic signal:

* every question is assigned a fixed, seeded subset of the classes (about
  half of them) that "should" answer yes;
* a router answers correctly with probability ``accuracy`` and flips the
  answer otherwise, independently per (router, image, question);
* each answer comes with a synthetic P(yes): a flipped answer's confidence
  is drawn from [0.5, 0.75), a correct one's from [0.5, 1.0).

The gold labels are used ONLY to synthesize these answers. Anything a
simulated run reports (F1, accepted splits) describes the simulator, not a
model and not a policy. The run state is stamped ``dry_run`` and carries the
simulation settings so the two can never be confused.
"""
from __future__ import annotations

import hashlib
import random
from typing import Callable, Mapping, Sequence

from pipeline.tree.answers import ImageRef, Question
from pipeline.tree.model import NO, YES


def _unit(*parts: object) -> float:
    """Deterministic float in [0, 1) from the given parts."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(digest[:13], 16) / float(16**13)


def yes_classes(question_id: str, classes: Sequence[str], *, seed: int | str = 0) -> frozenset[str]:
    """The seeded class subset that answers yes to ``question_id``.

    Always a proper, non-empty subset: half the classes (rounded down, at
    least one), so every question separates something.
    """
    ordered = sorted(str(c) for c in classes)
    if len(ordered) < 2:
        return frozenset(ordered)
    size = max(1, len(ordered) // 2)
    return frozenset(random.Random(f"{seed}:sim:{question_id}").sample(ordered, size))


def simulated_strategy(
    truth: Mapping[str, str],
    classes: Sequence[str],
    *,
    accuracy: float = 0.9,
    seed: int | str = 0,
) -> Callable[[str, ImageRef, Question], float]:
    """A ``FakeRouter`` strategy with a planted, noisy signal (see module doc)."""
    if not 0.5 <= accuracy <= 1.0:
        raise ValueError("accuracy must be in [0.5, 1.0]")

    def _answer(model_id: str, image: ImageRef, question: Question) -> float:
        label = truth.get(image.image_id)
        says_yes = label in yes_classes(question.question_id, classes, seed=seed)
        flipped = _unit(seed, "noise", model_id, image.key, question.question_id) >= accuracy
        if flipped:
            says_yes = not says_yes
        # A synthetic P(yes): flipped answers tend to be less sure than
        # correct ones, so confidence carries some (simulated) signal.
        spread = _unit(seed, "confidence", model_id, image.key, question.question_id)
        confidence = 0.5 + (0.25 if flipped else 0.5) * spread
        confidence = min(confidence, 0.999)
        return confidence if says_yes else 1.0 - confidence

    return _answer


def weak_signal_strategy(
    truth: Mapping[str, str],
    positive_class: str,
    *,
    max_strength: float = 0.3,
    router_noise: float = 0.1,
    seed: int | str = 0,
) -> Callable[[str, ImageRef, Question], float]:
    """A harder planted world for growth rules: every question is a WEAK cue.

    Each question gets a seeded strength ``s`` in ``[0, max_strength)`` and a
    direction. An image answers yes with probability ``0.5 + s/2`` when the
    cue points to its class and ``0.5 - s/2`` otherwise (fixed per image and
    question, like a visible trait), and each router flips that answer with
    probability ``router_noise``. No single question separates the classes;
    only many of them together do. That is the regime where a single deep
    tree starves its leaves and a sum of small trees should not. A
    simulation, NOT a measurement.
    """
    if not 0 <= max_strength <= 1 or not 0 <= router_noise < 0.5:
        raise ValueError("max_strength in [0, 1] and router_noise in [0, 0.5) required")

    def _answer(model_id: str, image: ImageRef, question: Question) -> float:
        strength = max_strength * _unit(seed, "strength", question.question_id)
        points_positive = _unit(seed, "direction", question.question_id) < 0.5
        is_pos = truth.get(image.image_id) == positive_class
        p_yes = 0.5 + (strength / 2 if is_pos == points_positive else -strength / 2)
        says_yes = _unit(seed, "trait", image.key, question.question_id) < p_yes
        if _unit(seed, "noise", model_id, image.key, question.question_id) < router_noise:
            says_yes = not says_yes
        confidence = 0.55 + 0.4 * _unit(seed, "confidence", model_id, image.key,
                                         question.question_id)
        return confidence if says_yes else 1.0 - confidence

    return _answer


__all__ = ["simulated_strategy", "weak_signal_strategy", "yes_classes"]
