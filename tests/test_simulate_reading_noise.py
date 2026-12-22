"""The simulation behind the numbers on the rule page runs the real checks."""
import numpy as np
import pytest

from pipeline.experiment import verdict
from scripts import simulate_reading_noise as sim


def test_made_up_answers_have_the_noise_of_the_baseline():
    world = sim.World(np.random.default_rng(1), 40_000)
    first, again = world.read(world.start), world.read(world.start)
    for images, right, changed in ((world.ai, .795, .122), (~world.ai, .958, .024)):
        assert first[images].mean() == pytest.approx(right, abs=.01)
        assert (first != again)[images].mean() == pytest.approx(changed, abs=.01)


def test_a_rule_that_repairs_every_miss_is_kept_and_wins():
    assert sim.grow((1, 0), True, 1) and sim.grow((1, 0), False, 1)
    assert sim.judge((1, 0), 5, 1) == verdict.BETTER
    # One that only breaks real photos never gets through.
    assert not sim.grow((0, .2), True, 1) and sim.judge((0, .2), 5, 1) == verdict.WORSE


def test_only_what_repeats_counts():
    world = sim.World(np.random.default_rng(1), 10_000)
    before = world.read(world.start)
    once, repeated = (sim._changes(world, before, world.start, readings=3, repeated=flag)["flips"]
                      for flag in (False, True))
    assert 0 < repeated["good"] + repeated["bad"] < once["good"] + once["bad"]


def test_the_table_prints(capsys):
    assert sim.main(["--runs", "1"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1 + len(sim.EFFECTS)
