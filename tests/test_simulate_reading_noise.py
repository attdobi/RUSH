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
    assert all(sim.grow((1, 0), count, 1) for count in sim.ALPHA)
    assert sim.judge((1, 0), 5, 1) == verdict.BETTER
    # One that only breaks real photos never gets through.
    assert not any(sim.grow((0, .2), count, 1) for count in sim.ALPHA) and sim.judge((0, .2), 5, 1) == verdict.WORSE


def test_a_thin_rule_helps_every_missed_image_and_settles_none():
    world = sim.World(np.random.default_rng(1), 1000)
    firm, thin = world.edited(.2, 0), world.edited(.2, 0, True)
    missed = world.ai & (world.start < .9)
    assert (thin[missed] > world.start[missed]).all() and (thin[missed] < 1).all()
    assert (thin[~world.ai] == world.start[~world.ai]).all()
    assert thin[world.ai].mean() == pytest.approx(firm[world.ai].mean(), abs=.02)


def test_the_three_ways_to_count():
    world = sim.World(np.random.default_rng(1), 10_000)
    before = world.read(world.start)
    images, repeated, answers = (
        sim._changes(world, before, world.edited(.3, 0), readings=3, count=count) for count in sim.ALPHA)
    assert "gain" not in images["flips"] and answers["flips"]["readings"] == 3
    # A firm repair is one image, or up to three right answers.
    assert answers["flips"]["gain"] > 2 * (images["flips"]["good"] - images["flips"]["bad"]) > 0
    assert answers["recall_after"] == pytest.approx(images["recall_after"], abs=.02)
    # What repeats in all three readings is far from all of it, in both directions.
    assert 0 < repeated["flips"]["good"] < images["flips"]["good"]
    assert repeated["flips"]["bad"] < images["flips"]["bad"] / 3


def test_the_first_reading_shows_harm_that_the_sum_counts_down_to_a_third():
    world = sim.World(np.random.default_rng(1), 10_000)
    before, broken = world.read(world.start), world.edited(.3, .06, True)
    answers = sim._changes(world, before, broken, readings=3, count=sim.SUM)
    rise = world.start[~world.ai].mean() - broken[~world.ai].mean()
    assert answers["first"]["fpr_after"] - .5 == pytest.approx(rise, abs=.01) and rise > .05
    assert answers["fpr_after"] - .5 < .03 < rise
    # So the majority of runs kept such a rule by the sum alone. The gate holds the first reading to its limit too.
    assert np.mean([sim.grow((.3, .06, True), sim.SUM, seed) for seed in range(20)]) < .3


def test_after_a_kept_rule_the_next_one_looks_worse_than_it_is():
    looks = [look for seed in range(200) if (look := sim.next_rule(sim.THIN, sim.NOTHING, seed))]
    # Next to the reading that the last rule was kept for, one that does nothing seems to do harm. Next to a new one it
    # does not. tests/test_nothing_rule.py asks the growth loop itself.
    picked, new = (np.array([look[side][0] for look in looks]) for side in (0, 1))
    error = np.std([picked, new], axis=1) / len(looks) ** .5
    assert picked.mean() < -3 * error[0] and abs(new.mean()) < 3 * error[1]


def test_the_tables_print(capsys):
    assert sim.main(["--runs", "1"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1 + len(sim.RULES) + 1 + 6
