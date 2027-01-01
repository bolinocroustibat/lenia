"""The division and pulsation objectives, on readings made by hand."""

import numpy as np

from lenia_culture.bodies import PROFILE_BINS, Body, Sample
from lenia_culture.objectives import Division, Pulsation
from lenia_culture.objectives.pulsation import cycle

PROFILE = np.full(PROFILE_BINS, 1 / PROFILE_BINS)


def body(mass: float, y: float, x: float) -> Body:
    return Body(mass, (y, x), PROFILE)


def sample(*bodies: Body) -> Sample:
    return Sample(sum(b.mass for b in bodies), 0.02, tuple(sorted(bodies, key=lambda b: -b.mass)))


def test_a_split_that_grows_back_counts():
    readings = [sample(body(200, 50, 50))] * 3
    readings.append(sample(body(100, 50, 44), body(95, 50, 56)))
    for grown in np.linspace(110, 200, 10):
        readings.append(sample(body(grown, 50, 40), body(grown * 0.95, 50, 60)))
    score = Division().score(readings)
    assert score.descriptors["splits"] == 1
    assert score.fitness > 0.6  # (0.95 alike × 0.88 grown back by the 8th reading)²


def test_halves_that_stay_halves_count_a_quarter():
    """As in Flow, where matter is conserved."""
    readings = [sample(body(200, 50, 50))] * 3
    readings += [sample(body(100, 50, 40), body(100, 50, 60))] * 11
    score = Division().score(readings)
    assert score.descriptors["splits"] == 1
    assert 0.2 < score.fitness < 0.3


def test_no_split_without_halves_that_last():
    whole = [sample(body(200 + i, 50 + i, 50)) for i in range(14)]
    assert Division().score(whole).fitness == 0
    gone = [sample(body(200, 50, 50))] * 3 + [sample(body(100, 50, 44), body(95, 50, 56))]
    gone += [sample(body(200, 50, 50))] * 10  # the halves merge back
    assert Division().score(gone).fitness == 0
    crumbs = [sample(body(200, 50, 50))] * 3 + [sample(body(150, 50, 45), body(40, 50, 58))] * 11
    assert Division().score(crumbs).fitness == 0


def test_grains_around_a_bigger_body_are_no_parents():
    """A glider's grains split and grow back, but they are specks beside it."""
    grain = [sample(body(1600, 100, 100), body(40, 100, 130))] * 3
    grain.append(sample(body(1600, 100, 100), body(20, 100, 126), body(19, 100, 134)))
    for grown in np.linspace(22, 40, 10):
        grain.append(sample(body(1600, 100, 100), body(grown, 100, 120), body(grown, 100, 140)))
    assert Division().score(grain).fitness == 0
    alone = [sample(*b.bodies[1:]) for b in grain]  # the same grains, alone
    assert Division().score(alone).descriptors["splits"] == 1


def test_a_flood_scores_nothing():
    readings = [sample(body(200, 50, 50))] * 3
    readings.append(Sample(5000, 0.5, (body(200, 50, 50),)))
    assert Division().score(readings).fitness == 0


def test_cycle_finds_the_period():
    t = np.arange(200)
    regularity, amplitude, period = cycle(100 * (1 + 0.2 * np.sin(2 * np.pi * t / 12)))
    assert regularity > 0.9
    assert abs(amplitude - 0.2 / np.sqrt(2)) < 0.01
    assert period == 12
    assert cycle(np.full(200, 100.0)) == (0.0, 0.0, 0)


def test_pulsation_wants_a_swing_that_shows():
    t = np.arange(201)

    def score(swing: float) -> float:
        masses = 200 * (1 + swing * np.sin(2 * np.pi * t / 8))
        return Pulsation().score([sample(body(m, 50, 50)) for m in masses]).fitness

    assert score(0.005) < 0.01  # Menagerie's swimmers: regular, but unseen
    assert score(0.2) > 0.5
    noise = np.random.default_rng(1).normal(200, 30, 201)
    assert Pulsation().score([sample(body(m, 50, 50)) for m in noise]).fitness < 0.05
