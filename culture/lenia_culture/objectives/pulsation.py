"""Pulsation: a body that breathes, its mass or its size swinging on a
regular cycle, wide enough to see.

Every body is followed from reading to reading (every 10 steps, so cycles
from about 30 steps show). Along a track, two signals, its mass and its
radius, are freed of their trend; each scores its regularity (the
autocorrelation's first peak after it crosses zero, squared) × its
amplitude a (its spread over its mean) as a² / (a² + AMPLITUDE²): half at
AMPLITUDE, next to nothing for a swing too small to see. A track
scores its better signal × visibility × the share of the time it lasts; a
world, its best track; 0 when it floods or dies out.

Measured on the references (2026-12-31, seeds 11, 22, 33): Menagerie's
swimmers have a perfect cycle of 55 steps (peak 0.95) but swing by 0.5 %
of their mass, too little to see; no curated world breathes visibly.
"""

from dataclasses import dataclass

import numpy as np

from ..bodies import Sample, follow, measure, radius
from .base import Score
from .glider import MASS_RATIO, MAX_COVERED, MAX_SPEED, MIN_SPAN, VISIBLE_MASS

AMPLITUDE = 0.1
"""The swing (spread over mean) at which amplitude counts for half."""


def cycle(signal: np.ndarray) -> tuple[float, float, int]:
    """A signal's regularity (its autocorrelation's first peak past its first
    zero, 0 when none within a third of its length), its relative amplitude,
    and its period in readings."""
    mean = float(np.mean(signal))
    t = np.arange(len(signal))
    rest = signal - np.polyval(np.polyfit(t, signal, 1), t)
    spread = float(rest.std())
    if mean <= 0 or spread <= 1e-9 * mean:
        return 0.0, 0.0, 0
    amplitude = spread / mean
    n = len(rest)
    correlation = np.correlate(rest, rest, "full")[n - 1 :] / (rest.var() * np.arange(n, 0, -1))
    below = np.flatnonzero(correlation < 0)
    limit = n // 3
    if len(below) == 0 or below[0] >= limit:
        return 0.0, amplitude, 0
    lag = int(below[0] + np.argmax(correlation[below[0] : limit]))
    return max(0.0, float(correlation[lag])), amplitude, lag


@dataclass
class Pulsation:
    name: str = "pulsation"
    version: int = 1
    """Raise it whenever the score changes."""
    size: int = 192
    warmup: int = 1000
    steps: int = 2000
    every: int = 10

    def measure(self, field: np.ndarray) -> Sample:
        return measure(field)

    def score_track(self, track, readings: int) -> tuple[float, dict[str, float]]:
        masses = np.array([b.mass for b in track])
        radii = np.array([radius(b) for b in track])
        best = (0.0, {})
        for name, signal in (("mass", masses), ("radius", radii)):
            regularity, amplitude, period = cycle(signal)
            value = regularity**2 * amplitude**2 / (amplitude**2 + AMPLITUDE**2)
            if value >= best[0]:
                best = (
                    value,
                    {
                        "regularity": regularity,
                        "amplitude": amplitude,
                        "period": float(period * self.every),
                        "signal": 0.0 if name == "mass" else 1.0,
                    },
                )
        size = float(masses.mean())
        span = (len(track) - 1) / (readings - 1)
        value, descriptors = best
        fitness = value * size / (size + VISIBLE_MASS) * span
        return fitness, {**descriptors, "size": size, "span": span}

    def score(self, samples: list[Sample]) -> Score:
        if not samples[-1].bodies:
            return Score(0.0, {"failure": 1.0})
        if any(s.covered > MAX_COVERED for s in samples):
            return Score(0.0, {"failure": 2.0})
        readings = len(samples)
        best = (0.0, {})
        for track in follow(samples, self.size, MAX_SPEED * self.every, MASS_RATIO):
            if (len(track) - 1) / (readings - 1) < MIN_SPAN:
                continue
            scored = self.score_track(track, readings)
            if scored[0] > best[0]:
                best = scored
        fitness, descriptors = best
        return Score(fitness, {**descriptors, "bodies": float(len(samples[-1].bodies))})
