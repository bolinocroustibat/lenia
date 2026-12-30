"""Gliders: one body that keeps its mass and shape while it travels."""

import itertools
from dataclasses import dataclass

import numpy as np

from ..bodies import Sample, measure, wrapped
from .base import Score

MAX_COVERED = 0.25
"""A world whose bodies cover more of the grid has flooded or spread out."""
MIN_SHARE = 0.02
"""A heaviest body with less of the matter means the world died out."""


@dataclass
class Glider:
    name: str = "glider"
    size: int = 128
    warmup: int = 1000
    steps: int = 2000
    every: int = 50

    def measure(self, field: np.ndarray) -> Sample:
        return measure(field)

    def score(self, samples: list[Sample]) -> Score:
        """speed × mass stability × shape stability, less for extra bodies."""
        bodies = [s.heaviest for s in samples]
        if any(
            b is None or b.mass < MIN_SHARE * s.total for b, s in zip(bodies, samples, strict=True)
        ):
            return Score(0.0, {"failure": 1.0})
        if any(s.covered > MAX_COVERED for s in samples):
            return Score(0.0, {"failure": 2.0})
        steps = [
            (
                wrapped(b.center[0] - a.center[0], self.size),
                wrapped(b.center[1] - a.center[1], self.size),
            )
            for a, b in itertools.pairwise(bodies)
        ]
        moves = np.array(steps)
        net = np.hypot(*moves.sum(axis=0))
        speed = float(net / (self.every * len(steps)))
        lengths = np.hypot(moves[:, 0], moves[:, 1])
        units = moves[lengths > 0] / lengths[lengths > 0, None]
        drift = float(1 - np.hypot(*units.sum(axis=0)) / len(units)) if len(units) else 1.0
        masses = np.array([b.mass for b in bodies])
        mass_stability = max(0.0, 1 - float(masses.std() / masses.mean()))
        changes = [np.abs(a.profile - b.profile).sum() / 2 for a, b in itertools.pairwise(bodies)]
        shape_stability = max(0.0, 1 - float(np.mean(changes)))
        count = float(np.mean([s.bodies for s in samples]))
        crowding = 1 / (1 + 0.25 * (count - 1))
        return Score(
            speed * mass_stability * shape_stability * crowding,
            {
                "speed": speed,
                "size": float(masses.mean()),
                "bodies": count,
                "drift": drift,
                "mass_stability": mass_stability,
                "shape_stability": shape_stability,
            },
        )
