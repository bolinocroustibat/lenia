"""The shape of an objective: how long a world runs, and how its samples score."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..bodies import Sample


@dataclass(frozen=True)
class Score:
    fitness: float
    """Higher is better; 0 for a world that fails outright."""
    descriptors: dict[str, float] = field(default_factory=dict)
    """Traits of the world (speed, size…), for logs and a later MAP-Elites."""


class Objective(Protocol):
    name: str
    size: int
    """Side of the square torus, in cells."""
    warmup: int
    """Steps before the first sample."""
    steps: int
    """Steps sampled after the warm-up."""
    every: int
    """Steps between samples."""

    def measure(self, field: np.ndarray) -> Sample:
        """One sample of one world's field, (C, H, W)."""
        ...

    def score(self, samples: list[Sample]) -> Score:
        """A world's score from its samples, in order."""
        ...
