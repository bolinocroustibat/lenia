"""Division: a body that splits into two alike halves, each of which grows
back into its parent's mass and shape.

At each reading, a body that has no successor of about its mass, but two
bodies near its place whose masses add up to its own, has split. The split
counts when both halves are still there HOLD readings later; its quality is
(how alike the halves are, the lighter's mass over the heavier's, × how
far each grew back to its parent's mass × how close its shape came back to
its parent's), squared. A world scores the sum of its splits' qualities.
Flow matter is conserved, so its halves cannot grow back: Flow splits
score a quarter at best.
A world that floods or dies out scores 0.

A parent must weigh at least a quarter of the heaviest body of its
reading, so that specks shed by a bigger creature are not cells.

Measured on the references (2026-12-31, 192², seeds 11, 22, 33, 3000
steps): Colony split 1 to 4 times, its halves alike to 0.75 to 0.99; the
classic gliders and Menagerie's creatures never.
"""

from dataclasses import dataclass

import numpy as np

from ..bodies import Body, Sample, distance, measure, radius
from .base import Score
from .glider import MAX_COVERED

MIN_PARENT = 20.0
"""Bodies lighter than this do not count as parents."""
PARENT_SHARE = 0.25
"""Nor do bodies lighter than this share of the heaviest body of their
reading (version 2): the grains that flicker around a glider, which split
and merge again, scored version 1's splits (a run from Heartbeat found a
glider of mass 1600 whose grains of 20 to 70 "split" 60 times)."""
LIKENESS = 0.5
"""The lighter half must weigh at least this share of the heavier."""
SHARE = (0.75, 2.0)
"""The halves' masses add up to the parent's, or up to twice it: classic
halves grow fast, and Colony's weighed 1.5 times their parent 25 steps
after a split."""
HOLD = 8
"""Readings both halves must last after the split (200 steps)."""
STEP_RATIO = 1.75
"""Between two readings a half may grow or shrink by this factor: Colony's
halves grew by 1.47 in 25 steps."""
SLACK = 15.0
"""Cells a body may move between two readings, beyond its own size."""


def _near(body: Body, size: int) -> float:
    return 3 * radius(body) + SLACK


def _successor(body: Body, sample: Sample, size: int) -> Body | None:
    """The nearest body of about `body`'s mass, near its place, if any."""
    found = [
        other
        for other in sample.bodies
        if distance(body, other, size) < _near(body, size)
        and 1 / STEP_RATIO < other.mass / body.mass < STEP_RATIO
    ]
    return min(found, key=lambda other: distance(body, other, size)) if found else None


def _likeness(a: float, b: float) -> float:
    return min(a, b) / max(a, b)


@dataclass
class Division:
    name: str = "division"
    version: int = 2
    """Raise it whenever the score changes."""
    size: int = 192
    warmup: int = 0
    """From the start: a classic creature's first split can come early."""
    steps: int = 3000
    every: int = 25

    def measure(self, field: np.ndarray) -> Sample:
        return measure(field)

    def splits(self, samples: list[Sample]) -> list[dict[str, float]]:
        """Every split that holds, with its qualities."""
        found = []
        for t in range(len(samples) - 1 - HOLD):
            after = samples[t + 1]
            bodies = samples[t].bodies
            for parent in bodies:
                if parent.mass < max(MIN_PARENT, PARENT_SHARE * bodies[0].mass):
                    continue
                reach = _near(parent, self.size)
                near = [b for b in after.bodies if distance(parent, b, self.size) < reach]
                if any(0.75 < b.mass / parent.mass < 1 / 0.75 for b in near):
                    continue  # it went on whole
                halves = sorted(near, key=lambda b: -b.mass)[:2]
                if len(halves) < 2:
                    continue
                if not SHARE[0] <= (halves[0].mass + halves[1].mass) / parent.mass <= SHARE[1]:
                    continue
                likeness = halves[1].mass / halves[0].mass
                if likeness < LIKENESS:
                    continue
                grown = []
                for half in halves:
                    current: Body | None = half
                    for h in range(2, HOLD + 2):
                        current = _successor(current, samples[t + h], self.size)
                        if current is None:
                            break
                    grown.append(current)
                if any(g is None for g in grown):
                    continue
                regrowth = float(np.mean([_likeness(g.mass, parent.mass) for g in grown]))
                shape = float(
                    np.mean([1 - np.abs(g.profile - parent.profile).sum() / 2 for g in grown])
                )
                found.append(
                    {
                        "step": t * self.every,
                        "likeness": likeness,
                        "regrowth": regrowth,
                        "shape": max(0.0, shape),
                        # Squared: many poor splits (Flow's fragments,
                        # 0.1 to 0.35 each) must not outweigh a few true
                        # ones (Colony's, 0.4 to 0.8).
                        "quality": (likeness * regrowth * max(0.0, shape)) ** 2,
                    }
                )
        return found

    def score(self, samples: list[Sample]) -> Score:
        if not samples[-1].bodies:
            return Score(0.0, {"failure": 1.0})
        if any(s.covered > MAX_COVERED for s in samples):
            return Score(0.0, {"failure": 2.0})
        splits = self.splits(samples)
        descriptors = {
            "splits": float(len(splits)),
            "bodies": float(len(samples[-1].bodies)),
        }
        for key in ("likeness", "regrowth", "shape"):
            descriptors[key] = float(np.mean([s[key] for s in splits])) if splits else 0.0
        return Score(float(sum(s["quality"] for s in splits)), descriptors)
