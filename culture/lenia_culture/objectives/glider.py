"""Gliders: a body that keeps its mass and shape while it travels.

Every body is followed from one reading to the next (the nearest body of
about the same mass, within reach of a glider's top speed), which makes
tracks. A world scores its best track: speed² × mass stability × shape
stability × visibility × the share of the measured time the track lasts.
Speed counts twice so that a big blob drifting at 0.01 cells a step never
beats a glider; visibility, mass / (mass + VISIBLE_MASS), then lets a body
that shows win over a speck of dust as fast.
"""

import itertools
from dataclasses import dataclass

import numpy as np

from ..bodies import Body, Sample, measure, wrapped
from .base import Score

MAX_COVERED = 0.25
"""A world with more of its cells above the body threshold has flooded or
spread out (the piece sows again past a quarter too)."""
MAX_SPEED = 0.6
"""Cells a step: a body farther than this from its last place is another."""
MASS_RATIO = 1.4
"""A body whose mass changed more than this factor is another."""
MIN_SPAN = 0.25
"""A track must last this share of the measured time to count."""
VISIBLE_MASS = 50.0
"""The mass at which a body counts for half: a speck of 9 counts 15 %."""


@dataclass
class Glider:
    name: str = "glider"
    version: int = 2
    """Raise it whenever the score changes: finds of other versions are
    other searches."""
    size: int = 192
    warmup: int = 1000
    steps: int = 2000
    every: int = 50

    def measure(self, field: np.ndarray) -> Sample:
        return measure(field)

    def tracks(self, samples: list[Sample]) -> list[list[Body]]:
        """Bodies linked across readings, greedily by distance."""
        reach = MAX_SPEED * self.every
        finished: list[list[Body]] = []
        open_tracks: list[list[Body]] = [[body] for body in samples[0].bodies]
        for sample in samples[1:]:
            pairs = []
            for i, track in enumerate(open_tracks):
                last = track[-1]
                for j, body in enumerate(sample.bodies):
                    ratio = body.mass / last.mass
                    if not 1 / MASS_RATIO <= ratio <= MASS_RATIO:
                        continue
                    distance = np.hypot(
                        wrapped(body.center[0] - last.center[0], self.size),
                        wrapped(body.center[1] - last.center[1], self.size),
                    )
                    if distance <= reach:
                        pairs.append((distance, i, j))
            pairs.sort()
            taken_tracks: set[int] = set()
            taken_bodies: set[int] = set()
            next_tracks = []
            for _, i, j in pairs:
                if i in taken_tracks or j in taken_bodies:
                    continue
                taken_tracks.add(i)
                taken_bodies.add(j)
                next_tracks.append([*open_tracks[i], sample.bodies[j]])
            finished += [t for i, t in enumerate(open_tracks) if i not in taken_tracks]
            next_tracks += [[b] for j, b in enumerate(sample.bodies) if j not in taken_bodies]
            open_tracks = next_tracks
        return finished + open_tracks

    def score_track(self, track: list[Body], readings: int) -> tuple[float, dict[str, float]]:
        moves = np.array(
            [
                (
                    wrapped(b.center[0] - a.center[0], self.size),
                    wrapped(b.center[1] - a.center[1], self.size),
                )
                for a, b in itertools.pairwise(track)
            ]
        )
        speed = float(np.hypot(*moves.sum(axis=0)) / (self.every * len(moves)))
        lengths = np.hypot(moves[:, 0], moves[:, 1])
        units = moves[lengths > 0] / lengths[lengths > 0, None]
        drift = float(1 - np.hypot(*units.sum(axis=0)) / len(units)) if len(units) else 1.0
        masses = np.array([b.mass for b in track])
        mass_stability = max(0.0, 1 - float(masses.std() / masses.mean()))
        changes = [np.abs(a.profile - b.profile).sum() / 2 for a, b in itertools.pairwise(track)]
        shape_stability = max(0.0, 1 - float(np.mean(changes)))
        size = float(masses.mean())
        visibility = size / (size + VISIBLE_MASS)
        span = (len(track) - 1) / (readings - 1)
        fitness = speed**2 * mass_stability * shape_stability * visibility * span
        return fitness, {
            "speed": speed,
            "size": size,
            "drift": drift,
            "mass_stability": mass_stability,
            "shape_stability": shape_stability,
            "span": span,
        }

    def score(self, samples: list[Sample]) -> Score:
        if not samples[-1].bodies:
            return Score(0.0, {"failure": 1.0})
        if any(s.covered > MAX_COVERED for s in samples):
            return Score(0.0, {"failure": 2.0})
        readings = len(samples)
        best = (0.0, {})
        for track in self.tracks(samples):
            if (len(track) - 1) / (readings - 1) < MIN_SPAN:
                continue
            scored = self.score_track(track, readings)
            if scored[0] > best[0]:
                best = scored
        fitness, descriptors = best
        descriptors = {**descriptors, "bodies": float(np.mean([len(s.bodies) for s in samples]))}
        return Score(fitness, descriptors)
