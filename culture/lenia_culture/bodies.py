"""Bodies in a field: connected matter on the torus, each with its mass, place and shape."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

THRESHOLD = 0.05
"""Summed matter above which a cell belongs to a body."""
PROFILE_BINS = 12
"""Rings of the radial profile, one cell wide each from the centroid."""
MIN_MASS = 3.0
"""Smaller specks of matter are not bodies."""


@dataclass(frozen=True)
class Body:
    mass: float
    center: tuple[float, float]
    """Centroid (y, x) on the torus."""
    profile: np.ndarray
    """Share of the body's mass in each one-cell ring around its centroid."""


@dataclass(frozen=True)
class Sample:
    """What one reading of one world shows."""

    total: float
    """All the matter (conserved in Flow Lenia)."""
    covered: float
    """Share of the cells above THRESHOLD."""
    bodies: tuple[Body, ...]
    """Every body of at least MIN_MASS, heaviest first."""


def label_torus(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Connected components of a boolean (H, W) mask, joined across the edges."""
    labels, count = ndimage.label(mask)
    if count == 0:
        return labels, 0
    parent = np.arange(count + 1)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in (
        (labels[0, :], labels[-1, :]),
        (labels[:, 0], labels[:, -1]),
    ):
        for i, j in zip(a, b, strict=True):
            if i and j:
                ri, rj = find(int(i)), find(int(j))
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(count + 1)])
    unique, relabeled = np.unique(roots[labels], return_inverse=True)
    relabeled = relabeled.reshape(labels.shape)
    # Label 0 stays the background (find(0) is 0 and sorts first).
    return relabeled, len(unique) - 1


def circular_mean(positions: np.ndarray, weights: np.ndarray, size: int) -> float:
    """The weighted mean of positions on a circle of `size` cells."""
    angle = positions * (2 * np.pi / size)
    mean = np.arctan2((np.sin(angle) * weights).sum(), (np.cos(angle) * weights).sum())
    return float((mean * size / (2 * np.pi)) % size)


def wrapped(delta: float, size: int) -> float:
    """A difference of positions on a circle, in [-size/2, size/2)."""
    return (delta + size / 2) % size - size / 2


def measure(field: np.ndarray) -> Sample:
    """Read one world's field, (C, H, W): every body and its traits."""
    matter = field.sum(axis=0)
    height, width = matter.shape
    mask = matter > THRESHOLD
    labels, count = label_torus(mask)
    total = float(matter.sum())
    covered = float(mask.mean())
    if count == 0:
        return Sample(total, covered, ())
    # The cells of each body, by sorting them by label once.
    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(1, count + 2))
    bodies = []
    for k in range(count):
        cells = order[bounds[k] : bounds[k + 1]]
        ys, xs = np.divmod(cells, width)
        weights = matter[ys, xs]
        mass = float(weights.sum())
        if mass < MIN_MASS:
            continue
        cy = circular_mean(ys, weights, height)
        cx = circular_mean(xs, weights, width)
        dy = (ys - cy + height / 2) % height - height / 2
        dx = (xs - cx + width / 2) % width - width / 2
        rings = np.minimum(np.hypot(dy, dx).astype(int), PROFILE_BINS - 1)
        profile = np.bincount(rings, weights=weights, minlength=PROFILE_BINS)
        bodies.append(Body(mass, (cy, cx), profile / mass))
    bodies.sort(key=lambda body: -body.mass)
    return Sample(total, covered, tuple(bodies))


def distance(a: Body, b: Body, size: int) -> float:
    """Cells between two bodies' centroids on a square torus of side `size`."""
    return float(
        np.hypot(wrapped(b.center[0] - a.center[0], size), wrapped(b.center[1] - a.center[1], size))
    )


def radius(body: Body) -> float:
    """The body's mean distance from its centroid, in cells, from its profile."""
    return float((body.profile * (np.arange(PROFILE_BINS) + 0.5)).sum())


def follow(samples: list[Sample], size: int, reach: float, mass_ratio: float) -> list[list[Body]]:
    """Bodies linked across readings into tracks, greedily by distance: the
    nearest body within `reach` cells whose mass changed by less than
    `mass_ratio` continues a track; any other starts its own."""
    finished: list[list[Body]] = []
    open_tracks: list[list[Body]] = [[body] for body in samples[0].bodies]
    for sample in samples[1:]:
        pairs = []
        for i, track in enumerate(open_tracks):
            last = track[-1]
            for j, body in enumerate(sample.bodies):
                ratio = body.mass / last.mass
                if not 1 / mass_ratio <= ratio <= mass_ratio:
                    continue
                gap = distance(last, body, size)
                if gap <= reach:
                    pairs.append((gap, i, j))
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
