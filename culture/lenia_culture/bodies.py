"""Bodies in a field: connected matter on the torus, and the heaviest one's traits."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

THRESHOLD = 0.05
"""Summed matter above which a cell belongs to a body."""
PROFILE_BINS = 12
"""Rings of the radial profile, one cell wide each from the centroid."""
SIGNIFICANT = 0.1
"""A body counts when it holds this share of the heaviest body's mass."""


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
    """Share of the cells that belong to a body."""
    bodies: int
    """Bodies with at least SIGNIFICANT of the heaviest one's mass."""
    heaviest: Body | None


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
    """Read one world's field, (C, H, W)."""
    matter = field.sum(axis=0)
    height, width = matter.shape
    mask = matter > THRESHOLD
    labels, count = label_torus(mask)
    total = float(matter.sum())
    if count == 0:
        return Sample(total, 0.0, 0, None)
    masses = ndimage.sum(matter, labels, index=np.arange(1, count + 1))
    biggest = int(np.argmax(masses)) + 1
    ys, xs = np.nonzero(labels == biggest)
    weights = matter[ys, xs]
    cy = circular_mean(ys, weights, height)
    cx = circular_mean(xs, weights, width)
    dy = (ys - cy + height / 2) % height - height / 2
    dx = (xs - cx + width / 2) % width - width / 2
    rings = np.minimum(np.hypot(dy, dx).astype(int), PROFILE_BINS - 1)
    profile = np.bincount(rings, weights=weights, minlength=PROFILE_BINS)
    mass = float(masses[biggest - 1])
    body = Body(mass, (cy, cx), profile / max(mass, 1e-12))
    return Sample(
        total=total,
        covered=float(mask.mean()),
        bodies=int((masses >= SIGNIFICANT * mass).sum()),
        heaviest=body,
    )
