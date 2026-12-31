"""Starting matter: soft, noisy patches, as seedWorld in src/sim/seed.ts.

One patch per CELLS_PER_PATCH cells (3 to 48), each favoring one kind of
matter, scattered on the torus: creatures form where kinds meet (a single
patch only closes into a still ring). Draws are numpy's, not the piece's
mulberry32: the same seed gives the same start here, not in the browser.
"""

import numpy as np

from .constants import CELLS_PER_PATCH, KERNEL_SCALE, MAX_CHANNELS, PATCH_RADIUS


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)


def patches(
    height: int, width: int, channels: int, seed: int, reach: float = KERNEL_SCALE
) -> np.ndarray:
    """A (4, H, W) field of patches about `reach` cells in radius; components
    past `channels` stay 0."""
    rng = np.random.default_rng(seed)
    field = np.zeros((MAX_CHANNELS, height, width), np.float32)
    count = max(3, min(48, round(height * width / CELLS_PER_PATCH)))
    ys = np.arange(height)[:, None]
    xs = np.arange(width)[None, :]
    for _ in range(count):
        cy, cx = rng.uniform(0, height), rng.uniform(0, width)
        radius = reach * rng.uniform(*PATCH_RADIUS)
        main = rng.integers(channels)
        amounts = np.zeros(MAX_CHANNELS)
        for channel in range(channels):
            if channel == main:
                amounts[channel] = 1.0
            elif rng.random() < 0.35:
                amounts[channel] = 0.5 * rng.random()
        dy = (ys - cy + height / 2) % height - height / 2
        dx = (xs - cx + width / 2) % width - width / 2
        distance = np.hypot(dy, dx) / radius
        mask = np.where(distance < 1, 1 - smoothstep(0.55, 1, distance), 0)
        noise = rng.random((MAX_CHANNELS, height, width))
        field += (amounts[:, None, None] * mask[None] * noise).astype(np.float32)
    return field
