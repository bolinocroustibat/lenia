"""Starting matter: one soft, noisy patch, as addPatch in src/sim/seed.ts.

The piece scatters many patches; culture starts each world from one, so a
creature that forms has room to travel. Draws are numpy's, not the piece's
mulberry32: the same seed gives the same start here, not in the browser.
"""

import numpy as np

from .constants import KERNEL_SCALE, MAX_CHANNELS, PATCH_RADIUS


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)


def patch(height: int, width: int, channels: int, seed: int) -> np.ndarray:
    """A (4, H, W) field: one patch at the grid's center, favoring one channel."""
    rng = np.random.default_rng(seed)
    radius = KERNEL_SCALE * rng.uniform(*PATCH_RADIUS)
    main = rng.integers(channels)
    amounts = np.zeros(MAX_CHANNELS)
    for channel in range(channels):
        if channel == main:
            amounts[channel] = 1.0
        elif rng.random() < 0.35:
            amounts[channel] = 0.5 * rng.random()
    ys, xs = np.mgrid[0:height, 0:width]
    distance = np.hypot(ys - height // 2, xs - width // 2) / radius
    mask = np.where(distance < 1, 1 - smoothstep(0.55, 1, distance), 0)
    noise = rng.random((MAX_CHANNELS, height, width))
    return (amounts[:, None, None] * mask[None] * noise).astype(np.float32)
