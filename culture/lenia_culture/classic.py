"""Classic Lenia on a batch of worlds, as src/sim/classic.ts and classicWgsl.ts run it.

A_dest <- clip(A_dest + dt sum_k w_k G_k(K_k * A_source), 0, 1), with K_k
polynomial rings (buildClassicKernel) and G the polynomial bell
2 max(0, 1 - ((u - mu) / sigma)^2 / 9)^4 - 1. The weights w_k of the kernels
feeding one channel are scaled to sum 1. Matter is not conserved. The state
is (B, 3, H, W), float32, on a torus; each world has its own rule. Worlds
start from their pattern, placed and turned as the piece does, or from noise
in the channels their rule writes.
"""

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .classic_genome import ClassicGenome, Pattern
from .constants import CLASSIC_CHANNELS, CLASSIC_MIN_SIGMA, MAX_CHANNELS, MAX_RINGS
from .seed import patches


def kernel_radius(genome: ClassicGenome, size: float, zoom: float = 1.0) -> float:
    """A kernel's radius in cells, not rounded (kernelRadius × zoom)."""
    return max(1.0, size * genome.radius) * zoom


def kernel_weights(
    genomes: Sequence[ClassicGenome], height: int, width: int, device: torch.device
) -> torch.Tensor:
    """Every kernel's weights on the torus, (B, K, H, W), each summing to 1.

    Ring i of B covers distances [i/B, (i+1)/B) of the radius, with the bump
    peak_i (4 f (1 - f))^4, f the place within the ring. Padding kernels (a
    rule with fewer kernels than the batch's most) are a single cell.
    """
    count = max(len(g.kernels) for g in genomes)
    radii = np.ones((len(genomes), count))
    peaks = np.zeros((len(genomes), count, MAX_RINGS))
    rings = np.ones((len(genomes), count))
    for b, genome in enumerate(genomes):
        for k, kernel in enumerate(genome.kernels):
            radii[b, k] = kernel_radius(genome, kernel.size)
            peaks[b, k, : len(kernel.peaks)] = kernel.peaks
            rings[b, k] = len(kernel.peaks)
    reach = math.ceil(radii.max())
    if 2 * reach + 1 > min(height, width):
        raise ValueError(f"a kernel reaches {reach} cells, too far for {width}×{height}")
    ys = torch.arange(height, device=device)
    xs = torch.arange(width, device=device)
    ys = torch.where(ys < height - ys, ys, ys - height).float()
    xs = torch.where(xs < width - xs, xs, xs - width).float()
    distance = torch.sqrt(ys[:, None] ** 2 + xs[None, :] ** 2)  # (H, W)
    radius = torch.tensor(radii, dtype=torch.float32, device=device)[..., None, None]
    ring_count = torch.tensor(rings, dtype=torch.float32, device=device)[..., None, None]
    d = distance / radius  # (B, K, H, W)
    scaled = ring_count * d
    ring = torch.minimum(torch.floor(scaled), ring_count - 1)
    f = torch.clamp(scaled - ring, max=1.0)
    height_of = torch.tensor(peaks, dtype=torch.float32, device=device)  # (B, K, R)
    peak = torch.gather(
        height_of[..., None, None].expand(-1, -1, -1, height, width),
        2,
        ring.long().clamp(0, MAX_RINGS - 1)[:, :, None],
    )[:, :, 0]
    weights = torch.where(d <= 1, peak * (4 * f * (1 - f)) ** 4, torch.zeros_like(d))
    # Padding kernels: one cell, so their spectrum is defined; they weigh 0.
    real = torch.zeros(len(genomes), count, dtype=torch.bool, device=device)
    for b, genome in enumerate(genomes):
        real[b, : len(genome.kernels)] = True
    weights[~real] = 0
    weights[..., 0, 0] = torch.where(real, weights[..., 0, 0], torch.ones_like(weights[..., 0, 0]))
    total = weights.sum(dim=(-2, -1), keepdim=True)
    if bool((total <= 0).any()):
        raise ValueError("a classic kernel has no weight")
    return weights / total


def step(
    state: torch.Tensor,
    spectra: torch.Tensor,
    sources: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    weight: torch.Tensor,
    dests: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    """One classic step of every world. sources and dests are (B, K, C)
    one-hot; mu, sigma, weight are (B, K, 1, 1) (weight 0 for padding); dt
    is (B, 1, 1, 1)."""
    height, width = state.shape[-2:]
    spectrum = torch.fft.rfft2(state)
    picked = sum(
        sources[:, :, c, None, None] * spectrum[:, c : c + 1] for c in range(state.shape[1])
    )
    potential = torch.fft.irfft2(picked * spectra, s=(height, width))  # (B, K, H, W)
    x = (potential - mu) / sigma
    bell = torch.clamp(1 - x * x / 9, min=0)
    growth = (2 * bell**4 - 1) * weight
    delta = torch.einsum("bkhw,bkc->bchw", growth, dests)
    return torch.clamp(state + dt * delta, 0, 1)


_compiled_step = None


def compiled_step():
    """`step`, compiled on first use."""
    global _compiled_step
    if _compiled_step is None:
        _compiled_step = torch.compile(step, dynamic=False)
    return _compiled_step


class ClassicBatch:
    """B classic worlds of the same size, each with its own rule."""

    channels = CLASSIC_CHANNELS

    def __init__(
        self,
        genomes: Sequence[ClassicGenome],
        height: int,
        width: int,
        device: torch.device,
        compile: bool = True,
    ) -> None:
        self.height = height
        self.width = width
        self.device = device
        count = max(len(g.kernels) for g in genomes)
        self.spectra = torch.fft.rfft2(kernel_weights(genomes, height, width, device))

        def table(value, padding) -> torch.Tensor:
            rows = [
                [value(g, k) for k in g.kernels] + [padding] * (count - len(g.kernels))
                for g in genomes
            ]
            return torch.tensor(rows, dtype=torch.float32, device=device)

        def links(name: str) -> torch.Tensor:
            rows = [
                [getattr(k, name) for k in g.kernels] + [0] * (count - len(g.kernels))
                for g in genomes
            ]
            index = torch.tensor(rows, dtype=torch.int64, device=device)
            return F.one_hot(index, CLASSIC_CHANNELS).float()

        def scaled_weight(genome: ClassicGenome, kernel) -> float:
            total = sum(k.weight for k in genome.kernels if k.dest == kernel.dest)
            return kernel.weight / total if total > 0 else 0.0

        self.sources = links("source")
        self.dests = links("dest")
        self.mu = table(lambda g, k: k.mu, 0.5)[..., None, None]
        self.sigma = table(lambda g, k: max(k.sigma, CLASSIC_MIN_SIGMA), 1.0)[..., None, None]
        self.weight = table(scaled_weight, 0.0)[..., None, None]
        self.dt = torch.tensor([g.dt for g in genomes], device=device)[:, None, None, None]
        self._step = compiled_step() if compile else step

    def step(self, state: torch.Tensor) -> torch.Tensor:
        """One classic step of every world: state is (B, 3, H, W)."""
        return self._step(
            state, self.spectra, self.sources, self.mu, self.sigma, self.weight, self.dests, self.dt
        )


def _sample(cells: np.ndarray, x: float, y: float) -> float:
    """A layer's value at (x, y), in pattern cells, read bilinearly; 0 outside."""
    rows, columns = cells.shape
    x0, y0 = math.floor(x), math.floor(y)
    fx, fy = x - x0, y - y0

    def at(cx: int, cy: int) -> float:
        return 0.0 if cx < 0 or cy < 0 or cx >= columns or cy >= rows else float(cells[cy, cx])

    top = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx
    bottom = at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx
    return top * (1 - fy) + bottom * fy


def stamp(
    field: np.ndarray,
    pattern: Pattern,
    zoom: float,
    center: tuple[int, int],
    rng: np.random.Generator,
) -> None:
    """One copy of a pattern centered on (x, y), in one of the eight
    orientations, scaled by `zoom`, as stamp in src/sim/classic.ts."""
    _, height, width = field.shape
    columns, rows = round(pattern.width * zoom), round(pattern.height * zoom)
    turns = int(rng.integers(4))
    mirror = rng.random() < 0.5
    cx, cy = center
    for layer in pattern.layers:
        for y in range(rows):
            for x in range(columns):
                value = _sample(layer.cells, (x + 0.5) / zoom - 0.5, (y + 0.5) / zoom - 0.5)
                if value == 0:
                    continue
                u = (columns - 1 - x if mirror else x) - columns // 2
                v = y - rows // 2
                for _ in range(turns):
                    u, v = -v, u
                fx, fy = (cx + u) % width, (cy + v) % height
                field[layer.channel, fy, fx] = max(field[layer.channel, fy, fx], value)


def start(
    genome: ClassicGenome, height: int, width: int, seed: int, sow: str = "pattern"
) -> np.ndarray:
    """A (4, H, W) start: one copy of the genome's pattern (as a link opens
    it: one copy, zoom 1), or, with `sow="noise"` or no pattern, noisy patches
    about the rule's radius in the channels the rule writes, clipped to 1."""
    field = np.zeros((MAX_CHANNELS, height, width), np.float32)
    rng = np.random.default_rng(seed)
    if sow == "pattern" and genome.pattern is not None:
        center = (int(rng.integers(width)), int(rng.integers(height)))
        stamp(field, genome.pattern, 1.0, center, rng)
        return field
    live = genome.live
    noise = patches(height, width, len(live), seed, reach=genome.radius)
    for kind, channel in enumerate(live):
        field[channel] = np.minimum(1, noise[kind])
    return field
