"""Kernel weights and their spectra, as buildFlowKernel and FftConvolution make them.

K(D) = sigmoid(-10 (D - 1)) * sum_i b_i exp(-(D - a_i)^2 / w_i), with D the
distance over the radius, cut at D = 1.25 and normalized to sum 1
(src/sim/genome.ts). Each kernel is laid circularly around cell (0, 0) of
the grid, so the product of spectra gives the circular convolution of the
torus (src/gpu/convolution.ts).
"""

import math
from collections.abc import Sequence

import torch

from .constants import KERNEL_CUTOFF, MIN_SIGMA
from .genome import Genome


def kernel_tensors(genomes: Sequence[Genome], device: torch.device) -> dict[str, torch.Tensor]:
    """The batch's kernel numbers, padded to the longest genome with h = 0.

    radius, mu, sigma, h: (B, K); rings a, b, w: (B, K, 3); source, dest:
    (B, K) channel indices.
    """
    count = max(len(genome.kernels) for genome in genomes)
    rows: dict[str, list] = {key: [] for key in ("radius", "mu", "sigma", "h")}
    rings: dict[str, list] = {key: [] for key in ("a", "b", "w")}
    links: dict[str, list] = {"source": [], "dest": []}
    for genome in genomes:
        kernels = list(genome.kernels)
        padding = count - len(kernels)
        rows["radius"].append([k.radius for k in kernels] + [3.0] * padding)
        rows["mu"].append([k.mu for k in kernels] + [0.5] * padding)
        rows["sigma"].append([max(k.sigma, MIN_SIGMA) for k in kernels] + [1.0] * padding)
        rows["h"].append([k.h for k in kernels] + [0.0] * padding)
        for key, column in rings.items():
            # Padding kernels weigh nothing (h = 0) but need a valid shape.
            filler = 0.1 if key == "w" else 0.5
            column.append(
                [[getattr(r, key) for r in k.rings] for k in kernels] + [[filler] * 3] * padding
            )
        links["source"].append([k.source for k in kernels] + [0] * padding)
        links["dest"].append([k.dest for k in kernels] + [0] * padding)
    out = {
        key: torch.tensor(value, dtype=torch.float32, device=device)
        for key, value in {**rows, **rings}.items()
    }
    out.update(
        {key: torch.tensor(value, dtype=torch.int64, device=device) for key, value in links.items()}
    )
    return out


def kernel_weights(tensors: dict[str, torch.Tensor], height: int, width: int) -> torch.Tensor:
    """Every kernel's weights on the torus, (B, K, H, W), each summing to 1."""
    device = tensors["radius"].device
    reach = math.ceil(float(tensors["radius"].max()) * KERNEL_CUTOFF)
    if 2 * reach + 1 > min(height, width):
        raise ValueError(f"a kernel reaches {reach} cells, too far for {width}×{height}")
    # Signed offsets of each cell from (0, 0) on the torus.
    ys = torch.arange(height, device=device)
    xs = torch.arange(width, device=device)
    ys = torch.where(ys < height - ys, ys, ys - height).float()
    xs = torch.where(xs < width - xs, xs, xs - width).float()
    distance = torch.sqrt(ys[:, None] ** 2 + xs[None, :] ** 2)  # (H, W)
    d = distance / tensors["radius"][..., None, None]  # (B, K, H, W)
    shell = torch.zeros_like(d)
    for ring in range(3):
        a = tensors["a"][..., ring, None, None]
        b = tensors["b"][..., ring, None, None]
        w = tensors["w"][..., ring, None, None]
        shell = shell + b * torch.exp(-((d - a) ** 2) / w)
    edge = torch.sigmoid(-10 * (d - 1))
    weights = torch.where(d <= KERNEL_CUTOFF, edge * shell, torch.zeros_like(d))
    total = weights.sum(dim=(-2, -1), keepdim=True)
    if bool((total <= 0).any()):
        raise ValueError("a Flow kernel has no weight")
    return weights / total


def kernel_spectra(tensors: dict[str, torch.Tensor], height: int, width: int) -> torch.Tensor:
    """The kernels' spectra, (B, K, H, W // 2 + 1), complex."""
    return torch.fft.rfft2(kernel_weights(tensors, height, width))
