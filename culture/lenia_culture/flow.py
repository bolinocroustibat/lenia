"""Flow Lenia on a batch of worlds, the three stages of src/sim/flowWgsl.ts.

The state is (B, C, H, W), float32, one kind of matter per component, C the
most kinds of matter of the batch (a world with fewer keeps the others at 0).
Each world has its own genome. The grid is a torus; row 0 is the top, as in
the piece. The step is a pure function, compiled once with torch.compile
(three times faster on an M5 Pro than run op by op).
"""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from .constants import FLOW_DT, MAX_STEP, SPREAD
from .genome import Genome
from .kernels import kernel_spectra, kernel_tensors


def pick_device(name: str | None = None) -> torch.device:
    """The named device, else CUDA, MPS (Apple GPUs) or the CPU."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sobel(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unnormalized Sobel gradients along x and y, as FLOW_WGSL takes them,
    wrapping around the torus: x grows to the right, y downward."""
    n, c, h, w = field.shape
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=field.device)
    weight = torch.stack([kx, kx.T])[:, None]  # (2, 1, 3, 3)
    padded = F.pad(field.reshape(n * c, 1, h, w), (1, 1, 1, 1), mode="circular")
    out = F.conv2d(padded, weight)
    return out[:, 0].reshape(n, c, h, w), out[:, 1].reshape(n, c, h, w)


def affinity(
    state: torch.Tensor,
    spectra: torch.Tensor,
    sources: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    h: torch.Tensor,
    dests: torch.Tensor,
) -> torch.Tensor:
    """U[dest] = sum_k h_k G_k(K_k * A[source]), with G the Gaussian bell
    2 exp(-((u - mu) / sigma)^2 / 2) - 1. sources and dests are (B, K, C)
    one-hot; mu, sigma, h are (B, K, 1, 1)."""
    height, width = state.shape[-2:]
    spectrum = torch.fft.rfft2(state)  # (B, C, H, W/2+1)
    # Each kernel's source spectrum: a sum over one-hot channels (faster on
    # MPS than a gather of complex numbers).
    picked = sum(
        sources[:, :, c, None, None] * spectrum[:, c : c + 1] for c in range(state.shape[1])
    )
    potential = torch.fft.irfft2(picked * spectra, s=(height, width))  # (B, K, H, W)
    x = (potential - mu) / sigma
    growth = (2 * torch.exp(-0.5 * x * x) - 1) * h
    return torch.einsum("bkhw,bkc->bchw", growth, dests)


def displacement(
    state: torch.Tensor, affinity_field: torch.Tensor, theta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """dt F per channel, each component clipped to MAX_STEP:
    F = (1 - a) grad U - a grad A_sum, a = clip((A / theta)^2, 0, 1)."""
    ux, uy = sobel(affinity_field)
    ax, ay = sobel(state.sum(dim=1, keepdim=True))
    alpha = torch.clamp((state / theta) ** 2, 0, 1)
    fx = (1 - alpha) * ux - alpha * ax
    fy = (1 - alpha) * uy - alpha * ay
    return (
        torch.clamp(FLOW_DT * fx, -MAX_STEP, MAX_STEP),
        torch.clamp(FLOW_DT * fy, -MAX_STEP, MAX_STEP),
    )


def reintegrate(state: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Each cell sends its matter as a square of half side SPREAD, centered
    where it moves; a cell receives the square's overlap with itself over
    4 SPREAD². The WGSL gathers over an 11 × 11 window; this scatters to the
    3 × 3 cells a square can touch, which gives the same sums (in another
    order) far faster. Matter is conserved.
    """
    batch, channels, height, width = state.shape
    ys = torch.arange(height, device=state.device, dtype=state.dtype)[:, None]
    xs = torch.arange(width, device=state.device, dtype=state.dtype)[None, :]
    px = xs + dx
    py = ys + dy
    rx = torch.round(px)
    ry = torch.round(py)
    side = min(1.0, 2 * SPREAD)
    matter = state / (4 * SPREAD * SPREAD)
    out = torch.zeros(batch * channels, height * width, device=state.device, dtype=state.dtype)
    for oy in (-1, 0, 1):
        row = ry + oy
        weight_y = torch.clamp(0.5 + SPREAD - (row - py).abs(), 0, side)
        row_index = torch.remainder(row.long(), height) * width
        carried = matter * weight_y
        for ox in (-1, 0, 1):
            column = rx + ox
            weight_x = torch.clamp(0.5 + SPREAD - (column - px).abs(), 0, side)
            index = row_index + torch.remainder(column.long(), width)
            out.scatter_add_(
                1,
                index.reshape(batch * channels, -1),
                (carried * weight_x).reshape(batch * channels, -1),
            )
    return out.reshape(batch, channels, height, width)


def step(
    state: torch.Tensor,
    spectra: torch.Tensor,
    sources: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    h: torch.Tensor,
    dests: torch.Tensor,
    theta: torch.Tensor,
) -> torch.Tensor:
    """One Flow Lenia step: affinity, flow, reintegration."""
    field = affinity(state, spectra, sources, mu, sigma, h, dests)
    dx, dy = displacement(state, field, theta)
    return reintegrate(state, dx, dy)


_compiled_step = None


def compiled_step():
    """`step`, compiled on first use (its graph is the same for every batch)."""
    global _compiled_step
    if _compiled_step is None:
        _compiled_step = torch.compile(step, dynamic=False)
    return _compiled_step


class FlowBatch:
    """B Flow worlds of the same size, each with its own genome."""

    def __init__(
        self,
        genomes: Sequence[Genome],
        height: int,
        width: int,
        device: torch.device,
        compile: bool = True,
    ) -> None:
        self.height = height
        self.width = width
        self.device = device
        self.channels = max(genome.channels for genome in genomes)
        tensors = kernel_tensors(genomes, device)
        self.spectra = kernel_spectra(tensors, height, width)  # (B, K, H, W/2+1)
        self.sources = F.one_hot(tensors["source"], self.channels).float()  # (B, K, C)
        self.dests = F.one_hot(tensors["dest"], self.channels).float()
        self.mu = tensors["mu"][..., None, None]
        self.sigma = tensors["sigma"][..., None, None]
        self.h = tensors["h"][..., None, None]
        theta = torch.tensor([g.theta for g in genomes], device=device)
        self.theta = theta[:, None, None, None]
        self._step = compiled_step() if compile else step

    def step(self, state: torch.Tensor) -> torch.Tensor:
        """One Flow Lenia step of every world: state is (B, C, H, W)."""
        return self._step(
            state,
            self.spectra,
            self.sources,
            self.mu,
            self.sigma,
            self.h,
            self.dests,
            self.theta,
        )
