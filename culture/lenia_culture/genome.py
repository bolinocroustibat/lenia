"""Flow genomes and their code, exactly as src/sim/genomeCode.ts writes them.

A genome is every kernel's numbers in the clear. Its code is a version byte,
the kinds of matter, the kernel count and theta (u16), then per kernel
source × 4 + dest (u8) and radius, a b w × 3 rings, mu, sigma, h (u16,
little-endian), in base64url without padding. Value = min + q × span / 65536.
Code and genome map one to one; change this file with genomeCode.ts.

For the search, a genome is a vector in [0, 1]^n: each kernel's 13 numbers
as q / 65536, kernel after kernel. The links (source, dest), the kinds of
matter and theta stay those of a template genome.
"""

import base64
import json
import math
import struct
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .constants import KERNEL_SCALE, MAX_CHANNELS, MAX_FLOW_KERNELS

VERSION = 1
# Classic Lenia codes (src/sim/classicCode.ts, classic_genome.py) start at
# this version byte.
CLASSIC_VERSION = 64

RANGES: dict[str, tuple[float, float]] = {
    "theta": (0.0, 2.0),
    "radius": (2.0, 26.0),
    "a": (0.0, 1.0),
    "b": (0.0, 1.0),
    "w": (0.01, 0.51),
    "mu": (0.0, 1.0),
    "sigma": (0.0001, 0.3001),
    "h": (0.0, 1.0),
}

KERNEL_FIELDS = (
    "radius",
    "a",
    "b",
    "w",
    "a",
    "b",
    "w",
    "a",
    "b",
    "w",
    "mu",
    "sigma",
    "h",
)
"""A kernel's 13 numbers in code order (three rings of a, b, w)."""

NUMBERS_PER_KERNEL = len(KERNEL_FIELDS)
HEADER = 5
KERNEL_BYTES = 1 + 2 * NUMBERS_PER_KERNEL

WORLDS_JSON = Path(__file__).resolve().parents[2] / "src" / "worlds.json"


@dataclass(frozen=True)
class Ring:
    a: float
    """Ring position, as a fraction of the kernel radius."""
    b: float
    """Ring height."""
    w: float
    """Ring width."""


@dataclass(frozen=True)
class Kernel:
    radius: float
    """Kernel radius in cells (D = 1 there)."""
    rings: tuple[Ring, Ring, Ring]
    mu: float
    """Growth center."""
    sigma: float
    """Growth width."""
    h: float
    """Weight of this kernel in the affinity."""
    source: int
    """Channel the kernel reads."""
    dest: int
    """Channel whose affinity it feeds."""

    def numbers(self) -> list[float]:
        """The 13 numbers, in code order."""
        rings = [value for ring in self.rings for value in (ring.a, ring.b, ring.w)]
        return [self.radius, *rings, self.mu, self.sigma, self.h]


@dataclass(frozen=True)
class Genome:
    kernels: tuple[Kernel, ...]
    channels: int
    """Kinds of matter: 2, 3 or 4."""
    theta: float = 1.0
    """Density above which matter mostly spreads instead of climbing affinity."""

    @property
    def dimensions(self) -> int:
        return len(self.kernels) * NUMBERS_PER_KERNEL


def _quantize(field: str, value: float) -> int:
    low, high = RANGES[field]
    # Math.round in the TypeScript: halves go up.
    q = math.floor((value - low) / (high - low) * 65536 + 0.5)
    return min(65535, max(0, q))


def _dequantize(field: str, q: int) -> float:
    low, high = RANGES[field]
    return low + q * (high - low) / 65536


def encode(genome: Genome) -> str:
    """The genome's code. Numbers off the grid are rounded onto it."""
    data = bytearray(
        struct.pack(
            "<BBBH",
            VERSION,
            genome.channels,
            len(genome.kernels),
            _quantize("theta", genome.theta),
        )
    )
    for kernel in genome.kernels:
        data.append(kernel.source * 4 + kernel.dest)
        for field, value in zip(KERNEL_FIELDS, kernel.numbers(), strict=True):
            data += struct.pack("<H", _quantize(field, value))
    return base64.urlsafe_b64encode(bytes(data)).decode().rstrip("=")


def decode(code: str) -> Genome:
    """The genome a code names; raises ValueError when it is not one."""
    try:
        data = base64.urlsafe_b64decode(code + "=" * (-len(code) % 4))
    except ValueError as error:
        raise ValueError("Not a genome code") from error
    if len(data) < HEADER:
        raise ValueError("Not a genome code")
    version, channels, count, theta = struct.unpack_from("<BBBH", data)
    if version >= CLASSIC_VERSION:
        raise ValueError("A classic Lenia code: read it with classic_genome.decode")
    if (
        version != VERSION
        or not 2 <= channels <= MAX_CHANNELS
        or not 1 <= count <= MAX_FLOW_KERNELS
        or len(data) != HEADER + count * KERNEL_BYTES
    ):
        raise ValueError("Not a genome code")
    kernels = []
    at = HEADER
    for _ in range(count):
        link = data[at]
        source, dest = link >> 2, link & 3
        if source >= channels or dest >= channels:
            raise ValueError("Not a genome code")
        qs = struct.unpack_from(f"<{NUMBERS_PER_KERNEL}H", data, at + 1)
        values = [_dequantize(f, q) for f, q in zip(KERNEL_FIELDS, qs, strict=True)]
        kernels.append(_kernel(values, source, dest))
        at += KERNEL_BYTES
    return Genome(tuple(kernels), channels, _dequantize("theta", theta))


def _kernel(values: list[float], source: int, dest: int) -> Kernel:
    rings = tuple(Ring(*values[1 + 3 * i : 4 + 3 * i]) for i in range(3))
    return Kernel(values[0], rings, values[10], values[11], values[12], source, dest)  # type: ignore[arg-type]


def snap(genome: Genome) -> Genome:
    """The genome rounded onto the code's grid, as the piece runs it."""
    return decode(encode(genome))


def to_vector(genome: Genome) -> np.ndarray:
    """Each kernel's numbers as q / 65536, in [0, 1)."""
    return np.array(
        [
            _quantize(field, value) / 65536
            for kernel in genome.kernels
            for field, value in zip(KERNEL_FIELDS, kernel.numbers(), strict=True)
        ]
    )


def from_vector(vector: np.ndarray, template: Genome) -> Genome:
    """A genome with the template's links, kinds of matter and theta, on the grid."""
    if len(vector) != template.dimensions:
        raise ValueError(f"{len(vector)} numbers for {template.dimensions}")
    kernels = []
    for index, kernel in enumerate(template.kernels):
        part = vector[index * NUMBERS_PER_KERNEL : (index + 1) * NUMBERS_PER_KERNEL]
        values = [
            _dequantize(field, min(65535, max(0, math.floor(x * 65536 + 0.5))))
            for field, x in zip(KERNEL_FIELDS, part, strict=True)
        ]
        kernels.append(_kernel(values, kernel.source, kernel.dest))
    return replace(template, kernels=tuple(kernels))


def random_genome(channels: int, rng: np.random.Generator) -> Genome:
    """A random genome in the Flow Lenia paper's ranges, as randomGenome draws it.

    Three self kernels per kind of matter, then one per ordered pair of
    different kinds: 8 kernels with 2 kinds, 15 with 3, 24 with 4.
    """
    if not 2 <= channels <= MAX_CHANNELS:
        raise ValueError(f"{channels} kinds of matter, from 2 to {MAX_CHANNELS}")
    links = [(c, c) for c in range(channels) for _ in range(3)]
    links += [(s, d) for s in range(channels) for d in range(channels) if s != d]
    kernels = []
    for source, dest in links:
        r = rng.uniform(0.2, 1)
        rings = tuple(
            Ring(rng.uniform(0, 1), rng.uniform(0.001, 1), rng.uniform(0.01, 0.5)) for _ in range(3)
        )
        kernels.append(
            Kernel(
                radius=max(3.0, r * KERNEL_SCALE),
                rings=rings,  # type: ignore[arg-type]
                mu=rng.uniform(0.05, 0.5),
                sigma=rng.uniform(0.001, 0.18),
                h=rng.uniform(0.01, 1),
                source=source,
                dest=dest,
            )
        )
    kernels.sort(key=lambda kernel: -kernel.radius)
    return snap(Genome(tuple(kernels), channels, 1.0))


def curated(engine: str = "flow") -> dict[str, str]:
    """The curated worlds' codes of one model, by world id, from src/worlds.json.

    A world's cast (Menagerie's creatures, which share its rule) follows it,
    as `<id>/1`, `<id>/2`… in the order worlds.json lists them.
    """
    data = json.loads(WORLDS_JSON.read_text())
    codes = {}
    for world in data["worlds"]:
        if world["engine"] != engine:
            continue
        codes[world["id"]] = world["genome"]
        for index, member in enumerate(world.get("cast", []), 1):
            codes[f"{world['id']}/{index}"] = member["genome"]
    return codes


def print_of(code: str) -> str:
    """Six characters to tell genomes apart, as genomePrint shows on the cartel."""
    value = 0x811C9DC5
    for char in code:
        value = ((value ^ ord(char)) * 0x01000193) & 0xFFFFFFFF
    return f"{value:08x}"[:6]
