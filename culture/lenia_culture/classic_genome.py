"""Classic Lenia genomes and their code, exactly as src/sim/classicCode.ts writes them.

A classic genome is a rule (dt, a base radius in cells, up to 16 kernels,
each reading one channel and feeding one, with polynomial rings) and,
optionally, the pattern its creature starts from. Its code: version 64,
kernel count, flags (bit 0: a pattern follows), dt and radius (u16); per
kernel source × 4 + dest (u8), ring count (u8, 1 to 4), then size, mu, sigma,
weight and each ring's peak (u16, little-endian); then the pattern: width,
height and layer count (u8), each layer's channel (u8), and the cells row by
row on 8 bits (value × 255), a 0 followed by the count of zeros it stands for
(1 to 255). base64url without padding. Value = min + q × span / 65536, as in
Flow codes. Change this file with classicCode.ts.

For the search, a classic genome is a vector in [0, 1]^n: dt, then each
kernel's size, mu, sigma, weight and peaks, as q / 65536. The radius, the
links, the ring counts and the pattern stay those of a template genome.
"""

import base64
import math
import struct
from dataclasses import dataclass, replace

import numpy as np

from .constants import CLASSIC_CHANNELS, MAX_CLASSIC_KERNELS, MAX_RINGS

VERSION = 64

RANGES: dict[str, tuple[float, float]] = {
    "dt": (0.0, 1.0),
    "radius": (0.0, 64.0),
    "size": (0.0, 2.0),
    "mu": (0.0, 1.0),
    "sigma": (0.0, 0.5),
    "weight": (0.0, 8.0),
    "peak": (0.0, 1.0),
}

HEADER = 7
HAS_PATTERN = 1


@dataclass(frozen=True)
class ClassicKernel:
    source: int
    """Channel the kernel reads (0 to 2)."""
    dest: int
    """Channel it adds growth to."""
    mu: float
    """Growth center."""
    sigma: float
    """Growth width."""
    weight: float
    """Raw weight; weights into one channel are scaled to sum 1."""
    size: float
    """Radius as a fraction of the rule's radius."""
    peaks: tuple[float, ...]
    """Heights of the kernel's polynomial rings, inside to out (1 to 4)."""


@dataclass(frozen=True)
class Layer:
    channel: int
    cells: np.ndarray
    """(height, width) values in 0..1, on 8 bits."""


@dataclass(frozen=True)
class Pattern:
    width: int
    height: int
    layers: tuple[Layer, ...]


@dataclass(frozen=True)
class ClassicGenome:
    dt: float
    radius: float
    """Base kernel radius in cells."""
    kernels: tuple[ClassicKernel, ...]
    pattern: Pattern | None = None

    @property
    def channels(self) -> int:
        """Kinds of matter the rule touches."""
        return len({c for k in self.kernels for c in (k.source, k.dest)})

    @property
    def live(self) -> tuple[int, ...]:
        """Channels the rule writes, in order."""
        return tuple(sorted({k.dest for k in self.kernels}))

    @property
    def dimensions(self) -> int:
        return 1 + sum(4 + len(k.peaks) for k in self.kernels)

    def without_pattern(self) -> ClassicGenome:
        return replace(self, pattern=None)


def _quantize(field: str, value: float) -> int:
    low, high = RANGES[field]
    # Math.round in the TypeScript: halves go up.
    q = math.floor((value - low) / (high - low) * 65536 + 0.5)
    return min(65535, max(0, q))


def _dequantize(field: str, q: int) -> float:
    low, high = RANGES[field]
    return low + q * (high - low) / 65536


def is_classic(code: str) -> bool:
    """True when a genome code is a classic one (its version byte is 64 or more)."""
    try:
        head = base64.urlsafe_b64decode(code[:4] + "=" * (-len(code[:4]) % 4))
    except ValueError:
        return False
    return len(head) > 0 and head[0] >= VERSION


def encode(genome: ClassicGenome) -> str:
    """The genome's code. Numbers off the grid are rounded onto it."""
    data = bytearray(
        [VERSION, len(genome.kernels), HAS_PATTERN if genome.pattern is not None else 0]
    )

    def put(field: str, value: float) -> None:
        data.extend(struct.pack("<H", _quantize(field, value)))

    put("dt", genome.dt)
    put("radius", genome.radius)
    for kernel in genome.kernels:
        data.extend([kernel.source * 4 + kernel.dest, len(kernel.peaks)])
        put("size", kernel.size)
        put("mu", kernel.mu)
        put("sigma", kernel.sigma)
        put("weight", kernel.weight)
        for peak in kernel.peaks:
            put("peak", peak)
    pattern = genome.pattern
    if pattern is not None:
        data.extend([pattern.width, pattern.height, len(pattern.layers)])
        data.extend(layer.channel for layer in pattern.layers)
        zeros = 0
        for layer in pattern.layers:
            # Math.round, as in the TypeScript.
            values = np.clip(np.floor(layer.cells.ravel() * 255 + 0.5), 0, 255).astype(int)
            for value in values:
                if value > 0:
                    if zeros:
                        data.extend([0, zeros])
                        zeros = 0
                    data.append(int(value))
                else:
                    zeros += 1
                    if zeros == 255:
                        data.extend([0, zeros])
                        zeros = 0
        if zeros:
            data.extend([0, zeros])
    return base64.urlsafe_b64encode(bytes(data)).decode().rstrip("=")


def decode(code: str) -> ClassicGenome:
    """The genome a classic code names; raises ValueError when it is not one."""
    try:
        data = base64.urlsafe_b64decode(code + "=" * (-len(code) % 4))
    except ValueError as error:
        raise ValueError("Not a classic genome code") from error
    fail = ValueError("Not a classic genome code")
    if len(data) < HEADER:
        raise fail
    version, count, flags = data[0], data[1], data[2]
    if version != VERSION or not 1 <= count <= MAX_CLASSIC_KERNELS or flags & ~HAS_PATTERN:
        raise fail
    at = 3

    def byte() -> int:
        nonlocal at
        if at >= len(data):
            raise fail
        at += 1
        return data[at - 1]

    def take(field: str) -> float:
        nonlocal at
        if at + 2 > len(data):
            raise fail
        (q,) = struct.unpack_from("<H", data, at)
        at += 2
        return _dequantize(field, q)

    dt = take("dt")
    radius = take("radius")
    kernels = []
    for _ in range(count):
        link, rings = byte(), byte()
        source, dest = link >> 2, link & 3
        if source >= CLASSIC_CHANNELS or dest >= CLASSIC_CHANNELS or not 1 <= rings <= MAX_RINGS:
            raise fail
        size, mu, sigma, weight = take("size"), take("mu"), take("sigma"), take("weight")
        peaks = tuple(take("peak") for _ in range(rings))
        kernels.append(ClassicKernel(source, dest, mu, sigma, weight, size, peaks))
    if not flags & HAS_PATTERN:
        if at != len(data):
            raise fail
        return ClassicGenome(dt, radius, tuple(kernels))
    width, height, layer_count = byte(), byte(), byte()
    if width < 1 or height < 1 or not 1 <= layer_count <= CLASSIC_CHANNELS:
        raise fail
    channels = [byte() for _ in range(layer_count)]
    if any(channel >= CLASSIC_CHANNELS for channel in channels):
        raise fail
    cells = np.zeros(width * height * layer_count, np.float32)
    index = 0
    while at < len(data):
        value = byte()
        if value > 0:
            if index >= len(cells):
                raise fail
            cells[index] = value / 255
            index += 1
            continue
        zeros = byte()
        if zeros < 1 or index + zeros > len(cells):
            raise fail
        index += zeros
    if index != len(cells):
        raise fail
    area = width * height
    layers = tuple(
        Layer(channel, cells[i * area : (i + 1) * area].reshape(height, width))
        for i, channel in enumerate(channels)
    )
    return ClassicGenome(dt, radius, tuple(kernels), Pattern(width, height, layers))


def snap(genome: ClassicGenome) -> ClassicGenome:
    """The genome rounded onto the code's grid, as the piece runs it."""
    return decode(encode(genome))


def _fields(genome: ClassicGenome) -> list[tuple[str, float]]:
    """The searched numbers, in vector order."""
    out = [("dt", genome.dt)]
    for k in genome.kernels:
        out += [("size", k.size), ("mu", k.mu), ("sigma", k.sigma), ("weight", k.weight)]
        out += [("peak", peak) for peak in k.peaks]
    return out


def to_vector(genome: ClassicGenome) -> np.ndarray:
    """dt, then each kernel's size, mu, sigma, weight and peaks, as q / 65536."""
    return np.array([_quantize(field, value) / 65536 for field, value in _fields(genome)])


def from_vector(vector: np.ndarray, template: ClassicGenome) -> ClassicGenome:
    """A genome with the template's radius, links, ring counts and pattern, on the grid."""
    if len(vector) != template.dimensions:
        raise ValueError(f"{len(vector)} numbers for {template.dimensions}")
    fields = [field for field, _ in _fields(template)]
    values = [
        _dequantize(field, min(65535, max(0, math.floor(x * 65536 + 0.5))))
        for field, x in zip(fields, vector, strict=True)
    ]
    dt, at, kernels = values[0], 1, []
    for kernel in template.kernels:
        size, mu, sigma, weight = values[at : at + 4]
        peaks = tuple(values[at + 4 : at + 4 + len(kernel.peaks)])
        at += 4 + len(kernel.peaks)
        kernels.append(replace(kernel, size=size, mu=mu, sigma=sigma, weight=weight, peaks=peaks))
    return replace(template, dt=dt, kernels=tuple(kernels))


RANDOM_RADIUS = 13.0
"""Base radius of a random rule, in cells: Chan's creatures run 10 to 18."""


def random_genome(channels: int, rng: np.random.Generator) -> ClassicGenome:
    """A random multichannel rule, drawn in the ranges of Chan's catalogs.

    Three self kernels per kind of matter, then one per ordered pair of
    different kinds: 3 kernels with 1 kind, 8 with 2 and 15 with 3, as in his
    Aquarium creatures. sigma is drawn as a share of mu (0.15 to 0.45), as
    his creatures have it. No pattern: such a world is sown with noise.
    """
    if not 1 <= channels <= CLASSIC_CHANNELS:
        raise ValueError(f"{channels} kinds of matter, from 1 to {CLASSIC_CHANNELS}")
    links = [(c, c) for c in range(channels) for _ in range(3)]
    links += [(s, d) for s in range(channels) for d in range(channels) if s != d]
    kernels = []
    for source, dest in links:
        rings = int(rng.choice([1, 1, 2, 2, 3]))
        peaks = rng.uniform(0, 1, rings)
        peaks[rng.integers(rings)] = 1.0
        mu = rng.uniform(0.1, 0.5)
        kernels.append(
            ClassicKernel(
                source=source,
                dest=dest,
                mu=mu,
                sigma=mu * rng.uniform(0.15, 0.45),
                weight=rng.uniform(0.1, 1),
                size=rng.uniform(0.5, 1),
                peaks=tuple(float(p) for p in peaks),
            )
        )
    return snap(ClassicGenome(float(rng.uniform(0.1, 0.2)), RANDOM_RADIUS, tuple(kernels)))
