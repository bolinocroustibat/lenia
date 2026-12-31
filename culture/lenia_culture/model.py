"""The two models a search can run, chosen by the start code's version byte.

Flow codes are below 64, classic ones 64 and up, as in the piece: each model
reads and writes its codes, maps a genome to and from the search vector,
runs a batch and sows a world's start.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from . import classic_genome, genome
from .classic import ClassicBatch
from .classic import start as classic_start
from .flow import FlowBatch
from .seed import patches


@dataclass(frozen=True)
class Model:
    name: str
    """"flow" or "classic", as worlds.json names the engine."""
    decode: Callable[[str], Any]
    encode: Callable[[Any], str]
    to_vector: Callable[[Any], np.ndarray]
    from_vector: Callable[[np.ndarray, Any], Any]
    batch: Callable[..., Any]
    """(genomes, height, width, device, compile=True) -> a batch with .channels and .step."""
    start: Callable[[Any, int, int, int, str], np.ndarray]
    """(genome, height, width, seed, sow) -> a (4, H, W) start."""


def _flow_start(g: genome.Genome, height: int, width: int, seed: int, sow: str) -> np.ndarray:
    return patches(height, width, g.channels, seed)


FLOW = Model(
    "flow",
    genome.decode,
    genome.encode,
    genome.to_vector,
    genome.from_vector,
    FlowBatch,
    _flow_start,
)
CLASSIC = Model(
    "classic",
    classic_genome.decode,
    classic_genome.encode,
    classic_genome.to_vector,
    classic_genome.from_vector,
    ClassicBatch,
    classic_start,
)


def model_of(code: str) -> Model:
    return CLASSIC if classic_genome.is_classic(code) else FLOW


def first_states(
    model: Model,
    genomes: Sequence[Any],
    seeds: Sequence[int],
    size: int,
    channels: int,
    sow: str,
    device: torch.device,
) -> torch.Tensor:
    """Each genome's start from each seed, (len(genomes) × len(seeds), channels, size, size)."""
    starts = [model.start(g, size, size, seed, sow) for g in genomes for seed in seeds]
    return torch.from_numpy(np.stack(starts)[:, :channels]).to(device)
