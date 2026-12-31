"""Kernel weights: culture's equal buildFlowKernel's and buildClassicKernel's."""

import numpy as np
import pytest

from lenia_culture import classic_genome, genome
from lenia_culture.classic import ClassicBatch
from lenia_culture.classic import kernel_weights as classic_weights
from lenia_culture.kernels import kernel_tensors, kernel_weights

from .conftest import piece_genomes

ENTRIES = piece_genomes()
FLOW = [entry for entry in ENTRIES if entry["engine"] == "flow"]
# Menagerie's cast shares its rule: one of them is enough.
CLASSIC = [e for e in ENTRIES if e["engine"] == "classic" and "/" not in e["id"]]
SIZE = 128
"""Wide enough that no kernel wraps around the torus."""


def check(weights: np.ndarray, theirs: dict) -> None:
    """One kernel's (H, W) weights on the torus against the piece's profile."""
    footprint = theirs["footprint"]
    offsets = np.arange(-footprint, footprint + 1) % SIZE
    np.testing.assert_allclose(weights[0, offsets], theirs["row"], rtol=1e-5, atol=1e-9)
    assert float((weights.astype(np.float64) ** 2).sum()) == pytest.approx(
        theirs["squares"], rel=1e-5
    )
    reach = np.zeros((SIZE, SIZE), bool)
    reach[np.ix_(offsets, offsets)] = True
    assert not weights[~reach].any(), "weight beyond the piece's footprint"


@pytest.mark.parametrize("entry", FLOW, ids=[e["id"] for e in FLOW])
def test_flow_kernels(entry, device):
    world = genome.decode(entry["code"])
    weights = kernel_weights(kernel_tensors([world], device), SIZE, SIZE)[0].numpy()
    for kernel, theirs in zip(weights, entry["kernels"], strict=True):
        check(kernel, theirs)


@pytest.mark.parametrize("entry", CLASSIC, ids=[e["id"] for e in CLASSIC])
def test_classic_kernels(entry, device):
    found = classic_genome.decode(entry["code"])
    weights = classic_weights([found], SIZE, SIZE, device)[0].numpy()
    for kernel, theirs in zip(weights, entry["kernels"], strict=True):
        check(kernel, theirs)


@pytest.mark.parametrize("entry", CLASSIC, ids=[e["id"] for e in CLASSIC])
def test_classic_weights_per_channel(entry, device):
    """Each kernel's weight in the growth, scaled to sum 1 per channel."""
    found = classic_genome.decode(entry["code"])
    batch = ClassicBatch([found], SIZE, SIZE, device, compile=False)
    ours = batch.weight[0, : len(found.kernels), 0, 0].numpy()
    np.testing.assert_allclose(ours, entry["weights"], rtol=1e-6)
