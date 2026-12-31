"""Codes: culture reads and writes them exactly as the piece does."""

import base64

import numpy as np
import pytest

from lenia_culture import classic_genome, genome
from lenia_culture.model import model_of

from .conftest import piece_genomes

ENTRIES = piece_genomes()
FLOW = [entry for entry in ENTRIES if entry["engine"] == "flow"]
CLASSIC = [entry for entry in ENTRIES if entry["engine"] == "classic"]


def ids(entries: list[dict]) -> list[str]:
    return [entry["id"] for entry in entries]


def test_fixture_holds_every_curated_code():
    codes = {**genome.curated(), **genome.curated("classic")}
    assert {entry["id"]: entry["code"] for entry in ENTRIES} == codes


@pytest.mark.parametrize("entry", ENTRIES, ids=ids(ENTRIES))
def test_print_and_model(entry):
    assert genome.print_of(entry["code"]) == entry["print"]
    assert model_of(entry["code"]).name == entry["engine"]


@pytest.mark.parametrize("entry", FLOW, ids=ids(FLOW))
def test_flow_code(entry):
    world = genome.decode(entry["code"])
    assert world.channels == entry["channels"]
    assert world.theta == pytest.approx(entry["theta"], abs=1e-12)
    assert len(world.kernels) == len(entry["kernels"])
    for kernel, theirs in zip(world.kernels, entry["kernels"], strict=True):
        assert (kernel.source, kernel.dest) == (theirs["source"], theirs["dest"])
        rings = [value for ring in theirs["rings"] for value in (ring["a"], ring["b"], ring["w"])]
        numbers = [theirs["radius"], *rings, theirs["mu"], theirs["sigma"], theirs["h"]]
        np.testing.assert_allclose(kernel.numbers(), numbers, rtol=0, atol=1e-12)
    assert entry["encoded"] == entry["code"]
    assert genome.encode(world) == entry["code"]


@pytest.mark.parametrize("entry", CLASSIC, ids=ids(CLASSIC))
def test_classic_code(entry):
    found = classic_genome.decode(entry["code"])
    assert found.dt == pytest.approx(entry["dt"], abs=1e-12)
    assert found.radius == pytest.approx(entry["radius"], abs=1e-12)
    assert len(found.kernels) == len(entry["kernels"])
    for kernel, theirs in zip(found.kernels, entry["kernels"], strict=True):
        assert (kernel.source, kernel.dest) == (theirs["source"], theirs["dest"])
        ours = [kernel.mu, kernel.sigma, kernel.weight, kernel.size, *kernel.peaks]
        expected = [theirs["mu"], theirs["sigma"], theirs["weight"], theirs["size"]]
        np.testing.assert_allclose(ours, expected + theirs["peaks"], rtol=0, atol=1e-12)
    pattern = entry.get("pattern")  # absent when the code has none
    if pattern is None:
        assert found.pattern is None
    else:
        assert (found.pattern.width, found.pattern.height) == (pattern["width"], pattern["height"])
        for layer, theirs in zip(found.pattern.layers, pattern["layers"], strict=True):
            assert layer.channel == theirs["channel"]
            cells = np.frombuffer(base64.b64decode(theirs["cells"]), np.uint8)
            ours = np.round(layer.cells * 255).astype(np.uint8).ravel()
            np.testing.assert_array_equal(ours, cells)
    assert entry["encoded"] == entry["code"]
    assert classic_genome.encode(found) == entry["code"]


@pytest.mark.parametrize("entry", ENTRIES, ids=ids(ENTRIES))
def test_vector_round_trip(entry):
    model = model_of(entry["code"])
    found = model.decode(entry["code"])
    vector = model.to_vector(found)
    assert np.all((vector >= 0) & (vector < 1))
    assert model.encode(model.from_vector(vector, found)) == entry["code"]


@pytest.mark.parametrize("matter", [2, 3, 4])
def test_random_flow_genome_is_on_the_grid(matter):
    world = genome.random_genome(matter, np.random.default_rng(matter))
    assert len(world.kernels) == {2: 8, 3: 15, 4: 24}[matter]
    assert genome.decode(genome.encode(world)) == world


@pytest.mark.parametrize("matter", [1, 2, 3])
def test_random_classic_genome_is_on_the_grid(matter):
    found = classic_genome.random_genome(matter, np.random.default_rng(matter))
    assert classic_genome.encode(classic_genome.decode(classic_genome.encode(found))) == (
        classic_genome.encode(found)
    )


def test_codes_refuse_the_other_model():
    flow = genome.curated()["pollen"]
    classic = genome.curated("classic")["colony"]
    with pytest.raises(ValueError):
        genome.decode(classic)
    with pytest.raises(ValueError):
        classic_genome.decode(flow)
    with pytest.raises(ValueError):
        genome.decode("not a code")
