"""The step: culture's PyTorch step against the piece's WebGPU one.

The fixtures (tests/fixtures/fields/, `bun culture/tools/dump_fields.ts`)
hold a world's 64 × 64 start, sown by the piece, and its field one step and
100 steps later, from the WebGPU engine. When they were written, one step
matched to 3e-6 in every world; after 100 steps classic fields still
matched to 1e-4, while Flow fields had drifted apart (chaotically: Pollen
by 1.3 in places), their mass per kind of matter and their histogram
still alike.
"""

import base64
import gzip
import json

import numpy as np
import pytest
import torch

from lenia_culture import genome
from lenia_culture.model import model_of

from .conftest import FIXTURES

FILES = sorted((FIXTURES / "fields").glob("*.json.gz"))
DEVICES = ["cpu", *(["mps"] if torch.backends.mps.is_available() else [])]
BINS = np.linspace(0, 1, 11)


def load(path) -> dict:
    data = json.loads(gzip.decompress(path.read_bytes()))
    size = data["size"]
    for key in ("field0", "field1", "field100"):
        cells = np.frombuffer(base64.b64decode(data[key]), np.float32)
        data[key] = cells.reshape(size, size, 4).transpose(2, 0, 1)
    return data


def run(
    data: dict, steps: int, device: torch.device, compile: bool = False
) -> tuple[np.ndarray, int]:
    model = model_of(data["code"])
    size = data["size"]
    batch = model.batch([model.decode(data["code"])], size, size, device, compile=compile)
    state = torch.from_numpy(data["field0"][None, : batch.channels].copy()).to(device)
    with torch.no_grad():
        for _ in range(steps):
            state = batch.step(state)
    return state[0].cpu().numpy(), batch.channels


@pytest.fixture(params=FILES, ids=[path.name.split(".")[0] for path in FILES])
def fixture(request) -> dict:
    return load(request.param)


@pytest.fixture(params=DEVICES)
def any_device(request) -> torch.device:
    return torch.device(request.param)


def test_fixtures_are_there():
    names = {path.name for path in FILES}
    assert {"pollen.json.gz", "colony.json.gz"} <= names


def test_one_step(fixture, any_device):
    ours, channels = run(fixture, 1, any_device)
    theirs = fixture["field1"][:channels]
    assert np.abs(theirs - fixture["field0"][:channels]).max() > 0.01, "the piece did not move"
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-5)
    # The piece keeps the components a world does not use at 0.
    assert not fixture["field1"][channels:].any()


def test_hundred_steps(fixture, any_device):
    ours, channels = run(fixture, 100, any_device)
    theirs = fixture["field100"][:channels]
    if model_of(fixture["code"]).name == "classic":
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-3)
        return
    # Flow fields part ways within 100 steps; what they hold stays alike.
    np.testing.assert_allclose(ours.sum(axis=(1, 2)), theirs.sum(axis=(1, 2)), rtol=1e-4)
    cells = ours[0].size
    for c in range(channels):
        found = np.histogram(np.clip(ours[c], 0, 1), BINS)[0]
        expected = np.histogram(np.clip(theirs[c], 0, 1), BINS)[0]
        assert np.abs(found - expected).max() <= 0.02 * cells, (c, found, expected)


@pytest.mark.parametrize("world", ["pollen", "strangers"])
def test_flow_conserves_matter(world, device):
    """Total matter per kind holds over 500 steps, to float32 rounding."""
    data = load(FIXTURES / "fields" / f"{world}.json.gz")
    assert data["code"] == genome.curated()[world]
    start = data["field0"].sum(axis=(1, 2))
    ours, channels = run(data, 500, device)
    np.testing.assert_allclose(ours.sum(axis=(1, 2)), start[:channels], rtol=1e-4)


@pytest.mark.parametrize("name", ["pollen", "colony"])
def test_compiled_step(name):
    """The step searches run, compiled with torch.compile, on their device."""
    data = load(FIXTURES / "fields" / f"{name}.json.gz")
    ours, channels = run(data, 1, torch.device(DEVICES[-1]), compile=True)
    np.testing.assert_allclose(ours, data["field1"][:channels], rtol=0, atol=1e-5)
