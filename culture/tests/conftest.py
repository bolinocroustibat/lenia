"""Fixtures written by the piece: tests/fixtures/genomes.json
(`bun culture/tools/dump_genomes.ts`) and tests/fixtures/fields/*.json.gz
(`bun culture/tools/dump_fields.ts`)."""

import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def piece_genomes() -> list[dict]:
    return json.loads((FIXTURES / "genomes.json").read_text())


@pytest.fixture(scope="session")
def device():
    """The CPU: slower than MPS, but its sums are reproducible."""
    import torch

    return torch.device("cpu")
