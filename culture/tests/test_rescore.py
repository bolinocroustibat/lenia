"""rescore and the leaders a find keeps."""

import numpy as np
import torch

from lenia_culture.genome import curated
from lenia_culture.objectives import Glider
from lenia_culture.rescore import entry, rescore, table
from lenia_culture.search import leaders


def test_leaders_keep_each_code_once_best_first():
    lines = [
        {"generation": 1, "best": 0.1, "code": "a"},
        {"generation": 2, "best": 0.3, "code": "b"},
        {"generation": 3, "best": 0.2, "code": "a"},
        {"generation": 4, "best": 0.05, "code": "c"},
    ]
    found = leaders(lines, count=2)
    assert [(x["code"], x["generation"], x["fitness"]) for x in found] == [
        ("b", 2, 0.3),
        ("a", 3, 0.2),
    ]


def test_rescore_shapes():
    """Two genomes of two models, 2 seeds, 2 repeats, on a small, short torus."""
    entries = [
        entry("strangers", curated()["strangers"]),
        entry("colony", curated("classic")["colony"]),
    ]
    assert [e.sow for e in entries] == ["noise", "pattern"]
    objective = Glider(size=64, warmup=10, steps=20, every=10)
    results = rescore(entries, objective, [11, 22], 2, torch.device("cpu"), compile=False)
    assert [r["label"] for r in results] == ["strangers", "colony"]
    for result in results:
        assert [s["seed"] for s in result["seeds"]] == [11, 22]
        scores = np.array([s["fitness"] for s in result["seeds"]])  # (seeds, repeats)
        assert scores.shape == (2, 2)
        assert result["worst"]["min"] == scores.min(axis=0).min()
        assert result["worst"]["min"] <= result["worst"]["mean"] <= result["worst"]["max"]
    assert "colony" in table(results)
