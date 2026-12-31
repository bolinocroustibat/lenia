"""Scoring genomes again, on more seeds and several times, to see their noise.

A search scores a genome once, on its worst of 3 seeds, and the GPU's sums
vary from run to run: a genome can win its search by luck (117998 did).
`rescore` runs each genome on more seeds, `repeats` times each, and keeps
every score: per seed, and the worst of the seeds per repeat, which is what
a search would have seen. It writes them to finds/rescores/<name>.json.
"""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import groupby

import numpy as np
import torch
from tqdm import tqdm

from . import classic_genome
from .genome import print_of
from .model import CLASSIC, model_of
from .objectives import Objective
from .search import FINDS, link, score_worlds

RESCORES = FINDS / "rescores"
BATCH = 72
"""Worlds a batch holds at most: a search's 24 genomes × 3 seeds."""


@dataclass(frozen=True)
class Entry:
    label: str
    """Where the genome comes from: a world id, or a run and its rank."""
    code: str
    sow: str
    """How it is sown: "pattern" or "noise" (classic only; Flow ignores it)."""


def entry(label: str, code: str, sow: str | None = None) -> Entry:
    """A genome to score, sown as its search sowed it, else with its pattern
    when it has one."""
    if sow is None:
        has_pattern = model_of(code) is CLASSIC and classic_genome.decode(code).pattern
        sow = "pattern" if has_pattern else "noise"
    return Entry(label, code, sow)


def rescore(
    entries: list[Entry],
    objective: Objective,
    seeds: list[int],
    repeats: int,
    device: torch.device,
    compile: bool = True,
) -> list[dict]:
    """Every entry's scores, each seed `repeats` times, in batches of at most
    BATCH worlds of one model and one sowing."""
    worlds = [
        (index, repeat, seed)
        for index in range(len(entries))
        for repeat in range(repeats)
        for seed in seeds
    ]

    def kind(world: tuple) -> tuple[str, str]:
        found = entries[world[0]]
        return model_of(found.code).name, found.sow

    fitness = np.zeros((len(entries), repeats, len(seeds)))
    traits: dict[tuple[int, int, int], dict[str, float]] = {}
    chunks = []
    for _, group in groupby(sorted(worlds, key=kind), key=kind):
        group = list(group)
        chunks += [group[at : at + BATCH] for at in range(0, len(group), BATCH)]
    for number, chunk in enumerate(tqdm(chunks, desc="batches", unit="batch", disable=None), 1):
        # A line per batch, for logs too (the bar shows only in a terminal).
        tqdm.write(f"batch {number} of {len(chunks)}: {len(chunk)} worlds")
        first = entries[chunk[0][0]]
        model = model_of(first.code)
        genomes = {index: model.decode(entries[index].code) for index, _, _ in chunk}
        pairs = [(genomes[index], seed) for index, _, seed in chunk]
        scores = score_worlds(pairs, objective, device, model, first.sow, compile)
        for (index, repeat, seed), score in zip(chunk, scores, strict=True):
            at = (index, repeat, seeds.index(seed))
            fitness[at] = score.fitness
            traits[at] = score.descriptors
    return [
        summary(
            found,
            seeds,
            fitness[i],
            [[traits[(i, r, s)] for r in range(repeats)] for s in range(len(seeds))],
        )
        for i, found in enumerate(entries)
    ]


def _mean_traits(per_repeat: list[dict[str, float]]) -> dict[str, float]:
    """Each trait's mean over the repeats that report it (the objective's
    descriptors: speed and size for gliders, splits for division…)."""
    keys = sorted({key for traits in per_repeat for key in traits})
    return {
        key: float(np.mean([traits[key] for traits in per_repeat if key in traits])) for key in keys
    }


def summary(
    found: Entry, seeds: list[int], fitness: np.ndarray, traits: list[list[dict[str, float]]]
) -> dict:
    """One genome's scores, fitness (repeats, seeds): the worst of the seeds
    per repeat (a search's measure), and per seed its scores and the mean of
    its traits (traits: per seed, per repeat)."""
    worst = fitness.min(axis=1)
    return {
        "label": found.label,
        "print": print_of(found.code),
        "sow": found.sow,
        "worst": {
            "mean": float(worst.mean()),
            "min": float(worst.min()),
            "max": float(worst.max()),
        },
        "median": float(np.median(fitness)),
        "seeds": [
            {
                "seed": seed,
                "fitness": [float(value) for value in fitness[:, s]],
                "traits": _mean_traits(traits[s]),
            }
            for s, seed in enumerate(seeds)
        ],
        "code": found.code,
        "link": link(found.code),
    }


def write(
    name: str, objective: Objective, seeds: list[int], repeats: int, results: list[dict]
) -> str:
    RESCORES.mkdir(parents=True, exist_ok=True)
    path = RESCORES / f"{name}.json"
    data = {
        "name": name,
        "updated": datetime.now(UTC).isoformat(timespec="seconds"),
        "objective": asdict(objective),  # type: ignore[call-overload]
        "seeds": seeds,
        "repeats": repeats,
        "genomes": results,
    }
    path.write_text(json.dumps(data, indent=2) + "\n")
    return str(path)


def table(results: list[dict]) -> str:
    """One line per genome, best first by its mean worst score."""
    head = f"{'genome':<22} {'print':<7} {'worst of seeds':>27}   {'median':>8}  per seed"
    lines = [head]
    for result in sorted(results, key=lambda r: -r["worst"]["mean"]):
        worst = result["worst"]
        speeds = " ".join(f"{np.mean(s['fitness']):.1e}" for s in result["seeds"])
        lines.append(
            f"{result['label']:<22} {result['print']:<7} "
            f"{worst['mean']:8.2e} ({worst['min']:8.2e}–{worst['max']:8.2e}) "
            f"{result['median']:8.2e}  {speeds}"
        )
    return "\n".join(lines)
