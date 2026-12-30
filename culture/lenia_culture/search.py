"""The search: sep-CMA-ES over genome vectors, scored by an objective.

A run lives in runs/<name>/: config.json (what it searches for and how),
state.pkl (the optimizer and the best so far, rewritten each generation, so a
run stopped by a sleep or a crash resumes where it was) and log.jsonl (one
line per generation).
"""

import json
import pickle
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from cmaes import SepCMA
from tqdm import tqdm

from .flow import FlowBatch
from .genome import Genome, decode, encode, from_vector, print_of, to_vector
from .objectives import OBJECTIVES, Objective, Score
from .seed import patches

RUNS = Path(__file__).resolve().parents[1] / "runs"


def evaluate(
    genomes: Sequence[Genome],
    objective: Objective,
    seeds: Sequence[int],
    device: torch.device,
) -> list[Score]:
    """Each genome's score: its worst over the seeds, all worlds in one batch."""
    size = objective.size
    worlds = [genome for genome in genomes for _ in seeds]
    batch = FlowBatch(worlds, size, size, device)
    starts = [patches(size, size, genome.channels, seed) for genome in genomes for seed in seeds]
    # The batch holds as many components as its most kinds of matter.
    state = torch.from_numpy(np.stack(starts)[:, : batch.channels]).to(device)
    samples: list[list] = [[] for _ in worlds]
    total = objective.warmup + objective.steps
    with torch.no_grad():
        for step in tqdm(range(total + 1), desc="steps", unit="step", leave=False, disable=None):
            if step >= objective.warmup and (step - objective.warmup) % objective.every == 0:
                fields = state.cpu().numpy()
                for index, world in enumerate(fields):
                    samples[index].append(objective.measure(world))
            if step < total:
                state = batch.step(state)
    scores = [objective.score(s) for s in samples]
    per_genome = []
    for g in range(len(genomes)):
        mine = scores[g * len(seeds) : (g + 1) * len(seeds)]
        per_genome.append(min(mine, key=lambda score: score.fitness))
    return per_genome


@dataclass
class Config:
    start: str
    """The starting genome's code."""
    objective: str = "glider"
    seeds: list[int] = field(default_factory=lambda: [11, 22, 33])
    population: int = 24
    sigma: float = 0.1
    generations: int = 200
    device: str | None = None


@dataclass
class State:
    optimizer: SepCMA
    generation: int = 0
    population: int = 24
    restarts: int = 0
    best_fitness: float = -1.0
    best_code: str = ""
    best_descriptors: dict = field(default_factory=dict)


class Run:
    """A search, saved in its folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.config = Config(**json.loads((folder / "config.json").read_text()))
        self.state: State = pickle.loads((folder / "state.pkl").read_bytes())
        self.template = decode(self.config.start)
        self.objective: Objective = OBJECTIVES[self.config.objective]()

    @staticmethod
    def create(name: str, config: Config) -> Run:
        folder = RUNS / name
        if folder.exists():
            raise FileExistsError(f"{folder} exists: resume it, or choose another name")
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(asdict(config), indent=2))
        template = decode(config.start)
        optimizer = _optimizer(to_vector(template), config.sigma, config.population, 0)
        state = State(optimizer=optimizer, population=config.population)
        (folder / "state.pkl").write_bytes(pickle.dumps(state))
        return Run(folder)

    def save(self) -> None:
        temporary = self.folder / "state.pkl.tmp"
        temporary.write_bytes(pickle.dumps(self.state))
        temporary.replace(self.folder / "state.pkl")

    def generation(self, device: torch.device) -> dict:
        """Ask, score, tell, log and save one generation."""
        began = time.monotonic()
        state = self.state
        optimizer = state.optimizer
        vectors = [optimizer.ask() for _ in range(optimizer.population_size)]
        # Snap each candidate onto the code's grid: what is scored is a code.
        genomes = [from_vector(v, self.template) for v in vectors]
        snapped = [to_vector(g) for g in genomes]
        scores = evaluate(genomes, self.objective, self.config.seeds, device)
        optimizer.tell([(v, -s.fitness) for v, s in zip(snapped, scores, strict=True)])
        best = max(range(len(scores)), key=lambda i: scores[i].fitness)
        if scores[best].fitness > state.best_fitness:
            state.best_fitness = scores[best].fitness
            state.best_code = encode(genomes[best])
            state.best_descriptors = scores[best].descriptors
        state.generation += 1
        line = {
            "generation": state.generation,
            "matter": self.template.channels,
            "best": scores[best].fitness,
            "mean": float(np.mean([s.fitness for s in scores])),
            "descriptors": scores[best].descriptors,
            "code": encode(genomes[best]),
            "best_so_far": state.best_fitness,
            "population": optimizer.population_size,
            "restarts": state.restarts,
            "seconds": round(time.monotonic() - began, 1),
        }
        if optimizer.should_stop():
            # IPOP: start again, from the best so far, with twice the population.
            state.restarts += 1
            state.population *= 2
            mean = to_vector(decode(state.best_code))
            state.optimizer = _optimizer(mean, self.config.sigma, state.population, state.restarts)
        with (self.folder / "log.jsonl").open("a") as log:
            log.write(json.dumps(line) + "\n")
        self.save()
        return line

    def run(self, device: torch.device) -> None:
        """Generations until the configured count, with a progress bar (in a
        terminal only) and a line per generation."""
        with tqdm(
            total=self.config.generations,
            initial=self.state.generation,
            desc="generations",
            unit="gen",
            disable=None,
        ) as bar:
            while self.state.generation < self.config.generations:
                line = self.generation(device)
                bar.update(1)
                bar.set_postfix(best=f"{line['best_so_far']:.4f}")
                tqdm.write(
                    f"gen {line['generation']:4d}  best {line['best']:.4f}  "
                    f"mean {line['mean']:.4f}  so far {line['best_so_far']:.4f} "
                    f"({print_of(self.state.best_code)})  {line['seconds']} s"
                )


def _optimizer(mean: np.ndarray, sigma: float, population: int, seed: int) -> SepCMA:
    bounds = np.tile([0.0, 1.0], (len(mean), 1))
    return SepCMA(
        mean=np.clip(mean, 0, 1),
        sigma=sigma,
        bounds=bounds,
        population_size=population,
        seed=seed,
    )
