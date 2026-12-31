"""The search: sep-CMA-ES over genome vectors, scored by an objective.

A run lives in runs/<name>/: config.json (what it searches for and how),
state.pkl (the optimizer and the best so far, rewritten each generation, so a
run stopped by a sleep or a crash resumes where it was) and log.jsonl (one
line per generation). Its summary goes to finds/<name>.json, rewritten each
generation and kept in git: what was searched, the best genome, its link and
the curve of scores, so a run can be read, started again from its best code,
and not run twice.
"""

import json
import pickle
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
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
FINDS = Path(__file__).resolve().parents[1] / "finds"
PIECE = "http://localhost:5173/"


def link(code: str, seed: int = 11) -> str:
    """The piece's link to a genome, in the piece's order: the long code last."""
    return f"{PIECE}#seed={seed}&genome={code}"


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
        self.write_find()
        return line

    def search(self) -> dict:
        """What makes two runs the same search."""
        return search_key(self.config, self.objective)

    def write_find(self) -> Path:
        """Write finds/<name>.json: the run's summary, for git."""
        state = self.state
        log = self.folder / "log.jsonl"
        lines = [json.loads(text) for text in log.read_text().splitlines()] if log.exists() else []
        find = {
            "name": self.folder.name,
            "updated": datetime.now(UTC).isoformat(timespec="seconds"),
            "search": self.search(),
            "matter": self.template.channels,
            "start_print": print_of(self.config.start),
            "generations": state.generation,
            "of": self.config.generations,
            "restarts": state.restarts,
            "best": {
                "fitness": state.best_fitness,
                "print": print_of(state.best_code) if state.best_code else "",
                "descriptors": state.best_descriptors,
                "code": state.best_code,
                "link": link(state.best_code) if state.best_code else "",
            },
            "curve": [
                {
                    "generation": line["generation"],
                    "best": line["best"],
                    "mean": line["mean"],
                    "speed": line["descriptors"].get("speed", 0.0),
                    "size": line["descriptors"].get("size", 0.0),
                    "seconds": line["seconds"],
                }
                for line in lines
            ],
        }
        FINDS.mkdir(exist_ok=True)
        path = FINDS / f"{self.folder.name}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(find, indent=2) + "\n")
        temporary.replace(path)
        return path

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


def search_key(config: Config, objective: Objective) -> dict:
    """The start, the objective (with its version and protocol) and the
    search's settings; not the generation count, which resume can extend."""
    return {
        "start": config.start,
        "objective": asdict(objective),
        "seeds": list(config.seeds),
        "population": config.population,
        "sigma": config.sigma,
    }


def same_searches(key: dict) -> list[dict]:
    """The finds in finds/ that ran this search."""
    found = []
    for path in sorted(FINDS.glob("*.json")):
        find = json.loads(path.read_text())
        if find.get("search") == key:
            found.append(find)
    return found


def _optimizer(mean: np.ndarray, sigma: float, population: int, seed: int) -> SepCMA:
    bounds = np.tile([0.0, 1.0], (len(mean), 1))
    return SepCMA(
        mean=np.clip(mean, 0, 1),
        sigma=sigma,
        bounds=bounds,
        population_size=population,
        seed=seed,
    )
