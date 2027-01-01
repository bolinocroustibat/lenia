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

from .genome import print_of
from .model import FLOW, Model, model_of
from .objectives import OBJECTIVES, Objective, Score

RUNS = Path(__file__).resolve().parents[1] / "runs"
FINDS = Path(__file__).resolve().parents[1] / "finds"
PIECE = "http://localhost:5173/"


def link(code: str, seed: int = 11) -> str:
    """The piece's link to a genome, in the piece's order: the long code last."""
    return f"{PIECE}#seed={seed}&genome={code}"


LEADERS = 5
"""Genomes a find keeps: the best of its generations, for `rescore`."""


def evaluate(
    genomes: Sequence,
    objective: Objective,
    seeds: Sequence[int],
    device: torch.device,
    model: Model = FLOW,
    sow: str = "pattern",
) -> list[Score]:
    """Each genome's score: its worst over the seeds, all worlds in one batch.
    Its descriptors add `seed_mean`, the mean over the seeds, which breaks
    ties (see `ranks`)."""
    worlds = [(genome, seed) for genome in genomes for seed in seeds]
    scores = score_worlds(worlds, objective, device, model, sow)
    per_genome = []
    for g in range(len(genomes)):
        mine = scores[g * len(seeds) : (g + 1) * len(seeds)]
        worst = min(mine, key=lambda score: score.fitness)
        mean = float(np.mean([score.fitness for score in mine]))
        per_genome.append(Score(worst.fitness, {**worst.descriptors, "seed_mean": mean}))
    return per_genome


def rank_key(score: Score) -> tuple[float, float]:
    """How candidates are ordered: by their worst seed, then, among equals
    (most often all at 0, before any candidate succeeds on every seed), by
    their mean over the seeds, so a search still follows what works on one."""
    return score.fitness, score.descriptors.get("seed_mean", score.fitness)


def ranks(scores: Sequence[Score]) -> list[int]:
    """Each score's place, 0 the best, for the optimizer (CMA-ES only uses
    the order of the values it is told)."""
    order = sorted(range(len(scores)), key=lambda i: rank_key(scores[i]), reverse=True)
    places = [0] * len(scores)
    for place, index in enumerate(order):
        places[index] = place
    return places


def score_worlds(
    worlds: Sequence[tuple],
    objective: Objective,
    device: torch.device,
    model: Model = FLOW,
    sow: str = "pattern",
    compile: bool = True,
) -> list[Score]:
    """Each (genome, seed) world's score, all in one batch."""
    size = objective.size
    genomes = [genome for genome, _ in worlds]
    batch = model.batch(genomes, size, size, device, compile=compile)
    # The batch holds as many components as its most kinds of matter.
    starts = [model.start(genome, size, size, seed, sow) for genome, seed in worlds]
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
    return [objective.score(s) for s in samples]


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
    sow: str | None = None
    """Classic only: "pattern" (one copy of the start's pattern) or "noise"."""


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
        self.model = model_of(self.config.start)
        self.template = template(self.config)
        self.objective: Objective = OBJECTIVES[self.config.objective]()

    @staticmethod
    def create(name: str, config: Config) -> Run:
        folder = RUNS / name
        if folder.exists():
            raise FileExistsError(f"{folder} exists: resume it, or choose another name")
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(asdict(config), indent=2))
        vector = model_of(config.start).to_vector(template(config))
        optimizer = _optimizer(vector, config.sigma, config.population, 0)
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
        model = self.model
        genomes = [model.from_vector(v, self.template) for v in vectors]
        snapped = [model.to_vector(g) for g in genomes]
        scores = evaluate(
            genomes, self.objective, self.config.seeds, device, model, self.config.sow or "pattern"
        )
        optimizer.tell(list(zip(snapped, ranks(scores), strict=True)))
        best = max(range(len(scores)), key=lambda i: rank_key(scores[i]))
        if scores[best].fitness > state.best_fitness:
            state.best_fitness = scores[best].fitness
            state.best_code = model.encode(genomes[best])
            state.best_descriptors = scores[best].descriptors
        state.generation += 1
        line = {
            "generation": state.generation,
            "matter": self.template.channels,
            "best": scores[best].fitness,
            "mean": float(np.mean([s.fitness for s in scores])),
            "descriptors": scores[best].descriptors,
            "code": model.encode(genomes[best]),
            "best_so_far": state.best_fitness,
            "population": optimizer.population_size,
            "restarts": state.restarts,
            "seconds": round(time.monotonic() - began, 1),
        }
        if optimizer.should_stop():
            # IPOP: start again, from the best so far, with twice the population.
            state.restarts += 1
            state.population *= 2
            mean = model.to_vector(model.decode(state.best_code))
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
            "model": self.model.name,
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
            "leaders": leaders(lines),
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


def template(config: Config):
    """The start's genome; without its pattern when a classic search sows noise,
    so its finds are sown with noise in the piece too."""
    genome = model_of(config.start).decode(config.start)
    if config.sow == "noise":
        genome = genome.without_pattern()
    return genome


def leaders(lines: list[dict], count: int = LEADERS) -> list[dict]:
    """The best genomes of a run's generations, best first, each code once."""
    found: dict[str, dict] = {}
    for line in lines:
        code = line["code"]
        if code not in found or line["best"] > found[code]["fitness"]:
            found[code] = {
                "generation": line["generation"],
                "fitness": line["best"],
                "print": print_of(code),
                "code": code,
            }
    return sorted(found.values(), key=lambda leader: -leader["fitness"])[:count]


def search_key(config: Config, objective: Objective) -> dict:
    """The start, the objective (with its version and protocol) and the
    search's settings (how a classic search sows, when it is one); not the
    generation count, which resume can extend."""
    key = {
        "start": config.start,
        "objective": asdict(objective),
        "seeds": list(config.seeds),
        "population": config.population,
        "sigma": config.sigma,
    }
    if config.sow is not None:
        key["sow"] = config.sow
    return key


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
