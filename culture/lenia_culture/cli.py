"""uv run lenia-culture …: bench, run, resume, best."""

import argparse
import json
import time

import numpy as np
import torch

from . import classic_genome, genome
from .flow import pick_device
from .genome import curated, print_of
from .model import CLASSIC, FLOW, model_of
from .objectives import OBJECTIVES
from .search import RUNS, Config, Run, link, same_searches, search_key


def start_code(start: str, matter: int | None, seed: int, classic: bool = False) -> str:
    """The code a run starts from: a curated id (Flow or classic), a code, or
    `random` (a classic rule with --classic)."""
    rng = np.random.default_rng(seed)
    if start == "random":
        if classic:
            if matter not in (1, 2, 3):
                raise SystemExit("--from random --classic needs --matter 1, 2 or 3")
            return classic_genome.encode(classic_genome.random_genome(matter, rng))
        if matter not in (2, 3, 4):
            raise SystemExit("--from random needs --matter 2, 3 or 4")
        return genome.encode(genome.random_genome(matter, rng))
    worlds = {**curated(), **curated("classic")}
    code = worlds.get(start, start)
    try:
        world = model_of(code).decode(code)
    except ValueError:
        names = ", ".join(worlds)
        raise SystemExit(f"{start!r} is neither a code nor a curated world ({names})") from None
    if matter is not None and matter != world.channels:
        raise SystemExit(
            f"{start} has {world.channels} kinds of matter, not {matter}: "
            "a run searches with its start's"
        )
    return code


def bench(args: argparse.Namespace) -> None:
    device = pick_device(args.device)
    rng = np.random.default_rng(1)
    model = CLASSIC if args.classic else FLOW
    draw = classic_genome.random_genome if args.classic else genome.random_genome
    genomes = [draw(args.matter, rng) for _ in range(args.batch)]
    batch = model.batch(genomes, args.size, args.size, device, compile=not args.eager)
    seeds = list(range(args.batch))
    starts = [model.start(g, args.size, args.size, s, "noise") for g, s in zip(genomes, seeds)]
    state = torch.from_numpy(np.stack(starts)[:, : batch.channels]).to(device)
    mass = float(state.sum())

    def sync() -> None:
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(20):
            state = batch.step(state)
        sync()
        began = time.perf_counter()
        for _ in range(args.steps):
            state = batch.step(state)
        sync()
    seconds = time.perf_counter() - began
    per_step = seconds / args.steps
    drift = abs(float(state.sum()) - mass) / mass
    # Classic matter is not conserved: its drift says nothing of the step.
    conserved = "" if args.classic else f"; mass drift {drift:.1e} after {args.steps + 20} steps"
    print(
        f"{device}: {args.batch} {model.name} worlds of {args.size}², "
        f"{args.matter} kinds of matter: {per_step * 1000:.2f} ms a step, "
        f"{args.batch / per_step:.0f} world-steps a second{conserved}"
    )


def run(args: argparse.Namespace) -> None:
    code = start_code(args.start, args.matter, args.seed, args.classic)
    model = model_of(code)
    if model is FLOW and args.sow:
        raise SystemExit("--sow is for classic searches: a Flow world is always sown with noise")
    sow = None
    if model is CLASSIC:
        has_pattern = classic_genome.decode(code).pattern is not None
        sow = args.sow or ("pattern" if has_pattern else "noise")
        if sow == "pattern" and not has_pattern:
            raise SystemExit("--sow pattern needs a start with a pattern")
    # Classic creatures are fragile: around a living one, 33 to 42 % of
    # candidates live at 0.01, 12 to 17 % at 0.03 (Aquarium swarm, since
    # dropped from the worlds, and Hydrogeminium natans).
    sigma = args.sigma if args.sigma is not None else 0.01 if model is CLASSIC else 0.1
    config = Config(
        start=code,
        seeds=args.seeds,
        population=args.population,
        sigma=sigma,
        generations=args.gens,
        device=args.device,
        sow=sow,
    )
    key = search_key(config, OBJECTIVES[config.objective]())
    done = same_searches(key)
    if done and not args.again:
        lines = "\n".join(
            f"  {find['name']}: {find['generations']} generations, "
            f"best {find['best']['fitness']:.2e} ({find['best']['print']})"
            for find in done
        )
        raise SystemExit(
            f"This search was run already (finds/):\n{lines}\n"
            "Resume it, or change the start, --seeds, --population or --sigma "
            "(or pass --again to run it anew)."
        )
    name = args.name or f"{args.start}-{time.strftime('%Y%m%d-%H%M%S')}"
    current = Run.create(name, config)
    matter = current.template.channels
    sown = {"pattern": ", sown with its pattern", "noise": ", sown with noise"}.get(sow or "", "")
    print(
        f"{current.folder}: {model.name}, from {print_of(config.start)}, "
        f"{matter} kinds of matter{sown}"
    )
    current.run(pick_device(config.device))


def resume(args: argparse.Namespace) -> None:
    current = Run(RUNS / args.name if not args.name.startswith(("/", ".")) else args.name)
    print(
        f"{current.folder}: generation {current.state.generation} of {current.config.generations}"
    )
    current.run(pick_device(args.device or current.config.device))


def best(args: argparse.Namespace) -> None:
    current = Run(RUNS / args.name if not args.name.startswith(("/", ".")) else args.name)
    state = current.state
    if not state.best_code:
        raise SystemExit("no generation scored yet")
    print(f"fitness {state.best_fitness:.4f}, genome {print_of(state.best_code)}")
    print(json.dumps(state.best_descriptors, indent=2))
    print(state.best_code)
    print(link(state.best_code))
    print(f"written to {current.write_find()}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="lenia-culture", description=__doc__)
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("bench", help="time a batch of worlds")
    command.add_argument("--batch", type=int, default=72)
    command.add_argument("--size", type=int, default=192)
    command.add_argument("--matter", type=int, default=3, choices=(1, 2, 3, 4))
    command.add_argument("--classic", action="store_true", help="random classic rules")
    command.add_argument("--steps", type=int, default=200)
    command.add_argument("--eager", action="store_true", help="without torch.compile")
    command.add_argument("--device")
    command.set_defaults(handler=bench)

    command = commands.add_parser("run", help="start a search")
    command.add_argument(
        "--from",
        dest="start",
        required=True,
        help="a curated world id (menagerie/1 to /5: its cast), a genome code (Flow or "
        "classic), or random (with --matter)",
    )
    command.add_argument("--matter", type=int, choices=(1, 2, 3, 4))
    command.add_argument(
        "--classic", action="store_true", help="with --from random: a classic Lenia rule"
    )
    command.add_argument(
        "--sow",
        choices=("pattern", "noise"),
        help="classic only: start from the genome's pattern (the default when it has one) "
        "or from noise",
    )
    command.add_argument("--gens", type=int, default=200)
    command.add_argument("--name")
    command.add_argument("--population", type=int, default=24)
    command.add_argument(
        "--sigma", type=float, help="the search's step: 0.1 for Flow, 0.01 for classic"
    )
    command.add_argument(
        "--seeds",
        type=lambda text: [int(s) for s in text.split(",")],
        default=[11, 22, 33],
    )
    command.add_argument("--seed", type=int, default=1, help="draws a random start")
    command.add_argument(
        "--again", action="store_true", help="run a search that finds/ already holds"
    )
    command.add_argument("--device")
    command.set_defaults(handler=run)

    command = commands.add_parser("resume", help="go on with a stopped search")
    command.add_argument("name", help="the run's name, or its folder")
    command.add_argument("--device")
    command.set_defaults(handler=resume)

    command = commands.add_parser(
        "best", help="the best genome of a run and its link; (re)writes its finds/ file"
    )
    command.add_argument("name", help="the run's name, or its folder")
    command.set_defaults(handler=best)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
