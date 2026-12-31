"""uv run lenia-culture …: bench, run, resume, best."""

import argparse
import json
import time

import numpy as np
import torch

from .flow import FlowBatch, pick_device
from .genome import curated, decode, encode, print_of, random_genome
from .objectives import OBJECTIVES
from .search import RUNS, Config, Run, link, same_searches, search_key
from .seed import patches


def start_code(start: str, matter: int | None, seed: int) -> str:
    """The code a run starts from: a curated id, a code, or `random`."""
    if start == "random":
        if matter is None:
            raise SystemExit("--from random needs --matter 2, 3 or 4")
        return encode(random_genome(matter, np.random.default_rng(seed)))
    worlds = curated()
    if start in curated("classic"):
        raise SystemExit(f"{start} is a classic Lenia world: culture searches Flow genomes only")
    code = worlds.get(start, start)
    try:
        genome = decode(code)
    except ValueError as error:
        if "classic" in str(error):
            raise SystemExit(str(error)) from None
        names = ", ".join(worlds)
        raise SystemExit(f"{start!r} is neither a code nor a curated world ({names})") from None
    if matter is not None and matter != genome.channels:
        raise SystemExit(
            f"{start} has {genome.channels} kinds of matter, not {matter}: "
            "a run searches with its start's"
        )
    return code


def bench(args: argparse.Namespace) -> None:
    device = pick_device(args.device)
    rng = np.random.default_rng(1)
    genomes = [random_genome(args.matter, rng) for _ in range(args.batch)]
    batch = FlowBatch(genomes, args.size, args.size, device, compile=not args.eager)
    start = np.stack([patches(args.size, args.size, args.matter, i) for i in range(args.batch)])
    state = torch.from_numpy(start[:, : batch.channels]).to(device)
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
    print(
        f"{device}: {args.batch} worlds of {args.size}², {args.matter} kinds of matter: "
        f"{per_step * 1000:.2f} ms a step, {args.batch / per_step:.0f} world-steps a second; "
        f"mass drift {drift:.1e} after {args.steps + 20} steps"
    )


def run(args: argparse.Namespace) -> None:
    config = Config(
        start=start_code(args.start, args.matter, args.seed),
        seeds=args.seeds,
        population=args.population,
        sigma=args.sigma,
        generations=args.gens,
        device=args.device,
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
    matter = decode(config.start).channels
    print(f"{current.folder}: from {print_of(config.start)}, {matter} kinds of matter")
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
    command.add_argument("--matter", type=int, default=3, choices=(2, 3, 4))
    command.add_argument("--steps", type=int, default=200)
    command.add_argument("--eager", action="store_true", help="without torch.compile")
    command.add_argument("--device")
    command.set_defaults(handler=bench)

    command = commands.add_parser("run", help="start a search")
    command.add_argument(
        "--from",
        dest="start",
        required=True,
        help="a curated world id, a genome code, or random (with --matter)",
    )
    command.add_argument("--matter", type=int, choices=(2, 3, 4))
    command.add_argument("--gens", type=int, default=200)
    command.add_argument("--name")
    command.add_argument("--population", type=int, default=24)
    command.add_argument("--sigma", type=float, default=0.1)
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
