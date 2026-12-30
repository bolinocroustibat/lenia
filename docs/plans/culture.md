# Plan: culture, a tool that grows creatures, starting with gliders

Status: part 1 built (`culture/`, untested against the piece beyond its
genome codes and kernel weights); part 2, parity tests and the first
campaign, not started. The piece's side is done: Flow rules are genome
codes (see below).

## Intent

Grow creatures instead of drawing them at random: **culture**, as in a
culture of bacteria, a dish where the wanted ones are selected and bred. It
optimizes a score today (gliders) and may explore for variety later, so it
is not named after one method. Every Flow creature
so far came from surveying random draws (the old rule numbers 1 to 400, then
1 to 200 with 2 and 4 kinds of matter). No true glider was found (0.1 to
0.5 cells per step, mass and shape kept); the best are the near-gliders of
Pollen and Caravans (old rules 103 and 21, 4 kinds, ~0.1 and ~0.085 cells
per step). The first goal is **gliders**; the objective is a pluggable
piece, so other goals (liveliness, variety, size…) can be chosen later.

## What exists already

- A Flow rule is its **genome**, every kernel's numbers in the clear
  (`FlowWorld`, [src/sim/genome.ts](../../src/sim/genome.ts)): per kernel
  its radius, three rings `a, b, w`, `mu`, `sigma`, `h`, its source and
  dest; 13 numbers per kernel, so 104 dimensions with 2 kinds, 195 with 3,
  312 with 4.
- The genome travels as a **code**
  ([src/sim/genomeCode.ts](../../src/sim/genomeCode.ts)): a version byte,
  kinds of matter, kernel count, then every number on 16 bits over a fixed
  range, in base64url. Code and genome map one to one, and the piece rounds
  any genome onto that grid before running it. This is the exchange format
  between the piece and culture: worlds.json entries hold codes, a
  URL `#genome=<code>&seed=11` opens any genome, and the rule details end
  with the code and a copy button.
- Dev hooks (`window.lenia`, [src/main.ts](../../src/main.ts)):
  `load(id | code | genome, seed?)`, `steps(n)`, `field()`, and
  `dump(steps, seed = 11)`, which runs the loaded Flow world on its own
  64 × 64 grid and returns `{ world, seed, steps, field0, fieldN }` (fields
  as base64 rgba32float), for the parity fixture.
- The physics, in [src/sim/flowWgsl.ts](../../src/sim/flowWgsl.ts):
  FFT affinity with Gaussian growth, unnormalized Sobel flow,
  reintegration tracking (`FLOW_DT 0.2`, `SPREAD 0.65`,
  `REINTEGRATION_RADIUS 5`, kernel cutoff 1.25).

## Stack: Python, in `culture/`

Two stacks were weighed: the piece's own WebGPU engine driven from Bun by a
headless Chrome, or a Python port. The browser keeps the exact physics, but
small grids are bound by the cost of launching passes, one world at a
time: about 2 s per creature (3 seeds × 3000 steps at 128²). Python runs a
whole population in one batch (10 to 100 times more evaluations on a CUDA
GPU, several times more on the M5 Pro, to be measured), has ready search
libraries for later goals, and resumes easily after a sleep. Its cost: a
second implementation of the physics to keep in step with the WGSL, and
every find re-checked in WebGPU.
- `culture/`, a uv project (Python 3.14): **PyTorch** (MPS on the Mac, CUDA
  unchanged on a rented GPU), **cmaes** (sep-CMA-ES, ask/tell, picklable
  state), numpy, scipy (`ndimage.label`), pytest, ruff. PyTorch rather than
  JAX: jax-metal is unreliable on macOS. pyribs (MAP-Elites, CMA-ME) plugs
  into the same evaluator later.
- AGENTS.md gets a scoped exception ("`culture/` is Python with uv; the rest
  of the repo stays Bun and Biome") and a Culture section.

## Design

### 1. `culture/lenia_culture/` (Python): built

Genome codes, kernels, the batched Flow step, the start, bodies, the
glider objective, sep-CMA-ES with resumable runs, and the CLI (`bench`,
`run`, `resume`, `best`): see the Culture section of
[AGENTS.md](../../AGENTS.md). Departures from the design above:
- the reintegration scatters to 3 × 3 cells instead of gathering with rolls
  over 11 × 11 (same sums, far faster), and the step is compiled with
  `torch.compile`;
- a first short run (8 generations from Pollen) found nothing, and showed
  why: one central patch only closes into a still ring, and Pollen's
  near-gliders are specks of mass ~9 that following the heaviest body never
  saw. The start is now the piece's (one patch per 4500 cells, on a 192²
  torus, ~2.5 min a generation), and the objective follows every body and
  scores the best track (speed², stabilities, visibility, duration);
- scores are noisy: GPU sums in a varying order, amplified by the
  dynamics, so a genome scores differently twice.

### 2. Parity, then the first run: not started

- `tests/test_genome.py`: every curated code decodes to the numbers TS
  decodes (a fixture written by `bun culture/tools/dump_genomes.ts`), and
  encodes back to the same code; vector ↔ code round trips.
- `tests/test_kernels.py`: kernel weights equal `buildFlowKernel`'s (same
  fixture script).
- `tests/test_flow.py`: mass conserved to ~1e-5 over 500 steps; from the
  64 × 64 fixture of `lenia.dump()` (Pollen), one step matches the WebGPU
  field to ~1e-5, and after 100 steps the total mass per channel and the
  histogram of matter match (the fields themselves drift apart,
  chaotically).
- `bench` on the M5 Pro, batch 72 at 128²: the real seconds per
  generation, noted in AGENTS.md with the other perf notes.
- First campaign, one run per number of kinds of matter, overnight each
  (or side by side on a rented GPU): from Strangers (2), Necklaces (3, the
  liveliest 3-kind world) and Pollen (4), then from random genomes of each
  count. Each run logs its number of kinds of matter, so `best` can compare
  the best glider found with 2, 3 and 4.

## Cost and risks

- The port is about 1 to 2 days with its parity tests, and must follow any
  later change to the WGSL physics or to the code's layout.
- A glider found in PyTorch may not glide in WebGPU (float rounding,
  `torch.roll` against `wrapNear`, FFT differences): every find goes
  through the verification below, and some will fail.
- MPS speed is unmeasured; if it disappoints, the same code runs on a
  rented CUDA GPU.
- The glider measure can be gamed (a body that spreads slowly drifts its
  centroid too): the shape and mass terms, and looking at each find, are
  there for that.
- The code's ranges bound the search (radius 2 to 26 cells, `mu` 0 to 1,
  `sigma` 0.0001 to 0.3001…); widening one needs a new code version.

## How to test

1. `cd culture && uv run pytest` and `uv run ruff check`, all green.
2. `bun run check` and `bun run build` pass.
3. `uv run lenia-culture run --from pollen --gens 3` finishes; a second run
   killed halfway goes on with `resume`; the log shows Pollen's fitness
   near the survey's ~0.1 cells per step.
4. Open the best code's link in `bun run dev` at full definition with
   seeds 11, 22 and 33 for 4000 steps, and look at it: it still glides in
   WebGPU. Only a genome that passes gets a name, a text and an entry in
   worlds.json.
