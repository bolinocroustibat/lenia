# Plan: culture, a tool that grows creatures, starting with gliders

Status: part 1 built (`culture/`) and corrected after a first test run
(see "What the test run taught"); part 2: parity tests built (2026-12-31:
codes, kernels and the step match the piece, see AGENTS.md), noise
measured and `rescore` built; a generation timed (Flow 142 s, classic 48
to 52 s); gliders dropped as the goal (2026-12-31: speed does not make a
find interesting) for division and pulsation, both objectives built and
calibrated (see AGENTS.md), a first run of each (division done,
pulsation done), their finds curated on 2027-01-01 (Proliferation, 0f0c24,
and Heartbeat, 0863fe); classic Lenia (below, "Classic creatures") built
(2026-12-31), no campaign yet; division with several kinds of matter
to search (below). The piece's side is done: Flow and classic
rules are genome codes (see below).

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
  URL `#seed=11&genome=<code>` opens any genome, and the rule details end
  with the code and a copy button.
- Dev hooks (`window.lenia`, [src/main.ts](../../src/main.ts)):
  `load(id | code | genome, seed?)`, `steps(n)`, `field()`, and
  `dump(steps, seed = 11, size = 64)`, which runs the loaded world, Flow
  or classic, on its own grid and returns `{ code, seed, steps, field0,
  fieldN }` (fields as base64 rgba32float), for the parity fixtures.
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
- every run writes its summary to `culture/finds/<name>.json`, kept in git
  (search, best genome and link, curve), and `run` refuses a search
  already there;
- the start is the piece's (one patch per 4500 cells, on a 192² torus),
  and the objective follows every body and scores the best track (speed²,
  stabilities, visibility, duration): see "What the test run taught" below.

### What the test run taught

A first short run (8 generations of 24 genomes × 3 seeds, from Pollen, on
the first design: one central patch, 128², the heaviest body followed)
found nothing: best speed 0.0003 to 0.005 cells a step. Looking at why:
- **One patch is not the piece's start.** Alone, Pollen's patch closes into
  a still ring (3 cells in 2000 steps). Its movers are born where kinds of
  matter meet: with 15 patches on 256², they appear within 1000 steps.
- **Pollen's near-gliders are specks**: mass ~9, 0.09 to 0.14 cells a step,
  shed by a big body; the big bodies (mass 100 to 1000) drift at 0.004 to
  0.02. Following the heaviest body could never see them: every body must
  be tracked.
- **Speed must outweigh size.** With speed × visibility, a blob of mass 359
  drifting at 0.010 beat Pollen's specks at 0.055; with speed², the curated
  worlds score 3 to 75 times the random genomes tried, Necklaces (0.024,
  mass 108) and Pollen (0.091, mass 9) first. The visibility term
  (mass / (mass + 50)) is a guess at what shows on screen: tune it if finds
  are too small to see.
- **Scores are noisy.** `scatter_add` sums in a varying order on the GPU
  and the dynamics amplify it: Pollen's worst seed measured 0.036 then 0.091
  cells a step. A genome's score is its worst of 3 seeds, so one unlucky
  seed sinks it; CMA-ES tolerates that, but the best of a run must be scored
  again (several times, more seeds) before it is believed, and `best`
  could keep the few best rather than one. The run from Tandems showed it:
  its best, 117998, scored 23e-4 on its worst seed in the search, and 0.1e-4
  to 1e-4 on seeds 22 and 66 when scored again, while seeds 11, 33 and 55
  gave the fastest bodies yet (0.13 to 0.14 cells a step). Searching with 5
  seeds (5/3 the time) would make such luck rarer.
- **Cost.** 192² holds 8 patches with room to travel, but a step of 72
  worlds takes 46 to 48 ms (12 to 22 ms at 128²): ~2.5 min a generation
  (from the bench, not yet timed in a run), ~200 generations a night. 160²
  is a middle ground if that is too slow.
- The first run says nothing about CMA-ES itself (its measure was blind):
  whether `sigma` suits a start like Pollen is still to see.

### 2. Parity, then the first run: parity built

- Parity, built (2026-12-31): `tests/test_genome.py` (every curated code,
  Flow, classic and Menagerie's cast, decodes to the numbers TS decodes and
  encodes back to itself; vector ↔ code round trips), `test_kernels.py`
  (Flow and classic kernel weights against `buildFlowKernel` and
  `buildClassicKernel`, the classic weights per channel against
  `kernelWeights`) and `test_step.py` (from `lenia.dump()`'s fixtures, one
  step to 1e-5 on CPU, MPS and compiled; after 100 steps classic fields to
  1e-3, Flow mass per kind and histograms; Flow mass held over 500
  steps). Fixtures from `culture/tools/dump_genomes.ts` and
  `dump_fields.ts`; measured margins in AGENTS.md. The parity the plan
  feared (rounding, `torch.roll` against `wrapNear`, FFT differences)
  holds on Apple Metal: a find that fails in the piece will fail through
  chaos, not through a different physics.
- Time a real generation at 192² (the bench says ~2.5 min) and note it in
  AGENTS.md.
- Noise, measured (2026-12-31, `rescore curated tandems-1`, seeds 11 to 66,
  3 repeats, `finds/rescores/noise-2026-12-31.json`):
  - classic scores do not vary: the three repeats give the same number
    (no `scatter_add` in its step). Only seeds change them.
  - Flow scores do: the same genome on the same seed varies by a median
    factor of 2.4 from one repeat to the next, more than 11 one time in
    ten; the worst of 6 seeds, by 2.4 too (up to 11). One measure cannot
    tell apart two genomes within a factor of about 3.
  - The search's seeds are a training set. Seeds 44 to 66 sink genomes
    that 11 to 33 rated well: Crystals by 8, Strangers by 6, Tandems by 3.
    117998 dies on seed 44 in all three repeats (score 0), and on 11 to 33
    it scores 4.4e-4, not the 23e-4 that won its search: that was luck.
    No leader of the run from Tandems beats Tandems on 6 seeds (3.1e-4,
    the best Flow world, Pollen next at 2.7e-4): that run found nothing.
  - Classic gliders (Hydrogeminium, Catenopteryx) score 0.15, 500 times
    the best Flow world: Flow has no glider yet.
    So a find is judged by `rescore` (its worst of 6 seeds, its mean over
    repeats), never by its search's score. If searches keep overfitting
    their 3 seeds, drawing new seeds each generation is the next lever (not
    built: it makes scores of two generations incomparable).
- First campaign, one run per number of kinds of matter, overnight each
  (or side by side on a rented GPU): from Strangers (2), Necklaces (3, the
  liveliest 3-kind world) and Pollen (4), then from random genomes of each
  count. Each run logs its number of kinds of matter, so `best` can compare
  the best glider found with 2, 3 and 4.

## Classic creatures

The piece writes classic Lenia rules as genome codes too
(src/sim/classicCode.ts: version 64 and up, the rule, then optionally the
pattern its creature starts from). Culture grows classic creatures too
(built 2026-12-31, see AGENTS.md): the classic step in PyTorch
(classic.py), the code in classic_genome.py, and the glider objective,
which needs no change. Two differences with Flow:
- the search must find the rule **and** a pattern: start from noise and
  keep what emerges (Chan's way: `--sow noise`), or keep the start's
  pattern and evolve the rule around it (`--sow pattern`, the default
  when the start has one). Evolving the pattern itself, or saving the
  body that emerged from noise as the find's pattern, is not built;
- no conserved mass to judge stability by: a creature is stable when its
  mass holds by itself.

Single-channel classic Lenia is well explored (Chan's hundreds of species,
the Flowers team's automated searches). Multichannel rules, 2 or 3 kinds
of matter with 8 to 15 kernels, are where a find would be new. The
Aquarium worlds this campaign was to start from left the piece for
Menagerie (rule 5N7KKM: 3 channels, 15 kernels, R = 24). Its genome is
the rule alone, and sown with noise (`--from menagerie`) it dies within 20
steps (seeds 11, 22, 33, 192²): a search from there would score 0
everywhere. A first campaign would start instead from its swimmers with
their patterns (`--from menagerie/2`, a limus, and `menagerie/3`, a gyrans;
`/1` is a lithos, `/4` a tardus, `/5` an egg: the cast's order in
worlds.json; a limus keeps its mass over 300 steps), then from random 2-
and 3-kind rules sown with noise. Its creatures run at zoom 0.7 in the
piece and zoom 1 in culture, as a link opens them.

## Division with several kinds of matter: to do

The first division run started from Colony, one kind of matter, and a run
keeps its start's count: its finds have one kind. The pulsation find
(0863fe, from a limus) has Menagerie's three. Searches to run for
division with 2 to 4 kinds, each with its catch:
- From Menagerie's creatures (3 kinds, classic; `--from menagerie/2`, a
  limus, or `/3`, a gyrans, `--objective division`; the rule alone, sown
  with noise, dies within 20 steps). All of them scored 0 at calibration,
  and so did 240 variants around them (sigma 0.01 and 0.05, 2027-01-01,
  `finds/rescores/menagerie-division-probe.json`; at 0.05 most die or
  flood). Around Heartbeat, 2 of 48 split on one seed: the start to use,
  with the search's tie-break by mean (see AGENTS.md). Started as
  `heartbeat-division-2` (division version 2), stopped at generation 9:
  best 0.21 (6106fb, 2 splits on its worst seed), not yet looked at in
  the piece; `resume heartbeat-division-2` goes on (about 55 s a
  generation).
- From random classic rules with 2 or 3 kinds (`random --classic --matter
  n`, sown with noise): most of them die or flood (from noise, 2 and 4 of
  48 lived with 2 and 3 kinds), so many candidates score 0.
- From Flow worlds (2 to 4 kinds): matter is conserved, so halves cannot
  grow back to their parent's mass, and the division objective rates Flow
  splits 0 to 0.5 (Necklaces up to 1.5). Tandems divides, into smaller
  halves. Needs a variant of the objective that does not ask halves to
  grow back (likeness and shape only, or halves that grow back by
  gathering the spread-out matter around them).

The pulsation find swims too (0.56 cells a step on seed 22, by the glider
objective, which loses its track on seeds 11 and 33: it reads about 2
bodies). Whether its pulse drives its swim (its speed read against the
cycle's phase) is to measure.

## Cost and risks

- The port is about 1 to 2 days with its parity tests, and must follow any
  later change to the WGSL physics or to the code's layout.
- A glider found in PyTorch may not glide in WebGPU (float rounding,
  `torch.roll` against `wrapNear`, FFT differences): every find goes
  through the verification below, and some will fail.
- MPS speed: 46 to 48 ms a step for 72 worlds of 192²; if that is too
  slow, the same code runs on a rented CUDA GPU.
- The glider measure can be gamed (a body that spreads slowly drifts its
  centroid too, a big blob drifts a little): the shape and mass terms,
  speed², and looking at each find are there for that.
- Gliders as small as Pollen's specks (mass ~9) may score well and hardly
  show in the piece.
- The code's ranges bound the search (radius 2 to 26 cells, `mu` 0 to 1,
  `sigma` 0.0001 to 0.3001…); widening one needs a new code version.

## How to test

1. `cd culture && uv run pytest` and `uv run ruff check`, all green.
2. `bun run check` and `bun run build` pass.
3. `uv run lenia-culture run --from pollen --gens 3` finishes; a second run
   killed halfway goes on with `resume`; the log's speeds are those of
   Pollen's specks (0.04 to 0.14 cells a step), not ~0.001.
4. Open the best code's link in `bun run dev` at full definition with
   seeds 11, 22 and 33 for 4000 steps, and look at it: it still glides in
   WebGPU. Only a genome that passes gets a name, a text and an entry in
   worlds.json.
