# Plan: Particle Lenia, a third engine

Status: idea, not started.

## Intent

Add worlds where matter is not a field on a grid but a cloud of particles in
continuous space, after _Particle Lenia and the energy-based formulation_
(Mordvintsev, Niklasson, Randazzo, Google Research, 2022). Each particle
feels its neighbors through a ring kernel, as in Lenia, and slides down an
energy: too few neighbors at the right distance and it moves to find more,
too close and it is pushed away. The bodies are sharp at any definition,
matter is conserved by construction (the count of particles never changes),
and the motion reads differently from Flow Lenia: grains that settle,
swirl and pulse rather than a fluid.

## The model

Particles `p_i` in the plane (one kind of matter in the article). At any
point `x`:

- perception: `U(x) = sum_i K(|x - p_i|)`, with a ring
  `K(r) = w_K exp(-((r - mu_K) / sigma_K)^2)`;
- growth: `G(u) = exp(-((u - mu_G) / sigma_G)^2)` (no `2 G - 1` here);
- repulsion: `R(x) = c_rep / 2 * sum_i max(1 - |x - p_i|, 0)^2`;
- energy: `E(x) = R(x) - G(U(x))`;
- motion: `dp_i/dt = -grad E(p_i)`, with the sums taken over the other
  particles, by explicit Euler.

The gradient is analytic:
`grad U(p_i) = sum_j K'(r_ij) (p_i - p_j) / r_ij`,
`grad E = grad R - G'(U) grad U`. The article's defaults, as remembered,
must be checked against it before use: `mu_K = 4`, `sigma_K = 1`,
`w_K = 0.022`, `mu_G = 0.6`, `sigma_G = 0.15`, `c_rep = 1`, `dt = 0.1`,
about 200 particles per creature. The kernel is negligible beyond
`mu_K + 3 sigma_K` (7 units): a cutoff for every sum.

### Several kinds of matter (phase 2)

The article has one kind. To fit the piece (palettes with 3 or 4 colors,
texts that say `[matière 2]`, rule details kernel by kernel), give each
particle a kind `c` and each kernel a source kind and a target kind, as in a
Flow genome. The energy of a particle of kind `c` is then
`E_c = R - sum_{k -> c} h_k G_k(U_k)`, where `U_k` sums kernel `k` over the
particles of its source kind. Kernels between kinds need not be symmetric
(A seeks B, B flees A): that is where chases and real motion come from, as
in "particle life" models. The article's creatures alone tend to settle into
an equilibrium (the system descends an energy), which a piece that must
keep moving cannot rely on.

## What exists already

- `Simulation` ([src/sim/simulation.ts](../../src/sim/simulation.ts)): the
  page and the renderer only know this interface. `main.ts` (`loadWorld`)
  switches engines on `world.rule.engine`.
- The renderer reads `sim.fieldTexture` through `DISPLAY_FIELD_WGSL`
  ([src/render/renderWgsl.ts](../../src/render/renderWgsl.ts)) as a
  `texture_2d<f32>`, copied into half floats. Any float format works there,
  `rgba16float` included.
- Codes: `codeEngine` ([src/sim/genomeCode.ts](../../src/sim/genomeCode.ts))
  reads the first byte, Flow below 64, classic from 64.
- `worlds.json`: `engine`, `modelLabel`, `flowIntro` / `classicIntro`; the
  rule details ([src/ui/ruleDetails.ts](../../src/ui/ruleDetails.ts)) and
  their MathML ([src/ui/math.ts](../../src/ui/math.ts)).
- `SEGMENT_WGSL` and the pointer ([src/ui/pointer.ts](../../src/ui/pointer.ts))
  give `sow(from, to, radius, amount)`.

## Design

### 1. Space and scale

Particles live in their own units (those of the article), on a torus of
`W × H` units, with the screen's aspect. One unit = `S` cells of the grid
(start at `S = 4`: a creature of radius ~10 units is ~80 cells across).
The grid exists only to draw: the definition ("Définition") then changes
the image's sharpness and the splat's cost, not the world. The torus's size
in units is set by the screen, as the grid is today; distances use the
nearest image (`d -= W * round(d / W)`).

### 2. State

- `positions`: a storage buffer of `vec2f`, at most `MAX_PARTICLES`
  (start at 8192), ping-pong, plus `kinds` (`u32`, or packed with the
  position in a `vec4f`: `xy`, kind, free).
- `count`: in a uniform; sowing appends particles up to the cap.
- `Rule`: a uniform with the kernels (`mu_K, sigma_K, w_K, mu_G, sigma_G, h`,
  source, target), `c_rep`, `dt`. Byte size exported next to the shader, as
  for the other engines.

### 3. The step (one compute pass)

All pairs, by tiles: a workgroup of 256 particles loads 256 positions into
workgroup memory, each thread accumulates `U`, `grad U` (per kernel) and
`grad R` over the tile, then the next tile. Then `p += -dt grad E`, wrapped
onto the torus, written to the other buffer. With 8192 particles that is 67
million pairs per step, a fraction of a millisecond on an M5 Pro: measure
with `timings()`. Beyond ~20 000 particles, switch to a grid of buckets
(cell = cutoff radius, sorted by a counting pass) so each particle reads
only its 9 neighboring buckets; not needed at first.

With several kernels, `U_k` and `grad U_k` must be gathered before `G_k` is
applied: up to `MAX_KERNELS` accumulators per thread (keep it small, 16 at
most, or the registers spill).

### 4. Drawing into the field

A render pass, instanced: one quad per particle, a Gaussian footprint of
radius ~`S` cells, written with additive blending into an `rgba16float`
texture at grid size (blendable without an optional feature; rgba32float
would need `float32-blendable`), in the channel of its kind. That texture is
`fieldTexture`: the scene, palettes, bloom and seasons work unchanged. A
particle near an edge is also drawn on the opposite side (the vertex shader
shifts it; instances away from the edges collapse to nothing). The
footprint's height is set so that a creature's interior reads as about 1,
like dense Lenia matter; tune it, and `exposure`, by eye.

Change the comment of `Simulation.fieldTexture` ("rgba32float"), and check
`field()` and `dump()` in the dev hooks, which decode rgba32float.

### 5. Seed and touch

- `seed(rng)`: a few creatures, each a disc of ~200 particles at random
  places, kept apart (as the classic copies are), with a little noise.
- `sow`: adds particles along the segment, of the kinds `amount` names,
  up to the cap (then nothing: conserved matter is the visitor's to fill,
  as in Flow Lenia). A compute pass appends them; the count lives on the
  CPU, which knows how many it asked for.
- `mass()`: the count per kind, without a readback.
- `needsReseed`: not needed (nothing dies out); maybe later if all
  particles end up still (an equilibrium), measured by their mean speed.
- `densityScale`: no meaning here; ignore it, as classic worlds do.

### 6. Genome and code

A third model, a third version range: Flow below 64, classic 64 to 127,
particles from 128. `codeEngine` returns `"particle"` for it. The code:
version, kinds, kernel count, `c_rep`, `dt`, particle count per kind, then
each kernel (source, target, `mu_K, sigma_K, w_K, mu_G, sigma_G, h`) on 16
bits over fixed ranges, in base64url, as `genomeCode.ts` does. One kind and
one kernel gives the article's rule, about 30 characters.
`randomParticleGenome(kinds)` draws around the article's values, for the
deck's random world (later: measure first which draws live).

### 7. Worlds, texts, panel

- `engine: "particle"` in `worlds.json`, `modelLabel.particle`
  ("Particle Lenia"), `particleIntro` (what the model does, once), and the
  steps in verbs, as the other models have them: perceive, judge, keep
  their distance, slide.
- The rule details: each kernel in a sentence, its rings drawn as now, and
  the formulas above in MathML.
- One or two curated worlds to start: the article's creature in several
  copies (one kind), then one with several kinds once phase 2 holds. Texts
  in every language, two lines, matter named `[matière n]`.
- `World.rule` gets a third variant; `main.ts` builds the engine lazily
  (no buffers until a particle world loads).

### 8. Frame budget

`main.ts` lowers the steps per frame, then coarsens cells, when frames run
long. Here coarser cells help only the drawing; the step's cost depends on
the particle count. If the step is the bottleneck, lower `SPEED` only.

## Phases

1. **One kind, the article's rule.** Engine, step, drawing, seed, dev hook
   `load()` of a hand-written genome. Check by eye that the article's
   creature forms (ring, then rotating or pulsing shapes), and that the
   step is cheap.
2. **Code and world.** Version 128, `codeEngine`, one curated world with
   its texts, rule details, link `#genome=`. Deck: not yet random.
3. **Several kinds.** Kernels between kinds, a survey (as for Flow: share of
   particles that move after 4000 steps, several seeds) to find rules that
   keep moving; curate 1 or 2.
4. **Random particle world in the deck**, if phase 3 shows a range of draws
   that mostly live.

## Costs and risks

- A third engine to keep alive (shaders, code, texts, details): the
  largest addition since classic Lenia. Phase 1 is about 400 lines.
- The article's creatures may settle and stop moving, which the piece
  cannot have; phase 3 is what makes it worth it, and it is research
  (unknown rules), not porting.
- Explicit Euler with strong repulsion can explode when particles overlap
  (a tap that sows them on top of each other): clip each step's
  displacement, and sow them with some spacing.
- The float sums are not order-independent across GPUs: same seed, same
  start, not the same history, as elsewhere in the piece.
- Culture (culture/) knows only Flow genomes; this engine stays outside it.
