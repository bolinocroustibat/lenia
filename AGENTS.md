# AGENTS.md

Notes for working in this repo. Keep them accurate; delete anything that stops being true.

## What this is

An art piece: a standalone TypeScript / WebGL2 **Flow Lenia** world that runs
by itself, with a minimal UI (speed, new world, pause). The
field lives in RGBA32F textures: RGB = three kinds of matter. It advances with
a ping-pong step.

## Tooling

This folder uses **Bun** and **Biome**, not the generic Python workflow.
- `bun install`
- `bun run dev` (Vite dev server)
- `bun run build` (Vite production build; this is the source-of-truth gate)
- `bun run check` (Biome format + lint, writes fixes)

Do not use `uv` or `python` here.

## Known noise

`tsc --noEmit` reports errors like `addBinding` / `addButton` / `refresh`
"does not exist on type 'Pane'". This is a `typescript@7.0.2` (native-port
preview) type-resolution issue with tweakpane, not a real bug.
Trust `bun run build`, which passes.

## The simulation (Flow Lenia)

Code: [src/sim/flow.ts](src/sim/flow.ts), shaders in [src/sim/flowGlsl.ts](src/sim/flowGlsl.ts).
One step = three passes:
1. `AFFINITY_FRAG`: `U[dest] = sum_k h_k * G_k(K_k * A[source])`, with Gaussian
   growth `2 exp(-((u - mu)/sigma)^2 / 2) - 1`. Kernels are packed 4 per RGBA
   layer of a `TEXTURE_2D_ARRAY` (always `MAX_FLOW_KERNELS / 4` layers), sorted by
   size, and each layer loops over its own footprint (`u_reach`).
2. `FLOW_FRAG`: unnormalized Sobel. `F_c = (1 - a_c) grad U_c - a_c grad A_sum`,
   `a_c = clip((A_c / theta)^2, 0, 1)`. Writes the displacement `dt * F` (clipped to
   `REINTEGRATION_RADIUS - SPREAD`) to two RGBA32F targets with MRT. The pointer
   stir is added here.
3. `REINTEGRATE_FRAG`: reintegration tracking. Total matter per channel is
   conserved exactly; do not add clipping.

Perf notes: neighbors wrap through the REPEAT sampler (`texture()`), not integer
`%`. Per-tap integer modulo made the affinity pass ~3× slower. Cost scales
with cells × kernel radius², so `TARGET_CELLS` ([src/main.ts](src/main.ts)) and
`KERNEL_SCALE` ([src/sim/genome.ts](src/sim/genome.ts)) are the main levers.
`main.ts` lowers steps per frame, then coarsens cells, when frames run long.

## Worlds

- A world is one integer seed. `generateWorld` ([src/sim/genome.ts](src/sim/genome.ts))
  draws 15 kernels with a mulberry32 PRNG, in the parameter ranges of the
  Flow Lenia paper. Changing the draw order or the ranges changes every seed,
  and the curated list would then need a new survey.
- Curated seeds and their names: [src/sim/worlds.ts](src/sim/worlds.ts).
- Initial matter: [src/sim/seed.ts](src/sim/seed.ts), seeded from the world seed.

## Rendering

[src/render/](src/render/): `display.ts` (scene + composite), `bloom.ts`,
`palettes.ts` (the one ambiance, `PHOSPHORE`), and `renderGlsl.ts`. Colors are sRGB hex in the palette, converted to
linear; the composite converts back. The `ink` value mixes the additive light
mode (0) with the subtractive ink mode (1).

Dithering is the last step of `COMPOSITE_FRAG`, after the grain (which then
helps it). Every `DitherMode` is a threshold map in [0, 1), and
`floor(x * (levels - 1) + threshold) / (levels - 1)` keeps the mean tone.
`ditherScale` is in CSS pixels, so `display.ts` converts it with the canvas
pixel ratio. The Bayer pattern wraps its cell modulo 8 before `bayer2`, which
squares y: without that, float precision breaks the pattern past ~1000 px.

## Seasons

[src/cycles.ts](src/cycles.ts): a loop of four seasons (hold 70 s, fade 30 s)
plus a slow breath of the exposure. Each season scales the ambiance (exposure,
trail, bloom, core, vignette) and two simulation levers. `tempo` multiplies
steps per frame (time only, no change to the physics). `density` multiplies the
world's `theta` through `FlowSimulation.densityScale`. Keep `density` near 1:
the curated worlds were surveyed at `theta = 1`.

## Plans

Ideas for later, not started, are in [docs/plans/](docs/plans/). Update their
status line, or delete the file, when one gets built.

## Dev hooks

In dev only, `window.lenia` exposes `load(seed)`, `steps(n)`, `mass()`,
`preview(look)` (show another `Ambiance`, for tuning), `season(i)` (jump to a
season), `cycle`, `params` and `sim`,
for scripted surveys of seeds.
