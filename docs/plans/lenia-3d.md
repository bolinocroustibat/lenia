# Plan: Lenia in 3D

Status: idea, not started.

## Intent

Add worlds where matter fills a volume instead of a plane: classic Lenia in
3D first (Bert Chan's 3D creatures), shown with a true shaded rendering
(lit surfaces, depth, soft shadows) under a slowly orbiting camera. They
join the curated worlds and come up in the deck like the others. Flow Lenia
in 3D may follow, later.

## What exists already

- `Fft2D` ([src/gpu/fft.ts](../../src/gpu/fft.ts)) transforms lines given
  by `stride`, `lineStride` and `signalStride`. A 3D transform is three
  passes: rows (x); columns (y), each z-plane taken as a signal of its own
  (`signalStride = W·H`); then depth (z), `stride = W·H`, lines 1 apart.
  The FFT's WGSL should not need to change.
- `FftConvolution` ([src/gpu/convolution.ts](../../src/gpu/convolution.ts)):
  pack, kernel spectra and multiply are per-cell passes; they take a depth.
- `Simulation` ([src/sim/simulation.ts](../../src/sim/simulation.ts)):
  `main.ts` already switches engine when a world loads (Flow / classic).
- `ClassicSimulation` ([src/sim/classic.ts](../../src/sim/classic.ts)),
  `buildClassicKernel` ([src/sim/classicRule.ts](../../src/sim/classicRule.ts)),
  classic codes ([src/sim/classicCode.ts](../../src/sim/classicCode.ts)).
- The renderer ([src/render/display.ts](../../src/render/display.ts)):
  display copy, scene pass into a `COLOR_FORMAT` texture, then bloom and
  composite (vignette, grain).

## Design

### 1. Grid and memory

- A cubic grid, its side among `FFT_SIZES`: the definition gives 80³, 100³
  or 128³ (0.5, 1 and 2.1 million cells, against 120 000 in 2D).
- The field: 3D `rgba32float` textures, ping-pong (34 MB each at 128³),
  RGB(A) = kinds of matter as in 2D.
- FFT: one complex signal is 17 MB at 128³; a 3D rule of Chan's has 1 to 3
  kernels, so 1 or 2 pairs: under 100 MB in all, below the default
  `maxStorageBufferBindingSize` (128 MiB). Check the limits requested in
  [src/gpu/context.ts](../../src/gpu/context.ts).
- `main.ts`'s adaptive coarsening steps the side down (128 → 100 → 80)
  instead of the 2D cells.

### 2. 3D FFT and convolution

- `Fft3D` beside `Fft2D` (or `Fft2D` with `depth = 1` by default), on the
  same pipelines.
- `FftConvolution`: `Grid` gets `depth`, `cellIndex(vec3u)`, 3D dispatch
  (`dispatchCells` in 3D, 4 × 4 × 4 workgroups); `KernelImage` becomes a
  cube (`(2f + 1)³` weights). Exported struct sizes change with the WGSL.

### 3. The engine: `Classic3DSimulation`

- New `src/sim/classic3d.ts` and `classic3dWgsl.ts`, after
  `ClassicSimulation`: the growth pass in 3D indices, `needsReseed` (flood,
  extinction), `seed` (copies of the pattern, placed and turned, or noisy
  patches).
- Kernels: `buildClassicKernel` generalized to spherical shells
  (`r = |(x, y, z)| / R`, the same polynomial rings); the rules stay
  Chan's.
- Interface: `Simulation` gets `volume?: { texture, size }` (the 3D
  texture); `fieldTexture` stays for the 2D engines.

### 4. Shaded rendering

- New `src/render/volume.ts` and `volumeWgsl.ts`, called by
  `Renderer.render` **instead of** the display and scene passes when the
  world has a `volume`, writing into the same scene texture: bloom,
  composite, vignette, grain, seasons and ambiances stay as they are.
- A half-float, filterable copy of the volume (as `DISPLAY_FIELD_WGSL`
  does in 2D).
- Raymarching: march to the density's isosurface (threshold ~0.15, refined
  by bisection), normal = the density's gradient, Lambert, specular and
  rim, a soft shadow from a short march toward the light, a little
  emission-absorption fog below the threshold (a translucent inside).
  Color: the palette (`PALETTES`,
  [src/render/palettes.ts](../../src/render/palettes.ts)) weighted by the
  matter at the hit; `ink` (Salt marsh) gives an ink-on-paper variant. The
  ambiance's uniforms (`relief`, `specular`, `core`, `iridescence`,
  `trail`) drive the shading.
- Camera: a slow orbit (~2 min a turn), perspective, in a small
  `src/render/orbit.ts` shared by the renderer, `main.ts` and the pointer.
  The world is a torus: with a `repeat` sampler the volume can be
  **recentered** on the center of mass (read every few seconds, smoothed),
  so the creature stays in the middle instead of crossing the edges.
- Cost: render at half resolution and upscale if the march exceeds ~3 ms;
  skip empty space with a coarse mip of the volume if needed.

### 5. Touch

- A tap casts a ray from the camera (`orbit.ts`); a ball is sown where it
  meets the surface, else at the middle of the cube along it. A stroke
  sows between successive 3D points. `SEGMENT_WGSL`
  ([src/gpu/pipelines.ts](../../src/gpu/pipelines.ts)) moves to 3D (distance
  to a segment in `vec3`).
- `Simulation.sow` keeps its 2D signature; `main.ts` converts through
  `orbit.ts` and calls the 3D engine's `sow3d(from, to, …)`.

### 6. Genome, code, worlds

- Classic code version 65 (= 3D) in `classicCode.ts`: the same rule, the
  pattern with its depth; `codeEngine` returns `"classic3d"`. Culture
  (`classic_genome.py`) reads it later, out of scope here.
- Creatures: Chan's catalogs hold 3D creatures (check the exact file and
  format in his Lenia repository; the MIT license is already cited in
  `classicRule.ts`). Keep 1 or 2 that hold 10 000 steps at constant mass.
- [src/worlds.json](../../src/worlds.json): entries with
  `engine: "classic3d"`, texts in every language (two lines,
  `[matter n]`), `modelLabel`, `classic3dIntro`; cartel "Lenia 3D,
  genome …, seed …". The deck (`WorldDeck`,
  [src/sim/worlds.ts](../../src/sim/worlds.ts)) includes them; no random 3D
  genome.
- `main.ts` builds the 3D engine lazily (no buffers until a 3D world loads)
  and frees it when the world is left.
- Rule details ([src/ui/ruleDetails.ts](../../src/ui/ruleDetails.ts)): the
  same formulas (|x| in 3D); the rings' drawing becomes a cut through the
  shells.

### 7. Pace

- A 3D step will cost far more than a 2D one: aim at 1 step a frame
  (instead of `SPEED` = 3) for 3D worlds, measured with `lenia.timings()`.

## Phases

1. **3D FFT and convolution**, with a test: the FFT convolution of a small
   volume (32³) against a direct sum on the CPU (dev hook), within 1e-4.
2. **The classic 3D engine** with one of Chan's creatures loaded by hand
   (`lenia.load(code)`), shown first as a 2D slice (the middle z-plane as
   `fieldTexture`): checks the physics before the rendering. Alive for
   10 000 steps at stable mass, seeds 11, 22, 33.
3. **Shaded rendering**, orbit, recentering.
4. **3D touch**, code version 65, curated world(s), texts, details,
   cartel, URL.
5. Later: Flow Lenia in 3D (3D reintegration, 15 kernels or more: memory
   and cost to study).

## Costs and risks

- Cost: 2 million cells and a full-screen raymarch; measure early (phases
  2 and 3), fall back to 80³ and half resolution.
- Chan's 3D creatures have radii made for large grids: at 100³ they may
  need `zoom` below 1, and may die of it (as seen in 2D).
- Browsers with low limits (mobile): skip the 3D world, go to the next,
  when the limits do not suffice.
- A third engine to keep alive (shaders, code, texts, details), and a
  second rendering path.

## Verification

- `bun run build` and `bun run check` at each step.
- In `bun run dev`: palettes (Salt marsh too), seasons, pause; `timings()`:
  step and rendering under 16 ms at 100³ on an M5 Pro; a 3D world's
  `#genome=` link reloads the same world; Next goes 2D ↔ 3D without leaks
  (the engine freed).
