# Plan: finer cells, same picture

Status: idea, not started.

## Intent

Make the creatures sharper without changing the composition: the same
creatures, the same size on screen, the same number of them, drawn with more
cells each. Today the definition does something else: kernels have a fixed
size in cells, so more cells make the creatures smaller and more numerous,
not finer. With the FFT (the affinity's cost no longer depends on the
kernels' size), finer cells now cost only their number.

## What exists already

- `ArtParams.cells` ([src/params.ts](../../src/params.ts)): 70 000, 120 000
  or 170 000 cells, chosen in the panel ("Définition"). `cellSizeFor`
  ([src/main.ts](../../src/main.ts)) turns it into a cell size, clamped to
  3–8 CSS pixels: a 1600 × 900 window already hits the 3-pixel floor at
  "Haute".
- `KERNEL_SCALE = 13` ([src/sim/genome.ts](../../src/sim/genome.ts)): a Flow
  kernel's radius in cells is `r * KERNEL_SCALE`, with `r` drawn from the
  rule number.
- Flow physics is written in cells: the unnormalized Sobel gradients,
  `SPREAD = 0.65` ([src/sim/flow.ts](../../src/sim/flow.ts)), the step
  `dt * F` clipped to `REINTEGRATION_RADIUS - SPREAD` (5 - 0.65), the halo of
  the tiled reintegration (5 cells).
- The Flow seed ([src/sim/seed.ts](../../src/sim/seed.ts)) places blobs
  sized in cells.
- Classic creatures ([src/sim/classicCreatures.ts](../../src/sim/classicCreatures.ts))
  are exact patterns at the radius `R` of their rule, with a `zoom` (bigger
  cells) per creature. Kernel radii are not rounded to whole cells already.
- Grid sides are FFT sizes, at most 1024 (`FFT_MAX`,
  [src/gpu/fft.ts](../../src/gpu/fft.ts)): about 590 000 cells on a 16:9
  screen.

## Design

A scale factor `k` (1 today). Cells are `k` times smaller on each axis,
kernels `k` times larger in cells: `k²` times more cells for the same
picture.

1. **The definition chooses `k`, not a cell count.** For example Basse
   `k = 1`, Moyenne `k = 1.3`, Haute `k = 1.6`, from a fixed base of about
   90 000 cells. The composition then no longer depends on the definition:
   only the sharpness does. Lower the 3-pixel floor accordingly (it limits
   the base, not the fine grid). The coarsening of slow GPUs in `main.ts`
   lowers `k` first.
2. **Flow kernels.** Apply `k` where the radius becomes cells
   (`kernelFootprint`, `buildFlowKernel`), never inside `generateWorld`:
   the PRNG draws must stay in the same order, or every rule number changes.
   Kernels are normalized, so a field stretched by `k` gives the same
   potentials.
3. **Flow physics.** The flow `F = grad U` is a gradient per cell, `k` times
   smaller on the fine grid: multiply the Sobel gradients by `k` (both
   `grad U` and `grad A_sum`), so that the step, in fine cells, is `k` times
   longer and the same on screen. Then the open question: the
   reintegration's spread (0.65 cell) blurs each step less, relative to the
   creatures. Try both:
   - keep `SPREAD` in cells (less numerical diffusion: sharper, maybe
     different behavior);
   - scale it by `k`, with `REINTEGRATION_RADIUS` and the tile's halo grown
     to match (the tile's workgroup memory grows: about 34 KiB at
     radius 7, over some adapters' limit, so the direct pass is the
     fallback).
     `theta` is a density, unchanged.
4. **Flow seed.** Scale blob sizes and gaps by `k`.
5. **Classic.** Multiply each rule's `R` by `k` and resample the pattern
   (bilinear), or divide the creature's `zoom` by `k` where it is above 1.
   Chan's model scales with `R`, but only roughly, and some creatures hold at
   one scale only (the two-channel swimmers of 221.json held only at
   R = 38). Larger is safer than smaller.

## New knobs

None for the visitor: "Définition" keeps its three choices, which now mean
sharpness. In code, `k` per definition, and maybe a per-world cap if a world
does not hold at large `k`.

## Cost and risks

- Cost: `k²` times the cells. Flow at 120 000 cells takes about 1.2 ms per
  step on an M5 Pro; `k = 1.6` from a 90 000 base is about 230 000 cells,
  roughly 2.5 ms per step, so 6 to 7 ms per frame at the default speed.
  Comfortable there, heavy on an integrated GPU (the adaptive coarsening
  covers it, but should be checked on one).
- FFT cap: at `k = 1.6`, a 16:9 grid is about 640 × 360, well under 1024.
  `k = 2` from 90 000 cells reaches 1024 on the long side; beyond that the
  FFT needs a two-pass line transform (2048 points do not fit in 16 KiB).
- The worlds may behave differently: finite differences, the spread and the
  time step are not scale-invariant. The 10 Flow worlds need a new survey at
  each `k` (seeds 11, 22, 33, 4000 steps, scripted through the dev hooks
  of `window.lenia`), and the classic ones a check that each creature still
  lives. Some curated worlds may have to be replaced.
- Their texts describe sizes and behaviors: rewrite any that no longer hold.

## How to test

1. Load Coral, Plankton and Colony at `k = 1` and `k = 1.4` side by side
   (same seed): same layout, finer edges, similar motion over 2000 steps.
2. Mass of Flow worlds conserved as today (about +0.02 % over 4000 steps).
3. Then the full survey, and the timing of each definition with
   `lenia.timings()`.
