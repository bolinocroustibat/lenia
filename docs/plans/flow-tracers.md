# Plan: flow tracers

Status: idea, not started.

## Intent

Make the motion itself visible. Thousands of particles ride the flow field
and leave thin luminous filaments, like a long-exposure photograph of the
currents. The matter stops reading as blobs and starts reading as weather.

## What exists already

- The flow pass (`FLOW_FRAG` in `src/sim/flowGlsl.ts`) already writes, every
  step, the displacement `dt * F` of each channel into two RGBA32F textures:
  `flow0 = (dxR, dyR, dxG, dyG)`, `flow1 = (dxB, dyB, 0, 0)`, in cells per step.
  It is clipped to `REINTEGRATION_RADIUS - SPREAD`.
- These textures are private to `FlowSimulation` (`this.flow`).

## Design

1. **Particle state**: one RGBA32F texture of N particles (start with
   256 × 256 = 65 536): `xy` position in cells, `z` age, `w` the channel it
   follows (0, 1, 2).
2. **Advect pass** (ping-pong, run once per simulation step): read the
   particle's channel displacement from the flow textures (bilinear, through
   the REPEAT sampler so it wraps), add it, scaled by a gain (the raw
   displacement is small). Age the particle.
3. **Respawn**: when age passes a lifetime (randomized per particle), or the
   matter under the particle is near zero, respawn at a hashed random cell.
   Optionally use rejection sampling (a few tries, keep the densest) so
   tracers live where there is matter.
4. **Draw pass**: `gl.drawArrays(gl.POINTS, 0, N)` with no vertex buffer.
   The vertex shader reads the particle with `texelFetch` from `gl_VertexID`.
   Draw additively into a persistent screen-size **tracer buffer** that fades
   by a factor each frame (its own afterglow, longer than the scene's).
   Better: draw short line segments from the previous position to the new
   one (`gl.LINES`, 2 vertices per particle) so fast tracers make continuous
   streaks instead of dotted lines.
5. **Composite**: add the tracer buffer in `SCENE_FRAG` (or just before bloom)
   with the channel color, so the brightest filaments also bloom.

## New knobs (on `Ambiance`)

- `tracers`: strength, 0 = off.
- `tracerFade`: per-frame persistence of the tracer buffer (around 0.95).
- `tracerCount`: maybe a constant instead, tied to `TARGET_CELLS`.

## Where

- `src/sim/flow.ts`: expose the flow textures (read-only getters).
- New `src/render/tracers.ts` with its shaders, owned by `Renderer` or by
  `main.ts`.

## Cost and risks

- Cheap next to the affinity pass: N texture reads per step, plus N points.
- Wrapping: a segment that crosses the torus edge must not be drawn
  across the screen. Skip a segment whose length is over half the grid.
- When paused, stop advecting but keep drawing the faded buffer.
- `coarsen` changes the grid size: positions are in cells, so rescale them on
  `resize`, or store them in UV instead of cells.

## How to test

Dev hook `lenia.tracers(strength)`, then compare one seed with and without.
Check that frame time stays under budget at `TARGET_CELLS`.
