# Plan: move to WebGPU

Status: done (steps 0 to 4). The measures below are kept as history.

## Intent

Run more cells, bigger kernels, or more steps per frame on the same machine.
WebGL2 has no compute shaders: every pass is a fragment shader drawing a
fullscreen quad, one cell per pixel. WebGPU has compute shaders with
workgroup shared memory. A port written the same way as today gains almost
nothing. The gain comes from what WebGPU allows afterwards: tiled
convolutions (step 3), then convolutions by FFT (step 4).

## What exists already

- About 5 100 lines of TypeScript. The part tied to WebGL2:
  - `src/gl/` (context, ping-pong, targets, quad, shaders): about 400 lines,
    rewritten entirely.
  - `src/sim/flow.ts` + `flowGlsl.ts` (5 shaders: affinity, flow,
    reintegrate, stamp, copy), `src/sim/classic.ts` + `classicGlsl.ts`,
    `src/render/display.ts`, `bloom.ts`, `renderGlsl.ts` (scene, composite,
    bloom down/up): about 1 600 lines, all shaders rewritten in WGSL.
  - `main.ts`: init, `needsReseed`, the `window.lenia` dev hooks.
- Not touched: genome, worlds, seeds, palettes, seasons, the UI, the rule
  sheet. `Simulation` ([src/sim/simulation.ts](../../src/sim/simulation.ts))
  already isolates the engines from the page.
- Cost today (`KERNEL_SCALE = 13`, 120 000 cells): the affinity pass reads up
  to 27 × 27 taps per layer, 4 layers, for each cell. That makes a few
  hundred million fetches per step. The reintegration reads 11 × 11 taps.
  Step 0 below gives the time per pass.

## Design

### Step 0: measure on WebGL2 (done)

`window.lenia.timings()` (dev) gives the mean GPU ms per pass since the last
call; the first call starts timing (`src/gl/timer.ts`). The timer queries of
`EXT_disjoint_timer_query_webgl2` gave nonsense under ANGLE on Metal (times
longer than the frames), so the timer reads one pixel of each pass's target
before and after it, and times the gap. Each number includes about 0.1 to
0.2 ms of round trip.

Apple M5 Pro, Chrome 161, headless, 1600 × 900 window, seed 11, ms per call:

| World                          | Cells   | Grid      | Affinity | Flow | Reintegrate | Render |
| ------------------------------ | ------- | --------- | -------- | ---- | ----------- | ------ |
| coral (Flow)                   | 70 000  | 352 × 198 | 3.14     | 0.24 | 0.91        | 0.89   |
| coral (Flow)                   | 120 000 | 461 × 259 | 4.19     | 0.24 | 1.18        | 0.89   |
| coral (Flow)                   | 170 000 | 533 × 300 | 5.34     | 0.25 | 1.42        | 0.87   |
| swimmer (classic)              | 120 000 | 461 × 259 | 2.10     |      |             | 0.89   |
| lanterns (classic, 15 kernels) | 120 000 | 230 × 129 | 2.48     |      |             | 0.85   |

At 120 000 cells a Flow step costs about 5.6 ms, three quarters of it in
the affinity, a fifth in the reintegration. At speed 2.5 that is about
14 ms of GPU per frame. Steps 3 and 4 aim at the right pass. Still to do: the
same on a laptop with an integrated GPU.

### Step 1: the WebGPU layer (done)

`src/gpu/`: device and adapter (`powerPreference: "high-performance"`),
canvas context, an rgba32float ping-pong with two bind groups (one per
direction), pipeline creation with WGSL compile errors in the console, and
`device.lost` handling (rebuild, or show the error).

WebGPU differences that change the code:
- **Readback is asynchronous.** `readPixels` becomes `copyTextureToBuffer`
  plus `mapAsync`. `mass()` and `needsReseed()` return a `Promise`. The
  check every 5 s must not run twice at once, and its answer arrives one or
  two frames late, which does not matter here.
- **rgba32float cannot be filtered** without the optional
  `float32-filterable` feature. The display reads the field with a linear
  sampler (`linearSampler`). Ask for the feature, and when it is missing do
  the bilinear filtering by hand in the scene shader (4 `textureLoad`).
- **Uniforms are a buffer.** The arrays `u_source[16]` and `u_dest[16]`
  (vec3) need a 16-byte stride: pack them as `vec4`, or better as two
  `u32` channel indices per kernel. `u_reach[4]` becomes a `vec4<i32>`.
  One uniform buffer per world, written in `setWorld`, and a small one per
  step (theta, stir).
- **Compute shaders cannot use `textureSample`.** Use `textureLoad` with
  the wrap done by hand, or `textureSampleLevel` with a non-filtering
  sampler in `repeat` mode. The perf note in AGENTS.md (integer modulo per
  tap ran 3× slower) applies again: measure both.
- The WebGL2 and WebGPU contexts cannot share textures. The engine and the
  renderer must both move at the same time, and `src/gl/` goes away.

### Step 2: port as is (done)

The same passes, the same formulas, translated to WGSL. What changed from
the design above:
- The simulation went to compute shaders at once (it was as simple as
  render pipelines): one invocation per cell, 8 × 8 workgroups (16 × 16 was
  no faster, 4 × 4 twice as slow). The flow pass writes two storage textures.
- Neighbors wrap with `wrapNear` (two selects) and `textureLoad`, so no pass
  samples rgba32float: no optional feature is needed. The renderer copies
  the field to rgba16float first, which the sampler filters everywhere; the
  classic advection and the resize stretch interpolate by hand, in f32.
- Rule parameters and kernels are storage buffers (no 16-byte stride on
  scalar arrays). Flow kernels are now f32; WebGL2 stored them in half floats.
- `mass()`, `needsReseed()` and the dev hook `steps(n)` return promises.

Checks, against the branch `webgl2-baseline`, same window, world and seed:
- Classic (lanterns): fields identical to the bit after 1, 10 and 50 steps.
- Flow (coral): after 1 step the fields differ by at most 5.6e-4. With the
  kernels rounded to half floats as in WebGL2, by 1.2e-7: the port is
  faithful, and the gap is the kernels' precision. After 50 steps the
  histories have drifted apart, as they do between two GPUs.
- Flow mass grows by the same float rounding on both: +0.066 over 500
  steps on 2495 (coral), about +0.02 % over 4000 steps whatever the seed.
- Taps, drags (both engines), resize, definition, palettes (ink and light)
  and the classic reseed after an extinction work.

Speed, ms per step measured by throughput (`steps(n)` then a readback, the
readback's own time taken off), same M5 Pro:

| World              | Cells   | WebGL2 | WebGPU |
| ------------------ | ------- | ------ | ------ |
| coral (Flow)       | 70 000  | 3.62   | 3.15   |
| coral (Flow)       | 120 000 | 5.04   | 5.46   |
| coral (Flow)       | 170 000 | 6.35   | 7.17   |
| lanterns (classic) | 70 000  | 3.71   | 1.37   |
| lanterns (classic) | 120 000 | 3.10   | 1.95   |
| lanterns (classic) | 170 000 | 4.07   | 2.44   |

As expected, about 1× for Flow (a little slower on big grids), and faster
for classic Lenia, whose kernels are now read from a buffer.

### Step 3: tiling (done)

Planned: a workgroup loads its tile plus a halo of the kernel radius into
`var<workgroup>`, then each thread convolves from shared memory.
- **Affinity: dropped.** A tiled affinity (8 × 8 tile and halo, f32) gave
  the same field bit for bit, and no measurable gain: the texture cache
  already absorbed the redundant reads. Step 4 replaced the pass anyway.
- **Reintegration: kept.** `REINTEGRATE_TILED_WGSL` loads a 16 × 16 tile
  plus a halo of 5 (26² cells, matter and displacement, 27 040 bytes) and
  gives the same field bit for bit, about 7 times faster on that pass. It
  needs more than the 16 KiB WebGPU guarantees: the device asks for the
  adapter's limit, and falls back to the direct `REINTEGRATE_WGSL` below
  27 KiB.
- Workgroups of 16 × 16 for the per-cell passes gave the same times as
  8 × 8; 4 × 4 was twice as slow. They stay 8 × 8.

### Step 4: convolution by FFT (done)

`FftConvolution` ([src/gpu/convolution.ts](../../src/gpu/convolution.ts))
on `Fft2D` ([src/gpu/fft.ts](../../src/gpu/fft.ts)), shared by both
engines, which keep only their growth pass.
- The FFT: mixed-radix Stockham (radices 4, 2, 3, 5), one workgroup of 256
  threads per line, two 1024-entry complex arrays in workgroup memory
  (16 KiB). Rows, then columns.
- **Grid size: mixed radix.** Sides are 2^a 3^b 5^c from 32 to 1024
  (`FFT_SIZES`). `gridSizeForCanvas` picks the pair that keeps cells square
  (3 % on 16:9 and 16:10 screens) for a cell count within about 20 % of the
  wanted one. Powers of two only would have stretched cells by up to 40 %.
- Per step: one pack pass (R + iG, B), 2 forward FFTs, one product with
  the kernels' spectra, inverse FFTs of the kernels in use, packed two per
  complex signal (8 at most), then the growth. The kernels' spectra are
  computed on the GPU when the kernels or the grid change, with the
  1 / (W × H) of the inverse transform folded in.
- Precision: on Coral the field differs from the direct sum by 1.8e-5 (max)
  after one step, 2.5e-8 on average. Classic creatures: about 1e-6. Mass
  conservation is untouched (the reintegration still moves the matter).

### Results

ms per step on an M5 Pro (Chrome 161), 1600 × 900 viewport, WebGL2
(`webgl2-baseline`) then WebGPU after step 4. Grids differ a little
between the two (WebGPU sides are FFT sizes).

| World           | 70 000 cells | 120 000 cells | 170 000 cells |
| --------------- | ------------ | ------------- | ------------- |
| Coral (Flow)    | 3.53 → 0.93  | 4.89 → 1.16   | 6.09 → 1.98   |
| Plankton (Flow) | 2.95 → 0.93  | 4.11 → 1.16   | 5.08 → 1.98   |

Classic worlds, direct sum (after step 2) then FFT, on the same grids:

| World    | 384 × 216 or 192 × 108 | 480 × 270 or 240 × 135 | 576 × 324 or 288 × 162 |
| -------- | ---------------------- | ---------------------- | ---------------------- |
| Swimmer  | 1.16 → 0.26            | 1.75 → 0.46            | 2.49 → 0.50            |
| Lanterns | 1.32 → 0.25            | 2.36 → 0.41            | 2.82 → 0.50            |
| School   | 1.36 → 0.25            | 2.44 → 0.41            | 2.91 → 0.50            |
| Colony   | 2.49 → 0.30            | 3.58 → 0.50            | 5.47 → 0.65            |
| Chain    | 0.75 → 0.23            | 0.94 → 0.38            | 1.29 → 0.49            |

(Lanterns and School are zoomed: they use the smaller grids.) Flow is 3 to
5 times faster than WebGL2, classic 3 to 8 times faster than the direct
port. Not measured yet: an integrated or older GPU, and other browsers.

## Browser support

WebGPU is on by default in Chrome and Edge (desktop and Android), Safari
(macOS, iOS) and Firefox (more recently, depending on the platform).

Decision: no WebGL2 fallback. WebGPU replaces it, and browsers without
WebGPU get a message (`showError`). During the port, the WebGL2 version on
`main` is the reference to compare with; it is deleted once WebGPU gives the
same worlds.
## New knobs

None for the visitor. The cost no longer depends on `KERNEL_SCALE`, and much
less on `cells`: the definitions offered in the panel (70k, 120k, 170k)
could go up (the FFT caps each side at 1024). The curated worlds would need
a new survey if `KERNEL_SCALE` changes.

## Costs and risks

| Step                              | Effort      | Expected gain                              |
| --------------------------------- | ----------- | ------------------------------------------ |
| 0. GPU timers in WebGL2           | half a day  | knowing where the time goes                |
| 1. WebGPU layer                   | 1 to 2 days | none                                       |
| 2. port as is, 2 engines + render | 3 to 5 days | ~1×                                        |
| 3. tiled affinity                 | 1 to 2 days | 1.5× to 3× on the affinity, to be measured |
| 4. FFT                            | 3 to 5 days | 3× to 8×, no longer depends on the radius  |
- WGSL is stricter than GLSL (types, no implicit conversions, alignment).
  It is long rather than hard.
- `float32-filterable`, `shader-f16` and workgroup limits vary between GPUs,
  so each optional feature needs its fallback (but
  there is no fallback to WebGL2).
- The asynchronous readback ripples into `main.ts` and the dev hooks used for
  surveys (`mass()`, `steps(n)` that waits for the GPU with `gl.finish()`
  today: use `device.queue.onSubmittedWorkDone()` instead).
- The curated worlds were surveyed on the WebGL2 engine. A different order
  of float sums shifts the histories, as GPU rounding already does. If a
  world stops behaving the same way, rerun the survey.
