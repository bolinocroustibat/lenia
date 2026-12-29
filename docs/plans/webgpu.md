# Plan: move to WebGPU

Status: in progress. Step 0 done.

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

### Step 1: the WebGPU layer (medium)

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

### Step 2: port as is (medium to large)

The same passes, the same formulas, translated to WGSL:
- Flow: affinity, flow (two outputs: two storage textures instead of MRT),
  reintegrate, stamp, copy.
- Classic: its convolution, the update, the advection, the stamp.
- Render: scene with trails, bloom (dual filter, additive blending: fine,
  rgba16float is blendable), composite.

The simplest port keeps render pipelines with a fullscreen triangle for
everything. Moving the simulation to compute shaders can wait for step 3.
Expected speed: about the same as WebGL2, maybe a little better (less driver
overhead, no state to rebind). This step changes nothing visible: it is the
base for steps 3 and 4.

Check: same seed, same world, one step on each backend (the WebGL2 build of
`main` as the reference), then compare the
fields read back (max difference near 1e-5: the order of the float sums
differs). Mass stays constant over 10 000 steps. With seeds 11, 22 and 33,
every curated world still moves after 4000 steps.

### Step 3: tiled affinity (medium)

A compute shader where one workgroup handles a tile of cells. It first
loads the tile plus a halo of the kernel radius into `var<workgroup>` (the
wrap is computed once per load, not per tap), then each thread convolves
from shared memory.

The limit is `maxComputeWorkgroupStorageSize`, 16 KiB guaranteed. With a
radius of 13 and RGB in f32 (12 bytes): an 8 × 8 tile needs
(8 + 26)² × 12 ≈ 13.9 KiB, which fits. A 16 × 16 tile needs 21 KiB and only
fits with the `shader-f16` feature (6 bytes per cell) or a larger limit
requested from the adapter. The kernel atlas is read the same way by every
thread: a uniform or read-only storage buffer.

Expected gain: 1.5× to 3× on this pass. The GPU texture cache already
absorbs a good part of the redundant reads, so the real gain must be
measured, not assumed. The reintegration (11 × 11) can follow the same
pattern.

### Step 4: convolution by FFT (large)

The real algorithmic gain. Cost no longer depends on the kernel radius:
O(N log N) instead of O(N × R²).
- Per step: forward FFT of the 3 matter channels (packed two real channels
  per complex FFT: 2 FFTs), a product with the precomputed kernel spectra
  (16 kernels, computed in `setWorld`), inverse FFTs. The growth G is
  nonlinear, so we cannot sum in the frequency domain before it: 16 inverse
  transforms, packed in pairs, so 8 complex FFTs. G and the sum per
  destination then run in a simple pass.
- The FFT: Stockham, one workgroup per row then per column, in shared
  memory. Up to 1024 points per row in one workgroup.
- **Grid size.** The torus fits the FFT perfectly (the FFT is circular), as
  long as the sides suit it. Powers of two are simplest. Today the grid
  follows the canvas (for example 460 × 260). Either choose sides that are
  products of 2, 3 and 5 near the wanted size, with a mixed-radix FFT (more
  code), or round to powers of two and let the cells stop being exactly
  square (simpler; a 512 × 256 grid on a 16:9 screen makes cells 1.1 times
  wider than they are tall).
- Precision: f32 FFT, relative error around 1e-6 on the potential. No
  effect on mass, which only the reintegration moves, and that pass stays
  exact.
- Rough count for 131 072 cells (512 × 256): about 10 complex 2D FFTs, so
  around 100 Mflop. The direct convolution is around 2 Gflop. An FFT is
  limited by memory more than by flops (about 17 stages), so plan on 3× to
  8× in practice, more with large kernels.
- Classic Lenia gains as well (up to 15 kernels, large radii for
  Hydrogeminium).

## Browser support

WebGPU is on by default in Chrome and Edge (desktop and Android), Safari
(macOS, iOS) and Firefox (more recently, depending on the platform).

Decision: no WebGL2 fallback. WebGPU replaces it, and browsers without
WebGPU get a message (`showError`). During the port, the WebGL2 version on
`main` is the reference to compare with; it is deleted once WebGPU gives the
same worlds.
## New knobs

None for the visitor. Once step 4 is done, the cost no longer limits
`KERNEL_SCALE` or `cells`. The definitions offered in the panel (70k, 120k,
170k) can go up, and the curated worlds would need a new survey if
`KERNEL_SCALE` changes.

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
