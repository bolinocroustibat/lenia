# Plan: color by speed

Status: idea, not started.

## Intent

Color from how matter moves, not only from which kind it is. Matter at rest
stays dark and smoldering. Matter that rushes lights up. The image shows
activity: fronts, collisions and currents glow, and settled bodies sink into
the background.

## What exists already

- The flow pass writes each channel's displacement per step (see
  [flow-tracers.md](flow-tracers.md) for the layout). Its length is bounded by
  `REINTEGRATION_RADIUS - SPREAD`, which gives a natural normalization.
- `SCENE_FRAG` (`src/render/renderGlsl.ts`) colors each channel by
  `density.c * u_colors[c]`.

## Design

1. Expose the two flow textures from `FlowSimulation` and pass them to
   `Renderer.render` through `FieldView`.
2. In `SCENE_FRAG`, sample them (bilinear is enough, speed is smooth) and
   compute `speed.c = length(step_c) / maxStep`, in 0..1, per channel.
3. Shape it: `activity = smoothstep(low, high, speed)`, then either:
   - **brightness**: `emit_c *= mix(rest, 1.0, activity_c)`, where `rest` is
     how bright still matter stays (around 0.25), or
   - **hue**: `color_c = mix(u_colors[c], u_hot, activity_c)`, with one extra
     "hot" color per ambiance (for Phosphore: almost white mint).
     Start with brightness, the gentler option.
4. Speed is noisy cell to cell: smooth it in time by keeping it in the
   trail buffer, or blur it lightly (a 3 × 3 tap).

## New knobs (on `Ambiance`)

- `velocity`: 0 = colors by kind only (today), 1 = fully by speed.
- `rest`: brightness of still matter.
- optional `hot`: color of the fastest matter.

## Cost and risks

- Two more texture reads per pixel (or 2 × 9 with blur): negligible.
- When paused, the flow textures keep the last step, so the image stays the
  same. Good.
- Stirring with the pointer adds velocity: the stir will light up, which is
  probably desirable.
- Worlds that settle into still bodies could go almost black. Keep `rest`
  high enough, or tie it to the seasons (dim in _Veille_, bright in
  _Fièvre_).

## How to test

Dev hook to set `velocity`, then look at a settling world and a turbulent one.
