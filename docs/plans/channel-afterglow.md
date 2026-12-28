# Plan: afterglow per channel

Status: idea, not started.

## Intent

On a real cathode-ray screen, each phosphor fades at its own rate. Give each
kind of matter its own afterglow: the deep green lingers for a long time and
the near-white flashes and vanishes. Moving bodies then leave colored comet
tails, with the hue shifting as the tail fades.

## What exists already

- `SCENE_FRAG` (`src/render/renderGlsl.ts`) blends the previous scene into
  the new one with one scalar, `u_trail`, on the final RGB color, and keeps
  the max (light) or min (ink).
- `Ambiance.trail` is one number. The seasons (`src/cycles.ts`) add to it.

## Two ways to do it

### A. Per output color channel (cheap, approximate)

Make `u_trail` a `vec3`, applied to the scene's R, G and B. One line in the
shader, plus the uniform type. The fade's hue shifts, but by screen color, not
by kind of matter. With Phosphore's three greens, most of the energy is in G,
so the effect would be weak.

### B. Per kind of matter (right)

1. Add a **density history** buffer: an RGBA16F target at screen size (or
   at field size, cheaper, but then the trails are blurrier) that holds, per
   pixel, the decayed density of each channel:
   `history.c = max(density.c, history.c * trail.c)`.
2. Color from `history` instead of `density`. The current frame is
   included, since `max` keeps it.
3. Relief and specular keep using the live density, so the bodies stay sharp
   and only the light lingers.
4. The scene's own `u_trail` blend can then stay low, or be removed.

Recommend B.

## New knobs (on `Ambiance`)

- `trail: readonly [number, number, number]` instead of `number`.
  Phosphore: something like `[0.85, 0.7, 0.4]` (deep green long, white short).
- Seasons: keep `afterglow` as an additive shift on all three, clamped.

## Cost and risks

- One more ping-pong target and one more texture read per pixel. Small.
- `Renderer.clearTrails()` must also clear the history buffer (new world,
  resize).
- Frame-rate dependence: the decay is per frame, as today. Use
  `trail ** (dt * 60)` if this starts to matter.

## How to test

Look at one fast creature against a still one, with
`lenia.preview({ ...PHOSPHORE, trail: [0.9, 0.6, 0.2] })`.
