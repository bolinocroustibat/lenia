# Plan: isolines

Status: idea, not started.

## Intent

Draw contour lines on the density, like a topographic map, an engraving, or
the traces on an oscilloscope. The bodies get an inner structure: rings
around each core, lines bunching up on steep edges. On its own (glow off), it
can become a pure line drawing.

## What exists already

- `SCENE_FRAG` computes `height = 1 - exp(-exposure * (r + g + b))`, a
  smooth 0..1 height field, and the per-channel `density`.
- The field is read with a Catmull-Rom filter, smooth enough for clean lines.

## Design

1. Lines on the total height, in `SCENE_FRAG`:
   ```glsl
   float level = height * u_contourCount;
   float line = abs(fract(level - 0.5) - 0.5) / fwidth(level);
   float contour = 1.0 - clamp(line - u_contourWidth, 0.0, 1.0);
   ```
   `fwidth` keeps lines one pixel wide and antialiased whatever the zoom.
2. Mask out the lowest level so the empty background stays clean:
   `contour *= smoothstep(0.02, 0.08, height)`.
3. Color: the strongest channel's color at that pixel, a bit brighter than the
   fill. Mix: `color = mix(color, lineColor, contour * u_contours)`.
4. Options to try:
   - **per channel**: lines on each channel's density, each in its own color,
     so overlapping bodies show interleaved contours.
   - **marching**: offset `level` by `time * speed` so the lines slowly flow
     inward toward the cores (a heartbeat).
   - **line only**: an ambiance with fill near zero and contours at 1.

## New knobs (on `Ambiance`)

- `contours`: strength, 0 = off.
- `contourCount`: number of levels (around 8 to 14).
- `contourWidth`: line width in pixels.
- optional `contourDrift`: speed of the marching lines.

## Cost and risks

- A few ALU per pixel: free.
- The trail blend will smear moving lines. That may look good (ghost
  lines), or need contours drawn after the trail blend, which means splitting
  the scene shader output.
- Thin lines and the grain or dithering may fight: test with dithering on and off (`D`).

## How to test

`lenia.preview({ ...PHOSPHORE, contours: 1, contourCount: 10 })` on a world
with large bodies (Méduses) and one with small ones (Plancton).
