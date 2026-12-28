# Plan: dithering and halftone

Status: idea, not started.

## Intent

Give the image a material: an old monochrome monitor in 1-bit, a
risograph print, a newspaper halftone. Quantizing to a few levels with a
pattern turns smooth glows into texture, and makes the piece feel made
rather than rendered.

## What exists already

- `COMPOSITE_FRAG` (`src/render/renderGlsl.ts`) is the last pass: bloom,
  shoulder, vignette, sRGB conversion, grain. It runs at full canvas
  resolution, the right place for this.

## Design

Apply after `toSrgb`, before the grain (or instead of it):

1. Pick a pixel scale: `cell = floor(gl_FragCoord.xy / u_ditherScale)`, so the
   pattern can be chunky (2 to 4 physical pixels) on high-DPI screens.
2. Threshold pattern, one of:
   - **ordered Bayer 8 × 8**: a constant array in the shader. Crisp, regular,
     very "computer".
   - **interleaved gradient noise**
     (`fract(52.98 * fract(dot(cell, vec2(0.0671, 0.00584))))`): no
     texture needed, less regular, close to blue noise.
   - **halftone dots**: rotate `cell` by an angle per channel, take
     the distance to the nearest grid center, compare to the luminance.
     Printed look; with one angle per ink, it gives a CMYK-like rosette.
3. Quantize: `q = floor(color * (levels - 1) + threshold) / (levels - 1)`.
   With `levels = 2` and only luminance, it is 1-bit: map 0/1 to the
   background and the ambiance's brightest color for a true monochrome screen.
4. Mix: `srgb = mix(srgb, q, u_dither)`, to fade the effect in and out (for
   example per season).

## New knobs (on `Ambiance`)

- `dither`: 0 = off, 1 = full.
- `ditherLevels`: 2 (1-bit) to about 6.
- `ditherScale`: pixel size of the pattern.
- `ditherMode`: bayer | noise | halftone.

## Cost and risks

- A few ALU per pixel: free.
- A static pattern under moving matter can shimmer (the "screen door"
  effect). That suits a screen, less a print. Halftone dots that follow the
  matter are much harder; keep the pattern fixed on the screen.
- Screenshots (`S`) capture it as it is, which is good for prints.
- It goes with the isolines plan: lines plus 1-bit fill reads as an
  engraving.

## How to test

`lenia.preview({ ...PHOSPHORE, dither: 1, ditherLevels: 2 })`, on a high-DPI
and a standard screen.
