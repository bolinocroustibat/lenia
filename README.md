# Lenia

A GPU Lenia simulation in the browser, written in TypeScript and WebGL2.

## What is Lenia?

[Lenia](https://chakazul.github.io/lenia.html) is a family of continuous cellular automata created by Bert Chan, generalizing Conway's Game of Life. Where Life uses binary cells, an 8-cell neighbourhood and discrete generations, Lenia makes everything continuous:

- each cell holds a real value between 0 and 1;
- the neighbourhood is a smooth ring-shaped kernel of radius R;
- time advances in small steps dt.

Each step convolves the field with the kernel, then feeds the result through a bell-shaped growth function (centre μ, width σ):

    A ← clip(A + dt · G(K ∗ A), 0, 1)

With the right parameters, stable self-organizing patterns emerge: "creatures" that glide, rotate, pulse or replicate, and look strikingly like microorganisms.

## Features

- The whole field runs on the GPU, in float textures updated with a ping-pong step.
- One-channel creatures: Orbium, Circium, Hydrogeminium natans and more.
- Multi-channel rules, where up to three channels (R, G, B) interact through several kernels:
  - three-channel Aquarium creatures (replicator, swarm);
  - two-channel solitons, decoded from Bert Chan's published dataset.
- Live controls (Tweakpane): μ, σ, dt, kernel radius, resolution, speed, pause/play, reset to empty or random cells.

## Run

```bash
bun install
bun run dev
```

## What is ready

The page creates a canvas, opens a WebGL2 context, and resizes the drawing buffer with the window. The simulation grid follows that window: one cell covers `resolution` CSS pixels (4 by default) and the field is stretched to fill the canvas. State stays in 32-bit float textures.

Shaders are compiled with `compileShader` and linked into programs. Each step reads one float texture and writes the other, then swaps them. That ping-pong is the same pattern used for Life on the GPU.

Tweakpane exposes μ, σ, dt, the kernel radius R, resolution, simulation speed, pause/play, and a reseed.

## What is left

The ring kernel is in place and the field starts as one Orbium creature. It keeps its published size, and Randomize moves that copy.

Kernels larger than the fragment-loop cap of 16 are later work. The review is in [PLAN.md](PLAN.md).
