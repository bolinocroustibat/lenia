# Lenia

A living painting in the browser: an endless Flow Lenia world, rendered on the GPU with WebGL2.

Open the page and it is already alive. Dozens of creatures form, glide, collide, merge and divide, and the world never dies out or floods the screen. Click to sow life, drag to stir the water.

## What is Lenia?

[Lenia](https://chakazul.github.io/lenia.html) is a family of continuous cellular automata created by Bert Chan, generalizing Conway's Game of Life. Each cell holds a real value, the neighbourhood is a smooth ring-shaped kernel, and time advances in small steps. With the right parameters, self-organizing "creatures" emerge that look strikingly like microorganisms.

This page runs **Flow Lenia** (Plantec, Chan et al., 2022). Classic Lenia creates and destroys matter, so creatures die or explode unless the parameters are tuned just right. In Flow Lenia, matter only **moves**: it flows up a gradient of "affinity" computed by the kernels, and its total is conserved exactly. Almost any parameter set then produces lifelike forms, and a world can run forever.

## Experience

- **Worlds**: ten hand-picked worlds (Plancton, Méduses, Corail, Essaim, Cristaux…). A world is fully defined by one integer seed, kept in the URL (`#seed=16`), so it can be shared.
- **Ambiances**: four looks. Each one is a background, a color for each of the three kinds of matter, and its own light, glow and trails.
  - _Abysses_: bioluminescence on ink-blue black.
  - _Encre_: indigo, sepia and vermilion inks on paper, mixing like pigments.
  - _Nacre_: iridescent relief, like an electron micrograph.
  - _Braise_: embers.
  - _Dérive_: drift slowly from one ambiance to the next.
- **Touch**: click or tap to sow a blob of matter. Drag to stir; stirring moves matter without adding any.

### Keys

| Key     | Action                     |
| ------- | -------------------------- |
| `Space` | pause / play               |
| `N`     | next curated world         |
| `R`     | a random, never-seen world |
| `1`–`4` | ambiance                   |
| `H`     | hide the panel             |
| `S`     | save a PNG                 |

The panel and the cursor fade out after three seconds without mouse movement.

## Run

```bash
bun install
bun run dev
```

`bun run build` makes the production bundle; `bun run check` formats and lints with Biome.

## How it works

Each simulation step runs three GPU passes over a three-channel float field:
1. **Affinity**: 15 kernels (3 per channel, plus one per pair of channels) convolve the matter, and a Gaussian growth function turns the result into an affinity map per channel.
2. **Flow**: Sobel gradients. Matter climbs its affinity gradient, but where it gets dense it spreads down its own density gradient instead.
3. **Reintegration tracking**: each cell sends its matter, as a small square, to where the flow points. Every cell gathers what lands on it. The overlaps of one square sum to 1, so the total of each channel is conserved.

Rendering turns the field into an image in four steps:
1. A smooth B-spline sampling of the field.
2. Per-ambiance coloring: additive light or subtractive ink.
3. Relief from the density gradient, iridescence, and trails.
4. Bloom, vignette and grain.
