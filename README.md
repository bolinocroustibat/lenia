# Lenia

A living painting in the browser: an endless Flow Lenia world, rendered on the GPU with WebGL2.

Open the page and it is already alive. Dozens of creatures form, glide, collide, merge and divide, and the world never dies out or floods the screen. Click to sow life, drag to stir the water.

## What is Lenia?

[Lenia](https://chakazul.github.io/lenia.html) is a family of continuous cellular automata created by Bert Chan, generalizing Conway's Game of Life. Each cell holds a real value, the neighbourhood is a smooth ring-shaped kernel, and time advances in small steps. With the right parameters, self-organizing "creatures" emerge that look strikingly like microorganisms.

This page runs **Flow Lenia** (Plantec, Chan et al., 2022). Classic Lenia creates and destroys matter, so creatures die or explode unless the parameters are tuned just right. In Flow Lenia, matter only **moves**: it flows up a gradient of "affinity" computed by the kernels, and its total is conserved exactly. Almost any parameter set then produces lifelike forms, and a world can run forever.

## Experience

- **Worlds**: eleven hand-picked worlds. Ten are Flow Lenia worlds (Plancton, Méduses, Corail, Essaim, Cristaux…), each fully defined by one integer seed. The eleventh, _Nageuse_, runs classic Lenia: a single Hydrogeminium natans from Bert Chan's catalog, swimming alone. When a world appears, its name comes with a short text, in French or English after the browser's language, on what forms and which rule makes it. Names and texts live in `src/worlds.json`. The URL keeps the world (`#monde=corail`, or `#seed=123` for a random one), so it can be shared.
- **Look**: _Phosphore_, the green glow and afterglow of an old cathode-ray screen. The three kinds of matter are three greens, from deep to almost white.
- **Seasons**: over about seven minutes, the world goes through four moods in a loop: _Éveil_, _Fièvre_ (fast, spread out, burning), _Reflux_ (slower, matter gathers into tight bodies) and _Veille_ (almost still, dim, long afterglow). The light also breathes slowly. Seasons only move while the world runs.
- **Touch**: click or tap to sow a blob of matter. Drag to stir; stirring moves matter without adding any.

### Keys

| Key     | Action                     |
| ------- | -------------------------- |
| `Space` | pause / play               |
| `N`     | next curated world         |
| `R`     | a random, never-seen world |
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
2. Coloring: additive light (the renderer also has a subtractive ink mode).
3. Relief from the density gradient, iridescence, and trails.
4. Bloom, vignette and grain.
