# Lenia

A browser art piece that makes [Lenia](https://chakazul.github.io/lenia.html), Bert Chan's family of continuous cellular automata, accessible to a general audience. It runs live at [lenia.adriencarpentier.com](https://lenia.adriencarpentier.com/).

It plays seventeen curated worlds: thirteen [Flow Lenia](https://arxiv.org/abs/2212.07906) rules (two to four kinds of conserved matter, each rule a genome of kernels) and four classic Lenia worlds with Bert Chan's creatures. Each world comes with a short text that explains its rule in plain words, and an optional panel that breaks the model into its steps (convolution, growth, flow, reintegration), with their equations, and describes each kernel of the loaded rule.

The simulation runs on the GPU in WebGPU compute shaders: FFT convolution, Sobel flow and reintegration tracking for Flow Lenia, polynomial kernels and growth for classic Lenia. It is written in TypeScript, with no framework or UI library, and needs a browser with WebGPU (a recent Chrome, Edge, Safari or Firefox).

## What is Lenia?

[Lenia](https://chakazul.github.io/lenia.html) is a family of continuous cellular automata created by Bert Wang-Chak Chan ([@Chakazul](https://github.com/Chakazul)), generalizing Conway's Game of Life. Each cell holds a real value, the neighbourhood is a smooth ring-shaped kernel, and time advances in small steps. With the right parameters, self-organizing "creatures" emerge that look strikingly like microorganisms. To go further: his paper, [Lenia — Biology of Artificial Life](https://arxiv.org/abs/1812.05433) (Complex Systems, 2019), and his code and creature catalogs, [Chakazul/Lenia](https://github.com/Chakazul/Lenia).

This page also runs **Flow Lenia**, by Erwan Plantec, Gautier Hamon, Mayalen Etcheverry, Pierre-Yves Oudeyer, Clément Moulin-Frier and Bert Wang-Chak Chan ([Flow-Lenia: Towards open-ended evolution in cellular automata through mass conservation and parameter localization](https://arxiv.org/abs/2212.07906), 2022). Classic Lenia creates and destroys matter, so creatures die or explode unless the parameters are tuned just right. In Flow Lenia, matter only **moves**: it flows up a gradient of "affinity" computed by the kernels, and its total is conserved exactly. Almost any parameter set then produces lifelike forms, and a world can run forever. Random rules here are drawn in the paper's parameter ranges, and matter moves by [reintegration tracking](https://michaelmoroz.github.io/Reintegration-Tracking/), a scheme by Mykhailo Moroz.

## Experience

- **Worlds**: seventeen hand-picked worlds. Thirteen are Flow Lenia worlds (Plankton, Jellyfish, Coral, Swarm, Crystals…), each fully defined by one integer, its rule number. Four run classic Lenia, with creatures from Bert Chan's catalog ([Chakazul/Lenia](https://github.com/Chakazul/Lenia), MIT), named after them: _Hydrogeminium natans_, a single swimmer; _Menagerie_, several species of one rule made of three kinds of matter, stones and swimmers that meet; _Division well_, a cell that divides into a colony; and _Catenopteryx increscens_, a chain that grows as it swims, splits, and ends up filling the world. When a world appears, its name comes with a short text, in the browser's language (French or English; `&lang=en` in the URL forces one), on what forms and which rule makes it. Names and texts live in `src/worlds.json`. Each round through the worlds also deals one random, never-seen rule. Each world starts from matter scattered by a second number, the seed, drawn at random on each visit. The URL keeps both (`#world=coral&seed=48213`, or `#rule=123&seed=48213` for a random rule), so a world and its start can be shared.
- **Look**: five color sets, named after places where bacteria live, chosen in the panel. _Lagoon_ (the default), gold, coral and cream over deep teal water; _Abyss_, the green glow of light-making bacteria in the deep; _Hot spring_, sea green, violet and pink in the night. On paper, matter turns to ink: _Agar_ (Prussian blue, ochre, black on cream, like a Petri dish) and _Salt marsh_ (risograph blue, pink and yellow).
- **Seasons**: over about seven minutes, the world goes through four moods in a loop: _Éveil_, _Fièvre_ (fast, spread out, burning), _Reflux_ (slower, matter gathers into tight bodies) and _Veille_ (almost still, dim, long afterglow). The light also breathes slowly. Seasons only move while the world runs.
- **Touch**: click or tap to sow a blob of matter; drag to draw a trace of it. Each gesture sows the next kind of matter in turn. Flow Lenia never loses matter, so what you sow stays.

### Keys

| Key     | Action                           |
| ------- | -------------------------------- |
| `Space` | pause / play                     |
| `N`     | next world                       |
| `R`     | a random, never-seen rule        |
| `G`     | same world, new seed             |
| `P`     | how the rule works, step by step |
| `H`     | hide the panel                   |
| `S`     | save a PNG                       |

One panel, bottom left, shows the world's name and text, with the world, the colors and the definition at its foot. It and the cursor fade out after five seconds without mouse movement, unless the mouse rests on the panel. A link at its foot, "How it works" (or `P`), unfolds above the settings how the rule works: the model in a few steps, then each perception (a kernel) in a sentence beside a drawing of its rings.

## Run

```bash
bun install
bun run dev
```

`bun run build` makes the production bundle; `bun run check` formats and lints with Biome.

## How it works

Each simulation step runs three stages of WebGPU compute shaders over a three-channel float field:

1. **Affinity**: 15 kernels (3 per channel, plus one per pair of channels) convolve the matter, by FFT, and a Gaussian growth function turns the result into an affinity map per channel.
2. **Flow**: Sobel gradients. Matter climbs its affinity gradient, but where it gets dense it spreads down its own density gradient instead.
3. **Reintegration tracking**: each cell sends its matter, as a small square, to where the flow points. Every cell gathers what lands on it. The overlaps of one square sum to 1, so the total of each channel is conserved.

Rendering turns the field into an image in four steps:

1. A smooth B-spline sampling of the field.
2. Coloring: additive light (the renderer also has a subtractive ink mode).
3. Relief from the density gradient, iridescence, and trails.
4. Bloom, vignette and grain.
