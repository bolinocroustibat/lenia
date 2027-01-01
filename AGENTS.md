# AGENTS.md

Notes for working in this repo. Keep them accurate; delete anything that stops being true.

## What this is

An art piece: a standalone TypeScript / WebGPU **Flow Lenia** world that runs
by itself, with a minimal UI: one panel, bottom left, with the world's name and text and, at its foot, one setting a line: the world (with "Next" beside it, the next of the shuffled deck), the colors and the definition (no UI library; the pace is fixed); a link that ends the foot opens the rule's details above it; Space pauses. One curated world runs
**classic Lenia** instead. The field lives in rgba32float textures: RGB = three
kinds of matter (a Flow world may hold 2 or 4: the fourth is alpha, which
stays 0 otherwise, in classic worlds too). It advances with a ping-pong step, in compute shaders.
There is no WebGL2 fallback: browsers without WebGPU get an error message.
The last WebGL2 version is commit `d4713a4`.

## Tooling

This folder uses **Bun** and **Biome**, not the generic Python workflow.
- `bun install`
- `bun run dev` (Vite dev server)
- `bun run build` (Vite production build; this is the source-of-truth gate)
- `bun run check` (Biome format + lint, writes fixes)

Do not use `uv` or `python` here, except in [culture/](culture/): a Python
project of its own, run with uv (see Culture below).

## The simulation (Flow Lenia)

Code: [src/sim/flow.ts](src/sim/flow.ts), WGSL in [src/sim/flowWgsl.ts](src/sim/flowWgsl.ts).
One step = three stages:
1. The affinity `U[dest] = sum_k h_k * G_k(K_k * A[source])`, with Gaussian
   growth `2 exp(-((u - mu)/sigma)^2 / 2) - 1`. `FftConvolution`
   ([src/gpu/convolution.ts](src/gpu/convolution.ts), on the mixed-radix
   Stockham FFT of [src/gpu/fft.ts](src/gpu/fft.ts): one workgroup per row,
   then per column) packs R + iG and B + iA as two complex signals, multiplies
   their spectra by the kernels', two real kernels per complex signal, and
   the inverse FFT gives every kernel's potential; `GROWTH_WGSL` applies G.
   The kernels' spectra (normalization folded in) are computed again
   whenever the kernels or the grid size change. Kernels are sorted by size and grouped
   4 per layer (`MAX_FLOW_KERNELS / 4` layers); weights are f32 (WebGL2 stored
   them in half floats).
2. `FLOW_WGSL`: unnormalized Sobel. `F_c = (1 - a_c) grad U_c - a_c grad A_sum`,
   `a_c = clip((A_c / theta)^2, 0, 1)`. Writes the displacement `dt * F` (clipped to
   `REINTEGRATION_RADIUS - SPREAD`) to two rgba32float storage textures.
3. `REINTEGRATE_TILED_WGSL`: reintegration tracking, from a 16 × 16 tile and
   its halo in workgroup memory (about 27 KiB; `REINTEGRATE_WGSL`, direct,
   when the adapter offers less than that). Total matter per channel is
   conserved (to float32 rounding, about 3e-5 over 500 steps, as in WebGL2);
   do not add clipping.

Grid sides are always lengths the FFT supports: 2^a 3^b 5^c, from 32 to
1024. `gridSizeForCanvas` chooses the pair together: cells stay square to
3 % on 16:9 or 16:10 screens, and their count may stray up to ~20 % from the
wanted one. `Fft2D` throws on any other size.

Struct layouts in the WGSL (`World`, `Step`, `Rule`…) are filled by hand in
the engines, with their byte sizes exported next to the shaders: change both
together.

Perf notes: neighbors wrap with `wrapNear` (two selects,
[src/gpu/pipelines.ts](src/gpu/pipelines.ts)), not integer `%`: in WebGL2,
per-tap integer modulo made the affinity pass ~3× slower. With the FFT the
affinity's cost no longer depends on the kernels' size; it grows with the
cells, and sides with large prime factors (3, 5) cost more than powers of
two. A Flow step at 120 000 cells takes about 1.2 ms on an M5 Pro (4.9 ms in
WebGL2). The definition (`ArtParams.cells`, [src/params.ts](src/params.ts):
70 000, 120 000 or 170 000 cells, chosen in the panel; changing it reloads the
world from the same seed) is the main lever. Tried and dropped: a tiled
affinity (the texture cache already did its work; the FFT replaced it
since), and 16 × 16 workgroups for the per-cell passes (no faster than
8 × 8; 4 × 4 is twice as slow).
`main.ts` runs `SPEED` (3) steps per frame at 60 frames a second (so the pace
does not depend on the screen's rate); it lowers that, then coarsens cells (the world
then starts over from its seed; cells stay coarse for the rest of the visit),
when frames run long.

## Classic Lenia

Code: [src/sim/classic.ts](src/sim/classic.ts), shaders in
[src/sim/classicWgsl.ts](src/sim/classicWgsl.ts), rules and kernels in
[src/sim/classicRule.ts](src/sim/classicRule.ts) (with Bert Chan's MIT
license: the curated creatures, rule + exact pattern, are his). A classic
genome is a rule and, optionally, a pattern, written as a code
([src/sim/classicCode.ts](src/sim/classicCode.ts)) like a Flow one: version
64 (Flow versions stay below 64, so one `#genome=` key serves both;
`codeEngine` reads the first byte), every rule number on 16 bits, then the
pattern's cells on 8 bits, a 0 followed by its run of zeros. Deflate
(`CompressionStream`) would save 5 to 30 % more but is asynchronous, and
worlds load synchronously. The curated codes are 1000 to 1900 characters,
the rule alone 20 to 150 a kernel. Without a pattern, `seed` sows noisy
patches (`seedWorld`, each about the rule's radius) in the channels the
rule writes; most rules then die out or flood, and are sown again.
A rule is a list of kernels, each reading one channel and feeding one:
`A_dest <- clip(A_dest + dt * sum_k w_k G_k(K_k * A_source), 0, 1)`, with
polynomial rings and growth. The potentials `K_k * A` come from the same
`FftConvolution` ([src/gpu/convolution.ts](src/gpu/convolution.ts)) as Flow
Lenia; `CLASSIC_WGSL` only applies the growth (3.5 to 8 times faster than a
direct sum over each kernel, the more so for big kernels). Matter is not conserved. Kernel radii are not
rounded to whole cells, as in Bert Chan's code (main rounded them). Both
engines implement `Simulation`
([src/sim/simulation.ts](src/sim/simulation.ts)); `main.ts` switches engine
when a world loads, and the renderer never knows which one runs.
- Each curated creature sets, in worlds.json beside its code (they are not
  the genome; 1 when absent, and for a code from a link), `copies` (sown apart), `zoom` (its rule's radius and its
  pattern, read bilinearly, are scaled by it on cells of the usual size: it
  shows bigger, as sharp as the others. Bigger cells, tried first, cost less
  but looked coarse; the Aquarium creatures, since removed, held at zoom 2 either way) and `exposure` (Menagerie's matter is dense in all
  three channels and burns to white at 1).
- Only one copy of Hydrogeminium natans is sown: two copies that collide flood
  the whole field within ~1500 steps. Alone it ran 30 000 steps at constant mass.
- Aquarium swarm and replicator (three channels, 15 kernels) were curated
  until 2026-12-31, then dropped for Menagerie, livelier. "Aquarium" is not
  a species: it is the word at the head of Chan's 233.json.
- Two curated classic worlds are culture's finds (see Culture): Proliferation
  (from Colony) and Heartbeat (from Menagerie's limus). Their `species`
  ("Found #94 (culture)", "limus (culture)") keeps "d’après Bert Chan" on
  their cartel: rule and pattern start from his.
- Curated classic worlds are named after their creature (Hydrogeminium natans,
  Catenopteryx increscens…, its `species` in worlds.json; the cartel shows
  their genome's print, like any other, and ends with "d’après Bert Chan";
  another classic genome gets the `unknownClassic` text); their ids
  (`swimmer`, `colony`, `chain`) stay as they were.
- Colony ("division well", found #94 in Chan's 213.json) and Chain
  (Catenopteryx increscens, animals.json) came from a survey of 47 creatures
  of his catalogs whose kernels and growth match ours. Colony divides into
  about ten cells, then holds (15 000 steps). Chain grows until it floods the
  field (~9000 steps at 120 000 cells), then starts over. Two-channel
  swimmers from 221.json held only at full scale (R = 38), too heavy here;
  scaled down, or smaller ones, died within 12 000 steps.
- A world may sow several species of one rule: `cast` in worlds.json, a
  list of `{ genome, copies }` whose codes must hold the world's rule and a
  pattern (`castMember` checks it), sown beside the genome's own pattern,
  all kept as far apart as the largest. Menagerie (`menagerie`) is rule
  5N7KKM of Chan's 233.json (3 channels, 15 kernels, R = 24, dt = 1), whose
  12 recorded creatures share it; its genome is the rule alone, its cast
  24 creatures at zoom 0.7: two lithos (still stones), seven limus and
  seven gyrans (swimmers, alike on screen), four tardus (round, slow) and
  four eggs, which hatch into swimmers within 100 steps (a crowded seed
  places fewer: 30 tries per copy). Each species ran 10 000 steps alone at
  constant mass, at zoom 1. Collisions thin them fast, swimmers against
  swimmers most: 6 to 10 bodies are left after 1500 steps (~8 s), 5 after
  10 000, mostly stones; now and then a swimmer clings to a stone and
  circles it (Chan's lithos+gyrans). Zoom 0.6 lost more, 0.8 about as
  many; with 7 creatures at zoom 1, 1 to 5 were left.
- `needsReseed` (checked every 5 s) sows again, with a fresh seed, after a
  flood (matter over a quarter of the cells) or an extinction.
- `densityScale` (the seasons' `density`) has no effect on classic worlds.
- Moved onto codes on 2026-12-31: rule numbers moved by 6e-5 at most, cells
  not at all (Aquarium's, in hundredths, by 0.002). In a PyTorch copy of
  the step (scratch, not kept; 300 × 400 cells, three placements each), the
  old and rounded rules ran alike: Hydrogeminium at mass ~700 for 30 000
  steps, Chain flooding near 9000, the Aquarium copies holding. Colony grew
  there with both rules instead of holding: that copy is not the piece.
- A tap or a stroke sows noise, in every channel the rule writes; it
  mostly dies out.

## The visitor's touch

A tap sows a blob of one kind of matter; a drag sows it along its path, a
thin trace ([src/ui/pointer.ts](src/ui/pointer.ts) gives each frame's piece
of the stroke). Each tap and each stroke takes the next kind in turn. Both
go through `Simulation.sow(start, end, radius, amount)`, one pass per tap or
per frame of a stroke: the stamp shaders add matter around the segment
(`SEGMENT_WGSL`, [src/gpu/pipelines.ts](src/gpu/pipelines.ts)). A short piece
adds less (`length / (length + 2 radius)`), so a slow stroke lays down about
as much as a fast one. Flow matter is conserved, so what the visitor sows
stays: they can fill a world until it flattens into a spread-out layer (Next
or `G` starts afresh); that is theirs to see. Classic noise mostly dies out.
There is no stir any more: it moved matter without showing it.

## Worlds

- The curated list, with names and texts in every language, is data:
  [src/worlds.json](src/worlds.json) (`languages`: the first is the fallback).
  Each entry holds its rule as a `genome` code, Flow (see below; Pollen,
  Caravans and Tandems have 4 kinds of matter, Strangers 2) or classic (see
  Classic Lenia; its `engine` must match the code's). The
  interface's own words (settings, world panel, rule details) are there too, under `ui`
  (`uiText`); add a key to `UiKey` with each new one. Texts
  follow the browser's language (French when we lack it); `lang=en` in the
  URL hash forces one, and only then is it kept in the URL. A text has two
  lines, shown as paragraphs: this world's rule in plain words, then what
  happens there, said as what follows from it (fluent and didactic; the
  openings vary). What the model does is said once per
  model, at the top of the rule's details (`flowIntro`, `classicIntro`). Texts never name the matter by a color (each
  palette shows it differently): they write `[matière 2]` / `[matter 2]`, which
  `appendMatterText` ([src/ui/matter.ts](src/ui/matter.ts)) shows after a dot,
  in that matter's palette color; the rule details name it the same way. Rewrite it if a world's rule changes.
- Two things make a world: the **rule** (what the matter does) and the
  **seed** (the matter it starts from). A Flow rule is its **genome**, every
  kernel's numbers in the clear (`FlowWorld`,
  [src/sim/genome.ts](src/sim/genome.ts)), written as a **code**
  ([src/sim/genomeCode.ts](src/sim/genomeCode.ts)): a version byte, then
  every number on 16 bits over a fixed range, in base64url (~300, ~550 and
  ~870 characters with 2, 3 and 4 kinds of matter). Code and genome map one
  to one: a genome is rounded onto the code's grid before it runs
  (`worldFromGenome`), so a world runs exactly what its code says. The
  cartel shows a 6-character print of the code (`genomePrint`, FNV-1a: a
  label, never a key; `worldFromCode` finds a curated world by its code). Culture (culture/, the planned tool that grows creatures) will read and write the
  same code; change both together, and a new layout needs a new version.
  `randomGenome(channels)` draws one in the parameter ranges of the Flow
  Lenia paper: three self kernels per kind of matter, one per ordered pair,
  so 8 with 2 kinds, 15 with 3 and 24 with 4, the most `MAX_FLOW_KERNELS`
  allows. There are no rule numbers any more: until December 2026 a Flow
  rule was an integer that seeded that draw (mulberry32); the curated
  genomes are those draws, rounded onto the code, and the surveys below
  still name them by their old numbers.
- The seed only places the initial matter (`Simulation.seed(rng)`;
  [src/sim/seed.ts](src/sim/seed.ts) for Flow, the creature's place and
  facing for classic, or noise when its genome has no pattern). It is drawn at random on each load unless the URL gives
  one. The same seed gives the same start, not the same history: frame
  timing, the visitor and GPU rounding make runs drift apart.
- The URL (`worldHash`): `#lang=<code>` if the URL asked for one (only
  then: a shared link must not force the sharer's language), `world=<id>`
  for a curated world, `seed=<n>`, then `colors=<palette>` (kebab case:
  `hot-spring`) and `cells=<n>` (70000, 120000 or 170000) when they are not
  the default (`settingsHash`, [src/params.ts](src/params.ts)), and last,
  for any other world, `genome=<code>` (Flow or classic): the longest part,
  so a chat app that cuts the link spares the rest. Parameters are read by
  name, in any order.
  A link pasted in an open tab applies its colors and definition too. Keys are English
  whatever the language shown, and so are world ids (the English name).
- `WorldDeck` ([src/sim/worlds.ts](src/sim/worlds.ts)) deals the worlds (`N`, the
  button) in shuffled rounds: the curated worlds plus one random genome, never
  the first world of a visit. `randomWorld` gives that genome 4 kinds of matter
  one time in three, 2 one in six, else 3.
- Curated rules were surveyed with one start each; with seeds 11, 22 and 33
  every curated world still moved after 4000 steps, a few of them slowly.
  Checked again once rounded onto genome codes (~116 000 cells, share of
  matter that moves in 100 steps after 4000): 3 to 8 % for Constellations,
  the slowest, 5 to 11 % for Swarm, 25 to 39 % for Necklaces, Pollen and
  Caravans, 52 to 57 % for Strangers. Constellations and Caterpillars left
  the worlds on 2026-12-31, for Tandems.
- Tandems (291e5b) is culture's first find (on `feat/culture`), from a
  random 4-kind genome: near-gliders, bodies of about 60 % matter 2 and
  35 % matter 4, make 0.08 cells a step for 500 to 750 steps, then divide
  (seeds 11, 22, 33).
- A second survey (rules 41 to 400, seed 11) measured how far bodies travel:
  rules 1 to 40 mostly ripple in place, and no rule had true gliders (median
  speed at most ~0.01 cells per step; a glider would make 0.1 to 0.5).
  Rule 236, Necklaces, was the liveliest by eye: 30 to 43 % of its matter
  moves (seeds 11, 22, 33), against 7 to 31 % for Plankton.

## World panel and rule details

One panel ([src/ui/overlay.ts](src/ui/overlay.ts)), bottom left: the world's
name, a line under it as on a museum label (`worldCartel`: "Flow Lenia, génome 144618,
graine 11", or "Flow Lenia, 4 matières, génome ccfffc, graine 33", updated when the world is sown again), and its text, always
shown. The panel shows while the mouse moves and for 5 s after (`IDLE_MS`),
while the mouse rests on it (`:hover`, to read), and while the details are
open; nothing else times it. A link at the panel's foot, under the settings ("Comment ça
marche" / "How it works", the `showRule` word; the panel's bottom anchors it,
so it never moves), or `P`, unfolds between the text and the settings, with a short animation, the rule's details
([src/ui/ruleDetails.ts](src/ui/ruleDetails.ts)): what the model does, then
its steps, verbs that end the intro's sentence ("At each point and each
moment, they:" perceive, judge, choose their way, move; classic: perceives,
judges, grows or fades), each with a sentence and its formula, then each
kernel in a sentence ("matter 2 seeks a density of 0.14 of matter 1, within
12 cells"; "of itself" when it looks at its own kind; its other numbers
small) beside a drawing of its rings, then, for a Flow world, the
genome's whole code, small, with a "copier" button; the
words are `ui` keys in worlds.json. The panel then widens and stays until
closed. The visitor's word
for a kernel is **perception** (in the texts too): it looks at one kind of
matter in rings around each point and acts on one kind. The equations are
written by hand, in MathML built with [src/ui/math.ts](src/ui/math.ts) (set
in the system's math font: STIX Two Math on Apple systems, Cambria Math on
Windows; each part of a formula wraps on its own line when the panel is
narrow): rewrite them, and their sentences, if a shader's formula changes.

## Rendering

[src/render/](src/render/): `display.ts` (a half-float copy of the field,
which the sampler can filter without an optional feature, then scene +
composite), `bloom.ts`,
`palettes.ts` (`PALETTES`, offered in the panel as "Couleurs" / "Colors", named after places where bacteria live, their names `ui` words: Lagoon, the default, Abyss and Hot spring glow; Salt marsh is ink on paper; each has a fourth color, for worlds with a fourth kind of matter; the texts keep their dark backdrop on every palette), and `renderWgsl.ts`. Colors are sRGB hex in the palette, converted to
linear; the composite converts back. The `ink` value mixes the additive light
mode (0) with the subtractive ink mode (1).

## Page and sharing

`index.html` holds the title ("lenia · adrien carpentier", as on the
author's other sites), description, canonical URL
(https://lenia.adriencarpentier.com/) and Open Graph tags. [public/](public/):
`favicon.svg` (a soft creature in the Lagoon colors: a body of matter 1, a
halo of matter 2, a nucleus of matter 3; `favicon.ico`,
48 px, and `apple-touch-icon.png`, 180 px, are renders of it) and
`og-image.jpg` (1200 × 630: Pollen in Hot spring, seed 11 after 3000 steps,
with "Artificial life simulation" in Iowan Old Style italic, bottom left, on
a dark gradient). They were rendered once in a headless browser, with
no script kept: redo them if the palette or the worlds change.

The panel's foot ends with the speaker, then the version ([src/ui/version.ts](src/ui/version.ts)): `git
describe --tags` at build time (`__VERSION__`, defined in `vite.config.ts`), "v0.5.0" on a tag, else
only the commit ("00711cd"), linked to the GitHub repository. CI checks out with
`fetch-depth: 0` for the tags; without git the link shows "Code source".

## Music

One track, looped for every world: "Dark Ambient Drone" by Tsorthan Grove
(CC BY 4.0, https://opengameart.org/content/dark-ambient-drone), in
`public/audio/dark-ambient-drone.m4a`: AAC at 96 kbit/s, made with
`afconvert` from the author's 24-bit FLAC loop (32 MB, not kept here). The
file records the encoder delay, and Chrome decodes it to the loop's exact
length (14 745 577 samples), so Web Audio loops it without a seam
([src/audio/music.ts](src/audio/music.ts), 2.5 s fades). It is off until the
visitor taps the speaker at the panel's foot ([src/ui/sound.ts](src/ui/sound.ts)):
browsers start sound only after a gesture. The credit shows beside the
speaker while the music plays; CC BY asks for it, keep it.

## Seasons

[src/cycles.ts](src/cycles.ts): a loop of four seasons (hold 70 s, fade 30 s)
plus a slow breath of the exposure. Each season scales the ambiance (exposure,
trail, bloom, core, vignette) and two simulation levers. `tempo` multiplies
steps per second (time only, no change to the physics). `density` multiplies the
world's `theta` through `FlowSimulation.densityScale`. Keep `density` near 1:
the curated worlds were surveyed at `theta = 1`.

## Plans

Ideas for later, not started, are in [docs/plans/](docs/plans/). Update their
status line, or delete the file, when one gets built.

## Culture

[culture/](culture/) grows Flow and classic creatures by searching genomes, in Python
(plan and later steps: [docs/plans/culture.md](docs/plans/culture.md)).
It is a uv project (Python 3.14, PyTorch, cmaes, numpy, scipy, tqdm; Ruff's
default rules, 100-character lines): `cd culture`, then `uv sync`,
`uv run ruff format . && uv run ruff check .`, `uv run pytest` (3 s), and
`uv run lenia-culture …`:
`bench [--classic]`, `run --from <world id | world id/n (its cast) | code | random --matter n
[--classic]> [--sow pattern|noise]`, `resume
<name>`, `best <name>` (the best code and its `#genome=` link), `rescore
<targets…>` (below). Runs are
written to `culture/runs/<name>/` (gitignored): config.json, state.pkl
(rewritten each generation, so `resume` goes on after a sleep or a crash;
overnight, `caffeinate -i uv run lenia-culture run …`) and log.jsonl.
Each generation also rewrites `culture/finds/<name>.json`, kept in git:
the search (start code, objective with its `version`, seeds, population,
sigma), the best genome with its measures, code and link, and the curve of
scores. Commit it: it is how a run is read on another machine, started
again (`run --from <its best code>`), and not run twice: `run` refuses a
search finds/ already holds (`--again` overrides). Raise the objective's
`version` whenever its score changes. A find also keeps its `leaders`: the
best genomes of its generations (5, each code once), for `rescore`.
- `rescore` ([rescore.py](culture/lenia_culture/rescore.py)) scores
  genomes again, on seeds 11 to 66, 3 times each (`--seeds`,
  `--repeats`): `curated` (every curated world as the piece sows it), a
  find's name (its leaders, `--top`), a world id or a code. It prints and
  writes to `finds/rescores/<name>.json` each genome's worst of seeds per
  repeat (what a search sees) and every seed's scores. A search keeps its 3
  seeds and its pace; a find is judged by its rescore before it is looked
  at in the piece. Measured on the curated worlds (2026-12-31,
  `finds/rescores/noise-2026-12-31.json`): classic scores repeat exactly;
  a Flow score varies by a factor of ~2.4 between repeats (over 11 one
  time in ten), so two Flow genomes within a factor of 3 are not told
  apart; and seeds 44 to 66 sink genomes the search's seeds rated well
  (117998 dies on seed 44). Tandems scores best of the Flow worlds
  (3.1e-4), Pollen next; Hydrogeminium and Chain 0.15.
- Parity with the piece is tested (culture/tests/), against fixtures the
  piece writes: `bun culture/tools/dump_genomes.ts` (every curated code,
  Menagerie's cast too, as TS decodes it, and each kernel's footprint,
  center row and sum of squares) and `bun culture/tools/dump_fields.ts`
  (it starts Vite and a headless Chrome for Testing from Playwright's
  cache, or `$CHROME`, and keeps `lenia.dump()`'s fields: Pollen,
  Necklaces, Strangers, Colony and a limus of Menagerie, 64², seed 11).
  Run them again, and the tests, when a code, a kernel, a shader or one of
  those worlds changes. When written (2026-12-31, Apple Metal, which gave
  the same bytes twice): one PyTorch step matched WebGPU to 3e-6 in every
  world, on CPU, on MPS and compiled; after 100 steps classic fields
  still matched to 1e-4, while Flow fields had parted (Pollen by 1.3 in
  places), their mass per kind of matter alike to 1e-5 and their
  histograms to 0.5 % of the cells.
- [genome.py](culture/lenia_culture/genome.py) reads and writes the genome
  code exactly as genomeCode.ts does (checked: the 14 curated codes decode
  to the same numbers and the same prints). The search vector is each
  number's 16-bit value over 65 536, so every candidate is a code.
  Links put the code last, as the piece does (`search.link`).
- Classic Lenia: [classic_genome.py](culture/lenia_culture/classic_genome.py)
  reads and writes classic codes as classicCode.ts does (the 5 curated codes
  decode to the TS numbers to 7e-8 and encode back to themselves; the
  search vector is dt, then each kernel's size, mu, sigma, weight and
  peaks; radius, links, ring counts and pattern stay the start's), and
  [classic.py](culture/lenia_culture/classic.py) is the classic step on a
  batch (kernel weights match `buildClassicKernel` to 7e-9): 72 worlds of
  192² take 15 ms a step (~1 min a generation). [model.py](culture/lenia_culture/model.py)
  picks Flow or classic by the start code's version byte. A classic world
  starts from one copy of its pattern, placed and turned as the piece does
  (as a link opens it: one copy, zoom 1), or, with `--sow noise` or no
  pattern, from `patches` about the rule's radius in the channels it
  writes; a search sown with noise drops the start's pattern, so its finds
  are sown with noise in the piece too. The glider objective serves both
  models: classic extinctions and floods score 0. Hydrogeminium natans
  scores 0.16 (0.42 cells a step, mass 698 held to 1 %), Aquarium swarm
  7e-4. Classic creatures are fragile: around a living one, 33 to 42 % of
  candidates live at sigma 0.01 and 12 to 17 % at 0.03, so `run` defaults
  to 0.01 for classic (0.1 for Flow). `random --classic --matter n` (1 to 3)
  draws 3 self kernels per kind and one per ordered pair, sigma a share of
  mu, as in Chan's catalogs; from noise (48 rules each, seed 11, 3000 steps)
  6, 2 and 4 of 48 lived with 1, 2 and 3 kinds, the rest flooded or died;
  one single-kind rule glided at 0.15 cells a step. A 3-generation test
  from Aquarium swarm reached 0.033 in its first generation.
- [flow.py](culture/lenia_culture/flow.py) is the Flow step on a batch of
  worlds `(B, C, H, W)`, one genome each, with the constants of
  [constants.py](culture/lenia_culture/constants.py) (each names its TS
  file: change them with the piece). Kernel weights match
  `buildFlowKernel` to 3e-7. Reintegration scatters each cell's square to
  the 3 × 3 cells it can touch instead of gathering over 11 × 11: the same
  sums, in another order. The step is compiled with `torch.compile`: on
  an M5 Pro (MPS), 72 worlds of 128² take 12 ms a step with 3 kinds of
  matter and 22 ms with 4 (33 ms and more without compiling), 72 worlds of
  192² about 47 ms with either (~2.5 min a generation); total matter
  drifts ~1e-5 over 200 steps. Runs are not reproducible: `scatter_add`
  sums in a varying order on the GPU and the dynamics amplify it, so the
  same genome scores differently twice (Pollen's slowest seed measured
  0.036 then 0.091 cells a step); judge a find by scoring it again.
- [objectives/glider.py](culture/lenia_culture/objectives/glider.py): a
  192² torus sown as the piece sows ([seed.py](culture/lenia_culture/seed.py):
  one patch per 4500 cells, each favoring one kind of matter), 1000 steps,
  then a reading every 25 steps for 2000 (every 50 until version 3). Every body
  ([bodies.py](culture/lenia_culture/bodies.py): joined across the edges,
  mass 3 or more) is followed from reading to reading, making tracks; a
  world scores its best track: speed² × mass stability × shape stability ×
  visibility (mass / (mass + 50)) × the share of the time it lasts, 0 on
  extinction or when over a quarter of the cells hold matter; a body is
  followed up to 1.5 cells a step (0.6 until version 3, which the search
  from Menagerie's limus hit in 3 generations); a genome
  scores its worst of seeds 11, 22, 33. Speed counts twice so that a big
  drifting blob never beats a glider. Two traps found by the first run,
  from Pollen with one central patch: a single patch only closes into a
  still ring, and Pollen's near-gliders are specks of mass ~9 (0.09 to 0.14
  cells a step) that following the heaviest body never saw. With this
  objective, the curated worlds score 3 to 75 times the random genomes
  tried (Necklaces and Pollen first). New goals are new objectives.
- Speed is not what makes a find interesting here (a glider at 1.3 cells
  a step, found from Menagerie's limus in 2 generations, would cross the
  screen in 2 s): the goals are division and pulsation (`run` and
  `rescore` take `--objective glider|division|pulsation`). Both were
  calibrated on the curated worlds (192², seeds 11, 22, 33):
  - [division.py](culture/lenia_culture/objectives/division.py): from
    the start, a reading every 25 steps for 3000. A body that vanishes
    while two bodies near it weigh its mass (up to twice it: classic
    halves grow fast) has split, if both halves last 200 steps; the split
    scores (likeness of the halves × how far they grew back to the
    parent's mass × to its shape)². Colony scores 0.2 to 1.8 (1 to 7
    splits a seed), the gliders and Menagerie's creatures 0; Flow halves
    cannot grow back (matter is conserved), and most Flow worlds score
    0 to 0.5 from fragments, Necklaces up to 1.5. Since version 2
    (2027-01-01) a parent must weigh a quarter of the heaviest body of its
    reading: in version 1, a run from Heartbeat (`heartbeat-division-1`,
    stopped at generation 27) found a glider of mass 1600 whose grains of
    20 to 70, flickering around it, "split" 60 times (score 3.5). Version
    2 scores that glider 0, Proliferation 21 and the Colony run's leaders
    17 to 22 on their worst seed, as before.
  - [pulsation.py](culture/lenia_culture/objectives/pulsation.py): after
    1000 steps, a reading every 10 for 2000. Along each track, the mass
    and the radius, detrended: regularity (the autocorrelation's first
    peak past zero)² × a² / (a² + 0.1²), a the swing over the mean. No
    curated world breathes visibly: Menagerie's swimmers keep a perfect
    55-step cycle (0.95) that swings by 0.5 % of their mass (score
    0.002); Colony and Tandems score 0.01 to 0.03.
- [search.py](culture/lenia_culture/search.py): sep-CMA-ES, 24 candidates
  a generation (× 3 seeds = one batch), IPOP restarts from the best so far.
  Candidates are ranked by their worst seed, then, among equals, by their
  mean over the seeds (`rank_key`, since 2027-01-01): where every
  candidate scores 0 on some seed, one that succeeds on another still
  leads the search. From Heartbeat, no candidate split on all three seeds
  (2 of 288 variants split on one); with the tie-break, the first
  generation had one that did.
  A run searches with one number of kinds of matter, its start's.
- First find: Tandems (291e5b), from a random 4-kind genome in 4
  generations (`finds/random4-first.json`). Its near-gliders are bodies
  of about 60 % matter 2 and 35 % matter 4, mass 140 to 230: 0.08 cells a
  step for 500 to 750 steps, then they divide (seeds 11, 22, 33); bodies of
  matter 2 alone move at 0.02 to 0.04. Its score is 1 to 8 times
  Necklaces' and Pollen's over seeds 11 to 66. Kept after a look in the
  piece.
- A run from Tandems (15 generations, sigma 0.05, `finds/tandems-1.json`)
  found 117998, not curated: with seeds 11, 33 and 55 its bodies (about
  55 % matter 2, 28 % matter 4, 17 % matter 3, mass 65 to 80) make 0.13 to
  0.14 cells a step for 950 to 1200 steps, the first in a glider's range;
  with seeds 22, 44 and 66 almost nothing moves. It won its search by luck
  on its worst seed: scored again, its worst seed fell from 23e-4 to 0.1e-4.
- First division run, from Colony (200 generations, 22 s each,
  `finds/colony-division-1.json`): its best splits 53 times in 3000 steps
  on its worst seed (score 25.5); its 5 leaders, scored again on seeds 11
  to 66, keep 14.5 to 21.6 on their worst seed (0f0c24 the steadiest),
  where Colony itself scores 0 to 1.5: its slow splits come and go with
  rounding. Curated on 2027-01-01 as Proliferation (`proliferation`): in
  the piece (~124 000 cells, seeds 11, 22, 33) its cells divide on and on,
  5 bodies to about 115 and 19 % of the cells by 4000 steps, so it floods
  and is sown again after ~5000 steps (~30 s).
- First pulsation run, from Menagerie's limus (`finds/limus-pulsation-1.json`,
  200 generations, ~55 s each): by generation 17 a limus (0863fe) swings
  its mass by 14 % on a 200-step cycle, regular to 0.99 (score 0.63, the
  limus 0.002); nothing beat it after. Scored again on seeds 11 to 66,
  its 5 leaders hold 0.59 to 0.63 on every seed
  (`finds/rescores/limus-pulsation-1-menagerie-2-pulsation.json`). Seen
  in the piece (2027-01-01): liked; it swims too (0.56 cells a step on
  seed 22, `finds/rescores/pulsation-0863fe-glider.json`). Curated as
  Heartbeat (`heartbeat`, one copy, zoom 1, exposure 1, as its link shows
  it): in the piece (seeds 11, 22, 33) its mass held 1150 to 1440 for
  4000 steps.
- Every find must be checked in the piece (its link, seeds 11, 22, 33, 4000
  steps) before it gets a name: the two physics drift apart.

## Dev hooks

In dev only, `window.lenia` exposes `load(id | code | genome, seed?)` (a
curated world id, a genome code, Flow or classic, or a `FlowWorld`, and an optional seed), `steps(n)`, `field()` (the field read back, RGBA floats) and
`mass()` (both return a promise: GPU readback is asynchronous),
`timings()` (GPU ms per compute pass since the last call, from timestamp
queries; the first call starts timing; render-pass timestamps are wrong
under Metal, ignore them), `grid`, `preview(look)` (show another
`Ambiance`, for tuning), `season(i)` (jump to a season), `cycle`, `params`,
`gpu` and `sim` (the active engine), for scripted surveys of worlds.
`dump(steps, seed?, size = 64)` runs the loaded world (Flow, or classic
with one copy of its pattern at zoom 1) on its own grid and returns its
code and its first and last fields (base64 rgba32float), for culture's
parity tests.

## Survey of 2 and 4 kinds of matter

Rules 1 to 200, seed 11, 3000 steps, ~72 000 cells, then the best with seeds
22 and 33 (4000 steps); measured with the dev hooks from a headless browser
(no script kept). Share of matter that moves in 100 steps, median: 8 % with 2
kinds, 17 % with 4, 13 % for the curated 3-kind worlds. With 4 kinds, rules
103 and 21 have bodies that keep mass and heading while moving ~0.1 and ~0.085
cells per step, with all three seeds (the first near-gliders found); 98 too,
but not with seed 33. With 2 kinds, 59 (51 to 55 % moves) and 93 are the
liveliest, 60 and 128 have a few slow movers. Curated from it: Pollen (103,
4 kinds), Caravans (21, 4 kinds) and Strangers (59, 2 kinds).
