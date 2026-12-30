# Plan: a genome for classic Lenia

Status: not started.

## Intent

Write a classic Lenia rule as a code, the way a Flow rule is one: every
number in the clear, in a URL. Today a classic world can only name one of
five creatures compiled into the piece (`CREATURES`,
[src/sim/worlds.ts](../../src/sim/worlds.ts)); nothing outside the code
can describe a new one. With a code:

- a classic creature can be shared by link (`#genome=…`), like a Flow one;
- the curated classic worlds become data in worlds.json, as the Flow ones
  did;
- culture ([culture.md](culture.md)) could later grow classic creatures,
  multichannel ones above all (Chan's Aquarium family is the least
  explored part of classic Lenia).

## What exists

- A classic rule ([src/sim/classicCreatures.ts](../../src/sim/classicCreatures.ts)):
  `dt`, a base `radius` in cells, and up to `MAX_CLASSIC_KERNELS` (16)
  kernels, each with `source`, `dest` (channels 0 to 2), `mu`, `sigma`,
  `weight`, `size` (a fraction of the radius) and `peaks` (heights of its
  polynomial rings, 1 to 3 in the curated creatures).
- A creature adds a **pattern** (one layer per channel, two hex digits per
  cell over a `scale`) and three ways of showing it: `copies`, `zoom`,
  `exposure`.
- The Flow code ([src/sim/genomeCode.ts](../../src/sim/genomeCode.ts)):
  a version byte, then every number on 16 bits over a fixed range, in
  base64url; `worldFromGenome` rounds a genome onto the grid before it runs.

## The main point: rule and pattern

A Flow world lives from any patch: matter is conserved, so a seed of noise
always becomes something. A classic rule mostly does not: from noise, most
rules die out or flood the field, and the curated creatures live only from
their exact pattern (Hydrogeminium natans, see AGENTS.md). So a classic
genome alone is often not enough to see the creature.

The code therefore has two parts:

1. **The rule**, always: small, ~10 to 30 bytes a kernel, so ~50 to
   ~600 characters.
2. **The pattern**, optional: the cells, 8 bits each, deflated
   (`CompressionStream`), then base64url. The curated patterns are 25 × 18
   × 3 (Aquarium) to 58 × 65 cells (Catenopteryx increscens): about
   1 to 5 kB before deflate, a long but valid URL.

Without a pattern, the world is sown with noise patches, as a Flow world is
(`seed.ts`), and `needsReseed` sows again after an extinction or a flood.
That is the honest way to show a random rule: most will not hold.

`copies`, `zoom` and `exposure` are not the rule: they stay in the world's
entry in worlds.json (with defaults for a bare code: 1, 1, 1).

## Design

- **One URL key.** `#genome=<code>` for both models; the code's first byte
  says which (Flow versions stay below 64, classic codes start at 64). One
  key, one print (`genomePrint`), one "copier" button in the rule details.
- **Layout** (version 64): version, channels (1 to 3), kernels, flags (bit
  0: a pattern follows), `dt` and `radius` (u16); per kernel `source × 4 +
dest` (u8), ring count (u8, 1 to 4), `size`, `mu`, `sigma`, `weight` and
  each peak (u16). Ranges to fix from Chan's catalogs (the survey of 47
  creatures in AGENTS.md is a good sample): roughly `dt` 0 to 1, `radius`
  2 to 64, `mu` 0 to 1, `sigma` 0 to 0.3, `weight` 0 to 8, `size` and
  peaks 0 to 1.
- **Pattern block:** width, height, layer count (u8 each, plus the channel
  of each layer), then the deflated cells.
- **The engine.** `ClassicSimulation` takes a rule and an optional pattern
  instead of a `ClassicCreature`; `worldFromGenome` dispatches on the
  version byte. The cartel reads "Lenia, génome xxxxxx, graine n"; it
  credits Bert Chan only for the curated creatures.
- **Curated worlds.** The five creatures become codes in worlds.json, with
  their `copies`, `zoom`, `exposure`; their ids stay. Check that each runs
  as before (Hydrogeminium natans alone for 30 000 steps at constant mass;
  Colony holds its ten cells).
- **The deck.** At first, no random classic rules in it: most would die at
  once. Later, perhaps rules drawn as Chan drew them (`sigma` tied to
  `mu`), if a short survey shows a decent share that lives from noise.

## Culture, later

A second part, in culture/: the classic step in PyTorch (simpler than
Flow's: convolution, growth, clip), the same code in `genome.py`, and
objectives for classic creatures. Two differences with Flow:

- the search must find the rule **and** a pattern: start from noise and
  keep what emerges (Chan's way), or evolve the pattern too;
- no conserved mass to judge stability by: a creature is stable when its
  mass holds by itself.

Single-channel classic Lenia is well explored (Chan's hundreds of species,
the Flowers team's automated searches). Multichannel rules, 2 or 3 kinds
of matter with 8 to 15 kernels, are where a find would be new.

## Costs and risks

- Effort: medium for the code and the piece; high for culture's part.
- Rounding onto 16 bits may change a fragile creature: check each curated
  one after the move, and widen a range or the bits if one breaks.
- Long URLs with a pattern: fine in browsers, may be cut by some chat
  apps. The rule alone stays short.
- The word "génome" now covers two models: the cartel names the model
  already ("Flow Lenia" / "Lenia"), which is enough.
