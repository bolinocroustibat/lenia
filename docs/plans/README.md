# Plans

Ideas for making the piece more visually artistic, kept for later. Each file
says what it is for, what already exists in the code, a design, the new knobs,
and the costs and risks. None of them is started.

| Plan | In short | Effort |
| --- | --- | --- |
| [Flow tracers](flow-tracers.md) | particles ride the flow and leave luminous filaments | medium |
| [Color by speed](speed-coloring.md) | still matter smolders, moving matter lights up | low to medium |
| [Afterglow per channel](channel-afterglow.md) | each kind of matter fades at its own rate, comet tails | low |
| [Isolines](isolines.md) | contour lines on the density, topographic or engraved | low |

Done so far on this track: the single _Phosphore_ ambiance, the seasons
([src/cycles.ts](../../src/cycles.ts)), and dithering (`COMPOSITE_FRAG` in
[src/render/renderGlsl.ts](../../src/render/renderGlsl.ts)).
