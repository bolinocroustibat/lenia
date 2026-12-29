# Plans

Ideas for making the piece more visually artistic, kept for later. Each file
says what it is for, what already exists in the code, a design, the new knobs,
and the costs and risks. None of the look plans is started. The engine plan, about speed rather than looks, is done; its file keeps the measures.

| Plan                                          | In short                                               | Effort        |
| --------------------------------------------- | ------------------------------------------------------ | ------------- |
| [Flow tracers](flow-tracers.md)               | particles ride the flow and leave luminous filaments   | medium        |
| [Color by speed](speed-coloring.md)           | still matter smolders, moving matter lights up         | low to medium |
| [Afterglow per channel](channel-afterglow.md) | each kind of matter fades at its own rate, comet tails | low           |
| [Isolines](isolines.md)                       | contour lines on the density, topographic or engraved  | low           |
| [Dithering and halftone](dithering.md)        | 1-bit monitor, risograph or newspaper texture          | low           |

Engine:

| Plan                | In short                                                  | Effort |
| ------------------- | --------------------------------------------------------- | ------ |
| [WebGPU](webgpu.md) | port to WebGPU, then tiled convolutions and FFT for speed | done   |

Done so far on this track: the single _Phosphore_ ambiance, and the seasons
([src/cycles.ts](../../src/cycles.ts)).
