"""The piece's numbers, each with the TypeScript file it comes from.

Change them together with the piece: a mismatch makes culture grow creatures
that behave otherwise in WebGPU.
"""

# src/sim/flow.ts
FLOW_DT = 0.2
"""Flow Lenia time step."""
SPREAD = 0.65
"""Half side of the square each cell's matter is spread over when it moves."""

# src/sim/flowWgsl.ts
REINTEGRATION_RADIUS = 5
"""Matter moves at most this many cells per step."""
MAX_STEP = REINTEGRATION_RADIUS - SPREAD
"""Each component of the displacement is clipped to this."""

# src/sim/genome.ts
CHANNELS = 3
"""Kinds of matter of most curated worlds."""
MAX_CHANNELS = 4
"""The field's four components: the most kinds of matter a world holds."""
MAX_FLOW_KERNELS = 24
"""Kernels the affinity reads at most."""
KERNEL_SCALE = 13
"""Nominal radius, in cells, of a kernel with r = 1."""
KERNEL_CUTOFF = 1.25
"""Kernels are cut where the soft edge has faded, at D = 1.25."""

# src/sim/flow.ts, setWorld
MIN_SIGMA = 1e-4
"""Growth widths are clamped to this before the shader divides by them."""

# src/sim/seed.ts
PATCH_RADIUS = (0.8, 1.5)
"""A seed patch's radius, in units of KERNEL_SCALE."""
CELLS_PER_PATCH = 4500
"""Cells of field per initial patch of matter."""

# src/sim/classicRule.ts, classicCode.ts
CLASSIC_CHANNELS = 3
"""Classic Lenia works on the field's first three components."""
MAX_CLASSIC_KERNELS = 16
"""Kernels a classic rule may have."""
MAX_RINGS = 4
"""Polynomial rings a classic kernel may have."""

# src/sim/classic.ts, setGenome
CLASSIC_MIN_SIGMA = 1e-4
"""Classic growth widths are clamped to this."""
