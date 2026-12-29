/** A stir from the pointer, in cells and cells per step. */
export interface Stir {
	x: number
	y: number
	vx: number
	vy: number
	radius: number
}

/**
 * What the page needs from an engine. Flow Lenia and classic Lenia both
 * keep their matter in an rgba32float field, RGB = three kinds of matter, so
 * the renderer and the seasons do not know which one runs.
 */
export interface Simulation {
	/** Multiplies the world's density threshold (see Season.density). */
	densityScale: number
	readonly gridWidth: number
	readonly gridHeight: number
	/** The current matter, rgba32float with matter in RGB. Row 0 is the top. */
	readonly fieldTexture: GPUTexture
	/** Replace the grids. An existing field is stretched into the new size. */
	resize(width: number, height: number): void
	/** Fresh matter for the loaded world, drawn from `rng` (the world's seed). */
	seed(rng: () => number): void
	/** Add a blob of matter around (x, y), in cells. */
	sow(x: number, y: number, radius: number, amount: readonly number[]): void
	step(stir: Stir | undefined): void
	/**
	 * For engines whose matter is not conserved: true when the world has
	 * flooded or died out and should be sown again. Reads the field back.
	 */
	needsReseed?(): Promise<boolean>
	/** Total matter per channel. Reads the field back: debug only. */
	mass(): Promise<[number, number, number]>
	dispose(): void
}
