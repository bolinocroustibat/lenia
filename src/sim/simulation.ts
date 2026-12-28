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
 * keep their matter in an RGBA32F field, RGB = three kinds of matter, so the
 * renderer and the seasons do not know which one runs.
 */
export interface Simulation {
	/** Multiplies the world's density threshold (see Season.density). */
	densityScale: number
	readonly gridWidth: number
	readonly gridHeight: number
	/** The current matter, RGBA32F with matter in RGB. */
	readonly fieldTexture: WebGLTexture
	/** Sampler for reading the field smoothly on screen. */
	readonly linearSampler: WebGLSampler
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
	needsReseed?(): boolean
	/** Total matter per channel. Reads the field back: debug only. */
	mass(): [number, number, number]
	dispose(): void
}
