/** A place on the field, in cells. */
export interface Point {
	x: number
	y: number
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
	/**
	 * Add matter within `radius` of the segment from-to, in cells: a tap's
	 * blob (from = to) or a piece of a stroke. `amount` is per kind of matter.
	 */
	sow(from: Point, to: Point, radius: number, amount: readonly number[]): void
	step(): void
	/**
	 * For engines whose matter is not conserved: true when the world has
	 * flooded or died out and should be sown again. Reads the field back.
	 */
	needsReseed?(): Promise<boolean>
	/** Total matter of each kind. Reads the field back: debug only. */
	mass(): Promise<number[]>
	dispose(): void
}
