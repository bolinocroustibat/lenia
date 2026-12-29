/** What the visitor can change. Everything else belongs to the world or the ambiance. */
export interface ArtParams {
	/** Simulation steps per frame at 60 frames a second: the pace is the same on any screen. */
	speed: number
	/** Cells the field aims for; bigger screens get bigger cells, so the composition holds. */
	cells: number
	/** Name of the palette (render/palettes.ts). */
	palette: string
	paused: boolean
}

export function createArtParams(): ArtParams {
	return { speed: 2.5, cells: 120_000, palette: "Lagune", paused: false }
}
