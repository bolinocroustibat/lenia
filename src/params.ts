/** What the visitor can change. Everything else belongs to the world or the ambiance. */
export interface ArtParams {
	/** Cells the field aims for; bigger screens get bigger cells, so the composition holds. */
	cells: number
	/** Name of the palette (render/palettes.ts). */
	palette: string
	paused: boolean
}

export function createArtParams(): ArtParams {
	return { cells: 120_000, palette: "lagoon", paused: false }
}
