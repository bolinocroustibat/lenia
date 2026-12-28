/** What the visitor can change. Everything else belongs to the world or the ambiance. */
export interface ArtParams {
	/** Simulation steps per frame (fractional values spread over frames). */
	speed: number
	paused: boolean
}

export function createArtParams(): ArtParams {
	return { speed: 2.5, paused: false }
}
