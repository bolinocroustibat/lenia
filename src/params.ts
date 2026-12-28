/** What the visitor can change. Everything else belongs to the world or the ambiance. */
export interface ArtParams {
	/** Index into AMBIANCES. */
	ambiance: number
	/** Slowly move from one ambiance to the next. */
	drift: boolean
	/** Simulation steps per frame (fractional values spread over frames). */
	speed: number
	paused: boolean
}

export function createArtParams(): ArtParams {
	return { ambiance: 0, drift: false, speed: 1.5, paused: false }
}
