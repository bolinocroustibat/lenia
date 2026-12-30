import { PALETTES } from "./render/palettes"

/** What the visitor can change. Everything else belongs to the world or the ambiance. */
export interface ArtParams {
	/** Cells the field aims for; bigger screens get bigger cells, so the composition holds. */
	cells: number
	/** Name of the palette (render/palettes.ts). */
	palette: string
	/** The ambient music (off until the visitor turns it on: browsers wait for a gesture). */
	sound: boolean
	paused: boolean
}

/** The definitions offered in the panel (low, medium, high). */
export const CELL_CHOICES = [70_000, 120_000, 170_000] as const

const DEFAULT_CELLS = 120_000
const DEFAULT_PALETTE = "lagoon"

export function createArtParams(): ArtParams {
	return {
		cells: DEFAULT_CELLS,
		palette: DEFAULT_PALETTE,
		sound: false,
		paused: false,
	}
}

/** A palette's name in the URL: `hotSpring` is `hot-spring`. */
function paletteId(name: string): string {
	return name.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`)
}

/** The settings a URL hash asks for (`colors=abyss`, `cells=170000`), when we offer them. */
export function settingsFromHash(
	hash: string,
): Partial<Pick<ArtParams, "cells" | "palette">> {
	const query = new URLSearchParams(hash.replace(/^#/, ""))
	const colors = query.get("colors")?.toLowerCase()
	const palette = PALETTES.find((entry) => paletteId(entry.name) === colors)
	const cells = Number(query.get("cells"))
	return {
		...(palette ? { palette: palette.name } : {}),
		...(CELL_CHOICES.some((choice) => choice === cells) ? { cells } : {}),
	}
}

/** The settings for the URL, each only when it is not the default: `&colors=abyss&cells=170000`. */
export function settingsHash(params: ArtParams): string {
	const colors =
		params.palette === DEFAULT_PALETTE
			? ""
			: `&colors=${paletteId(params.palette)}`
	const cells = params.cells === DEFAULT_CELLS ? "" : `&cells=${params.cells}`
	return `${colors}${cells}`
}
