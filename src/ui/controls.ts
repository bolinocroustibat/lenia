import { type ArtParams, CELL_CHOICES } from "../params"
import { PALETTES } from "../render/palettes"
import { type UiKey, uiText } from "../sim/worlds"

/** The settings, at the foot of the world panel. */
export interface ArtControls {
	element: HTMLElement
	/** Show the loaded world in the selector (no id: a random rule). */
	showWorld: (id: string | undefined) => void
	/** Show the palette and definition of `params` (a pasted link may change them). */
	showSettings: () => void
}

/** One curated world in the selector. */
export interface WorldChoice {
	id: string
	name: string
}

/** The selector's value for a random, never-seen rule. */
const RANDOM_RULE = ""

/** The words for CELL_CHOICES, in order. */
const DEFINITIONS: readonly UiKey[] = ["low", "medium", "high"]

export interface ControlActions {
	onNewWorld: () => void
	/** The grid's definition changed. */
	onDefinition: () => void
	/** A world picked in the selector, by id ("" for a random rule). */
	onPickWorld: (id: string) => void
}

const SVG = "http://www.w3.org/2000/svg"

/** A small line icon: `path` drawn in the text's color, on a 16 × 16 grid. */
export function icon(path: string, size: number): SVGSVGElement {
	const svg = document.createElementNS(SVG, "svg")
	svg.setAttribute("width", String(size))
	svg.setAttribute("height", String(size))
	svg.setAttribute("viewBox", "0 0 16 16")
	svg.setAttribute("aria-hidden", "true")
	const line = document.createElementNS(SVG, "path")
	line.setAttribute("d", path)
	line.setAttribute("fill", "none")
	line.setAttribute("stroke", "currentColor")
	line.setAttribute("stroke-width", "1.6")
	svg.append(line)
	return svg
}

/** A labeled selector; it lets go of the focus once used, so keys work again. */
function choice(
	label: string,
	options: readonly { text: string; value: string }[],
	value: string,
	onChange: (value: string) => void,
): { field: HTMLLabelElement; select: HTMLSelectElement } {
	const field = document.createElement("label")
	field.className = "world-field"
	const select = document.createElement("select")
	for (const option of options) {
		select.append(new Option(option.text, option.value))
	}
	select.value = value
	select.addEventListener("change", () => {
		onChange(select.value)
		select.blur()
	})
	// A box and a chevron, so it reads as something to pick from.
	const box = document.createElement("span")
	box.className = "world-select"
	box.append(select, icon("M3.5 6 L8 10.5 L12.5 6", 10))
	const name = document.createElement("span")
	name.textContent = label
	field.append(name, box)
	return { field, select }
}

export function createControls(
	params: ArtParams,
	worlds: readonly WorldChoice[],
	actions: ControlActions,
	language: string,
): ArtControls {
	const t = (key: UiKey) => uiText(key, language)
	const element = document.createElement("div")
	element.className = "world-controls"

	const world = choice(
		t("world"),
		[
			...worlds.map((entry) => ({ text: entry.name, value: entry.id })),
			{ text: t("randomRule"), value: RANDOM_RULE },
		],
		worlds[0]?.id ?? RANDOM_RULE,
		actions.onPickWorld,
	)
	const next = document.createElement("button")
	next.className = "world-next"
	next.append(icon("M2.5 8 L13 8 M9 4 L13 8 L9 12", 13), t("newWorld"))
	next.addEventListener("click", () => {
		actions.onNewWorld()
		next.blur()
	})
	const palette = choice(
		t("palette"),
		PALETTES.map((entry) => ({ text: t(entry.name), value: entry.name })),
		params.palette,
		(value) => {
			params.palette = value
		},
	)
	const definition = choice(
		t("definition"),
		CELL_CHOICES.map((cells, index) => ({
			text: t(DEFINITIONS[index] ?? "medium"),
			value: String(cells),
		})),
		String(params.cells),
		(value) => {
			params.cells = Number(value)
			actions.onDefinition()
		},
	)
	// One setting a line; the world's line ends with "Next".
	const worldLine = document.createElement("div")
	worldLine.className = "world-line"
	worldLine.append(world.field, next)
	element.append(worldLine, palette.field, definition.field)

	return {
		element,
		showWorld: (id) => {
			world.select.value = id ?? RANDOM_RULE
		},
		showSettings: () => {
			palette.select.value = params.palette
			definition.select.value = String(params.cells)
		},
	}
}
