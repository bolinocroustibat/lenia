import { type ListBladeApi, Pane } from "tweakpane"
import type { ArtParams } from "../params"
import { PALETTES } from "../render/palettes"

export interface ArtControls {
	/** Re-read params after a keyboard shortcut changed them. */
	refresh: () => void
	/** Show the loaded world in the selector (no id: a random rule). */
	showWorld: (id: string | undefined) => void
	dispose: () => void
}

/** One curated world in the selector. */
export interface WorldChoice {
	id: string
	name: string
}

/** The selector's value for a random, never-seen rule. */
const RANDOM_RULE = ""

export interface ControlActions {
	onNewWorld: () => void
	/** Open or close the sheet of the rule's parameters. */
	onToggleRule: () => void
	/** The grid's definition changed. */
	onDefinition: () => void
	/** A world picked in the selector, by id ("" for a random rule). */
	onPickWorld: (id: string) => void
}

export function mountControls(
	params: ArtParams,
	worlds: readonly WorldChoice[],
	actions: ControlActions,
): ArtControls {
	const pane = new Pane({ title: "Lenia", expanded: false })
	pane.element.classList.add("art-pane")

	pane.addBinding(params, "speed", {
		label: "Vitesse",
		min: 0.25,
		max: 4,
		step: 0.25,
	})
	pane.addBinding(params, "palette", {
		label: "Palette",
		options: Object.fromEntries(PALETTES.map((p) => [p.name, p.name])),
	})
	pane
		.addBinding(params, "cells", {
			label: "Définition",
			options: { Basse: 70_000, Moyenne: 120_000, Haute: 170_000 },
		})
		.on("change", actions.onDefinition)
	const picker = pane.addBlade({
		view: "list",
		label: "Monde",
		options: [
			...worlds.map((world) => ({ text: world.name, value: world.id })),
			{ text: "Règle au hasard", value: RANDOM_RULE },
		],
		value: worlds[0]?.id ?? RANDOM_RULE,
	}) as ListBladeApi<string>
	// Set when the selector follows a world loaded elsewhere (N, the URL…).
	let following = false
	picker.on("change", (event) => {
		if (!following) actions.onPickWorld(event.value)
	})
	pane.addButton({ title: "Nouveau monde" }).on("click", actions.onNewWorld)
	pane
		.addButton({ title: "Paramètres de la règle" })
		.on("click", actions.onToggleRule)

	return {
		refresh: () => pane.refresh(),
		showWorld: (id) => {
			following = true
			picker.value = id ?? RANDOM_RULE
			following = false
		},
		dispose: () => pane.dispose(),
	}
}
