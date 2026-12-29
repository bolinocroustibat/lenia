import { type ListBladeApi, Pane } from "tweakpane"
import type { ArtParams } from "../params"
import { PALETTES } from "../render/palettes"
import { type UiKey, uiText } from "../sim/worlds"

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
	/** The grid's definition changed. */
	onDefinition: () => void
	/** A world picked in the selector, by id ("" for a random rule). */
	onPickWorld: (id: string) => void
}

export function mountControls(
	params: ArtParams,
	worlds: readonly WorldChoice[],
	actions: ControlActions,
	language: string,
): ArtControls {
	const t = (key: UiKey) => uiText(key, language)
	const pane = new Pane({ title: "Lenia", expanded: false })
	pane.element.classList.add("art-pane")

	pane.addBinding(params, "speed", {
		label: t("speed"),
		min: 0.25,
		max: 4,
		step: 0.25,
	})
	pane.addBinding(params, "palette", {
		label: t("palette"),
		options: Object.fromEntries(PALETTES.map((p) => [p.name, p.name])),
	})
	pane
		.addBinding(params, "cells", {
			label: t("definition"),
			options: {
				[t("low")]: 70_000,
				[t("medium")]: 120_000,
				[t("high")]: 170_000,
			},
		})
		.on("change", actions.onDefinition)
	const picker = pane.addBlade({
		view: "list",
		label: t("world"),
		options: [
			...worlds.map((world) => ({ text: world.name, value: world.id })),
			{ text: t("randomRule"), value: RANDOM_RULE },
		],
		value: worlds[0]?.id ?? RANDOM_RULE,
	}) as ListBladeApi<string>
	// Set when the selector follows a world loaded elsewhere (N, the URL…).
	let following = false
	picker.on("change", (event) => {
		if (!following) actions.onPickWorld(event.value)
	})
	pane.addButton({ title: t("newWorld") }).on("click", actions.onNewWorld)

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
