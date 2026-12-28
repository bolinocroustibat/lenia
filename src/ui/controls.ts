import { Pane } from "tweakpane"
import type { ArtParams } from "../params"
import { AMBIANCES } from "../render/palettes"

export interface ArtControls {
	/** Re-read params after a keyboard shortcut changed them. */
	refresh: () => void
	dispose: () => void
}

export interface ControlActions {
	onAmbiance: (index: number) => void
	onNewWorld: () => void
}

export function mountControls(
	params: ArtParams,
	actions: ControlActions,
): ArtControls {
	const pane = new Pane({ title: "Lenia", expanded: false })
	pane.element.classList.add("art-pane")

	const options = Object.fromEntries(
		AMBIANCES.map((ambiance, index) => [ambiance.name, index]),
	)
	pane
		.addBinding(params, "ambiance", { label: "Ambiance", options })
		.on("change", (event: { value: number }) => actions.onAmbiance(event.value))
	pane.addBinding(params, "drift", { label: "Dérive" })
	pane.addBinding(params, "speed", {
		label: "Vitesse",
		min: 0.25,
		max: 4,
		step: 0.25,
	})
	pane.addButton({ title: "Nouveau monde" }).on("click", actions.onNewWorld)
	const pause = pane.addButton({ title: pauseTitle(params) })
	pause.on("click", () => {
		params.paused = !params.paused
		pause.title = pauseTitle(params)
	})

	return {
		refresh: () => {
			pane.refresh()
			pause.title = pauseTitle(params)
		},
		dispose: () => pane.dispose(),
	}
}

function pauseTitle(params: ArtParams): string {
	return params.paused ? "Lecture" : "Pause"
}
