import { TRACK_PAGE } from "../audio/music"
import type { ArtParams } from "../params"
import { uiText } from "../sim/worlds"
import { icon } from "./controls"

/** A speaker, then sound waves (on) or a cross (off). */
const SPEAKER = "M2 6 H5 L9 3 V13 L5 10 H2 Z"
const WAVES = " M11.5 5.5 Q13.2 8 11.5 10.5 M13.2 3.8 Q16 8 13.2 12.2"
const MUTED = " M11.5 6 L15 10 M15 6 L11.5 10"

/**
 * The music's switch, a small speaker at the panel's foot, and the track's
 * credit (CC BY), shown beside it while the music plays.
 */
export function soundToggle(
	params: ArtParams,
	language: string,
	onChange: (on: boolean) => void,
): HTMLElement {
	const element = document.createElement("span")
	element.className = "world-sound"
	const button = document.createElement("button")
	button.className = "world-sound-toggle"
	const credit = document.createElement("a")
	credit.className = "world-credit"
	credit.href = TRACK_PAGE
	credit.target = "_blank"
	credit.rel = "noopener"
	credit.textContent = uiText("soundCredit", language)

	const show = () => {
		const label = uiText(params.sound ? "soundOff" : "soundOn", language)
		button.replaceChildren(icon(SPEAKER + (params.sound ? WAVES : MUTED), 18))
		button.title = label
		button.setAttribute("aria-label", label)
		button.setAttribute("aria-pressed", String(params.sound))
		// Hidden but kept in the layout, so the switch does not move.
		credit.style.visibility = params.sound ? "visible" : "hidden"
	}
	button.addEventListener("click", () => {
		params.sound = !params.sound
		onChange(params.sound)
		show()
		button.blur()
	})
	show()
	element.append(credit, button)
	return element
}
