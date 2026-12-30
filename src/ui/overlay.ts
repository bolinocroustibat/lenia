import { appendMatterText } from "./matter"

/** Hide the cursor and the panel after this long without the mouse moving. */
const IDLE_MS = 3000
/** The name and text stay this long, plus the time to read the text… */
const TITLE_MS = 5000
/** …at about 17 characters a second (a slow, unhurried reading). */
const MS_PER_CHARACTER = 60

/** A small chevron, pointing down; CSS turns it up while the details are open. */
function chevron(): SVGSVGElement {
	const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg")
	svg.setAttribute("width", "10")
	svg.setAttribute("height", "10")
	svg.setAttribute("viewBox", "0 0 16 16")
	svg.setAttribute("aria-hidden", "true")
	const path = document.createElementNS("http://www.w3.org/2000/svg", "path")
	path.setAttribute("d", "M3.5 6 L8 10.5 L12.5 6")
	path.setAttribute("fill", "none")
	path.setAttribute("stroke", "currentColor")
	path.setAttribute("stroke-width", "1.8")
	svg.append(path)
	return svg
}

/** What the world panel shows. */
export interface WorldPanel {
	name: string
	/** The line under the name: model, rule and seed (worldCartel). */
	cartel: string
	/** Two lines: the rule, what to watch. */
	text: string
	/** The rule's equations and numbers, built when opened. */
	details: () => HTMLElement
}

/**
 * The quiet layer over the canvas: the world panel and the idle state.
 * The panel holds the world's name, its text (shown long enough to be read,
 * then folded away), the settings at its foot, and the rule's details,
 * opened from the "How it works" link or with P. The link ends the foot,
 * which the panel's bottom anchors: it stays put as the details open above
 * it and the panel grows. It shows while the mouse moves, while
 * the text is read and while the details are open; the cursor hides with it.
 */
export class Overlay {
	private readonly panel: HTMLDivElement
	/** Name, text and details, which scroll above the settings. */
	private readonly scroll: HTMLDivElement
	/** The link that opens and folds the details, at the foot. */
	private readonly more: HTMLButtonElement
	private shown: WorldPanel | undefined
	private open = false
	private idleTimer = 0
	private readTimer = 0
	private hidden = false
	private readonly abort = new AbortController()

	/**
	 * @param openHint Words of the link that opens the details ("How it works").
	 * @param closeHint Its words while they are open ("Fold").
	 * @param controls The settings, kept at the panel's foot.
	 * @param aside Shown at the right of the link, on the foot's last line.
	 */
	constructor(
		private readonly openHint: string,
		private readonly closeHint: string,
		controls: HTMLElement,
		aside?: HTMLElement,
	) {
		this.panel = document.createElement("div")
		this.panel.className = "world-panel"
		this.scroll = document.createElement("div")
		this.scroll.className = "world-scroll"
		this.more = document.createElement("button")
		this.more.className = "world-more"
		this.more.title = "P"
		this.more.addEventListener("click", () => {
			this.toggleDetails()
			this.more.blur()
		})
		const foot = document.createElement("div")
		foot.className = "world-foot"
		foot.append(this.more)
		if (aside) foot.append(aside)
		controls.append(foot)
		this.panel.append(this.scroll, controls)
		document.body.appendChild(this.panel)
		const wake = () => this.wake()
		window.addEventListener("pointermove", wake, { signal: this.abort.signal })
		window.addEventListener("pointerdown", wake, { signal: this.abort.signal })
		this.wake()
	}

	/** Show a world, its text long enough to be read. */
	show(world: WorldPanel): void {
		this.shown = world
		this.render()
		this.panel.classList.add("reading")
		window.clearTimeout(this.readTimer)
		this.readTimer = window.setTimeout(
			() => {
				this.panel.classList.remove("reading")
			},
			TITLE_MS + world.text.length * MS_PER_CHARACTER,
		)
	}

	/** Show a new cartel line (the same world, sown again), the rest kept. */
	setCartel(cartel: string): void {
		if (!this.shown) return
		this.shown = { ...this.shown, cartel }
		const line = this.scroll.querySelector(".world-cartel")
		if (line) line.textContent = cartel
	}

	/** P, or the link: open or close the rule's details. */
	toggleDetails(): void {
		if (!this.shown) return
		this.open = !this.open
		this.render(true)
	}

	/** H: keep the panel hidden even when the mouse moves. */
	toggleHidden(): void {
		this.hidden = !this.hidden
		document.body.classList.toggle("ui-hidden", this.hidden)
	}

	dispose(): void {
		this.abort.abort()
		window.clearTimeout(this.idleTimer)
		window.clearTimeout(this.readTimer)
		this.panel.remove()
		document.body.classList.remove("idle", "ui-hidden")
	}

	/** @param unfold Animate the details in: they were just opened. */
	private render(unfold = false): void {
		const world = this.shown
		if (!world) return
		this.scroll.replaceChildren()
		this.panel.classList.toggle("open", this.open)

		const heading = document.createElement("div")
		heading.className = "world-heading"
		const name = document.createElement("span")
		name.className = "world-name"
		name.textContent = world.name
		const cartel = document.createElement("span")
		cartel.className = "world-cartel"
		cartel.textContent = world.cartel
		heading.append(name, cartel)
		this.scroll.append(heading)

		// One paragraph per line of the text.
		const text = document.createElement("div")
		text.className = "world-text"
		for (const line of world.text.split("\n")) {
			const paragraph = document.createElement("p")
			appendMatterText(paragraph, line)
			text.append(paragraph)
		}
		this.scroll.append(text)

		this.more.replaceChildren(
			this.open ? this.closeHint : this.openHint,
			chevron(),
		)
		this.more.setAttribute("aria-expanded", String(this.open))

		if (this.open) {
			const details = world.details()
			if (unfold) details.classList.add("unfolding")
			this.scroll.append(details)
		}
	}

	private wake(): void {
		document.body.classList.remove("idle")
		window.clearTimeout(this.idleTimer)
		this.idleTimer = window.setTimeout(() => {
			document.body.classList.add("idle")
		}, IDLE_MS)
	}
}
