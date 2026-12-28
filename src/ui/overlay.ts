/** Hide the cursor and the panel after this long without the mouse moving. */
const IDLE_MS = 3000
/** How long the world's name and text stay before fading. */
const TITLE_MS = 14000

/**
 * The quiet layer over the canvas: the world's name and its short text, which
 * fade out, and the idle state that hides the panel and cursor.
 */
export class Overlay {
	private readonly title: HTMLDivElement
	private idleTimer = 0
	private titleTimer = 0
	private hidden = false
	private readonly abort = new AbortController()

	constructor() {
		this.title = document.createElement("div")
		this.title.className = "world-title"
		document.body.appendChild(this.title)
		const wake = () => this.wake()
		window.addEventListener("pointermove", wake, { signal: this.abort.signal })
		window.addEventListener("pointerdown", wake, { signal: this.abort.signal })
		this.wake()
	}

	showTitle(name: string, code: string, text: string): void {
		this.title.innerHTML = ""
		const heading = document.createElement("div")
		heading.className = "world-heading"
		const label = document.createElement("span")
		label.className = "world-name"
		label.textContent = name
		const tag = document.createElement("span")
		tag.className = "world-seed"
		tag.textContent = code
		heading.append(label, tag)
		const body = document.createElement("p")
		body.className = "world-text"
		body.textContent = text
		this.title.append(heading, body)
		this.title.classList.add("visible")
		window.clearTimeout(this.titleTimer)
		this.titleTimer = window.setTimeout(() => {
			this.title.classList.remove("visible")
		}, TITLE_MS)
	}

	/** H: keep the panel hidden even when the mouse moves. */
	toggleHidden(): void {
		this.hidden = !this.hidden
		document.body.classList.toggle("ui-hidden", this.hidden)
	}

	dispose(): void {
		this.abort.abort()
		window.clearTimeout(this.idleTimer)
		window.clearTimeout(this.titleTimer)
		this.title.remove()
		document.body.classList.remove("idle", "ui-hidden")
	}

	private wake(): void {
		document.body.classList.remove("idle")
		window.clearTimeout(this.idleTimer)
		this.idleTimer = window.setTimeout(() => {
			document.body.classList.add("idle")
		}, IDLE_MS)
	}
}
