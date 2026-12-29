/** Hide the cursor and the panel after this long without the mouse moving. */
const IDLE_MS = 3000
/** The name and text stay this long, plus the time to read the text… */
const TITLE_MS = 5000
/** …at about 17 characters a second (a slow, unhurried reading). */
const MS_PER_CHARACTER = 60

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

	/**
	 * @param onCode Called when the model and rule label is clicked.
	 * @param codeHint Tooltip of that label.
	 */
	constructor(
		private readonly onCode: () => void,
		private readonly codeHint: string,
	) {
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
		tag.title = this.codeHint
		tag.addEventListener("click", () => this.onCode())
		heading.append(label, tag)
		// One paragraph per line of the text: the model, the rule, what to watch.
		const body = document.createElement("div")
		body.className = "world-text"
		for (const line of text.split("\n")) {
			const paragraph = document.createElement("p")
			paragraph.textContent = line
			body.append(paragraph)
		}
		this.title.append(heading, body)
		this.title.classList.add("visible")
		window.clearTimeout(this.titleTimer)
		this.titleTimer = window.setTimeout(
			() => {
				this.title.classList.remove("visible")
			},
			TITLE_MS + text.length * MS_PER_CHARACTER,
		)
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
