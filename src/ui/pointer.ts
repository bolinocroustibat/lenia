/** Pointer gestures on the canvas, in CSS pixels. */
export interface Tap {
	x: number
	y: number
}

/** A piece of a stroke: where the pointer went since the last frame. */
export interface Trace {
	x0: number
	y0: number
	x1: number
	y1: number
	/** The stroke's first piece: a new stroke may sow another kind of matter. */
	start: boolean
}

/** Moving less than this (CSS px) between press and release counts as a tap. */
const TAP_SLOP = 6

/**
 * A short press sows a blob of matter; a drag sows it along its path.
 * `frame()` is called once per frame and returns what happened since the
 * previous call.
 */
export class PointerInput {
	private down = false
	private moved = false
	/** A stroke has begun sowing: its next piece goes on from (lastX, lastY). */
	private drawing = false
	private startX = 0
	private startY = 0
	private x = 0
	private y = 0
	private lastX = 0
	private lastY = 0
	private taps: Tap[] = []
	private traces: Trace[] = []
	private readonly abort = new AbortController()

	constructor(private readonly target: HTMLElement) {
		const options = { signal: this.abort.signal }
		target.addEventListener(
			"pointerdown",
			(event) => this.press(event),
			options,
		)
		target.addEventListener("pointermove", (event) => this.move(event), options)
		target.addEventListener(
			"pointerup",
			(event) => this.release(event),
			options,
		)
		target.addEventListener(
			"pointercancel",
			() => {
				this.down = false
				this.drawing = false
			},
			options,
		)
	}

	/** Taps since the last frame, and the strokes' pieces during it. */
	frame(): { taps: Tap[]; traces: Trace[] } {
		if (this.down && this.moved) this.trace()
		const taps = this.taps
		const traces = this.traces
		this.taps = []
		this.traces = []
		return { taps, traces }
	}

	dispose(): void {
		this.abort.abort()
	}

	/** The piece from where the stroke was to where the pointer is. */
	private trace(): void {
		const start = !this.drawing
		const x0 = start ? this.startX : this.lastX
		const y0 = start ? this.startY : this.lastY
		if (!start && x0 === this.x && y0 === this.y) return
		this.traces.push({ x0, y0, x1: this.x, y1: this.y, start })
		this.drawing = true
		this.lastX = this.x
		this.lastY = this.y
	}

	private press(event: PointerEvent): void {
		if (event.button !== 0) return
		this.target.setPointerCapture(event.pointerId)
		this.down = true
		this.moved = false
		this.drawing = false
		this.startX = event.clientX
		this.startY = event.clientY
		this.x = this.lastX = event.clientX
		this.y = this.lastY = event.clientY
	}

	private move(event: PointerEvent): void {
		if (!this.down) return
		this.x = event.clientX
		this.y = event.clientY
		if (Math.hypot(this.x - this.startX, this.y - this.startY) > TAP_SLOP) {
			this.moved = true
		}
	}

	private release(event: PointerEvent): void {
		if (!this.down) return
		this.x = event.clientX
		this.y = event.clientY
		// The stroke's last piece, between the last frame and the release.
		if (this.moved) this.trace()
		else this.taps.push({ x: event.clientX, y: event.clientY })
		this.down = false
		this.drawing = false
	}
}
