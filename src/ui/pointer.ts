/** Pointer gestures on the canvas, in CSS pixels. */
export interface Tap {
	x: number
	y: number
}

export interface Drag {
	x: number
	y: number
	/** Movement since the last frame, in CSS pixels. */
	dx: number
	dy: number
}

/** Moving less than this (CSS px) between press and release counts as a tap. */
const TAP_SLOP = 6

/**
 * A short press sows life; a drag stirs. `frame()` is called once per frame
 * and returns what happened since the previous call.
 */
export class PointerInput {
	private down = false
	private moved = false
	private startX = 0
	private startY = 0
	private x = 0
	private y = 0
	private lastX = 0
	private lastY = 0
	private taps: Tap[] = []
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
			},
			options,
		)
	}

	/** Taps since the last frame, and the drag movement during it. */
	frame(): { taps: Tap[]; drag: Drag | undefined } {
		const taps = this.taps
		this.taps = []
		let drag: Drag | undefined
		if (this.down && this.moved) {
			drag = {
				x: this.x,
				y: this.y,
				dx: this.x - this.lastX,
				dy: this.y - this.lastY,
			}
		}
		this.lastX = this.x
		this.lastY = this.y
		return { taps, drag }
	}

	dispose(): void {
		this.abort.abort()
	}

	private press(event: PointerEvent): void {
		if (event.button !== 0) return
		this.target.setPointerCapture(event.pointerId)
		this.down = true
		this.moved = false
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
		this.down = false
		if (!this.moved) this.taps.push({ x: event.clientX, y: event.clientY })
	}
}
