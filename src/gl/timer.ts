/**
 * GPU time per pass, dev only. It records nothing until `start` is called.
 * Then, before and after each pass, it reads one pixel of the framebuffer
 * bound at that moment (the pass's target, after it), which waits until the
 * GPU has written it, and times the gap. This slows every frame. The timer
 * queries of EXT_disjoint_timer_query_webgl2 gave times longer than the
 * frames themselves under ANGLE on Metal, and a read from a framebuffer of
 * its own does not wait for the other passes there.
 */
class GpuTimer {
	private gl: WebGL2RenderingContext | undefined
	private readonly bytes = new Uint8Array(4)
	private readonly floats = new Float32Array(4)
	private label: string | undefined
	private startedAt = 0
	private readonly totals = new Map<string, { ms: number; calls: number }>()

	start(gl: WebGL2RenderingContext): void {
		this.gl = gl
	}

	begin(label: string): void {
		if (!this.gl) return
		this.sync()
		this.label = label
		this.startedAt = performance.now()
	}

	end(): void {
		if (!this.gl || !this.label) return
		this.sync()
		const ms = performance.now() - this.startedAt
		const total = this.totals.get(this.label) ?? { ms: 0, calls: 0 }
		total.ms += ms
		total.calls++
		this.totals.set(this.label, total)
		this.label = undefined
	}

	/** Mean ms per call of each pass since the last call, then reset. */
	take(): Record<string, { ms: number; calls: number }> {
		const result: Record<string, { ms: number; calls: number }> = {}
		for (const [label, total] of this.totals) {
			result[label] = { ms: total.ms / total.calls, calls: total.calls }
		}
		this.totals.clear()
		return result
	}

	/** Wait until the GPU has written the bound framebuffer. */
	private sync(): void {
		const gl = this.gl
		if (!gl) return
		if (gl.getParameter(gl.FRAMEBUFFER_BINDING)) {
			gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, this.floats)
		} else {
			gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, this.bytes)
		}
	}
}

export const gpuTimer = new GpuTimer()
