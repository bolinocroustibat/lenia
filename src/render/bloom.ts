import type { FullscreenQuad } from "../gl/quad"
import { createProgram, uniform } from "../gl/shaders"
import {
	bindTexture,
	colorFormat,
	createRenderTarget,
	disposeTarget,
	type RenderTarget,
} from "../gl/targets"
import { QUAD_VERT } from "../sim/flowGlsl"
import { DOWN_FRAG, PREFILTER_FRAG, UP_FRAG } from "./renderGlsl"

const LEVELS = 6

/** Glow: a bright-pass, a chain of half-size blurs, then back up, added together. */
export class Bloom {
	private levels: RenderTarget[] = []
	private readonly prefilter: WebGLProgram
	private readonly down: WebGLProgram
	private readonly up: WebGLProgram

	constructor(
		private readonly gl: WebGL2RenderingContext,
		private readonly quad: FullscreenQuad,
	) {
		this.prefilter = createProgram(gl, QUAD_VERT, PREFILTER_FRAG)
		this.down = createProgram(gl, QUAD_VERT, DOWN_FRAG)
		this.up = createProgram(gl, QUAD_VERT, UP_FRAG)
	}

	/** Result of the last `apply`. */
	get texture(): WebGLTexture {
		const first = this.levels[0]
		if (!first) throw new Error("Bloom is not allocated")
		return first.texture
	}

	resize(width: number, height: number): void {
		this.disposeLevels()
		let w = Math.max(1, width >> 1)
		let h = Math.max(1, height >> 1)
		for (let level = 0; level < LEVELS; level++) {
			this.levels.push(createRenderTarget(this.gl, w, h, colorFormat(this.gl)))
			w = Math.max(1, w >> 1)
			h = Math.max(1, h >> 1)
		}
	}

	apply(
		scene: RenderTarget,
		background: readonly number[],
		threshold: number,
	): void {
		const gl = this.gl
		const first = this.levels[0]
		if (!first) throw new Error("Bloom is not allocated")

		this.pass(this.prefilter, scene, first)
		gl.uniform3f(
			uniform(gl, this.prefilter, "u_background"),
			background[0] ?? 0,
			background[1] ?? 0,
			background[2] ?? 0,
		)
		gl.uniform1f(uniform(gl, this.prefilter, "u_threshold"), threshold)
		this.quad.draw(this.prefilter)

		for (let level = 1; level < this.levels.length; level++) {
			const source = this.levels[level - 1]
			const target = this.levels[level]
			if (!source || !target) continue
			this.pass(this.down, source, target)
			this.quad.draw(this.down)
		}

		gl.enable(gl.BLEND)
		gl.blendFunc(gl.ONE, gl.ONE)
		for (let level = this.levels.length - 2; level >= 0; level--) {
			const source = this.levels[level + 1]
			const target = this.levels[level]
			if (!source || !target) continue
			this.pass(this.up, source, target)
			this.quad.draw(this.up)
		}
		gl.disable(gl.BLEND)
	}

	dispose(): void {
		this.disposeLevels()
		this.gl.deleteProgram(this.prefilter)
		this.gl.deleteProgram(this.down)
		this.gl.deleteProgram(this.up)
	}

	/** Bind `source` as input and `target` as output; the caller draws. */
	private pass(
		program: WebGLProgram,
		source: RenderTarget,
		target: RenderTarget,
	): void {
		const gl = this.gl
		gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer)
		gl.viewport(0, 0, target.width, target.height)
		gl.useProgram(program)
		bindTexture(gl, 0, source.texture)
		gl.uniform1i(uniform(gl, program, "u_source"), 0)
		gl.uniform2f(
			uniform(gl, program, "u_texel"),
			1 / source.width,
			1 / source.height,
		)
	}

	private disposeLevels(): void {
		for (const level of this.levels) disposeTarget(this.gl, level)
		this.levels = []
	}
}
