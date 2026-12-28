import { FullscreenQuad } from "../gl/quad"
import { createProgram, uniform } from "../gl/shaders"
import {
	bindTexture,
	colorFormat,
	createRenderTarget,
	disposeTarget,
	type RenderTarget,
} from "../gl/targets"
import { QUAD_VERT } from "../sim/flowGlsl"
import { Bloom } from "./bloom"
import type { AmbianceUniforms } from "./palettes"
import { COMPOSITE_FRAG, SCENE_FRAG } from "./renderGlsl"

/** Bloom levels add up; this brings their sum back to a sane brightness. */
const BLOOM_GAIN = 0.22

export interface FieldView {
	texture: WebGLTexture
	sampler: WebGLSampler
	width: number
	height: number
}

/**
 * Field to screen: scene (color, relief, trails) at canvas resolution,
 * then bloom, then the composite with vignette and grain.
 */
export class Renderer {
	private scenes: [RenderTarget, RenderTarget] | undefined
	private width = 0
	private height = 0
	private resetTrail = true
	private readonly quad: FullscreenQuad
	private readonly bloom: Bloom
	private readonly sceneProgram: WebGLProgram
	private readonly compositeProgram: WebGLProgram

	constructor(private readonly gl: WebGL2RenderingContext) {
		this.quad = new FullscreenQuad(gl)
		this.bloom = new Bloom(gl, this.quad)
		this.sceneProgram = createProgram(gl, QUAD_VERT, SCENE_FRAG)
		this.compositeProgram = createProgram(gl, QUAD_VERT, COMPOSITE_FRAG)
	}

	/** Match the drawing buffer size. */
	resize(width: number, height: number): void {
		if (this.scenes && width === this.width && height === this.height) return
		const gl = this.gl
		if (this.scenes) for (const scene of this.scenes) disposeTarget(gl, scene)
		this.scenes = [
			createRenderTarget(gl, width, height, colorFormat(gl)),
			createRenderTarget(gl, width, height, colorFormat(gl)),
		]
		this.bloom.resize(width, height)
		this.width = width
		this.height = height
		this.resetTrail = true
	}

	/** Forget the trails, for a new world. */
	clearTrails(): void {
		this.resetTrail = true
	}

	render(field: FieldView, look: AmbianceUniforms, time: number): void {
		const gl = this.gl
		if (!this.scenes) throw new Error("Renderer is not sized")
		const [previous, next] = this.scenes

		// Scene.
		let program = this.sceneProgram
		gl.bindFramebuffer(gl.FRAMEBUFFER, next.framebuffer)
		gl.viewport(0, 0, this.width, this.height)
		gl.useProgram(program)
		bindTexture(gl, 0, field.texture, field.sampler)
		bindTexture(gl, 1, previous.texture)
		gl.uniform1i(uniform(gl, program, "u_field"), 0)
		gl.uniform1i(uniform(gl, program, "u_previous"), 1)
		gl.uniform2f(uniform(gl, program, "u_fieldSize"), field.width, field.height)
		gl.uniform3fv(uniform(gl, program, "u_background"), look.background)
		gl.uniform3fv(uniform(gl, program, "u_colors"), look.colors.flat())
		gl.uniform1f(uniform(gl, program, "u_ink"), look.ink)
		gl.uniform1f(uniform(gl, program, "u_exposure"), look.exposure)
		gl.uniform1f(uniform(gl, program, "u_core"), look.core)
		gl.uniform1f(
			uniform(gl, program, "u_trail"),
			this.resetTrail ? 0 : look.trail,
		)
		gl.uniform1f(uniform(gl, program, "u_crisp"), look.crisp)
		gl.uniform1f(uniform(gl, program, "u_relief"), look.relief)
		gl.uniform1f(uniform(gl, program, "u_specular"), look.specular)
		gl.uniform1f(uniform(gl, program, "u_iridescence"), look.iridescence)
		gl.uniform1f(uniform(gl, program, "u_paper"), look.paper)
		gl.uniform1f(uniform(gl, program, "u_time"), time)
		this.quad.draw(program)
		this.scenes = [next, previous]
		this.resetTrail = false

		// Bloom.
		const glow = look.bloom > 0.001
		if (glow) this.bloom.apply(next, look.background, look.bloomThreshold)

		// Composite.
		program = this.compositeProgram
		gl.bindFramebuffer(gl.FRAMEBUFFER, null)
		gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight)
		gl.useProgram(program)
		bindTexture(gl, 0, next.texture)
		bindTexture(gl, 1, glow ? this.bloom.texture : next.texture)
		gl.uniform1i(uniform(gl, program, "u_scene"), 0)
		gl.uniform1i(uniform(gl, program, "u_bloom"), 1)
		gl.uniform1f(
			uniform(gl, program, "u_bloomStrength"),
			glow ? look.bloom * BLOOM_GAIN : 0,
		)
		gl.uniform1f(uniform(gl, program, "u_vignette"), look.vignette)
		gl.uniform1f(uniform(gl, program, "u_grain"), look.grain)
		gl.uniform1f(uniform(gl, program, "u_time"), time)
		gl.uniform1f(uniform(gl, program, "u_aspect"), this.width / this.height)
		// Device pixels per CSS pixel, so the pattern keeps its size on any screen.
		const canvas = gl.canvas as HTMLCanvasElement
		const pixelRatio = this.width / Math.max(1, canvas.clientWidth)
		gl.uniform1f(uniform(gl, program, "u_dither"), look.dither)
		gl.uniform1f(uniform(gl, program, "u_ditherLevels"), look.ditherLevels)
		gl.uniform1f(
			uniform(gl, program, "u_ditherScale"),
			Math.max(1, look.ditherScale * pixelRatio),
		)
		gl.uniform1i(uniform(gl, program, "u_ditherMode"), look.ditherMode)
		this.quad.draw(program)
	}

	dispose(): void {
		const gl = this.gl
		if (this.scenes) for (const scene of this.scenes) disposeTarget(gl, scene)
		this.bloom.dispose()
		this.quad.dispose()
		gl.deleteProgram(this.sceneProgram)
		gl.deleteProgram(this.compositeProgram)
	}
}
