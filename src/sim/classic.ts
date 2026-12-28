import { fieldLength, PingPong } from "../gl/pingPong"
import { FullscreenQuad } from "../gl/quad"
import { createProgram, uniform } from "../gl/shaders"
import { bindTexture } from "../gl/targets"
import {
	buildClassicKernel,
	type ClassicCreature,
	patternCell,
} from "./classicCreatures"
import { ADVECT_FRAG, CLASSIC_FRAG, CLASSIC_STAMP_FRAG } from "./classicGlsl"
import { COPY_FRAG, QUAD_VERT } from "./flowGlsl"
import type { Simulation, Stir } from "./simulation"

/** Field channel the creature lives in: its color on screen (1 = middle green). */
const CHANNEL = 1
/** Reseed when matter grows past this many times what was sown (a flood)… */
const FLOOD_RATIO = 3
/** …or falls under this share of it (extinction). */
const EXTINCT_RATIO = 0.15

/**
 * Classic Lenia on the GPU: one kind of matter that grows and dies, one
 * kernel, one creature's rule. Matter is not conserved, so a world can die
 * out or flood the field: `seed` then stamps a fresh creature.
 */
export class ClassicSimulation implements Simulation {
	/** Classic Lenia has no density threshold: seasons change only tempo here. */
	densityScale = 1
	private field: PingPong | undefined
	private width = 0
	private height = 0
	private creature: ClassicCreature | undefined
	private kernel: WebGLTexture | undefined
	private readonly quad: FullscreenQuad
	private readonly nearest: WebGLSampler
	private readonly linear: WebGLSampler
	private readonly stepProgram: WebGLProgram
	private readonly advectProgram: WebGLProgram
	private readonly stampProgram: WebGLProgram
	private readonly copyProgram: WebGLProgram
	private readonly channel = [0, 0, 0]
	/** Matter right after `seed`: the yardstick for floods and extinctions. */
	private sownMass = 0

	constructor(private readonly gl: WebGL2RenderingContext) {
		this.quad = new FullscreenQuad(gl)
		this.nearest = createSampler(gl, gl.NEAREST)
		this.linear = createSampler(
			gl,
			gl.getExtension("OES_texture_float_linear") ? gl.LINEAR : gl.NEAREST,
		)
		this.stepProgram = createProgram(gl, QUAD_VERT, CLASSIC_FRAG)
		this.advectProgram = createProgram(gl, QUAD_VERT, ADVECT_FRAG)
		this.stampProgram = createProgram(gl, QUAD_VERT, CLASSIC_STAMP_FRAG)
		this.copyProgram = createProgram(gl, QUAD_VERT, COPY_FRAG)
		this.channel[CHANNEL] = 1
	}

	get gridWidth(): number {
		return this.width
	}

	get gridHeight(): number {
		return this.height
	}

	get fieldTexture(): WebGLTexture {
		return this.requireField().readTexture
	}

	get linearSampler(): WebGLSampler {
		return this.linear
	}

	resize(width: number, height: number): void {
		if (this.field && width === this.width && height === this.height) return
		const gl = this.gl
		const next = new PingPong(gl, width, height)
		if (this.field) {
			gl.bindFramebuffer(gl.FRAMEBUFFER, next.writeFramebuffer)
			gl.viewport(0, 0, width, height)
			gl.useProgram(this.copyProgram)
			bindTexture(gl, 0, this.field.readTexture, this.linear)
			gl.uniform1i(uniform(gl, this.copyProgram, "u_state"), 0)
			this.quad.draw(this.copyProgram)
			next.swap()
			gl.bindFramebuffer(gl.FRAMEBUFFER, null)
			this.field.dispose()
		}
		this.field = next
		this.width = width
		this.height = height
	}

	/** Load a creature's rule. The field is left as it is. */
	setCreature(creature: ClassicCreature): void {
		const gl = this.gl
		const radius = creature.rule.radius
		const size = radius * 2 + 1
		if (!this.kernel) {
			const texture = gl.createTexture()
			if (!texture) throw new Error("Could not create kernel texture")
			this.kernel = texture
		}
		gl.bindTexture(gl.TEXTURE_2D, this.kernel)
		gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
		gl.texImage2D(
			gl.TEXTURE_2D,
			0,
			gl.R32F,
			size,
			size,
			0,
			gl.RED,
			gl.FLOAT,
			buildClassicKernel(creature.rule),
		)
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
		gl.bindTexture(gl.TEXTURE_2D, null)
		this.creature = creature
	}

	/**
	 * A blank field with one copy of the creature, placed and turned at
	 * random. One only: when two of these collide, they flood the field.
	 */
	seed(): void {
		const creature = this.requireCreature()
		const field = new Float32Array(fieldLength(this.width, this.height))
		stamp(
			field,
			this.width,
			this.height,
			creature.cells,
			CHANNEL,
			Math.random() * this.width,
			Math.random() * this.height,
		)
		this.requireField().upload(field)
		let mass = 0
		for (let index = CHANNEL; index < field.length; index += 4) {
			mass += field[index] ?? 0
		}
		this.sownMass = mass
	}

	/** Noise around (x, y): the rule decides whether it lives. */
	sow(x: number, y: number, radius: number, _amount: readonly number[]): void {
		const gl = this.gl
		const field = this.requireField()
		const program = this.stampProgram
		gl.bindFramebuffer(gl.FRAMEBUFFER, field.writeFramebuffer)
		gl.viewport(0, 0, this.width, this.height)
		gl.useProgram(program)
		bindTexture(gl, 0, field.readTexture, this.nearest)
		gl.uniform1i(uniform(gl, program, "u_state"), 0)
		gl.uniform2f(uniform(gl, program, "u_center"), x, y)
		gl.uniform1f(uniform(gl, program, "u_radius"), radius)
		gl.uniform3fv(uniform(gl, program, "u_channel"), this.channel)
		gl.uniform1f(uniform(gl, program, "u_seed"), Math.random() * 100)
		this.quad.draw(program)
		field.swap()
		gl.bindFramebuffer(gl.FRAMEBUFFER, null)
	}

	step(stir: Stir | undefined): void {
		const gl = this.gl
		const field = this.requireField()
		const rule = this.requireCreature().rule
		gl.viewport(0, 0, this.width, this.height)

		if (stir) {
			const program = this.advectProgram
			gl.bindFramebuffer(gl.FRAMEBUFFER, field.writeFramebuffer)
			gl.useProgram(program)
			bindTexture(gl, 0, field.readTexture, this.linear)
			gl.uniform1i(uniform(gl, program, "u_state"), 0)
			gl.uniform2f(uniform(gl, program, "u_pointer"), stir.x, stir.y)
			gl.uniform2f(uniform(gl, program, "u_pointerVelocity"), stir.vx, stir.vy)
			gl.uniform1f(uniform(gl, program, "u_pointerRadius"), stir.radius)
			this.quad.draw(program)
			field.swap()
		}

		const program = this.stepProgram
		gl.bindFramebuffer(gl.FRAMEBUFFER, field.writeFramebuffer)
		gl.useProgram(program)
		bindTexture(gl, 0, field.readTexture, this.nearest)
		bindTexture(gl, 1, this.requireKernel(), this.nearest)
		gl.uniform1i(uniform(gl, program, "u_state"), 0)
		gl.uniform1i(uniform(gl, program, "u_kernel"), 1)
		gl.uniform1i(uniform(gl, program, "u_radius"), rule.radius)
		gl.uniform3fv(uniform(gl, program, "u_channel"), this.channel)
		gl.uniform1f(uniform(gl, program, "u_mu"), rule.mu)
		gl.uniform1f(uniform(gl, program, "u_sigma"), rule.sigma)
		gl.uniform1f(uniform(gl, program, "u_dt"), rule.dt)
		this.quad.draw(program)
		field.swap()
		gl.bindFramebuffer(gl.FRAMEBUFFER, null)
	}

	/**
	 * Classic Lenia can flood the field or die out, which Flow Lenia never
	 * does. Reads the field back: call it every few seconds, not every frame.
	 */
	needsReseed(): boolean {
		const matter = this.mass()[CHANNEL]
		return (
			matter > this.sownMass * FLOOD_RATIO ||
			matter < this.sownMass * EXTINCT_RATIO
		)
	}

	mass(): [number, number, number] {
		const pixels = this.requireField().download()
		const total: [number, number, number] = [0, 0, 0]
		for (let index = 0; index < pixels.length; index += 4) {
			total[0] += pixels[index] ?? 0
			total[1] += pixels[index + 1] ?? 0
			total[2] += pixels[index + 2] ?? 0
		}
		return total
	}

	dispose(): void {
		const gl = this.gl
		gl.bindFramebuffer(gl.FRAMEBUFFER, null)
		for (let unit = 0; unit < 2; unit++) gl.bindSampler(unit, null)
		this.field?.dispose()
		if (this.kernel) gl.deleteTexture(this.kernel)
		this.quad.dispose()
		gl.deleteSampler(this.nearest)
		gl.deleteSampler(this.linear)
		gl.deleteProgram(this.stepProgram)
		gl.deleteProgram(this.advectProgram)
		gl.deleteProgram(this.stampProgram)
		gl.deleteProgram(this.copyProgram)
	}

	private requireField(): PingPong {
		if (!this.field) throw new Error("Grid is not allocated")
		return this.field
	}

	private requireKernel(): WebGLTexture {
		if (!this.kernel) throw new Error("No creature is loaded")
		return this.kernel
	}

	private requireCreature(): ClassicCreature {
		if (!this.creature) throw new Error("No creature is loaded")
		return this.creature
	}
}

/**
 * Write one copy of a pattern centered on (centerX, centerY), in one of the eight
 * orientations (quarter turns, mirrored or not). The kernel is round, so
 * every orientation lives the same way.
 */
function stamp(
	field: Float32Array,
	width: number,
	height: number,
	cells: readonly string[],
	channel: number,
	centerX: number,
	centerY: number,
): void {
	const rows = cells.length
	const columns = (cells[0]?.length ?? 0) / 2
	const turns = Math.floor(Math.random() * 4)
	const mirror = Math.random() < 0.5
	for (let y = 0; y < rows; y++) {
		for (let x = 0; x < columns; x++) {
			const value = patternCell(cells, x, y)
			if (value === 0) continue
			// Offsets from the pattern's center, turned about it.
			let u = (mirror ? columns - 1 - x : x) - Math.floor(columns / 2)
			let v = y - Math.floor(rows / 2)
			for (let turn = 0; turn < turns; turn++) [u, v] = [-v, u]
			const fieldX = (((Math.floor(centerX) + u) % width) + width) % width
			const fieldY = (((Math.floor(centerY) + v) % height) + height) % height
			const index = (fieldY * width + fieldX) * 4 + channel
			field[index] = Math.max(field[index] ?? 0, value)
		}
	}
}

function createSampler(
	gl: WebGL2RenderingContext,
	filter: number,
): WebGLSampler {
	const sampler = gl.createSampler()
	if (!sampler) throw new Error("Could not create sampler")
	gl.samplerParameteri(sampler, gl.TEXTURE_MIN_FILTER, filter)
	gl.samplerParameteri(sampler, gl.TEXTURE_MAG_FILTER, filter)
	gl.samplerParameteri(sampler, gl.TEXTURE_WRAP_S, gl.REPEAT)
	gl.samplerParameteri(sampler, gl.TEXTURE_WRAP_T, gl.REPEAT)
	return sampler
}
