import { fieldLength, PingPong } from "../gl/pingPong"
import { FullscreenQuad } from "../gl/quad"
import { createProgram, uniform } from "../gl/shaders"
import { bindTexture } from "../gl/targets"
import { gpuTimer } from "../gl/timer"
import {
	buildClassicKernel,
	type ClassicCreature,
	kernelFootprint,
	kernelRadius,
	kernelWeights,
	MAX_CLASSIC_KERNELS,
	patternCell,
	patternSize,
} from "./classicCreatures"
import { ADVECT_FRAG, CLASSIC_FRAG, CLASSIC_STAMP_FRAG } from "./classicGlsl"
import { COPY_FRAG, QUAD_VERT } from "./flowGlsl"
import type { Simulation, Stir } from "./simulation"

/**
 * Reseed when matter covers more than this share of the field's cells (a
 * flood: two Hydrogeminium that collide fill about 40 %)…
 */
const FLOOD_SHARE = 0.25
/** …or falls under this share of what was sown (extinction). */
const EXTINCT_RATIO = 0.15
/** Copies of a creature start at least this many creature sizes apart. */
const SPACING = 1.6

/**
 * Classic Lenia on the GPU: matter that grows and dies under one creature's
 * rule, one kernel or many (each reads one channel and feeds one). Matter is
 * not conserved, so a world can die out or flood the field: `seed` then
 * stamps fresh creatures.
 */
export class ClassicSimulation implements Simulation {
	/** Classic Lenia has no density threshold: seasons change only tempo here. */
	densityScale = 1
	private field: PingPong | undefined
	private width = 0
	private height = 0
	private creature: ClassicCreature | undefined
	private kernels: WebGLTexture | undefined
	private atlasRadius = 1
	private readonly quad: FullscreenQuad
	private readonly nearest: WebGLSampler
	private readonly linear: WebGLSampler
	private readonly stepProgram: WebGLProgram
	private readonly advectProgram: WebGLProgram
	private readonly stampProgram: WebGLProgram
	private readonly copyProgram: WebGLProgram
	/** Channels the rule writes: where a tap sows. */
	private readonly live = new Float32Array(3)
	private readonly reach = new Int32Array(MAX_CLASSIC_KERNELS)
	private readonly source = new Float32Array(MAX_CLASSIC_KERNELS * 3)
	private readonly dest = new Float32Array(MAX_CLASSIC_KERNELS * 3)
	private readonly mu = new Float32Array(MAX_CLASSIC_KERNELS)
	private readonly sigma = new Float32Array(MAX_CLASSIC_KERNELS)
	private readonly weight = new Float32Array(MAX_CLASSIC_KERNELS)
	/** Matter right after `seed`: the yardstick for extinctions. */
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

	/** Load a creature's rule: its kernels, packed as layers of one array texture. */
	setCreature(creature: ClassicCreature): void {
		const gl = this.gl
		const rule = creature.rule
		if (rule.kernels.length === 0) throw new Error("Rule has no kernel")
		if (rule.kernels.length > MAX_CLASSIC_KERNELS) {
			throw new Error(
				`${creature.species} has ${rule.kernels.length} kernels, limit is ${MAX_CLASSIC_KERNELS}`,
			)
		}
		const radii = rule.kernels.map((kernel) => kernelRadius(rule, kernel))
		const footprints = radii.map(kernelFootprint)
		const atlasRadius = Math.max(...footprints)
		const size = atlasRadius * 2 + 1
		const data = new Float32Array(size * size * rule.kernels.length)
		rule.kernels.forEach((kernel, layer) => {
			const weights = buildClassicKernel(radii[layer] ?? 1, kernel.peaks)
			const footprint = footprints[layer] ?? 1
			const side = footprint * 2 + 1
			const offset = atlasRadius - footprint
			for (let y = 0; y < side; y++) {
				for (let x = 0; x < side; x++) {
					data[layer * size * size + (y + offset) * size + (x + offset)] =
						weights[y * side + x] ?? 0
				}
			}
		})
		if (!this.kernels) {
			const texture = gl.createTexture()
			if (!texture) throw new Error("Could not create kernel texture")
			this.kernels = texture
		}
		gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.kernels)
		gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
		gl.texImage3D(
			gl.TEXTURE_2D_ARRAY,
			0,
			gl.R32F,
			size,
			size,
			rule.kernels.length,
			0,
			gl.RED,
			gl.FLOAT,
			data,
		)
		gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
		gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
		gl.bindTexture(gl.TEXTURE_2D_ARRAY, null)
		this.atlasRadius = atlasRadius

		const weights = kernelWeights(rule)
		this.live.fill(0)
		this.reach.fill(0)
		this.source.fill(0)
		this.dest.fill(0)
		this.mu.fill(0)
		this.sigma.fill(1)
		this.weight.fill(0)
		rule.kernels.forEach((kernel, index) => {
			this.reach[index] = footprints[index] ?? 1
			this.source[index * 3 + kernel.source] = 1
			this.dest[index * 3 + kernel.dest] = 1
			this.live[kernel.dest] = 1
			this.mu[index] = kernel.mu
			this.sigma[index] = Math.max(kernel.sigma, 1e-4)
			this.weight[index] = weights[index] ?? 0
		})
		this.creature = creature
	}

	/**
	 * A blank field with the creature's copies, each placed and turned by
	 * `rng`, kept apart so they do not start inside one another.
	 */
	seed(rng: () => number): void {
		const creature = this.requireCreature()
		const field = new Float32Array(fieldLength(this.width, this.height))
		const gap = Math.max(...patternSize(creature)) * SPACING
		const placed: [number, number][] = []
		for (
			let attempt = 0;
			attempt < creature.copies * 30 && placed.length < creature.copies;
			attempt++
		) {
			const x = Math.floor(rng() * this.width)
			const y = Math.floor(rng() * this.height)
			if (placed.some(([px, py]) => torusDistance(x, y, px, py, this) < gap)) {
				continue
			}
			placed.push([x, y])
			stamp(field, this.width, this.height, creature, x, y, rng)
		}
		this.requireField().upload(field)
		let mass = 0
		for (let index = 0; index < field.length; index += 4) {
			mass += (field[index] ?? 0) + (field[index + 1] ?? 0)
			mass += field[index + 2] ?? 0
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
		gl.uniform3fv(uniform(gl, program, "u_channel"), this.live)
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

		gpuTimer.begin("classic")
		const program = this.stepProgram
		gl.bindFramebuffer(gl.FRAMEBUFFER, field.writeFramebuffer)
		gl.useProgram(program)
		bindTexture(gl, 0, field.readTexture, this.nearest)
		gl.activeTexture(gl.TEXTURE1)
		gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.requireKernels())
		gl.bindSampler(1, this.nearest)
		gl.uniform1i(uniform(gl, program, "u_state"), 0)
		gl.uniform1i(uniform(gl, program, "u_kernels"), 1)
		gl.uniform1i(uniform(gl, program, "u_atlasRadius"), this.atlasRadius)
		gl.uniform1i(uniform(gl, program, "u_count"), rule.kernels.length)
		gl.uniform1iv(uniform(gl, program, "u_reach"), this.reach)
		gl.uniform3fv(uniform(gl, program, "u_source"), this.source)
		gl.uniform3fv(uniform(gl, program, "u_dest"), this.dest)
		gl.uniform1fv(uniform(gl, program, "u_mu"), this.mu)
		gl.uniform1fv(uniform(gl, program, "u_sigma"), this.sigma)
		gl.uniform1fv(uniform(gl, program, "u_weight"), this.weight)
		gl.uniform1f(uniform(gl, program, "u_dt"), rule.dt)
		this.quad.draw(program)
		gpuTimer.end()
		gl.activeTexture(gl.TEXTURE1)
		gl.bindTexture(gl.TEXTURE_2D_ARRAY, null)
		field.swap()
		gl.bindFramebuffer(gl.FRAMEBUFFER, null)
	}

	/**
	 * Classic Lenia can flood the field or die out, which Flow Lenia never
	 * does. Reads the field back: call it every few seconds, not every frame.
	 */
	needsReseed(): boolean {
		const [r, g, b] = this.mass()
		const matter = r + g + b
		return (
			matter > this.width * this.height * FLOOD_SHARE ||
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
		if (this.kernels) gl.deleteTexture(this.kernels)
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

	private requireKernels(): WebGLTexture {
		if (!this.kernels) throw new Error("No creature is loaded")
		return this.kernels
	}

	private requireCreature(): ClassicCreature {
		if (!this.creature) throw new Error("No creature is loaded")
		return this.creature
	}
}

/** Distance between two cells on the wrapping field. */
function torusDistance(
	x: number,
	y: number,
	px: number,
	py: number,
	grid: { gridWidth: number; gridHeight: number },
): number {
	const dx = Math.abs(x - px)
	const dy = Math.abs(y - py)
	return Math.hypot(
		Math.min(dx, grid.gridWidth - dx),
		Math.min(dy, grid.gridHeight - dy),
	)
}

/**
 * Write one copy of a creature centered on (centerX, centerY), in one of the
 * eight orientations (quarter turns, mirrored or not) drawn from `rng`. The
 * kernels are round, so every orientation lives the same way.
 */
function stamp(
	field: Float32Array,
	width: number,
	height: number,
	creature: ClassicCreature,
	centerX: number,
	centerY: number,
	rng: () => number,
): void {
	const [columns, rows] = patternSize(creature)
	const turns = Math.floor(rng() * 4)
	const mirror = rng() < 0.5
	for (const layer of creature.pattern.layers) {
		for (let y = 0; y < rows; y++) {
			for (let x = 0; x < columns; x++) {
				const value = patternCell(creature, layer, x, y)
				if (value === 0) continue
				// Offsets from the pattern's center, turned about it.
				let u = (mirror ? columns - 1 - x : x) - Math.floor(columns / 2)
				let v = y - Math.floor(rows / 2)
				for (let turn = 0; turn < turns; turn++) [u, v] = [-v, u]
				const fieldX = (((centerX + u) % width) + width) % width
				const fieldY = (((centerY + v) % height) + height) % height
				const index = (fieldY * width + fieldX) * 4 + layer.channel
				field[index] = Math.max(field[index] ?? 0, value)
			}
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
