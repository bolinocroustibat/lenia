import { fieldLength, PingPong } from "../gl/pingPong"
import { FullscreenQuad } from "../gl/quad"
import { createProgram, uniform } from "../gl/shaders"
import {
	bindTexture,
	createFramebuffer,
	createRenderTarget,
	createTexture,
	disposeTarget,
	floatFormat,
	type RenderTarget,
} from "../gl/targets"
import { gpuTimer } from "../gl/timer"
import {
	AFFINITY_FRAG,
	COPY_FRAG,
	FLOW_FRAG,
	QUAD_VERT,
	REINTEGRATE_FRAG,
	REINTEGRATION_RADIUS,
	STAMP_FRAG,
} from "./flowGlsl"
import { type FlowWorld, MAX_FLOW_KERNELS, packFlowKernels } from "./genome"
import { seedWorld } from "./seed"
import type { Simulation, Stir } from "./simulation"

/** Flow Lenia time step. */
const DT = 0.2
/** Half side of the square each cell's matter is spread over when it moves. */
const SPREAD = 0.65

export interface GridSize {
	width: number
	height: number
}

/** One cell covers `cellSize` CSS pixels on each axis. */
export function gridSizeForCanvas(
	cssWidth: number,
	cssHeight: number,
	cellSize: number,
): GridSize {
	const cell = Math.max(1, cellSize)
	return {
		width: Math.max(32, Math.floor(cssWidth / cell)),
		height: Math.max(32, Math.floor(cssHeight / cell)),
	}
}

interface FlowTargets {
	textures: [WebGLTexture, WebGLTexture]
	framebuffer: WebGLFramebuffer
}

/**
 * Flow Lenia on the GPU. Each step runs three passes:
 * affinity (convolutions + growth), flow (Sobel gradients), then
 * reintegration (matter moves, and its total is conserved).
 */
export class FlowSimulation implements Simulation {
	/** Multiplies the world's theta (see Season.density). */
	densityScale = 1
	private field: PingPong | undefined
	private affinity: RenderTarget | undefined
	private flow: FlowTargets | undefined
	private width = 0
	private height = 0
	private world: FlowWorld | undefined
	private kernels: WebGLTexture | undefined
	private atlasRadius = 1
	private atlasReach: Int32Array = new Int32Array(MAX_FLOW_KERNELS / 4)
	private readonly quad: FullscreenQuad
	private readonly nearest: WebGLSampler
	private readonly linear: WebGLSampler
	private readonly affinityProgram: WebGLProgram
	private readonly flowProgram: WebGLProgram
	private readonly reintegrateProgram: WebGLProgram
	private readonly stampProgram: WebGLProgram
	private readonly copyProgram: WebGLProgram
	private readonly source = new Float32Array(MAX_FLOW_KERNELS * 3)
	private readonly dest = new Float32Array(MAX_FLOW_KERNELS * 3)
	private readonly mu = new Float32Array(MAX_FLOW_KERNELS)
	private readonly sigma = new Float32Array(MAX_FLOW_KERNELS)
	private readonly h = new Float32Array(MAX_FLOW_KERNELS)

	constructor(private readonly gl: WebGL2RenderingContext) {
		this.quad = new FullscreenQuad(gl)
		this.nearest = createSampler(gl, gl.NEAREST)
		this.linear = createSampler(
			gl,
			gl.getExtension("OES_texture_float_linear") ? gl.LINEAR : gl.NEAREST,
		)
		this.affinityProgram = createProgram(gl, QUAD_VERT, AFFINITY_FRAG)
		this.flowProgram = createProgram(gl, QUAD_VERT, FLOW_FRAG)
		this.reintegrateProgram = createProgram(gl, QUAD_VERT, REINTEGRATE_FRAG)
		this.stampProgram = createProgram(gl, QUAD_VERT, STAMP_FRAG)
		this.copyProgram = createProgram(gl, QUAD_VERT, COPY_FRAG)
	}

	get gridWidth(): number {
		return this.width
	}

	get gridHeight(): number {
		return this.height
	}

	/** The current matter, RGBA32F with matter in RGB. */
	get fieldTexture(): WebGLTexture {
		return this.requireField().readTexture
	}

	/** Sampler for reading the field smoothly on screen. */
	get linearSampler(): WebGLSampler {
		return this.linear
	}

	/** Replace the grids. An existing field is stretched into the new size. */
	resize(width: number, height: number): void {
		if (this.field && width === this.width && height === this.height) return
		const gl = this.gl
		const next = new PingPong(gl, width, height)
		if (this.field) {
			this.stretch(this.field, next)
			this.field.dispose()
		}
		this.field = next
		if (this.affinity) disposeTarget(gl, this.affinity)
		this.affinity = createRenderTarget(gl, width, height, floatFormat(gl))
		this.disposeFlow()
		const textures: [WebGLTexture, WebGLTexture] = [
			createTexture(gl, width, height, floatFormat(gl)),
			createTexture(gl, width, height, floatFormat(gl)),
		]
		this.flow = { textures, framebuffer: createFramebuffer(gl, textures) }
		this.width = width
		this.height = height
	}

	/** Load a world's kernels. The field is left as it is. */
	setWorld(world: FlowWorld): void {
		const gl = this.gl
		const atlas = packFlowKernels(world.kernels)
		const size = atlas.radius * 2 + 1
		if (!this.kernels) {
			const texture = gl.createTexture()
			if (!texture) throw new Error("Could not create kernel atlas")
			this.kernels = texture
		}
		gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.kernels)
		gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
		gl.texImage3D(
			gl.TEXTURE_2D_ARRAY,
			0,
			gl.RGBA16F,
			size,
			size,
			atlas.layers,
			0,
			gl.RGBA,
			gl.FLOAT,
			atlas.data,
		)
		gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
		gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
		gl.bindTexture(gl.TEXTURE_2D_ARRAY, null)
		this.atlasRadius = atlas.radius
		this.atlasReach = atlas.reach

		this.source.fill(0)
		this.dest.fill(0)
		this.mu.fill(0)
		this.sigma.fill(1)
		this.h.fill(0)
		world.kernels.forEach((kernel, index) => {
			this.source[index * 3 + kernel.source] = 1
			this.dest[index * 3 + kernel.dest] = 1
			this.mu[index] = kernel.mu
			this.sigma[index] = Math.max(kernel.sigma, 1e-4)
			this.h[index] = kernel.h
		})
		this.world = world
	}

	/** Scatter fresh matter, drawn from `rng` (the world's seed). */
	seed(rng: () => number): void {
		this.requireField().upload(seedWorld(this.width, this.height, rng))
	}

	/** Add a blob of matter around (x, y), in cells. */
	sow(x: number, y: number, radius: number, amount: readonly number[]): void {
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
		gl.uniform3f(
			uniform(gl, program, "u_amount"),
			amount[0] ?? 0,
			amount[1] ?? 0,
			amount[2] ?? 0,
		)
		gl.uniform1f(uniform(gl, program, "u_seed"), Math.random() * 100)
		this.quad.draw(program)
		field.swap()
	}

	step(stir: Stir | undefined): void {
		const gl = this.gl
		const field = this.requireField()
		const affinity = this.requireAffinity()
		const flow = this.requireFlow()
		const kernels = this.requireKernels()
		const world = this.requireWorld()
		gl.viewport(0, 0, this.width, this.height)

		// 1. Affinity.
		gpuTimer.begin("affinity")
		let program = this.affinityProgram
		gl.bindFramebuffer(gl.FRAMEBUFFER, affinity.framebuffer)
		gl.useProgram(program)
		bindTexture(gl, 0, field.readTexture, this.nearest)
		gl.activeTexture(gl.TEXTURE1)
		gl.bindTexture(gl.TEXTURE_2D_ARRAY, kernels)
		gl.bindSampler(1, this.nearest)
		gl.uniform1i(uniform(gl, program, "u_state"), 0)
		gl.uniform1i(uniform(gl, program, "u_kernels"), 1)
		gl.uniform1i(uniform(gl, program, "u_radius"), this.atlasRadius)
		gl.uniform1iv(uniform(gl, program, "u_reach"), this.atlasReach)
		gl.uniform3fv(uniform(gl, program, "u_source"), this.source)
		gl.uniform3fv(uniform(gl, program, "u_dest"), this.dest)
		gl.uniform4fv(uniform(gl, program, "u_mu"), this.mu)
		gl.uniform4fv(uniform(gl, program, "u_sigma"), this.sigma)
		gl.uniform4fv(uniform(gl, program, "u_h"), this.h)
		this.quad.draw(program)
		gl.activeTexture(gl.TEXTURE1)
		gl.bindTexture(gl.TEXTURE_2D_ARRAY, null)
		gpuTimer.end()

		// 2. Flow.
		gpuTimer.begin("flow")
		program = this.flowProgram
		gl.bindFramebuffer(gl.FRAMEBUFFER, flow.framebuffer)
		gl.useProgram(program)
		bindTexture(gl, 0, field.readTexture, this.nearest)
		bindTexture(gl, 1, affinity.texture, this.nearest)
		gl.uniform1i(uniform(gl, program, "u_state"), 0)
		gl.uniform1i(uniform(gl, program, "u_affinity"), 1)
		gl.uniform1f(
			uniform(gl, program, "u_theta"),
			world.theta * this.densityScale,
		)
		gl.uniform1f(uniform(gl, program, "u_dt"), DT)
		gl.uniform1f(
			uniform(gl, program, "u_maxStep"),
			REINTEGRATION_RADIUS - SPREAD,
		)
		gl.uniform2f(uniform(gl, program, "u_pointer"), stir?.x ?? 0, stir?.y ?? 0)
		gl.uniform2f(
			uniform(gl, program, "u_pointerVelocity"),
			stir?.vx ?? 0,
			stir?.vy ?? 0,
		)
		gl.uniform1f(uniform(gl, program, "u_pointerRadius"), stir?.radius ?? 0)
		this.quad.draw(program)
		gpuTimer.end()

		// 3. Reintegration.
		gpuTimer.begin("reintegrate")
		program = this.reintegrateProgram
		gl.bindFramebuffer(gl.FRAMEBUFFER, field.writeFramebuffer)
		gl.useProgram(program)
		bindTexture(gl, 0, field.readTexture, this.nearest)
		bindTexture(gl, 1, flow.textures[0], this.nearest)
		bindTexture(gl, 2, flow.textures[1], this.nearest)
		gl.uniform1i(uniform(gl, program, "u_state"), 0)
		gl.uniform1i(uniform(gl, program, "u_flow0"), 1)
		gl.uniform1i(uniform(gl, program, "u_flow1"), 2)
		gl.uniform1f(uniform(gl, program, "u_spread"), SPREAD)
		this.quad.draw(program)
		gpuTimer.end()
		field.swap()
		gl.bindFramebuffer(gl.FRAMEBUFFER, null)
	}

	/** Total matter per channel. Reads the field back: debug only. */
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

	clear(): void {
		this.requireField().upload(
			new Float32Array(fieldLength(this.width, this.height)),
		)
	}

	dispose(): void {
		const gl = this.gl
		gl.bindFramebuffer(gl.FRAMEBUFFER, null)
		for (let unit = 0; unit < 3; unit++) gl.bindSampler(unit, null)
		this.field?.dispose()
		if (this.affinity) disposeTarget(gl, this.affinity)
		this.disposeFlow()
		if (this.kernels) gl.deleteTexture(this.kernels)
		this.quad.dispose()
		gl.deleteSampler(this.nearest)
		gl.deleteSampler(this.linear)
		gl.deleteProgram(this.affinityProgram)
		gl.deleteProgram(this.flowProgram)
		gl.deleteProgram(this.reintegrateProgram)
		gl.deleteProgram(this.stampProgram)
		gl.deleteProgram(this.copyProgram)
	}

	private disposeFlow(): void {
		if (!this.flow) return
		const gl = this.gl
		gl.deleteFramebuffer(this.flow.framebuffer)
		for (const texture of this.flow.textures) gl.deleteTexture(texture)
		this.flow = undefined
	}

	private stretch(source: PingPong, destination: PingPong): void {
		const gl = this.gl
		gl.bindFramebuffer(gl.FRAMEBUFFER, destination.writeFramebuffer)
		gl.viewport(0, 0, destination.width, destination.height)
		gl.useProgram(this.copyProgram)
		bindTexture(gl, 0, source.readTexture, this.linear)
		gl.uniform1i(uniform(gl, this.copyProgram, "u_state"), 0)
		this.quad.draw(this.copyProgram)
		destination.swap()
		gl.bindFramebuffer(gl.FRAMEBUFFER, null)
	}

	private requireField(): PingPong {
		if (!this.field) throw new Error("Grid is not allocated")
		return this.field
	}

	private requireAffinity(): RenderTarget {
		if (!this.affinity) throw new Error("Affinity is not allocated")
		return this.affinity
	}

	private requireFlow(): FlowTargets {
		if (!this.flow) throw new Error("Flow is not allocated")
		return this.flow
	}

	private requireKernels(): WebGLTexture {
		if (!this.kernels) throw new Error("No world is loaded")
		return this.kernels
	}

	private requireWorld(): FlowWorld {
		if (!this.world) throw new Error("No world is loaded")
		return this.world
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
