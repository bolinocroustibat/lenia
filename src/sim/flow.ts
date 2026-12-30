import type { Gpu } from "../gpu/context"
import { FftConvolution } from "../gpu/convolution"
import { FFT_SIZES, fftSize } from "../gpu/fft"
import { createFieldTexture, PingPong } from "../gpu/field"
import {
	bindGroup,
	cached,
	computePipeline,
	dispatchCells,
	storageBuffer,
	uniformBuffer,
	WORKGROUP,
} from "../gpu/pipelines"
import {
	FLOW_STEP_BYTES,
	FLOW_WGSL,
	FLOW_WORLD_BYTES,
	GROWTH_WGSL,
	REINTEGRATE_TILE,
	REINTEGRATE_TILE_BYTES,
	REINTEGRATE_TILED_WGSL,
	REINTEGRATE_WGSL,
	REINTEGRATION_RADIUS,
	STAMP_BYTES,
	STAMP_WGSL,
	STRETCH_WGSL,
} from "./flowWgsl"
import {
	type FlowWorld,
	flowKernelImages,
	layerReach,
	MAX_FLOW_KERNELS,
} from "./genome"
import { seedWorld } from "./seed"
import type { Simulation, Stir } from "./simulation"

/** Flow Lenia time step (also shown in the rule sheet). */
export const FLOW_DT = 0.2
/** Half side of the square each cell's matter is spread over when it moves. */
const SPREAD = 0.65

export interface GridSize {
	width: number
	height: number
}

/**
 * One cell covers about `cellSize` CSS pixels on each axis. Sides must be
 * lengths the FFT supports (2^a 3^b 5^c, from 32 to FFT_MAX): the pair is
 * chosen together, so cells stay square (to 2 or 3 percent on usual
 * screens) while their count stays within about 20 percent of the wanted one.
 */
export function gridSizeForCanvas(
	cssWidth: number,
	cssHeight: number,
	cellSize: number,
): GridSize {
	const cell = Math.max(1, cellSize)
	const wantWidth = Math.max(1, cssWidth / cell)
	const wantHeight = Math.max(1, cssHeight / cell)
	let best = { width: fftSize(wantWidth), height: fftSize(wantHeight) }
	let bestCost = Number.POSITIVE_INFINITY
	for (const width of FFT_SIZES) {
		for (const height of FFT_SIZES) {
			// A stretched cell shows more than a few percent of cells more or less.
			const stretch = Math.abs(
				Math.log(width / wantWidth / (height / wantHeight)),
			)
			const count = Math.abs(
				Math.log((width * height) / (wantWidth * wantHeight)),
			)
			const cost = stretch + count / 4
			if (cost < bestCost) {
				bestCost = cost
				best = { width, height }
			}
		}
	}
	return best
}

/** Copy `source` into `destination`, stretched bilinearly, then swap it. */
export function stretchField(
	gpu: Gpu,
	pipeline: GPUComputePipeline,
	source: PingPong,
	destination: PingPong,
): void {
	const encoder = gpu.device.createCommandEncoder()
	dispatchCells(
		encoder,
		pipeline,
		bindGroup(gpu.device, pipeline, [
			source.read.createView(),
			destination.write.createView(),
		]),
		destination.width,
		destination.height,
	)
	gpu.device.queue.submit([encoder.finish()])
	destination.swap()
}

/** Textures sized by the grid. */
interface Grid {
	field: PingPong
	affinity: GPUTexture
	flow: [GPUTexture, GPUTexture]
	/** Bind groups of a step, by the field texture it reads. */
	passes: Map<GPUTexture, StepGroups>
}

/** Bind groups of the growth, flow and reintegration passes. */
interface StepGroups {
	growth: GPUBindGroup
	flow: GPUBindGroup
	reintegrate: GPUBindGroup
}

/**
 * Flow Lenia on the GPU. Each step runs the affinity (every kernel's
 * convolution by FFT, then the growth), the flow (Sobel gradients), then the
 * reintegration (matter moves, and its total is conserved).
 */
export class FlowSimulation implements Simulation {
	/** Multiplies the world's theta (see Season.density). */
	densityScale = 1
	private grid: Grid | undefined
	private width = 0
	private height = 0
	private world: FlowWorld | undefined
	private readonly convolution: FftConvolution
	private readonly worldBuffer: GPUBuffer
	private readonly stepBuffer: GPUBuffer
	private readonly stampBuffer: GPUBuffer
	private readonly growthPipeline: GPUComputePipeline
	private readonly flowPipeline: GPUComputePipeline
	private readonly reintegratePipeline: GPUComputePipeline
	/** Side of the reintegration's workgroup: tiled, or direct when the adapter lacks workgroup memory. */
	private readonly reintegrateWorkgroup: number
	private readonly stampPipeline: GPUComputePipeline
	private readonly stretchPipeline: GPUComputePipeline
	private readonly stepData = new Float32Array(FLOW_STEP_BYTES / 4)

	constructor(private readonly gpu: Gpu) {
		const device = gpu.device
		this.convolution = new FftConvolution(device, gpu.timer)
		this.growthPipeline = computePipeline(device, GROWTH_WGSL, "growth")
		this.flowPipeline = computePipeline(device, FLOW_WGSL, "flow")
		const tiled =
			device.limits.maxComputeWorkgroupStorageSize >= REINTEGRATE_TILE_BYTES
		this.reintegratePipeline = tiled
			? computePipeline(device, REINTEGRATE_TILED_WGSL, "reintegrate (tiled)")
			: computePipeline(device, REINTEGRATE_WGSL, "reintegrate")
		this.reintegrateWorkgroup = tiled ? REINTEGRATE_TILE : WORKGROUP
		this.stampPipeline = computePipeline(device, STAMP_WGSL, "stamp")
		this.stretchPipeline = computePipeline(device, STRETCH_WGSL, "stretch")
		this.worldBuffer = storageBuffer(device, FLOW_WORLD_BYTES, "flow world")
		this.stepBuffer = uniformBuffer(device, FLOW_STEP_BYTES, "flow step")
		this.stampBuffer = uniformBuffer(device, STAMP_BYTES, "flow stamp")
	}

	get gridWidth(): number {
		return this.width
	}

	get gridHeight(): number {
		return this.height
	}

	/** The current matter, rgba32float: one kind of matter per component. */
	get fieldTexture(): GPUTexture {
		return this.requireGrid().field.read
	}

	/**
	 * Replace the grids. An existing field is stretched into the new size.
	 * Both sides must suit the FFT (see gridSizeForCanvas).
	 */
	resize(width: number, height: number): void {
		if (this.grid && width === this.width && height === this.height) return
		const device = this.gpu.device
		const field = new PingPong(device, width, height)
		const previous = this.grid
		if (previous) {
			stretchField(this.gpu, this.stretchPipeline, previous.field, field)
			this.disposeGrid(previous)
		}
		this.grid = {
			field,
			affinity: createFieldTexture(device, width, height, "affinity"),
			flow: [
				createFieldTexture(device, width, height, "flow 0"),
				createFieldTexture(device, width, height, "flow 1"),
			],
			passes: new Map(),
		}
		this.convolution.resize(width, height)
		this.width = width
		this.height = height
	}

	/** Load a world's kernels. The field is left as it is. */
	setWorld(world: FlowWorld): void {
		this.convolution.setKernels(flowKernelImages(world.kernels))

		// The World struct of flowWgsl.ts, in 4-byte words: reach, then mu,
		// sigma, h (a vec4 per layer), source and dest (a vec4 per kernel).
		const data = new ArrayBuffer(FLOW_WORLD_BYTES)
		const ints = new Int32Array(data)
		const floats = new Float32Array(data)
		const mu = 4
		const sigma = mu + MAX_FLOW_KERNELS
		const h = sigma + MAX_FLOW_KERNELS
		const source = h + MAX_FLOW_KERNELS
		const dest = source + MAX_FLOW_KERNELS * 4
		ints.set(layerReach(world.kernels), 0)
		floats.fill(1, sigma, sigma + MAX_FLOW_KERNELS)
		world.kernels.forEach((kernel, index) => {
			floats[source + index * 4 + kernel.source] = 1
			floats[dest + index * 4 + kernel.dest] = 1
			floats[mu + index] = kernel.mu
			floats[sigma + index] = Math.max(kernel.sigma, 1e-4)
			floats[h + index] = kernel.h
		})
		this.gpu.device.queue.writeBuffer(this.worldBuffer, 0, data)
		this.world = world
	}

	/** Scatter fresh matter, drawn from `rng` (the world's seed). */
	seed(rng: () => number): void {
		const channels = this.requireWorld().channels
		this.requireGrid().field.upload(
			seedWorld(this.width, this.height, rng, channels),
		)
	}

	/** Add a blob of matter around (x, y), in cells. */
	sow(x: number, y: number, radius: number, amount: readonly number[]): void {
		const device = this.gpu.device
		const field = this.requireGrid().field
		device.queue.writeBuffer(
			this.stampBuffer,
			0,
			new Float32Array([
				amount[0] ?? 0,
				amount[1] ?? 0,
				amount[2] ?? 0,
				amount[3] ?? 0,
				x,
				y,
				radius,
				Math.random() * 100,
			]),
		)
		const encoder = device.createCommandEncoder()
		dispatchCells(
			encoder,
			this.stampPipeline,
			bindGroup(device, this.stampPipeline, [
				field.read.createView(),
				{ buffer: this.stampBuffer },
				field.write.createView(),
			]),
			this.width,
			this.height,
		)
		device.queue.submit([encoder.finish()])
		field.swap()
	}

	step(stir: Stir | undefined): void {
		const { device, timer } = this.gpu
		const grid = this.requireGrid()
		const world = this.requireWorld()

		// The Step struct of FLOW_WGSL and the reintegration.
		const step = this.stepData
		step[0] = world.theta * this.densityScale
		step[1] = FLOW_DT
		step[2] = REINTEGRATION_RADIUS - SPREAD
		step[3] = SPREAD
		step[4] = stir?.x ?? 0
		step[5] = stir?.y ?? 0
		step[6] = stir?.vx ?? 0
		step[7] = stir?.vy ?? 0
		step[8] = stir?.radius ?? 0
		device.queue.writeBuffer(this.stepBuffer, 0, step)

		const state = grid.field.read
		const groups = cached(grid.passes, state, () => this.stepGroups(grid))
		const encoder = device.createCommandEncoder()

		// 1. Affinity: every kernel's potential by FFT, then the growth.
		this.convolution.run(encoder, state)
		dispatchCells(
			encoder,
			this.growthPipeline,
			groups.growth,
			this.width,
			this.height,
			{ timer, label: "growth" },
		)

		// 2. Flow.
		dispatchCells(
			encoder,
			this.flowPipeline,
			groups.flow,
			this.width,
			this.height,
			{ timer, label: "flow" },
		)

		// 3. Reintegration.
		dispatchCells(
			encoder,
			this.reintegratePipeline,
			groups.reintegrate,
			this.width,
			this.height,
			{ timer, label: "reintegrate" },
			this.reintegrateWorkgroup,
		)
		device.queue.submit([encoder.finish()])
		grid.field.swap()
	}

	/** Total matter per channel. Reads the field back: debug only. */
	mass(): Promise<number[]> {
		return this.requireGrid().field.mass()
	}

	dispose(): void {
		if (this.grid) this.disposeGrid(this.grid)
		this.grid = undefined
		this.convolution.dispose()
		this.worldBuffer.destroy()
		this.stepBuffer.destroy()
		this.stampBuffer.destroy()
	}

	/** A step's bind groups, for the field texture `grid.field.read` holds now. */
	private stepGroups(grid: Grid): StepGroups {
		const device = this.gpu.device
		const state = grid.field.read.createView()
		const affinity = grid.affinity.createView()
		const flow0 = grid.flow[0].createView()
		const flow1 = grid.flow[1].createView()
		return {
			growth: bindGroup(device, this.growthPipeline, [
				{ buffer: this.convolution.uniform },
				{ buffer: this.convolution.potentials },
				{ buffer: this.worldBuffer },
				affinity,
			]),
			flow: bindGroup(device, this.flowPipeline, [
				state,
				affinity,
				{ buffer: this.stepBuffer },
				flow0,
				flow1,
			]),
			reintegrate: bindGroup(device, this.reintegratePipeline, [
				state,
				flow0,
				flow1,
				{ buffer: this.stepBuffer },
				grid.field.write.createView(),
			]),
		}
	}

	private disposeGrid(grid: Grid): void {
		grid.field.dispose()
		grid.affinity.destroy()
		for (const texture of grid.flow) texture.destroy()
	}

	private requireGrid(): Grid {
		if (!this.grid) throw new Error("Grid is not allocated")
		return this.grid
	}

	private requireWorld(): FlowWorld {
		if (!this.world) throw new Error("No world is loaded")
		return this.world
	}
}
