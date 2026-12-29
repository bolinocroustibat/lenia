import type { Gpu } from "../gpu/context"
import { createFieldTexture, PingPong } from "../gpu/field"
import {
	bindGroup,
	computePipeline,
	dispatchCells,
	storageBuffer,
	uniformBuffer,
} from "../gpu/pipelines"
import {
	AFFINITY_WGSL,
	FLOW_STEP_BYTES,
	FLOW_WGSL,
	FLOW_WORLD_BYTES,
	REINTEGRATE_WGSL,
	REINTEGRATION_RADIUS,
	STAMP_BYTES,
	STAMP_WGSL,
	STRETCH_WGSL,
} from "./flowWgsl"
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

/**
 * Flow Lenia on the GPU. Each step runs three compute passes:
 * affinity (convolutions + growth), flow (Sobel gradients), then
 * reintegration (matter moves, and its total is conserved).
 */
export class FlowSimulation implements Simulation {
	/** Multiplies the world's theta (see Season.density). */
	densityScale = 1
	private field: PingPong | undefined
	private affinity: GPUTexture | undefined
	private flow: [GPUTexture, GPUTexture] | undefined
	private width = 0
	private height = 0
	private world: FlowWorld | undefined
	private kernels: GPUBuffer | undefined
	private readonly worldBuffer: GPUBuffer
	private readonly stepBuffer: GPUBuffer
	private readonly stampBuffer: GPUBuffer
	private readonly affinityPipeline: GPUComputePipeline
	private readonly flowPipeline: GPUComputePipeline
	private readonly reintegratePipeline: GPUComputePipeline
	private readonly stampPipeline: GPUComputePipeline
	private readonly stretchPipeline: GPUComputePipeline
	private readonly stepData = new Float32Array(FLOW_STEP_BYTES / 4)

	constructor(private readonly gpu: Gpu) {
		const device = gpu.device
		this.affinityPipeline = computePipeline(device, AFFINITY_WGSL, "affinity")
		this.flowPipeline = computePipeline(device, FLOW_WGSL, "flow")
		this.reintegratePipeline = computePipeline(
			device,
			REINTEGRATE_WGSL,
			"reintegrate",
		)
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

	/** The current matter, rgba32float with matter in RGB. */
	get fieldTexture(): GPUTexture {
		return this.requireField().read
	}

	/** Replace the grids. An existing field is stretched into the new size. */
	resize(width: number, height: number): void {
		if (this.field && width === this.width && height === this.height) return
		const device = this.gpu.device
		const next = new PingPong(device, width, height)
		if (this.field) {
			stretchField(this.gpu, this.stretchPipeline, this.field, next)
			this.field.dispose()
		}
		this.field = next
		this.affinity?.destroy()
		this.affinity = createFieldTexture(device, width, height, "affinity")
		for (const texture of this.flow ?? []) texture.destroy()
		this.flow = [
			createFieldTexture(device, width, height, "flow 0"),
			createFieldTexture(device, width, height, "flow 1"),
		]
		this.width = width
		this.height = height
	}

	/** Load a world's kernels. The field is left as it is. */
	setWorld(world: FlowWorld): void {
		const device = this.gpu.device
		const atlas = packFlowKernels(world.kernels)
		this.kernels?.destroy()
		this.kernels = storageBuffer(device, atlas.data.byteLength, "flow kernels")
		device.queue.writeBuffer(this.kernels, 0, atlas.data)

		// The World struct of AFFINITY_WGSL, in floats: radius, then reach
		// at 4, then mu, sigma, h (a vec4 per layer), source and dest (a vec4
		// per kernel).
		const data = new ArrayBuffer(FLOW_WORLD_BYTES)
		const ints = new Int32Array(data)
		const floats = new Float32Array(data)
		const mu = 8
		const sigma = mu + MAX_FLOW_KERNELS
		const h = sigma + MAX_FLOW_KERNELS
		const source = h + MAX_FLOW_KERNELS
		const dest = source + MAX_FLOW_KERNELS * 4
		ints[0] = atlas.radius
		ints.set(atlas.reach, 4)
		floats.fill(1, sigma, sigma + MAX_FLOW_KERNELS)
		world.kernels.forEach((kernel, index) => {
			floats[source + index * 4 + kernel.source] = 1
			floats[dest + index * 4 + kernel.dest] = 1
			floats[mu + index] = kernel.mu
			floats[sigma + index] = Math.max(kernel.sigma, 1e-4)
			floats[h + index] = kernel.h
		})
		device.queue.writeBuffer(this.worldBuffer, 0, data)
		this.world = world
	}

	/** Scatter fresh matter, drawn from `rng` (the world's seed). */
	seed(rng: () => number): void {
		this.requireField().upload(seedWorld(this.width, this.height, rng))
	}

	/** Add a blob of matter around (x, y), in cells. */
	sow(x: number, y: number, radius: number, amount: readonly number[]): void {
		const device = this.gpu.device
		const field = this.requireField()
		device.queue.writeBuffer(
			this.stampBuffer,
			0,
			new Float32Array([
				amount[0] ?? 0,
				amount[1] ?? 0,
				amount[2] ?? 0,
				radius,
				x,
				y,
				Math.random() * 100,
				0,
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
		const field = this.requireField()
		const affinity = this.requireAffinity()
		const [flow0, flow1] = this.requireFlow()
		const kernels = this.requireKernels()
		const world = this.requireWorld()

		// The Step struct of FLOW_WGSL and REINTEGRATE_WGSL.
		const step = this.stepData
		step[0] = world.theta * this.densityScale
		step[1] = DT
		step[2] = REINTEGRATION_RADIUS - SPREAD
		step[3] = SPREAD
		step[4] = stir?.x ?? 0
		step[5] = stir?.y ?? 0
		step[6] = stir?.vx ?? 0
		step[7] = stir?.vy ?? 0
		step[8] = stir?.radius ?? 0
		device.queue.writeBuffer(this.stepBuffer, 0, step)

		const state = field.read.createView()
		const affinityView = affinity.createView()
		const flow0View = flow0.createView()
		const flow1View = flow1.createView()
		const encoder = device.createCommandEncoder()
		dispatchCells(
			encoder,
			this.affinityPipeline,
			bindGroup(device, this.affinityPipeline, [
				state,
				{ buffer: kernels },
				{ buffer: this.worldBuffer },
				affinityView,
			]),
			this.width,
			this.height,
			{ timer, label: "affinity" },
		)
		dispatchCells(
			encoder,
			this.flowPipeline,
			bindGroup(device, this.flowPipeline, [
				state,
				affinityView,
				{ buffer: this.stepBuffer },
				flow0View,
				flow1View,
			]),
			this.width,
			this.height,
			{ timer, label: "flow" },
		)
		dispatchCells(
			encoder,
			this.reintegratePipeline,
			bindGroup(device, this.reintegratePipeline, [
				state,
				flow0View,
				flow1View,
				{ buffer: this.stepBuffer },
				field.write.createView(),
			]),
			this.width,
			this.height,
			{ timer, label: "reintegrate" },
		)
		device.queue.submit([encoder.finish()])
		field.swap()
	}

	/** Total matter per channel. Reads the field back: debug only. */
	mass(): Promise<[number, number, number]> {
		return this.requireField().mass()
	}

	dispose(): void {
		this.field?.dispose()
		this.affinity?.destroy()
		for (const texture of this.flow ?? []) texture.destroy()
		this.kernels?.destroy()
		this.worldBuffer.destroy()
		this.stepBuffer.destroy()
		this.stampBuffer.destroy()
	}

	private requireField(): PingPong {
		if (!this.field) throw new Error("Grid is not allocated")
		return this.field
	}

	private requireAffinity(): GPUTexture {
		if (!this.affinity) throw new Error("Affinity is not allocated")
		return this.affinity
	}

	private requireFlow(): [GPUTexture, GPUTexture] {
		if (!this.flow) throw new Error("Flow is not allocated")
		return this.flow
	}

	private requireKernels(): GPUBuffer {
		if (!this.kernels) throw new Error("No world is loaded")
		return this.kernels
	}

	private requireWorld(): FlowWorld {
		if (!this.world) throw new Error("No world is loaded")
		return this.world
	}
}
