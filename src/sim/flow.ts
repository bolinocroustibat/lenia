import type { Gpu } from "../gpu/context"
import { Fft2D, fftSize } from "../gpu/fft"
import { createFieldTexture, PingPong } from "../gpu/field"
import {
	bindGroup,
	computePipeline,
	dispatchCells,
	storageBuffer,
	uniformBuffer,
	WORKGROUP,
} from "../gpu/pipelines"
import {
	FFT_GRID_BYTES,
	FFT_GROWTH_WGSL,
	FFT_KERNEL_SIGNALS,
	FFT_KERNELS_WGSL,
	FFT_MULTIPLY_WGSL,
	FFT_PACK_WGSL,
	FFT_POTENTIAL_SIGNALS,
	FFT_SPECTRUM_SIGNALS,
	FLOW_STEP_BYTES,
	FLOW_WGSL,
	FLOW_WORLD_BYTES,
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
	type KernelAtlas,
	MAX_FLOW_KERNELS,
	packFlowKernels,
} from "./genome"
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

/**
 * One cell covers about `cellSize` CSS pixels on each axis. Sides are
 * rounded to lengths the FFT supports (2^a 3^b 5^c, from 32 to FFT_MAX), so
 * cells are square to a percent or two.
 */
export function gridSizeForCanvas(
	cssWidth: number,
	cssHeight: number,
	cellSize: number,
): GridSize {
	const cell = Math.max(1, cellSize)
	return {
		width: fftSize(Math.floor(cssWidth / cell)),
		height: fftSize(Math.floor(cssHeight / cell)),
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

/** Everything sized by the grid. */
interface Grid {
	field: PingPong
	affinity: GPUTexture
	flow: [GPUTexture, GPUTexture]
	fft: Fft2D
	/** The `Grid` uniform of the FFT passes. */
	uniform: GPUBuffer
	/** The matter's two signals, then their spectra. */
	spectrum: GPUBuffer
	/** The kernels packed in pairs (to compute their spectra), then the potentials. */
	potentials: GPUBuffer
	kernelSpectra: GPUBuffer
	/** The kernels' spectra match the loaded world. */
	ready: boolean
}

function signalBuffer(
	device: GPUDevice,
	width: number,
	height: number,
	signals: number,
	label: string,
): GPUBuffer {
	return device.createBuffer({
		label,
		size: width * height * signals * 8,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	})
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
	private atlas: KernelAtlas | undefined
	private readonly worldBuffer: GPUBuffer
	private readonly stepBuffer: GPUBuffer
	private readonly stampBuffer: GPUBuffer
	private readonly fftPipeline: GPUComputePipeline
	private readonly packPipeline: GPUComputePipeline
	private readonly kernelSpectraPipeline: GPUComputePipeline
	private readonly multiplyPipeline: GPUComputePipeline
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
		this.fftPipeline = Fft2D.pipeline(device)
		this.packPipeline = computePipeline(device, FFT_PACK_WGSL, "fft pack")
		this.kernelSpectraPipeline = computePipeline(
			device,
			FFT_KERNELS_WGSL,
			"fft kernels",
		)
		this.multiplyPipeline = computePipeline(
			device,
			FFT_MULTIPLY_WGSL,
			"fft multiply",
		)
		this.growthPipeline = computePipeline(device, FFT_GROWTH_WGSL, "fft growth")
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

	/** The current matter, rgba32float with matter in RGB. */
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
		const uniform = uniformBuffer(device, FFT_GRID_BYTES, "fft grid")
		device.queue.writeBuffer(uniform, 0, new Uint32Array([width, height]))
		this.grid = {
			field,
			affinity: createFieldTexture(device, width, height, "affinity"),
			flow: [
				createFieldTexture(device, width, height, "flow 0"),
				createFieldTexture(device, width, height, "flow 1"),
			],
			fft: new Fft2D(device, this.fftPipeline, width, height),
			uniform,
			spectrum: signalBuffer(
				device,
				width,
				height,
				FFT_SPECTRUM_SIGNALS,
				"spectrum",
			),
			potentials: signalBuffer(
				device,
				width,
				height,
				FFT_POTENTIAL_SIGNALS,
				"potentials",
			),
			kernelSpectra: signalBuffer(
				device,
				width,
				height,
				FFT_KERNEL_SIGNALS,
				"kernel spectra",
			),
			ready: false,
		}
		this.width = width
		this.height = height
	}

	/** Load a world's kernels. The field is left as it is. */
	setWorld(world: FlowWorld): void {
		const atlas = packFlowKernels(world.kernels)
		this.atlas = atlas
		if (this.grid) this.grid.ready = false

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
		ints.set(atlas.reach, 0)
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
		this.requireGrid().field.upload(seedWorld(this.width, this.height, rng))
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
		const grid = this.requireGrid()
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

		const state = grid.field.read.createView()
		const affinity = grid.affinity.createView()
		const flow0 = grid.flow[0].createView()
		const flow1 = grid.flow[1].createView()
		const encoder = device.createCommandEncoder()
		this.computeAffinity(encoder, grid, state, affinity)
		dispatchCells(
			encoder,
			this.flowPipeline,
			bindGroup(device, this.flowPipeline, [
				state,
				affinity,
				{ buffer: this.stepBuffer },
				flow0,
				flow1,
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
				flow0,
				flow1,
				{ buffer: this.stepBuffer },
				grid.field.write.createView(),
			]),
			this.width,
			this.height,
			{ timer, label: "reintegrate" },
			this.reintegrateWorkgroup,
		)
		device.queue.submit([encoder.finish()])
		grid.field.swap()
	}

	/** Total matter per channel. Reads the field back: debug only. */
	mass(): Promise<[number, number, number]> {
		return this.requireGrid().field.mass()
	}

	dispose(): void {
		if (this.grid) this.disposeGrid(this.grid)
		this.grid = undefined
		this.worldBuffer.destroy()
		this.stepBuffer.destroy()
		this.stampBuffer.destroy()
	}

	/** The affinity from the spectra (see the FFT passes in flowWgsl.ts). */
	private computeAffinity(
		encoder: GPUCommandEncoder,
		grid: Grid,
		state: GPUTextureView,
		affinity: GPUTextureView,
	): void {
		const { device, timer } = this.gpu
		const uniform = { buffer: grid.uniform }
		if (!grid.ready) {
			this.writeKernelPairs(grid)
			grid.fft.run(encoder, grid.potentials, FFT_POTENTIAL_SIGNALS, false)
			dispatchCells(
				encoder,
				this.kernelSpectraPipeline,
				bindGroup(device, this.kernelSpectraPipeline, [
					uniform,
					{ buffer: grid.potentials },
					{ buffer: grid.kernelSpectra },
				]),
				this.width,
				this.height,
			)
			grid.ready = true
		}
		dispatchCells(
			encoder,
			this.packPipeline,
			bindGroup(device, this.packPipeline, [
				uniform,
				state,
				{ buffer: grid.spectrum },
			]),
			this.width,
			this.height,
			{ timer, label: "fft pack" },
		)
		grid.fft.run(encoder, grid.spectrum, FFT_SPECTRUM_SIGNALS, false, {
			timer,
			label: "fft forward",
		})
		dispatchCells(
			encoder,
			this.multiplyPipeline,
			bindGroup(device, this.multiplyPipeline, [
				uniform,
				{ buffer: grid.spectrum },
				{ buffer: grid.kernelSpectra },
				{ buffer: this.worldBuffer },
				{ buffer: grid.potentials },
			]),
			this.width,
			this.height,
			{ timer, label: "fft multiply" },
		)
		grid.fft.run(encoder, grid.potentials, FFT_POTENTIAL_SIGNALS, true, {
			timer,
			label: "fft inverse",
		})
		dispatchCells(
			encoder,
			this.growthPipeline,
			bindGroup(device, this.growthPipeline, [
				uniform,
				{ buffer: grid.potentials },
				{ buffer: this.worldBuffer },
				affinity,
			]),
			this.width,
			this.height,
			{ timer, label: "fft growth" },
		)
	}

	/**
	 * Every kernel as a full-size image, wrapped around cell (0, 0), two per
	 * complex signal (kernel 2j real, 2j + 1 imaginary), into `potentials`:
	 * the forward FFT then gives their spectra.
	 */
	private writeKernelPairs(grid: Grid): void {
		const atlas = this.requireAtlas()
		const { width, height } = this
		const cells = width * height
		const data = new Float32Array(cells * FFT_POTENTIAL_SIGNALS * 2)
		const size = atlas.radius * 2 + 1
		for (let kernel = 0; kernel < MAX_FLOW_KERNELS; kernel++) {
			const layer = Math.floor(kernel / 4)
			const component = kernel % 4
			const signal = Math.floor(kernel / 2)
			const part = kernel % 2
			for (let y = 0; y < size; y++) {
				const row = (((y - atlas.radius) % height) + height) % height
				for (let x = 0; x < size; x++) {
					const weight =
						atlas.data[((layer * size + y) * size + x) * 4 + component] ?? 0
					if (weight === 0) continue
					const column = (((x - atlas.radius) % width) + width) % width
					data[(signal * cells + row * width + column) * 2 + part] += weight
				}
			}
		}
		this.gpu.device.queue.writeBuffer(grid.potentials, 0, data)
	}

	private disposeGrid(grid: Grid): void {
		grid.field.dispose()
		grid.affinity.destroy()
		for (const texture of grid.flow) texture.destroy()
		grid.fft.dispose()
		grid.uniform.destroy()
		grid.spectrum.destroy()
		grid.potentials.destroy()
		grid.kernelSpectra.destroy()
	}

	private requireGrid(): Grid {
		if (!this.grid) throw new Error("Grid is not allocated")
		return this.grid
	}

	private requireAtlas(): KernelAtlas {
		if (!this.atlas) throw new Error("No world is loaded")
		return this.atlas
	}

	private requireWorld(): FlowWorld {
		if (!this.world) throw new Error("No world is loaded")
		return this.world
	}
}
