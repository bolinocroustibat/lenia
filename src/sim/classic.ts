import type { Gpu } from "../gpu/context"
import { FftConvolution } from "../gpu/convolution"
import { fieldLength, PingPong } from "../gpu/field"
import {
	bindGroup,
	cached,
	computePipeline,
	dispatchCells,
	storageBuffer,
	uniformBuffer,
} from "../gpu/pipelines"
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
import {
	ADVECT_BYTES,
	ADVECT_WGSL,
	CLASSIC_RULE_BYTES,
	CLASSIC_STAMP_BYTES,
	CLASSIC_STAMP_WGSL,
	CLASSIC_WGSL,
} from "./classicWgsl"
import { stretchField } from "./flow"
import { STRETCH_WGSL } from "./flowWgsl"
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
	private readonly convolution: FftConvolution
	private readonly ruleBuffer: GPUBuffer
	private readonly stirBuffer: GPUBuffer
	private readonly stampBuffer: GPUBuffer
	private readonly stepPipeline: GPUComputePipeline
	private readonly advectPipeline: GPUComputePipeline
	private readonly stampPipeline: GPUComputePipeline
	private readonly stretchPipeline: GPUComputePipeline
	/** Channels the rule writes: where a tap sows. */
	private readonly live = [0, 0, 0]
	/** Matter right after `seed`: the yardstick for extinctions. */
	private sownMass = 0
	/** Bind groups of the step's passes, by the field texture each reads. */
	private advectGroups = new Map<GPUTexture, GPUBindGroup>()
	private stepGroups = new Map<GPUTexture, GPUBindGroup>()

	constructor(private readonly gpu: Gpu) {
		const device = gpu.device
		this.convolution = new FftConvolution(device, gpu.timer)
		this.stepPipeline = computePipeline(device, CLASSIC_WGSL, "classic")
		this.advectPipeline = computePipeline(device, ADVECT_WGSL, "advect")
		this.stampPipeline = computePipeline(
			device,
			CLASSIC_STAMP_WGSL,
			"classic stamp",
		)
		this.stretchPipeline = computePipeline(device, STRETCH_WGSL, "stretch")
		this.ruleBuffer = storageBuffer(device, CLASSIC_RULE_BYTES, "classic rule")
		this.stirBuffer = uniformBuffer(device, ADVECT_BYTES, "classic stir")
		this.stampBuffer = uniformBuffer(
			device,
			CLASSIC_STAMP_BYTES,
			"classic stamp",
		)
	}

	get gridWidth(): number {
		return this.width
	}

	get gridHeight(): number {
		return this.height
	}

	get fieldTexture(): GPUTexture {
		return this.requireField().read
	}

	resize(width: number, height: number): void {
		if (this.field && width === this.width && height === this.height) return
		const next = new PingPong(this.gpu.device, width, height)
		if (this.field) {
			stretchField(this.gpu, this.stretchPipeline, this.field, next)
			this.field.dispose()
		}
		this.field = next
		this.convolution.resize(width, height)
		this.advectGroups = new Map()
		this.stepGroups = new Map()
		this.width = width
		this.height = height
	}

	/** Load a creature's rule: its kernels and their parameters. */
	setCreature(creature: ClassicCreature): void {
		const device = this.gpu.device
		const rule = creature.rule
		if (rule.kernels.length === 0) throw new Error("Rule has no kernel")
		if (rule.kernels.length > MAX_CLASSIC_KERNELS) {
			throw new Error(
				`${creature.species} has ${rule.kernels.length} kernels, limit is ${MAX_CLASSIC_KERNELS}`,
			)
		}
		this.convolution.setKernels(
			rule.kernels.map((kernel) => {
				const radius = kernelRadius(rule, kernel) * creature.zoom
				return {
					footprint: kernelFootprint(radius),
					weights: buildClassicKernel(radius, kernel.peaks),
					source: kernel.source,
				}
			}),
		)

		// The Rule struct of CLASSIC_WGSL, in 4-byte words.
		const buffer = new ArrayBuffer(CLASSIC_RULE_BYTES)
		const words = new Uint32Array(buffer)
		const floats = new Float32Array(buffer)
		const mu = 2
		const sigma = mu + MAX_CLASSIC_KERNELS
		const weight = sigma + MAX_CLASSIC_KERNELS
		const dest = (weight + MAX_CLASSIC_KERNELS + 3) & ~3
		words[0] = rule.kernels.length
		floats[1] = rule.dt
		floats.fill(1, sigma, sigma + MAX_CLASSIC_KERNELS)
		const weights = kernelWeights(rule)
		this.live.fill(0)
		rule.kernels.forEach((kernel, index) => {
			floats[mu + index] = kernel.mu
			floats[sigma + index] = Math.max(kernel.sigma, 1e-4)
			floats[weight + index] = weights[index] ?? 0
			floats[dest + index * 4 + kernel.dest] = 1
			this.live[kernel.dest] = 1
		})
		device.queue.writeBuffer(this.ruleBuffer, 0, buffer)
		this.creature = creature
	}

	/**
	 * A blank field with the creature's copies, each placed and turned by
	 * `rng`, kept apart so they do not start inside one another.
	 */
	seed(rng: () => number): void {
		const creature = this.requireCreature()
		const field = new Float32Array(fieldLength(this.width, this.height))
		const gap = Math.max(...patternSize(creature)) * creature.zoom * SPACING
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
		const device = this.gpu.device
		const field = this.requireField()
		device.queue.writeBuffer(
			this.stampBuffer,
			0,
			new Float32Array([...this.live, radius, x, y, Math.random() * 100, 0]),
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
		const encoder = device.createCommandEncoder()

		if (stir) {
			device.queue.writeBuffer(
				this.stirBuffer,
				0,
				new Float32Array([stir.x, stir.y, stir.vx, stir.vy, stir.radius]),
			)
			dispatchCells(
				encoder,
				this.advectPipeline,
				cached(this.advectGroups, field.read, () =>
					bindGroup(device, this.advectPipeline, [
						field.read.createView(),
						{ buffer: this.stirBuffer },
						field.write.createView(),
					]),
				),
				this.width,
				this.height,
			)
			field.swap()
		}

		this.convolution.run(encoder, field.read)
		dispatchCells(
			encoder,
			this.stepPipeline,
			cached(this.stepGroups, field.read, () =>
				bindGroup(device, this.stepPipeline, [
					{ buffer: this.convolution.uniform },
					{ buffer: this.convolution.potentials },
					{ buffer: this.ruleBuffer },
					field.read.createView(),
					field.write.createView(),
				]),
			),
			this.width,
			this.height,
			{ timer, label: "classic" },
		)
		device.queue.submit([encoder.finish()])
		field.swap()
	}

	/**
	 * Classic Lenia can flood the field or die out, which Flow Lenia never
	 * does. Reads the field back: call it every few seconds, not every frame.
	 */
	async needsReseed(): Promise<boolean> {
		const [r, g, b] = await this.mass()
		const matter = r + g + b
		return (
			matter > this.width * this.height * FLOOD_SHARE ||
			matter < this.sownMass * EXTINCT_RATIO
		)
	}

	async mass(): Promise<number[]> {
		// Three kinds of matter: alpha stays 0.
		return (await this.requireField().mass()).slice(0, 3)
	}

	dispose(): void {
		this.field?.dispose()
		this.convolution.dispose()
		this.ruleBuffer.destroy()
		this.stirBuffer.destroy()
		this.stampBuffer.destroy()
	}

	private requireField(): PingPong {
		if (!this.field) throw new Error("Grid is not allocated")
		return this.field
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

/** A layer's value at (x, y), in pattern cells, read bilinearly; 0 outside. */
function patternSample(
	creature: ClassicCreature,
	layer: ClassicCreature["pattern"]["layers"][number],
	x: number,
	y: number,
): number {
	const [columns, rows] = patternSize(creature)
	const x0 = Math.floor(x)
	const y0 = Math.floor(y)
	const fx = x - x0
	const fy = y - y0
	const at = (cx: number, cy: number) =>
		cx < 0 || cy < 0 || cx >= columns || cy >= rows
			? 0
			: patternCell(creature, layer, cx, cy)
	const top = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx
	const bottom = at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx
	return top * (1 - fy) + bottom * fy
}

/**
 * Write one copy of a creature centered on (centerX, centerY), in one of the
 * eight orientations (quarter turns, mirrored or not) drawn from `rng`, its
 * pattern scaled by the creature's zoom. The kernels are round, so every
 * orientation lives the same way.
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
	const zoom = creature.zoom
	const [patternColumns, patternRows] = patternSize(creature)
	const columns = Math.round(patternColumns * zoom)
	const rows = Math.round(patternRows * zoom)
	const turns = Math.floor(rng() * 4)
	const mirror = rng() < 0.5
	for (const layer of creature.pattern.layers) {
		for (let y = 0; y < rows; y++) {
			for (let x = 0; x < columns; x++) {
				const value = patternSample(
					creature,
					layer,
					(x + 0.5) / zoom - 0.5,
					(y + 0.5) / zoom - 0.5,
				)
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
