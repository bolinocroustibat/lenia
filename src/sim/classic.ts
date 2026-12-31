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
	type ClassicGenome,
	type ClassicPattern,
	kernelFootprint,
	kernelRadius,
	kernelWeights,
	MAX_CLASSIC_KERNELS,
} from "./classicRule"
import {
	CLASSIC_RULE_BYTES,
	CLASSIC_STAMP_BYTES,
	CLASSIC_STAMP_WGSL,
	CLASSIC_WGSL,
} from "./classicWgsl"
import { stretchField } from "./flow"
import { STRETCH_WGSL } from "./flowWgsl"
import { seedWorld } from "./seed"
import type { Point, Simulation } from "./simulation"

/**
 * Reseed when matter covers more than this share of the field's cells (a
 * flood: two Hydrogeminium that collide fill about 40 %)…
 */
const FLOOD_SHARE = 0.25
/** …or falls under this share of what was sown (extinction). */
const EXTINCT_RATIO = 0.15
/**
 * Creatures start at least this many creature sizes apart (the largest of
 * the world's).
 */
const SPACING = 1.6

/** How a rule is shown: copies of its pattern, and their size. */
export interface ClassicSowing {
	copies: number
	zoom: number
	/**
	 * Other creatures of the same rule, each sown `copies` times beside the
	 * genome's own pattern: several species in one world.
	 */
	cast?: readonly CastMember[]
}

/** One species of a world's cast: its pattern and how many to sow. */
export interface CastMember {
	pattern: ClassicPattern
	copies: number
}

/**
 * Classic Lenia on the GPU: matter that grows and dies under one rule, one
 * kernel or many (each reads one channel and feeds one). Matter is not
 * conserved, so a world can die out or flood the field: `seed` then stamps
 * fresh creatures, or fresh noise when the genome holds no pattern.
 */
export class ClassicSimulation implements Simulation {
	/** Classic Lenia has no density threshold: seasons change only tempo here. */
	densityScale = 1
	private field: PingPong | undefined
	private width = 0
	private height = 0
	private genome: ClassicGenome | undefined
	private sowing: ClassicSowing = { copies: 1, zoom: 1 }
	private readonly convolution: FftConvolution
	private readonly ruleBuffer: GPUBuffer
	private readonly stampBuffer: GPUBuffer
	private readonly stepPipeline: GPUComputePipeline
	private readonly stampPipeline: GPUComputePipeline
	private readonly stretchPipeline: GPUComputePipeline
	/** Channels the rule writes: where a tap sows. */
	private readonly live = [0, 0, 0]
	/** Matter right after `seed`: the yardstick for extinctions. */
	private sownMass = 0
	/** Bind groups of the step's passes, by the field texture each reads. */
	private stepGroups = new Map<GPUTexture, GPUBindGroup>()

	constructor(private readonly gpu: Gpu) {
		const device = gpu.device
		this.convolution = new FftConvolution(device, gpu.timer)
		this.stepPipeline = computePipeline(device, CLASSIC_WGSL, "classic")
		this.stampPipeline = computePipeline(
			device,
			CLASSIC_STAMP_WGSL,
			"classic stamp",
		)
		this.stretchPipeline = computePipeline(device, STRETCH_WGSL, "stretch")
		this.ruleBuffer = storageBuffer(device, CLASSIC_RULE_BYTES, "classic rule")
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
		this.stepGroups = new Map()
		this.width = width
		this.height = height
	}

	/**
	 * Load a genome's rule, its kernels scaled by `sowing.zoom`, and the
	 * pattern `seed` will sow.
	 */
	setGenome(genome: ClassicGenome, sowing: ClassicSowing): void {
		const device = this.gpu.device
		const rule = genome.rule
		if (rule.kernels.length === 0) throw new Error("Rule has no kernel")
		if (rule.kernels.length > MAX_CLASSIC_KERNELS) {
			throw new Error(
				`Rule has ${rule.kernels.length} kernels, limit is ${MAX_CLASSIC_KERNELS}`,
			)
		}
		this.convolution.setKernels(
			rule.kernels.map((kernel) => {
				const radius = kernelRadius(rule, kernel) * sowing.zoom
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
		this.genome = genome
		this.sowing = sowing
	}

	/**
	 * A blank field with the pattern's copies and the cast's, each placed
	 * and turned by `rng`, kept apart so they do not start inside one
	 * another. Without any pattern, noisy patches in the channels the rule
	 * writes, as a Flow world is sown, each about as wide as the rule's reach.
	 */
	seed(rng: () => number): void {
		const genome = this.requireGenome()
		const { copies, cast = [] } = this.sowing
		const members = genome.pattern
			? [{ pattern: genome.pattern, copies }, ...cast]
			: cast
		const field =
			members.length > 0
				? this.patternField(members, rng)
				: this.noiseField(genome.rule.radius * this.sowing.zoom, rng)
		this.requireField().upload(field)
		let mass = 0
		for (let index = 0; index < field.length; index += 4) {
			mass += (field[index] ?? 0) + (field[index + 1] ?? 0)
			mass += field[index + 2] ?? 0
		}
		this.sownMass = mass
	}

	/**
	 * Noise around the segment from-to, in every channel the rule writes: the
	 * rule decides whether it lives. `amount`'s largest value scales it.
	 */
	sow(from: Point, to: Point, radius: number, amount: readonly number[]): void {
		const device = this.gpu.device
		const field = this.requireField()
		device.queue.writeBuffer(
			this.stampBuffer,
			0,
			new Float32Array([
				...this.live,
				radius,
				from.x,
				from.y,
				to.x,
				to.y,
				Math.random() * 100,
				Math.max(0, ...amount),
				0,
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

	step(): void {
		const { device, timer } = this.gpu
		const field = this.requireField()
		const encoder = device.createCommandEncoder()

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
		this.stampBuffer.destroy()
	}

	private requireField(): PingPong {
		if (!this.field) throw new Error("Grid is not allocated")
		return this.field
	}

	private requireGenome(): ClassicGenome {
		if (!this.genome) throw new Error("No genome is loaded")
		return this.genome
	}

	/** Each member's copies, in turn, at free places: see `seed`. */
	private patternField(
		members: readonly CastMember[],
		rng: () => number,
	): Float32Array<ArrayBuffer> {
		const { zoom } = this.sowing
		const field = new Float32Array(fieldLength(this.width, this.height))
		// The largest creature's size sets the gap between any two.
		const gap =
			Math.max(
				...members.map(({ pattern }) =>
					Math.max(pattern.width, pattern.height),
				),
			) *
			zoom *
			SPACING
		const placed: [number, number][] = []
		for (const { pattern, copies } of members) {
			let sown = 0
			for (let attempt = 0; attempt < copies * 30 && sown < copies; attempt++) {
				const x = Math.floor(rng() * this.width)
				const y = Math.floor(rng() * this.height)
				if (
					placed.some(([px, py]) => torusDistance(x, y, px, py, this) < gap)
				) {
					continue
				}
				placed.push([x, y])
				sown++
				stamp(field, this.width, this.height, pattern, zoom, x, y, rng)
			}
		}
		return field
	}

	/** Noise in the channels the rule writes, clipped to 1 as the step clips. */
	private noiseField(
		reach: number,
		rng: () => number,
	): Float32Array<ArrayBuffer> {
		const live = [0, 1, 2].filter((channel) => this.live[channel])
		const noise = seedWorld(this.width, this.height, rng, live.length, reach)
		const field = new Float32Array(noise.length)
		for (let cell = 0; cell < noise.length; cell += 4) {
			live.forEach((channel, kind) => {
				field[cell + channel] = Math.min(1, noise[cell + kind] ?? 0)
			})
		}
		return field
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
	pattern: ClassicPattern,
	cells: Float32Array,
	x: number,
	y: number,
): number {
	const columns = pattern.width
	const rows = pattern.height
	const x0 = Math.floor(x)
	const y0 = Math.floor(y)
	const fx = x - x0
	const fy = y - y0
	const at = (cx: number, cy: number) =>
		cx < 0 || cy < 0 || cx >= columns || cy >= rows
			? 0
			: (cells[cy * columns + cx] ?? 0)
	const top = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx
	const bottom = at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx
	return top * (1 - fy) + bottom * fy
}

/**
 * Write one copy of a pattern centered on (centerX, centerY), in one of the
 * eight orientations (quarter turns, mirrored or not) drawn from `rng`,
 * scaled by `zoom`. The kernels are round, so every orientation lives the
 * same way.
 */
function stamp(
	field: Float32Array,
	width: number,
	height: number,
	pattern: ClassicPattern,
	zoom: number,
	centerX: number,
	centerY: number,
	rng: () => number,
): void {
	const columns = Math.round(pattern.width * zoom)
	const rows = Math.round(pattern.height * zoom)
	const turns = Math.floor(rng() * 4)
	const mirror = rng() < 0.5
	for (const layer of pattern.layers) {
		for (let y = 0; y < rows; y++) {
			for (let x = 0; x < columns; x++) {
				const value = patternSample(
					pattern,
					layer.cells,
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
