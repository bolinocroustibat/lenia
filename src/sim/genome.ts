/**
 * A Flow Lenia rule is fully described by one integer, its rule number.
 * The number drives a small PRNG that draws every kernel, following the
 * parameter ranges of Plantec et al., "Flow Lenia" (2022). The matter a
 * world starts from comes from another number, its seed (see seed.ts).
 */

/** Field channels (red, green, blue): three kinds of matter. */
export const CHANNELS = 3

/** Kernels the affinity shader reads, packed four per RGBA layer. */
export const MAX_FLOW_KERNELS = 16

/** Nominal radius, in cells, of a kernel with r = 1. */
export const KERNEL_SCALE = 13

/** Kernels are cut where the soft edge has faded, at D = 1.25. */
const KERNEL_CUTOFF = 1.25

export interface KernelRing {
	/** Ring position, as a fraction of the kernel radius. */
	a: number
	/** Ring height. */
	b: number
	/** Ring width. */
	w: number
}

export interface FlowKernel {
	/** Kernel radius in cells (D = 1 there). */
	radius: number
	rings: readonly KernelRing[]
	/** Growth center. */
	mu: number
	/** Growth width. */
	sigma: number
	/** Weight of this kernel in the affinity. */
	h: number
	/** Channel the kernel reads. */
	source: number
	/** Channel whose affinity it feeds. */
	dest: number
}

export interface FlowWorld {
	/** Rule number the kernels were drawn from. */
	rule: number
	kernels: readonly FlowKernel[]
	/** Density above which matter mostly spreads instead of climbing affinity. */
	theta: number
}

/** mulberry32: small, fast, good enough for art. Returns values in [0, 1). */
export function createRng(seed: number): () => number {
	let state = seed >>> 0
	return () => {
		state = (state + 0x6d2b79f5) >>> 0
		let t = state
		t = Math.imul(t ^ (t >>> 15), t | 1)
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296
	}
}

/** A fresh rule number or seed that fits in a URL. */
export function randomSeed(): number {
	return Math.floor(Math.random() * 1_000_000_000)
}

function uniform(rng: () => number, min: number, max: number): number {
	return min + (max - min) * rng()
}

/**
 * Three self kernels per channel, then one kernel for each ordered pair of
 * different channels: 9 + 6 = 15 kernels.
 */
export function generateWorld(rule: number): FlowWorld {
	const rng = createRng(rule)
	const links: [number, number][] = []
	for (let channel = 0; channel < CHANNELS; channel++) {
		for (let copy = 0; copy < 3; copy++) links.push([channel, channel])
	}
	for (let source = 0; source < CHANNELS; source++) {
		for (let dest = 0; dest < CHANNELS; dest++) {
			if (source !== dest) links.push([source, dest])
		}
	}
	const kernels = links.map(([source, dest]): FlowKernel => {
		const r = uniform(rng, 0.2, 1)
		const rings: KernelRing[] = []
		for (let ring = 0; ring < 3; ring++) {
			rings.push({
				a: uniform(rng, 0, 1),
				b: uniform(rng, 0.001, 1),
				w: uniform(rng, 0.01, 0.5),
			})
		}
		return {
			radius: Math.max(3, r * KERNEL_SCALE),
			rings,
			mu: uniform(rng, 0.05, 0.5),
			sigma: uniform(rng, 0.001, 0.18),
			h: uniform(rng, 0.01, 1),
			source,
			dest,
		}
	})
	// Largest first, so each RGBA layer holds kernels of similar size and the
	// shader can loop over a tight footprint per layer. Order does not change
	// the rule: affinity is a sum.
	kernels.sort((a, b) => b.radius - a.radius)
	return { rule, kernels, theta: 1 }
}

/** Cells from the center to the last nonzero weight. */
export function kernelFootprint(kernel: FlowKernel): number {
	return Math.ceil(kernel.radius * KERNEL_CUTOFF)
}

/**
 * K(D) = sigmoid(-10 (D - 1)) * sum_i b_i exp(-(D - a_i)^2 / w_i), with D the
 * distance over the radius, cut at D = 1.25 and normalized to sum 1.
 * Index (y + f) * (2f + 1) + (x + f) holds the weight for offset (x, y).
 */
export function buildFlowKernel(kernel: FlowKernel): Float32Array {
	const footprint = kernelFootprint(kernel)
	const size = footprint * 2 + 1
	const weights = new Float32Array(size * size)
	let sum = 0
	for (let y = -footprint; y <= footprint; y++) {
		for (let x = -footprint; x <= footprint; x++) {
			const distance = Math.hypot(x, y) / kernel.radius
			if (distance > KERNEL_CUTOFF) continue
			let shell = 0
			for (const ring of kernel.rings) {
				shell += ring.b * Math.exp(-((distance - ring.a) ** 2) / ring.w)
			}
			const edge = 1 / (1 + Math.exp(10 * (distance - 1)))
			const weight = edge * shell
			weights[(y + footprint) * size + (x + footprint)] = weight
			sum += weight
		}
	}
	if (sum <= 0) throw new Error("Flow kernel has no weight")
	for (let index = 0; index < weights.length; index++) weights[index] /= sum
	return weights
}

export interface KernelAtlas {
	/** Half size of every layer, in cells. */
	radius: number
	/** Largest footprint in each layer; -1 when the layer is empty. */
	reach: Int32Array
	/** RGBA layers, always MAX_FLOW_KERNELS / 4: kernel 4g + i is component i of layer g. */
	layers: number
	data: Float32Array
}

/** Pack every kernel, centered, into RGBA layers of one shared square. */
export function packFlowKernels(kernels: readonly FlowKernel[]): KernelAtlas {
	if (kernels.length === 0) throw new Error("World has no kernel")
	if (kernels.length > MAX_FLOW_KERNELS) {
		throw new Error(
			`World has ${kernels.length} kernels, limit is ${MAX_FLOW_KERNELS}`,
		)
	}
	const radius = kernels.reduce(
		(max, kernel) => Math.max(max, kernelFootprint(kernel)),
		1,
	)
	const size = radius * 2 + 1
	const layers = MAX_FLOW_KERNELS / 4
	const data = new Float32Array(size * size * 4 * layers)
	const reach = new Int32Array(layers).fill(-1)
	kernels.forEach((kernel, index) => {
		const weights = buildFlowKernel(kernel)
		const footprint = kernelFootprint(kernel)
		const kernelSize = footprint * 2 + 1
		const offset = radius - footprint
		const layer = Math.floor(index / 4)
		const component = index % 4
		reach[layer] = Math.max(reach[layer] ?? -1, footprint)
		for (let y = 0; y < kernelSize; y++) {
			for (let x = 0; x < kernelSize; x++) {
				const texel = layer * size * size + (y + offset) * size + (x + offset)
				data[texel * 4 + component] = weights[y * kernelSize + x] ?? 0
			}
		}
	})
	return { radius, reach, layers, data }
}
