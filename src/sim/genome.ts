import type { KernelImage } from "../gpu/convolution"
/**
 * A Flow Lenia rule is fully described by one integer, its rule number.
 * The number drives a small PRNG that draws every kernel, following the
 * parameter ranges of Plantec et al., "Flow Lenia" (2022). The matter a
 * world starts from comes from another number, its seed (see seed.ts).
 */

/** Kinds of matter of the curated worlds: red, green, blue. */
export const CHANNELS = 3

/** Most kinds of matter a Flow world holds: the field's four components. */
export const MAX_CHANNELS = 4

/** Kernels the affinity shader reads, packed four per RGBA layer. */
export const MAX_FLOW_KERNELS = 24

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
	/** Kinds of matter: 3 in the curated worlds, else 2 or 4. */
	channels: number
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
 * different channels: 9 + 6 = 15 kernels with three kinds of matter, 8 with
 * two, 24 with four. One rule number draws other kernels for each count.
 */
export function generateWorld(rule: number, channels = CHANNELS): FlowWorld {
	if (!Number.isInteger(channels) || channels < 2 || channels > MAX_CHANNELS) {
		throw new Error(`${channels} kinds of matter, from 2 to ${MAX_CHANNELS}`)
	}
	const rng = createRng(rule)
	const links: [number, number][] = []
	for (let channel = 0; channel < channels; channel++) {
		for (let copy = 0; copy < 3; copy++) links.push([channel, channel])
	}
	for (let source = 0; source < channels; source++) {
		for (let dest = 0; dest < channels; dest++) {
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
	// Largest first: the direct convolution looped over each layer's largest
	// footprint. With the FFT the cost no longer depends on it; the order is
	// kept for the rule sheet's rows. It does not change the rule: affinity
	// is a sum.
	kernels.sort((a, b) => b.radius - a.radius)
	return { rule, kernels, channels, theta: 1 }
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

/** Each kernel's weights and the channel it reads, for FftConvolution. */
export function flowKernelImages(
	kernels: readonly FlowKernel[],
): KernelImage[] {
	if (kernels.length === 0) throw new Error("World has no kernel")
	if (kernels.length > MAX_FLOW_KERNELS) {
		throw new Error(
			`World has ${kernels.length} kernels, limit is ${MAX_FLOW_KERNELS}`,
		)
	}
	return kernels.map((kernel) => ({
		footprint: kernelFootprint(kernel),
		weights: buildFlowKernel(kernel),
		source: kernel.source,
	}))
}

/**
 * Kernels go four to a layer (kernel 4g + i is component i of layer g),
 * always MAX_FLOW_KERNELS / 4 layers: the largest footprint in each, or -1
 * when a layer is empty. The growth pass reads only that -1, which ends its
 * loop over the layers.
 */
export function layerReach(kernels: readonly FlowKernel[]): Int32Array {
	const reach = new Int32Array(MAX_FLOW_KERNELS / 4).fill(-1)
	kernels.forEach((kernel, index) => {
		const layer = Math.floor(index / 4)
		reach[layer] = Math.max(reach[layer] ?? -1, kernelFootprint(kernel))
	})
	return reach
}
