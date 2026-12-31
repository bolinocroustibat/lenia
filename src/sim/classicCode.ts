import {
	type ClassicGenome,
	type ClassicKernel,
	type ClassicPattern,
	MAX_CLASSIC_KERNELS,
} from "./classicRule"
import {
	dequantize,
	fromBase64Url,
	quantize,
	type Range,
	toBase64Url,
} from "./genomeCode"

/**
 * A classic Lenia genome as text, like a Flow one (genomeCode.ts): every
 * number on 16 bits, then base64url, so code and genome map one to one. Its
 * version is 64 or more, which tells it from a Flow code.
 *
 * Bytes: version, kernels, flags (bit 0: a pattern follows), dt and radius
 * (u16); per kernel source × 4 + dest (u8), ring count (u8, 1 to 4), then
 * size, mu, sigma, weight and each ring's peak (u16, little-endian).
 *
 * The pattern, when there is one: width, height and layer count (u8), each
 * layer's channel (u8), then the layers' cells row by row, 8 bits each
 * (value × 255), where a 0 is followed by how many zeros it stands for
 * (1 to 255). Patterns are mostly empty space: that run of zeros keeps the
 * code near what deflate makes of it, and decoding stays synchronous.
 */
export const CLASSIC_VERSION = 64

const RANGES = {
	dt: [0, 1],
	radius: [0, 64],
	size: [0, 2],
	mu: [0, 1],
	sigma: [0, 0.5],
	weight: [0, 8],
	peak: [0, 1],
} as const satisfies Record<string, Range>

type Field = keyof typeof RANGES

const HEADER = 7
const MAX_RINGS = 4
const HAS_PATTERN = 1

/** The genome's code. Numbers off the grid are rounded onto it. */
export function encodeClassic(genome: ClassicGenome): string {
	const { rule, pattern } = genome
	const bytes: number[] = [
		CLASSIC_VERSION,
		rule.kernels.length,
		pattern ? HAS_PATTERN : 0,
	]
	const put = (field: Field, value: number) => {
		const q = quantize(RANGES[field], value)
		bytes.push(q & 0xff, q >> 8)
	}
	put("dt", rule.dt)
	put("radius", rule.radius)
	for (const kernel of rule.kernels) {
		bytes.push(kernel.source * 4 + kernel.dest, kernel.peaks.length)
		put("size", kernel.size)
		put("mu", kernel.mu)
		put("sigma", kernel.sigma)
		put("weight", kernel.weight)
		for (const peak of kernel.peaks) put("peak", peak)
	}
	if (pattern) {
		bytes.push(pattern.width, pattern.height, pattern.layers.length)
		for (const layer of pattern.layers) bytes.push(layer.channel)
		let zeros = 0
		const flush = () => {
			if (zeros > 0) bytes.push(0, zeros)
			zeros = 0
		}
		for (const layer of pattern.layers) {
			for (const cell of layer.cells) {
				const value = Math.min(255, Math.max(0, Math.round(cell * 255)))
				if (value > 0) {
					flush()
					bytes.push(value)
				} else if (++zeros === 255) flush()
			}
		}
		flush()
	}
	return toBase64Url(Uint8Array.from(bytes))
}

/** The genome a classic code names; throws when it is not one. */
export function decodeClassic(code: string): ClassicGenome {
	const bytes = fromBase64Url(code)
	const view = new DataView(bytes.buffer)
	const count = bytes[1] ?? 0
	const flags = bytes[2] ?? 0
	const fail = () => new Error("Not a classic genome code")
	if (
		bytes[0] !== CLASSIC_VERSION ||
		count < 1 ||
		count > MAX_CLASSIC_KERNELS ||
		(flags & ~HAS_PATTERN) !== 0 ||
		bytes.length < HEADER
	) {
		throw fail()
	}
	let at = 3
	const byte = () => {
		if (at >= bytes.length) throw fail()
		return bytes[at++] ?? 0
	}
	const take = (field: Field) => {
		if (at + 2 > bytes.length) throw fail()
		const value = dequantize(RANGES[field], view.getUint16(at, true))
		at += 2
		return value
	}
	const dt = take("dt")
	const radius = take("radius")
	const kernels: ClassicKernel[] = []
	for (let k = 0; k < count; k++) {
		const link = byte()
		const rings = byte()
		const source = link >> 2
		const dest = link & 3
		if (source > 2 || dest > 2 || rings < 1 || rings > MAX_RINGS) throw fail()
		const size = take("size")
		const mu = take("mu")
		const sigma = take("sigma")
		const weight = take("weight")
		const peaks = Array.from({ length: rings }, () => take("peak"))
		kernels.push({ source, dest, mu, sigma, weight, size, peaks })
	}
	const rule = { dt, radius, kernels }
	if (!(flags & HAS_PATTERN)) {
		if (at !== bytes.length) throw fail()
		return { rule }
	}
	const width = byte()
	const height = byte()
	const layerCount = byte()
	if (width < 1 || height < 1 || layerCount < 1 || layerCount > 3) throw fail()
	const channels = Array.from({ length: layerCount }, () => {
		const channel = byte()
		if (channel > 2) throw fail()
		return channel
	})
	const cells = new Float32Array(width * height * layerCount)
	let index = 0
	while (at < bytes.length) {
		const value = byte()
		if (value > 0) {
			if (index >= cells.length) throw fail()
			cells[index++] = value / 255
			continue
		}
		const zeros = byte()
		if (zeros < 1 || index + zeros > cells.length) throw fail()
		index += zeros
	}
	if (index !== cells.length) throw fail()
	const area = width * height
	const pattern: ClassicPattern = {
		width,
		height,
		layers: channels.map((channel, layer) => ({
			channel,
			cells: cells.subarray(layer * area, (layer + 1) * area),
		})),
	}
	return { rule, pattern }
}
