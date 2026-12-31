import { type FlowKernel, type FlowWorld, MAX_FLOW_KERNELS } from "./genome"

/**
 * A Flow genome as text, for URLs and worlds.json: every number on 16 bits,
 * then base64url. The code and the genome map one to one: decoding gives
 * numbers already on the grid, which encode back to the same code. culture/
 * reads and writes the same format; change both together.
 *
 * Bytes: version, kinds of matter, kernels, theta (u16), then per kernel
 * source × 4 + dest (u8) and radius, a b w × 3 rings, mu, sigma, h (u16,
 * little-endian). Value = min + q × (max − min) / 65536.
 */
const VERSION = 1

/** Each number's range. */
const RANGES = {
	theta: [0, 2],
	radius: [2, 26],
	a: [0, 1],
	b: [0, 1],
	w: [0.01, 0.51],
	mu: [0, 1],
	sigma: [0.0001, 0.3001],
	h: [0, 1],
} as const satisfies Record<string, Range>

type Field = keyof typeof RANGES

/** A number's range in a code: [min, max). */
export type Range = readonly [number, number]

/** `value` on 16 bits over `range`, clamped to it. */
export function quantize([min, max]: Range, value: number): number {
	const q = Math.round(((value - min) / (max - min)) * 65536)
	return Math.min(65535, Math.max(0, q))
}

/** The value a 16-bit `q` stands for over `range`. */
export function dequantize([min, max]: Range, q: number): number {
	return min + (q * (max - min)) / 65536
}

/** Bytes as base64url, unpadded. */
export function toBase64Url(bytes: Uint8Array): string {
	let text = ""
	for (const byte of bytes) text += String.fromCharCode(byte)
	return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "")
}

/** The bytes of a base64url text; throws when it is not one. */
export function fromBase64Url(code: string): Uint8Array<ArrayBuffer> {
	const text = atob(code.replace(/-/g, "+").replace(/_/g, "/"))
	return Uint8Array.from(text, (char) => char.charCodeAt(0))
}

/**
 * The model a code is written for, from its first byte: Flow versions stay
 * below 64, classic ones start there (classicCode.ts).
 */
export function codeEngine(code: string): "flow" | "classic" {
	return (fromBase64Url(code.slice(0, 4))[0] ?? 0) >= 64 ? "classic" : "flow"
}

const HEADER = 5
const KERNEL_BYTES = 1 + 13 * 2

/** The genome's code. Numbers off the grid are rounded onto it. */
export function encodeGenome(world: FlowWorld): string {
	const bytes = new Uint8Array(HEADER + world.kernels.length * KERNEL_BYTES)
	const view = new DataView(bytes.buffer)
	bytes[0] = VERSION
	bytes[1] = world.channels
	bytes[2] = world.kernels.length
	view.setUint16(3, quantize(RANGES.theta, world.theta), true)
	let at = HEADER
	const put = (field: Field, value: number) => {
		view.setUint16(at, quantize(RANGES[field], value), true)
		at += 2
	}
	for (const kernel of world.kernels) {
		bytes[at++] = kernel.source * 4 + kernel.dest
		put("radius", kernel.radius)
		for (const ring of kernel.rings) {
			put("a", ring.a)
			put("b", ring.b)
			put("w", ring.w)
		}
		put("mu", kernel.mu)
		put("sigma", kernel.sigma)
		put("h", kernel.h)
	}
	return toBase64Url(bytes)
}

/** The genome a code names; throws when it is not one. */
export function decodeGenome(code: string): FlowWorld {
	const bytes = fromBase64Url(code)
	const view = new DataView(bytes.buffer)
	const channels = bytes[1] ?? 0
	const count = bytes[2] ?? 0
	if (
		bytes[0] !== VERSION ||
		channels < 2 ||
		channels > 4 ||
		count < 1 ||
		count > MAX_FLOW_KERNELS ||
		bytes.length !== HEADER + count * KERNEL_BYTES
	) {
		throw new Error("Not a genome code")
	}
	let at = HEADER
	const take = (field: Field) => {
		const value = dequantize(RANGES[field], view.getUint16(at, true))
		at += 2
		return value
	}
	const kernels: FlowKernel[] = []
	for (let k = 0; k < count; k++) {
		const link = bytes[at++] ?? 0
		const source = link >> 2
		const dest = link & 3
		if (source >= channels || dest >= channels) {
			throw new Error("Not a genome code")
		}
		const radius = take("radius")
		const rings = [0, 1, 2].map(() => ({
			a: take("a"),
			b: take("b"),
			w: take("w"),
		}))
		kernels.push({
			radius,
			rings,
			mu: take("mu"),
			sigma: take("sigma"),
			h: take("h"),
			source,
			dest,
		})
	}
	return {
		kernels,
		channels,
		theta: dequantize(RANGES.theta, view.getUint16(3, true)),
	}
}

/** Six characters to tell genomes apart on the cartel (FNV-1a of the code). */
export function genomePrint(code: string): string {
	let hash = 0x811c9dc5
	for (let i = 0; i < code.length; i++) {
		hash = Math.imul(hash ^ code.charCodeAt(i), 0x01000193)
	}
	return (hash >>> 0).toString(16).padStart(8, "0").slice(0, 6)
}
