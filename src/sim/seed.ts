import { FIELD_CHANNELS, fieldLength } from "../gpu/field"
import { CHANNELS, KERNEL_SCALE } from "./genome"

/** Cells of field per initial patch of matter. */
const CELLS_PER_PATCH = 4500

/**
 * Scatter soft, noisy patches of matter. Each patch favors one channel, so
 * the world starts with several colors that then meet. Patches are about
 * `reach` cells in radius.
 */
export function seedWorld(
	width: number,
	height: number,
	rng: () => number,
	channels = CHANNELS,
	reach = KERNEL_SCALE,
): Float32Array<ArrayBuffer> {
	const field = new Float32Array(fieldLength(width, height))
	const count = Math.max(
		3,
		Math.min(48, Math.round((width * height) / CELLS_PER_PATCH)),
	)
	for (let patch = 0; patch < count; patch++) {
		const centerX = rng() * width
		const centerY = rng() * height
		const radius = reach * (0.8 + 0.7 * rng())
		const main = Math.floor(rng() * channels)
		const amounts = new Array<number>(channels).fill(0)
		for (let channel = 0; channel < channels; channel++) {
			amounts[channel] = channel === main ? 1 : rng() < 0.35 ? 0.5 * rng() : 0
		}
		addPatch(field, width, height, centerX, centerY, radius, amounts, rng)
	}
	return field
}

function addPatch(
	field: Float32Array,
	width: number,
	height: number,
	centerX: number,
	centerY: number,
	radius: number,
	amounts: readonly number[],
	rng: () => number,
): void {
	const reach = Math.ceil(radius)
	for (let dy = -reach; dy <= reach; dy++) {
		for (let dx = -reach; dx <= reach; dx++) {
			const distance = Math.hypot(dx, dy) / radius
			if (distance >= 1) continue
			const mask = 1 - smoothstep(0.55, 1, distance)
			const x = (((Math.floor(centerX) + dx) % width) + width) % width
			const y = (((Math.floor(centerY) + dy) % height) + height) % height
			const index = (y * width + x) * FIELD_CHANNELS
			for (let channel = 0; channel < amounts.length; channel++) {
				const amount = amounts[channel] ?? 0
				if (amount > 0) field[index + channel] += amount * mask * rng()
			}
		}
	}
}

function smoothstep(edge0: number, edge1: number, x: number): number {
	const t = Math.min(1, Math.max(0, (x - edge0) / (edge1 - edge0)))
	return t * t * (3 - 2 * t)
}
