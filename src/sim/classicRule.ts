/**
 * Classic Lenia (Bert Chan): its rules and their kernels. The curated
 * creatures' rules and patterns, written as genome codes (classicCode.ts) in
 * src/worlds.json, come from https://github.com/Chakazul/Lenia, under this
 * license:
 *
 * MIT License
 *
 * Copyright (c) 2018 Bert Chan
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/**
 * One kernel of a rule: it reads one channel, and adds growth into one
 * channel. Channels are the field's: 0, 1, 2 (dark, bright, pale green).
 */
export interface ClassicKernel {
	source: number
	dest: number
	/** Growth center. */
	mu: number
	/** Growth width. */
	sigma: number
	/** Raw weight; weights into one channel are scaled to sum 1. */
	weight: number
	/** Radius as a fraction of the rule's radius. */
	size: number
	/** Heights of the kernel's concentric polynomial rings, inside to out. */
	peaks: readonly number[]
}

export interface ClassicRule {
	dt: number
	/** Base kernel radius in cells: the creature's native size. */
	radius: number
	kernels: readonly ClassicKernel[]
}

/**
 * A creature's starting matter: one layer of cells per channel it fills,
 * row by row, each in 0..1 (on 8 bits in a code).
 */
export interface ClassicPattern {
	width: number
	height: number
	layers: readonly { channel: number; cells: Float32Array }[]
}

/**
 * A classic rule as a genome code names it, with the pattern its creature
 * starts from when the code holds one; without it, the world is sown with
 * noise.
 */
export interface ClassicGenome {
	rule: ClassicRule
	pattern?: ClassicPattern
}

/** Kernels a rule may have: the shader's uniform arrays. */
export const MAX_CLASSIC_KERNELS = 16

/**
 * A kernel's radius in cells. Not rounded, as in Bert Chan's Lenia:
 * rounding 0.62 × 12 to 7 cells changes the creature.
 */
export function kernelRadius(rule: ClassicRule, kernel: ClassicKernel): number {
	return Math.max(1, kernel.size * rule.radius)
}

/** Cells from a kernel's center to its last nonzero weight. */
export function kernelFootprint(radius: number): number {
	return Math.ceil(radius)
}

/** Each kernel's weight, scaled so the weights into one channel sum 1. */
export function kernelWeights(rule: ClassicRule): number[] {
	const totals = [0, 0, 0]
	for (const kernel of rule.kernels) {
		totals[kernel.dest] = (totals[kernel.dest] ?? 0) + kernel.weight
	}
	return rule.kernels.map((kernel) => {
		const total = totals[kernel.dest] ?? 0
		return total > 0 ? kernel.weight / total : 0
	})
}

/**
 * Weights of one kernel of radius `radius` (in cells, not rounded) on a
 * square of side 2 footprint + 1, normalized to sum 1.
 */
export function buildClassicKernel(
	radius: number,
	peaks: readonly number[],
): Float32Array {
	const footprint = kernelFootprint(radius)
	const size = footprint * 2 + 1
	const weights = new Float32Array(size * size)
	let sum = 0
	for (let y = -footprint; y <= footprint; y++) {
		for (let x = -footprint; x <= footprint; x++) {
			const distance = Math.hypot(x, y) / radius
			if (distance > 1) continue
			// Ring i covers [i/B, (i+1)/B) with the bump (4 f (1 - f))^4.
			const scaled = peaks.length * distance
			const ring = Math.min(Math.floor(scaled), peaks.length - 1)
			const f = Math.min(scaled - ring, 1)
			const weight = (peaks[ring] ?? 0) * (4 * f * (1 - f)) ** 4
			weights[(y + footprint) * size + (x + footprint)] = weight
			sum += weight
		}
	}
	if (sum <= 0) throw new Error("Classic kernel has no weight")
	for (let index = 0; index < weights.length; index++) weights[index] /= sum
	return weights
}
