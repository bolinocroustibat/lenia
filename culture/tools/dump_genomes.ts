/**
 * Writes culture/tests/fixtures/genomes.json: every curated code (Flow,
 * classic and Menagerie's cast) as the piece reads it, for culture's parity
 * tests. `bun culture/tools/dump_genomes.ts`, from the repository's root;
 * run it again when a code, a kernel or worlds.json changes.
 *
 * Per code: the numbers the piece decodes, the code it encodes back, its
 * print, and per kernel its footprint, the center row of its weights and
 * the sum of their squares (the whole kernel would weigh megabytes).
 */
import { writeFileSync } from "node:fs"
import { decodeClassic, encodeClassic } from "../../src/sim/classicCode"
import {
	buildClassicKernel,
	kernelFootprint as classicFootprint,
	kernelRadius,
	kernelWeights,
} from "../../src/sim/classicRule"
import { buildFlowKernel, kernelFootprint } from "../../src/sim/genome"
import {
	decodeGenome,
	encodeGenome,
	genomePrint,
} from "../../src/sim/genomeCode"
import worlds from "../../src/worlds.json"

const OUT = new URL("../tests/fixtures/genomes.json", import.meta.url)

/** The middle row of a (2f + 1)² kernel, and the sum of its squares. */
function profile(weights: Float32Array, footprint: number) {
	const side = 2 * footprint + 1
	// Nine digits hold a float32 exactly.
	const row = Array.from(
		weights.subarray(footprint * side, (footprint + 1) * side),
		(weight) => Number(weight.toPrecision(9)),
	)
	let squares = 0
	for (const weight of weights) squares += weight * weight
	return { footprint, row, squares }
}

function flow(id: string, code: string) {
	const world = decodeGenome(code)
	return {
		id,
		engine: "flow",
		code,
		print: genomePrint(code),
		encoded: encodeGenome(world),
		channels: world.channels,
		theta: world.theta,
		kernels: world.kernels.map((kernel) => ({
			...kernel,
			...profile(buildFlowKernel(kernel), kernelFootprint(kernel)),
		})),
	}
}

function classic(id: string, code: string) {
	const genome = decodeClassic(code)
	const rule = genome.rule
	const pattern = genome.pattern
	return {
		id,
		engine: "classic",
		code,
		print: genomePrint(code),
		encoded: encodeClassic(genome),
		dt: rule.dt,
		radius: rule.radius,
		weights: kernelWeights(rule),
		kernels: rule.kernels.map((kernel) => {
			const radius = kernelRadius(rule, kernel)
			return {
				...kernel,
				cells: radius,
				...profile(
					buildClassicKernel(radius, kernel.peaks),
					classicFootprint(radius),
				),
			}
		}),
		pattern: pattern && {
			width: pattern.width,
			height: pattern.height,
			layers: pattern.layers.map((layer) => ({
				channel: layer.channel,
				// Cells on 8 bits, as the code holds them.
				cells: Buffer.from(
					Uint8Array.from(layer.cells, (cell) => Math.round(cell * 255)),
				).toString("base64"),
			})),
		},
	}
}

const entries = worlds.worlds.flatMap((world) => {
	const read = world.engine === "classic" ? classic : flow
	const cast = "cast" in world ? (world.cast ?? []) : []
	return [
		read(world.id, world.genome),
		...cast.map((member, index) =>
			read(`${world.id}/${index + 1}`, member.genome),
		),
	]
})
writeFileSync(OUT, `${JSON.stringify(entries)}\n`)
console.log(`${entries.length} codes written to ${OUT.pathname}`)
