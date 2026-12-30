import { FFT_GRID_WGSL, POTENTIAL_WGSL } from "../gpu/convolution"
import { WGSL_FIELD, WORKGROUP } from "../gpu/pipelines"
import { MAX_FLOW_KERNELS } from "./genome"

/** Reintegration window: matter moves at most this many cells per step. */
export const REINTEGRATION_RADIUS = 5

const KERNEL_LAYERS = MAX_FLOW_KERNELS / 4

/** Bytes of the `World` struct. */
export const FLOW_WORLD_BYTES =
	16 + 3 * KERNEL_LAYERS * 16 + 2 * MAX_FLOW_KERNELS * 16

/** Bytes of the `Step` uniform of FLOW_WGSL and REINTEGRATE_WGSL. */
export const FLOW_STEP_BYTES = 48

const STEP = /* wgsl */ `
struct Step {
	theta: f32,
	dt: f32,
	maxStep: f32,
	spread: f32,
	pointer: vec2f,
	pointerVelocity: vec2f,
	pointerRadius: f32,
}
`

const INVOCATION = /* wgsl */ `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
	let size = vec2i(textureDimensions(state));
	let cell = vec2i(id.xy);
	if (cell.x >= size.x || cell.y >= size.y) { return; }
	run(cell, size);
}
`

// Affinity: U[dest] = sum_k h_k * G_k(K_k * A[source]).
// G is the Gaussian bell 2 exp(-((u - mu) / sigma)^2 / 2) - 1.
// world.source[k] and world.dest[k] are one-hot channel masks (the
// convolution reads its own copy of the sources); padding kernels have
// h = 0, so their potential, whatever it holds, adds nothing. Kernels are sorted by size and grouped four per
// layer (reach: -1 marks an empty layer, which ends the loop).
const WORLD = /* wgsl */ `
struct World {
	reach: vec4i,
	mu: array<vec4f, ${KERNEL_LAYERS}>,
	sigma: array<vec4f, ${KERNEL_LAYERS}>,
	h: array<vec4f, ${KERNEL_LAYERS}>,
	source: array<vec4f, ${MAX_FLOW_KERNELS}>,
	dest: array<vec4f, ${MAX_FLOW_KERNELS}>,
}

fn spread(g: vec4f, k: i32) -> vec4f {
	return g.x * world.dest[k] + g.y * world.dest[k + 1]
		+ g.z * world.dest[k + 2] + g.w * world.dest[k + 3];
}

fn growth(potential: vec4f, layer: i32) -> vec4f {
	let x = (potential - world.mu[layer]) / world.sigma[layer];
	return (exp(-0.5 * x * x) * 2.0 - 1.0) * world.h[layer];
}
`

/** Side of the tiled reintegration's workgroup, in cells. */
export const REINTEGRATE_TILE = 16

// The affinity's growth, from the potentials of FftConvolution
// (src/gpu/convolution.ts), which convolves by FFT.
export const GROWTH_WGSL = /* wgsl */ `
${FFT_GRID_WGSL}
${WORLD}
@group(0) @binding(0) var<uniform> grid: Grid;
@group(0) @binding(1) var<storage, read> potentials: array<vec2f>;
@group(0) @binding(2) var<storage, read> world: World;
@group(0) @binding(3) var affinity: texture_storage_2d<rgba32float, write>;
${POTENTIAL_WGSL}
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
	if (id.x >= grid.width || id.y >= grid.height) { return; }
	let n = grid.width * grid.height;
	let i = cellIndex(id.xy);
	var result = vec4f(0.0);
	for (var layer = 0; layer < ${KERNEL_LAYERS}; layer++) {
		if (world.reach[layer] < 0) { break; }
		let k = u32(layer * 4);
		let potential = vec4f(
			potentialOf(k, i, n),
			potentialOf(k + 1u, i, n),
			potentialOf(k + 2u, i, n),
			potentialOf(k + 3u, i, n),
		);
		result += spread(growth(potential, layer), layer * 4);
	}
	textureStore(affinity, id.xy, result);
}
`

// Flow: F_c = (1 - alpha_c) grad U_c - alpha_c grad A_sum,
// alpha_c = clip((A_c / theta)^2, 0, 1). Gradients are unnormalized Sobel.
// Writes the clipped displacement dt * F per channel:
// flow0 = (red.xy, green.xy), flow1 = (blue.xy, alpha.xy).
// The pointer adds its velocity around itself, which stirs without adding matter.
export const FLOW_WGSL = /* wgsl */ `
${STEP}
@group(0) @binding(0) var state: texture_2d<f32>;
@group(0) @binding(1) var affinityField: texture_2d<f32>;
@group(0) @binding(2) var<uniform> params: Step;
@group(0) @binding(3) var flow0: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var flow1: texture_storage_2d<rgba32float, write>;
${WGSL_FIELD}
fn affinityAt(cell: vec2i, size: vec2i) -> vec4f {
	return textureLoad(affinityField, wrapNear(cell, size), 0);
}
fn massAt(cell: vec2i, size: vec2i) -> f32 {
	return dot(textureLoad(state, wrapNear(cell, size), 0), vec4f(1.0));
}
fn run(c: vec2i, size: vec2i) {
	let u00 = affinityAt(c + vec2i(-1, -1), size);
	let u10 = affinityAt(c + vec2i(0, -1), size);
	let u20 = affinityAt(c + vec2i(1, -1), size);
	let u01 = affinityAt(c + vec2i(-1, 0), size);
	let u21 = affinityAt(c + vec2i(1, 0), size);
	let u02 = affinityAt(c + vec2i(-1, 1), size);
	let u12 = affinityAt(c + vec2i(0, 1), size);
	let u22 = affinityAt(c + vec2i(1, 1), size);
	let gradUx = (u20 + 2.0 * u21 + u22) - (u00 + 2.0 * u01 + u02);
	let gradUy = (u02 + 2.0 * u12 + u22) - (u00 + 2.0 * u10 + u20);

	let a00 = massAt(c + vec2i(-1, -1), size);
	let a10 = massAt(c + vec2i(0, -1), size);
	let a20 = massAt(c + vec2i(1, -1), size);
	let a01 = massAt(c + vec2i(-1, 0), size);
	let a21 = massAt(c + vec2i(1, 0), size);
	let a02 = massAt(c + vec2i(-1, 1), size);
	let a12 = massAt(c + vec2i(0, 1), size);
	let a22 = massAt(c + vec2i(1, 1), size);
	let gradA = vec2f(
		(a20 + 2.0 * a21 + a22) - (a00 + 2.0 * a01 + a02),
		(a02 + 2.0 * a12 + a22) - (a00 + 2.0 * a10 + a20),
	);

	let matter = textureLoad(state, c, 0);
	let alpha = clamp((matter / params.theta) * (matter / params.theta), vec4f(0.0), vec4f(1.0));

	var stir = vec2f(0.0);
	if (params.pointerRadius > 0.0) {
		let halfSize = vec2f(size) * 0.5;
		var delta = vec2f(c) + 0.5 - params.pointer;
		delta = delta + halfSize - floor((delta + halfSize) / vec2f(size)) * vec2f(size) - halfSize;
		let falloff = exp(-dot(delta, delta) / (params.pointerRadius * params.pointerRadius));
		stir = params.pointerVelocity * falloff;
	}

	let flowR = (1.0 - alpha.r) * vec2f(gradUx.r, gradUy.r) - alpha.r * gradA;
	let flowG = (1.0 - alpha.g) * vec2f(gradUx.g, gradUy.g) - alpha.g * gradA;
	let flowB = (1.0 - alpha.b) * vec2f(gradUx.b, gradUy.b) - alpha.b * gradA;
	let flowA = (1.0 - alpha.a) * vec2f(gradUx.a, gradUy.a) - alpha.a * gradA;
	let m = vec2f(params.maxStep);
	let stepR = clamp(params.dt * flowR + stir, -m, m);
	let stepG = clamp(params.dt * flowG + stir, -m, m);
	let stepB = clamp(params.dt * flowB + stir, -m, m);
	let stepA = clamp(params.dt * flowA + stir, -m, m);
	textureStore(flow0, c, vec4f(stepR, stepG));
	textureStore(flow1, c, vec4f(stepB, stepA));
}
${INVOCATION}
`

// Reintegration tracking: each source cell sends its matter as a square of
// half side s centered at its destination. A cell gathers, from every source
// within the window, the overlap of that square with itself over 4 s^2.
// The overlaps of one square sum to 1, so total matter is conserved.
// Two versions: a direct one and a tiled one (the tile and a halo
// of REINTEGRATION_RADIUS in workgroup memory), which needs more workgroup
// memory than WebGPU guarantees.
const REINTEGRATE_HEAD = /* wgsl */ `
${STEP}
@group(0) @binding(0) var state: texture_2d<f32>;
@group(0) @binding(1) var flow0: texture_2d<f32>;
@group(0) @binding(2) var flow1: texture_2d<f32>;
@group(0) @binding(3) var<uniform> params: Step;
@group(0) @binding(4) var next: texture_storage_2d<rgba32float, write>;
${WGSL_FIELD}
fn overlap(offset: vec2f, spread: f32) -> f32 {
	let side = clamp(0.5 + spread - abs(offset), vec2f(0.0), vec2f(min(1.0, 2.0 * spread)));
	return side.x * side.y / (4.0 * spread * spread);
}
`

/** The gather, given WGSL that sets matter, f0 and f1 for the source at (dx, dy). */
function gather(load: string): string {
	return /* wgsl */ `
fn run(cell: vec2i, size: vec2i, local: vec2i) {
	var gathered = vec4f(0.0);
	let s = params.spread;
	for (var dy = -${REINTEGRATION_RADIUS}; dy <= ${REINTEGRATION_RADIUS}; dy++) {
		for (var dx = -${REINTEGRATION_RADIUS}; dx <= ${REINTEGRATION_RADIUS}; dx++) {
			${load}
			if (dot(matter, vec4f(1.0)) <= 0.0) { continue; }
			let origin = vec2f(f32(dx), f32(dy));
			gathered += matter * vec4f(
				overlap(origin + f0.xy, s),
				overlap(origin + f0.zw, s),
				overlap(origin + f1.xy, s),
				overlap(origin + f1.zw, s),
			);
		}
	}
	textureStore(next, cell, gathered);
}
`
}

export const REINTEGRATE_WGSL = /* wgsl */ `
${REINTEGRATE_HEAD}
${gather(`let source = wrapNear(cell + vec2i(dx, dy), size);
			let matter = textureLoad(state, source, 0);
			let f0 = textureLoad(flow0, source, 0);
			let f1 = textureLoad(flow1, source, 0);`)}
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
	let size = vec2i(textureDimensions(state));
	let cell = vec2i(id.xy);
	if (cell.x >= size.x || cell.y >= size.y) { return; }
	run(cell, size, vec2i(0));
}
`

/** Side of the tiled reintegration's tile, halo included. */
const REINTEGRATE_SIDE = REINTEGRATE_TILE + 2 * REINTEGRATION_RADIUS

/** Workgroup memory the tiled reintegration needs: matter, flow0 and flow1 (vec4 each) per cell. */
export const REINTEGRATE_TILE_BYTES = REINTEGRATE_SIDE * REINTEGRATE_SIDE * 48

export const REINTEGRATE_TILED_WGSL = /* wgsl */ `
${REINTEGRATE_HEAD}
const TILE: i32 = ${REINTEGRATE_TILE};
const HALO: i32 = ${REINTEGRATION_RADIUS};
const SIDE: i32 = ${REINTEGRATE_SIDE};
var<workgroup> tileMatter: array<vec4f, ${REINTEGRATE_SIDE * REINTEGRATE_SIDE}>;
var<workgroup> tileFlow0: array<vec4f, ${REINTEGRATE_SIDE * REINTEGRATE_SIDE}>;
var<workgroup> tileFlow1: array<vec4f, ${REINTEGRATE_SIDE * REINTEGRATE_SIDE}>;
${gather(`let j = (local.y + dy) * SIDE + local.x + dx;
			let matter = tileMatter[j];
			let f0 = tileFlow0[j];
			let f1 = tileFlow1[j];`)}
@compute @workgroup_size(${REINTEGRATE_TILE}, ${REINTEGRATE_TILE})
fn main(
	@builtin(workgroup_id) group: vec3u,
	@builtin(local_invocation_id) local: vec3u,
	@builtin(local_invocation_index) index: u32,
) {
	let size = vec2i(textureDimensions(state));
	let corner = vec2i(group.xy) * TILE - HALO;
	for (var i = i32(index); i < SIDE * SIDE; i += TILE * TILE) {
		let source = wrapCell(corner + vec2i(i % SIDE, i / SIDE), size);
		tileMatter[i] = textureLoad(state, source, 0);
		tileFlow0[i] = textureLoad(flow0, source, 0);
		tileFlow1[i] = textureLoad(flow1, source, 0);
	}
	workgroupBarrier();
	let cell = vec2i(group.xy) * TILE + vec2i(local.xy);
	if (cell.x >= size.x || cell.y >= size.y) { return; }
	run(cell, size, vec2i(local.xy) + HALO);
}
`

/** Bytes of the `Stamp` uniform of STAMP_WGSL. */
export const STAMP_BYTES = 32

// Adds a soft, noisy blob of matter. Used when the visitor sows life.
export const STAMP_WGSL = /* wgsl */ `
struct Stamp {
	amount: vec4f,
	center: vec2f,
	radius: f32,
	seed: f32,
}
@group(0) @binding(0) var state: texture_2d<f32>;
@group(0) @binding(1) var<uniform> stamp: Stamp;
@group(0) @binding(2) var next: texture_storage_2d<rgba32float, write>;
fn hash(p: vec2f) -> f32 {
	var q = fract(vec3f(p.xyx) * 0.1031 + stamp.seed);
	q += dot(q, q.yzx + 33.33);
	return fract((q.x + q.y) * q.z);
}
fn run(cell: vec2i, size: vec2i) {
	let matter = textureLoad(state, cell, 0);
	let halfSize = vec2f(size) * 0.5;
	var delta = vec2f(cell) + 0.5 - stamp.center;
	delta = delta + halfSize - floor((delta + halfSize) / vec2f(size)) * vec2f(size) - halfSize;
	let d = length(delta) / stamp.radius;
	let falloff = 1.0 - smoothstep(0.6, 1.0, d);
	let noise = vec4f(
		hash(vec2f(cell) + 0.1),
		hash(vec2f(cell) + 17.3),
		hash(vec2f(cell) + 41.7),
		hash(vec2f(cell) + 63.9),
	);
	textureStore(next, cell, matter + stamp.amount * noise * falloff);
}
${INVOCATION}
`

// Copies a field into a grid of another size, stretched bilinearly.
export const STRETCH_WGSL = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var next: texture_storage_2d<rgba32float, write>;
${WGSL_FIELD}
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
	let size = textureDimensions(next);
	if (id.x >= size.x || id.y >= size.y) { return; }
	let scale = vec2f(textureDimensions(source)) / vec2f(size);
	textureStore(next, vec2i(id.xy), bilinear(source, (vec2f(id.xy) + 0.5) * scale));
}
`
