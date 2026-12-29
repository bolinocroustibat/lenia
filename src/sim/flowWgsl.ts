import { WGSL_FIELD, WORKGROUP } from "../gpu/pipelines"
import { MAX_FLOW_KERNELS } from "./genome"

/** Reintegration window: matter moves at most this many cells per step. */
export const REINTEGRATION_RADIUS = 5

const KERNEL_LAYERS = MAX_FLOW_KERNELS / 4

/** Bytes of the `World` struct of AFFINITY_WGSL. */
export const FLOW_WORLD_BYTES =
	32 + 3 * KERNEL_LAYERS * 16 + 2 * MAX_FLOW_KERNELS * 16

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
// Kernels are packed four per vec4 layer, so one read serves four kernels.
// world.source[k] and world.dest[k] are one-hot channel masks; padding
// kernels have h = 0. Kernels are sorted by size, and each layer loops over
// its own largest footprint (reach; -1 for an empty layer).
export const AFFINITY_WGSL = /* wgsl */ `
struct World {
	radius: i32,
	reach: vec4i,
	mu: array<vec4f, ${KERNEL_LAYERS}>,
	sigma: array<vec4f, ${KERNEL_LAYERS}>,
	h: array<vec4f, ${KERNEL_LAYERS}>,
	source: array<vec4f, ${MAX_FLOW_KERNELS}>,
	dest: array<vec4f, ${MAX_FLOW_KERNELS}>,
}
@group(0) @binding(0) var state: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> kernels: array<vec4f>;
@group(0) @binding(2) var<storage, read> world: World;
@group(0) @binding(3) var affinity: texture_storage_2d<rgba32float, write>;
${WGSL_FIELD}
fn pick(matter: vec3f, k: i32) -> vec4f {
	return vec4f(
		dot(matter, world.source[k].xyz),
		dot(matter, world.source[k + 1].xyz),
		dot(matter, world.source[k + 2].xyz),
		dot(matter, world.source[k + 3].xyz),
	);
}

fn spread(g: vec4f, k: i32) -> vec3f {
	return g.x * world.dest[k].xyz + g.y * world.dest[k + 1].xyz
		+ g.z * world.dest[k + 2].xyz + g.w * world.dest[k + 3].xyz;
}

fn growth(potential: vec4f, layer: i32) -> vec4f {
	let x = (potential - world.mu[layer]) / world.sigma[layer];
	return (exp(-0.5 * x * x) * 2.0 - 1.0) * world.h[layer];
}

fn convolve(cell: vec2i, size: vec2i, layer: i32) -> vec4f {
	var potential = vec4f(0.0);
	let reach = world.reach[layer];
	let reach2 = (reach + 1) * (reach + 1);
	let k = layer * 4;
	let radius = world.radius;
	let side = radius * 2 + 1;
	let base = layer * side * side + radius * side + radius;
	for (var dy = -reach; dy <= reach; dy++) {
		for (var dx = -reach; dx <= reach; dx++) {
			if (dx * dx + dy * dy > reach2) { continue; }
			let matter = textureLoad(state, wrapNear(cell + vec2i(dx, dy), size), 0).rgb;
			let weight = kernels[base + dy * side + dx];
			potential += weight * pick(matter, k);
		}
	}
	return potential;
}

fn run(cell: vec2i, size: vec2i) {
	var result = vec3f(0.0);
	for (var layer = 0; layer < ${KERNEL_LAYERS}; layer++) {
		if (world.reach[layer] < 0) { break; }
		result += spread(growth(convolve(cell, size, layer), layer), layer * 4);
	}
	textureStore(affinity, cell, vec4f(result, 1.0));
}
${INVOCATION}
`

// Flow: F_c = (1 - alpha_c) grad U_c - alpha_c grad A_sum,
// alpha_c = clip((A_c / theta)^2, 0, 1). Gradients are unnormalized Sobel.
// Writes the clipped displacement dt * F per channel:
// flow0 = (red.xy, green.xy), flow1 = (blue.xy, 0, 0).
// The pointer adds its velocity around itself, which stirs without adding matter.
export const FLOW_WGSL = /* wgsl */ `
${STEP}
@group(0) @binding(0) var state: texture_2d<f32>;
@group(0) @binding(1) var affinityField: texture_2d<f32>;
@group(0) @binding(2) var<uniform> params: Step;
@group(0) @binding(3) var flow0: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var flow1: texture_storage_2d<rgba32float, write>;
${WGSL_FIELD}
fn affinityAt(cell: vec2i, size: vec2i) -> vec3f {
	return textureLoad(affinityField, wrapNear(cell, size), 0).rgb;
}
fn massAt(cell: vec2i, size: vec2i) -> f32 {
	let matter = textureLoad(state, wrapNear(cell, size), 0).rgb;
	return matter.r + matter.g + matter.b;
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

	let matter = textureLoad(state, c, 0).rgb;
	let alpha = clamp((matter / params.theta) * (matter / params.theta), vec3f(0.0), vec3f(1.0));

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
	let m = vec2f(params.maxStep);
	let stepR = clamp(params.dt * flowR + stir, -m, m);
	let stepG = clamp(params.dt * flowG + stir, -m, m);
	let stepB = clamp(params.dt * flowB + stir, -m, m);
	textureStore(flow0, c, vec4f(stepR, stepG));
	textureStore(flow1, c, vec4f(stepB, 0.0, 0.0));
}
${INVOCATION}
`

// Reintegration tracking: each source cell sends its matter as a square of
// half side s centered at its destination. A cell gathers, from every source
// within the window, the overlap of that square with itself over 4 s^2.
// The overlaps of one square sum to 1, so total matter is conserved.
export const REINTEGRATE_WGSL = /* wgsl */ `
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
fn run(cell: vec2i, size: vec2i) {
	var gathered = vec3f(0.0);
	let s = params.spread;
	for (var dy = -${REINTEGRATION_RADIUS}; dy <= ${REINTEGRATION_RADIUS}; dy++) {
		for (var dx = -${REINTEGRATION_RADIUS}; dx <= ${REINTEGRATION_RADIUS}; dx++) {
			let source = wrapNear(cell + vec2i(dx, dy), size);
			let matter = textureLoad(state, source, 0).rgb;
			if (matter.r + matter.g + matter.b <= 0.0) { continue; }
			let f0 = textureLoad(flow0, source, 0);
			let fB = textureLoad(flow1, source, 0).xy;
			let origin = vec2f(f32(dx), f32(dy));
			gathered += matter * vec3f(
				overlap(origin + f0.xy, s),
				overlap(origin + f0.zw, s),
				overlap(origin + fB, s),
			);
		}
	}
	textureStore(next, cell, vec4f(gathered, 1.0));
}
${INVOCATION}
`

/** Bytes of the `Stamp` uniform of STAMP_WGSL. */
export const STAMP_BYTES = 32

// Adds a soft, noisy blob of matter. Used when the visitor sows life.
export const STAMP_WGSL = /* wgsl */ `
struct Stamp {
	amount: vec3f,
	radius: f32,
	center: vec2f,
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
	let matter = textureLoad(state, cell, 0).rgb;
	let halfSize = vec2f(size) * 0.5;
	var delta = vec2f(cell) + 0.5 - stamp.center;
	delta = delta + halfSize - floor((delta + halfSize) / vec2f(size)) * vec2f(size) - halfSize;
	let d = length(delta) / stamp.radius;
	let falloff = 1.0 - smoothstep(0.6, 1.0, d);
	let noise = vec3f(
		hash(vec2f(cell) + 0.1),
		hash(vec2f(cell) + 17.3),
		hash(vec2f(cell) + 41.7),
	);
	textureStore(next, cell, vec4f(matter + stamp.amount * noise * falloff, 1.0));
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
