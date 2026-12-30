import { FFT_GRID_WGSL, POTENTIAL_WGSL } from "../gpu/convolution"
import { WGSL_FIELD, WORKGROUP } from "../gpu/pipelines"
import { MAX_CLASSIC_KERNELS } from "./classicCreatures"

/** Bytes of the `Rule` struct of CLASSIC_WGSL. */
export const CLASSIC_RULE_BYTES =
	16 + 3 * MAX_CLASSIC_KERNELS * 4 + MAX_CLASSIC_KERNELS * 16

/** Bytes of the `Stir` uniform of ADVECT_WGSL. */
export const ADVECT_BYTES = 32

/** Bytes of the `Stamp` uniform of CLASSIC_STAMP_WGSL. */
export const CLASSIC_STAMP_BYTES = 32

const INVOCATION = /* wgsl */ `
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
	let size = vec2i(textureDimensions(state));
	let cell = vec2i(id.xy);
	if (cell.x >= size.x || cell.y >= size.y) { return; }
	run(cell, size);
}
`

// Classic Lenia (Bert Chan): A_dest <- clip(A_dest + dt * sum_k w_k G_k(K_k * A_source), 0, 1).
// Each kernel k reads one channel (its source, in FftConvolution) and adds
// its growth into one channel (rule.dest, a one-hot mask). The potentials
// K_k * A come from FftConvolution (src/gpu/convolution.ts). G is the
// polynomial bell 2 max(0, 1 - (u - mu)^2 / (9 sigma^2))^4 - 1.
export const CLASSIC_WGSL = /* wgsl */ `
${FFT_GRID_WGSL}
struct Rule {
	count: u32,
	dt: f32,
	mu: array<f32, ${MAX_CLASSIC_KERNELS}>,
	sigma: array<f32, ${MAX_CLASSIC_KERNELS}>,
	weight: array<f32, ${MAX_CLASSIC_KERNELS}>,
	dest: array<vec4f, ${MAX_CLASSIC_KERNELS}>,
}
@group(0) @binding(0) var<uniform> grid: Grid;
@group(0) @binding(1) var<storage, read> potentials: array<vec2f>;
@group(0) @binding(2) var<storage, read> rule: Rule;
@group(0) @binding(3) var state: texture_2d<f32>;
@group(0) @binding(4) var next: texture_storage_2d<rgba32float, write>;
${POTENTIAL_WGSL}
fn growth(potential: f32, mu: f32, sigma: f32) -> f32 {
	let x = (potential - mu) / sigma;
	var bell = max(0.0, 1.0 - x * x / 9.0);
	bell *= bell;
	return bell * bell * 2.0 - 1.0;
}

@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
	if (id.x >= grid.width || id.y >= grid.height) { return; }
	let n = grid.width * grid.height;
	let i = cellIndex(id.xy);
	var delta = vec3f(0.0);
	for (var k = 0u; k < rule.count; k++) {
		let g = growth(potentialOf(k, i, n), rule.mu[k], rule.sigma[k]);
		delta += rule.dest[k].xyz * rule.weight[k] * g;
	}
	let current = textureLoad(state, id.xy, 0).rgb;
	textureStore(next, id.xy, vec4f(clamp(current + rule.dt * delta, vec3f(0.0), vec3f(1.0)), 0.0));
}
`

// The pointer drags matter along: each cell takes what was a little behind
// it, up to the pointer's velocity at its center, fading with distance.
export const ADVECT_WGSL = /* wgsl */ `
struct Stir {
	pointer: vec2f,
	velocity: vec2f,
	radius: f32,
}
@group(0) @binding(0) var state: texture_2d<f32>;
@group(0) @binding(1) var<uniform> stir: Stir;
@group(0) @binding(2) var next: texture_storage_2d<rgba32float, write>;
${WGSL_FIELD}
fn run(cell: vec2i, size: vec2i) {
	let sizeF = vec2f(size);
	let position = vec2f(cell) + 0.5;
	var delta = position - stir.pointer;
	delta = delta + sizeF * 0.5 - floor((delta + sizeF * 0.5) / sizeF) * sizeF - sizeF * 0.5;
	let falloff = exp(-dot(delta, delta) / (stir.radius * stir.radius));
	textureStore(next, cell, bilinear(state, position - stir.velocity * falloff));
}
${INVOCATION}
`

// Adds a soft, noisy blob of matter to the channels in stamp.channel, capped at 1.
export const CLASSIC_STAMP_WGSL = /* wgsl */ `
struct Stamp {
	channel: vec3f,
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
	let added = hash(vec2f(cell)) * falloff;
	textureStore(next, cell, vec4f(min(matter + stamp.channel * added, vec3f(1.0)), 0.0));
}
${INVOCATION}
`
