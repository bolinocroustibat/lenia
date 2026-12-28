import { MAX_FLOW_KERNELS } from "./genome"

/** Reintegration window: matter moves at most this many cells per step. */
export const REINTEGRATION_RADIUS = 5

const KERNEL_LAYERS = MAX_FLOW_KERNELS / 4

export const QUAD_VERT = `#version 300 es
in vec2 a_position;
out vec2 v_uv;
void main() {
	v_uv = a_position * 0.5 + 0.5;
	gl_Position = vec4(a_position, 0.0, 1.0);
}
`

// Neighbors wrap: the field is a torus.
const WRAP = `
ivec2 wrapCell(ivec2 cell, ivec2 size) {
	return ((cell % size) + size) % size;
}
`

// Copies a field into a new grid. The sampler decides nearest or stretched.
export const COPY_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_state;
in vec2 v_uv;
out vec4 out_color;
void main() {
	out_color = texture(u_state, v_uv);
}
`

// Affinity: U[dest] = sum_k h_k * G_k(K_k * A[source]).
// G is the Gaussian bell 2 exp(-((u - mu) / sigma)^2 / 2) - 1.
// Kernels are packed four per RGBA layer, so one fetch serves four kernels.
// u_source[k] and u_dest[k] are one-hot channel masks; padding kernels have h = 0.
// Kernels are sorted by size, and each layer loops over its own largest
// footprint (u_reach; -1 for an empty layer). Neighbors wrap through the
// REPEAT sampler: integer modulo per tap was the bottleneck.
export const AFFINITY_FRAG = `#version 300 es
precision highp float;
precision highp sampler2DArray;
uniform sampler2D u_state;
uniform sampler2DArray u_kernels;
uniform int u_radius;
uniform int u_reach[${KERNEL_LAYERS}];
uniform vec3 u_source[${MAX_FLOW_KERNELS}];
uniform vec3 u_dest[${MAX_FLOW_KERNELS}];
uniform vec4 u_mu[${KERNEL_LAYERS}];
uniform vec4 u_sigma[${KERNEL_LAYERS}];
uniform vec4 u_h[${KERNEL_LAYERS}];
out vec4 out_color;

vec4 pick(vec3 matter, int k) {
	return vec4(
		dot(matter, u_source[k]),
		dot(matter, u_source[k + 1]),
		dot(matter, u_source[k + 2]),
		dot(matter, u_source[k + 3])
	);
}

vec3 spread(vec4 growth, int k) {
	return growth.x * u_dest[k] + growth.y * u_dest[k + 1]
		+ growth.z * u_dest[k + 2] + growth.w * u_dest[k + 3];
}

vec4 growth(vec4 potential, int layer) {
	vec4 x = (potential - u_mu[layer]) / u_sigma[layer];
	return (exp(-0.5 * x * x) * 2.0 - 1.0) * u_h[layer];
}

vec4 convolve(vec2 center, vec2 texel, int layer, int radius) {
	vec4 potential = vec4(0.0);
	int reach = u_reach[layer];
	int reach2 = (reach + 1) * (reach + 1);
	int k = layer * 4;
	for (int dy = -reach; dy <= reach; dy++) {
		for (int dx = -reach; dx <= reach; dx++) {
			if (dx * dx + dy * dy > reach2) continue;
			vec3 matter = texture(u_state, center + vec2(dx, dy) * texel).rgb;
			vec4 weight = texelFetch(u_kernels, ivec3(dx + radius, dy + radius, layer), 0);
			potential += weight * pick(matter, k);
		}
	}
	return potential;
}

void main() {
	vec2 texel = 1.0 / vec2(textureSize(u_state, 0));
	vec2 center = gl_FragCoord.xy * texel;
	int radius = u_radius;
	vec3 affinity = vec3(0.0);
	for (int layer = 0; layer < ${KERNEL_LAYERS}; layer++) {
		if (u_reach[layer] < 0) break;
		affinity += spread(growth(convolve(center, texel, layer, radius), layer), layer * 4);
	}
	out_color = vec4(affinity, 1.0);
}
`

// Flow: F_c = (1 - alpha_c) grad U_c - alpha_c grad A_sum,
// alpha_c = clip((A_c / theta)^2, 0, 1). Gradients are unnormalized Sobel.
// Writes the clipped displacement dt * F per channel:
// out0 = (red.xy, green.xy), out1 = (blue.xy, 0, 0).
// The pointer adds its velocity around itself, which stirs without adding matter.
export const FLOW_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_state;
uniform sampler2D u_affinity;
uniform float u_theta;
uniform float u_dt;
uniform float u_maxStep;
uniform vec2 u_pointer;
uniform vec2 u_pointerVelocity;
uniform float u_pointerRadius;
layout(location = 0) out vec4 out_flow0;
layout(location = 1) out vec4 out_flow1;
${WRAP}
vec3 affinityAt(ivec2 cell, ivec2 size) {
	return texelFetch(u_affinity, wrapCell(cell, size), 0).rgb;
}
float massAt(ivec2 cell, ivec2 size) {
	vec3 matter = texelFetch(u_state, wrapCell(cell, size), 0).rgb;
	return matter.r + matter.g + matter.b;
}
void main() {
	ivec2 size = textureSize(u_state, 0);
	ivec2 c = ivec2(gl_FragCoord.xy);
	vec3 u00 = affinityAt(c + ivec2(-1, -1), size);
	vec3 u10 = affinityAt(c + ivec2(0, -1), size);
	vec3 u20 = affinityAt(c + ivec2(1, -1), size);
	vec3 u01 = affinityAt(c + ivec2(-1, 0), size);
	vec3 u21 = affinityAt(c + ivec2(1, 0), size);
	vec3 u02 = affinityAt(c + ivec2(-1, 1), size);
	vec3 u12 = affinityAt(c + ivec2(0, 1), size);
	vec3 u22 = affinityAt(c + ivec2(1, 1), size);
	vec3 gradUx = (u20 + 2.0 * u21 + u22) - (u00 + 2.0 * u01 + u02);
	vec3 gradUy = (u02 + 2.0 * u12 + u22) - (u00 + 2.0 * u10 + u20);

	float a00 = massAt(c + ivec2(-1, -1), size);
	float a10 = massAt(c + ivec2(0, -1), size);
	float a20 = massAt(c + ivec2(1, -1), size);
	float a01 = massAt(c + ivec2(-1, 0), size);
	float a21 = massAt(c + ivec2(1, 0), size);
	float a02 = massAt(c + ivec2(-1, 1), size);
	float a12 = massAt(c + ivec2(0, 1), size);
	float a22 = massAt(c + ivec2(1, 1), size);
	vec2 gradA = vec2(
		(a20 + 2.0 * a21 + a22) - (a00 + 2.0 * a01 + a02),
		(a02 + 2.0 * a12 + a22) - (a00 + 2.0 * a10 + a20)
	);

	vec3 matter = texelFetch(u_state, c, 0).rgb;
	vec3 alpha = clamp((matter / u_theta) * (matter / u_theta), 0.0, 1.0);

	vec2 stir = vec2(0.0);
	if (u_pointerRadius > 0.0) {
		vec2 delta = vec2(c) + 0.5 - u_pointer;
		vec2 half_ = vec2(size) * 0.5;
		delta = mod(delta + half_, vec2(size)) - half_;
		float falloff = exp(-dot(delta, delta) / (u_pointerRadius * u_pointerRadius));
		stir = u_pointerVelocity * falloff;
	}

	vec2 flowR = (1.0 - alpha.r) * vec2(gradUx.r, gradUy.r) - alpha.r * gradA;
	vec2 flowG = (1.0 - alpha.g) * vec2(gradUx.g, gradUy.g) - alpha.g * gradA;
	vec2 flowB = (1.0 - alpha.b) * vec2(gradUx.b, gradUy.b) - alpha.b * gradA;
	vec2 stepR = clamp(u_dt * flowR + stir, -u_maxStep, u_maxStep);
	vec2 stepG = clamp(u_dt * flowG + stir, -u_maxStep, u_maxStep);
	vec2 stepB = clamp(u_dt * flowB + stir, -u_maxStep, u_maxStep);
	out_flow0 = vec4(stepR, stepG);
	out_flow1 = vec4(stepB, 0.0, 0.0);
}
`

// Reintegration tracking: each source cell sends its matter as a square of
// half side s centered at its destination. A cell gathers, from every source
// within the window, the overlap of that square with itself over 4 s^2.
// The overlaps of one square sum to 1, so total matter is conserved.
export const REINTEGRATE_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_state;
uniform sampler2D u_flow0;
uniform sampler2D u_flow1;
uniform float u_spread;
out vec4 out_color;
float overlap(vec2 offset, float spread) {
	vec2 side = clamp(0.5 + spread - abs(offset), 0.0, min(1.0, 2.0 * spread));
	return side.x * side.y / (4.0 * spread * spread);
}
void main() {
	vec2 texel = 1.0 / vec2(textureSize(u_state, 0));
	vec2 center = gl_FragCoord.xy * texel;
	vec3 gathered = vec3(0.0);
	const int R = ${REINTEGRATION_RADIUS};
	for (int dy = -R; dy <= R; dy++) {
		for (int dx = -R; dx <= R; dx++) {
			vec2 source = center + vec2(dx, dy) * texel;
			vec3 matter = texture(u_state, source).rgb;
			if (matter.r + matter.g + matter.b <= 0.0) continue;
			vec4 flow0 = texture(u_flow0, source);
			vec2 flowB = texture(u_flow1, source).xy;
			vec2 from = vec2(dx, dy);
			gathered += matter * vec3(
				overlap(from + flow0.xy, u_spread),
				overlap(from + flow0.zw, u_spread),
				overlap(from + flowB, u_spread)
			);
		}
	}
	out_color = vec4(gathered, 1.0);
}
`

// Adds a soft, noisy blob of matter. Used when the visitor sows life.
export const STAMP_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_state;
uniform vec2 u_center;
uniform float u_radius;
uniform vec3 u_amount;
uniform float u_seed;
out vec4 out_color;
float hash(vec2 p) {
	vec3 q = fract(vec3(p.xyx) * 0.1031 + u_seed);
	q += dot(q, q.yzx + 33.33);
	return fract((q.x + q.y) * q.z);
}
void main() {
	ivec2 size = textureSize(u_state, 0);
	ivec2 cell = ivec2(gl_FragCoord.xy);
	vec3 matter = texelFetch(u_state, cell, 0).rgb;
	vec2 delta = vec2(cell) + 0.5 - u_center;
	vec2 half_ = vec2(size) * 0.5;
	delta = mod(delta + half_, vec2(size)) - half_;
	float d = length(delta) / u_radius;
	float falloff = 1.0 - smoothstep(0.6, 1.0, d);
	vec3 noise = vec3(
		hash(vec2(cell) + 0.1),
		hash(vec2(cell) + 17.3),
		hash(vec2(cell) + 41.7)
	);
	out_color = vec4(matter + u_amount * noise * falloff, 1.0);
}
`
