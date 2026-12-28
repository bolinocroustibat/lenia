import { MAX_CLASSIC_KERNELS } from "./classicCreatures"

// Classic Lenia (Bert Chan): A_dest <- clip(A_dest + dt * sum_k w_k G_k(K_k * A_source), 0, 1).
// Each kernel k reads one channel (u_source, a one-hot mask) and adds its
// growth into one channel (u_dest). Kernels are layers of one R32F
// TEXTURE_2D_ARRAY of side 2 u_atlasRadius + 1, centered; each loops over
// its own radius (u_reach). G is the polynomial bell
// 2 max(0, 1 - (u - mu)^2 / (9 sigma^2))^4 - 1. Neighbors wrap through the
// REPEAT sampler, like the Flow Lenia passes.
export const CLASSIC_FRAG = `#version 300 es
precision highp float;
precision highp sampler2DArray;
uniform sampler2D u_state;
uniform sampler2DArray u_kernels;
uniform int u_atlasRadius;
uniform int u_count;
uniform int u_reach[${MAX_CLASSIC_KERNELS}];
uniform vec3 u_source[${MAX_CLASSIC_KERNELS}];
uniform vec3 u_dest[${MAX_CLASSIC_KERNELS}];
uniform float u_mu[${MAX_CLASSIC_KERNELS}];
uniform float u_sigma[${MAX_CLASSIC_KERNELS}];
uniform float u_weight[${MAX_CLASSIC_KERNELS}];
uniform float u_dt;
out vec4 out_color;

float growth(float potential, float mu, float sigma) {
	float x = (potential - mu) / sigma;
	float bell = max(0.0, 1.0 - x * x / 9.0);
	bell *= bell;
	return bell * bell * 2.0 - 1.0;
}

void main() {
	vec2 texel = 1.0 / vec2(textureSize(u_state, 0));
	vec2 center = gl_FragCoord.xy * texel;
	vec3 delta = vec3(0.0);
	for (int k = 0; k < ${MAX_CLASSIC_KERNELS}; k++) {
		if (k >= u_count) break;
		int reach = u_reach[k];
		float potential = 0.0;
		for (int dy = -reach; dy <= reach; dy++) {
			for (int dx = -reach; dx <= reach; dx++) {
				float weight = texelFetch(
					u_kernels,
					ivec3(dx + u_atlasRadius, dy + u_atlasRadius, k),
					0
				).r;
				if (weight == 0.0) continue;
				vec3 matter = texture(u_state, center + vec2(dx, dy) * texel).rgb;
				potential += weight * dot(matter, u_source[k]);
			}
		}
		delta += u_dest[k] * u_weight[k] * growth(potential, u_mu[k], u_sigma[k]);
	}
	vec3 state = texture(u_state, center).rgb;
	out_color = vec4(clamp(state + u_dt * delta, 0.0, 1.0), 1.0);
}
`

// The pointer drags matter along: each cell takes what was a little behind
// it, up to the pointer's velocity at its center, fading with distance.
export const ADVECT_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_state;
uniform vec2 u_pointer;
uniform vec2 u_pointerVelocity;
uniform float u_pointerRadius;
out vec4 out_color;
void main() {
	vec2 size = vec2(textureSize(u_state, 0));
	vec2 delta = gl_FragCoord.xy - u_pointer;
	delta = mod(delta + size * 0.5, size) - size * 0.5;
	float falloff = exp(-dot(delta, delta) / (u_pointerRadius * u_pointerRadius));
	vec2 from = gl_FragCoord.xy - u_pointerVelocity * falloff;
	out_color = texture(u_state, from / size);
}
`

// Adds a soft, noisy blob of matter to the channels in u_channel, capped at 1.
export const CLASSIC_STAMP_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_state;
uniform vec2 u_center;
uniform float u_radius;
uniform vec3 u_channel;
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
	float added = hash(vec2(cell)) * falloff;
	out_color = vec4(min(matter + u_channel * added, vec3(1.0)), 1.0);
}
`
