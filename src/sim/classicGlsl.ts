// Classic Lenia (Bert Chan): A <- clip(A + dt * G(K * A), 0, 1).
// One kind of matter, kept in the field channel picked by u_channel (a
// one-hot mask), so it takes that channel's color on screen.
// G is the polynomial bell 2 max(0, 1 - (u - mu)^2 / (9 sigma^2))^4 - 1.
// K is a single R32F kernel of side 2 u_radius + 1. Neighbors wrap through
// the REPEAT sampler, like the Flow Lenia passes.
export const CLASSIC_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_state;
uniform sampler2D u_kernel;
uniform int u_radius;
uniform vec3 u_channel;
uniform float u_mu;
uniform float u_sigma;
uniform float u_dt;
out vec4 out_color;

float growth(float potential) {
	float x = (potential - u_mu) / u_sigma;
	float bell = max(0.0, 1.0 - x * x / 9.0);
	bell *= bell;
	return bell * bell * 2.0 - 1.0;
}

void main() {
	vec2 texel = 1.0 / vec2(textureSize(u_state, 0));
	vec2 center = gl_FragCoord.xy * texel;
	float potential = 0.0;
	for (int dy = -u_radius; dy <= u_radius; dy++) {
		for (int dx = -u_radius; dx <= u_radius; dx++) {
			float weight = texelFetch(u_kernel, ivec2(dx + u_radius, dy + u_radius), 0).r;
			if (weight == 0.0) continue;
			vec3 matter = texture(u_state, center + vec2(dx, dy) * texel).rgb;
			potential += weight * dot(matter, u_channel);
		}
	}
	float state = dot(texture(u_state, center).rgb, u_channel);
	float next = clamp(state + u_dt * growth(potential), 0.0, 1.0);
	out_color = vec4(u_channel * next, 1.0);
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

// Adds a soft, noisy blob of matter to the masked channel, capped at 1.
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
