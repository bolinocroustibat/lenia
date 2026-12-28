const HASH = `
float hash12(vec2 p) {
	vec3 q = fract(vec3(p.xyx) * 0.1031);
	q += dot(q, q.yzx + 33.33);
	return fract((q.x + q.y) * q.z);
}
`

// Scene: turns matter into color.
// - Matter is read with a Catmull-Rom filter, so cells never show.
// - Light mode adds each channel's color over the background; ink mode lets
//   matter absorb the paper, so overlapping inks mix like pigments.
// - A height field from total density gives normals for relief and specular.
// - Trails: the previous scene is blended in and kept where it is brighter
//   (light) or darker (ink) than the new frame.
// Row 0 of the field is shown at the top of the screen.
export const SCENE_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_field;
uniform sampler2D u_previous;
uniform vec2 u_fieldSize;
uniform vec3 u_background;
uniform vec3 u_colors[3];
uniform float u_ink;
uniform float u_exposure;
uniform float u_core;
uniform float u_trail;
uniform float u_crisp;
uniform float u_relief;
uniform float u_specular;
uniform float u_iridescence;
uniform float u_paper;
uniform float u_time;
in vec2 v_uv;
out vec4 out_color;
${HASH}
// Catmull-Rom in 9 bilinear taps: interpolating, so it smooths cells without
// blurring them (a B-spline here softened everything by about a cell).
vec3 sampleSharp(vec2 uv) {
	vec2 position = uv * u_fieldSize;
	vec2 base = floor(position - 0.5) + 0.5;
	vec2 f = position - base;
	vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
	vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
	vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
	vec2 w3 = f * f * (-0.5 + 0.5 * f);
	vec2 w12 = w1 + w2;
	vec2 p0 = (base - 1.0) / u_fieldSize;
	vec2 p12 = (base + w2 / w12) / u_fieldSize;
	vec2 p3 = (base + 2.0) / u_fieldSize;
	vec3 result = vec3(0.0);
	result += texture(u_field, vec2(p0.x, p0.y)).rgb * w0.x * w0.y;
	result += texture(u_field, vec2(p12.x, p0.y)).rgb * w12.x * w0.y;
	result += texture(u_field, vec2(p3.x, p0.y)).rgb * w3.x * w0.y;
	result += texture(u_field, vec2(p0.x, p12.y)).rgb * w0.x * w12.y;
	result += texture(u_field, vec2(p12.x, p12.y)).rgb * w12.x * w12.y;
	result += texture(u_field, vec2(p3.x, p12.y)).rgb * w3.x * w12.y;
	result += texture(u_field, vec2(p0.x, p3.y)).rgb * w0.x * w3.y;
	result += texture(u_field, vec2(p12.x, p3.y)).rgb * w12.x * w3.y;
	result += texture(u_field, vec2(p3.x, p3.y)).rgb * w3.x * w3.y;
	return result;
}

float heightAt(vec2 uv) {
	vec3 m = max(texture(u_field, uv).rgb, 0.0);
	return 1.0 - exp(-u_exposure * (m.r + m.g + m.b));
}

float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(
		mix(hash12(i), hash12(i + vec2(1.0, 0.0)), f.x),
		mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), f.x),
		f.y
	);
}

float paperFibers(vec2 p) {
	float n = 0.0;
	float amplitude = 0.5;
	for (int octave = 0; octave < 4; octave++) {
		n += amplitude * noise(p * vec2(1.0, 3.0));
		p = mat2(0.8, -0.6, 0.6, 0.8) * p * 2.1;
		amplitude *= 0.5;
	}
	return n;
}

void main() {
	vec2 fieldUv = vec2(v_uv.x, 1.0 - v_uv.y);
	vec3 matter = max(sampleSharp(fieldUv), 0.0);
	vec3 density = 1.0 - exp(-u_exposure * matter);
	// Steeper edges: thin matter fades out, the body keeps full color.
	density = mix(density, density * density * (3.0 - 2.0 * density), u_crisp);
	float height = 1.0 - exp(-u_exposure * (matter.r + matter.g + matter.b));
	float coverage = smoothstep(0.02, 0.5, height);

	// Screen-space slope: +y is up on screen, which is -y in the field.
	vec2 texel = 1.0 / u_fieldSize;
	float gx = heightAt(fieldUv + vec2(texel.x, 0.0)) - heightAt(fieldUv - vec2(texel.x, 0.0));
	float gy = heightAt(fieldUv - vec2(0.0, texel.y)) - heightAt(fieldUv + vec2(0.0, texel.y));
	vec3 normal = normalize(vec3(-gx * 3.0 * u_relief, -gy * 3.0 * u_relief, 1.0));
	vec3 light = normalize(vec3(-0.45, 0.6, 0.7));
	vec3 halfway = normalize(light + vec3(0.0, 0.0, 1.0));
	float shade = 1.0 + 1.4 * u_relief * (max(dot(normal, light), 0.0) - light.z);
	float spec = pow(max(dot(normal, halfway), 0.0), 48.0) * u_specular * coverage;
	float rim = clamp((1.0 - normal.z) * 6.0, 0.0, 1.0);

	vec3 film = 0.5 + 0.5 * cos(6.2832 * (
		height * 1.6 + dot(normal.xy, vec2(0.8, 0.6)) * 1.5 + u_time * 0.02
		+ vec3(0.0, 0.33, 0.67)
	));

	// Light: matter glows over the background.
	vec3 emit = density.r * u_colors[0] + density.g * u_colors[1] + density.b * u_colors[2];
	float glow = dot(emit, vec3(0.2126, 0.7152, 0.0722));
	emit += u_core * smoothstep(0.55, 1.0, height) * (emit + vec3(0.25));
	float iridMask = clamp(u_iridescence * coverage * (0.35 + 0.65 * rim), 0.0, 1.0);
	emit = mix(emit, film * max(glow, 0.15) * 1.8, iridMask);
	vec3 specColor = mix(vec3(1.0), film * 1.4, u_iridescence);
	vec3 lit = u_background + emit * shade + spec * specColor;

	// Ink: matter absorbs the paper; full density shows each ink's color.
	float fibers = paperFibers(v_uv * vec2(u_fieldSize.x / u_fieldSize.y, 1.0) * 180.0);
	vec3 paper = u_background * (1.0 - u_paper * 0.07 * fibers);
	vec3 absorb = -log(max(vec3(u_colors[0]), vec3(0.003))) * matter.r
		- log(max(vec3(u_colors[1]), vec3(0.003))) * matter.g
		- log(max(vec3(u_colors[2]), vec3(0.003))) * matter.b;
	vec3 inked = paper * exp(-absorb * u_exposure * 0.9);
	inked *= mix(1.0, shade, coverage);
	inked += spec * 0.6;

	vec3 color = mix(lit, inked, u_ink);
	vec3 previous = texture(u_previous, v_uv).rgb;
	vec3 smoothed = mix(color, previous, u_trail);
	color = mix(max(color, smoothed), min(color, smoothed), u_ink);
	out_color = vec4(color, 1.0);
}
`

// Bloom prefilter: what is brighter than the background, past a soft threshold.
export const PREFILTER_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_source;
uniform vec2 u_texel;
uniform vec3 u_background;
uniform float u_threshold;
in vec2 v_uv;
out vec4 out_color;
vec3 bright(vec2 uv) {
	vec3 c = max(texture(u_source, uv).rgb - u_background, 0.0);
	float luma = max(c.r, max(c.g, c.b));
	float knee = 0.5 * u_threshold + 1e-4;
	float soft = clamp(luma - u_threshold + knee, 0.0, 2.0 * knee);
	soft = soft * soft / (4.0 * knee);
	float contribution = max(soft, luma - u_threshold) / max(luma, 1e-4);
	return c * contribution;
}
void main() {
	vec2 h = u_texel * 0.5;
	vec3 sum = bright(v_uv) * 4.0;
	sum += bright(v_uv + vec2(-h.x, -h.y));
	sum += bright(v_uv + vec2(h.x, -h.y));
	sum += bright(v_uv + vec2(-h.x, h.y));
	sum += bright(v_uv + vec2(h.x, h.y));
	out_color = vec4(sum / 8.0, 1.0);
}
`

// Dual-filter downsample.
export const DOWN_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_source;
uniform vec2 u_texel;
in vec2 v_uv;
out vec4 out_color;
void main() {
	vec2 h = u_texel * 0.5;
	vec3 sum = texture(u_source, v_uv).rgb * 4.0;
	sum += texture(u_source, v_uv + vec2(-h.x, -h.y)).rgb;
	sum += texture(u_source, v_uv + vec2(h.x, -h.y)).rgb;
	sum += texture(u_source, v_uv + vec2(-h.x, h.y)).rgb;
	sum += texture(u_source, v_uv + vec2(h.x, h.y)).rgb;
	out_color = vec4(sum / 8.0, 1.0);
}
`

// Dual-filter upsample (tent), added onto the larger level by blending.
export const UP_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_source;
uniform vec2 u_texel;
in vec2 v_uv;
out vec4 out_color;
void main() {
	vec2 h = u_texel * 0.5;
	vec3 sum = texture(u_source, v_uv + vec2(-h.x * 2.0, 0.0)).rgb;
	sum += texture(u_source, v_uv + vec2(-h.x, h.y)).rgb * 2.0;
	sum += texture(u_source, v_uv + vec2(0.0, h.y * 2.0)).rgb;
	sum += texture(u_source, v_uv + vec2(h.x, h.y)).rgb * 2.0;
	sum += texture(u_source, v_uv + vec2(h.x * 2.0, 0.0)).rgb;
	sum += texture(u_source, v_uv + vec2(h.x, -h.y)).rgb * 2.0;
	sum += texture(u_source, v_uv + vec2(0.0, -h.y * 2.0)).rgb;
	sum += texture(u_source, v_uv + vec2(-h.x, -h.y)).rgb * 2.0;
	out_color = vec4(sum / 12.0, 1.0);
}
`

// Final image: scene + glow, soft shoulder, vignette, sRGB, grain, dithering.
// Dithering quantizes each sRGB channel to a few levels, against a threshold
// pattern fixed on the screen. Every pattern is a threshold map in [0, 1):
// floor(x * (levels - 1) + threshold) keeps the mean of x, so the pattern
// alone carries the in-between tones.
export const COMPOSITE_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_bloomStrength;
uniform float u_vignette;
uniform float u_grain;
uniform float u_time;
uniform float u_aspect;
uniform float u_dither;
uniform float u_ditherLevels;
// Pattern pixel (or halftone cell) size in device pixels.
uniform float u_ditherScale;
// 0: bayer, 1: noise, 2: halftone.
uniform int u_ditherMode;
in vec2 v_uv;
out vec4 out_color;
${HASH}
float bayer2(vec2 a) {
	a = floor(a);
	return fract(dot(a, vec2(0.5, a.y * 0.75)));
}
float bayer4(vec2 a) {
	return bayer2(0.5 * a) * 0.25 + bayer2(a);
}
float bayer8(vec2 a) {
	return bayer4(0.5 * a) * 0.25 + bayer2(a);
}
float threshold(vec2 pixel) {
	if (u_ditherMode == 2) {
		// Halftone: dots grow from the cell centers. Area grows as the square of
		// the radius, so the threshold follows the area, not the distance.
		vec2 p = mat2(0.7071, -0.7071, 0.7071, 0.7071) * pixel / u_ditherScale;
		vec2 f = fract(p) - 0.5;
		float area = 3.1416 * dot(f, f);
		return clamp(1.0 - area, 0.0, 0.999);
	}
	vec2 cell = floor(pixel / u_ditherScale);
	if (u_ditherMode == 1) {
		return fract(52.9829189 * fract(dot(cell, vec2(0.06711056, 0.00583715))));
	}
	// Wrap first: bayer2 squares y, and float precision fails on large coordinates.
	return bayer8(mod(cell, 8.0));
}
vec3 shoulder(vec3 x) {
	vec3 over = max(x - 0.75, 0.0);
	return min(x, 0.75) + 0.25 * (1.0 - exp(-over / 0.25));
}
vec3 toSrgb(vec3 c) {
	c = clamp(c, 0.0, 1.0);
	return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}
void main() {
	vec3 color = texture(u_scene, v_uv).rgb;
	color += texture(u_bloom, v_uv).rgb * u_bloomStrength;
	color = shoulder(color);
	vec2 centered = (v_uv - 0.5) * vec2(u_aspect, 1.0);
	float vignette = smoothstep(1.25, 0.25, length(centered));
	color *= mix(1.0, vignette, u_vignette);
	vec3 srgb = toSrgb(color);
	float grain = hash12(gl_FragCoord.xy + fract(u_time * 7.13) * 512.0) - 0.5;
	srgb += grain * u_grain;
	if (u_dither > 0.001) {
		float steps = max(u_ditherLevels - 1.0, 1.0);
		vec3 dithered = floor(clamp(srgb, 0.0, 1.0) * steps + threshold(gl_FragCoord.xy)) / steps;
		srgb = mix(srgb, dithered, u_dither);
	}
	out_color = vec4(srgb, 1.0);
}
`
