import { WORKGROUP } from "../gpu/pipelines"

const HASH = /* wgsl */ `
fn hash12(p: vec2f) -> f32 {
	var q = fract(vec3f(p.xyx) * 0.1031);
	q += dot(q, q.yzx + 33.33);
	return fract((q.x + q.y) * q.z);
}
`

// A triangle that covers the screen. uv is (0, 0) at the top left.
const FULLSCREEN = /* wgsl */ `
struct VertexOut {
	@builtin(position) position: vec4f,
	@location(0) uv: vec2f,
}
@vertex
fn vs(@builtin(vertex_index) index: u32) -> VertexOut {
	let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
	var result: VertexOut;
	result.position = vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
	result.uv = vec2f(corner.x, 1.0 - corner.y);
	return result;
}
`

// The field in half floats, which the sampler can filter (rgba32float needs
// an optional feature for that). The display needs no more precision.
export const DISPLAY_FIELD_WGSL = /* wgsl */ `
@group(0) @binding(0) var field: texture_2d<f32>;
@group(0) @binding(1) var display: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
	let size = textureDimensions(field);
	if (id.x >= size.x || id.y >= size.y) { return; }
	textureStore(display, vec2i(id.xy), textureLoad(field, vec2i(id.xy), 0));
}
`

/** Bytes of the `Scene` uniform of SCENE_WGSL. */
export const SCENE_BYTES = 128

// Scene: turns matter into color.
// - Matter is read with a Catmull-Rom filter, so cells never show.
// - Light mode adds each channel's color over the background; ink mode lets
//   matter absorb the paper, so overlapping inks mix like pigments.
// - A height field from total density gives normals for relief and specular.
// - Trails: the previous scene is blended in and kept where it is brighter
//   (light) or darker (ink) than the new frame.
// Row 0 of the field is shown at the top of the screen.
export const SCENE_WGSL = /* wgsl */ `
struct Scene {
	background: vec3f,
	ink: f32,
	colors: array<vec4f, 4>,
	fieldSize: vec2f,
	exposure: f32,
	core: f32,
	trail: f32,
	crisp: f32,
	relief: f32,
	specular: f32,
	iridescence: f32,
	paper: f32,
	time: f32,
}
@group(0) @binding(0) var field: texture_2d<f32>;
@group(0) @binding(1) var fieldSampler: sampler;
@group(0) @binding(2) var previous: texture_2d<f32>;
@group(0) @binding(3) var screenSampler: sampler;
@group(0) @binding(4) var<uniform> scene: Scene;
${FULLSCREEN}
${HASH}
fn tap(uv: vec2f) -> vec4f {
	return textureSampleLevel(field, fieldSampler, uv, 0.0);
}

// Catmull-Rom in 9 bilinear taps: interpolating, so it smooths cells without
// blurring them (a B-spline here softened everything by about a cell).
fn sampleSharp(uv: vec2f) -> vec4f {
	let size = scene.fieldSize;
	let position = uv * size;
	let base = floor(position - 0.5) + 0.5;
	let f = position - base;
	let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
	let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
	let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
	let w3 = f * f * (-0.5 + 0.5 * f);
	let w12 = w1 + w2;
	let p0 = (base - 1.0) / size;
	let p12 = (base + w2 / w12) / size;
	let p3 = (base + 2.0) / size;
	var result = vec4f(0.0);
	result += tap(vec2f(p0.x, p0.y)) * w0.x * w0.y;
	result += tap(vec2f(p12.x, p0.y)) * w12.x * w0.y;
	result += tap(vec2f(p3.x, p0.y)) * w3.x * w0.y;
	result += tap(vec2f(p0.x, p12.y)) * w0.x * w12.y;
	result += tap(vec2f(p12.x, p12.y)) * w12.x * w12.y;
	result += tap(vec2f(p3.x, p12.y)) * w3.x * w12.y;
	result += tap(vec2f(p0.x, p3.y)) * w0.x * w3.y;
	result += tap(vec2f(p12.x, p3.y)) * w12.x * w3.y;
	result += tap(vec2f(p3.x, p3.y)) * w3.x * w3.y;
	return result;
}

fn heightAt(uv: vec2f) -> f32 {
	let m = max(tap(uv), vec4f(0.0));
	return 1.0 - exp(-scene.exposure * dot(m, vec4f(1.0)));
}

fn noise(p: vec2f) -> f32 {
	let i = floor(p);
	var f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(
		mix(hash12(i), hash12(i + vec2f(1.0, 0.0)), f.x),
		mix(hash12(i + vec2f(0.0, 1.0)), hash12(i + vec2f(1.0, 1.0)), f.x),
		f.y,
	);
}

fn paperFibers(start: vec2f) -> f32 {
	var p = start;
	var n = 0.0;
	var amplitude = 0.5;
	for (var octave = 0; octave < 4; octave++) {
		n += amplitude * noise(p * vec2f(1.0, 3.0));
		p = mat2x2f(0.8, -0.6, 0.6, 0.8) * p * 2.1;
		amplitude *= 0.5;
	}
	return n;
}

@fragment
fn fs(v: VertexOut) -> @location(0) vec4f {
	let fieldUv = v.uv;
	let matter = max(sampleSharp(fieldUv), vec4f(0.0));
	var density = 1.0 - exp(-scene.exposure * matter);
	// Steeper edges: thin matter fades out, the body keeps full color.
	density = mix(density, density * density * (3.0 - 2.0 * density), scene.crisp);
	let height = 1.0 - exp(-scene.exposure * dot(matter, vec4f(1.0)));
	let coverage = smoothstep(0.02, 0.5, height);

	// Screen-space slope: +y is up on screen, which is -y in the field.
	let texel = 1.0 / scene.fieldSize;
	let gx = heightAt(fieldUv + vec2f(texel.x, 0.0)) - heightAt(fieldUv - vec2f(texel.x, 0.0));
	let gy = heightAt(fieldUv - vec2f(0.0, texel.y)) - heightAt(fieldUv + vec2f(0.0, texel.y));
	let normal = normalize(vec3f(-gx * 3.0 * scene.relief, -gy * 3.0 * scene.relief, 1.0));
	let light = normalize(vec3f(-0.45, 0.6, 0.7));
	let halfway = normalize(light + vec3f(0.0, 0.0, 1.0));
	let shade = 1.0 + 1.4 * scene.relief * (max(dot(normal, light), 0.0) - light.z);
	let spec = pow(max(dot(normal, halfway), 0.0), 48.0) * scene.specular * coverage;
	let rim = clamp((1.0 - normal.z) * 6.0, 0.0, 1.0);

	let film = 0.5 + 0.5 * cos(6.2832 * (
		height * 1.6 + dot(normal.xy, vec2f(0.8, 0.6)) * 1.5 + scene.time * 0.02
		+ vec3f(0.0, 0.33, 0.67)
	));

	// Light: matter glows over the background.
	let c0 = scene.colors[0].rgb;
	let c1 = scene.colors[1].rgb;
	let c2 = scene.colors[2].rgb;
	let c3 = scene.colors[3].rgb;
	var emit = density.r * c0 + density.g * c1 + density.b * c2 + density.a * c3;
	let glow = dot(emit, vec3f(0.2126, 0.7152, 0.0722));
	emit += scene.core * smoothstep(0.55, 1.0, height) * (emit + vec3f(0.25));
	let iridMask = clamp(scene.iridescence * coverage * (0.35 + 0.65 * rim), 0.0, 1.0);
	emit = mix(emit, film * max(glow, 0.15) * 1.8, iridMask);
	let specColor = mix(vec3f(1.0), film * 1.4, scene.iridescence);
	let lit = scene.background + emit * shade + spec * specColor;

	// Ink: matter absorbs the paper; full density shows each ink's color.
	// The fibers use the WebGL2 orientation (y up), so the paper did not move.
	let glUv = vec2f(v.uv.x, 1.0 - v.uv.y);
	let fibers = paperFibers(glUv * vec2f(scene.fieldSize.x / scene.fieldSize.y, 1.0) * 180.0);
	let paper = scene.background * (1.0 - scene.paper * 0.07 * fibers);
	let absorb = -log(max(c0, vec3f(0.003))) * matter.r
		- log(max(c1, vec3f(0.003))) * matter.g
		- log(max(c2, vec3f(0.003))) * matter.b
		- log(max(c3, vec3f(0.003))) * matter.a;
	var inked = paper * exp(-absorb * scene.exposure * 0.9);
	inked *= mix(1.0, shade, coverage);
	inked += spec * 0.6;

	var color = mix(lit, inked, scene.ink);
	let before = textureSampleLevel(previous, screenSampler, v.uv, 0.0).rgb;
	let smoothed = mix(color, before, scene.trail);
	color = mix(max(color, smoothed), min(color, smoothed), scene.ink);
	return vec4f(color, 1.0);
}
`

/** Bytes of the `Bloom` uniform of the bloom passes. */
export const BLOOM_BYTES = 32

const BLOOM_HEAD = /* wgsl */ `
struct Bloom {
	texel: vec2f,
	threshold: f32,
	background: vec3f,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var<uniform> bloom: Bloom;
${FULLSCREEN}
fn at(uv: vec2f) -> vec3f {
	return textureSampleLevel(source, linearSampler, uv, 0.0).rgb;
}
`

// Bloom prefilter: what is brighter than the background, past a soft threshold.
export const PREFILTER_WGSL = /* wgsl */ `
${BLOOM_HEAD}
fn bright(uv: vec2f) -> vec3f {
	let c = max(at(uv) - bloom.background, vec3f(0.0));
	let luma = max(c.r, max(c.g, c.b));
	let knee = 0.5 * bloom.threshold + 1e-4;
	var soft = clamp(luma - bloom.threshold + knee, 0.0, 2.0 * knee);
	soft = soft * soft / (4.0 * knee);
	let contribution = max(soft, luma - bloom.threshold) / max(luma, 1e-4);
	return c * contribution;
}
@fragment
fn fs(v: VertexOut) -> @location(0) vec4f {
	let h = bloom.texel * 0.5;
	var sum = bright(v.uv) * 4.0;
	sum += bright(v.uv + vec2f(-h.x, -h.y));
	sum += bright(v.uv + vec2f(h.x, -h.y));
	sum += bright(v.uv + vec2f(-h.x, h.y));
	sum += bright(v.uv + vec2f(h.x, h.y));
	return vec4f(sum / 8.0, 1.0);
}
`

// Dual-filter downsample.
export const DOWN_WGSL = /* wgsl */ `
${BLOOM_HEAD}
@fragment
fn fs(v: VertexOut) -> @location(0) vec4f {
	let h = bloom.texel * 0.5;
	var sum = at(v.uv) * 4.0;
	sum += at(v.uv + vec2f(-h.x, -h.y));
	sum += at(v.uv + vec2f(h.x, -h.y));
	sum += at(v.uv + vec2f(-h.x, h.y));
	sum += at(v.uv + vec2f(h.x, h.y));
	return vec4f(sum / 8.0, 1.0);
}
`

// Dual-filter upsample (tent), added onto the larger level by blending.
export const UP_WGSL = /* wgsl */ `
${BLOOM_HEAD}
@fragment
fn fs(v: VertexOut) -> @location(0) vec4f {
	let h = bloom.texel * 0.5;
	var sum = at(v.uv + vec2f(-h.x * 2.0, 0.0));
	sum += at(v.uv + vec2f(-h.x, h.y)) * 2.0;
	sum += at(v.uv + vec2f(0.0, h.y * 2.0));
	sum += at(v.uv + vec2f(h.x, h.y)) * 2.0;
	sum += at(v.uv + vec2f(h.x * 2.0, 0.0));
	sum += at(v.uv + vec2f(h.x, -h.y)) * 2.0;
	sum += at(v.uv + vec2f(0.0, -h.y * 2.0));
	sum += at(v.uv + vec2f(-h.x, -h.y)) * 2.0;
	return vec4f(sum / 12.0, 1.0);
}
`

/** Bytes of the `Composite` uniform of COMPOSITE_WGSL. */
export const COMPOSITE_BYTES = 32

// Final image: scene + glow, soft shoulder, vignette, sRGB, grain.
export const COMPOSITE_WGSL = /* wgsl */ `
struct Composite {
	bloomStrength: f32,
	vignette: f32,
	grain: f32,
	time: f32,
	aspect: f32,
}
@group(0) @binding(0) var sceneTexture: texture_2d<f32>;
@group(0) @binding(1) var bloomTexture: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var<uniform> composite: Composite;
${FULLSCREEN}
${HASH}
fn shoulder(x: vec3f) -> vec3f {
	let over = max(x - 0.75, vec3f(0.0));
	return min(x, vec3f(0.75)) + 0.25 * (1.0 - exp(-over / 0.25));
}
fn toSrgb(value: vec3f) -> vec3f {
	let c = clamp(value, vec3f(0.0), vec3f(1.0));
	return select(c * 12.92, 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c >= vec3f(0.0031308));
}
@fragment
fn fs(v: VertexOut) -> @location(0) vec4f {
	var color = textureSampleLevel(sceneTexture, linearSampler, v.uv, 0.0).rgb;
	color += textureSampleLevel(bloomTexture, linearSampler, v.uv, 0.0).rgb * composite.bloomStrength;
	color = shoulder(color);
	let centered = (v.uv - 0.5) * vec2f(composite.aspect, 1.0);
	let vignette = 1.0 - smoothstep(0.25, 1.25, length(centered));
	color *= mix(1.0, vignette, composite.vignette);
	var srgb = toSrgb(color);
	let grain = hash12(v.position.xy + fract(composite.time * 7.13) * 512.0) - 0.5;
	srgb += grain * composite.grain;
	return vec4f(srgb, 1.0);
}
`
