import type { GpuTimer } from "./timer"

/** Side of the square workgroup of the per-cell compute passes. */
export const WORKGROUP = 8

/** A shader module; in dev, its compilation messages go to the console. */
export function shaderModule(
	device: GPUDevice,
	code: string,
	label: string,
): GPUShaderModule {
	const module = device.createShaderModule({ code, label })
	if (import.meta.env.DEV) {
		module.getCompilationInfo().then((info) => {
			for (const message of info.messages) {
				const log = message.type === "error" ? console.error : console.warn
				log(`${label}:${message.lineNum}:${message.linePos} ${message.message}`)
			}
		})
	}
	return module
}

export function computePipeline(
	device: GPUDevice,
	code: string,
	label: string,
): GPUComputePipeline {
	return device.createComputePipeline({
		label,
		layout: "auto",
		compute: { module: shaderModule(device, code, label), entryPoint: "main" },
	})
}

/** A fullscreen pass: entry points `vs` and `fs`, one color target. */
export function renderPipeline(
	device: GPUDevice,
	code: string,
	label: string,
	format: GPUTextureFormat,
	blend?: GPUBlendState,
): GPURenderPipeline {
	const module = shaderModule(device, code, label)
	return device.createRenderPipeline({
		label,
		layout: "auto",
		vertex: { module, entryPoint: "vs" },
		fragment: { module, entryPoint: "fs", targets: [{ format, blend }] },
		primitive: { topology: "triangle-list" },
	})
}

/** Draw the fullscreen triangle into `view`. */
export function drawFullscreen(
	encoder: GPUCommandEncoder,
	pipeline: GPURenderPipeline,
	group: GPUBindGroup,
	view: GPUTextureView,
	options: { load?: boolean; timer?: { timer: GpuTimer; label: string } } = {},
): void {
	const pass = encoder.beginRenderPass({
		colorAttachments: [
			{
				view,
				loadOp: options.load ? "load" : "clear",
				clearValue: { r: 0, g: 0, b: 0, a: 1 },
				storeOp: "store",
			},
		],
		timestampWrites: options.timer?.timer.writes(options.timer.label),
	})
	pass.setPipeline(pipeline)
	pass.setBindGroup(0, group)
	pass.draw(3)
	pass.end()
}

/** A bind group for group 0, with one resource per binding, in order. */
export function bindGroup(
	device: GPUDevice,
	pipeline: GPUComputePipeline | GPURenderPipeline,
	resources: readonly GPUBindingResource[],
): GPUBindGroup {
	return device.createBindGroup({
		layout: pipeline.getBindGroupLayout(0),
		entries: resources.map((resource, binding) => ({ binding, resource })),
	})
}

/**
 * The value cached under `key`, built on first use. Steps keep their bind
 * groups this way (one per texture of the ping-pong), so a frame of several
 * steps creates none.
 */
export function cached<K, V>(cache: Map<K, V>, key: K, build: () => V): V {
	let value = cache.get(key)
	if (value === undefined) {
		value = build()
		cache.set(key, value)
	}
	return value
}

export function uniformBuffer(
	device: GPUDevice,
	size: number,
	label: string,
): GPUBuffer {
	return device.createBuffer({
		label,
		size: Math.ceil(size / 16) * 16,
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	})
}

export function storageBuffer(
	device: GPUDevice,
	size: number,
	label: string,
): GPUBuffer {
	return device.createBuffer({
		label,
		size: Math.max(16, Math.ceil(size / 16) * 16),
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	})
}

/** One compute pass over every cell of a width × height grid. */
export function dispatchCells(
	encoder: GPUCommandEncoder,
	pipeline: GPUComputePipeline,
	group: GPUBindGroup,
	width: number,
	height: number,
	timer?: { timer: GpuTimer; label: string },
	workgroup = WORKGROUP,
): void {
	const pass = encoder.beginComputePass({
		label: timer?.label,
		timestampWrites: timer?.timer.writes(timer.label),
	})
	pass.setPipeline(pipeline)
	pass.setBindGroup(0, group)
	pass.dispatchWorkgroups(
		Math.ceil(width / workgroup),
		Math.ceil(height / workgroup),
	)
	pass.end()
}

/**
 * WGSL helpers shared by the passes: wrap a cell onto the torus, and read
 * a float field bilinearly (rgba32float cannot be filtered by the sampler
 * without an optional feature). `p` is in cells, centers at i + 0.5.
 * `wrapNear` is for offsets smaller than the grid: two selects cost much
 * less than the integer modulo of `wrapCell`, which made the convolutions
 * about three times slower in WebGL2.
 */
// Distance from a cell's center to the segment a-b (in cells), across the
// torus's wrap: what the visitor sows, a tap (a = b) or a stroke.
export const SEGMENT_WGSL = /* wgsl */ `
fn segmentDistance(cell: vec2i, size: vec2i, a: vec2f, b: vec2f) -> f32 {
	let sizeF = vec2f(size);
	var p = vec2f(cell) + 0.5 - a;
	p = p + sizeF * 0.5 - floor((p + sizeF * 0.5) / sizeF) * sizeF - sizeF * 0.5;
	let ab = b - a;
	let t = clamp(dot(p, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
	return length(p - ab * t);
}
`

export const WGSL_FIELD = /* wgsl */ `
fn wrapNear(cell: vec2i, size: vec2i) -> vec2i {
	let over = select(cell, cell - size, cell >= size);
	return select(over, over + size, over < vec2i(0));
}
fn wrapCell(cell: vec2i, size: vec2i) -> vec2i {
	return ((cell % size) + size) % size;
}
fn bilinear(tex: texture_2d<f32>, p: vec2f) -> vec4f {
	let size = vec2i(textureDimensions(tex));
	let q = p - 0.5;
	let base = vec2i(floor(q));
	let f = q - floor(q);
	let a = textureLoad(tex, wrapCell(base, size), 0);
	let b = textureLoad(tex, wrapCell(base + vec2i(1, 0), size), 0);
	let c = textureLoad(tex, wrapCell(base + vec2i(0, 1), size), 0);
	let d = textureLoad(tex, wrapCell(base + vec2i(1, 1), size), 0);
	return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
`
