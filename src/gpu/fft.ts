import { cached } from "./pipelines"
import type { GpuTimer } from "./timer"

/** Longest line a workgroup transforms: both its buffers fit in 16 KiB. */
export const FFT_MAX = 1024

/** Threads per line transform. */
const FFT_THREADS = 256

/** Stages a line transform may have (1024 = 4^5). */
const MAX_STAGES = 12

/** Radices of the stages of an n-point transform, or undefined when n has another prime factor. */
export function fftRadices(n: number): number[] | undefined {
	const radices: number[] = []
	let rest = n
	for (const radix of [4, 2, 3, 5]) {
		while (rest % radix === 0) {
			radices.push(radix)
			rest /= radix
		}
	}
	return rest === 1 ? radices : undefined
}

/** Line lengths the transform supports: 2^a 3^b 5^c, from 32 to FFT_MAX. */
export const FFT_SIZES: readonly number[] = (() => {
	const sizes: number[] = []
	for (let n = 32; n <= FFT_MAX; n++) if (fftRadices(n)) sizes.push(n)
	return sizes
})()

/** The supported line length closest to n. */
export function fftSize(n: number): number {
	let best = FFT_SIZES[0] ?? 32
	for (const size of FFT_SIZES) {
		if (Math.abs(size - n) < Math.abs(best - n)) best = size
	}
	return best
}

/** Bytes of the `Fft` uniform of FFT_WGSL. */
const FFT_BYTES = 32 + MAX_STAGES * 4

// One line of one complex signal per workgroup: load it into workgroup
// memory, run a mixed-radix Stockham transform (radix 2, 3, 4 or 5 per
// stage, self-sorting, so no bit reversal), write it back in place. Signals
// lie one after another in `data`, each width × height complex numbers, row
// by row. Rows: stride 1, lines `width` apart; columns: stride `width`,
// lines 1 apart. `sign` is -1 forward, +1 inverse (not normalized).
const FFT_WGSL = /* wgsl */ `
struct Fft {
	length: u32,
	stride: u32,
	lineStride: u32,
	signalStride: u32,
	stages: u32,
	sign: f32,
	radices: array<vec4u, ${MAX_STAGES / 4}>,
}
@group(0) @binding(0) var<storage, read_write> data: array<vec2f>;
@group(0) @binding(1) var<uniform> fft: Fft;
var<workgroup> lineA: array<vec2f, ${FFT_MAX}>;
var<workgroup> lineB: array<vec2f, ${FFT_MAX}>;

const TAU: f32 = 6.283185307179586;

fn cmul(a: vec2f, b: vec2f) -> vec2f {
	return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn cexp(angle: f32) -> vec2f {
	return vec2f(cos(angle), sin(angle));
}

// One stage: T = n / p butterflies, each reading p values T apart.
fn stage(
	src: ptr<workgroup, array<vec2f, ${FFT_MAX}>>,
	dst: ptr<workgroup, array<vec2f, ${FFT_MAX}>>,
	thread: u32,
	n: u32,
	ns: u32,
	p: u32,
) {
	let count = n / p;
	let sign = fft.sign;
	for (var i = thread; i < count; i += ${FFT_THREADS}u) {
		let k = i % ns;
		let angle = sign * TAU * f32(k) / f32(ns * p);
		var v: array<vec2f, 5>;
		for (var r = 0u; r < p; r++) {
			v[r] = cmul((*src)[i + r * count], cexp(angle * f32(r)));
		}
		var w: array<vec2f, 5>;
		if (p == 2u) {
			w[0] = v[0] + v[1];
			w[1] = v[0] - v[1];
		} else if (p == 4u) {
			let t0 = v[0] + v[2];
			let t1 = v[0] - v[2];
			let t2 = v[1] + v[3];
			let d = v[1] - v[3];
			let t3 = vec2f(-d.y, d.x) * sign;
			w[0] = t0 + t2;
			w[1] = t1 + t3;
			w[2] = t0 - t2;
			w[3] = t1 - t3;
		} else {
			for (var q = 0u; q < p; q++) {
				var sum = vec2f(0.0);
				for (var r = 0u; r < p; r++) {
					sum += cmul(v[r], cexp(sign * TAU * f32((r * q) % p) / f32(p)));
				}
				w[q] = sum;
			}
		}
		let base = (i / ns) * ns * p + k;
		for (var q = 0u; q < p; q++) {
			(*dst)[base + q * ns] = w[q];
		}
	}
	workgroupBarrier();
}

@compute @workgroup_size(${FFT_THREADS})
fn main(
	@builtin(workgroup_id) group: vec3u,
	@builtin(local_invocation_index) thread: u32,
) {
	let n = fft.length;
	let base = group.y * fft.signalStride + group.x * fft.lineStride;
	for (var i = thread; i < n; i += ${FFT_THREADS}u) {
		lineA[i] = data[base + i * fft.stride];
	}
	workgroupBarrier();
	var ns = 1u;
	for (var s = 0u; s < fft.stages; s++) {
		let p = fft.radices[s / 4u][s % 4u];
		if (s % 2u == 0u) {
			stage(&lineA, &lineB, thread, n, ns, p);
		} else {
			stage(&lineB, &lineA, thread, n, ns, p);
		}
		ns *= p;
	}
	let odd = fft.stages % 2u == 1u;
	for (var i = thread; i < n; i += ${FFT_THREADS}u) {
		data[base + i * fft.stride] = select(lineA[i], lineB[i], odd);
	}
}
`

/**
 * 2D FFTs of complex signals stored in a storage buffer, for one grid size:
 * rows, then columns, in place. The inverse is not normalized.
 */
export class Fft2D {
	private readonly pipeline: GPUComputePipeline
	/** Uniforms: forward rows, forward columns, inverse rows, inverse columns. */
	private readonly uniforms: GPUBuffer[] = []
	/** Bind groups of each transformed buffer, one per uniform. */
	private readonly groups = new Map<GPUBuffer, GPUBindGroup[]>()

	constructor(
		private readonly device: GPUDevice,
		pipeline: GPUComputePipeline,
		readonly width: number,
		readonly height: number,
	) {
		this.pipeline = pipeline
		const rows = fftRadices(width)
		const columns = fftRadices(height)
		if (!rows || !columns || width > FFT_MAX || height > FFT_MAX) {
			throw new Error(`No FFT for a ${width} × ${height} grid`)
		}
		for (const sign of [-1, 1]) {
			for (const [length, stride, lineStride, radices] of [
				[width, 1, width, rows],
				[height, width, 1, columns],
			] as const) {
				const data = new ArrayBuffer(FFT_BYTES)
				const ints = new Uint32Array(data)
				ints.set([length, stride, lineStride, width * height, radices.length])
				new Float32Array(data)[5] = sign
				ints.set(radices, 8)
				const buffer = device.createBuffer({
					size: FFT_BYTES,
					usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
				})
				device.queue.writeBuffer(buffer, 0, data)
				this.uniforms.push(buffer)
			}
		}
	}

	/** The pipeline every Fft2D shares. */
	static pipeline(device: GPUDevice): GPUComputePipeline {
		return device.createComputePipeline({
			label: "fft",
			layout: "auto",
			compute: {
				module: device.createShaderModule({ code: FFT_WGSL, label: "fft" }),
				entryPoint: "main",
			},
		})
	}

	/** Transform the first `signals` signals of `buffer`, rows then columns. */
	run(
		encoder: GPUCommandEncoder,
		buffer: GPUBuffer,
		signals: number,
		inverse: boolean,
		timer?: { timer: GpuTimer; label: string },
	): void {
		const first = inverse ? 2 : 0
		const lines = [this.height, this.width]
		const groups = cached(this.groups, buffer, () =>
			this.uniforms.map((uniform) =>
				this.device.createBindGroup({
					layout: this.pipeline.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer } },
						{ binding: 1, resource: { buffer: uniform } },
					],
				}),
			),
		)
		for (const axis of [0, 1]) {
			const group = groups[first + axis]
			if (!group) continue
			const pass = encoder.beginComputePass({
				timestampWrites: timer?.timer.writes(timer.label),
			})
			pass.setPipeline(this.pipeline)
			pass.setBindGroup(0, group)
			pass.dispatchWorkgroups(lines[axis] ?? 1, signals)
			pass.end()
		}
	}

	dispose(): void {
		for (const buffer of this.uniforms) buffer.destroy()
		this.groups.clear()
	}
}
