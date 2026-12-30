import { Fft2D } from "./fft"
import {
	bindGroup,
	cached,
	computePipeline,
	dispatchCells,
	storageBuffer,
	uniformBuffer,
	WORKGROUP,
} from "./pipelines"
import type { GpuTimer } from "./timer"

/** Kernels one convolution handles at most. */
export const MAX_KERNELS = 24

/** One kernel: weights on a square of side 2 footprint + 1, centered, and the channel it reads. */
export interface KernelImage {
	footprint: number
	weights: Float32Array
	/** 0 to 3: red, green, blue or alpha. */
	source: number
}

/** Bytes of the `Grid` uniform. */
const GRID_BYTES = 16

// The passes around the FFT. Signals are width × height complex numbers,
// row by row, one after another in a buffer (see fft.ts). FFT_PACK writes
// R + iG and B + iA as two signals; after the forward FFT, FFT_MULTIPLY
// multiplies them by the kernels' spectra, two real kernels per complex
// signal (Ka Sa + i Kb Sb); the inverse FFT then gives the potentials K * A
// (real part: kernel 2j, imaginary part: kernel 2j + 1). FFT_KERNELS
// computes the kernels' spectra once per set of kernels and grid size, with
// the 1 / (width × height) of the inverse transform folded in.
export const FFT_GRID_WGSL = /* wgsl */ `
struct Grid {
	width: u32,
	height: u32,
	/** Complex signals of potentials: the kernels, two by two. */
	pairs: u32,
}

fn cellIndex(k: vec2u) -> u32 {
	return k.y * grid.width + k.x;
}
`

/** For the growth passes, which declare `potentials`: kernel k's potential at cell index i. */
export const POTENTIAL_WGSL = /* wgsl */ `
fn potentialOf(k: u32, i: u32, n: u32) -> f32 {
	let pair = potentials[(k / 2u) * n + i];
	return select(pair.x, pair.y, k % 2u == 1u);
}
`

const HEAD = /* wgsl */ `
${FFT_GRID_WGSL}
@group(0) @binding(0) var<uniform> grid: Grid;

fn cmul(a: vec2f, b: vec2f) -> vec2f {
	return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// The spectrum of a real signal is conjugate-symmetric: X(-k) = conj(X(k)).
// That separates two real signals packed as one complex signal.
fn mirrorIndex(k: vec2u) -> u32 {
	return ((grid.height - k.y) % grid.height) * grid.width + (grid.width - k.x) % grid.width;
}

@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3u) {
	if (id.x >= grid.width || id.y >= grid.height) { return; }
	run(id.xy, grid.width * grid.height);
}
`

const PACK_WGSL = /* wgsl */ `
${HEAD}
@group(0) @binding(1) var state: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> spectrum: array<vec2f>;
fn run(cell: vec2u, n: u32) {
	let matter = textureLoad(state, cell, 0);
	let i = cellIndex(cell);
	spectrum[i] = matter.rg;
	spectrum[n + i] = matter.ba;
}
`

const KERNELS_WGSL = /* wgsl */ `
${HEAD}
@group(0) @binding(1) var<storage, read> packed: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> kernelSpectra: array<vec2f>;
fn run(k: vec2u, n: u32) {
	let i = cellIndex(k);
	let m = mirrorIndex(k);
	let scale = 0.5 / f32(n);
	for (var j = 0u; j < grid.pairs; j++) {
		let q = packed[j * n + i];
		let qm = packed[j * n + m];
		let conjugate = vec2f(qm.x, -qm.y);
		let d = q - conjugate;
		kernelSpectra[(2u * j) * n + i] = (q + conjugate) * scale;
		kernelSpectra[(2u * j + 1u) * n + i] = vec2f(d.y, -d.x) * scale;
	}
}
`

const MULTIPLY_WGSL = /* wgsl */ `
${HEAD}
@group(0) @binding(1) var<storage, read> spectrum: array<vec2f>;
@group(0) @binding(2) var<storage, read> kernelSpectra: array<vec2f>;
@group(0) @binding(3) var<storage, read> sources: array<u32, ${MAX_KERNELS}>;
@group(0) @binding(4) var<storage, read_write> potentials: array<vec2f>;
fn run(k: vec2u, n: u32) {
	let i = cellIndex(k);
	let m = mirrorIndex(k);
	var channels: array<vec2f, 4>;
	for (var s = 0u; s < 2u; s++) {
		let z = spectrum[s * n + i];
		let zm = spectrum[s * n + m];
		let conjugate = vec2f(zm.x, -zm.y);
		let d = z - conjugate;
		channels[2u * s] = (z + conjugate) * 0.5;
		channels[2u * s + 1u] = vec2f(d.y, -d.x) * 0.5;
	}
	for (var j = 0u; j < grid.pairs; j++) {
		let a = 2u * j;
		let b = a + 1u;
		let pa = cmul(kernelSpectra[a * n + i], channels[sources[a]]);
		let pb = cmul(kernelSpectra[b * n + i], channels[sources[b]]);
		potentials[j * n + i] = pa + vec2f(-pb.y, pb.x);
	}
}
`

/**
 * Every kernel's potential K * A over the field, by FFT: the cost no
 * longer depends on the kernels' size (a direct sum over each kernel's
 * footprint was 3 to 4 times slower for Flow Lenia). The grid's sides must
 * be lengths the FFT supports (fftSize). After `run`, `potentials` holds
 * kernel k in signal k / 2 (real part for even k, imaginary for odd), and
 * the engine's growth pass reads it with `potentialOf` (POTENTIAL_WGSL).
 */
export class FftConvolution {
	private readonly fftPipeline: GPUComputePipeline
	private readonly packPipeline: GPUComputePipeline
	private readonly kernelsPipeline: GPUComputePipeline
	private readonly multiplyPipeline: GPUComputePipeline
	private readonly sourcesBuffer: GPUBuffer
	private sized:
		| {
				width: number
				height: number
				fft: Fft2D
				uniform: GPUBuffer
				spectrum: GPUBuffer
				potentials: GPUBuffer
				kernelSpectra: GPUBuffer
				/** Bind groups of the passes; the pack has one per field texture. */
				kernelsGroup: GPUBindGroup
				multiplyGroup: GPUBindGroup
				packGroups: Map<GPUTexture, GPUBindGroup>
		  }
		| undefined
	private kernels: readonly KernelImage[] = []
	/** The kernels' spectra match the kernels and the grid size. */
	private ready = false

	constructor(
		private readonly device: GPUDevice,
		private readonly timer: GpuTimer,
	) {
		this.fftPipeline = Fft2D.pipeline(device)
		this.packPipeline = computePipeline(device, PACK_WGSL, "fft pack")
		this.kernelsPipeline = computePipeline(device, KERNELS_WGSL, "fft kernels")
		this.multiplyPipeline = computePipeline(
			device,
			MULTIPLY_WGSL,
			"fft multiply",
		)
		this.sourcesBuffer = storageBuffer(device, MAX_KERNELS * 4, "fft sources")
	}

	/** The `Grid` uniform, for the engine's growth pass. */
	get uniform(): GPUBuffer {
		return this.requireSized().uniform
	}

	/** Kernel k's potential is in signal k / 2: real part if k is even, imaginary if odd. */
	get potentials(): GPUBuffer {
		return this.requireSized().potentials
	}

	resize(width: number, height: number): void {
		const sized = this.sized
		if (sized && sized.width === width && sized.height === height) return
		this.disposeSized()
		const device = this.device
		const signals = (count: number, label: string) =>
			device.createBuffer({
				label,
				size: width * height * count * 8,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			})
		const uniform = uniformBuffer(device, GRID_BYTES, "fft grid")
		const spectrum = signals(2, "spectrum")
		const potentials = signals(MAX_KERNELS / 2, "potentials")
		const kernelSpectra = signals(MAX_KERNELS, "kernel spectra")
		this.sized = {
			width,
			height,
			fft: new Fft2D(device, this.fftPipeline, width, height),
			uniform,
			spectrum,
			potentials,
			kernelSpectra,
			kernelsGroup: bindGroup(device, this.kernelsPipeline, [
				{ buffer: uniform },
				{ buffer: potentials },
				{ buffer: kernelSpectra },
			]),
			multiplyGroup: bindGroup(device, this.multiplyPipeline, [
				{ buffer: uniform },
				{ buffer: spectrum },
				{ buffer: kernelSpectra },
				{ buffer: this.sourcesBuffer },
				{ buffer: potentials },
			]),
			packGroups: new Map(),
		}
		this.writeGrid()
		this.ready = false
	}

	setKernels(kernels: readonly KernelImage[]): void {
		if (kernels.length === 0 || kernels.length > MAX_KERNELS) {
			throw new Error(`${kernels.length} kernels, limit is ${MAX_KERNELS}`)
		}
		this.kernels = kernels
		const sources = new Uint32Array(MAX_KERNELS)
		kernels.forEach((kernel, index) => {
			sources[index] = kernel.source
		})
		this.device.queue.writeBuffer(this.sourcesBuffer, 0, sources)
		if (this.sized) this.writeGrid()
		this.ready = false
	}

	/** Record the passes that fill `potentials` from the matter in `state`. */
	run(encoder: GPUCommandEncoder, state: GPUTexture): void {
		const sized = this.requireSized()
		const { device, timer } = this
		const { width, height } = sized
		const pairs = Math.ceil(this.kernels.length / 2)
		if (!this.ready) {
			this.writeKernelPairs()
			sized.fft.run(encoder, sized.potentials, pairs, false)
			dispatchCells(
				encoder,
				this.kernelsPipeline,
				sized.kernelsGroup,
				width,
				height,
			)
			this.ready = true
		}
		dispatchCells(
			encoder,
			this.packPipeline,
			cached(sized.packGroups, state, () =>
				bindGroup(device, this.packPipeline, [
					{ buffer: sized.uniform },
					state.createView(),
					{ buffer: sized.spectrum },
				]),
			),
			width,
			height,
			{ timer, label: "fft pack" },
		)
		sized.fft.run(encoder, sized.spectrum, 2, false, {
			timer,
			label: "fft forward",
		})
		dispatchCells(
			encoder,
			this.multiplyPipeline,
			sized.multiplyGroup,
			width,
			height,
			{ timer, label: "fft multiply" },
		)
		sized.fft.run(encoder, sized.potentials, pairs, true, {
			timer,
			label: "fft inverse",
		})
	}

	dispose(): void {
		this.disposeSized()
		this.sourcesBuffer.destroy()
	}

	private writeGrid(): void {
		const sized = this.requireSized()
		this.device.queue.writeBuffer(
			sized.uniform,
			0,
			new Uint32Array([
				sized.width,
				sized.height,
				Math.ceil(this.kernels.length / 2),
			]),
		)
	}

	/**
	 * Every kernel as a full-size image, wrapped around cell (0, 0), two per
	 * complex signal (kernel 2j real, 2j + 1 imaginary), into `potentials`:
	 * the forward FFT then gives their spectra.
	 */
	private writeKernelPairs(): void {
		const { width, height, potentials } = this.requireSized()
		const cells = width * height
		const data = new Float32Array(
			cells * Math.ceil(this.kernels.length / 2) * 2,
		)
		this.kernels.forEach((kernel, index) => {
			const signal = Math.floor(index / 2)
			const part = index % 2
			const side = kernel.footprint * 2 + 1
			for (let y = 0; y < side; y++) {
				const row = (((y - kernel.footprint) % height) + height) % height
				for (let x = 0; x < side; x++) {
					const weight = kernel.weights[y * side + x] ?? 0
					if (weight === 0) continue
					const column = (((x - kernel.footprint) % width) + width) % width
					data[(signal * cells + row * width + column) * 2 + part] += weight
				}
			}
		})
		this.device.queue.writeBuffer(potentials, 0, data)
	}

	private disposeSized(): void {
		const sized = this.sized
		if (!sized) return
		sized.fft.dispose()
		sized.uniform.destroy()
		sized.spectrum.destroy()
		sized.potentials.destroy()
		sized.kernelSpectra.destroy()
		this.sized = undefined
	}

	private requireSized() {
		if (!this.sized) throw new Error("Convolution is not sized")
		return this.sized
	}
}
