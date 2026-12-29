import type { Gpu } from "../gpu/context"
import {
	bindGroup,
	drawFullscreen,
	renderPipeline,
	uniformBuffer,
} from "../gpu/pipelines"
import { BLOOM_BYTES, DOWN_WGSL, PREFILTER_WGSL, UP_WGSL } from "./renderWgsl"

const LEVELS = 6

/** Format of the scene and of the glow levels. */
export const COLOR_FORMAT: GPUTextureFormat = "rgba16float"

/** A half-float texture to render into, then read with a filter. */
export function createColorTexture(
	device: GPUDevice,
	width: number,
	height: number,
	label: string,
): GPUTexture {
	return device.createTexture({
		label,
		size: { width, height },
		format: COLOR_FORMAT,
		usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
	})
}

/** Glow: a bright-pass, a chain of half-size blurs, then back up, added together. */
export class Bloom {
	private levels: GPUTexture[] = []
	/** One uniform buffer per pass: the prefilter, then each down, then each up. */
	private buffers: GPUBuffer[] = []
	private sourceSize: [number, number] = [1, 1]
	private readonly prefilter: GPURenderPipeline
	private readonly down: GPURenderPipeline
	private readonly up: GPURenderPipeline

	constructor(
		private readonly gpu: Gpu,
		private readonly sampler: GPUSampler,
	) {
		const device = gpu.device
		this.prefilter = renderPipeline(
			device,
			PREFILTER_WGSL,
			"bloom prefilter",
			COLOR_FORMAT,
		)
		this.down = renderPipeline(device, DOWN_WGSL, "bloom down", COLOR_FORMAT)
		this.up = renderPipeline(device, UP_WGSL, "bloom up", COLOR_FORMAT, {
			color: { srcFactor: "one", dstFactor: "one", operation: "add" },
			alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
		})
	}

	/** Result of the last `apply`. */
	get texture(): GPUTexture {
		const first = this.levels[0]
		if (!first) throw new Error("Bloom is not allocated")
		return first
	}

	resize(width: number, height: number): void {
		this.disposeLevels()
		const device = this.gpu.device
		let w = Math.max(1, width >> 1)
		let h = Math.max(1, height >> 1)
		for (let level = 0; level < LEVELS; level++) {
			this.levels.push(createColorTexture(device, w, h, `bloom ${level}`))
			w = Math.max(1, w >> 1)
			h = Math.max(1, h >> 1)
		}
		this.sourceSize = [width, height]
		// The texel of each pass's source: the scene, then each level.
		const sources: [number, number][] = [[width, height]]
		for (let level = 0; level < LEVELS - 1; level++) {
			const texture = this.levels[level]
			if (texture) sources.push([texture.width, texture.height])
		}
		for (let level = LEVELS - 2; level >= 0; level--) {
			const texture = this.levels[level + 1]
			if (texture) sources.push([texture.width, texture.height])
		}
		this.buffers = sources.map(([sw, sh], index) => {
			const buffer = uniformBuffer(device, BLOOM_BYTES, `bloom ${index}`)
			device.queue.writeBuffer(buffer, 0, new Float32Array([1 / sw, 1 / sh]))
			return buffer
		})
	}

	apply(
		encoder: GPUCommandEncoder,
		scene: GPUTexture,
		background: readonly number[],
		threshold: number,
	): void {
		const device = this.gpu.device
		const first = this.levels[0]
		const prefilterBuffer = this.buffers[0]
		if (!first || !prefilterBuffer) throw new Error("Bloom is not allocated")
		const [sw, sh] = this.sourceSize
		device.queue.writeBuffer(
			prefilterBuffer,
			0,
			new Float32Array([
				1 / sw,
				1 / sh,
				threshold,
				0,
				background[0] ?? 0,
				background[1] ?? 0,
				background[2] ?? 0,
				0,
			]),
		)
		const timer = { timer: this.gpu.timer, label: "bloom" }
		const pass = (
			pipeline: GPURenderPipeline,
			source: GPUTexture,
			target: GPUTexture,
			buffer: GPUBuffer | undefined,
			load = false,
		) => {
			if (!buffer) return
			drawFullscreen(
				encoder,
				pipeline,
				bindGroup(device, pipeline, [
					source.createView(),
					this.sampler,
					{ buffer },
				]),
				target.createView(),
				{ load, timer },
			)
		}

		pass(this.prefilter, scene, first, prefilterBuffer)
		let index = 1
		for (let level = 1; level < LEVELS; level++) {
			const source = this.levels[level - 1]
			const target = this.levels[level]
			if (source && target) pass(this.down, source, target, this.buffers[index])
			index++
		}
		for (let level = LEVELS - 2; level >= 0; level--) {
			const source = this.levels[level + 1]
			const target = this.levels[level]
			if (source && target) {
				pass(this.up, source, target, this.buffers[index], true)
			}
			index++
		}
	}

	dispose(): void {
		this.disposeLevels()
	}

	private disposeLevels(): void {
		for (const level of this.levels) level.destroy()
		for (const buffer of this.buffers) buffer.destroy()
		this.levels = []
		this.buffers = []
	}
}
