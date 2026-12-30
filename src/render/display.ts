import type { Gpu } from "../gpu/context"
import {
	bindGroup,
	computePipeline,
	dispatchCells,
	drawFullscreen,
	renderPipeline,
	uniformBuffer,
} from "../gpu/pipelines"
import { Bloom, COLOR_FORMAT, createColorTexture } from "./bloom"
import type { AmbianceUniforms } from "./palettes"
import {
	COMPOSITE_BYTES,
	COMPOSITE_WGSL,
	DISPLAY_FIELD_WGSL,
	SCENE_BYTES,
	SCENE_WGSL,
} from "./renderWgsl"

/** Bloom levels add up; this brings their sum back to a sane brightness. */
const BLOOM_GAIN = 0.22

export interface FieldView {
	/** rgba32float, matter in RGB. */
	texture: GPUTexture
	width: number
	height: number
}

/**
 * Field to screen: the field in half floats (so the sampler can filter it),
 * the scene (color, relief, trails) at canvas resolution, then bloom, then
 * the composite with vignette and grain.
 */
export class Renderer {
	private scenes: [GPUTexture, GPUTexture] | undefined
	private display: GPUTexture | undefined
	private width = 0
	private height = 0
	private resetTrail = true
	private readonly bloom: Bloom
	private readonly displayPipeline: GPUComputePipeline
	private readonly scenePipeline: GPURenderPipeline
	private readonly compositePipeline: GPURenderPipeline
	private readonly sceneBuffer: GPUBuffer
	private readonly compositeBuffer: GPUBuffer
	private readonly repeat: GPUSampler
	private readonly clamp: GPUSampler
	private readonly sceneData = new Float32Array(SCENE_BYTES / 4)

	constructor(private readonly gpu: Gpu) {
		const device = gpu.device
		this.repeat = device.createSampler({
			magFilter: "linear",
			minFilter: "linear",
			addressModeU: "repeat",
			addressModeV: "repeat",
		})
		this.clamp = device.createSampler({
			magFilter: "linear",
			minFilter: "linear",
		})
		this.bloom = new Bloom(gpu, this.clamp)
		this.displayPipeline = computePipeline(
			device,
			DISPLAY_FIELD_WGSL,
			"display field",
		)
		this.scenePipeline = renderPipeline(
			device,
			SCENE_WGSL,
			"scene",
			COLOR_FORMAT,
		)
		this.compositePipeline = renderPipeline(
			device,
			COMPOSITE_WGSL,
			"composite",
			gpu.format,
		)
		this.sceneBuffer = uniformBuffer(device, SCENE_BYTES, "scene")
		this.compositeBuffer = uniformBuffer(device, COMPOSITE_BYTES, "composite")
	}

	/** Match the drawing buffer size. */
	resize(width: number, height: number): void {
		if (this.scenes && width === this.width && height === this.height) return
		const device = this.gpu.device
		for (const scene of this.scenes ?? []) scene.destroy()
		this.scenes = [
			createColorTexture(device, width, height, "scene 0"),
			createColorTexture(device, width, height, "scene 1"),
		]
		this.bloom.resize(width, height)
		this.width = width
		this.height = height
		this.resetTrail = true
	}

	/** Forget the trails, for a new world. */
	clearTrails(): void {
		this.resetTrail = true
	}

	render(field: FieldView, look: AmbianceUniforms, time: number): void {
		const { device, context, timer } = this.gpu
		if (!this.scenes) throw new Error("Renderer is not sized")
		const [previous, next] = this.scenes
		const display = this.displayTexture(field)
		const encoder = device.createCommandEncoder()

		// The field in half floats.
		dispatchCells(
			encoder,
			this.displayPipeline,
			bindGroup(device, this.displayPipeline, [
				field.texture.createView(),
				display.createView(),
			]),
			field.width,
			field.height,
		)

		// Scene. The Scene struct of SCENE_WGSL.
		const scene = this.sceneData
		scene.set(look.background, 0)
		scene[3] = look.ink
		look.colors.forEach((color, index) => {
			scene.set(color, 4 + index * 4)
		})
		scene[20] = field.width
		scene[21] = field.height
		scene[22] = look.exposure
		scene[23] = look.core
		scene[24] = this.resetTrail ? 0 : look.trail
		scene[25] = look.crisp
		scene[26] = look.relief
		scene[27] = look.specular
		scene[28] = look.iridescence
		scene[29] = look.paper
		scene[30] = time
		device.queue.writeBuffer(this.sceneBuffer, 0, scene)
		drawFullscreen(
			encoder,
			this.scenePipeline,
			bindGroup(device, this.scenePipeline, [
				display.createView(),
				this.repeat,
				previous.createView(),
				this.clamp,
				{ buffer: this.sceneBuffer },
			]),
			next.createView(),
			{ timer: { timer, label: "scene" } },
		)
		this.scenes = [next, previous]
		this.resetTrail = false

		// Bloom.
		const glow = look.bloom > 0.001
		if (glow) {
			this.bloom.apply(encoder, next, look.background, look.bloomThreshold)
		}

		// Composite.
		device.queue.writeBuffer(
			this.compositeBuffer,
			0,
			new Float32Array([
				glow ? look.bloom * BLOOM_GAIN : 0,
				look.vignette,
				look.grain,
				time,
				this.width / this.height,
			]),
		)
		drawFullscreen(
			encoder,
			this.compositePipeline,
			bindGroup(device, this.compositePipeline, [
				next.createView(),
				(glow ? this.bloom.texture : next).createView(),
				this.clamp,
				{ buffer: this.compositeBuffer },
			]),
			context.getCurrentTexture().createView(),
			{ timer: { timer, label: "composite" } },
		)
		device.queue.submit([encoder.finish()])
	}

	dispose(): void {
		for (const scene of this.scenes ?? []) scene.destroy()
		this.display?.destroy()
		this.bloom.dispose()
		this.sceneBuffer.destroy()
		this.compositeBuffer.destroy()
	}

	/** The half-float copy of the field, at the field's size. */
	private displayTexture(field: FieldView): GPUTexture {
		const current = this.display
		if (
			current &&
			current.width === field.width &&
			current.height === field.height
		) {
			return current
		}
		current?.destroy()
		const texture = this.gpu.device.createTexture({
			label: "display field",
			size: { width: field.width, height: field.height },
			format: COLOR_FORMAT,
			usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
		})
		this.display = texture
		return texture
	}
}
