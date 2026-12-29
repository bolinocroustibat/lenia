import { GpuTimer } from "./timer"

/** The device, the canvas it draws to, and what goes with them. */
export interface Gpu {
	device: GPUDevice
	context: GPUCanvasContext
	/** Format of the canvas texture. */
	format: GPUTextureFormat
	/** GPU time per pass, when the adapter can measure it (dev only). */
	timer: GpuTimer
}

export function mountCanvas(
	parent: ParentNode = document.body,
): HTMLCanvasElement {
	const canvas = document.createElement("canvas")
	canvas.id = "canvas"
	parent.appendChild(canvas)
	return canvas
}

export async function initWebGPU(canvas: HTMLCanvasElement): Promise<Gpu> {
	if (!navigator.gpu) throw new Error("WebGPU is not available")
	const adapter = await navigator.gpu.requestAdapter({
		powerPreference: "high-performance",
	})
	if (!adapter) throw new Error("No WebGPU adapter")
	const timing = import.meta.env.DEV && adapter.features.has("timestamp-query")
	// As much workgroup memory as the adapter offers (the tiled
	// reintegration needs about 27 KiB; WebGPU guarantees 16).
	const device = await adapter.requestDevice({
		requiredFeatures: timing ? ["timestamp-query"] : [],
		requiredLimits: {
			maxComputeWorkgroupStorageSize:
				adapter.limits.maxComputeWorkgroupStorageSize,
		},
	})
	const context = canvas.getContext("webgpu")
	if (!context) throw new Error("Could not get a WebGPU canvas context")
	const format = navigator.gpu.getPreferredCanvasFormat()
	context.configure({ device, format, alphaMode: "opaque" })
	device.addEventListener("uncapturederror", (event) => {
		console.error("WebGPU:", (event as GPUUncapturedErrorEvent).error.message)
	})
	return { device, context, format, timer: new GpuTimer(device, timing) }
}

/** Match the drawing buffer to the canvas CSS size. Returns true when it changed. */
export function resizeCanvasToDisplay(canvas: HTMLCanvasElement): boolean {
	const pixelRatio = Math.min(window.devicePixelRatio || 1, 2)
	const width = Math.max(1, Math.floor(canvas.clientWidth * pixelRatio))
	const height = Math.max(1, Math.floor(canvas.clientHeight * pixelRatio))
	if (canvas.width === width && canvas.height === height) return false
	canvas.width = width
	canvas.height = height
	return true
}

export function showError(message: string): void {
	const paragraph = document.createElement("p")
	paragraph.className = "error"
	paragraph.textContent = message
	document.body.appendChild(paragraph)
}
