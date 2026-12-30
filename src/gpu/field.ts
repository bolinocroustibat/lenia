/** Floats stored for each cell: red, green, blue and alpha. */
export const FIELD_CHANNELS = 4

/** Floats in an RGBA field. */
export function fieldLength(width: number, height: number): number {
	return width * height * FIELD_CHANNELS
}

/** rgba32float, readable and writable by compute passes, copyable both ways. */
export function createFieldTexture(
	device: GPUDevice,
	width: number,
	height: number,
	label: string,
): GPUTexture {
	return device.createTexture({
		label,
		size: { width, height },
		format: "rgba32float",
		usage:
			GPUTextureUsage.TEXTURE_BINDING |
			GPUTextureUsage.STORAGE_BINDING |
			GPUTextureUsage.COPY_SRC |
			GPUTextureUsage.COPY_DST,
	})
}

/**
 * Two rgba32float textures. A step reads `read` and writes `write`, then
 * `swap()` exchanges them. Row 0 is the top of the screen.
 */
export class PingPong {
	private readIndex = 0
	private readonly textures: [GPUTexture, GPUTexture]

	constructor(
		private readonly device: GPUDevice,
		readonly width: number,
		readonly height: number,
	) {
		this.textures = [
			createFieldTexture(device, width, height, "field 0"),
			createFieldTexture(device, width, height, "field 1"),
		]
	}

	get read(): GPUTexture {
		return this.textures[this.readIndex]
	}

	get write(): GPUTexture {
		return this.textures[1 - this.readIndex]
	}

	swap(): void {
		this.readIndex = 1 - this.readIndex
	}

	upload(field: Float32Array<ArrayBuffer>): void {
		const expected = fieldLength(this.width, this.height)
		if (field.length !== expected) {
			throw new Error(
				`Field length ${field.length} does not match ${this.width}×${this.height}×${FIELD_CHANNELS}`,
			)
		}
		this.device.queue.writeTexture(
			{ texture: this.read },
			field,
			{ bytesPerRow: this.width * FIELD_CHANNELS * 4 },
			{ width: this.width, height: this.height },
		)
	}

	/** Copy the current field back to the CPU, in the uploaded layout. */
	download(): Promise<Float32Array> {
		return downloadTexture(this.device, this.read, this.width, this.height)
	}

	/** The sum of each component (red, green, blue, alpha). Reads the field back. */
	async mass(): Promise<[number, number, number, number]> {
		const pixels = await this.download()
		const total: [number, number, number, number] = [0, 0, 0, 0]
		for (let index = 0; index < pixels.length; index += 4) {
			total[0] += pixels[index] ?? 0
			total[1] += pixels[index + 1] ?? 0
			total[2] += pixels[index + 2] ?? 0
			total[3] += pixels[index + 3] ?? 0
		}
		return total
	}

	dispose(): void {
		for (const texture of this.textures) texture.destroy()
	}
}

/** Copy an rgba32float texture back to the CPU, row by row. */
export async function downloadTexture(
	device: GPUDevice,
	texture: GPUTexture,
	width: number,
	height: number,
): Promise<Float32Array> {
	const rowBytes = width * FIELD_CHANNELS * 4
	const paddedRow = Math.ceil(rowBytes / 256) * 256
	const buffer = device.createBuffer({
		size: paddedRow * height,
		usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
	})
	const encoder = device.createCommandEncoder()
	encoder.copyTextureToBuffer(
		{ texture },
		{ buffer, bytesPerRow: paddedRow },
		{ width, height },
	)
	device.queue.submit([encoder.finish()])
	await buffer.mapAsync(GPUMapMode.READ)
	const padded = new Uint8Array(buffer.getMappedRange())
	const bytes = new Uint8Array(rowBytes * height)
	for (let row = 0; row < height; row++) {
		bytes.set(
			padded.subarray(row * paddedRow, row * paddedRow + rowBytes),
			row * rowBytes,
		)
	}
	buffer.unmap()
	buffer.destroy()
	return new Float32Array(bytes.buffer)
}
