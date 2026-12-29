/** Floats stored for each cell: red, green, blue, and an unused alpha. */
export const FIELD_CHANNELS = 4

/** Cells in an RGBA field, including the unused alpha. */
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
	async download(): Promise<Float32Array> {
		const rowBytes = this.width * FIELD_CHANNELS * 4
		const paddedRow = Math.ceil(rowBytes / 256) * 256
		const buffer = this.device.createBuffer({
			size: paddedRow * this.height,
			usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
		})
		const encoder = this.device.createCommandEncoder()
		encoder.copyTextureToBuffer(
			{ texture: this.read },
			{ buffer, bytesPerRow: paddedRow },
			{ width: this.width, height: this.height },
		)
		this.device.queue.submit([encoder.finish()])
		await buffer.mapAsync(GPUMapMode.READ)
		const padded = new Uint8Array(buffer.getMappedRange())
		const bytes = new Uint8Array(rowBytes * this.height)
		for (let row = 0; row < this.height; row++) {
			bytes.set(
				padded.subarray(row * paddedRow, row * paddedRow + rowBytes),
				row * rowBytes,
			)
		}
		buffer.unmap()
		buffer.destroy()
		return new Float32Array(bytes.buffer)
	}

	/** Total matter per channel. Reads the field back. */
	async mass(): Promise<[number, number, number]> {
		const pixels = await this.download()
		const total: [number, number, number] = [0, 0, 0]
		for (let index = 0; index < pixels.length; index += 4) {
			total[0] += pixels[index] ?? 0
			total[1] += pixels[index + 1] ?? 0
			total[2] += pixels[index + 2] ?? 0
		}
		return total
	}

	dispose(): void {
		for (const texture of this.textures) texture.destroy()
	}
}
