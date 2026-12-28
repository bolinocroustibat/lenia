/** A texture with its own framebuffer: a place to render to, then read from. */
export interface RenderTarget {
	texture: WebGLTexture
	framebuffer: WebGLFramebuffer
	width: number
	height: number
}

export interface TargetFormat {
	internalFormat: number
	type: number
	filter: number
}

/** 32-bit floats, nearest: for simulation data. */
export function floatFormat(gl: WebGL2RenderingContext): TargetFormat {
	return { internalFormat: gl.RGBA32F, type: gl.FLOAT, filter: gl.NEAREST }
}

/** 16-bit floats, linear: for images, glow and trails. */
export function colorFormat(gl: WebGL2RenderingContext): TargetFormat {
	return { internalFormat: gl.RGBA16F, type: gl.HALF_FLOAT, filter: gl.LINEAR }
}

export function createTexture(
	gl: WebGL2RenderingContext,
	width: number,
	height: number,
	format: TargetFormat,
): WebGLTexture {
	const texture = gl.createTexture()
	if (!texture) throw new Error("Could not create texture")
	gl.bindTexture(gl.TEXTURE_2D, texture)
	gl.texImage2D(
		gl.TEXTURE_2D,
		0,
		format.internalFormat,
		width,
		height,
		0,
		gl.RGBA,
		format.type,
		null,
	)
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, format.filter)
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, format.filter)
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
	gl.bindTexture(gl.TEXTURE_2D, null)
	return texture
}

/** One framebuffer writing to every texture, in attachment order. */
export function createFramebuffer(
	gl: WebGL2RenderingContext,
	textures: readonly WebGLTexture[],
): WebGLFramebuffer {
	const framebuffer = gl.createFramebuffer()
	if (!framebuffer) throw new Error("Could not create framebuffer")
	gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer)
	const attachments = textures.map((texture, index) => {
		const attachment = gl.COLOR_ATTACHMENT0 + index
		gl.framebufferTexture2D(
			gl.FRAMEBUFFER,
			attachment,
			gl.TEXTURE_2D,
			texture,
			0,
		)
		return attachment
	})
	gl.drawBuffers(attachments)
	const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER)
	gl.bindFramebuffer(gl.FRAMEBUFFER, null)
	if (status !== gl.FRAMEBUFFER_COMPLETE) {
		throw new Error(`Framebuffer incomplete (0x${status.toString(16)})`)
	}
	return framebuffer
}

export function createRenderTarget(
	gl: WebGL2RenderingContext,
	width: number,
	height: number,
	format: TargetFormat,
): RenderTarget {
	const texture = createTexture(gl, width, height, format)
	const framebuffer = createFramebuffer(gl, [texture])
	return { texture, framebuffer, width, height }
}

export function disposeTarget(
	gl: WebGL2RenderingContext,
	target: RenderTarget,
): void {
	gl.deleteFramebuffer(target.framebuffer)
	gl.deleteTexture(target.texture)
}

/** Bind a texture on a unit with an explicit sampler (or the texture's own when null). */
export function bindTexture(
	gl: WebGL2RenderingContext,
	unit: number,
	texture: WebGLTexture,
	sampler: WebGLSampler | null = null,
): void {
	gl.activeTexture(gl.TEXTURE0 + unit)
	gl.bindTexture(gl.TEXTURE_2D, texture)
	gl.bindSampler(unit, sampler)
}
