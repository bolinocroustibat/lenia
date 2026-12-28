/**
 * An ambiance is a full look: background, the color of each kind of matter,
 * and how light, glow and trails behave. Colors are written in sRGB hex and
 * blended in linear light.
 */
export interface Ambiance {
	name: string
	background: string
	/** Color of each channel (red, green, blue matter). */
	colors: readonly [string, string, string]
	/** 0: matter emits light over the background. 1: matter is ink that absorbs it. */
	ink: number
	/** How fast density saturates into full color. */
	exposure: number
	/** Extra white-hot glow in the densest cores (light mode). */
	core: number
	/** Bloom strength, and the brightness where it starts. */
	bloom: number
	bloomThreshold: number
	/** Share of the previous frame kept each frame (0 = no trail). */
	trail: number
	/** Volume from the density gradient. */
	relief: number
	/** 0: soft density ramp. 1: steep edges. */
	crisp: number
	specular: number
	/** Thin-film color shift on slopes. */
	iridescence: number
	grain: number
	vignette: number
	/** Paper fibers in the background. */
	paper: number
}

export const AMBIANCES: readonly Ambiance[] = [
	{
		name: "Abysses",
		background: "#02040b",
		colors: ["#2ff3e0", "#ff4fa3", "#ffc247"],
		ink: 0,
		exposure: 1.3,
		core: 0.35,
		bloom: 0.6,
		bloomThreshold: 0.3,
		trail: 0.45,
		relief: 0.45,
		crisp: 0.8,
		specular: 0.25,
		iridescence: 0.08,
		grain: 0.025,
		vignette: 0.55,
		paper: 0,
	},
	{
		name: "Encre",
		background: "#efe5d2",
		colors: ["#2e3f86", "#7a4a22", "#d23a26"],
		ink: 1,
		exposure: 1.1,
		core: 0,
		bloom: 0,
		bloomThreshold: 1,
		trail: 0.55,
		relief: 0.3,
		crisp: 0.6,
		specular: 0.04,
		iridescence: 0,
		grain: 0.035,
		vignette: 0.3,
		paper: 1,
	},
	{
		name: "Nacre",
		background: "#11131a",
		colors: ["#bcd2ff", "#ffd1e6", "#c9fff0"],
		ink: 0,
		exposure: 1.1,
		core: 0.15,
		bloom: 0.45,
		bloomThreshold: 0.35,
		trail: 0.35,
		relief: 1,
		crisp: 0.7,
		specular: 0.9,
		iridescence: 0.85,
		grain: 0.02,
		vignette: 0.5,
		paper: 0,
	},
	{
		name: "Braise",
		background: "#060203",
		colors: ["#b3160f", "#ff7a1a", "#ffe2b0"],
		ink: 0,
		exposure: 1.5,
		core: 0.6,
		bloom: 0.55,
		bloomThreshold: 0.3,
		trail: 0.45,
		relief: 0.35,
		crisp: 0.7,
		specular: 0.15,
		iridescence: 0,
		grain: 0.05,
		vignette: 0.6,
		paper: 0,
	},
]

/** Every number an ambiance hands the shaders, colors in linear light. */
export interface AmbianceUniforms {
	background: [number, number, number]
	colors: [number, number, number][]
	ink: number
	exposure: number
	core: number
	bloom: number
	bloomThreshold: number
	trail: number
	relief: number
	crisp: number
	specular: number
	iridescence: number
	grain: number
	vignette: number
	paper: number
}

export function ambianceUniforms(ambiance: Ambiance): AmbianceUniforms {
	return {
		background: hexToLinear(ambiance.background),
		colors: ambiance.colors.map(hexToLinear),
		ink: ambiance.ink,
		exposure: ambiance.exposure,
		core: ambiance.core,
		bloom: ambiance.bloom,
		bloomThreshold: ambiance.bloomThreshold,
		trail: ambiance.trail,
		relief: ambiance.relief,
		crisp: ambiance.crisp,
		specular: ambiance.specular,
		iridescence: ambiance.iridescence,
		grain: ambiance.grain,
		vignette: ambiance.vignette,
		paper: ambiance.paper,
	}
}

/** Blend two looks; t = 0 gives `from`, t = 1 gives `to`. */
export function mixAmbiances(
	from: AmbianceUniforms,
	to: AmbianceUniforms,
	t: number,
): AmbianceUniforms {
	const mix = (a: number, b: number) => a + (b - a) * t
	const mix3 = (
		a: [number, number, number],
		b: [number, number, number],
	): [number, number, number] => [
		mix(a[0], b[0]),
		mix(a[1], b[1]),
		mix(a[2], b[2]),
	]
	return {
		background: mix3(from.background, to.background),
		colors: from.colors.map((color, index) =>
			mix3(color, to.colors[index] ?? color),
		),
		ink: mix(from.ink, to.ink),
		exposure: mix(from.exposure, to.exposure),
		core: mix(from.core, to.core),
		bloom: mix(from.bloom, to.bloom),
		bloomThreshold: mix(from.bloomThreshold, to.bloomThreshold),
		trail: mix(from.trail, to.trail),
		relief: mix(from.relief, to.relief),
		crisp: mix(from.crisp, to.crisp),
		specular: mix(from.specular, to.specular),
		iridescence: mix(from.iridescence, to.iridescence),
		grain: mix(from.grain, to.grain),
		vignette: mix(from.vignette, to.vignette),
		paper: mix(from.paper, to.paper),
	}
}

function hexToLinear(hex: string): [number, number, number] {
	const value = Number.parseInt(hex.replace("#", ""), 16)
	const channel = (shift: number) => {
		const srgb = ((value >> shift) & 0xff) / 255
		return srgb <= 0.04045 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4
	}
	return [channel(16), channel(8), channel(0)]
}

/** Smooth, timed moves between ambiances, plus an optional slow drift. */
export class AmbianceDirector {
	private from: AmbianceUniforms
	private to: AmbianceUniforms
	private elapsed = 0
	private duration = 1
	private sinceChange = 0
	private index: number

	constructor(index: number) {
		this.index = index
		this.from = ambianceUniforms(AMBIANCES[index] ?? AMBIANCES[0])
		this.to = this.from
	}

	get current(): number {
		return this.index
	}

	/** Fade to another ambiance over `seconds`. */
	select(index: number, seconds = 2.5): void {
		if (index === this.index) return
		this.from = this.value()
		this.to = ambianceUniforms(AMBIANCES[index] ?? AMBIANCES[0])
		this.index = index
		this.elapsed = 0
		this.duration = seconds
		this.sinceChange = 0
	}

	/**
	 * Advance time. With drift on, move to the next ambiance every
	 * `dwell` seconds, over a long crossfade. Returns true when drift changed it.
	 */
	update(seconds: number, drift: boolean, dwell = 75): boolean {
		this.elapsed += seconds
		this.sinceChange += seconds
		if (drift && this.sinceChange > dwell) {
			this.select((this.index + 1) % AMBIANCES.length, 20)
			return true
		}
		return false
	}

	/** Show a look at once, without changing the selection (dev previews). */
	preview(ambiance: Ambiance): void {
		this.from = ambianceUniforms(ambiance)
		this.to = this.from
		this.elapsed = this.duration
	}

	value(): AmbianceUniforms {
		const t = Math.min(1, this.elapsed / this.duration)
		const eased = t * t * (3 - 2 * t)
		return mixAmbiances(this.from, this.to, eased)
	}
}
