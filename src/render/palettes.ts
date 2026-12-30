import type { UiKey } from "../sim/worlds"

/**
 * An ambiance is a full look: background, the color of each kind of matter,
 * and how light, glow and trails behave. Colors are written in sRGB hex and
 * blended in linear light.
 */
export interface Ambiance {
	/**
	 * Its id, and the key of its name in the `ui` words of worlds.json: an
	 * environment where bacteria live.
	 */
	name: UiKey
	background: string
	/** Color of each kind of matter (red, green, blue, alpha), the fourth only in worlds that have it. */
	colors: readonly [string, string, string, string]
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

/** Abyss: the green glow of light-making bacteria in the deep, like an old cathode-ray screen (the fourth kind glows sea green). */
export const ABYSS: Ambiance = {
	name: "abyss",
	background: "#010603",
	colors: ["#0f8f3a", "#39ff6a", "#d8ffcf", "#2fe0c0"],
	ink: 0,
	exposure: 1.4,
	core: 0.5,
	bloom: 0.8,
	bloomThreshold: 0.25,
	trail: 0.7,
	relief: 0.15,
	crisp: 0.9,
	specular: 0.05,
	iridescence: 0,
	grain: 0.04,
	vignette: 0.7,
	paper: 0,
}

/** Hot spring: the sea green, violet, pink and orange mats of bacteria around a hot spring, at night. */
export const HOT_SPRING: Ambiance = {
	...ABYSS,
	name: "hotSpring",
	background: "#03020c",
	colors: ["#1ff2a6", "#7b2cff", "#ff5fb0", "#ffb02e"],
	core: 0.3,
}

/** Lagoon: gold, coral, cream and lilac glowing over deep teal water. */
export const LAGOON: Ambiance = {
	...ABYSS,
	name: "lagoon",
	background: "#0f4652",
	colors: ["#ffb703", "#ff5d73", "#fbf3dc", "#b98cff"],
	exposure: 1.1,
	core: 0.3,
	bloom: 0.5,
	grain: 0.05,
	vignette: 0.5,
}

/** Settings shared by the palettes where matter is ink on paper. */
const INK: Omit<Ambiance, "name" | "background" | "colors"> = {
	...ABYSS,
	ink: 1,
	core: 0,
	bloom: 0,
	trail: 0.5,
	relief: 0.25,
	grain: 0.05,
	vignette: 0.35,
	paper: 0.6,
}

/** Agar: a culture in a Petri dish, Prussian blue, ochre, black and madder ink on cream. */
export const AGAR: Ambiance = {
	...INK,
	name: "agar",
	background: "#f0eadb",
	colors: ["#1d4e7a", "#c98a2b", "#1a1a1a", "#b3362b"],
}

/** Salt marsh: the pink basins of a saltern, risograph blue, pink, yellow and green on off-white. */
export const SALT_MARSH: Ambiance = {
	...INK,
	name: "saltMarsh",
	background: "#f5f1e8",
	colors: ["#0078bf", "#ff48b0", "#ffd400", "#00a95c"],
}

/** The palettes offered in the panel, the default first. */
export const PALETTES: readonly Ambiance[] = [
	LAGOON,
	ABYSS,
	HOT_SPRING,
	AGAR,
	SALT_MARSH,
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

function hexToLinear(hex: string): [number, number, number] {
	const value = Number.parseInt(hex.replace("#", ""), 16)
	const channel = (shift: number) => {
		const srgb = ((value >> shift) & 0xff) / 255
		return srgb <= 0.04045 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4
	}
	return [channel(16), channel(8), channel(0)]
}
