import type { AmbianceUniforms } from "./render/palettes"

/**
 * A season is a mood the world passes through over minutes: how fast it
 * lives, how tightly matter packs, and how the light behaves.
 */
export interface Season {
	name: string
	/** Multiplies the simulation steps per second. Changes time only, not physics. */
	tempo: number
	/**
	 * Multiplies the world's theta, the density where matter starts to push
	 * itself apart. Above 1, matter packs into tighter bodies. Below 1, it spreads.
	 */
	density: number
	/** Multiplies how fast density saturates into color. */
	exposure: number
	/** Added to the ambiance's trail (afterglow). */
	afterglow: number
	/** Multiplies bloom. */
	bloom: number
	/** Multiplies the white-hot glow of dense cores. */
	core: number
	/** Multiplies the vignette. */
	vignette: number
}

/** The loop, in order. Each season holds, then fades into the next. */
export const SEASONS: readonly Season[] = [
	{
		// Awake: the world as its rule made it.
		name: "Éveil",
		tempo: 1,
		density: 1,
		exposure: 1,
		afterglow: 0,
		bloom: 1,
		core: 1,
		vignette: 1,
	},
	{
		// Fever: fast, spread out, burning.
		name: "Fièvre",
		tempo: 1.35,
		density: 0.85,
		exposure: 1.2,
		afterglow: -0.15,
		bloom: 1.35,
		core: 1.5,
		vignette: 0.85,
	},
	{
		// Ebb: slower, matter gathers into tight bodies.
		name: "Reflux",
		tempo: 0.85,
		density: 1.2,
		exposure: 0.95,
		afterglow: 0.08,
		bloom: 0.9,
		core: 1.1,
		vignette: 1.05,
	},
	{
		// Sleep: almost still, dim, long ghostly afterglow.
		name: "Veille",
		tempo: 0.55,
		density: 1.05,
		exposure: 0.75,
		afterglow: 0.17,
		bloom: 0.7,
		core: 0.6,
		vignette: 1.25,
	},
]

/** Seconds each season holds before it starts to fade into the next. */
const HOLD = 70
/** Seconds of crossfade between two seasons. */
const FADE = 30
/** Period of the slow breath of the light, in seconds. */
const BREATH_PERIOD = 19
const BREATH_DEPTH = 0.05
/** The afterglow never reaches 1, which would freeze the image. */
const MAX_TRAIL = 0.92

/** Moves through the seasons in a loop, on the time the world has lived. */
export class Cycle {
	private time = 0

	/** Advance by `seconds` of lived time (call only while the world runs). */
	advance(seconds: number): void {
		this.time = (this.time + seconds) % (SEASONS.length * (HOLD + FADE))
	}

	/** Jump to the start of a season (dev tuning). */
	jump(index: number): void {
		const count = SEASONS.length
		this.time = (((index % count) + count) % count) * (HOLD + FADE)
	}

	/** Index of the season being held, or faded out of. */
	get index(): number {
		return Math.floor(this.time / (HOLD + FADE))
	}

	/** The current mood: the held season, or a blend of two. */
	value(): Season {
		const into = this.time - this.index * (HOLD + FADE)
		const t = Math.max(0, (into - HOLD) / FADE)
		const eased = t * t * (3 - 2 * t)
		const from = SEASONS[this.index] ?? SEASONS[0]
		const to = SEASONS[(this.index + 1) % SEASONS.length] ?? from
		const mix = (a: number, b: number) => a + (b - a) * eased
		return {
			name: eased < 0.5 ? from.name : to.name,
			tempo: mix(from.tempo, to.tempo),
			density: mix(from.density, to.density),
			exposure: mix(from.exposure, to.exposure),
			afterglow: mix(from.afterglow, to.afterglow),
			bloom: mix(from.bloom, to.bloom),
			core: mix(from.core, to.core),
			vignette: mix(from.vignette, to.vignette),
		}
	}

	/** The ambiance as a season and the breath shape it. */
	shape(look: AmbianceUniforms, season: Season): AmbianceUniforms {
		const breath =
			1 + BREATH_DEPTH * Math.sin((2 * Math.PI * this.time) / BREATH_PERIOD)
		return {
			...look,
			exposure: look.exposure * season.exposure * breath,
			trail: Math.min(MAX_TRAIL, Math.max(0, look.trail + season.afterglow)),
			bloom: look.bloom * season.bloom,
			core: look.core * season.core,
			vignette: look.vignette * season.vignette,
		}
	}
}
