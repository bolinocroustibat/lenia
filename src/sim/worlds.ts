import data from "../worlds.json"
import { type ClassicCreature, HYDROGEMINIUM } from "./classicCreatures"

/** A text in every language of src/worlds.json, keyed by language code. */
export type Localized = Readonly<Record<string, string>>

/** One entry of src/worlds.json. */
interface WorldEntry {
	id: string
	engine: string
	seed?: number
	creature?: string
	name: Localized
	text: Localized
}

interface WorldData {
	/** Language codes; the first is the fallback. */
	languages: string[]
	unknown: { name: Localized; text: Localized }
	worlds: WorldEntry[]
}

const DATA = data as WorldData

/** Languages the world names and texts are written in. */
export const LANGUAGES: readonly string[] = DATA.languages

/** The first of the visitor's languages we have, else the fallback. */
export function pickLanguage(preferred: readonly string[]): string {
	for (const tag of preferred) {
		const base = tag.toLowerCase().split("-")[0] ?? ""
		if (LANGUAGES.includes(base)) return base
	}
	return LANGUAGES[0] ?? "fr"
}

/** A text in one language, falling back to the first language. */
export function localize(text: Localized, language: string): string {
	return text[language] ?? text[LANGUAGES[0] ?? "fr"] ?? ""
}

/** Classic creatures a world entry may name. */
const CREATURES: Record<string, ClassicCreature> = {
	hydrogeminium: HYDROGEMINIUM,
}

/** The rule a world runs: a Flow Lenia seed, or a classic Lenia creature. */
export type WorldRule =
	| { engine: "flow"; seed: number }
	| { engine: "classic"; creature: ClassicCreature }

/** A world as the visitor meets it. */
export interface World {
	/** Set for curated worlds; kept in the URL. */
	id?: string
	name: Localized
	/** A few plain sentences: what forms, and what rule makes it. */
	text: Localized
	rule: WorldRule
}

/**
 * The curated worlds, from src/worlds.json. Flow seeds were picked from a
 * survey of seeds 1 to 40: each stays in motion after 4000 steps, and
 * together they cover distinct looks.
 */
export const WORLDS: readonly World[] = DATA.worlds.map((entry): World => {
	const { id, name, text } = entry
	if (entry.engine === "flow" && typeof entry.seed === "number") {
		return { id, name, text, rule: { engine: "flow", seed: entry.seed } }
	}
	const creature =
		entry.engine === "classic" && typeof entry.creature === "string"
			? CREATURES[entry.creature]
			: undefined
	if (!creature) throw new Error(`World "${id}" has no valid rule`)
	return { id, name, text, rule: { engine: "classic", creature } }
})

/** The curated world with this Flow seed, or an unnamed one. */
export function worldFromSeed(seed: number): World {
	return (
		WORLDS.find(
			(world) => world.rule.engine === "flow" && world.rule.seed === seed,
		) ?? {
			...DATA.unknown,
			rule: { engine: "flow", seed },
		}
	)
}

/** Short code shown beside the name: the seed, or the species. */
export function worldCode(world: World): string {
	return world.rule.engine === "flow"
		? `#${world.rule.seed}`
		: world.rule.creature.species
}

/** URL hash for a world: `monde=<id>` when curated, else `seed=<n>`. */
export function worldHash(world: World): string {
	if (world.id) return `#monde=${world.id}`
	return world.rule.engine === "flow" ? `#seed=${world.rule.seed}` : ""
}

/** The world a URL hash names, if any. Old `#seed=` links still work. */
export function worldFromHash(hash: string): World | undefined {
	const named = /monde=([\w-]+)/.exec(hash)?.[1]
	if (named) return WORLDS.find((world) => world.id === named)
	const seed = /seed=(\d+)/.exec(hash)?.[1]
	if (!seed) return undefined
	const value = Number.parseInt(seed, 10)
	return Number.isFinite(value) ? worldFromSeed(value) : undefined
}

/** True when both name the same rule. */
export function sameWorld(a: World, b: World): boolean {
	if (a.rule.engine === "flow" && b.rule.engine === "flow") {
		return a.rule.seed === b.rule.seed
	}
	return (
		a.rule.engine === "classic" &&
		b.rule.engine === "classic" &&
		a.rule.creature === b.rule.creature
	)
}

/** Endless shuffled walk through the curated worlds, never repeating back to back. */
export class WorldDeck {
	private order: number[] = []
	private last = -1

	next(): World {
		if (this.order.length === 0) {
			this.order = WORLDS.map((_, index) => index)
			for (let i = this.order.length - 1; i > 0; i--) {
				const j = Math.floor(Math.random() * (i + 1))
				const swap = this.order[i] ?? 0
				this.order[i] = this.order[j] ?? 0
				this.order[j] = swap
			}
			if (this.order.length > 1 && this.order[0] === this.last) {
				this.order.push(this.order.shift() ?? 0)
			}
		}
		const index = this.order.shift() ?? 0
		this.last = index
		return WORLDS[index] ?? worldFromSeed(1)
	}
}
