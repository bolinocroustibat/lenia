import data from "../worlds.json"
import {
	AQUARIUM_REPLICATOR,
	AQUARIUM_SWARM,
	CATENOPTERYX,
	type ClassicCreature,
	COLONY,
	HYDROGEMINIUM,
} from "./classicCreatures"
import { CHANNELS, MAX_CHANNELS, randomSeed } from "./genome"

/** The deck's card for a random, never-seen rule. */
const RANDOM = -1

/** A text in every language of src/worlds.json, keyed by language code. */
export type Localized = Readonly<Record<string, string>>

/** One entry of src/worlds.json. */
interface WorldEntry {
	id: string
	engine: string
	/** Flow rule number. */
	rule?: number
	/** Kinds of matter of a Flow rule, 3 when unset. */
	channels?: number
	creature?: string
	name: Localized
	text: Localized
}

interface WorldData {
	/** Language codes; the first is the fallback. */
	languages: string[]
	unknown: { name: Localized; text: Localized }
	/** Name of each model, shown in the label beside the world's name. */
	modelLabel: { flow: Localized; classic: Localized }
	/** Word shown before a Flow rule number. */
	ruleLabel: Localized
	/** The interface's own words: panel, title, rule sheet. */
	ui: Record<UiKey, Localized>
	worlds: WorldEntry[]
}

/** Keys of the interface's words in src/worlds.json. */
export type UiKey =
	| "palette"
	| "lagoon"
	| "abyss"
	| "hotSpring"
	| "agar"
	| "saltMarsh"
	| "definition"
	| "soundOff"
	| "soundOn"
	| "soundCredit"
	| "low"
	| "medium"
	| "high"
	| "world"
	| "randomRule"
	| "newWorld"
	| "showRule"
	| "closeRule"
	| "source"
	| "ruleNumber"
	| "seed"
	| "chanCreature"
	| "kindsOfMatter"
	| "matter"
	| "flowIntro"
	| "flowIntro2"
	| "flowIntro4"
	| "classicIntro"
	| "flowPerceive"
	| "classicPerceive"
	| "perceiveText"
	| "flowJudge"
	| "flowJudgeText"
	| "flowSteer"
	| "flowSteerText"
	| "flowMove"
	| "flowMoveText"
	| "classicJudge"
	| "classicJudgeText"
	| "classicGrow"
	| "classicGrowText"
	| "perceptionsOf"
	| "perceptionOf"
	| "flowSeeks"
	| "flowSeeksSelf"
	| "classicGrows"
	| "classicGrowsSelf"

const DATA = data as WorldData

/** Languages the world names and texts are written in. */
export const LANGUAGES: readonly string[] = DATA.languages

/**
 * One parameter of a URL hash such as `#world=coral&seed=12`. Keys are
 * English whatever the language shown, so a link works for everyone.
 */
function hashParam(hash: string, key: string): string | undefined {
	return new URLSearchParams(hash.replace(/^#/, "")).get(key) ?? undefined
}

/** The language a URL hash asks for (`lang=en`), if we have it. */
export function languageFromHash(hash: string): string | undefined {
	const asked = hashParam(hash, "lang")?.toLowerCase()
	return asked && LANGUAGES.includes(asked) ? asked : undefined
}

/** The first of the browser's languages we have, else the first language. */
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

/** One of the interface's words, in `language`. */
export function uiText(key: UiKey, language: string): string {
	return localize(DATA.ui[key], language)
}

/** Classic creatures a world entry may name. */
const CREATURES: Record<string, ClassicCreature> = {
	hydrogeminium: HYDROGEMINIUM,
	"aquarium-replicator": AQUARIUM_REPLICATOR,
	"aquarium-swarm": AQUARIUM_SWARM,
	colony: COLONY,
	catenopteryx: CATENOPTERYX,
}

/** The rule a world runs: a Flow Lenia rule number, or a classic Lenia creature. */
export type WorldRule =
	| {
			engine: "flow"
			rule: number
			/** Kinds of matter: 2, 3 or 4. One rule number draws other kernels for each. */
			channels: number
	  }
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
 * The curated worlds, from src/worlds.json. Flow rules were picked from a
 * survey of rules 1 to 40: each stays in motion after 4000 steps, and
 * together they cover distinct looks. Rule 236 (Necklaces) came from a
 * second survey, of rules 41 to 400, for bodies that move; the worlds with 2
 * or 4 kinds of matter, from a third, of rules 1 to 200 with each count.
 */
export const WORLDS: readonly World[] = DATA.worlds.map((entry): World => {
	const { id, name, text } = entry
	if (entry.engine === "flow" && typeof entry.rule === "number") {
		const channels = entry.channels ?? CHANNELS
		return {
			id,
			name,
			text,
			rule: { engine: "flow", rule: entry.rule, channels },
		}
	}
	const creature =
		entry.engine === "classic" && typeof entry.creature === "string"
			? CREATURES[entry.creature]
			: undefined
	if (!creature) throw new Error(`World "${id}" has no valid rule`)
	return { id, name, text, rule: { engine: "classic", creature } }
})

/** The curated world with this Flow rule and kinds of matter, or an unnamed one. */
export function worldFromRule(rule: number, channels = CHANNELS): World {
	return (
		WORLDS.find(
			(world) =>
				world.rule.engine === "flow" &&
				world.rule.rule === rule &&
				world.rule.channels === channels,
		) ?? {
			...DATA.unknown,
			rule: { engine: "flow", rule, channels },
		}
	)
}

/**
 * A never-seen Flow rule. One time in three it has 4 kinds of matter (livelier
 * on average than the curated 3-kind worlds), one in six 2 (calmer), else 3.
 */
export function randomWorld(): World {
	const draw = Math.random()
	const channels = draw < 1 / 3 ? 4 : draw < 1 / 2 ? 2 : CHANNELS
	return worldFromRule(randomSeed(), channels)
}

/**
 * The line under a world's name, as on a museum label: its model, its rule
 * and its seed ("Flow Lenia, règle n° 236, graine 11"), with its kinds of
 * matter when there are not three ("Flow Lenia, 4 matières, règle n° 103…").
 * A classic world is named after its creature, so the line credits Bert Chan
 * instead.
 */
export function worldCartel(
	world: World,
	seed: number,
	language: string,
): string {
	const model = localize(DATA.modelLabel[world.rule.engine], language)
	const rule =
		world.rule.engine === "flow"
			? `${kindsOf(world, language)}${uiText("ruleNumber", language)} ${world.rule.rule}`
			: uiText("chanCreature", language)
	return `${model}, ${rule}, ${uiText("seed", language)} ${seed}`
}

/** "4 matières, " for a Flow world without three kinds of matter, else nothing. */
function kindsOf(world: World, language: string): string {
	if (world.rule.engine !== "flow" || world.rule.channels === CHANNELS)
		return ""
	const kinds = uiText("kindsOfMatter", language)
	return `${kinds.replace("{n}", String(world.rule.channels))}, `
}

/** Model and rule, for the console (« Flow Lenia · règle 16 »). */
export function worldCode(world: World, language: string): string {
	const model = localize(DATA.modelLabel[world.rule.engine], language)
	const rule =
		world.rule.engine === "flow"
			? `${kindsOf(world, language)}${localize(DATA.ruleLabel, language)} ${world.rule.rule}`
			: world.rule.creature.species
	return `${model} · ${rule}`
}

/**
 * URL hash for a world started from `seed`: `world=<id>` when curated, else
 * `rule=<n>` (and `matter=<n>` without three kinds of matter), then `seed=<n>`.
 */
export function worldHash(world: World, seed: number): string {
	const rule = world.id
		? `world=${world.id}`
		: world.rule.engine === "flow"
			? `rule=${world.rule.rule}${world.rule.channels === CHANNELS ? "" : `&matter=${world.rule.channels}`}`
			: ""
	return `#${rule}&seed=${seed}`
}

/** The world a URL hash names (`world=<id>`, or `rule=<n>` and maybe `matter=<n>`), if any. */
export function worldFromHash(hash: string): World | undefined {
	const named = hashParam(hash, "world")
	if (named) return WORLDS.find((world) => world.id === named)
	const rule = integer(hashParam(hash, "rule"))
	if (rule === undefined) return undefined
	const kinds = integer(hashParam(hash, "matter"))
	const channels =
		kinds !== undefined && kinds >= 2 && kinds <= MAX_CHANNELS
			? kinds
			: CHANNELS
	return worldFromRule(rule, channels)
}

/** The seed a URL hash gives for the starting matter (`seed=<n>`), if any. */
export function seedFromHash(hash: string): number | undefined {
	return integer(hashParam(hash, "seed"))
}

/** Largest rule or seed: the PRNG keeps 32 bits, so a bigger one would be another's. */
const MAX_NUMBER = 0xffffffff

/** A rule or seed from the URL; ignored when it is not one. */
function integer(text: string | undefined): number | undefined {
	if (!text || !/^\d{1,10}$/.test(text)) return undefined
	const value = Number.parseInt(text, 10)
	return value <= MAX_NUMBER ? value : undefined
}

/** True when both name the same rule. */
export function sameWorld(a: World, b: World): boolean {
	if (a.rule.engine === "flow" && b.rule.engine === "flow") {
		return a.rule.rule === b.rule.rule && a.rule.channels === b.rule.channels
	}
	return (
		a.rule.engine === "classic" &&
		b.rule.engine === "classic" &&
		a.rule.creature === b.rule.creature
	)
}

/**
 * Endless shuffled walk through the curated worlds, never repeating back to
 * back. Each round also holds one never-seen rule (randomWorld), though
 * never as the very first world of a visit.
 */
export class WorldDeck {
	private order: number[] = []
	private last = -2
	private dealt = 0

	next(): World {
		if (this.order.length === 0) {
			// RANDOM stands for the random rule; the others index WORLDS.
			this.order = [...WORLDS.map((_, index) => index), RANDOM]
			for (let i = this.order.length - 1; i > 0; i--) {
				const j = Math.floor(Math.random() * (i + 1))
				const swap = this.order[i] ?? 0
				this.order[i] = this.order[j] ?? 0
				this.order[j] = swap
			}
			const first = this.order[0]
			if (first === this.last || (this.dealt === 0 && first === RANDOM)) {
				this.order.push(this.order.shift() ?? 0)
			}
		}
		const index = this.order.shift() ?? 0
		this.last = index
		this.dealt++
		if (index === RANDOM) return randomWorld()
		return WORLDS[index] ?? worldFromRule(1)
	}
}
