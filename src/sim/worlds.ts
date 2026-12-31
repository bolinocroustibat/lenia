import data from "../worlds.json"
import type { CastMember } from "./classic"
import { decodeClassic, encodeClassic } from "./classicCode"
import type { ClassicGenome } from "./classicRule"
import { CHANNELS, type FlowWorld, randomGenome } from "./genome"
import {
	codeEngine,
	decodeGenome,
	encodeGenome,
	genomePrint,
} from "./genomeCode"

/** The deck's card for a random, never-seen genome. */
const RANDOM = -1

/** A text in every language of src/worlds.json, keyed by language code. */
export type Localized = Readonly<Record<string, string>>

/** One entry of src/worlds.json. */
interface WorldEntry {
	id: string
	engine: string
	/** Its genome's code (genomeCode.ts, classicCode.ts). */
	genome: string
	/** A classic creature's name in Bert Chan's catalogs. */
	species?: string
	copies?: number
	zoom?: number
	exposure?: number
	/**
	 * Other creatures of the same rule, sown beside the genome's own: each
	 * a genome code whose rule is the world's, with its pattern.
	 */
	cast?: { genome: string; copies?: number }[]
	name: Localized
	text: Localized
}

interface WorldData {
	/** Language codes; the first is the fallback. */
	languages: string[]
	/** A Flow genome that no curated world has. */
	unknown: { name: Localized; text: Localized }
	/** A classic genome that no curated world has. */
	unknownClassic: { name: Localized; text: Localized }
	/** Name of each model, shown in the label beside the world's name. */
	modelLabel: { flow: Localized; classic: Localized }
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
	| "genome"
	| "genomeCode"
	| "copy"
	| "copied"
	| "seed"
	| "afterChan"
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

/**
 * How a classic world is shown, beside its rule: not part of the genome.
 * Defaults (for a code from a link) are 1.
 */
export interface ClassicStaging {
	/** Copies of the pattern sown at the start, kept apart. */
	copies: number
	/**
	 * How many times its native size the creature shows: its rule's radius
	 * and its pattern are scaled by it, on cells of the usual size. (Bigger
	 * cells did the same for less, but looked coarse.)
	 */
	zoom: number
	/**
	 * Multiplies the ambiance's exposure. Below 1 for creatures whose matter
	 * runs dense in every channel, which would burn to white.
	 */
	exposure: number
	/** Other species of the same rule, sown beside the genome's own pattern. */
	cast: readonly CastMember[]
}

const DEFAULT_STAGING: ClassicStaging = {
	copies: 1,
	zoom: 1,
	exposure: 1,
	cast: [],
}

/**
 * The rule a world runs: a Flow Lenia genome or a classic Lenia one, with
 * its code, which names it in URLs. A curated classic world also names its
 * creature, from Bert Chan's catalogs.
 */
export type WorldRule =
	| { engine: "flow"; genome: FlowWorld; code: string }
	| {
			engine: "classic"
			genome: ClassicGenome
			code: string
			staging: ClassicStaging
			species?: string
	  }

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
 * The curated worlds, from src/worlds.json. Their Flow genomes come from
 * surveys of the rule numbers the earlier generator drew from (see
 * AGENTS.md): each stays in motion after 4000 steps.
 */
export const WORLDS: readonly World[] = DATA.worlds.map((entry): World => {
	const { id, name, text, genome: code } = entry
	if (entry.engine !== codeEngine(code)) {
		throw new Error(`World "${id}" has a genome of another model`)
	}
	if (entry.engine === "flow") {
		return {
			id,
			name,
			text,
			rule: { engine: "flow", genome: decodeGenome(code), code },
		}
	}
	const genome = decodeClassic(code)
	const staging = {
		copies: entry.copies ?? DEFAULT_STAGING.copies,
		zoom: entry.zoom ?? DEFAULT_STAGING.zoom,
		exposure: entry.exposure ?? DEFAULT_STAGING.exposure,
		cast: (entry.cast ?? []).map((member) =>
			castMember(id, genome, member.genome, member.copies ?? 1),
		),
	}
	return {
		id,
		name,
		text,
		rule: {
			engine: "classic",
			genome,
			code,
			staging,
			species: entry.species,
		},
	}
})

/** A cast member's pattern, once its code is checked to hold the world's rule. */
function castMember(
	id: string,
	world: ClassicGenome,
	code: string,
	copies: number,
): CastMember {
	const { rule, pattern } = decodeClassic(code)
	if (
		!pattern ||
		encodeClassic({ rule }) !== encodeClassic({ rule: world.rule })
	) {
		throw new Error(`World "${id}" has a cast member of another rule`)
	}
	return { pattern, copies }
}

/**
 * The curated world with this Flow genome, or an unnamed one. The genome is
 * rounded onto its code's grid first, so the world runs what its URL names.
 */
export function worldFromGenome(genome: FlowWorld): World {
	return worldFromCode(encodeGenome(genome))
}

/**
 * The curated world a genome code names, or an unnamed one, Flow or
 * classic by the code's version; throws when it is not a code.
 */
export function worldFromCode(code: string): World {
	const curated = WORLDS.find((world) => world.rule.code === code)
	if (curated) return curated
	if (codeEngine(code) === "flow") {
		const genome = decodeGenome(code)
		return { ...DATA.unknown, rule: { engine: "flow", genome, code } }
	}
	// Decoded and written again, so the URL holds the code it runs.
	const genome = decodeClassic(code)
	const exact = encodeClassic(genome)
	return (
		WORLDS.find((world) => world.rule.code === exact) ?? {
			...DATA.unknownClassic,
			rule: {
				engine: "classic",
				genome,
				code: exact,
				staging: DEFAULT_STAGING,
			},
		}
	)
}

/**
 * A never-seen Flow genome. One time in three it has 4 kinds of matter (livelier
 * on average than the curated 3-kind worlds), one in six 2 (calmer), else 3.
 */
export function randomWorld(): World {
	const draw = Math.random()
	const channels = draw < 1 / 3 ? 4 : draw < 1 / 2 ? 2 : CHANNELS
	return worldFromGenome(randomGenome(channels))
}

/**
 * The line under a world's name, as on a museum label: its model, its
 * genome's print and its seed ("Flow Lenia, génome 144618, graine 11"), with
 * its kinds of matter when there are not three ("Flow Lenia, 4 matières,
 * génome ccfffc…").
 * A curated classic world holds Bert Chan's creatures: the line ends with
 * "d’après Bert Chan", as a label credits the work one is after.
 */
export function worldCartel(
	world: World,
	seed: number,
	language: string,
): string {
	const model = localize(DATA.modelLabel[world.rule.engine], language)
	const line = `${model}, ${genomeLabel(world, language)}, ${uiText("seed", language)} ${seed}`
	return world.rule.engine === "classic" && world.rule.species
		? `${line}, ${uiText("afterChan", language)}`
		: line
}

/** "4 matières, génome ccfffc": kinds of matter when not three, then the print. */
function genomeLabel(world: World, language: string): string {
	const channels =
		world.rule.engine === "flow" ? world.rule.genome.channels : CHANNELS
	const kinds =
		channels === CHANNELS
			? ""
			: `${uiText("kindsOfMatter", language).replace("{n}", String(channels))}, `
	return `${kinds}${uiText("genome", language)} ${genomePrint(world.rule.code)}`
}

/** Model and rule, for the console (« Flow Lenia · génome 841701 »). */
export function worldCode(world: World, language: string): string {
	const model = localize(DATA.modelLabel[world.rule.engine], language)
	const rule =
		world.rule.engine === "classic" && world.rule.species
			? world.rule.species
			: genomeLabel(world, language)
	return `${model} · ${rule}`
}

/**
 * URL hash for a world started from `seed`: `lang=<code>` when given, then
 * `world=<id>` when curated, `seed=<n>` and `settings` (`&colors=…`, as
 * settingsHash writes them), and last, for any other world, its
 * `genome=<code>`: the long part, whose cut would spare the rest.
 */
export function worldHash(
	world: World,
	seed: number,
	settings = "",
	lang?: string,
): string {
	const language = lang ? `lang=${lang}&` : ""
	const named = world.id ? `world=${world.id}&` : ""
	const code = world.id ? "" : `&genome=${world.rule.code}`
	return `#${language}${named}seed=${seed}${settings}${code}`
}

/** The world a URL hash names (`world=<id>` or `genome=<code>`), if any. */
export function worldFromHash(hash: string): World | undefined {
	const named = hashParam(hash, "world")
	if (named) return WORLDS.find((world) => world.id === named)
	const code = hashParam(hash, "genome")
	if (!code) return undefined
	try {
		return worldFromCode(code)
	} catch {
		return undefined
	}
}

/** The seed a URL hash gives for the starting matter (`seed=<n>`), if any. */
export function seedFromHash(hash: string): number | undefined {
	return integer(hashParam(hash, "seed"))
}

/** Largest seed: the PRNG keeps 32 bits, so a bigger one would be another's. */
const MAX_NUMBER = 0xffffffff

/** A seed from the URL; ignored when it is not one. */
function integer(text: string | undefined): number | undefined {
	if (!text || !/^\d{1,10}$/.test(text)) return undefined
	const value = Number.parseInt(text, 10)
	return value <= MAX_NUMBER ? value : undefined
}

/** True when both name the same rule. */
export function sameWorld(a: World, b: World): boolean {
	return a.rule.code === b.rule.code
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
		return WORLDS[index] ?? randomWorld()
	}
}
