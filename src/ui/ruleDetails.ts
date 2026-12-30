import { kernelRadius, kernelWeights } from "../sim/classicCreatures"
import { FLOW_DT } from "../sim/flow"
import type { FlowWorld } from "../sim/genome"
import { type UiKey, uiText, type World } from "../sim/worlds"
import {
	BREAK,
	dt,
	fn,
	formula,
	frac,
	paren,
	row,
	sub,
	sum,
	sup,
	upright,
} from "./math"
import { appendMatterText, matterSpan } from "./matter"

/**
 * One step of the model: a verb that goes on the intro's sentence ("…, they:
 * perceive"), what it does in words, then its formula.
 */
interface Step {
	title: UiKey
	text: UiKey
	/** Built when the details open (MathML, see math.ts). */
	formula: () => MathMLElement[]
}

/** One perception: what it looks at, what it acts on, and its rings. */
interface Perception {
	source: number
	dest: number
	radius: number
	mu: number
	/** The other numbers, small after the sentence. */
	more: string
	/** Each ring: its place from the center (0 to 1) and its height (0 to 1). */
	rings: { at: number; height: number }[]
}

/** What the details show. */
interface Details {
	intro: UiKey
	steps: readonly Step[]
	/** The rule's own numbers, beside the perceptions' heading. */
	globals: string
	/** A perception's sentence, and the one for matter that looks at itself. */
	sentence: UiKey
	selfSentence: UiKey
	perceptions: Perception[]
}

const FLOW_STEPS: readonly Step[] = [
	{
		title: "flowPerceive",
		text: "perceiveText",
		formula: () =>
			formula(
				"K",
				paren("D"),
				"=",
				sum("i"),
				sub("b", "i"),
				fn("exp"),
				paren(
					"−",
					frac(sup(paren("D", "−", sub("a", "i")), "2"), sub("w", "i")),
				),
				BREAK,
				"D",
				"=",
				frac("distance", "R"),
			),
	},
	{
		title: "flowJudge",
		text: "flowJudgeText",
		formula: () =>
			formula(
				"U",
				"=",
				sum("k"),
				sub("h", "k"),
				"G",
				paren(sub("K", "k"), "∗", "A"),
				BREAK,
				"G",
				paren("u"),
				"=",
				"2",
				fn("exp"),
				paren(
					"−",
					frac(sup(paren("u", "−", "μ"), "2"), row("2", sup("σ", "2"))),
				),
				"−",
				"1",
			),
	},
	{
		title: "flowSteer",
		text: "flowSteerText",
		formula: () =>
			formula(
				"F",
				"=",
				paren("1", "−", "α"),
				"∇",
				"U",
				"−",
				"α",
				"∇",
				upright("Σ"),
				"A",
				BREAK,
				"α",
				"=",
				sup(paren(frac("A", "θ")), "2"),
			),
	},
	{
		title: "flowMove",
		text: "flowMoveText",
		formula: () =>
			formula("A", paren("x", "+", dt(), "F"), "←", "A", paren("x")),
	},
]

const CLASSIC_STEPS: readonly Step[] = [
	{
		title: "classicPerceive",
		text: "perceiveText",
		formula: () =>
			formula(
				"K",
				paren("D"),
				"=",
				sub("β", "i"),
				sup(paren("4", "f", paren("1", "−", "f")), "4"),
				BREAK,
				"i",
				"+",
				"f",
				"=",
				"B",
				"·",
				frac("distance", "R"),
			),
	},
	{
		title: "classicJudge",
		text: "classicJudgeText",
		formula: () =>
			formula(
				"G",
				paren("u"),
				"=",
				"2",
				fn("max"),
				sup(
					paren(
						"0",
						",",
						"1",
						"−",
						frac(sup(paren("u", "−", "μ"), "2"), row("9", sup("σ", "2"))),
					),
					"4",
				),
				"−",
				"1",
			),
	},
	{
		title: "classicGrow",
		text: "classicGrowText",
		formula: () =>
			formula(
				"A",
				"←",
				fn("clip"),
				paren(
					"A",
					"+",
					dt(),
					sum("k"),
					sub("w", "k"),
					"G",
					paren(sub("K", "k"), "∗", "A"),
					",",
					"0",
					",",
					"1",
				),
			),
	},
]

/** What the model does, said for the world's kinds of matter. */
const FLOW_INTROS: Record<number, UiKey> = {
	2: "flowIntro2",
	3: "flowIntro",
	4: "flowIntro4",
}

function flowDetails(world: FlowWorld): Details {
	return {
		intro: FLOW_INTROS[world.channels] ?? "flowIntro",
		steps: FLOW_STEPS,
		globals: `θ = ${world.theta} · dt = ${FLOW_DT}`,
		sentence: "flowSeeks",
		selfSentence: "flowSeeksSelf",
		perceptions: world.kernels.map((kernel) => ({
			source: kernel.source,
			dest: kernel.dest,
			radius: kernel.radius,
			mu: kernel.mu,
			more: `σ ${kernel.sigma.toFixed(3)} · h ${kernel.h.toFixed(2)}`,
			rings: kernel.rings.map((ring) => ({ at: ring.a, height: ring.b })),
		})),
	}
}

function classicDetails(world: World): Details {
	if (world.rule.engine !== "classic") throw new Error("not a classic world")
	const rule = world.rule.creature.rule
	const weights = kernelWeights(rule)
	return {
		intro: "classicIntro",
		steps: CLASSIC_STEPS,
		globals: `dt = ${rule.dt}`,
		sentence: "classicGrows",
		selfSentence: "classicGrowsSelf",
		perceptions: rule.kernels.map((kernel, index) => ({
			source: kernel.source,
			dest: kernel.dest,
			radius: kernelRadius(rule, kernel),
			mu: kernel.mu,
			more: `σ ${kernel.sigma.toFixed(4)} · w ${(weights[index] ?? 0).toFixed(2)}`,
			// Ring i fills [i/B, (i+1)/B), its bump highest in the middle.
			rings: kernel.peaks.map((peak, ring) => ({
				at: (ring + 0.5) / kernel.peaks.length,
				height: peak,
			})),
		})),
	}
}

const SVG = "http://www.w3.org/2000/svg"
/** Side of a perception's drawing, in CSS pixels. */
const GLYPH = 36

/**
 * A perception's rings, in the color of the matter it looks at: the widest
 * perception of the rule fills the drawing, so sizes compare.
 */
function glyph(perception: Perception, widest: number): SVGSVGElement {
	const svg = document.createElementNS(SVG, "svg")
	const half = GLYPH / 2
	svg.setAttribute("width", String(GLYPH))
	svg.setAttribute("height", String(GLYPH))
	svg.setAttribute("viewBox", `${-half} ${-half} ${GLYPH} ${GLYPH}`)
	svg.setAttribute("aria-hidden", "true")
	svg.classList.add("perception-rings")
	svg.style.color = `var(--channel-${perception.source})`
	const outer = (half - 2) * (perception.radius / widest)
	for (const ring of perception.rings) {
		const circle = document.createElementNS(SVG, "circle")
		circle.setAttribute("r", String(Math.max(1.2, ring.at * outer)))
		circle.setAttribute("fill", "none")
		circle.setAttribute("stroke", "currentColor")
		circle.setAttribute("stroke-width", "2.2")
		circle.setAttribute("opacity", String(0.2 + 0.8 * ring.height))
		svg.append(circle)
	}
	const center = document.createElementNS(SVG, "circle")
	center.setAttribute("r", "1.5")
	center.setAttribute("class", "perception-center")
	svg.append(center)
	return svg
}

/** `template` with {d}, {s}, {mu} and {R} filled, the matter in its colors. */
function sentence(
	template: string,
	perception: Perception,
	language: string,
): DocumentFragment {
	const matter = (channel: number) =>
		matterSpan(channel, `${uiText("matter", language)} ${channel + 1}`)
	const number = (value: number, digits: number) =>
		value.toLocaleString(language, { maximumFractionDigits: digits })
	const values: Record<string, Node | string> = {
		d: matter(perception.dest),
		s: matter(perception.source),
		mu: number(perception.mu, 2),
		R: number(perception.radius, 0),
	}
	const fragment = document.createDocumentFragment()
	for (const part of template.split(/(\{\w+\})/)) {
		const key = /^\{(\w+)\}$/.exec(part)?.[1]
		fragment.append((key && values[key]) || part)
	}
	return fragment
}

/** An element with a class and, if given, its text. */
function element<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	className: string,
	text?: string,
): HTMLElementTagNameMap[K] {
	const node = document.createElement(tag)
	node.className = className
	if (text !== undefined) node.textContent = text
	return node
}

/**
 * The loaded rule in two parts: the model as a few steps, each in words
 * with its formula, then each perception in a sentence beside a drawing of
 * its rings. The world panel's optional part, opened from its "How it works"
 * link or with P.
 */
export function ruleDetails(world: World, language: string): HTMLElement {
	const details =
		world.rule.engine === "flow"
			? flowDetails(world.rule.genome)
			: classicDetails(world)
	const root = element("div", "rule-details")

	const intro = element("p", "rule-intro")
	appendMatterText(intro, uiText(details.intro, language))
	root.append(intro)

	const steps = element("ol", "rule-steps")
	for (const step of details.steps) {
		const item = element("li", "rule-step")
		const formula = element("p", "rule-formula")
		formula.append(...step.formula())
		item.append(
			element("strong", "rule-step-title", uiText(step.title, language)),
			element("p", "rule-step-text", uiText(step.text, language)),
			formula,
		)
		steps.append(item)
	}
	root.append(steps)

	const count = details.perceptions.length
	const heading = element("div", "rule-perceptions-heading")
	heading.append(
		element(
			"h3",
			"",
			count > 1
				? uiText("perceptionsOf", language).replace("{n}", String(count))
				: uiText("perceptionOf", language),
		),
		element("span", "rule-numbers", details.globals),
	)
	root.append(heading)

	const widest = Math.max(...details.perceptions.map((p) => p.radius))
	const list = element("ul", "rule-perceptions")
	for (const perception of details.perceptions) {
		const item = element("li", "rule-perception")
		const words = element("p", "")
		words.append(
			sentence(
				uiText(
					perception.source === perception.dest
						? details.selfSentence
						: details.sentence,
					language,
				),
				perception,
				language,
			),
			" ",
			element("span", "rule-numbers", perception.more),
		)
		item.append(glyph(perception, widest), words)
		list.append(item)
	}
	root.append(list)
	if (world.rule.engine === "flow")
		root.append(genomeCode(world.rule.code, language))
	return root
}

/** The genome's whole code, small, with a button that copies it. */
function genomeCode(code: string, language: string): HTMLElement {
	const section = element("div", "rule-genome")
	const heading = element("div", "rule-perceptions-heading")
	const copy = element("button", "rule-copy", uiText("copy", language))
	copy.addEventListener("click", () => {
		navigator.clipboard.writeText(code).then(() => {
			copy.textContent = uiText("copied", language)
			window.setTimeout(() => {
				copy.textContent = uiText("copy", language)
			}, 1200)
		})
	})
	heading.append(element("h3", "", uiText("genomeCode", language)), copy)
	section.append(heading, element("p", "rule-code", code))
	return section
}
