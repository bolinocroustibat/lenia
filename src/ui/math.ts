/**
 * Tiny MathML builders for the rule details' formulas: browsers set MathML
 * natively, in the system's math font. A string child becomes a number
 * (`mn`) when it is digits, a variable (`mi`, italic) when it is one letter,
 * a word (`mi`, upright) when it is several, else an operator (`mo`).
 */
const NS = "http://www.w3.org/1998/Math/MathML"

export type MathChild = string | MathMLElement

function element(tag: string, children: readonly MathChild[]): MathMLElement {
	const node = document.createElementNS(NS, tag) as MathMLElement
	node.append(...children.map(toNode))
	return node
}

function token(tag: string, text: string): MathMLElement {
	const node = document.createElementNS(NS, tag) as MathMLElement
	node.textContent = text
	return node
}

function toNode(child: MathChild): MathMLElement {
	if (typeof child !== "string") return child
	if (/^\d+$/.test(child)) return token("mn", child)
	if (/^[\p{L}]+$/u.test(child)) return token("mi", child)
	return token("mo", child)
}

export const row = (...children: MathChild[]) => element("mrow", children)

/** Parentheses around `children`; they grow with a fraction inside. */
export const paren = (...children: MathChild[]) => row("(", ...children, ")")

export const sub = (base: MathChild, index: MathChild) =>
	element("msub", [base, index])

export const sup = (base: MathChild, power: MathChild) =>
	element("msup", [base, power])

export const frac = (top: MathChild, bottom: MathChild) =>
	element("mfrac", [top, bottom])

/** Σ over `index`. */
export const sum = (index: MathChild) => element("munder", ["∑", index])

/** An upright letter (Σ for a sum over the kinds of matter, inside ∇ΣA). */
export function upright(letter: string): MathMLElement {
	const node = token("mi", letter)
	node.setAttribute("mathvariant", "normal")
	return node
}

function space(width: string): MathMLElement {
	const node = document.createElementNS(NS, "mspace") as MathMLElement
	node.setAttribute("width", width)
	return node
}

/** A function's name (exp, max, clip), then the invisible "applied to". */
export const fn = (name: string) => row(space("0.17em"), name, "\u2061")

/** dt, both letters in italic, then a thin space before what it multiplies. */
export const dt = () => row("d", "t", space("0.17em"))

/** Between a formula's parts: each part is its own line when space runs out. */
export const BREAK = Symbol("break")

/** A formula, as one `math` element per part (parts split at BREAK). */
export function formula(
	...children: (MathChild | typeof BREAK)[]
): MathMLElement[] {
	const parts: MathChild[][] = [[]]
	for (const child of children) {
		if (child === BREAK) parts.push([])
		else parts[parts.length - 1]?.push(child)
	}
	return parts.map((part) => element("math", [row(...part)]))
}
