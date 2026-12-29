import { kernelRadius, kernelWeights } from "../sim/classicCreatures"
import { FLOW_DT } from "../sim/flow"
import { generateWorld } from "../sim/genome"
import { type UiKey, uiText, type World, worldCode } from "../sim/worlds"

/** Short names of the three kinds of matter, darkest first. */
const CHANNEL_NAMES: readonly UiKey[] = ["dark", "bright", "pale"]

/** "15 kernels", in `language`. */
function kernelCount(count: number, language: string): string {
	return `${count} ${uiText(count > 1 ? "kernels" : "kernel", language)}`
}

/** What the sheet shows: equations, global numbers, then one row per kernel. */
interface Sheet {
	title: string
	equations: string[]
	globals: string
	columns: string[]
	/** Each row: source, dest, then the column cells after "source → dest". */
	rows: { source: number; dest: number; cells: string[] }[]
}

function flowSheet(shown: World, rule: number, language: string): Sheet {
	const world = generateWorld(rule)
	return {
		title: worldCode(shown, language),
		equations: [
			"U_d = Σ_k h_k · G(K_k ∗ A_s)",
			"G(u) = 2 exp(−(u − μ)² / 2σ²) − 1",
			"K(D) = Σ_i b_i exp(−(D − a_i)² / w_i),  D = distance / R",
			"F = (1 − α) ∇U − α ∇ΣA,  α = (A / θ)²",
			uiText("flowMove", language),
		],
		globals: `θ = ${world.theta} · dt = ${FLOW_DT} · ${kernelCount(world.kernels.length, language)}`,
		columns: ["R", "μ", "σ", "h", `${uiText("rings", language)} (a, b, w)`],
		rows: world.kernels.map((kernel) => ({
			source: kernel.source,
			dest: kernel.dest,
			cells: [
				kernel.radius.toFixed(1),
				kernel.mu.toFixed(3),
				kernel.sigma.toFixed(3),
				kernel.h.toFixed(2),
				kernel.rings
					.map(
						(ring) =>
							`${ring.a.toFixed(2)} ${ring.b.toFixed(2)} ${ring.w.toFixed(2)}`,
					)
					.join(" · "),
			],
		})),
	}
}

function classicSheet(world: World, language: string): Sheet {
	if (world.rule.engine !== "classic") throw new Error("not a classic world")
	const creature = world.rule.creature
	const rule = creature.rule
	const weights = kernelWeights(rule)
	return {
		title: worldCode(world, language),
		equations: [
			"A_d ← clip(A_d + dt · Σ_k w_k · G(K_k ∗ A_s), 0, 1)",
			"G(u) = 2 · max(0, 1 − (u − μ)² / 9σ²)⁴ − 1",
			uiText("classicKernel", language),
		],
		globals: `R = ${rule.radius} · dt = ${rule.dt} · ${kernelCount(rule.kernels.length, language)}`,
		columns: ["R", "μ", "σ", "w", `${uiText("rings", language)} β`],
		rows: rule.kernels.map((kernel, index) => ({
			source: kernel.source,
			dest: kernel.dest,
			cells: [
				kernelRadius(rule, kernel).toFixed(1),
				kernel.mu.toFixed(3),
				kernel.sigma.toFixed(4),
				(weights[index] ?? 0).toFixed(2),
				kernel.peaks.map((peak) => peak.toFixed(2)).join(" "),
			],
		})),
	}
}

function channelCell(channel: number, language: string): HTMLSpanElement {
	const span = document.createElement("span")
	span.className = "rule-channel"
	// The palette's color for this matter, set on <body> by main.ts.
	span.style.color = `var(--channel-${channel})`
	const name = CHANNEL_NAMES[channel]
	span.textContent = name ? uiText(name, language) : String(channel)
	return span
}

/**
 * A panel with the loaded rule's equations and parameters, one row per
 * kernel. Opened by clicking the model and rule label of the world's title,
 * or with P; it stays until closed.
 */
export class RuleSheet {
	private readonly element: HTMLDivElement
	private world: World | undefined
	private open = false

	constructor(private readonly language: string) {
		this.element = document.createElement("div")
		this.element.className = "rule-sheet"
		this.element.hidden = true
		document.body.appendChild(this.element)
	}

	setWorld(world: World): void {
		this.world = world
		if (this.open) this.render()
	}

	toggle(): void {
		this.open = !this.open
		this.element.hidden = !this.open
		if (this.open) this.render()
	}

	dispose(): void {
		this.element.remove()
	}

	private render(): void {
		const world = this.world
		this.element.replaceChildren()
		if (!world) return
		const sheet =
			world.rule.engine === "flow"
				? flowSheet(world, world.rule.rule, this.language)
				: classicSheet(world, this.language)

		const close = document.createElement("button")
		close.className = "rule-close"
		close.textContent = "×"
		close.title = uiText("closeRule", this.language)
		close.addEventListener("click", () => this.toggle())

		const title = document.createElement("h2")
		title.textContent = sheet.title

		const equations = document.createElement("div")
		equations.className = "rule-equations"
		for (const line of sheet.equations) {
			const p = document.createElement("p")
			p.textContent = line
			equations.append(p)
		}

		const globals = document.createElement("p")
		globals.className = "rule-globals"
		globals.textContent = sheet.globals

		const table = document.createElement("table")
		const head = table.createTHead().insertRow()
		for (const column of ["#", "source → dest", ...sheet.columns]) {
			const th = document.createElement("th")
			th.textContent = column
			head.append(th)
		}
		const body = table.createTBody()
		sheet.rows.forEach((row, index) => {
			const tr = body.insertRow()
			tr.insertCell().textContent = String(index + 1)
			const link = tr.insertCell()
			link.append(
				channelCell(row.source, this.language),
				" → ",
				channelCell(row.dest, this.language),
			)
			for (const cell of row.cells) tr.insertCell().textContent = cell
		})

		this.element.append(close, title, equations, globals, table)
	}
}
