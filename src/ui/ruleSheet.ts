import { kernelRadius, kernelWeights } from "../sim/classicCreatures"
import { generateWorld } from "../sim/genome"
import type { World } from "../sim/worlds"

/** Short names of the three kinds of matter, darkest first. */
const CHANNEL_NAMES = ["sombre", "vif", "pâle"]
/** Flow Lenia's time step (flow.ts). */
const FLOW_DT = 0.2

/** What the sheet shows: equations, global numbers, then one row per kernel. */
interface Sheet {
	title: string
	equations: string[]
	globals: string
	columns: string[]
	/** Each row: source, dest, then the column cells after "source → dest". */
	rows: { source: number; dest: number; cells: string[] }[]
}

function flowSheet(rule: number): Sheet {
	const world = generateWorld(rule)
	return {
		title: `Flow Lenia · règle ${rule}`,
		equations: [
			"U_d = Σ_k h_k · G(K_k ∗ A_s)",
			"G(u) = 2 exp(−(u − μ)² / 2σ²) − 1",
			"K(D) = Σ_i b_i exp(−(D − a_i)² / w_i),  D = distance / R",
			"F = (1 − α) ∇U − α ∇ΣA,  α = (A / θ)²",
			"A ← A déplacé de dt · F (la matière est conservée)",
		],
		globals: `θ = ${world.theta} · dt = ${FLOW_DT} · ${world.kernels.length} noyaux`,
		columns: ["R", "μ", "σ", "h", "anneaux (a, b, w)"],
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

function classicSheet(world: World): Sheet {
	if (world.rule.engine !== "classic") throw new Error("not a classic world")
	const creature = world.rule.creature
	const rule = creature.rule
	const weights = kernelWeights(rule)
	return {
		title: `Lenia classique · ${creature.species}`,
		equations: [
			"A_d ← clip(A_d + dt · Σ_k w_k · G(K_k ∗ A_s), 0, 1)",
			"G(u) = 2 · max(0, 1 − (u − μ)² / 9σ²)⁴ − 1",
			"K(D) : anneaux de hauteurs β_i, bosse (4f(1 − f))⁴ dans chacun",
		],
		globals: `R = ${rule.radius} · dt = ${rule.dt} · ${rule.kernels.length} noyau${rule.kernels.length > 1 ? "x" : ""}`,
		columns: ["R", "μ", "σ", "w", "anneaux β"],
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

function channelCell(channel: number): HTMLSpanElement {
	const span = document.createElement("span")
	span.className = "rule-channel"
	// The palette's color for this matter, set on <body> by main.ts.
	span.style.color = `var(--channel-${channel})`
	span.textContent = CHANNEL_NAMES[channel] ?? String(channel)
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

	constructor() {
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
				? flowSheet(world.rule.rule)
				: classicSheet(world)

		const close = document.createElement("button")
		close.className = "rule-close"
		close.textContent = "×"
		close.title = "Fermer (P)"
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
			link.append(channelCell(row.source), " → ", channelCell(row.dest))
			for (const cell of row.cells) tr.insertCell().textContent = cell
		})

		this.element.append(close, title, equations, globals, table)
	}
}
