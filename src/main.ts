import { Cycle } from "./cycles"
import {
	initWebGL2,
	mountCanvas,
	resizeCanvasToDisplay,
	showError,
} from "./gl/context"
import { createArtParams } from "./params"
import { Renderer } from "./render/display"
import {
	type Ambiance,
	type AmbianceUniforms,
	ambianceUniforms,
	PHOSPHORE,
} from "./render/palettes"
import { FlowSimulation, gridSizeForCanvas, type Stir } from "./sim/flow"
import { generateWorld, KERNEL_SCALE, randomSeed } from "./sim/genome"
import { WorldDeck, worldName } from "./sim/worlds"
import { mountControls } from "./ui/controls"
import { Overlay } from "./ui/overlay"
import { PointerInput } from "./ui/pointer"

/** Cells the field aims for; bigger screens get bigger cells, so the composition holds. */
const TARGET_CELLS = 70_000
/** A drag moves matter by this share of the pointer's own motion. */
const STIR_GAIN = 0.35

/** Largest factor by which a slow GPU may coarsen the cells. */
const MAX_COARSEN = 2

function cellSizeFor(
	cssWidth: number,
	cssHeight: number,
	coarsen: number,
): number {
	const size = Math.sqrt((cssWidth * cssHeight) / TARGET_CELLS)
	return Math.min(8, Math.max(3, size)) * coarsen
}

function seedFromHash(): number | undefined {
	const match = /seed=(\d+)/.exec(window.location.hash)
	if (!match?.[1]) return undefined
	const seed = Number.parseInt(match[1], 10)
	return Number.isFinite(seed) ? seed : undefined
}

function start(): void {
	const canvas = mountCanvas()

	let gl: WebGL2RenderingContext
	try {
		gl = initWebGL2(canvas)
	} catch (error) {
		canvas.remove()
		showError(error instanceof Error ? error.message : "WebGL2 init failed")
		return
	}

	const params = createArtParams()
	const sim = new FlowSimulation(gl)
	const renderer = new Renderer(gl)
	let look = ambianceUniforms(PHOSPHORE)
	const cycle = new Cycle()
	const deck = new WorldDeck()
	const pointer = new PointerInput(canvas)
	const overlay = new Overlay()
	let seed = 0
	let pendingSeed: number | undefined = seedFromHash() ?? deck.next().seed
	let sown = 0
	let stepCredit = 0
	let budget = 1
	let frameMs = 16
	/** Grows when frames stay slow even at the lowest step budget. */
	let coarsen = 1
	let slowSeconds = 0
	let lastTime = performance.now()
	let screenshotRequested = false

	const controls = mountControls(params, {
		onNewWorld: () => {
			pendingSeed = deck.next().seed
		},
	})

	function loadWorld(next: number): void {
		seed = next
		sim.setWorld(generateWorld(seed))
		sim.seed()
		renderer.clearTrails()
		stepCredit = 0
		history.replaceState(null, "", `#seed=${seed}`)
		overlay.showTitle(worldName(seed), seed)
	}

	function syncSizes(): boolean {
		resizeCanvasToDisplay(canvas)
		if (canvas.clientWidth < 1 || canvas.clientHeight < 1) return false
		renderer.resize(canvas.width, canvas.height)
		const cellSize = cellSizeFor(
			canvas.clientWidth,
			canvas.clientHeight,
			coarsen,
		)
		const grid = gridSizeForCanvas(
			canvas.clientWidth,
			canvas.clientHeight,
			cellSize,
		)
		sim.resize(grid.width, grid.height)
		return true
	}

	/** CSS pixels to cells. Row 0 of the field is the top of the screen. */
	function toCells(x: number, y: number): [number, number] {
		const rect = canvas.getBoundingClientRect()
		return [
			((x - rect.left) / rect.width) * sim.gridWidth,
			((y - rect.top) / rect.height) * sim.gridHeight,
		]
	}

	function frame(now: number): void {
		const elapsed = Math.min(0.1, (now - lastTime) / 1000)
		lastTime = now
		if (!syncSizes()) return
		if (pendingSeed !== undefined) {
			loadWorld(pendingSeed)
			pendingSeed = undefined
		}

		// Seasons: they move only while the world lives.
		if (!params.paused) cycle.advance(elapsed)
		const season = cycle.value()
		sim.densityScale = season.density

		// Visitor.
		const { taps, drag } = pointer.frame()
		for (const tap of taps) {
			const [x, y] = toCells(tap.x, tap.y)
			const amount = [0, 0, 0]
			amount[sown % 3] = 1
			sown++
			sim.sow(x, y, KERNEL_SCALE * 0.9, amount)
		}
		let stir: Stir | undefined
		if (drag) {
			const [x, y] = toCells(drag.x, drag.y)
			const scale = sim.gridWidth / canvas.clientWidth
			stir = {
				x,
				y,
				vx: drag.dx * scale * STIR_GAIN,
				vy: drag.dy * scale * STIR_GAIN,
				radius: KERNEL_SCALE * 0.8,
			}
		}

		// Simulation, with fewer steps when frames run long.
		frameMs += (elapsed * 1000 - frameMs) * 0.05
		if (frameMs > 26) budget = Math.max(0.2, budget * 0.98)
		else if (frameMs < 19) budget = Math.min(1, budget + 0.005)
		// Still slow at the floor: coarser cells (each one costs the same).
		slowSeconds = budget <= 0.2 && frameMs > 34 ? slowSeconds + elapsed : 0
		if (slowSeconds > 2 && coarsen < MAX_COARSEN) {
			coarsen = Math.min(MAX_COARSEN, coarsen * 1.25)
			slowSeconds = 0
			budget = 0.5
		}
		if (!params.paused) {
			stepCredit += params.speed * season.tempo * budget
			let steps = 0
			while (stepCredit >= 1 && steps < 6) {
				sim.step(stir)
				stepCredit -= 1
				steps++
			}
		}

		renderer.render(
			{
				texture: sim.fieldTexture,
				sampler: sim.linearSampler,
				width: sim.gridWidth,
				height: sim.gridHeight,
			},
			withDither(cycle.shape(look, season), params.dither),
			now / 1000,
		)

		if (screenshotRequested) {
			screenshotRequested = false
			canvas.toBlob((blob) => {
				if (!blob) return
				const link = document.createElement("a")
				link.href = URL.createObjectURL(blob)
				link.download = `lenia-${seed}.png`
				link.click()
				URL.revokeObjectURL(link.href)
			})
		}
	}

	function onKey(event: KeyboardEvent): void {
		if (event.metaKey || event.ctrlKey || event.altKey) return
		if (event.target instanceof HTMLInputElement) return
		const key = event.key.toLowerCase()
		if (key === " ") {
			params.paused = !params.paused
			event.preventDefault()
		} else if (key === "n") {
			pendingSeed = deck.next().seed
		} else if (key === "r") {
			pendingSeed = randomSeed()
		} else if (key === "h") {
			overlay.toggleHidden()
		} else if (key === "d") {
			params.dither = !params.dither
		} else if (key === "s") {
			screenshotRequested = true
		} else if (key === "l") {
			console.info(`seed ${seed}`)
		} else if (key === "m") {
			console.info("mass", sim.mass())
		} else {
			return
		}
		controls.refresh()
	}
	window.addEventListener("keydown", onKey)

	// A pasted link with another seed, in an open tab.
	function onHash(): void {
		const next = seedFromHash()
		if (next !== undefined && next !== seed) pendingSeed = next
	}
	window.addEventListener("hashchange", onHash)

	if (import.meta.env.DEV) {
		Object.assign(window, {
			lenia: {
				load: (next: number) => {
					pendingSeed = next
				},
				steps: (count: number) => {
					for (let i = 0; i < count; i++) sim.step(undefined)
					gl.finish()
				},
				mass: () => sim.mass(),
				sim,
				preview: (next: Ambiance) => {
					look = ambianceUniforms(next)
				},
				season: (index: number) => cycle.jump(index),
				cycle,
				params,
			},
		})
	}

	let frameId = requestAnimationFrame(function loop(now) {
		frame(now)
		frameId = requestAnimationFrame(loop)
	})

	if (import.meta.hot) {
		import.meta.hot.dispose(() => {
			cancelAnimationFrame(frameId)
			window.removeEventListener("keydown", onKey)
			window.removeEventListener("hashchange", onHash)
			controls.dispose()
			pointer.dispose()
			overlay.dispose()
			sim.dispose()
			renderer.dispose()
			canvas.remove()
		})
	}
}

start()

/** The look with its dithering turned off when the visitor asked so. */
function withDither(look: AmbianceUniforms, on: boolean): AmbianceUniforms {
	return on ? look : { ...look, dither: 0 }
}
