import { Music } from "./audio/music"
import { Cycle } from "./cycles"
import {
	type Gpu,
	initWebGPU,
	mountCanvas,
	resizeCanvasToDisplay,
	showError,
} from "./gpu/context"
import { downloadTexture } from "./gpu/field"
import { createArtParams, settingsFromHash, settingsHash } from "./params"
import { Renderer } from "./render/display"
import {
	type Ambiance,
	type AmbianceUniforms,
	ambianceUniforms,
	LAGOON,
	PALETTES,
} from "./render/palettes"
import { ClassicSimulation } from "./sim/classic"
import { FlowSimulation, gridSizeForCanvas } from "./sim/flow"
import {
	createRng,
	type FlowWorld,
	KERNEL_SCALE,
	randomSeed,
} from "./sim/genome"
import type { Simulation } from "./sim/simulation"
import {
	languageFromHash,
	localize,
	pickLanguage,
	randomWorld,
	sameWorld,
	seedFromHash,
	uiText,
	WORLDS,
	type World,
	WorldDeck,
	worldCartel,
	worldCode,
	worldFromCode,
	worldFromGenome,
	worldFromHash,
	worldHash,
} from "./sim/worlds"
import { createControls } from "./ui/controls"
import { Overlay } from "./ui/overlay"
import { PointerInput } from "./ui/pointer"
import { ruleDetails } from "./ui/ruleDetails"
import { soundToggle } from "./ui/sound"
import { versionLink } from "./ui/version"

/** A tap sows a blob this wide, in KERNEL_SCALE units… */
const TAP_RADIUS = 0.9
/** …a stroke, a thin trace (the same density along it as a tap's blob). */
const TRACE_RADIUS = 0.35

/** Seconds between checks that a world whose matter is not conserved still lives. */
const HEALTH_CHECK_S = 5

/** Simulation steps per frame at 60 frames a second: the pace is the same on any screen. */
const SPEED = 3
/** `SPEED` counts steps per frame at this many frames a second. */
const PACE_FPS = 60

/**
 * Most steps in one frame: the fastest pace (tempo 1.35) on a 30 Hz screen
 * needs 9.
 */
const MAX_STEPS = 12

/**
 * Frame times (ms) that steer the step budget: above SLOW_MS (under 25 frames
 * a second, too slow on any screen) steps are cut, under FAST_MS they come
 * back, and above COARSE_MS at the lowest budget the cells grow. A 30 Hz
 * screen (33 ms) is not slow.
 */
const SLOW_MS = 40
const FAST_MS = 36
const COARSE_MS = 50

/** Largest factor by which a slow GPU may coarsen the cells. */
const MAX_COARSEN = 2

function cellSizeFor(
	cssWidth: number,
	cssHeight: number,
	cells: number,
	coarsen: number,
): number {
	const size = Math.sqrt((cssWidth * cssHeight) / cells)
	return Math.min(8, Math.max(3, size)) * coarsen
}

async function start(): Promise<void> {
	const canvas = mountCanvas()

	let gpu: Gpu
	try {
		gpu = await initWebGPU(canvas)
	} catch (error) {
		canvas.remove()
		showError(error instanceof Error ? error.message : "WebGPU init failed")
		return
	}
	let disposed = false
	gpu.device.lost.then((info) => {
		if (disposed) return
		canvas.remove()
		showError(`WebGPU device lost: ${info.message}`)
	})

	/** A language the URL asks for; it then stays in the URL. */
	const askedLanguage = languageFromHash(window.location.hash)
	const language = askedLanguage ?? pickLanguage(navigator.languages)
	document.documentElement.lang = language
	// Colors and definition may come from the URL too.
	const params = {
		...createArtParams(),
		...settingsFromHash(window.location.hash),
	}
	const music = new Music()
	const flow = new FlowSimulation(gpu)
	const classic = new ClassicSimulation(gpu)
	/** The engine of the loaded world. */
	let sim: Simulation = flow
	const renderer = new Renderer(gpu)
	let look = ambianceUniforms(LAGOON)
	/** Name of the palette `look` was built from. */
	let palette = ""
	const cycle = new Cycle()
	const deck = new WorldDeck()
	const pointer = new PointerInput(canvas)
	let world: World | undefined
	/** Seed of the matter the world started from. */
	let seed = 0
	let pendingWorld: World | undefined =
		worldFromHash(window.location.hash) ?? deck.next()
	/** Seed for the next load; a fresh one is drawn when unset. */
	let pendingSeed = seedFromHash(window.location.hash)
	let sown = 0
	/** The kind of matter the stroke under way sows. */
	let strokeKind = 0
	let stepCredit = 0
	let budget = 1
	let frameMs = 16
	/**
	 * Grows when frames stay slow even at the lowest step budget, and never
	 * shrinks back during the visit: a slow GPU stays slow, and finding room
	 * for finer cells would mean trying them, then undoing it, again and again.
	 */
	let coarsen = 1
	let slowSeconds = 0
	let lastTime = performance.now()
	let screenshotRequested = false
	let healthClock = 0
	/** Counts loads, so a health check that answers late is ignored. */
	let loads = 0
	let checking = false

	const controls = createControls(
		params,
		WORLDS.map((entry) => ({
			id: entry.id ?? "",
			name: localize(entry.name, language),
		})),
		{
			onNewWorld: () => {
				pendingWorld = deck.next()
			},
			// The same world from the same seed: stretched matter would not hold.
			onDefinition: () => {
				pendingWorld = world
				pendingSeed = seed
			},
			onPickWorld: (id) => {
				pendingWorld = WORLDS.find((entry) => entry.id === id) ?? randomWorld()
			},
		},
		language,
	)
	const overlay = new Overlay(
		uiText("showRule", language),
		uiText("closeRule", language),
		controls.element,
		footEnd(
			soundToggle(params, language, (on) => music.set(on)),
			versionLink(uiText("source", language)),
		),
	)

	/** Load a world: its rule, then fresh matter from `nextSeed`. */
	function loadWorld(next: World, nextSeed: number): void {
		world = next
		loads++
		if (next.rule.engine === "flow") {
			flow.setWorld(next.rule.genome)
			sim = flow
		} else {
			classic.setGenome(next.rule.genome, next.rule.staging)
			sim = classic
		}
		syncSizes()
		sowSeed(nextSeed)
		renderer.clearTrails()
		stepCredit = 0
		showWorldTitle(next)
		controls.showWorld(next.id)
	}

	/** The world's panel: its name and text, fading out once read. */
	function showWorldTitle(shown: World): void {
		overlay.show({
			name: localize(shown.name, language),
			cartel: worldCartel(shown, seed, language),
			text: localize(shown.text, language),
			details: () => ruleDetails(shown, language),
		})
	}

	/** Switch palette; the texts name the matter in its colors. */
	function usePalette(name: string): void {
		const ambiance =
			PALETTES.find((candidate) => candidate.name === name) ?? LAGOON
		palette = name
		look = ambianceUniforms(ambiance)
		ambiance.colors.forEach((color, channel) => {
			document.body.style.setProperty(`--channel-${channel}`, color)
		})
		writeHash()
	}

	/** The look, with the loaded classic world's exposure. */
	function worldLook(shaped: AmbianceUniforms): AmbianceUniforms {
		if (world?.rule.engine !== "classic") return shaped
		return {
			...shaped,
			exposure: shaped.exposure * world.rule.staging.exposure,
		}
	}

	/** The URL: this world, its seed, the settings that are not the default. */
	function writeHash(): void {
		if (!world) return
		// Only a language the URL asked for stays in it: a shared link should
		// not force the sharer's browser language on whoever opens it.
		const hash = worldHash(world, seed, settingsHash(params), askedLanguage)
		history.replaceState(null, "", hash)
	}

	/** Fresh matter from `nextSeed`, kept in the URL so this start can be shared. */
	function sowSeed(nextSeed: number): void {
		seed = nextSeed
		sim.seed(createRng(seed))
		if (!world) return
		writeHash()
		// A world sown again (after a flood or an extinction) shows its new seed.
		overlay.setCartel(worldCartel(world, seed, language))
	}

	function syncSizes(): boolean {
		resizeCanvasToDisplay(canvas)
		if (canvas.clientWidth < 1 || canvas.clientHeight < 1) return false
		renderer.resize(canvas.width, canvas.height)
		const cellSize = cellSizeFor(
			canvas.clientWidth,
			canvas.clientHeight,
			params.cells,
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
		if (params.palette !== palette) usePalette(params.palette)
		const elapsed = Math.min(0.1, (now - lastTime) / 1000)
		lastTime = now
		if (!syncSizes()) return
		if (pendingWorld) {
			loadWorld(pendingWorld, pendingSeed ?? randomSeed())
			pendingWorld = undefined
			pendingSeed = undefined
		}

		// Seasons: they move only while the world lives.
		if (!params.paused) cycle.advance(elapsed)
		const season = cycle.value()
		sim.densityScale = season.density

		// Visitor.
		// Each tap and each stroke sows the next kind of matter in turn.
		const { taps, traces } = pointer.frame()
		const kinds = world?.rule.engine === "flow" ? world.rule.genome.channels : 3
		for (const tap of taps) {
			const [x, y] = toCells(tap.x, tap.y)
			const amount = new Array<number>(kinds).fill(0)
			amount[sown % kinds] = 1
			sown++
			sim.sow({ x, y }, { x, y }, KERNEL_SCALE * TAP_RADIUS, amount)
		}
		for (const trace of traces) {
			if (trace.start) strokeKind = sown++ % kinds
			const [x0, y0] = toCells(trace.x0, trace.y0)
			const [x1, y1] = toCells(trace.x1, trace.y1)
			const radius = KERNEL_SCALE * TRACE_RADIUS
			// A short piece adds less: overlapping pieces then lay down about
			// as much as one long one, however slowly the pointer moves.
			const length = Math.hypot(x1 - x0, y1 - y0)
			const amount = new Array<number>(kinds).fill(0)
			amount[strokeKind % kinds] = length / (length + 2 * radius)
			sim.sow({ x: x0, y: y0 }, { x: x1, y: y1 }, radius, amount)
		}

		// Simulation, with fewer steps when frames run long.
		frameMs += (elapsed * 1000 - frameMs) * 0.05
		if (frameMs > SLOW_MS) budget = Math.max(0.2, budget * 0.98)
		else if (frameMs < FAST_MS) budget = Math.min(1, budget + 0.005)
		// Still slow at the floor: coarser cells (each one costs the same).
		// The world starts over from its seed, as when the definition changes:
		// stretched matter would not hold.
		slowSeconds =
			budget <= 0.2 && frameMs > COARSE_MS ? slowSeconds + elapsed : 0
		if (slowSeconds > 2 && coarsen < MAX_COARSEN) {
			coarsen = Math.min(MAX_COARSEN, coarsen * 1.25)
			slowSeconds = 0
			budget = 0.5
			pendingWorld = world
			pendingSeed = seed
		}
		if (!params.paused) {
			// Steps per second, so the world lives as fast on any screen.
			stepCredit += SPEED * season.tempo * budget * PACE_FPS * elapsed
			let steps = 0
			while (stepCredit >= 1 && steps < MAX_STEPS) {
				sim.step()
				stepCredit -= 1
				steps++
			}
			// What a long frame could not run is dropped, not owed to the next.
			stepCredit = Math.min(stepCredit, 1)
			healthClock += elapsed
			if (healthClock > HEALTH_CHECK_S) {
				healthClock = 0
				checkHealth()
			}
		}

		renderer.render(
			{
				texture: sim.fieldTexture,
				width: sim.gridWidth,
				height: sim.gridHeight,
			},
			worldLook(cycle.shape(look, season)),
			now / 1000,
		)
		gpu.timer.flush()

		if (screenshotRequested) {
			screenshotRequested = false
			canvas.toBlob((blob) => {
				if (!blob) return
				const link = document.createElement("a")
				link.href = URL.createObjectURL(blob)
				link.download = `lenia-${world?.id ?? "world"}.png`
				link.click()
				URL.revokeObjectURL(link.href)
			})
		}
	}

	/** Sow again when the world flooded or died out; the answer comes a few frames later. */
	function checkHealth(): void {
		if (checking || !sim.needsReseed) return
		checking = true
		const load = loads
		sim.needsReseed().then(
			(reseed) => {
				checking = false
				if (reseed && load === loads && !disposed) sowSeed(randomSeed())
			},
			() => {
				checking = false
			},
		)
	}

	function onKey(event: KeyboardEvent): void {
		if (event.metaKey || event.ctrlKey || event.altKey) return
		if (
			event.target instanceof HTMLInputElement ||
			event.target instanceof HTMLSelectElement
		) {
			return
		}
		const key = event.key.toLowerCase()
		if (key === " ") {
			params.paused = !params.paused
			event.preventDefault()
		} else if (key === "n") {
			pendingWorld = deck.next()
		} else if (key === "r") {
			pendingWorld = randomWorld()
		} else if (key === "g") {
			// Same world, other starting matter.
			if (world) pendingWorld = world
		} else if (key === "p") {
			overlay.toggleDetails()
		} else if (key === "h") {
			overlay.toggleHidden()
		} else if (key === "s") {
			screenshotRequested = true
		} else if (key === "l") {
			if (world) {
				console.info(
					localize(world.name, language),
					worldCode(world, language),
					`seed ${seed}`,
				)
			}
		} else if (key === "m") {
			sim.mass().then((mass) => console.info("mass", mass))
		} else {
			return
		}
	}
	window.addEventListener("keydown", onKey)

	// A pasted link to another world, start, palette or definition, in an open tab.
	function onHash(): void {
		const next = worldFromHash(window.location.hash)
		const nextSeed = seedFromHash(window.location.hash)
		if (!next) return
		const settings = {
			...createArtParams(),
			...settingsFromHash(window.location.hash),
		}
		const redefined = settings.cells !== params.cells
		params.palette = settings.palette
		params.cells = settings.cells
		controls.showSettings()
		if (!redefined && world && sameWorld(next, world) && nextSeed === seed) {
			writeHash()
			return
		}
		pendingWorld = next
		pendingSeed = nextSeed
	}
	window.addEventListener("hashchange", onHash)

	if (import.meta.env.DEV) {
		Object.assign(window, {
			lenia: {
				/** A curated world id, a genome code (Flow or classic), or a FlowWorld. */
				load: (next: string | FlowWorld, nextSeed?: number) => {
					pendingWorld =
						typeof next !== "string"
							? worldFromGenome(next)
							: (WORLDS.find((entry) => entry.id === next) ??
								worldFromCode(next))
					pendingSeed = nextSeed
				},
				/**
				 * For culture/'s parity test: the loaded world (Flow or classic)
				 * on its own `size` × `size` grid, sown from `dumpSeed`, then
				 * `count` steps later. A classic world gets one copy of its
				 * pattern at zoom 1, as a link opens it. Fields are base64
				 * rgba32float, row by row.
				 */
				dump: async (count: number, dumpSeed = 11, size = 64) => {
					if (!world) throw new Error("no world loaded")
					const rule = world.rule
					let probe: FlowSimulation | ClassicSimulation
					if (rule.engine === "flow") {
						const flowProbe = new FlowSimulation(gpu)
						flowProbe.resize(size, size)
						flowProbe.setWorld(rule.genome)
						probe = flowProbe
					} else {
						const classicProbe = new ClassicSimulation(gpu)
						classicProbe.resize(size, size)
						classicProbe.setGenome(rule.genome, { copies: 1, zoom: 1 })
						probe = classicProbe
					}
					probe.seed(createRng(dumpSeed))
					const read = async () => {
						const field = await downloadTexture(
							gpu.device,
							probe.fieldTexture,
							size,
							size,
						)
						const bytes = new Uint8Array(
							field.buffer,
							field.byteOffset,
							field.byteLength,
						)
						let text = ""
						for (const byte of bytes) text += String.fromCharCode(byte)
						return btoa(text)
					}
					const field0 = await read()
					for (let i = 0; i < count; i++) probe.step()
					const fieldN = await read()
					probe.dispose()
					return {
						code: rule.code,
						seed: dumpSeed,
						steps: count,
						field0,
						fieldN,
					}
				},
				steps: async (count: number) => {
					for (let i = 0; i < count; i++) sim.step()
					await gpu.device.queue.onSubmittedWorkDone()
				},
				mass: () => sim.mass(),
				/** The field, RGBA floats row by row (row 0 at the top). */
				field: () =>
					downloadTexture(
						gpu.device,
						sim.fieldTexture,
						sim.gridWidth,
						sim.gridHeight,
					),
				/** GPU ms per pass since the last call; the first call starts timing. */
				timings: () => {
					gpu.timer.start()
					return gpu.timer.take()
				},
				gpu,
				get grid() {
					return [sim.gridWidth, sim.gridHeight]
				},
				get sim() {
					return sim
				},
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
			pointer.dispose()
			overlay.dispose()
			flow.dispose()
			classic.dispose()
			music.dispose()
			renderer.dispose()
			disposed = true
			gpu.device.destroy()
			canvas.remove()
		})
	}
}

start()

/** The right of the panel's foot: the music's switch, then the version. */
function footEnd(...parts: HTMLElement[]): HTMLElement {
	const end = document.createElement("span")
	end.className = "world-foot-end"
	end.append(...parts)
	return end
}
