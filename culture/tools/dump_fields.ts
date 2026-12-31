/**
 * Writes culture/tests/fixtures/fields/<world>.json.gz: a few worlds run by
 * the piece's WebGPU engine on a 64 × 64 grid, for culture's step parity
 * test (tests/test_step.py). `bun culture/tools/dump_fields.ts`, from the
 * repository's root; run it again when a shader or a world it lists changes.
 *
 * It starts the Vite dev server and a headless Chrome with WebGPU, driven
 * over the DevTools protocol (no dependency): Chrome for Testing from
 * Playwright's cache (`bunx playwright install chromium`), or the browser
 * named by $CHROME. Each world is opened from its code, as a link opens it,
 * then `lenia.dump()` gives its start, the field one step later and 100
 * steps later.
 */
import {
	mkdirSync,
	mkdtempSync,
	readdirSync,
	rmSync,
	writeFileSync,
} from "node:fs"
import { homedir, tmpdir } from "node:os"
import { join } from "node:path"
import { gzipSync } from "bun"
import worlds from "../../src/worlds.json"

const WORLDS = ["pollen", "necklaces", "strangers", "colony", "menagerie/2"]
const SEED = 11
const SIZE = 64
const PORT = 5199
const OUT = new URL("../tests/fixtures/fields/", import.meta.url).pathname

function codeOf(id: string): string {
	const [name, member] = id.split("/")
	const world = worlds.worlds.find((entry) => entry.id === name)
	if (!world) throw new Error(`no world ${name}`)
	if (member === undefined) return world.genome
	const cast = "cast" in world ? (world.cast ?? []) : []
	const code = cast[Number(member) - 1]?.genome
	if (!code) throw new Error(`no member ${id}`)
	return code
}

function chromePath(): string {
	if (process.env.CHROME) return process.env.CHROME
	const cache = join(homedir(), "Library/Caches/ms-playwright")
	const builds = readdirSync(cache)
		.filter((name) => /^chromium-\d+$/.test(name))
		.sort()
	const build = builds.at(-1)
	if (!build) throw new Error("no Chromium in Playwright's cache: set $CHROME")
	const app =
		"Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
	return join(cache, build, "chrome-mac-arm64", app)
}

async function waitFor<T>(what: string, attempt: () => Promise<T | undefined>) {
	for (let tries = 0; tries < 300; tries++) {
		const value = await attempt().catch(() => undefined)
		if (value !== undefined) return value
		await Bun.sleep(100)
	}
	throw new Error(`timed out waiting for ${what}`)
}

/** A DevTools reply: a result, or an error. */
interface Reply {
	id: number
	result?: Record<string, unknown>
	error?: { message: string }
}

/** Runtime.evaluate's result. */
interface Evaluated {
	result: { value?: unknown }
	exceptionDetails?: { exception?: { description?: string } }
}

/** What lenia.dump() returns, its fields in base64. */
interface Dump {
	code: string
	field0: string
	fieldN: string
}

/** A DevTools connection to one page. */
class Page {
	private next = 1
	private readonly pending = new Map<number, (message: Reply) => void>()

	private constructor(private readonly socket: WebSocket) {
		socket.addEventListener("message", (event) => {
			const message: Reply = JSON.parse(String(event.data))
			this.pending.get(message.id)?.(message)
			this.pending.delete(message.id)
		})
	}

	static async open(port: number): Promise<Page> {
		const target = await fetch(
			`http://127.0.0.1:${port}/json/new?about:blank`,
			{
				method: "PUT",
			},
		).then((response) => response.json())
		const socket = new WebSocket(target.webSocketDebuggerUrl)
		await new Promise((resolve) => socket.addEventListener("open", resolve))
		return new Page(socket)
	}

	send(method: string, params: object = {}): Promise<unknown> {
		const id = this.next++
		this.socket.send(JSON.stringify({ id, method, params }))
		return new Promise((resolve, reject) =>
			this.pending.set(id, (message) =>
				message.error
					? reject(new Error(message.error.message))
					: resolve(message.result),
			),
		)
	}

	/** An expression's value, awaited in the page. */
	async evaluate<T>(expression: string): Promise<T> {
		const result = (await this.send("Runtime.evaluate", {
			expression,
			awaitPromise: true,
			returnByValue: true,
		})) as Evaluated
		if (result.exceptionDetails) {
			throw new Error(result.exceptionDetails.exception?.description ?? "error")
		}
		return result.result.value as T
	}

	close(): void {
		this.socket.close()
	}
}

const vite = Bun.spawn(
	["bunx", "--bun", "vite", "--port", String(PORT), "--strictPort"],
	{ stdout: "ignore", stderr: "inherit" },
)
const profile = mkdtempSync(join(tmpdir(), "lenia-dump-"))
const chrome = Bun.spawn(
	[
		chromePath(),
		"--headless=new",
		"--enable-unsafe-webgpu",
		"--remote-debugging-port=0",
		`--user-data-dir=${profile}`,
		"--no-first-run",
		"--window-size=800,600",
	],
	{ stdout: "ignore", stderr: "pipe" },
)

try {
	const devtools = await waitFor("Chrome", async () => {
		const port = await Bun.file(join(profile, "DevToolsActivePort")).text()
		return Number(port.split("\n")[0]) || undefined
	})
	await waitFor("Vite", () =>
		fetch(`http://localhost:${PORT}/`).then((r) => (r.ok ? true : undefined)),
	)
	mkdirSync(OUT, { recursive: true })
	for (const id of WORLDS) {
		const code = codeOf(id)
		const page = await Page.open(devtools)
		await page.send("Page.navigate", {
			url: `http://localhost:${PORT}/#seed=${SEED}&genome=${code}`,
		})
		const dump = (steps: number) =>
			`window.lenia.dump(${steps}, ${SEED}, ${SIZE})`
		const one = await waitFor(`${id} to load`, () =>
			page.evaluate<Dump>(dump(1)),
		)
		const hundred = await page.evaluate<Dump>(dump(100))
		if (id === WORLDS[0]) {
			const adapter = await page.evaluate<string>(
				"navigator.gpu.requestAdapter().then((a) => a.info.vendor + ' ' + a.info.architecture)",
			)
			console.log(`WebGPU adapter: ${adapter}`)
		}
		page.close()
		if (one.code !== code || one.field0 !== hundred.field0) {
			throw new Error(`${id}: not the world asked, or not the same start`)
		}
		const fixture = {
			id,
			code,
			seed: SEED,
			size: SIZE,
			field0: one.field0,
			field1: one.fieldN,
			field100: hundred.fieldN,
		}
		const file = join(OUT, `${id.replace("/", "-")}.json.gz`)
		writeFileSync(file, gzipSync(JSON.stringify(fixture)))
		console.log(`${id}: written to ${file}`)
	}
} finally {
	chrome.kill()
	vite.kill()
	await chrome.exited
	rmSync(profile, { recursive: true, force: true })
}
