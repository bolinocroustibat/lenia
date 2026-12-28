/** Hand-picked seeds: worlds that look alive. Names are what the visitor sees. */
export interface NamedWorld {
	name: string
	seed: number
}

/**
 * Picked from a survey of seeds 1 to 40: each stays in motion after 4000
 * steps, and together they cover distinct looks.
 */
export const WORLDS: readonly NamedWorld[] = [
	{ name: "Plancton", seed: 1 },
	{ name: "Méduses", seed: 2 },
	{ name: "Mitose", seed: 8 },
	{ name: "Algues", seed: 10 },
	{ name: "Corail", seed: 16 },
	{ name: "Essaim", seed: 19 },
	{ name: "Amibes", seed: 22 },
	{ name: "Chenilles", seed: 33 },
	{ name: "Cristaux", seed: 35 },
	{ name: "Constellations", seed: 40 },
]

/** Name shown for a seed that is not in the list. */
export function worldName(seed: number): string {
	return WORLDS.find((world) => world.seed === seed)?.name ?? "Monde inconnu"
}

/** Endless shuffled walk through the curated worlds, never repeating back to back. */
export class WorldDeck {
	private order: number[] = []
	private last = -1

	next(): NamedWorld {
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
		return WORLDS[index] ?? { name: "Monde inconnu", seed: 1 }
	}
}
