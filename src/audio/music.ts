/**
 * One ambient track, looped for every world: "Dark Ambient Drone" by
 * Tsorthan Grove (CC BY 4.0, credited in the panel). Browsers start sound
 * only after a gesture, so it stays off until the visitor turns it on.
 * Web Audio loops the decoded samples, with no gap at the seam: the AAC
 * file (96 kbit/s, from the author's 24-bit FLAC loop) records its encoder
 * delay, which decoders drop, so it decodes to the loop's exact length.
 */

/** The track, in public/; base "" in vite.config.ts makes paths relative. */
const TRACK_URL = "audio/dark-ambient-drone.m4a"

/** Where the credit links to. */
export const TRACK_PAGE = "https://opengameart.org/content/dark-ambient-drone"

/** Fade in and out, in seconds. */
const FADE = 2.5

/** Loudness once faded in: an ambiance, under the image. */
const VOLUME = 0.6

export class Music {
	private context: AudioContext | undefined
	private gain: GainNode | undefined
	private buffer: Promise<AudioBuffer> | undefined
	private source: AudioBufferSourceNode | undefined
	private on = false

	/**
	 * Turn the music on or off, with a fade. Call it from the visitor's
	 * gesture: the audio context can only start there.
	 */
	set(on: boolean): void {
		this.on = on
		if (on) this.start()
		else this.fadeOut()
	}

	private start(): void {
		if (!this.context) {
			this.context = new AudioContext()
			this.gain = this.context.createGain()
			this.gain.gain.value = 0
			this.gain.connect(this.context.destination)
		}
		const context = this.context
		void context.resume()
		this.buffer ??= fetch(TRACK_URL)
			.then((response) => {
				if (!response.ok) throw new Error(`${TRACK_URL}: ${response.status}`)
				return response.arrayBuffer()
			})
			.then((data) => context.decodeAudioData(data))
		this.buffer.then(
			(buffer) => {
				if (!this.on || !this.gain) return
				if (!this.source) {
					this.source = context.createBufferSource()
					this.source.buffer = buffer
					this.source.loop = true
					this.source.connect(this.gain)
					this.source.start()
				}
				this.ramp(VOLUME)
			},
			(error) => {
				console.warn("music unavailable", error)
				this.buffer = undefined
			},
		)
	}

	private fadeOut(): void {
		if (!this.context || !this.source) return
		this.ramp(0)
		const source = this.source
		const context = this.context
		window.setTimeout(() => {
			// Turned on again meanwhile: the track goes on.
			if (this.on) return
			source.stop()
			source.disconnect()
			if (this.source === source) this.source = undefined
			void context.suspend()
		}, FADE * 1000)
	}

	private ramp(target: number): void {
		if (!this.context || !this.gain) return
		const now = this.context.currentTime
		const gain = this.gain.gain
		gain.cancelScheduledValues(now)
		gain.setValueAtTime(gain.value, now)
		gain.linearRampToValueAtTime(target, now + FADE)
	}

	dispose(): void {
		this.source?.stop()
		void this.context?.close()
	}
}
