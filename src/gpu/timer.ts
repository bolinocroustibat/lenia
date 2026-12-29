/** Passes that can be timed in one frame. */
const MAX_PASSES = 64

/**
 * GPU time per pass, from timestamp queries. Dev only, and only once
 * `start` is called: each timed pass gets `writes(label)` as its
 * `timestampWrites`, and `flush` at the end of the frame reads them back.
 */
export class GpuTimer {
	private readonly querySet: GPUQuerySet | undefined
	private readonly resolveBuffer: GPUBuffer | undefined
	private readonly readBuffers: GPUBuffer[] = []
	private recording = false
	private labels: string[] = []
	private readonly totals = new Map<string, { ms: number; calls: number }>()

	constructor(
		private readonly device: GPUDevice,
		readonly available: boolean,
	) {
		if (!available) return
		this.querySet = device.createQuerySet({
			type: "timestamp",
			count: MAX_PASSES * 2,
		})
		this.resolveBuffer = device.createBuffer({
			size: MAX_PASSES * 2 * 8,
			usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
		})
	}

	start(): void {
		this.recording = this.available
	}

	/** Timestamp writes for one pass, or undefined when not timing. */
	writes(label: string): GPUComputePassTimestampWrites | undefined {
		if (!this.recording || !this.querySet) return undefined
		if (this.labels.length >= MAX_PASSES) return undefined
		const index = this.labels.length
		this.labels.push(label)
		return {
			querySet: this.querySet,
			beginningOfPassWriteIndex: index * 2,
			endOfPassWriteIndex: index * 2 + 1,
		}
	}

	/** Read back this frame's timestamps. Call once, after the frame's last submit. */
	flush(): void {
		const labels = this.labels
		this.labels = []
		if (labels.length === 0 || !this.querySet || !this.resolveBuffer) return
		const read =
			this.readBuffers.pop() ??
			this.device.createBuffer({
				size: MAX_PASSES * 2 * 8,
				usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
			})
		const encoder = this.device.createCommandEncoder()
		encoder.resolveQuerySet(
			this.querySet,
			0,
			labels.length * 2,
			this.resolveBuffer,
			0,
		)
		encoder.copyBufferToBuffer(
			this.resolveBuffer,
			0,
			read,
			0,
			labels.length * 2 * 8,
		)
		this.device.queue.submit([encoder.finish()])
		read.mapAsync(GPUMapMode.READ).then(
			() => {
				const times = new BigUint64Array(read.getMappedRange())
				labels.forEach((label, index) => {
					const ns = Number(
						(times[index * 2 + 1] ?? 0n) - (times[index * 2] ?? 0n),
					)
					const total = this.totals.get(label) ?? { ms: 0, calls: 0 }
					total.ms += ns / 1e6
					total.calls++
					this.totals.set(label, total)
				})
				read.unmap()
				this.readBuffers.push(read)
			},
			() => read.destroy(),
		)
	}

	/** Mean ms per call of each pass since the last call, then reset. */
	take(): Record<string, { ms: number; calls: number }> {
		const result: Record<string, { ms: number; calls: number }> = {}
		for (const [label, total] of this.totals) {
			result[label] = { ms: total.ms / total.calls, calls: total.calls }
		}
		this.totals.clear()
		return result
	}
}
