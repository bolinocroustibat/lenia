/**
 * The kinds of matter, named "matter 1, 2, 3" (and 4 in some worlds; not
 * by color: every palette shows them differently), with a dot, in the
 * palette's color.
 */

/** A bracketed name in a world's text, its last digit the matter: "[matter 2]". */
const MATTER_TAG = /\[([^\]]*?([1-4]))\]/g

/** `label` and a dot before it, in matter `channel`'s color (0-based). */
export function matterSpan(channel: number, label: string): HTMLSpanElement {
	const span = document.createElement("span")
	span.className = "matter"
	// The palette's color for this matter, set on <body> by main.ts.
	span.style.color = `var(--channel-${channel})`
	span.textContent = label
	return span
}

/** Append `line` to `parent`, its "[matter N]" tags as colored matter names. */
export function appendMatterText(parent: HTMLElement, line: string): void {
	let start = 0
	for (const match of line.matchAll(MATTER_TAG)) {
		parent.append(line.slice(start, match.index))
		parent.append(matterSpan(Number(match[2]) - 1, match[1] ?? ""))
		start = match.index + match[0].length
	}
	parent.append(line.slice(start))
}
