import { execSync } from "node:child_process"
import { defineConfig } from "vite"

/** A git command's output, or "" outside a checkout (or without its tags). */
function git(args: string): string {
	try {
		return execSync(`git ${args}`, { stdio: ["ignore", "pipe", "ignore"] })
			.toString()
			.trim()
	} catch {
		return ""
	}
}

export default defineConfig({
	base: "",
	define: {
		// The version shown in the panel.
		__VERSION__: JSON.stringify(git("describe --tags --always")),
	},
})
