/** Where the source code lives. */
const REPOSITORY = "https://github.com/bolinocroustibat/lenia"

/**
 * The version, as shown in the panel: the tag when the build is on it
 * ("v0.5.0"), else only the commit ("00711cd").
 */
function versionLabel(): string {
	const match = /^.+-\d+-g([0-9a-f]+)$/.exec(__VERSION__)
	if (match) return match[1]
	// No tag at all: describe --always gives the commit alone.
	if (/^[0-9a-f]+$/.test(__VERSION__)) return __VERSION__
	return __VERSION__ ? `v${__VERSION__}` : ""
}

/** The version, linking to the repository; its title without git. */
export function versionLink(title: string): HTMLAnchorElement {
	const link = document.createElement("a")
	link.className = "world-version"
	link.href = REPOSITORY
	link.target = "_blank"
	link.rel = "noopener"
	link.title = title
	link.textContent = versionLabel() || title
	return link
}
