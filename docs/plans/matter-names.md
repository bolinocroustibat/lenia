# Plan: names of the kinds of matter

Status: idea, not started.

## Intent

The world texts and the rule sheet name the three kinds of matter by color:
"vert sombre, vert vif, vert pâle" / "dark, bright and pale green". Those
colors are Phosphore's. The default palette, Lagune, shows them gold, coral
pink and cream, and the others differ again, so the texts tell the visitor to
watch for colors they do not see.

## What exists already

- Every text of [src/worlds.json](../../src/worlds.json) names the matter
  by its green, in every language (the first line, shared by a model's
  worlds, and the rule and "watch for" lines).
- The rule sheet ([src/ui/ruleSheet.ts](../../src/ui/ruleSheet.ts)) names
  them with the `ui` words `dark`, `bright`, `pale`, in the palette's color
  (`--channel-0..2`, set on `<body>` by `main.ts`).

## Two ways

1. **Names without color**: matter 1, 2 and 3 (or names that are not
   colors). Simple and true for every palette; the texts lose some of
   their picture.
2. **Names from the palette**: each palette gives its three color names in
   every language, and the texts hold a placeholder (`{0}`, `{1}`, `{2}`)
   filled with them. True and vivid, but every text needs rewriting with
   placeholders, and the grammar (agreement, "le vif" as a short form)
   must work for any name.

## Costs and risks

Either way every world text is rewritten, in both languages. The second way
also adds names to each palette and a small template step where texts are
shown (overlay, rule sheet).
