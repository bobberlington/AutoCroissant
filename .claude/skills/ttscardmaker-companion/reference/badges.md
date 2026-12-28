# ttscardmaker-companion: badges

Part of `ttscardmaker-companion`; index and scope: `../SKILL.md`.

### 1.2 Timing-tag badges (1140 since 2026-12-28, `(P)` last; 1139 since 2026-11-03; the first 341: the first 70 + the cards' 270 + `(Action)`)

**Badges are part of the font going forward** (the user adopted them on 2026-10-19). `badge_tags()` in
build_stoogedings.py defines two vocabularies and one extra tag:
- **The first 70:** the tags of the old Photoshop page "02 Abbreviations" (`MDW/Old Rules/`), 10 fixed tags plus 6
  patterns × 10 values of n (1–9 and X). All keep their badges. `nPT`, `EnT`, `FTEnT`, `nPGT`, `EnGT` were replaced on
  the cards on 2026-10-21, and the rules show them only in ch 23's conversion table (`23-timing-tags.md`); the rest are current.
- **Cards (2026-10-21), 270:** the team's cooldown update (TTSCardMaker df02b3b..7cb4c86; tags and counts in
  impossibility-simulator-rules §3). `nCD`, `nGCD`, `nU` over the same 10 values of n = 30, plus `a/bCD` and `a/bGCD`
  with a in -1, 0–9, X (12) and b in 1–9, X (10) = 240. The a/b range covers every two-number tag on the cards:
  `(1/2CD)` (15 PSDs) and `(-1/1GCD)` (The Temple of Ahn'Qiraj).
- **`(Action)`, 1 (owner decision 2026-10-22):** on 28 cards. Any case draws it (below); `(Actions)` stays text.
  Not a timing tag, so it has its own grey `neutral` group; label "Action" in mixed case, 3130 units wide
  (about the width of `badge_ENDGT`, 3116), readable at that width.

Size of the 340 (committed in TTSCardMaker 8ec1b92, 2026-10-21): 340 `badge_*` glyphs, 522 SVG documents,
5,721,356 bytes ("5.7 MB") vs 5,136,060 with 70 badges (+585,296 bytes, +11.4%), build about 15 s. The /tmp trial
before it was 6,021,116 bytes; the shipped build rounds SVG path numbers to 0.1 unit (`num()`), which saves 300 KB.
That is not unreasonable, so the a/b range was not narrowed. Widest badges (1000 units per em): `badge_m1_1GCD`…`badge_m1_9GCD`
4133, `badge_X_XGCD` 3575; widest old one `badge_ENDGT` 3116. Wider, as expected, not a defect.
With `(Action)` (TTSCardMaker f6ce500, 2026-10-22): 341 badges, 523 SVG documents, 5,723,428 bytes (+2,072), cmap and
icon codepoints unchanged, rebuild byte-identical.

**Any letter case (owner request 2026-10-22, TTSCardMaker branch work/badges-any-case):** every tag also matches in
any case and draws the same badge: `(action)` and `(ACTION)` are (Action), `(1cd)` is (1CD), `(-1/xGcD)` is (-1/XGCD).
The text stays as typed. A CASE lookup (chaining contextual) runs just before BADGES in `liga` and `rlig`. It has one
rule per tag from `badge_tags()`: `(`, then each letter as `[own case, other case]`, then `)`. Each letter goes through
FOLD_UP or FOLD_LOW (single substitutions, applied only from CASE) into the tag's own case, and BADGES then forms the
ligature as before. A rule matches only a whole `(tag)`, so other text in parentheses is never re-cased, and an
exact-case tag goes through unchanged. Each rule is its own subtable (`subtable;`), so it is Format 3 like MARK's;
left alone, feaLib would merge them into one Format 2. The build asserts that no two tags differ only in case.
Size: 5,736,204 bytes (+12,776). GSUB grew from 49,724 to 62,498 bytes; every other table is byte-identical, glyphs,
SVG, cmap and name included.
Proof, 2026-10-22, offline on the built font (scripts in /tmp/anycase-work, scratch):
- HarfBuzz: 341 tags × every letter-case combination = 2530 spellings, each under default features, `liga` off and
  `rlig` off, all shape to their canonical badge glyph with its advance. The 341 canonical tags shape byte-identically
  to the committed font. 17,739 non-tags (every spelling without one paren, with a `z` or a space added, in `[ ]`)
  draw no badge and shape as before.
- Every ability, note and name in stats.pkl (1616 texts), plus `Card Edits.json`, shapes exactly as before except
  A P E X P R E D A T O R's ability. Its `(action)` is the only other-case tag on today's cards.
- CoreText (a Swift tool loads the file, no install): the same 2530/2530, 12,670 near misses unchanged.
- Non-ASCII letters that Unicode folds to a tag (`(oſ)`, `(Actıon)`, `(Actİon)`) draw no badge: the case folding is ASCII only.
- Short tags in prose: any case now badges `(os)`, `(od)`, `(Os)`, `(xu)`, `(e1t)`, `(1u)` and the like wherever they are
  typed, as asked. None occur in today's cards or rulebook text; keep it in mind when writing card text.
- Photoshop: **not confirmed yet** (another workflow owned Photoshop). Run `~/Documents/Tools/psd-research/std/case_badge_check.jsx`
  with the new font installed and Photoshop restarted. It writes `case_badge_check.log` and `.png` next to itself.
  A CoreText simulation of its rules passes on the new font and fails exactly the other-case rows on the old one.
  If those rows FAIL in Photoshop, Photoshop ignores CASE: apply `std/case_canonical_tag_fallback.patch`. The walk
  then writes the tag in its badge's case, which changes the card's text (a PSD + database edit).

Website: `tagInfo(typed)` returns `{tag, ...}` with `tag` in the canonical case (`canon`: upper case, or the `FIXED` key
for Action). `badgeHtml` labels and tips the badge with it, and the Stats page counts under it. The walk: still
exact-case until `std/case_insensitive_tag.patch` is applied (not applied on 2026-10-22, while std-batch2 was running).
Its header lists the driver lines a later pass needs (`std_driver.py` TAG and `badge_adv`, `std_card.jsx` STD_TAG).

Glyph names: `badge_` + the tag with `/` → `_` and `-` → `m` (`badge_1_2CD`, `badge_m1_1GCD`; `badge_glyph()`).
The label draws `-` as a real minus sign U+2212 (`BADGE_LABEL`); the website does the same. `(OPT)` (Bobberlington, Michael) is in neither vocabulary
and stays text.

The colors are the rulebook's groups (`BADGE_GROUPS`, ch 23's first panel). The cooldowns sit beside the old
tags they replaced; `nU` (which replaced the n of `nPT`/`nPGT` on some cards) sits beside `nPG`, the other counted
tag, in the trigger group (orchestrator decision 2026-10-21; the owner may revise):

| Group (color) | The first 70 (old: `nPT`, `EnT`, `FTEnT`, `nPGT`, `EnGT`) | Cards' tags (2026-10-21) |
|---|---|---|
| turn, on your turn (blue `#4f86f7`→`#2563eb`) | `OYT`, `nPT`, `EnT`, `FTEnT` | `nCD`, `a/bCD` |
| any, at any time (purple `#9f67ff`→`#7c3aed`) | `AAT`, `nPGT`, `EnGT` | `nGCD`, `a/bGCD` |
| forced (red `#ef5050`→`#dc2626`) | `BOT`, `ENDT`, `BOGT`, `ENDGT` | `P` (perpetual, 2026-12-28) |
| trigger, per game, uses and triggers (orange `#e08a1e`→`#b45309`) | `OFS`, `OS`, `OD`, `WOF`, `nPG` | `nU` |
| neutral, not a timing tag (slate grey `#64748b`→`#475569`) | — | `Action` |

Grey for `(Action)` because it says what kind of ability it is, not when it can be used: a fifth hue would read as a
fifth time frame, and grey stays clear of the four group colors (white label contrast about 7.6:1 on `#475569`).

Website tooltips (`tagInfo()` in text.js) are ch 23's table: the tag's own row, or its X family's (`XCD` for (2CD)):
(2CD) "Cooldown: needs 2 turns of charge", (1GCD) "Global cooldown: needs 1 turn of charge", (1/2CD) "Cooldown: starts
with 1 of 2 turns of charge", (2U) "2 uses per full charge". Pairs ch 23 doesn't list keep the literal fallback: (0/3CD) "Cooldown: 0 turns, then 3", (2/3GCD) "Global
cooldown: 2 global turns, then 3". Old tags are prefixed "Old system: " ("Old system: Now (1CD)").
`(Action)`'s tooltip is "Costs the creature's action", under "Other tags" (`GROUP_NAMES.neutral`).

**Wider range (owner 2026-11-03: "(-2/1CD) and other variants"):** after the 341, `badge_tags()` adds n 1-20 or X
for nCD, nGCD, nU, nPG, and a/bCD, a/bGCD with b 1-20 or X and a from -9 up to b (or X): 1139 tags. The first 341
keep their glyph ids, the new glyphs (and the costs') come after every older one. text.js `BADGE_TAGS`, build_site
`_badge_tags` and psd_edit `badge_tags` are the same rule (the site also reads ch 23's `(Y/XCD)` family rows). `TAG`
reads 2-8 characters.

**Cost badges (owner 2026-11-03, in the font):** `cost_badges()`: `(2 points)` a green coin with the number on it and
"Points" in a dark green pill, `(2 bricks)` a brown brick and "Bricks" (red until the owner's later 2026-11-03
ruling), `(2 SP)` and `(2 star points)` a yellow star and "SP" in navy; `(4 souls)`, `(3 counters)` (a card's own
currency) a teal text pill. The colours are the TTS save's counters (`COIN` #00ffae Points, `BRICK` #a0522d Bricks,
`STAR` #ffff00 Star Points). Numbers 0-50, halves 0.5-9.5 and X, one ASCII space, singular or plural, any case (the
label is singular for 1): 310 glyphs, 682 spellings (psd_edit `COST_TAGS`). A cost right after a letter, digit or "."
is a multiplier ("Deal 2(x counters)"): the GLUED lookup swaps its "(" for `parenleft.glued` (same outline), so no
badge forms; text.js `COST` has the same lookbehind, psd_edit `badge_spans` too. SVG: fills only, strokes on rects
alone (the fork's SVG renderer, which draws the PNGs, refuses other strokes; every badge passes `SvgTable.drawing`).
Font 11,371,432 bytes (was 7,269,696), 4031 glyphs; old glyph ids, old texts' shaping and the 341's glyphs unchanged
(HarfBuzz proof 2026-11-03, `~/Documents/Tools/wt/scratch/badges-1103/proof.py`). The site draws the same badges
(style.css `.badge.cost`, the P4/B6 look the owner picked) and the mock-up (mockup.js `COST_ICON`); the Text / Coins
switch is gone. The rulebook's ch 23 has a Costs table.

Plain tags on cards (R1, 2026-11-03): four live cards typed a tag in their body font (Elmadan, Terry Hintz, Joel
Miller: `(Action)` in Apple-Kid; Papyrus: `(1CD)` in ParchmentMF), swept in TC a8ec8a1b. The pixel fix `tags`
(`card_standards.tags_to_badges`) sets them, and costs since 2026-11-03, in the icon font, fitted as a typed badge,
by glyph, in Stylistic Alternates under an overlay (Morpho Knight). The
guards run it on every push (owner 2026-11-03), and R1 is told only when that fix doesn't land
(`card_guards._fix_stands`). The cost sweep of 2026-11-03 set 62 cards; WX-78, Wendy and Nefarious Chip are left to
Photoshop (see the batch commit).
Badge widths (2026-11-04: the cooldown ring makes every cooldown badge wider): the pixel fix `badge widths`
(`card_standards.relay_badges`, first of the pixel fixes: `apostrophes` and `old glyphs` lay out at the current
widths) re-lays a layer whose pixels show its icon font glyphs at other advances (Photoshop's, from the Txt2 view's
glyph strikes; also the icon font's earlier eras from the ref's history (a version whose shared glyphs' advances all
match a kept one, laid out and drawn alike, is skipped; every era of the `EARLIER_WALK` 40 newest versions since 11-10 (4 eras
at most from 11-05, before that the last 3 versions, which missed the glow era)), `card_guards.earlier_fonts`, which the
guards read once a push, best effort and only with `--repo` (the Actions pass it; a local `card_guards check` without
it reads none and may judge a card otherwise), and a sweep reads too), a glyph counting as drawn old when it is off
the current font's render past `OLD_GLYPH_BAD` or (2026-11-04, the Roboto labels: a badge whose letters alone changed)
an earlier font's own render fits it (`_drawn_earlier`: within `EARLIER_FIT`, now `OLD_GLYPH_BAD`, better by
`EARLIER_GAIN` 0.03: Soul Master's (OD), main's font 0.136 against 0.186), by glyph, rewrapped in its box; refused
when a moved badge fits no known font (`DRAWN_ODD` 0.30), on overflow or a new last line below the box
(`psd_edit.below_box`: Photoshop hides it, the fork draws it; an empty last line never counts; `fit_badges` and `tags`
refuse it too since 2026-11-04), ink taken nearer a canvas edge than its outline (`psd_edit._stroke_reach`; each side
on its own), a new line of badges alone (`_badges_only`: badge spans, not any bracket) or a line that fits by a hair
and would drop the last line below the box (`_razor`, `RAZOR` 0.1%); tracking under a horizontal scale was refused
until the fork's `cards-20261104` scaled it as Photoshop does (Wigfrid, Wendy and WX-78 were swept on it); noted when
breaks hang on a hair, a line gains or holds one word, a new break cuts a count (`COUNT_END`, signed too), a coloured
term or a card's name (`fonts.cards`: Context.cards), or ink comes within `EDGE_NEAR` and nearer on a side (with its
outline's and glow's distance); the notes of a fix that lands go in plan.json's `pixel_notes` (per card, plan.json
alone); the guards run it on every push. `old glyphs` refuses a glyph whose advance moved (never a half-ringed
splice). Font-explained re-lays (owner 2026-11-10: "any font substitution"): where `laid_plan` or any pixel fix's
splice (`_spliced`: badge widths, apostrophes, old glyphs, badges, overlay badges, tags, status words) would refuse and
`card_standards.font_cause` finds a font that draws the layer as stored (an earlier icon font era that lays it out or
draws a badge otherwise, or text faces up to `FONT_WIDTHS` wider or narrower: another file of their name, as macOS's
Futura on Koro-Sensei; each glyph within `FONT_DRIFT` along its line, the median within `FONT_FIT`; else some glyphs at
their own widths, `_glyphs_of`, as macOS's Lucida Grande files whose space, digits and a few marks alone differ; today's
icon font tried first, so the old-font note only follows an older build), the layer is laid out again whole in the current
fonts, checked as a re-lay (box, edge, badges alone, razor), silent; a layout no font explains is still refused (Wendy
at the ring, text 3% larger than its pixels), and so is a layer with manual or Optical kerning (the fork draws
neither; `_kerned`). Text whose tracking alone differs from its pixels (or set 3% smaller) reads as a width (never
from a Photoshop save: it redraws on every change).
Old-font note (A1, owner 2026-11-04; the one pixel-fix refusal that is told): a layer drawn with another build of the
icon font that the PSD keeps so (refused, a splice that fell back, or a PNG that couldn't follow:
`card_guards.stale_left`) gets `card_guards.OLD_FONT` in the post: "old stoogedings font: pull, reinstall MDW/Fonts/stoogedings.ttf, restart Photoshop, Type > Update All Text Layers, save and push".

Shape (owner 2026-11-04): a pill 0.95 em tall, label capitals 540/950 in Roboto Black (`LABEL_FONT`;
`LABEL_METRICS` re-spaces its 1, / and X and its word space), tracking between letters only. A cooldown's left end
is its ring (the `ring_parts` comment in build_stoogedings.py): a segment per turn of charge, the start green
clockwise, below zero red counter-clockwise (more than a whole ring below zero: a thinner band and inside it a thin red
lap ring per further ring, up to 2, `RING_DEEP_IN`, `RING_LAPS`, the number clear of them), still to come hollow,
past 8 by share, X dashed; the number (turns to
its first full charge) green at 0 or 1, red below zero ((-1/XCD) a red X), else grey, a leading 1 nudged left
(`RING_ONE`); (X/XCD)'s dashes green; no glow anywhere (owner 2026-11-04); under salt the charge solid, below zero a
band (and the lap rings), to come outlined, a divider after the ring (`SALT_DIVIDER`: from the outline mirrored, the ring centred, 66 units wide). Every label sits by its ink (`_sides`;
after the ring by `RING_ENDS` 86, the visible walls' round ends), its letters' overlaps removed (`_merged`,
skia-pathops: Roboto Black's static instance keeps the variable font's). Three copies change together: build_stoogedings.py (`BADGE_*`, `RING_*`, `COSTS`), text.js
`ringParts`/`tagHtml`/`costHtml` with style.css `.badge`/`.ring`, and mockup.js `drawRing`/`PILL`;
`tests/test_badge_parity.py` checks their colours, rings and metrics. Rebuild (§1.4) and rerun `badge_web_font.py`
after changing them (it writes the website's `site/rulebook/fonts/roboto-black.woff2` and prints text.js `RING_DIGITS`,
`LSB` and `RSB` to paste; the web side is site/NOTES.md's "Badge letters" bullet). Cards, website, mock-up, rulebook
and its TTS PDF draw the same badge since TC 0ade8c3d (2026-11-04; the website alone had a ring beside the pill from
675e4bda); the 14 PSDs in `MDW/Old Rules/Rulebook/` keep their old badges by design.

**The tag vocabulary is defined in three places that must change together**, plus the batch copies below. All three
carry the same set: 341 since 2026-10-22 (TTSCardMaker f6ce500), 1139 since 2026-11-03 (n 1-20 or X, a/b with a from -9 up to b; the 341 first, in glyph order); `tests/test_badge_parity.py` checks them, the walk part only where it exists,
and every case of every tag: all 2^letters combinations, 2530 spellings (the font by HarfBuzz: `uharfbuzz` where importable,
e.g. `~/.venvs/ac-py314-fork`, else the `hb-shape` tool; the walk
test skips "still exact-case" until the patch is applied, and "clone behind" for an any-case walk with an older font):
- `badge_tags()`/`BADGE_GROUPS` in build_stoogedings.py
- `FIXED`/`tagInfo()` in `site/assets/text.js`, plus the `.badge.<group>` colors (`--bt`/`--bb`/`--be`) and `.badge` styles in `site/assets/style.css`.
  Candidates come from text.js's exported `TAG` (`/\((-?[0-9A-Za-z/]{2,6})\)/` since 2026-10-22, any case; no /g flag since
  73904db so it holds no `lastIndex`); the renderer's `PIECE` is built from `TAG.source` and stats.js iterates `new RegExp(TAG.source, "g")`
- the `TAG` regex of the migration walk (§5; `~/Documents/Tools/psd-research/std/std_l1.jsx:9`, also `std.jsx:8` and
  `l1_check.py:14`), which includes `(?:-1|[0-9X])\/[1-9X]G?CD|[1-9X]G?CD|[1-9X]U` and `Action`; not in git, pre-`Action` copies in
  `std/pre-action-2026-10-22/`; any case once `std/case_insensitive_tag.patch` is applied (`/i`, and `(?ai:...)` in l1_check.py: ASCII case only, like
  JS `/i` and the font; plain `(?i:...)` would also take `(oſ)`, `(Actıon)`, `(Actİon)`, which the test probes)

A **fourth copy** lives in each std batch folder (`~/Documents/Tools/psd-research/std-batch-*/`: `scripts/std_card.jsx`
`STD_TAG` and `tools/std_driver.py` `TAG`). `test_batches_match_font` checks it, allowing `BATCH_LAG` (std-batch-2026-10-22
started before `Action` and lacks it). Both walk tests skip, saying "clone behind", when the walk has a tag the clone's font
lacks (the clone is `AUTOCROISSANT_LOCAL_DIR`, default ~/Desktop/TTSCardMaker): pull it, or point the variable at a newer checkout.
**Operating rule:** run the walk (`std.jsx`, `std_l1.jsx`) only with a ~/Library/Fonts/stoogedings.ttf that has every tag in
its `TAG`. With an older font, `(Action)` is still set in stoogedings but draws as plain letters, not a badge.
The same goes for an any-case walk with a font from before CASE: `(action)` is set in stoogedings and drawn as letters.
The website's Stats page "Timing tags" chart (stats.js) leaves out the `neutral` group, so `(Action)` is not counted there.

