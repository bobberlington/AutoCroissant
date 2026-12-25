# impossibility-cards-reference: type-injection

Part of `impossibility-cards-reference`; index and scope: `../SKILL.md`.

## 4. The type-injection algorithm (the hardest live problem)

Card authors drop type ICONS inside the ability paragraph in Photoshop; the text layer just has a
run of spaces where each icon sits. Extraction must splice `[typename]` tokens back into those
gaps. This is the owner-stated hardest live problem; the spec below is exact
(`_inject_type_names`, psd_parser.py:1221-1265, called by `_process_abilities` :1159).

Constants:

| Constant | Value | Where |
|---|---|---|
| `TYPE_REGION_RATIO` | 0.5 (midline) | psd_parser.py:28 |
| gap pattern | `\s{3,}` (3+ whitespace chars) | psd_parser.py:420 |
| row grouping threshold | 40 px | psd_parser.py:1185 |
| prune rule | keep icon iff `y >= max(last_sorted_icon_y // 3, card_mid_y)` | psd_parser.py:1218 |
| punctuation cleanup | `sub(r'\s+([:;,\.\?!])', r'\1')` after injection | psd_parser.py:1161 |

Algorithm:

1. Build the joined, cleaned ability text (3.2).
2. Take the below-midline icons, sort by position (3.5), prune with the prune rule above.
   Arithmetic note, verified: with ratio 0.5, every candidate already has `y >= card_mid_y` and
   `last_y // 3 < card_mid_y` for any on-canvas layer, so the prune is currently a NO-OP; it bit
   when the region rule was "top 400px" (changed 2026-01-30 — history in
   autocroissant-failure-archaeology). Keep it in mind if `TYPE_REGION_RATIO` ever changes.
   Then icons more than `ICON_SPAN_PAD` (80 px) above or below every Ability layer's box are dropped
   (`_in_span`, 2026-11-09: Tainted Lazarus's creature 2 header icon no longer ends its ability as `[undead]`).
   On a card of several creatures those dropped icons are the other creatures' header icons: each joins
   `card.types` after creature 1's, once (`_other_types`, 2026-11-17: Tainted Lazarus reads `[light, undead]`);
   the bake and the mock-up keep them out of the header row (`psd_edit.other_types`, header.types.fixed).
3. Split the ability into lines (each rstripped of `' \n` then `\n` re-appended). For each line,
   in order, while unconsumed types remain: find all `\s{3,}` gaps; replace gap i with
   ` [next_type] ` (text before the gap rstripped, after lstripped, line lstripped). Lines without
   gaps pass through unchanged. Types are consumed strictly in sorted (reading) order.
4. LEFTOVER types (more icons than gaps) are appended to the LAST line as ` [t1] [t2] ...`
   (psd_parser.py:1259-1263, 2026-10-23). More gaps than icons: extra gaps stay as-is as literal spaces.
5. A line's leading run of 3+ blanks (an unfilled gap at a line start: layout padding) is removed
   (psd_parser.py:1160). Punctuation cleanup: whitespace before `: ; , . ? !` is deleted. This glues `[ice] :` into
   `[ice]:` — and, derived from the code, it also silently swallows an UNFILLED gap that sits
   directly before punctuation, which can mask a missed icon.

**Worked example — Nebulous Precipice** (measured 2026-10-23 at TTSCardMaker a7d1fe56 via
`~/.venvs/ac-py314-fork/bin/python .claude/skills/autocroissant-diagnostics-and-tooling/scripts/gap_trace.py ~/"Desktop/TTSCardMaker/Field/3 Stars/Nebulous_Precipice.psd"`):
PSD 1200x1800, card_mid_y=900. Above midline: icon `field` → `card.types`. One ability text layer at (x=26, y=1229)
whose first line is `"Friendly<GAP:5>gain +0.5 DEF and +1 SPD."` (a 5-space gap). One below-midline icon:
`darkmatter` at (x=269, y=1207). Prune threshold = max(1207//3=402, 900) = 900 → kept. 1 gap vs 1 type → match.
Final line: `"Friendly [darkmatter] gain +0.5 DEF and +1 SPD."` (Due to become a `[darkmatter:glow]` token, owner
2026-10-23.) The 2026-07-11 example was The Lich King, whose "Minions inherit<GAP:7>." took a visible `undead` icon at
(734, 2239); since TTSCardMaker 1c24dd48 (2026-10-22) its text holds the `[undead]` token and that icon layer is
hidden, so it reads the same final line with no gap and no icon (§4.1). The Freezer (golden) shows the multi-gap case — three icons injected
across two lines, producing exactly:
`"For friendly creatures:\n[water] Turns into [ice]. [ice]: +1 DEF\n(1PGT) Choose a friendly creature to turn into a [ice] and lower its speed by 1."`
(Since 2026-10-21 the PSD reads `(1GCD)` there: the team's cooldown update, impossibility-simulator-rules §3.)

(The golden values quoted in sections 3-4 — Mini Doomer, The Freezer, The Lich King — are
snapshots of 2026-07-11; canonical current expected values live in autocroissant-validation-and-qa
§3. If one stops matching, check there before assuming a regression.)

**Load-bearing invariant: gap whitespace IS the signal.** Never collapse runs of spaces in ability
text, in parser code or in stored data — a 2026-02-08 eight-commit saga (7 parser commits + a
mid-saga PICKLE) added `\s{2,}` collapsing and had to remove it entirely (3bbaa2b "Fix the issue
of collapsing spaces" + 4bcee6b). Full story: autocroissant-failure-archaeology Entry 2.

### 4.1 Cards that use the stoogedings icon font (added 2026-10-19)

From 2026-10-19, card authors can type `[fire]` in the **stoogedings** icon font instead of placing an icon
layer over a gap. The font lives at TTSCardMaker `MDW/Fonts/stoogedings.ttf`. Its build source and manifest are
`MDW/Fonts/stoogedings-src/stoogedings.json`, which holds names, aliases and codepoints. The PSD text then
literally contains the token, so no gap guessing is needed.

`_process_text_layer` finds the character ranges set in that font by matching PostScript names that start with
`stoogedings`. It does this with `_icon_font_spans`, using the style runs and the FontSet, with run lengths
counted in UTF-16 units. If a layer has no such range, it takes the **old path byte-for-byte**. This was verified
on all 813 PSDs on 2026-10-19 by comparing old and new parser output: 0 differences.

For layers that do use the font, `_read_icon_tokens` rewrites what's in it:
- Tokens are matched in any case, but otherwise only in the spellings the font itself draws (exact since
  2026-10-20, `IconVocabulary.spellings`): the name's words joined by one space, `_`, `-` or nothing, plus the
  same forms of each manifest alias. The result is canonical: `[Fragile_Equip]` becomes `[fragile equip]`,
  `[dark matter]` (an alias) becomes `[darkmatter]`, and `[N.M.E]` works through its alias `n.m.e`.
  Spellings the font would draw as letters — `[fragile.equip]`, `[fragile  equip]` (two spaces), `[ fire]`,
  `[fire: no]` — are `UNKNOWN ICON TOKEN` problems. Until 2026-10-20 the parser also ignored dots, apostrophes
  and extra spaces and so accepted those silently (archaeology Entry 10.11).
- `:tint` and `:sticker` are dropped (`:glow` and `:darkglow` too, on branch work/glow-tokens). `[x:no]` is kept as
  `[x:no]`, because it means "non-x".
- Private-use characters inserted from the Glyphs panel become `[name]`, and `★` becomes `[star]`.

The usual cleanup (3.2) then runs on the result.

Visible non-ability text in the font that sits above the midline is treated as a header:
- Type tokens are appended to `card.types`.
- Star tokens add to the star count, for the folders whose stars come from the PSD.

Gap injection (section 4) still runs afterwards for image-layer icons, so mixed cards work.

The vocabulary is `IconVocabulary`. It is built from `Types/` (the same names as `all_types`), `Types/Stars/`
(lowercased, spaces as `_`) and the manifest. If the manifest is missing, it falls back to plain names.

There are four new parse-time problems, all persisted:

| Problem | Meaning |
|---|---|
| `UNKNOWN ICON TOKEN: [x]` | Typo or unknown variant. The card shows letters. |
| `UNKNOWN ICON CHARACTER: U+XXXX` | A private-use character that isn't in the manifest. |
| `ICON TOKEN NOT IN STOOGEDINGS FONT: [x]` | A known icon name typed in the body font. |
| `ICON TOKEN PARTLY IN STOOGEDINGS FONT: [x]` | The font was only applied to part of the token. |

**Badges.** The font also turns timing tags typed in it, such as `(1GCD)`, `(1/2CD)`, `(2U)` or `(OYT)`, into
colored pill badges (exact uppercase only), adopted as part of the font on 2026-10-19; the cards' cooldown and uses
tags of 2026-10-21 replaced `nPT`, `EnT`, `FTEnT`, `nPGT` and `EnGT`, which keep their badges; the rules show them only in ch 23's
conversion table (tag list, count, look and sizes: ttscardmaker-companion §1.2; meanings: `site/rulebook/` ch 2, 11 and 23). That is purely a rendering ligature: the text is still `(1GCD)`,
so the parser stores it unchanged, and nothing in AutoCroissant parses badges. Matching rule for the
parser: a tag in parentheses is never a token, because tokens need square brackets.

**Vocabulary at a glance (2026-10-19).** 91 icons in the manifest (35 `type` from `Types/`, 56 `star` from
`Types/Stars/`), fixed codepoints U+E000–U+E05A, 15 icons with aliases; variants `:tint`, `:sticker`, `:no`
(`:glow`, `:darkglow` on branch work/glow-tokens).
The font, its badge list, codepoint allocation and rebuild procedure are owned by
**ttscardmaker-companion** (§1). Remaining known mismatch: the manifest keeps entries for icons whose PNG
was renamed or deleted, so their old tokens still parse while the rebuilt font draws letters
(docs/BUGS_AND_IMPROVEMENTS.md C13).

**Adoption (2026-10-19).** No card PSD uses the font yet: 0 of 813 have a text layer in it, so every stored
token today still comes from gap injection (§4). About 45 PSDs (81 smart-object icon layers) are the
migration backlog; the conversion prototype is described in ttscardmaker-companion §5.

**Discord rendering** lives in `commands/type_emojis.py`. `/sync_emojis` and the startup sync upload
`Types/` and `Types/Stars/` as application emojis for whichever bot identity is running, plus a
crossed-out `<name>_no` copy of each `Types/` icon (35 of them; stars get none), 126 in all.
`render_type_tokens` turns `[fire]` into the fire emoji and `[fire:no]` into the `fire_no` emoji; only
if that emoji is missing does it fall back to 🚫 followed by the fire emoji. Brackets that aren't a
known emoji (`[X]`, `[Status]`) stay as text. Emoji names are derived from the canonical token
(lowercase, other characters → `_`, max 32 characters), so `[fragile equip]` maps to `fragile_equip`.
`/query_rulebook` now sends escaped plain text through it instead of a code block, because code
blocks don't render emojis. Operations: autocroissant-run-and-operate §11.

### 4.2 Word effects: overlay text layers and effect layers (added 2026-10-20)

Some cards give a word or phrase in the ability text a glow, stroke or gradient, such as Gasoline's glowing red
"Blazing". Since only layers named `ability` are read (§3.2), none of the decoration below changes the parsed text.

- **Old way: overlay text layers.** A second text layer holds a copy of the word, hand-placed over the word in the
  `Ability` text, with a layer style. Survey 2026-10-20: 53 overlays on 40 cards, each in the same font and size as
  the word underneath, and the word always also in the `Ability` text. 27 of them use a different color from the
  word underneath. Overlays sit outside the `Text` group 50 times out of 63 (13 inside), because that group's own
  Stroke and Drop Shadow (on 652 of 765 cards) would otherwise outline the glow. Four more cards (Bulborb Larva,
  Butterfly, Empress Bulblax, Apex Predator) hid `Ability` and laid the text out again in separately styled
  layers, read while they printed exactly its words (`PSDParser._relaid`, 2026-10-22); on 11-09 their pieces were named
  Ability, and since 2026-11-12 a hidden `Ability` is never read (the card has no ability). Overlays go stale
  silently when the text is edited.
- **New way: effect layers.** TTSCardMaker `MDW/Scripts/Effect Layers.jsx` makes a pixel layer named
  `<text layer> FX: <words>`, e.g. `Ability FX: Blazing` or `Ability FX: Overkill DMG carries over | Frozen`
  (`|` separates phrases, matched in any case and across line breaks). It holds exactly those words' pixels, cut
  from the text layer, with a layer style. The words keep the card's font, size and color, the script places the
  layer above the text's group, and its "Update all" button rebuilds every effect layer after the text changes.
  How it works and why fonts were rejected: ttscardmaker-companion §6.
- **Parser handling** (`EFFECT_LAYER_TAG = " FX: "`, `PSDParser._check_effect_layer`): a non-group layer whose
  name contains ` FX: ` is set aside, not parsed. After the walk, each **visible** effect layer is checked, giving
  three new parse-time problems (persisted like the icon problems):

| Problem | Meaning |
|---|---|
| `EFFECT LAYER WITHOUT TEXT LAYER: <name>` | No text layer has the name before ` FX: ` (renamed or deleted). |
| `EFFECT LAYER WORDS NOT IN TEXT: <name>` | An orphaned layer (idea 14): a phrase is no longer in that text layer, or `Frozen#2` names an occurrence past the last match (`PSDParser._occurrences` counts like Effect Layers.jsx: whole words when there are any, else every match). Checked first, so an orphan reads as this, not as OUT OF DATE (Mettaton with a Blazing layer but no Blazing in its text scored 0.498 too). |
| `EFFECT LAYER OUT OF DATE: <name> (run Effect Layers > Update all)` | Under 95% (`EFFECT_COVERAGE_MIN`) of the effect layer's opaque pixels sit on the text layer's own stored pixels: the text was edited or moved after the layer was made. A fresh layer scores 1.0. Gasoline with words inserted before "Blazing" scored 0.268, even though the word was still in the text. |

Measured 2026-10-21: no card PSD in TTSCardMaker has an effect layer yet (0 of 813, so all three fire 0 times);
on 72 Photoshop-made trial copies outside the corpus (/tmp, the JSX trials and migration rehearsals) they flagged 3, all
true: 2 OUT OF DATE (the deliberately stale Gasoline copies) and 1 WORDS NOT IN TEXT (Mettaton_newlayer).

The pixel check uses psd-tools `layer.numpy("shape")` on both layers (alpha only, so recoloring is fine). Text
layers keep their last-rendered pixels in the PSD even when hidden. If either layer has no pixel data, the check
is skipped.

