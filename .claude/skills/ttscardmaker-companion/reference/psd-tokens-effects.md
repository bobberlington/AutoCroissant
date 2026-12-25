# ttscardmaker-companion: psd-tokens-effects

Part of `ttscardmaker-companion`; index and scope: `../SKILL.md`.

## 5. Migrating PSDs from image-layer icons to tokens

Status: **prototype only, not committed.** It exists only in volatile scratch:
- generator: `/private/tmp/fontexplore/ps/convert_demo.py` → `convert_demo.jsx`
- input: `/private/tmp/fontexplore/demo/spec.json`
- outputs: `demo/*_font.psd|png`, `compare_*.png`, `convert.log`

Copy it somewhere permanent before a reboot if it matters.

What it does for each card's `Ability` text layer:
1. Walks the text. Each run of 3+ spaces or tabs (a gap) becomes ` [token] ` in stoogedings. The tokens come from
   `spec.json`, precomputed **in the parser's gap order**, so the result matches what gap injection stored.
2. Sets each timing tag `(…)` matching the badge regex in stoogedings, so it becomes a badge. This prototype's regex
   (convert_demo.py:15) still holds the 70 old tags; the fixed walk `std/std_l1.jsx` already has all 341 (§1.2), so
   copy its `TAG` if the prototype is ever used for a batch.
3. Rebuilds the style and paragraph ranges (§4 recipe).
4. Hides the now-redundant inline icon layers: visible layers named like a Types/ icon whose top is at or below the
   midline.
5. Saves `*_font.psd` and `*_font.png` as copies.

Results (convert.log, 2026-10-19):

| Card | Badges | Tokens | Icon layers hidden |
|---|---|---|---|
| The Lich King | 3 | 1/1 | 2 |
| The Freezer | 1 | 4/4 | 4 |
| Gasoline | 0 | 5/5 | 5 |

**2026-10-20 version** (`/private/tmp/fontexplore/std/std.jsx`; scratch, not committed). This is the same walk, rebuilt
on `Effect Layers.jsx`'s helpers:
- it sends paragraphs back with the calibrated `textEveryLineComposer` (`layoutMode` + `withParagraphs`);
- it drops a leading U+FEFF (`withoutBom`).

All three demo cards converted with their Single-line Composer kept:
- The Lich King: 3 badges, 1 token;
- The Freezer: 1 badge, 4 tokens;
- Gasoline: 5 tokens, multicolor runs kept.

Lines still re-break, but only because font icons are narrower than the space gaps they replace. Before/after
sheets: `std/compare_*.png`.

**Don't migrate yet:** the owner is waiting for teammates to push their card updates first (2026-10-20).
Answered 2026-10-21 (fixed walk `~/Documents/Tools/psd-research/std/std_l1.jsx`; `l1_check.py` beside it re-parses
the simulated result offline: 41/41 equal to the parser, the old walk 27/41):
- **Spacing:** write what gap injection stores. One space each side of a token; none at a line start (text start,
  `\r` or soft return `\x03`), before `. , : ; ! ?`, or at a line end. A slash keeps both spaces: `[fire] / [machine]`
  (Gasoline, Electric Dart: the only slash cards). The old walk also put a space after Elemental World's soft return.
- **Token order:** icon order by line, then x, equals the parser's order on all 42 L1 cards (71 layers), so
  `spec.json` and the manifest's `std_jsx_tokens` are safe. 15 cards have no gap the parser counts, so it appends
  their tokens to the last line (a gap is `\s{3,}` within a line; a line's trailing spaces are stripped first):
  Blindness, Afraid, Paralyzed, Suffocation, Sickness and Plague (two icons on each of the last two) end in a stripped gap; Burning,
  Poison, Smoldering, Stuffed, Blazing, Chilled, Engorged, Frostbite and The Farlands have none. The old walk dropped
  the tokens on all but the first four; the fixed one appends on all 15 (its gap class is the parser's `\s` minus
  line breaks).
- Leave **Tainted Lazarus** out: its below-midline `undead` is the flipped half's header icon, not inline.
- The old hide rule also hid The Lich King's `Attack` stat label (a text layer); text layers are now skipped.

**Caveat: reflow strands overlays.** Font icons are narrower than the hand-placed icon images, so lines re-break.
Text that a card author placed as a separate layer over the ability text, such as **Gasoline's glowing red "Blazing"
layer**, stays put while the word it decorated moves. `compare_Gasoline.png` shows the stray "Blazing" floating at
the end of the last line. Any batch migration needs a per-card visual check, and either a list of overlay layers to
move or manual fixes.

Remaining scope:
- On 2026-10-19 **no card PSD used stoogedings yet**: 0 of 813 PSDs have a text layer in the font. Visible icon
  layers named like a Types/ icon, with their top at or below the midline, were measured two ways with psd-tools
  (scan took about 2 min):
  - **45 PSDs / 81 layers** counting smart-object layers only. This matches the earlier survey (`survey.py`) and is
    the "inline icon" number usually quoted.
  - **61 PSDs / 148 layers** counting any layer kind, including rasterized pixel layers. Some of these are not inline
    with the ability text (e.g. footer or decoration icons), so check each one before hiding it.
- After migrating a card, its `/update_stats` output must match the pre-migration stats.pkl except for intended token
  changes. Use the parser-regression method in autocroissant-validation-and-qa.

## 6. Effect layers: word effects that keep the card's font (2026-10-20)

**Problem.** Status words such as Gasoline's "Blazing" got their glow from a hand-placed overlay: a second text
layer holding a copy of the word, with a layer style. Overlays go stale silently when the text is edited.
Survey: 53 overlays on 40 cards (impossibility-cards-reference §4.2).

**Rejected, measured in Photoshop 2023:**
- **Effects baked into a font (an "effect twin" of the body font):**
  - 652 of 765 cards outline their text with Stroke and Drop Shadow on the `Text` group, so a baked-in glow gets a black outline.
  - OT-SVG glyphs are clipped to the line box (2026-10-20 probe; embedded-PNG halos are not, §1.8).
  - It would need one font per body font and effect, and 95 body fonts are in use.
- **Ghost fonts** (metric-identical, invisible): the version with empty outlines shifted 17 px. The version with an empty SVG table lined up exactly, but needs every body font copied onto every machine.
- **Text-style tricks:** baseline shift is capped, vertical scale bottoms out at 1% (which leaves hairlines), and the fill flag can't be scripted (§4).

**Adopted: pixel-cut effect layers.** `MDW/Scripts/Effect Layers.jsx` builds them:
1. **Key copy:** a duplicate of the text layer with the chosen words recolored white and every other run black. Only color changes, so the layout is the text's own.
   - An earlier version squashed the other runs to 1% vertical scale and subtracted an all-squashed copy.
   - That moved centered lines by about 2 px wherever kerning depends on glyph shape (Monkey D Goofy).
2. **Mask** (`selectKeyed`): the key copy is merged onto a black layer, so it is opaque everywhere.
   - **Apply Image** (`AppI`, source = that layer's red channel) copies it into a scratch alpha channel.
   - That channel is loaded as the selection and kept wherever it is above 0 (`hardenSelection(doc, 1)`).
   - If the mask has more pixels than the key layer itself, it throws instead of building a wrong layer.
3. **Pixels:** **Layer via Copy** (on-canvas pixels only) from an untouched rasterized duplicate gives a pixel layer named `<text layer> FX: <words>`. Its pixels are the card's own.
4. **Placement:** the layer goes above the text's top group, outside the group's stroke and shadow. The words keep the card's font, size and color.
   - **The edit pipeline makes the same layers (AutoCroissant `commands/psd_edit.py` `set_text_layer`, design §5 step 4 and §7 idea 14):** since BUG 2 (2026-10-23, `work/fx-rebuild`, landed 2026-10-24) an ability edit runs this script's **Update all** on the new text: every `<layer> FX: …` layer is cut again in place (same key copy, phrase matching and badge rule; its record, style and place kept), a phrase gone from the text leaves the name, a layer with none left goes, every layer keeps its own style (q6, unattended call 2026-10-23, owner to confirm: the chart's style only on a new layer), and a styled status word no layer covers gets one above `Text` (the **Add** naming). Layers carrying a chart status's style (Monkey D Goofy's `1#1`) and, since 2026-10-23 (owner), layers in any other style (Fire Staff's Smoldering stroke) are rebuilt, each in its own style. A layer in a style of its own stays on its own words (review: a "1" typed before Goofy's renames it `1#2`, which this script's Update all cuts on the same "1"; a whole-word "1" anywhere refuses, since `1#1` would move to it). A typed badge or icon token is set in stoogedings at the card's own badge style (owner 2026-10-23). Badge layers (queue A's gradient cards) are retired since 2026-10-25: the edit deletes one, and this script's Add and Update all refuse a phrase that takes in a badge or icon (§1.9). Since 2026-11-21 (AC d1a9c959, 9a46cda3) an edit that moves a whole line (two lines swapped, a line moved up or down) moves that line's FX layer with it and cuts it again silently, as the line's colours (`kept_moved`; docs/EDIT_PIPELINE_DESIGN.md). Checked against this script's Update all run in Photoshop on 8 baked copies: same boxes, style and place, IoU 0.955-1.0, no differing pixel on the shared ink (2026-10-21: Convert overlays, IoU 0.966 Gasoline / 0.937 Royal Eradicator Main Cannon).
5. **Swatch colors:** `readAco` parses `MDW/Status Effects.aco` and `MDW/Attributes.aco` (101 RGB swatches) in ExtendScript.
   - **Add** (checkbox, on by default) colors the words with the swatch of the same name first (`colorWords`). Two-tone statuses use "<name> 1"; their `.asl` gradient draws the rest.
   - **Survey (2026-10-20):** status words already use their swatch about 95% of the time (e.g. Enfeebled 20/20, Smoldering 20/23). Stat words (ATK/HP/DEF/SPD) match only about half the time.
6. The style comes from a Styles-panel preset (the 13 in `MDW/Debuff And Attributes Layer Effects.asl` were loaded on the dev Mac), from another layer, or none.

**Names:**
- `|` separates phrases.
- Matching ignores case and whitespace (line breaks included) and wants whole words. When a phrase only occurs inside other text ("2T1 Become…") it falls back to plain substring matches.
- `word#n` means only the nth occurrence.
- The parser understands both rules.

**Buttons:**
- **Add**
- **Update all:** rebuilds every effect layer from the current text, keeping style, opacity, fill and blend mode, as one history step.

**The round-trip trap, the reason for `layoutMode`.**
- Photoshop reads paragraph styles back *without the line composer*, and resets it to **Every-line** when they are sent back with `setd`. Cards set with **Single-line Composer** then re-break every line: 17 of 40 in the trial. Found by diffing the engine data (`EveryLineComposer False → True`).
- Leaving `paragraphStyleRange` out keeps a no-op round trip exact, but loses alignment once style runs are split (Monkey D Goofy).
- So `layoutMode` tries `textEveryLineComposer` false, then true, on a hidden copy. It keeps the better match if it is within max(50 px, 1% of the text's pixels), and every `setd` uses it.
- The result is cached per document and layer (`doc.id:layer.id`). A cache keyed by layer id alone leaked between documents in a batch, because layer ids repeat across files.
- A leading U+FEFF is dropped by `withoutBom` whenever text is sent back. Otherwise Photoshop gives it its own run in fallback MyriadArabic, which moved Dark Nebula's whole paragraph up 12 px. The parser already ignores the character.
- The textStyle key `autoKern` is also missing from the read-back on many runs, and `AutoKerning False` runs come back as metrics. Calibration catches the cases where that changes pixels.
- If neither matches (the text was last laid out with other font versions), it refuses with "edit the text once by hand, then run again".

**Status styles (15, since 2026-10-20).** `MDW/Debuff And Attributes Layer Effects.asl` holds the original 13 styles
(10 status styles, plus Higher Being, God and Creator glows). Five more were appended, copied byte-for-byte as effect
descriptors from Croissant's chart `MDW/Croissant's Special Folder/Satus Effect Colors.psd`:
- Cursed Inferno: outer glow
- Glued: outer glow
- Curse: drop shadow + 1 px stroke
- Become Back Money: gradient
- Corrupted Blood: gradient

How the file was edited:
- **Kept as-is:** the 13 original entries (byte-identical) and the `8BIMphry` preset hierarchy. The hierarchy is one
  group, "Debuff And Attributes fx", followed by positional `preset` items and a `groupEnd`; five presets were added.
- **The writer:** `/private/tmp/fontexplore/asl/build_asl.py` (scratch). psd-tools `Descriptor.read`/`write`
  round-trip every entry exactly. Entries are padded to 4 bytes.
- **The chart's effect blocks:** they list disabled placeholders under the `*Multi` keys, while the enabled effects
  sit under the single keys (`DrSh`, `FrFX`, `GrFl`, …).

Getting them into Photoshop:
- On the dev Mac, a 5-style `.asl` was loaded with `app.load`, as the group "Debuff And Attributes fx (new)", so the
  13 already in the panel weren't duplicated.
- Teammates load the repo's `.asl` once.

Whole-word matching keeps "Curse" from matching "Cursed".

**Trial on copies of the 40 overlay cards** (final run 2026-10-20, through the script's Convert overlays, deleted 2026-11-12; `/private/tmp/fontexplore/fx/mig/`, scratch):
- AutoCroissant parses all 40 identically before and after, and reports no effect-layer problems.
- Only the effect words change: at most 7,679 changed pixels per card (Standstill), most under 3,000.
- Single-card harness T1–T7 pass (`/private/tmp/fontexplore/fx/exp7b.jsx`), including one "Effect Layers" history step and swatch recoloring.
- Showcase sheets: `mig/showcase/effect_layers_1..4.png`.

