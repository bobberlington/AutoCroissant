# ttscardmaker-companion: icon-font

Part of `ttscardmaker-companion`; index and scope: `../SKILL.md`.

## 1. The stoogedings icon font

### 1.1 What authors type

Set the text in the **stoogedings** font in Photoshop. These ASCII sequences turn into pictures through ligatures:

| Typed (in stoogedings) | Renders as | Parser stores (impossibility-cards-reference §4.1) |
|---|---|---|
| `[fire]` | The icon in its own colors (an OpenType-SVG glyph with the PNG embedded, 256 px long side) | `[fire]` |
| `[fire:tint]` | One-color silhouette that takes the **text color** | `[fire]` |
| `[fire:sticker]` | The color icon on an outline in the text color | `[fire]` |
| `[fire:no]` | The icon with a red prohibition sign (`#e01b22`) over it | `[fire:no]` (means "non-fire") |
| `[fire:glow]`, `[fire:darkglow]` (branch work/glow-tokens, §1.8) | The color icon on a soft white or black halo, 0.3 em wide | `[fire]` |
| `★` (U+2605) | The gold `star` icon | `[star]` |
| A PUA character (U+E000–U+E05A) inserted from the Glyphs panel | That icon | `[name]` |
| `(1GCD)`, `(1/2CD)`, `(OYT)`, `(Action)` and the other tags (1140 since 2026-12-28, §1.2), in any letter case | A colored pill badge, the tag's own one (`(1gcd)` draws (1GCD)); a cooldown's left end is its charge ring (2026-11-04, §1.2). The text is still what was typed | The text, unchanged (`(1gcd)` stays `(1gcd)`) |
| A badge or `[fire:sticker]` with **Stylistic Alternates** on (Character panel, OpenType; §1.9) | One colour, in the text color: a pill outline with solid letters; a thin outline round the `:tint` icon | Unchanged |

Matching rules inside the font (build_stoogedings.py `spellings()` and the MARK lookup):
- Matching is **case-insensitive only inside brackets**. After `[`, every character maps to a lowercase `.tk` copy, so
  capitals elsewhere in the text stay capitals.
- Space, `_`, `-` and no separator are interchangeable: `[Defensive Minion]`, `[defensive_minion]`,
  `[defensive-minion]` and `[defensiveminion]` all work.
- **Dots and apostrophes are NOT ignored by the font.** They only match through an alias (e.g. `n.m.e`).
- Only ASCII 0x20–0x7E is available (the Bree Serif subset). A token that needs another character is skipped at build
  time with "unsupported character in token".
- An unrecognized token, such as `[fier]` or `[X]`, falls back to plain Bree Serif letters. That fallback is
  deliberate, so a typo is visible on the card.
- **Badges match in any letter case** (since 2026-10-22, the CASE lookup, §1.2): `(1gcd)`, `(Bogt)`, `(action)` and
  `(ACTION)` draw the `(1GCD)`, `(BOGT)` and `(Action)` badges. Only a whole tag counts: `(Actions)`, `(Action` and
  `(x cd)` stay letters, as typed. Before that date only the exact case became a badge.
- A tag inside an unclosed token still becomes a badge: `[fire(1CD)]` shapes as `bracketleft f.tk i.tk r.tk e.tk
  badge_1CD bracketright` (checked 2026-10-21; the legacy tags behaved the same before; `[fire(1cd)]` too since 2026-10-22).

**Specimen QA (2026-10-20, Photoshop 2023):** sheets at `/private/tmp/fontexplore/spec/` (scratch). No defects found:
- **Variants:** all 91 icons render in all four variants; all 70 badges render in their group colors (the 270 cards'
  tags of 2026-10-21 are not checked in Photoshop yet).
- **Body fonts:** they sit well next to Century, FOT-PopHappiness, Perpetua, EB Garamond and PixelMplus at those
  fonts' card sizes.
- **Edge cases that work:**
  - ligatures off: tokens still form, because LAYERS and BADGES are also in `rlig`;
  - faux bold and tracking 200;
  - a token split across two color runs (`[pan` + `da]`);
  - any case and every separator (`[Fragile_Equip]`, `[fragile-equip]`, `[fragileequip]`) and aliases (`[dark matter]`, `[N.M.E]`);
  - sizes 24–192 px;
  - auto and fixed leading.
- **Not tokens:** `[fier]`, `(1PG`, `(ABC)`, `[fire:bogus]` stay text.
- **Scaling:** a text layer with a 3× transform renders icons exactly like an unscaled one (1 em tall).

Notes:
- **Icon size:** about 7% smaller than typical hand-placed icons on Gasoline (flame 85 px vs 91 px at 115 px text).
  It was kept, because cards use tight fixed leading (about 0.74 em) and bigger icons would hit the lines around them.
- **lightshadow:** `Types/lightshadow.png` differs from `light.png` only by a faint dark halo; that's the source art.
- **Costs:** `(n points)` (68 on the cards) and the other costs have badges since 2026-11-03 (§1.2, "Cost badges").
  `(Action)` (36) has had one since 2026-10-22 (owner decision, §1.2).

### 1.3 Manifest schema and codepoints

`stoogedings.json` = `{"icons": {<key>: {kind, file, pua, aliases, tint}}}`, sorted by codepoint. There are 91 entries
as of 2026-10-19 (35 `type` + 56 `star`), using codepoints **U+E000–U+E05A, contiguous**.

| Field | Meaning |
|---|---|
| key | For Types/, the lowercased file stem (spaces kept: `fragile equip`). For Types/Stars/, the stem lowercased with spaces → `_` (`dst_star`). These are the same keys AutoCroissant uses (`all_types`; `_star_name`). |
| `kind` | `"type"` or `"star"` |
| `file` | The repo-relative PNG path. It is refreshed on every build. |
| `pua` | A fixed hex codepoint. **New PNGs get max(used)+1, and existing codepoints never move** (`load_config`, :95). |
| `aliases` | Extra spellings. A new icon starts with none: edit the JSON. 15 icons have aliases (e.g. `thunderfury`, `barnstar`, `yin yang`, `n.m.e`, `dark matter`). |
| `tint` | How the `:tint` silhouette is cut: `"silhouette"`, `"auto"`, or `{"mode":"detail","cut":"dark"}`. Current split: 61 auto, 26 silhouette, 4 detail. A new icon starts with `"auto"`: edit the JSON. |

Entries are **never deleted**. If a PNG disappears, the build prints "missing file, codepoint kept reserved" and
skips the glyph, but the entry stays.

### 1.4 Rebuild and install checklist

Do this after any change to Types/ or Types/Stars/, or to aliases or tint modes. A push that adds or changes a PNG in
Types/ or Types/Stars/ is rebuilt by the Actions (`.github/workflows/stoogedings.yml`, 2026-11-07), committed silently.

**Incremental (TC 37361aea, 2026-11-08):** `stoogedings-inputs.json` records each glyph's inputs (the PNG's blob id and
tint mode, the letter and label fonts, `RECIPE`). A glyph whose inputs match is copied from the committed font byte for
byte; only added or changed icons are drawn. Changing HOW icons or badges are drawn needs a bump of
`RECIPE = {"icons": 1, "badges": 1}` in build_stoogedings.py, or the old glyphs are copied unchanged.

1. One-time setup: `python3 -m venv MDW/Fonts/stoogedings-src/.venv && MDW/Fonts/stoogedings-src/.venv/bin/pip install -r MDW/Fonts/stoogedings-src/requirements.txt`
2. Build (no arguments; it finds the repo from its own location; about 34 s since the ring badges, 2026-11-04):
   `MDW/Fonts/stoogedings-src/.venv/bin/python MDW/Fonts/stoogedings-src/build_stoogedings.py`
   Expected output today: `built …/stoogedings.ttf: 17.4 MB, 91 icons, 1536 token spellings` (5.7 MB and 1024
   before `:glow`). Read any "token collision" or "missing file" lines. A badge change also needs
   `MDW/Fonts/stoogedings-src/.venv/bin/python MDW/Fonts/stoogedings-src/badge_web_font.py` (§1.2, "Shape").
3. Rebuilds are **byte-identical** (`recalcTimestamp = False`, :514), so `git status` shows the font as changed only
   when something really changed. Verified 2026-10-19: a rebuild of a /tmp copy matched both the committed TTF and
   the JSON byte for byte. Why `/tmp/fontexplore/venv` once packed GSUB differently from `~/.venvs/ac-py314-psd125`
   (2026-10-21): fontTools uses HarfBuzz's repacker whenever `uharfbuzz` is importable, and only that venv has it.
   Since 2026-10-22 the build pins the pure-Python packer (`font.cfg[USE_HARFBUZZ_REPACKER] = False`), so every venv
   gives the same bytes: both venvs rebuilt f6ce500's TTF exactly, and the any-case build identically. The write is
   atomic (`.tmp` + `os.replace`).
   Bump `BUILD` in the script with every font that ships (since 2026-12-28, D24): it is the font's version (1.002), what Font Book and Windows show; the names never change (the PSDs know the font by them).
4. Install: copy the TTF to `~/Library/Fonts/` (or open it in Font Book), replacing the old copy. Photoshop pitfalls
   are in §4. Keep the dev Mac's copy identical to the committed build (owner 2026-11-04; a built batch's check
   compares the commit's blob with `~/Library/Fonts`'s, §1.10). A badge change is a font rollout: card makers reinstall it and
   restart Photoshop, and the cards are re-laid in batches (§1.10).
5. In TTSCardMaker, commit the PNG(s), `stoogedings.ttf`, `stoogedings.json` and `stoogedings-inputs.json` together
   (the script's docstring says to). After that, the bot side needs no code change. The parser reads the manifest from GitHub on each
   `/update_stats` (`_icons_from_response` via `_repo_text`, re-downloaded only when its blob changes; the offline
   diagnostics scripts read the clone's copy with `card_check.clone_vocabulary`). The next `/update_stats` uploads emojis for new icons
   (so do startup and `/sync_emojis`).

### 1.5 How it is built, and the renderer facts behind the design

GSUB is registered under **both `liga` and `rlig`**. There are eight lookups, in this order (FOLD_UP, FOLD_LOW and CASE since
2026-10-22; ten with GLOW_TOKENS and GLOW_LAYERS on branch work/glow-tokens); TO_TK and the FOLDs run only from the
contextual lookups:

| Lookup | Type | Job |
|---|---|---|
| TO_TK | Single | char → `.tk` copy (capitals → lowercase copy) |
| MARK | Chaining contextual | applies TO_TK after `[` |
| TOKENS | Ligature | `[`+`.tk`…+`]` → icon glyph (longest first) |
| LAYERS | Multiple | `:sticker` → [outline][color icon][spacer]; `:no` → [color icon][zero-width red sign] |
| FOLD_UP, FOLD_LOW | Single | letter → its other case (only the letters the tags use) |
| CASE | Chaining contextual | `(` + a tag in any case + `)`: each letter through FOLD_UP/FOLD_LOW into the tag's own case; 341 Format-3 subtables |
| BADGES | Ligature | `(` tag `)` → badge |
| GLOW_TOKENS, GLOW_LAYERS (§1.8) | Ligature, Multiple (Extension type 7) | TOKENS and LAYERS for `:glow` / `:darkglow`. Last, so the eight above keep their bytes |
| SALT_BADGES, SALT_STICKERS (§1.9) | Single, Ligature | Under `salt` only: badge → `badge_*.salt`; a `:sticker`'s [outline][icon][spacer] → `icon_*.sticker.salt` |

Every icon also gets a plain TrueType outline in `glyf` as a fallback for renderers without SVG support. The SVG table
holds 523 documents in the 341-badge build (91 icons + 91 no-signs + 341 badges; 1449 badge glyphs since 2026-11-03: 1139 timing tags and 310 costs; 522 with 340 before 2026-10-22, 252 with 70 before 2026-10-21;
705 with the 182 halos of §1.8; 1813 since 2026-11-03, kept by the ring font of 2026-11-04 with its 4031 glyphs and 14 lookups).

Renderer facts. These were tested 2026-10-19 in Photoshop 2023 and macOS CoreText. They are also recorded in the
build script's docstring:

| Fact | Design consequence |
|---|---|
| Photoshop renders OpenType-SVG glyphs, including embedded PNGs | Color icons are SVG glyphs, each embedding its own PNG |
| Photoshop paints SVG `currentColor`, `context-fill` and CPAL `var()` **black**. Only plain outlines take the text color | `:tint` and the `:sticker` outline are plain TrueType outlines, not SVG |
| Photoshop draws overlapping glyphs in text order | `:sticker` = outline glyph then icon (both through GSUB multiple substitution). No PNG is stored twice |
| GSUB single, ligature, multiple and chaining-contextual lookups all work in Photoshop under `liga` (CASE's multi-letter contexts: not checked yet, `case_badge_check.jsx`) | The whole design relies on liga. Leave ligatures on in the Character panel |
| CoreText (Apple apps) draws plain outlines **above** SVG glyphs | In Preview, Pages and similar apps, `:sticker` shows only the outline. Photoshop is the target, so this is accepted |
| CoreText ignores an SVG `<use>` that points at an `<image>` | Each color glyph embeds its PNG directly |
| CoreText draws an SVG glyph whole, past the line box (2026-10-23, the 0.3 em halos: clipping to the line box changes 0 pixels) | Photoshop draws it whole too (glow test 2026-10-23), so nothing clips the halo of §1.8; its `glyf` (the whole halo) only serves non-SVG renderers |

### 1.6 Four consumers, four matching rules

The same token is interpreted in four places. Since 2026-10-20 the font and the parser accept exactly the
same spellings; the website is still more lenient:

| Consumer | Normalization | Aliases | Notes |
|---|---|---|---|
| Font (GSUB) | Case-insensitive inside `[]`. Space, `_`, `-` or nothing interchangeable | Baked in at build | Strictest |
| AutoCroissant parser, `IconVocabulary.spellings` / `lookup` (psd_parser.py) | Same as the font (2026-10-20): the name's or alias's words joined by one space, `_`, `-` or nothing; exact lowercase match; no spaces around `:variant`; the variants are `ICON_VARIANTS` (`glow`, `darkglow` on branch work/glow-tokens), all but `no` read as the plain icon | Read from the manifest at parse time | Anything the font would draw as letters (`[fragile.equip]`, `[ fire]`, `[fire: no]`) is an `UNKNOWN ICON TOKEN` problem. Before 2026-10-20 the parser also dropped `.`, `'` and extra spaces (more lenient than the font) |
| AutoCroissant emojis, `type_emojis.emoji_name` | Lowercase. Drops `.`, `'` and `’`. Other non-alphanumerics → `_`. Max 32 characters, cut at a word boundary | **None**: it relies on the parser having already canonicalized the token in stats.pkl | `[x:no]` → `x_no` emoji, else 🚫 + emoji. `[X]`, `[Status]` and other unknown brackets stay as text |
| Website, `norm()` in build_site.py:102 and text.js:4 | Lowercase. Drops whitespace, `_`, `-`, `.`, `'` and `’` (the parser's pre-2026-10-20 rule) | Read from the manifest at build time | `[x:no]` → icon wrapped in `.tok-no`; `:tint`, `:sticker`, `:glow` and `:darkglow` are drawn with build_site's variant pictures (branch work/token-picker, 2026-10-23, §2.7; the plain icon without them, as before), and `share_text` (build_site.py) flattens `no|tint|sticker|glow|darkglow` in any ASCII case (2026-10-23). More lenient than parser and font on purpose (its docstring says so); harmless for display, since it only reads parser output |

Emoji names differ from manifest keys in exactly two cases: `fragile equip` → `fragile_equip`, and
`thunderfury_blessed_blade_of_the_starseeker` → `thunderfury_blessed_blade_of_the`. The 126 emojis are
35 type + 56 star + 35 `_no` (only Types/ icons get `_no`). This was reproduced 2026-10-19 by running the
`emoji_name` logic on the live listing. The emoji constants are owned by **autocroissant-config-and-flags**.
Application emojis belong to whichever bot identity is logged in, so each identity (dev Mac vs production) syncs its
own set. Live Discord upload is untested as of 2026-10-19.

### 1.7 Cross-repo changes: what breaks

| Change in TTSCardMaker | Font | Bot parser | Bot emojis | Website |
|---|---|---|---|---|
| **Add** a PNG | New codepoint after rebuild | Picked up automatically (Types/ listing + manifest) | Uploaded by the next `/update_stats`, startup or `/sync_emojis` | Picked up on next build |
| **Rename** a PNG (e.g. `fire.png` → `flame.png`) | New key and new codepoint. The old key stays, with its glyph skipped. Existing PSDs typed `[fire]` **show letters** | Old `[fire]` tokens become `UNKNOWN ICON TOKEN` (since 2026-10-20 `IconVocabulary.build` ignores manifest entries whose PNG is gone), matching the letters the card now shows. `card.types` names change for image-layer icons | Old `fire`/`fire_no` emojis are deleted by the next `/update_stats` (older ones not in `type_emojis.json` need `/sync_emojis prune:True`). Until then stored `[fire]` tokens keep rendering with the old emoji | `[fire]` in ability text loses its icon (icons are built from the tree, not the manifest) |
| **Delete** a PNG | Glyph skipped, codepoint reserved | Its tokens are flagged `UNKNOWN ICON TOKEN` | Deleted by the next `/update_stats` | Icon gone |
| Add an **alias** (edit the JSON, rebuild) | New spellings | Accepted at next `/update_stats` | n/a (works on canonical names) | Search/render accept it |
| Add a **timing tag** | Edit `badge_tags` | Nothing: text stays `(TAG)` | n/a | Edit `text.js` `tagInfo` and `style.css` |

Rule: **never rename or delete an icon PNG to "fix" a name. Add an alias instead.** If you must rename, the change
spans TTSCardMaker (PNG, rebuilt font and manifest, every PSD that uses the old token or layer name) and the bot
(`/update_stats`, which also deletes the old emojis). Class (d) gates apply: autocroissant-change-control.

