# ttscardmaker-companion: fonts-audit

Part of `ttscardmaker-companion`; index and scope: `../SKILL.md`.

## 3. Missing-fonts audit (2026-10-19, re-checked 2026-10-20)

**Status 2026-10-23: no font is missing.** The owner added BabaUI, the last one (`MDW/Fonts/Baba UI Regular.ttf`, the owner's
file, TTSCardMaker 92b5ae6b), after the Windows/Office faces of 2026-10-21 (a88b232). `python -m commands.font_check
--fonts MDW/Fonts --all .` (AutoCroissant, the fork venv) reads 812 card PSDs against 274 files / 282 faces and reports
"Every font the cards ask for is in MDW/Fonts." The audit below is the 2026-10-20 state.

**File names (owner, 2026-10-23, 92b5ae6b):** each file in `MDW/Fonts` is named after the font's full name
(`Cuphead Memphis Medium.ttf`, `Consolas Bold.ttf`); files of one font keep a version or kind suffix
(`Perpetua Bold 1.00.ttf` / `Perpetua Bold 1.75.ttf`, `EB Garamond Regular (Variable).ttf`). The same commit dropped 3
byte-identical copies.

**Status 2026-10-20 (later):** 7 PostScript names used by cards are still missing on the dev Mac. The CoreText check
(`swift /private/tmp/fontexplore/scripts/installed_fonts.swift`) and a scan of the PostScript name inside every
font file on the Mac (1,780 files, `find_fonts_by_psname.py`) agree.

**Added to `MDW/Fonts/` and installed that day (committed in 54278c1):**
- `Noto Color Emoji SVG.otf`: adobe-fonts/noto-emoji-svg 2.100.
- `Consolas.ttf`, `Consolas Bold.ttf`, `Consolas Italic.ttf`, `Consolas Bold Italic.ttf` (Consolas 5.22, four styles) and `Cambria.ttc` /
  `Cambria Bold.ttf`, `Cambria Italic.ttf`, `Cambria Bold Italic.ttf` (Cambria 5.96):
  - Extracted with macOS `bsdtar` from Microsoft's free PowerPoint Viewer (`PowerPointViewer.exe` → `ppviewer.cab`).
  - Fetched from the Internet Archive copy of the original download.microsoft.com URL; SHA-256 `249473568eba7a1e4f95498acba594e0f42e6581add4dead70c1dfb908a09423`.
  - The cabinet also holds Calibri (already in MDW), Candara, Constantia, Corbel and Meiryo, which no card uses.
- `MyriadPro-Regular.otf` (2.106): the copy bundled with Photoshop 2023. The Civilization VI copies are byte-identical.

**Still missing then** (visible runs; all added since, the last on 2026-10-23):

| Font | Visible runs | Where it could come from |
|---|---|---|
| Javanese Text | 15 | Windows |
| Pristina | 10 | Office |
| Papyrus-Regular | 5 | Windows Office version; the Mac's own Papyrus is PostScript `Papyrus` |
| OCR A Extended | 5 | Office |
| BabaUI | 4 | Unknown then; the owner's file, added 2026-10-23 (92b5ae6b) |
| Elephant | 1 | Office |
| MyriadArabic | 0 | Adobe Fonts. Apple's private 26-glyph subset was deliberately not added: installed as a user font it could be picked for real Arabic text and show empty boxes |

A missing font only matters when someone edits that text layer; the stored rendering stays.

**Method.** Scripts are in `/private/tmp/fontexplore/scripts/` (scratch); results are in `build/missing_fonts.json`,
`missing_detail.json` and `missing_fonts_by_card.md`.
1. For every PSD outside `MDW/` and `Markers/`, open it with psd-tools.
2. For each text layer, collect the **exact** PostScript name of every style run:
   `layer.resource_dict["FontSet"][run.StyleSheet.StyleSheetData.Font]["Name"].value`. Use `.value`, not `str()`.
   The first pass used `str()`, mis-parsed names containing apostrophes, and reported 27 instead of 25.
3. Compare against the PostScript names (name ID 6) of every font file in `MDW/Fonts/`.

A quick byte-scan alternative (`all_fontset_names.py`, regex over `/FontSet … /Name (þÿ…)`) found 158 distinct names,
including `AdobeInvisFont`. **25 PostScript names are used in card text but not supplied by MDW/Fonts:**

| Where to get it | Fonts (cards affected) |
|---|---|
| Photoshop bundles it privately (fine in Photoshop, absent elsewhere) | `MyriadPro-Regular` (18): Photoshop 2023 ships `Contents/Required/PDFL/Resource/Fonts/MyriadPro-Regular.otf`; it is also on Adobe Fonts |
| Adobe Fonts (activate in Creative Cloud; verified listings 2026-10-20) | `Consolas`, `Consolas-Bold`, `Consolas-Italic` (46/46/37: **the whole rulebook**), `Cambria` (1), `JavaneseText` (4: the Croissant cards, Magnum Opus), `MyriadArabic-Regular` (6; only on invisible characters such as a leading U+FEFF, so harmless) |
| Free download, **installed 2026-10-20** | `NotoColorEmoji-SVG` (1 card + 2 rulebook pages): adobe-fonts/noto-emoji-svg release 2.100, Apache-2.0, in `~/Library/Fonts` and copied to `MDW/Fonts/` (committed in 54278c1) |
| Microsoft Office for Windows only (not on Adobe Fonts) | `Pristina-Regular` (2), `Elephant-Regular` (1, a single apostrophe), `OCRAExtended` (1). Copy PRISTINA.TTF, ELEPHNT.TTF and OCRAEXT.TTF from `C:\Windows\Fonts` on a PC with Office (done 2026-10-21, a88b232; in the repo as `Pristina.ttf`, `Elephant.ttf`, `OCR A Extended.ttf`). `Century` was found and installed on 2026-10-19 |
| Font Book can download and activate | `BookAntiqua` (1), `CenturyGothic-Bold` (1) |
| macOS ships it (`/System/Library/Fonts/Supplemental`) | `ArialMT` (4), `ArialNarrow` (1), `ArialNarrow-Bold` (1), `ComicSansMS` (4), `ComicSansMS-Bold` (2), `Impact` (3), `TimesNewRomanPSMT` (7), `MicrosoftSansSerif` (1) |
| Near-miss | `Papyrus-Regular` (1: Papyrus): macOS's Papyrus.ttc is named `Papyrus`, so Photoshop still reports it missing. `Kung-Fu-Panda` (4): very likely the repo's `Kung Fu Panda Regular.ttf`, whose PostScript name is `Kung Fu Panda`, so it does not satisfy the lookup. 2026-10-23: renamed to `Kung-Fu-Panda` (work/kfp-name be8c96ff), and the Windows `Papyrus.ttf` is `Papyrus-Regular`, so both resolve exactly and the aliases are gone |
| Unknown source | `BabaUI` (1: Baba). Nothing by that name online (2026-10-20). It is presumably extracted from the game *Baba Is You*, which isn't in the dev Mac's Steam library. The closest public font is the itch.io "Unofficial BIY font", which has a different name, so Photoshop wouldn't match it. Added 2026-10-23: the owner's own file, `MDW/Fonts/Baba UI Regular.ttf` (92b5ae6b) |

Recommendations:
- (a) Before editing rulebook PSDs, activate Consolas through Adobe Fonts, or Photoshop will substitute and reflow.
- (b) The owner's call (2026-10-20): "for any fonts you find, add them to the fonts folder, there isnt any issue with
  having them in that folder." So found fonts, commercial ones included, go into `MDW/Fonts/` (and get installed).
  Note: the card-browser workflow checks out only `site/` (with the four hand-kept website files), `Types/` and the
  font manifest, and it publishes
  only `site/dist`, so `MDW/Fonts/` never goes onto the website. It is in the GitHub repo.
- (c) The audit only reads text layers, so the parser is unaffected by missing fonts. psd-tools reads stored text,
  not rendered glyphs.

**Push guard (2026-10-21).** Since 2026-10-25 the font check and the card check below are steps of `card-guards.yml`'s
check job (one install, one PSD download), whatever `CARD_GUARDS` says, each still posting its own report at once (the
guards' fixes and post follow it; the quiet window went 2026-11-03); what follows describes them as `font-check.yml` and `card-check.yml` ran
them until then. `.github/workflows/font-check.yml` ran AutoCroissant's `commands/font_check.py` on every
push to main that changes a PSD or `MDW/Fonts/` (and by hand; `all` scans every card by blob, ~813 downloads): the PSDs
the push changed come by blob sha through the API, the fonts folder is a sparse checkout cached by its tree sha, the bot
files come from `bobberlington/AutoCroissant` (`font_check.py`, `github_api.py`, `global_config.py`; pip `psd-tools
fonttools requests`; since 2026-10-24, branch work/py314: `requirements-cards.txt` too, the fork from the card workflows'
wheel cache on Python 3.14). It reads the visible type layers' StyleRun fonts (plus the Normal sheet's default when no run covers
the text; an empty layer asks for nothing; hidden layers are ignored) and resolves them against the PostScript names (name
ID 6, else 4, else 1, as FreeType reports them: `Kung Fu Panda` -> KungFuPanda) of every top-level font file, exactly
(no aliases or loose matches since 2026-10-23, owner: "change the fonts to the exact ones and delete the aliases"). Findings exit 0 and go to the job summary, then,
when the repo secret `DISCORD_STANDARDS_WEBHOOK` is set (the standards channel since the owner's ruling of 2026-10-22;
`DISCORD_FONT_WEBHOOK`, the font channel, before, now deleted; the URL is in no file), one Discord
message, then a comment on the
commit (`permissions: contents: write`). The message: `<@&546427268751294475>` once, then per (author, font) "<login> has pushed a card
without adding the <font> font to MDW/Fonts, bite this user." with the cards and layers indented below; `allowed_mentions`
is that role only (the only role ping of the checks' posts; card-check and card-guards ping nobody, owner 2026-10-23). It never reverts or rejects; a failed webhook call only warns; a force push whose old head is gone checks the head commit's files. No developer-to-Discord mapping: the
author is the commit's GitHub login, else the pusher. The bot's `/fonts` runs the same check over the whole repo
(autocroissant-run-and-operate §7). State on 2026-10-21 (`--all` over the checkout, 133 s, 813 PSDs): six faces (BabaUI,
Elephant-Regular, JavaneseText, MyriadArabic-Regular, OCRAExtended, Pristina-Regular) on 15 cards, 29 visible layers (30
with Baba's hidden `Name`); the ten Mac-only faces are in `MDW/Fonts` since fb37995 + ec3a6f1 and Papyrus-Regular /
Kung-Fu-Panda resolved through aliases until 2026-10-23. State on 2026-10-23 (TTSCardMaker 92b5ae6b, BabaUI added, plus
work/kfp-name be8c96ff: `Kung Fu Panda Regular.ttf` renamed to PostScript `Kung-Fu-Panda`, the name the 4 cards ask for;
`Papyrus.ttf` is `Papyrus-Regular` already): exact names only, 812 PSDs against 274 files / 282 faces, nothing missing
(7 s with the process pool). Later standardization rules (AutoCroissant
docs/Campaigns/CARD_STANDARDIZATION_CAMPAIGN.md section 5) take this Action's shape. **Rule 2, the card check (2026-10-21):**
`.github/workflows/card-check.yml` runs AutoCroissant's `commands/card_check.py` on every push changing a PSD, `site/Card Edits.json`
or `Types/` (and by hand with `all`): the pushed PSDs by blob sha, Types/, the icon manifest and the edits file from the pushed tree,
no card-repo checkout at all; the bot files are `card_check.SPARSE_FILES` (card_check, font_check, github_api, psd_parser,
card_models, card_edits, global_config; pip `psd-tools fonttools requests`; since 2026-10-24, branch work/py314:
requirements-cards.txt in the list and the fork from the card workflows' wheel cache on Python 3.14). It reports what `/update_stats` prints for each card
(the parser's own notes such as NO STARS FOUND, NO STATS FOUND are also the website's Parser notes; the
validator's HP/DEF/ATK/SPD NOT FOUND, STATS TOO HIGH, UNKNOWN TYPE are printed only), after the card's
edits entry. Same three outputs and the same secret, but no ping; the Discord line is plain: "<login> has pushed <card>
with: <note>; <note>." An unreadable PSD or a failed API call is one error line, exit 0 (both checkers since 2026-10-21).
The first whole-repo dispatch ran on 2026-10-21 (run 39690899334; expected: Bubble and God_Tamer NO STARS FOUND, 20_Creature_Types
MISSPELT TYPE: tornado, Tainted_Lazarus, Pix, Twin_Emperors SEVERAL CREATURES, Computer_Virus HP/DEF/ATK/SPD NOT FOUND).

