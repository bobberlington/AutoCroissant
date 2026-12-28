# autocroissant-psd-extraction-campaign: goal-and-scoreboard

Part of `autocroissant-psd-extraction-campaign`; index and scope: `../SKILL.md`.

This is the executable campaign for the project's hardest live problem (owner-stated 2026-07-11):
extracting ability text, type icons, and stats from the ~904 card PSDs in `~/Desktop/TTSCardMaker`.

**The goal ("perfect extraction")**: 100% correct ability/type/stat extraction, with **zero
per-card exclusion lists**. None is left: the 21 hardcoded names of `ABILITY_EXCLUSIONS` went on 2026-11-09 (its
last reader, the guards' R3 waiver, had no card left to waive) and the 5 `EXCESSIVE_STAT_EXCLUSIONS` on 2026-10-21,
replaced by the website's per-card `allow_high_stats`. The traversal bug that made local-mode
`/update_stats` dangerous was fixed on 2026-10-19 (Phase 0). The campaign removes the remaining
props without breaking the 769 PSDs that parse correctly today (777 cards, 2026-11-21; 812 PSDs on 2026-10-23).

**New lever since 2026-10-19: the stoogedings icon font.** A card whose inline icons are typed as
`[fire]` tokens in the font needs no gap guessing at all; the parser reads the tokens directly
(impossibility-cards-reference §4.1). Adoption, measured from `psd_details.json` at the 2026-10-23 05:00 run (813 PSD
records, before batch B2's ~219 re-parses): 275 PSDs have text in stoogedings; the records' `icons` field reads
`tokens` 45, `mixed` 230, `images` 470, `none` 68. The standardization batches did the migration (242 cards pushed
2026-10-22, queue A, batch B2 7fd2aa30 on 2026-10-23). `icons` is the measure from now on: the 470 `images` cards (and
the image half of the `mixed` ones) still rely on gap injection, so Options 2-3 (`solutions-and-wrong-paths.md`) matter for them. Migrating a
card is card-content work in TTSCardMaker (ttscardmaker-companion §5).

**Success is MEASURED, never judged by eye.** Every phase ends at a gate with an expected number.
If your run shows a different number, take the branch — do not rationalize and continue.

Rules of engagement:

- All Phase 0–2 commands are read-only and safe to run from the repo root
  (`/Users/michaelsrouji/Desktop/AutoCroissant`). They never write a pickle.
- Anything that calls `update_stats()` or saves pickles runs ONLY in a sandbox copy
  (procedure owned by **autocroissant-validation-and-qa**). Never against the live repo.
- Code changes ship through **autocroissant-change-control**. This skill decides WHAT to try and
  what numbers prove it; those skills own HOW to land it.
- Since 2026-10-20 module imports print no token-presence line (only main.py does); the
  `2>&1 | grep -v "Git token"` filters below are harmless leftovers.

Glossary (used throughout):

| Term | Meaning |
|---|---|
| gap | A run of 3+ spaces in ability text (`_gap_pattern`, psd_parser.py:348 as of 2026-10-23) where a type icon visually sits |
| icon | Any visible layer with pixels whose lowercased name is in `all_types` (psd_parser.py:627; `all_types` is populated from TTSCardMaker `Types/` — pixel or smartobject kind both count) |
| token | Since 2026-10-19: a `[name]` typed in the stoogedings font, read directly by the parser — no gap needed (impossibility-cards-reference §4.1) |
| midline | `card_mid_y = height * TYPE_REGION_RATIO(0.5)` (psd_parser.py:28, 711). Icons above it = creature-type tags (`card.types`); below it = candidates for inline injection into ability text |
| injection | Replacing gaps with ` [typename] ` line by line (`_inject_type_names`, psd_parser.py:1007) |
| leftover-append | When kept icons outnumber gaps, the extras are appended to the last line (psd_parser.py:1045); since 2026-11-09 only icons within 80 px of an Ability layer's box are kept (`_in_span`, the first bbox-anchored step) |
| sweep | One `update_stats()` traversal (GitHub trees API; the local dir walk is archived) that reparses changed cards |
| sandbox | A scratch copy of this repo + pickles where sweeps may write; see autocroissant-validation-and-qa |
| golden card | A card whose full expected parse is pinned in this skill and byte-checked after every change |

## The scoreboard

Append a dated row whenever you re-measure (commands per metric in "Provenance and maintenance").
This table IS the campaign's progress record.

| Date | stats.pkl cards | Stored problem cards | Re-validation problems | ABILITY_EXCLUSIONS | STAT_EXCLUSIONS | Empty-string abilities | Residual-gap cards | Goldens byte-equal |
|---|---|---|---|---|---|---|---|---|
| 2026-07-11 | 813 | 1 | 5 | 18 | 5 | 20 | 10 | 3/3 |
| 2026-10-23 | 818 | 0 | 1 | 21 | — | 20 | 10 | 3/3 |
| 2026-11-09 | 776 | 0 | 0 | 0 | — | 21 | 4 | 10/10 |
| 2026-11-21 | 777 | 0 | 0 | 0 | — | 21 | 3 | 10/10 |
| (target) | tracks TTSCardMaker | true content errors only | == stored problems | 0 | 0 | tracked, explained | legit layouts only | N/N, N growing |

The 2026-10-23 row: measured at PICKLE a7c310e with `~/.venvs/ac-py314-fork` (Gates 1c-1e). ABILITY_EXCLUSIONS went
18 -> 21 on 2026-10-21 (e4e0a58, 14:46, "Three blank-ability minions excluded; tornado is wind": Anubisath Guardian,
Qiraji Soldier, Silithid): registered debt, the exclusion treadmill this campaign exists to stop. The stat list is
gone (`allow_high_stats` in Card Edits.json since 2026-10-21). Goldens are 3/3 all-True with or without the icon
vocabulary. Inventory: 818 cards (812 PSDs plus 6 alt-art duplicate rows), item 188, field 49, newest Clot White.

The 2026-11-09 row: db/stats.json on the data branch (6e5aa2ae), AC fa3a152e. ABILITY_EXCLUSIONS 21 -> 0: the
validator stopped reading it on 2026-10-25 (cards need no ability), and after the 11-09 hidden-layer clean-up no live
card has a hidden Ability layer, so the guards' R3 waiver changed nothing (`card_standards.check` on all 768 live
PSDs at TC ea2fee7b: identical with and without it). The 21 empty abilities are exactly its 21 names. Re-validation
0 (Computer Virus has stat rows since 11-08); residual gaps 4 (Michael's Blessing, Miracle Matter, Pile Of Swords,
Warcraftian Hunter); goldens 10/10 (`tests/test_parser_goldens.py`).

Round 8 (2026-11-09, TC f8f8417a): a fresh parse of the 768 live PSDs has 0 errors and 0 problems and differs from
db/stats.json only on the 4 cards of the accepted re-parse (Tainted Lazarus, Miracle Matter, Twin Emperors, Flip).
After it, residual gaps go 4 -> 3 (Michael's Blessing, Pile Of Swords, Warcraftian Hunter: layout gaps). The 21 empty
abilities are blank on the card too. OCR of the PNGs (macOS Vision, 763 cards) in both directions finds only art text
and badge noise. Dry for code: no parser rule. Latent only: `_inject_type_names` still strips a line-ending
apostrophe (`rstrip(" '\n")`, cdfecea7); no Ability line in live, MDW/Unfinished or Morgue PSDs ends in one.

The 2026-11-21 row: data e111f436 (all 769 PSD records at details v13), AC ea0db694, Gates 1a-1e with the fork venv;
777 cards (creature 302, item 189, minion 92), 130 archived, newest Beholster; residual gaps Michael's Blessing, Pile Of
Swords, Warcraftian Hunter (layout gaps); 21 cards have no ability text (19 empty Ability layers on 18 minions were
deleted on 2026-11-13, TC aae40f87 and siblings; the bake counts an empty one as none, AC 411eb821). `PARSER_VERSION`
stays 7. The session's parser rules (2026-11-11..19): bars drawn over old ones hide them (460a4881); a tagged layer name
'<name> #N' names a duplicate picture, hidden tags refused (7bf13cf9, 15a88dbb); a linked star icon outside Stars counts
(12c94bd9, Hero Cap 3 stars); other creatures' header icons are types (e1b2e716, Tainted Lazarus light + undead); a
title's case twin prints once (781c9931, Grapes). A fresh parse of every live PSD on 2026-11-19 (768 PSDs, 776 parses):
0 errors, only Grapes changed.

Metric definitions (verified 2026-07-11; counts updated 2026-10-23):

- **Stored problem cards**: entries in stats.pkl whose `problem` field is non-empty. Today 0 (20_Creature_Types has a
  `wind` layer since TTSCardMaker 100511d3); on 2026-07-11 exactly 1, `20 Creature Types` (`MISSPELT TYPE: tornado`),
  a content flag in the source PSD, not a parser bug.
- **Re-validation problems**: cards that fail `CardValidator.validate` when run over today's stored
  data. Today 1 (Computer Virus: all four stats NOT FOUND, since 2026-10-26 one parse-time `NO STATS FOUND` stored at its next
  re-parse; the owner adds its stat bars); 5 on 2026-07-11 — the stored count undercounts because the pickle stores only parse-time problems
  (`NO ABILITY LAYER`, `MISSPELT TYPE` until 2026-11-12, `NO STATS FOUND` since 2026-10-26); validator-computed problems
  (`HP/DEF/ATK/SPD NOT FOUND`, `STATS TOO HIGH`) are reported to Discord during a sweep but never
  stored. The 2026-07-11 five: `20 Creature Types`, `Computer Virus` (all four stats NOT FOUND),
  `Anubisath Guardian`, `Qiraji Soldier`, `Silithid` (ABILITY TEXT NOT FOUND — blank minions then not in
  the exclusion list; added to it on 2026-10-21).
- **Empty-string abilities**: cards with `ability == ""` (an Ability text layer exists but is blank).
  Today 20 = every ABILITY_EXCLUSIONS name except `Shadow Duelist` (the 3 WoW minions included). Shadow Duelist had
  text from its hidden Ability layer; since 2026-10-22 a hidden Ability layer counts only when its words are printed
  (`PSDParser._relaid`; since 2026-11-12 a hidden Ability layer never counts), so it parses to "" and the exclusion is live, but its stored text waits for
  `/update_stats cards:Shadow Duelist` (it prints no ability).
- **Residual-gap cards**: cards whose STORED ability still contains a 3+ space run (a gap that
  received no icon). Today 10 (unchanged until the `cards:` re-parse of the padding fix): 00 Table of Contents,
  04 Table3, 06 Reading Cards, 08 Global Turn (rule pages, not cards since 2026-10-30) + `Michael's Blessing`,
  `Miracle Matter`, `Pile Of Swords`, `Twin Emperors`, `Warcraftian Druid`, `Warcraftian Hunter`.
  These 6 are the standing Phase 2 suspect list. 2026-10-23 (fixes-1023): a line's leading gap no type fills is
  dropped as padding, so after a re-parse Twin Emperors and Warcraftian Druid have none; Michael's Blessing,
  Pile Of Swords and Warcraftian Hunter keep their mid-line gaps; Miracle Matter keeps only blank icon-row lines
  (the gaps before its forms, the sole sign of its unnamed icon layers, go: a card fix).
- **Goldens**: Mini Doomer, The Freezer, The Lich King (inventory owned by
  autocroissant-validation-and-qa; expected values pinned below).

---
