# autocroissant-diagnostics-and-tooling: layers-and-parse

Part of `autocroissant-diagnostics-and-tooling`; index and scope: `../SKILL.md`.

## 1. dump_psd_layers.py — what is physically in the PSD

**Purpose**: print the layer tree exactly as the parser will see it — name, kind, visibility,
pixel presence, bbox — plus (with `--text`) the raw engine text of every text layer. This is
step 1 of any "card parsed wrong" investigation: before blaming the parser, confirm what the
file contains. Needs only `psd-tools`; no `config.py`, no bot imports, no noise lines, works on
any PSD anywhere.

**Invocation** (from repo root):

```bash
$P .claude/skills/autocroissant-diagnostics-and-tooling/scripts/dump_psd_layers.py \
  "$HOME/Desktop/TTSCardMaker/Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd" --text
```

**Annotated output** (The Lich King, re-measured 2026-10-23 at TTSCardMaker a7d1fe56; excerpted):

```
PSD: /Users/michaelsrouji/Desktop/TTSCardMaker/Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd
size: 1200 x 2400  (mid-y at ratio 0.5 = 1200)          <- midline: icons above = creature types,
                                                            below = inline-injection candidates
layer (indent = depth)                    kind        vis  pix  bbox
Types                                     group       True False (18, 21, 159, 308)
  Ice                                     pixel       True True (21, 158, 156, 308)   <- above mid-y
  Undead                                  pixel       True True (18, 21, 159, 135)    <- above mid-y
Stats Bars                                group       True False (360, 1200, 1173, 1662)
  Darks                                   group       True False (0, 0, 0, 0)
    SPD Dark                              group       True False (0, 0, 0, 0)
      5                                   exposure    True False (0, 0, 0, 0)   <- the ONE visible
      6                                   exposure    False False (0, 0, 0, 0)     digit => spd=5
...
  Ability                                 type        True True (23, 1767, 1176, 2293)
     TEXT: "'(OFS) Equip Frostmourne.\\r...These minions die at the end of their turn.\\rMinions inherit [undead].\\r'"
...
Undead                                    smartobject False True (734, 2239, 808, 2299) <- hidden since the
                                                                     2026-10-22 batch: the font token prints it
```

**Interpretation guide**:

| Column / line | Meaning |
|---|---|
| `size` + `mid-y` | The midline that splits type icons into creature-types (above) vs inline candidates (below). NOTE: this script hardcodes ratio 0.5 in the printout; `gap_trace.py` imports the real `TYPE_REGION_RATIO`. If the constant ever changes, trust gap_trace's value. |
| `kind` | psd-tools layer kind. `type` means a TEXT layer (yes, confusingly). `group`, `pixel`, `smartobject`, `exposure`, `shape` are the others you'll see. |
| `vis` | `is_visible()`. Visibility drives stat digits (only VISIBLE digit layers count, per bar row: see impossibility-cards-reference §3.4) and star counting. A stat "missing" is often a digit layer someone toggled off. |
| `pix` | `has_pixels()`. Star counting and type icons need pixel presence. |
| `bbox` | `(x1, y1, x2, y2)`. Compare y1 against mid-y to predict which side of the midline the parser puts an icon on. |
| `TEXT:` (with `--text`) | Raw engine text before cleanup. Line breaks are `\r` (the parser converts to `\n`). Runs of 3+ literal spaces are the injection gaps — count them here to predict gap_trace's `<GAP:n>` markers. |

Note the two "Undead" layers above: the pixel layer inside `Types` at y=21 (above midline →
goes to the card's `types` list) and the smartobject at y=2239 (below midline). Until the standardization batch
(TTSCardMaker 1c24dd48, 2026-10-22) that smartobject was visible and filled the 7-space gap of
"Minions inherit       ." as an inline `[undead]`; since then the text holds the stoogedings token `[undead]` and
the icon layer is hidden, so the card no longer exercises gap injection. Same name, two different roles,
distinguished purely by position: the heart of most mis-parse investigations on cards that still use icon layers.

**Failure modes**: file not found → prints usage/traceback; PSD outside the clone is fine
(this tool is location-agnostic). No exit-code contract beyond 0/1-on-missing-args.

**Questions it answers**: Is the layer named what the parser expects? Is it visible? Which side
of the midline is it on? What does the raw text (and its gap spacing) actually contain?

---

## 2. parse_one.py — what the card data build would extract for one card

**Purpose**: run ONE PSD through the real bot parser (`PSDParser.parse` + `CardValidator.validate`)
without Discord, without the network, and without writing anything. Fastest way to see the
full extracted `CardInfo` and validator problems for a single card.

**Invocation** (from repo root; absolute or `~/` path — relative paths resolve against the repo
root and will fail, see Shared mechanics):

```bash
$P .claude/skills/autocroissant-diagnostics-and-tooling/scripts/parse_one.py \
  ~/Desktop/TTSCardMaker/Auxiliary/Minions/Mini_Doomer.psd
```

**Annotated output** (Mini Doomer, fresh mode, verified 2026-07-11; the types line changed 2026-10-19):

```
known types (35): ['active', 'attack', ... 'water', 'wind']
                       ^- 35 since 2026-10-19. Before that, a macOS .DS_Store leaked in and
                          the count was 36 (fixed: the clone vocabulary skips dotfiles).
relative path: Auxiliary/Minions/Mini_Doomer.psd     <- computed CORRECTLY by this script
--------------------------------------------------------------------------------
type        : minion
path        : Auxiliary/Minions/Mini_Doomer.psd
timestamp   : 0.0          <- always 0.0 here: timestamps are set by the traverser,
                              not the parser. Never read timestamp from this output.
stars       : 2
types       : ['wind', 'defensive_minion', 'light']
hp          : 5
def         : 2
atk         : 5
spd         : 5
ability:
========================================
Has stats equal to the base stats -2 of the creature that summoned it. 
(BOT) Die.
========================================
validator problems: NONE
```

**Interpretation guide**:

- `known types (N)` — the type vocabulary populated from the clone's `Types/` folder. If a type
  icon "isn't detected", first check its lowercased layer name is in this list.
- `relative path` — computed with `relpath` against the clone root, the same way the local traversal
  did it from 2026-10-19 until local mode was archived on 2026-10-20 (now on branch `archive/local-update-stats`).
  Before that fix local mode computed it wrong (the removeprefix bug, autocroissant-failure-archaeology
  Entry 1). It matches the repo-relative paths `/update_stats` stores from the GitHub tree.
- **Icon font (2026-10-20).** parse_one.py, gap_trace.py and parse_all_ns.py build the vocabulary with
  `commands.card_check.clone_vocabulary(clone_root)` (since 2026-11-09; `CardBuild._icons_from_local`, which they
  called before, was deleted 2026-11-06 in 3bf99d74 and they crashed until then), so the stoogedings vocabulary
  (Types/ and Types/Stars/ names, manifest aliases and codepoints) matches what the build reads from the
  GitHub tree (`_icons_from_response`; card_check's `vocabulary` reads paths the same way), and cards typed in the
  font parse as in production. gap_trace.py calls `_process_layer` with the parser's titles, header and psd
  (since 2026-11-12).
- Field lines — `CardInfo.to_dict()` output. Empty fields are OMITTED (to_dict drops
  ability/stars/subtype/series/types/author/problems when empty and stats when invalid), so a
  fresh parse showing no `author:`/`series:` line is normal, not a bug.
- `ability` block between `===` fences — byte-for-byte what would be stored. Trailing spaces and
  blank runs are LOAD-BEARING (they are the injection signal; see the whitespace saga in
  autocroissant-failure-archaeology). Golden check: The Freezer's ability from
  `parse_one.py ~/Desktop/TTSCardMaker/"Field/1 Stars/The_Freezer.psd"` matches its stats.pkl
  entry character-for-character (verified 2026-07-11).
- `validator problems` — exactly what `/update_stats` would record in `card.problems`.

**`--with-db` vs fresh** (verified 2026-07-11): `PSDParser.parse` preserves `author`,
`series` and (since 2026-10-20) `subseries` from an existing DB entry when they are non-empty (psd_parser.py, the
"Preserve author and series" block in `parse()` — grep below). Default (fresh) parses against an
empty DB: no preservation, so Mini Doomer fresh shows neither field, while
`--with-db` adds `series: Kirby` and `author: Chestnut` and prints
`(loaded card_data/: 819 cards -- author/series preservation active)` (it read stats.pkl until 2026-10-25; 813 on
2026-07-11).
Rule of thumb: use **fresh** to test pure extraction; use **`--with-db`** when comparing
field-for-field against the stored entry (otherwise author/series will look like regressions).

**Failure modes**: needs the clone at `~/Desktop/TTSCardMaker`;
relative argv paths fail (resolve against repo root); a PSD outside the clone prints a WARNING
and classifies as UNKNOWN (classification is folder-based).

**Questions it answers**: What exactly would the parser extract? Would the validator flag it?
Did my parser edit change this card's output (run before/after and diff the two outputs)?

---
