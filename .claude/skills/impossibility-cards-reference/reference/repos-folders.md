# impossibility-cards-reference: repos-folders

Part of `impossibility-cards-reference`; index and scope: `../SKILL.md`.

## 1. What the game and the two repos are

"Impossibility Simulator" is a homemade card game. Its data lives in a separate GitHub repo,
`MichaelJSr/TTSCardMaker`, whose README opens: "A Tabletop-Simulator port of a card game created by
https://github.com/JasonBechdolt and maintained by friends since middle school." Each card is a
Photoshop file (`.psd`, the editable source of truth) with a rendered `.png` sibling (the image the
bot posts in Discord, served from `raw.githubusercontent.com`). TTSCardMaker is cloned at
`~/Desktop/TTSCardMaker` — that path is the documented convention, set as `LOCAL_DIR_LOC` in
`global_config.py:5`. AutoCroissant's builder (`commands/card_data.py`, run by TTSCardMaker's Card sync Action)
parses the PSDs into the card data (`db/` JSON on TTSCardMaker's `data` branch: `stats.json`, `old_stats.json`; this
repo's `stats.pkl` / `old_stats.pkl` until 2026-10-25), and the bot syncs that data and answers queries against it (the
clone still serves the offline diagnostics scripts).

Scale, measured 2026-07-11: 904 PSDs and 1003 PNGs in the clone; 813 entries in `stats.pkl`.
The books balance exactly: 904 − 90 (`MDW/`, excluded) − 1 (`Auxiliary/Markers/`, excluded) = 813
non-excluded PSDs, all with unique names.

**Card identity**: a card's name is its PSD filename with underscores turned into spaces
(`The_Freezer.psd` → "The Freezer"; `card_name`, `commands/card_models.py:259`). Names are the keys of
`stats.pkl` and the index of the query dataframes. Two PSDs with the same basename would silently
share one entry — today there are none outside the excluded folders.

## 2. Folder taxonomy → card classification

`CardClassifier.classify` (`commands/psd_parser.py:315-412`) derives a card's type and several
fields purely from its repo-relative path. Every row below was verified against the code and the
live folder tree.

| Path pattern | `type` | Extra fields | Stars come from |
|---|---|---|---|
| `MDW/...` | `MDW`, ability forced `None` | — | — (excluded from traversal anyway, see below) |
| `Field/<N Stars>/x.psd` | `field` | — | leaf folder name |
| `Items/<Subtype>/<N Stars>/x.psd` | `item` | `subtype` = `<Subtype>`.lower() | leaf folder name |
| `Creatures/<Series>/<N Stars>/x.psd` | `creature` | `series`: the stored one, else the one series the folder's other cards carry, else none (`PSDParser.folder_series`, 2026-11-22; `<Series>`.lower() before, now read as none); hp/def/atk/spd seeded −1 | leaf folder name |
| `N.M.E/x.psd` | `nme` | `subtype` from its header's item-type icon, as `aux item` (its `nme` icon is none) | PSD star layers |
| `Auxiliary/Minions/x.psd` | `minion` | hp/def/atk/spd seeded −1 | PSD star layers |
| `Auxiliary/Items/x.psd` | `aux item` | `subtype` from its header's item-type icon (2026-11-08, below) | PSD star layers |
| `Auxiliary/Status Effects/Debuffs/<N Stars>/x.psd` | `debuff` | — | leaf folder name |
| `Auxiliary/Status Effects/Buffs/x.psd` | `buff` | — | none |
| `Auxiliary/<AnythingElse>/x.psd` (fall-through) | literal leaf folder, lowercased | — | none |
| anything else | `unknown` | — | none |

An auxiliary item's `subtype` (owner 2026-11-08), and an N.M.E. item's (2026-11-15), is its header's item-type icon
named as the `Items/` folders (`card_models.AUX_ITEM_TYPES`: Equip and Fragile Equip -> equip, Food -> heal, Active,
Attack, Infliction, Deploy, Support, Counter, Negation as named, Field -> `field`, an item type of its own); of two icons
the first in reading order of their drawn pixels (`PSDParser._aux_item_type`: Magnum Opus active, Salt heal, Electric
Dart attack). The stored `subtype` is that one, but `subtype==`/`~` and the website count an item at each item type it
prints (`card_models.item_types`, site grid.js `itemTypes`; 2026-11-19): the 9 dual items (Salt heal + infliction, Life
Shroom heal + equip, ...), as the TTS decks do.

`subseries` (2026-10-20) never comes from the folder or the PSD: only Card Edits.json sets it (the website; `/update_metadata` until 2026-10-25), and a
re-parse keeps it like `author` and `series` (§6).

Observed live subtrees (2026-07-11): `Items/` subtypes = Active, Attack, Counter, Deploy, Equip,
Heal, Infliction, Negation, Support; `Field/` and `Items/*/` have `1 Stars`..`4 Stars`; Creatures
series (24 of them: BTD, Kirby, Souls, World Of Warcraft, ...) have star folders in roughly the
`2 Stars`..`5 Stars` range; `Auxiliary/` contains Creatures, Items, Markers, Minions, Rulebook,
Status Effects. On 2026-10-30 the Photoshop rule pages moved to `MDW/Old Rules/` and Markers to `MDW/Assets/Markers/`.

**The stars parse** (`CardClassifier._stars`, psd_parser.py:368-373; called at 348, 353, 380, 406) is:

```python
"stars": CardClassifier._stars(folders[len(folders) - 1])     # int(folder.split()[0]); a blank folder raises ValueError
```

i.e. the integer prefix of the LEAF folder name ("3 Stars" → 3). Consequence: for Field, Items,
Creatures, and Debuffs, the leaf folder MUST start with an integer or `classify` raises
`ValueError`. (The `x[len(x)-1]` instead of `x[-1]` is the repo's old Cython negative-indexing ban (nothing compiled since 2026-11-11) —
see `autocroissant-build-and-env`; do not "clean it up".)

**Stars from the PSD instead**: for `Auxiliary/Items`, `Auxiliary/Minions`, and `N.M.E` (exactly
these three, matched as substrings of the relative path), stars are COUNTED from the PSD: `PSDParser._count_stars`,
since 2026-10-20.
- **Search area:** every outermost visible group with "stars" in its name (`_star_groups`).
- **Counting** (`PSDParser.stars_drawn`, since 2026-10-26, PARSER_VERSION 5; the bake's plans call the same code):
  the visible layers that can draw (`star_leaf`: pixel, smart object, shape or text; not clipped, so Kyle's Color Fills
  are not stars; no fill or adjustment layer; no type icon, Toy Freddy's Machine) give pieces: each layer's *core*, the
  box of pixels over half opaque times its pixel mask (`STAR_CORE_ALPHA` 129/255 since 2026-10-26: Leshy's painted
  128 shadow strips are no part of its drops; `_core_box`), or one box per separate
  shape when one layer draws several alike (`star_pieces`: Grimora's row). Pieces whose centre is above the midline
  are judged together (`star_sets`): the commonest size is the stars'; a piece on a star's spot is that star drawn
  twice (Living Bread's copies: 2, not 4); one overlapping a star by 20% of the smaller box is part of it (glows, moss);
  a lone one 0.5-2 times a star's size is a star; the rest is art (Toy Chica's LINE, Auto Croissant's cat).
  Overlapping stars stay apart (Zoltan, the dice faces of Nightmare and The Lich King). Layers named after a
  `Types/Stars` icon outside the groups count too, when star-sized and above the midline (Massive Moss Charger's two
  'Hk star': 4, not 2), as do smart objects linking such an icon's file (`psd_regions.linked_name`) not named after a
  type icon (Hero Cap's two 'Mother', Starstorm.png: 3, not 1; not Thunderfury's 'Equip'). Stars below the midline
  (Tainted Lazarus's dead form) are not counted. The bake (Lane 3, 2026-10-26, `psd_edit.plan_stars`) lays stars
  outside the group out with it (Nosk, Massive Moss Charger), takes a star drawn twice on one spot as one (Tainted
  Eden, Living Bread), splits one layer drawing several into masked copies (`split_stars`: Grimora, Dimension D),
  keeps a row centred on the card centred (Grimora, Lor Starcutter), and
  gives a second creature's upside-down set the same count, turned half round (Tainted Lazarus), or redraws neither.
  The midline test is the box's centre, not its top as for type icons, so a new star whose centre falls below it is
  refused (The Evil Idol's column at 6-8). A new or moved star may not sit under art drawn over it (`_covered`: more
  than 5% more of its ink hidden than now): Massive Moss Charger's fifth, under the moss, is refused; Acrophobia's
  fifth goes beside the second row, not onto the cliff. Since 2026-10-26 (the star cases): a hide may not bare a kept
  star's shadow strip (`_bares`: Leshy's 4 and 1); a moved or new star keeps 90% of its core under a texture clipped
  onto its group (`_textures`), but since 2026-11-09 a plain pixel texture or smart object (any blend: Paint
  Warrior's Multiply, 11-11) over every star follows them instead (`_followed`, `_texture_copies`): Yin Yarn's yarn copied over each new or moved star it leaves;
  Paint Bomb's and Paint Warrior's paint drawn on each new or moved star as on the original beside it (the group opaque
  under it, the smart object copied, moved and masked to the star: `_paint_cover`); a backdrop is a banner only when
  plain round the stars (`_plain_banner`: Bolts and Screws' gear is art, its column bakes); a row on its banner is
  centred there and tightened down to 0.85 of a star's width, tried last (`_banner_row`: Remote Detonator 3, How To Jump
  2, Computer Virus 4); a die's five keeps the die's faces at 1-3 (`DICE_FACES`: the middle, a diagonal, the
  diagonal through the middle); a V's point becomes a touching pair at one more (`_funnel`: Crowned Magolor 6).
  Since 2026-11-10 (owner, option B) added stars with no room on their banner, at their spots or stepped down, shrink
  with every star there, 5% at a time down to half size, until a layout fits on it at its spots: every moved or new
  star as fully on the banner as the card's own (its core 0.9 on it, at most 0.5% of its ink off) and a banner row's
  14 px clear of the text; none steps down (`_shrunk`, `_scale`: Thunder Thighs 3 at 95%, Consolation Prize 3 at 65%,
  Bubble 2 at 60%, Forsaken City 3 at 70%, The Core 3 at 65%; the details header's `scale`, which the mock-up draws;
  told "every star shrunk to N%"); else they go off it as before, told (a lone star too). Split stars (masked) and
  stars under a texture never shrink. A refusal gives the reason of the layout that came closest.
- **Fallback:** with no such group, visible layers whose name has the word "star" ("Patrick Star", "Emerald_Star",
  not "starfish") are counted the same way.
- **Zero stars** gives the persisted problem `NO STARS FOUND (put the star layers in a group named "Stars")`. On
  2026-10-20 that was God Tamer (five "Delicate Flower" layers) and Bubble (a starfish).
- **Header text:** icon-font stars in it are added on top (§4.1).

**Why it changed:** the old rule added 1 per visible pixel layer with "stars" in its 3 nearest parent groups.
A star made of several layers was counted several times: Indoctrination 20 (4 stars × 5 layers), Michael's
Blessing 11 (5), Spawn of the Forbidden One 10 (4). Cards whose stars aren't under a "Stars" group came out as 0
(Nasty Patty 3, Shell Shield 2). Checked over all 165 such cards: only those 5 changed, and every other count
stayed the same. The fix reaches stats.pkl and the website at the next `/update_stats` + `/push`. Mini Doomer still
has two "Warpstar" smart objects under "Stars", so stars=2.

### The creatures-vs-creature anomaly (do not fix silently)

`Auxiliary/Creatures/` has no dedicated branch in `_classify_auxiliary`, so its 7 cards get the
fall-through type — the literal leaf folder name, lowercased: **"creatures" (plural)**. The 297
cards under top-level `Creatures/` get **"creature" (singular)**. A `type==creature` query MISSES
the 7. They are, as of 2026-07-11: Azamoth the Possessed Vessel, Igor Roballtowski, Mettaton EX,
Mettaton NEO, Militron (No Armor), Morpho Knight, Shadow Queen. Workaround: `type~creature`
(contains) matches both. The same fall-through gave `Auxiliary/Rulebook/` pages type
**"rulebook"** (48 entries; since 2026-10-30 rule pages are not cards: website chapters, `db/rulebook.json`). Also note the 7 "creatures" cards skip the creature-specific handling:
no series, no −1 stat seeding. The stat checks (section 5) cover them since 2026-10-26 (`STAT_KINDS`; none has a stat
note on that day's data). Their printed stars (2-5) are
counted from the PSD since 2026-10-23 (`psd_parser.STARS_FROM_PSD`); the stored cards get them at a `cards:` re-parse.

### Excluded folders

`EXCLUDE_FOLDERS = ["Markers", "MDW"]` (card_data.py:45) is checked against every path segment
during stats traversal and duplicate-PNG detection (card_data.py:412, 752). `MDW/` (90 PSDs) is
Photoshop templates — card backs, `.aco`/`.atn` assets; `MDW/Assets/Markers/` (1 PSD) is a board
marker. Neither reaches `stats.pkl` (verified: 0 MDW-typed entries). The `MDW` classifier branch is
therefore dead in normal traversal; it only matters if `classify` is called on such a path directly
(e.g. by `parse_one.py`).

Distribution in `stats.pkl` (2026-07-11, from `inspect_card_data.py`): creature 297, item 182,
minion 91, debuff 52, field 50, aux item 48, rulebook 48, nme 26, buff 12, creatures 7 — total 813.

