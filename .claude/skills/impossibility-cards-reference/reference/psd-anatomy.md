# impossibility-cards-reference: psd-anatomy

Part of `impossibility-cards-reference`; index and scope: `../SKILL.md`.

## 3. PSD anatomy — what the parser actually reads

This is the part newcomers lack. A card PSD is a layer TREE; the parser walks
`psd.descendants()` and dispatches on layer kind, name, visibility, and position
(`PSDParser._process_layer`, psd_parser.py:729-757). Annotated excerpt of a real dump
(`dump_psd_layers.py`, reproduced 2026-07-11):

```
PSD: ~/Desktop/TTSCardMaker/Auxiliary/Minions/Mini_Doomer.psd
size: 1200 x 2400  (mid-y at ratio 0.5 = 1200)
layer (indent = depth)              kind         vis   pix   bbox
Stars                               group        True  False (936, 12, 1173, 126)
  Warpstar                          smartobject  True  True  (936, 14, 1060, 126)   <- +1 star
  Warpstar                          smartobject  True  True  (1049, 12, 1173, 124)  <- +1 star => stars=2
Creature Types                      group        True  False (0, 2, 356, 356)
  wind                              smartobject  True  True  (214, 208, 356, 356)   <- y=208 < 1200 => card.types
  Defensive_Minion                  smartobject  True  True  (0, 223, 170, 341)     <- ditto
  Light                             smartobject  True  True  (51, 2, 269, 219)      <- ditto => types=['wind','defensive_minion','light']
Stats Bars / Darks / Hp Dark        group
  0..9                              exposure     ...   False  <- digit-named layers; ONLY "5" is visible => hp=5
Text                                group
  Ability                           type         True  True  (40, 1815, 1144, 2245) <- kind "type" = TEXT layer
    TEXT: "'Has stats equal to the base stats -2 of the creature that
            summoned it. \x03(BOT) Die.\r'"
  Name                              type         True  True   <- text layer NOT named "ability": ignored
```

`parse_one.py` on this file (golden output): type=minion, stars=2,
types=['wind','defensive_minion','light'], hp=5 def=2 atk=5 spd=5, ability ending "(BOT) Die.",
problems NONE.

### 3.1 The naming trap: `layer.kind == "type"` means TEXT

In psd-tools, "type" is the layer KIND for text layers (typography), and has nothing to do with
card types. `psd_parser.py:735` dispatches text layers on exactly this. Card-type ICONS are
pixel/smart-object layers matched by NAME (3.3). Misread this and nothing else in the parser makes
sense.

### 3.2 Ability text

A text layer contributes ability text iff its name (lowercased) is `"ability"` (on a rulebook page every text
layer did, until that rule-page parsing was removed 2026-11-04). The parser reads the text itself,
`layer.engine_dict["Editor"]["Text"].value` (its `str()` is a repr: until 2026-11-09 the parser read that and stripped
the wrapping quotes, which also dropped Flip's opening `"`). Cleanup (`_process_text_layer`):

| Character | Becomes | Why |
|---|---|---|
| `\r` | `\n` | Photoshop line breaks are CR |
| `\t` | one space | tabs |
| `\x03` | `\n` | ETX control char Photoshop emits for some breaks |
| `\ufeff` (BOM char) | removed | byte-order mark (BOM) |

Multiple ability text layers are sorted by position (3.5's row sort) and
joined with `\n`; blanks and line breaks at their ends are stripped during the join and at the end
(`_process_abilities`). Quotes the card prints stay. Since 2026-10-25 (owner) cards need no ability; `NO ABILITY LAYER`
(a rule page with no text) went with the rule-page parsing (removed 2026-11-04).

### 3.3 Card-type icons and the midline

`all_types` is the vocabulary of icon names, populated from TTSCardMaker's `Types/` folder
(excluding `Types/Stars/`), lowercased file stems: 'fire', 'ice', 'undead', 'defensive_minion', ...
Remote traversal yields 35 (`_populate_types_from_response`); the clone-based helper used by the
diagnostics scripts (`card_check.clone_vocabulary`) also yields 35 since 2026-10-19, when it started
skipping dotfiles — before that it leaked `'.ds_store'` as a 36th entry (archaeology Entry 10.3).
Since 2026-10-19 a second vocabulary
sits beside `all_types`: `IconVocabulary`, which adds `Types/Stars/` names and the font manifest's
aliases for icon-font tokens (§4.1).

A visible, pixel-bearing layer whose lowercased name is in `all_types` is a type icon (the rule-page exception
of 2026-10-25 removed 2026-11-04) (psd_parser.py:742-747). Position decides its meaning, using
`card_mid_y = int(psd.height * TYPE_REGION_RATIO)` with `TYPE_REGION_RATIO = 0.5`
(psd_parser.py:28, 711):

- bbox top `y < card_mid_y` (upper half, the corner badges) → appended to `card.types`
  (in raw traversal order, NOT sorted);
- `y >= card_mid_y` (lower half, sitting inside the ability paragraph) → candidate for INLINE
  INJECTION into the ability text (section 4).

### 3.4 Stats (hp/def/atk/spd)

Two-stage name matching (psd_parser.py:1008-1059):

1. A layer is a stat layer if any ancestor (up to 3 levels) has "dark" or "bars" in its name
   (`Stats Bars > Darks > Hp Dark` qualifies).
2. It contributes iff its name `isdigit()`; the nearest 2 ancestor names are matched for the
   substrings `hp` / `def` / `atk` / `spd` (first hit wins).

Semantics: a digit layer FOUND under e.g. "Hp Dark" marks hp as present, whether visible or not.
The VISIBLE digit layers are grouped by bar row (their parent group) and each row gives a value
(`StatTracker._row_value` / `total`, psd_parser.py):

- **Darkening adjustment layers** (the template: `exposure` layers named 0-9, no pixels): the one
  visible digit; if several are visible, the lowest (it already darkens the rest of the bar; Sans had
  "1" and "9" visible: defense 1, not 10). Mini Doomer: "5" visible under Hp Dark → hp=5.
- **One drawn layer per cell, named 1-10** (heart bars: Blank Card, Dirty Bed, Tainted Lazarus):
  count the lit cells (`pixel` layers) visible, or 10 minus the dark cells (`smartobject`) when only
  those are visible. Adding up the names gave 55. A "Light" row and a "Dark" row in the same stat
  group draw the same bar and count once.
- **Anything else** (value layers or groups, plus "0" decorations: Clots, False Knight): the visible
  digits add up.
- **Layer-comp bars** (`MDW/Templates/Creature_Template.psd`, 2026-11-06; named Alt_Creature_Template.psd until 2026-11-07, when it
  replaced the digit-row template; cards on digit rows read as ever): one
  smart object per stat (`Stats Bars > Darks > Health`...) whose embedded bar has layer comps "0".."10";
  the value is the chosen comp's name (SoLd `comp`, what Photoshop's Properties panel sets; checked on
  a Photoshop save at 3/7/10/0). Its dark is a black shape at 67% under a mask each comp slides. Hidden:
  a full bar (10). `psd_regions.comp_bars`; the bake sets it with `psd_edit.set_comp` (renders equal
  Photoshop's at 0, 3, 5, 7, 10), and a digit the bar prints as text to the new value (`bar_digits`: Baba's
  'IS 6', the only one; its other words stay, owner 2026-11-13; Card checks reads such a bar by the bake's
  drawing, never its cells: `card_checks.printed`); the details call it "template". Since 2026-11-06 the bar shows 0-20 (comps
  11-20: a full top row and a bottom half row of darks, `comp_render` draws every layer of the bar doc), and
  356 cards moved onto the template on 2026-11-06 (a one-time sweep, deleted 2026-11-12; the guards never convert).
  `Raid_Boss_Template.psd` has the same bars on 20 cells, comps "0".."40" (ttscardmaker-companion §1.11).
  `2_Creature_Template.psd` and `3_Creature_Template.psd` (2026-11-07): a bar per creature and stat in
  `Darks > Creature n` (`psd_regions.comp_creature`), comps "0".."20" on every bar, and `Shared Health` in `Darks`, read by
  every creature whose own HP bar is hidden (shown on the 2 creature template, hidden on the 3). These read exactly, and
  every creature bakes (the `creatures` field, `psd_edit.set_creatures`; a shared bar moves
  every creature); the details call them "creatures" and record `creature_bars`.

A row another block's bar hides (drawn above it over 80% of its drawn box, `BAR_HIDES`; adjustments hide nothing) is
left out (`StatTracker.shown`, 2026-11-11): Tainted Lost and Tainted Forgotten keep their old bars under a new
`Stats Bars` of layer-comp bars on the same rows, one creature (they read as two identical ones before).
Rows add up, so stats can pass 10 (Royal Eradicator Main Cannon's attack is 10 + 2). Multi-creature
cards (rows named "1", "2", … or a repeated stat block: Pix, Twin Emperors, Tainted Lazarus, Computer Virus) get
`card.creatures` (CardStats each; `stats` = creature 1); the note "SEVERAL CREATURES" went 2026-11-08 (every creature
bakes). An empty row reads creature 1's
value only when creature 1's shown digit reaches over it (Pix's tall HP mask), else 10 (Twin Emperors' 2nd DEF, since
2026-11-08; it read 4 before). Since 2026-11-08 every creature's rows bake too (`creatures`, `psd_edit.set_creatures` ->
`set_stat(creature=n)` on `bar_rows(psd, stat, n)`), and the details record their `creature_bars`. A card whose stats
are not on the template's layer-comp bars (own icons, pictures, shapes, digit rows) has `psd_edit.stat_caps`: 10 per
creature, a counted row's room (Computer Virus: HP 5, DEF 4, ATK 6, SPD 5); more is refused
when typed on the website and by the bake, never a hand note (owner 2026-11-08; details `stat_caps`). A stat past 10 (two bar rows: the canonical encoding is a top row 10 plus a
bottom row N-10) is the problem "STATS TOO HIGH" unless the card's Card Edits.json entry sets `allow_high_stats` (Sonic spd 20,
Royal Eradicator Main Cannon atk 12; `EXCESSIVE_STAT_EXCLUSIONS` went on 2026-10-21). A digit-named group that holds digit layers is a row,
not a value (Sonic's rows "2" and "1" once added 3 speed), and an empty one is skipped (Twin
Emperors' empty "1" in "shared health"). If a stat was found but every digit layer is hidden, the
value defaults to **10**: that is how maxed stats are encoded in the template. Never found → stays
−1 (only seeded for creatures/minions), which the validator reports.
The parser never checks where a row lies: Green Mage's four bars sit below its canvas (they darken
nothing; its printed cells are pixel layers), so its stored ATK is 10 while the card prints 6
(BUGS D8, 2026-10-23; its bars moved onto the card 10-23, and the bake's off-canvas refusal went 2026-11-12).

### 3.5 Position sorting (shared by text layers and icons)

`_sort_by_position` (psd_parser.py:1185-1211): sort by bbox top `y`; group into visual rows where
`|y − first_in_row.y| <= 40` px (`row_threshold=40`); sort each row left-to-right by `x`; flatten
(`_rows` keeps the rows). This is reading order — top-to-bottom, then left-to-right — and it determines
both multi-text-layer join order and type-icon injection order. A one-line Ability layer with another
after it in its row is that one's label, joined on its first line with one space (Twin Emperors'
"Vek'nilash:", 11-09); lines of only blanks are dropped (Miracle Matter).

