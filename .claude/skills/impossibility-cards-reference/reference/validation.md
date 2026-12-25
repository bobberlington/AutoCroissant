# impossibility-cards-reference: validation

Part of `impossibility-cards-reference`; index and scope: `../SKILL.md`.

## 5. Validation semantics (`CardValidator`, psd_parser.py:1268-1361)

Problems come in two kinds, and only one kind is persisted — a common newcomer misread:

- **Parse-time problems** are appended to `card.problems` during parsing and stored in the card data (the website's Parser notes):
  `NO ABILITY LAYER` (rule pages only since 2026-10-25; not recorded since the rule-page parsing was removed 2026-11-04), `DUPLICATE LAYER IDS` (deleted 2026-11-12, owner: the guards' R13 tells it), `NO STARS FOUND` (:532), `MISSPELT TYPE: <name>` (a visible
  pixel layer named undread, tornado or error; deleted 2026-11-12, owner: old records keep it), the effect-layer and icon-token ones through `_add_problem` (:943; callers :678-693, :975-1006), `SEVERAL CREATURES` (:1182)
  and, since 2026-10-26, `NO STATS FOUND: no HP, DEF, ATK or SPD bars read on this creature` (or minion; `STAT_KINDS`, with the "creatures" kind):
  the validator then skips its four `... NOT FOUND` lines (not STATS TOO HIGH); a `creatures` edit, or edits giving all four
  stats a value, answer it (`FIXED_BY`, `FIXED_BY_ALL`, build_site's alike), so one stat edit leaves it on the website too.
- **Validate-time problems** are computed by `CardValidator.validate` during `/update_stats`,
  REPORTED to Discord, and NOT written back to the card. Since 2026-10-21 the same `validate()` (after the card's
  `site/Card Edits.json` entry) also runs per pushed PSD in `commands/card_check.py`, the push guard's card check
  (a step of TTSCardMaker card-guards.yml's check job since 2026-10-25, card-check.yml before; autocroissant-run-and-operate §7); of its output only the parse-time problems above reach the website.

So the `problem` field in stats.pkl only ever holds parse-time strings. As of 2026-07-11 exactly
one card has one: rulebook page "20 Creature Types" with `MISSPELT TYPE: tornado`.

| Problem string | Fires when | Source |
|---|---|---|
| `UNKNOWN TYPE` | `card_type == "unknown"` (path matched no classifier row) | :1311-1312 |
| `ABILITY TEXT NOT FOUND` | removed 2026-11-04 with the rule-page parsing (it fired on a rule page with no ability text; cards need no ability since 2026-10-25, owner) | — |
| `HP NOT FOUND` / `DEF NOT FOUND` | creature, minion or "creatures" card (`STAT_KINDS`) with that stat still −1 | :1338-1341 |
| `ATK NOT FOUND` / `SPD NOT FOUND` | same, UNLESS `"active"` is in `card.types` (active creatures have no atk/spd) | :1344-1350 |
| `STATS TOO HIGH` | any found stat > 10 and not `allow_high_stats` (Card Edits.json; the stat exclusion list went 2026-10-21) | psd_parser.py:1353-1354 |
| `NO ABILITY LAYER` | not recorded since 2026-11-04 (a rule page with no text at parse time) | — |
| `MISSPELT TYPE: <t>` | parse-time; not recorded since 2026-11-12 (a visible layer named undread/tornado/error) | — |

**The exclusion list is the "perfect extraction" debt register** — per-card allowances the owner
wants to eliminate (see autocroissant-research-frontier; the campaign to shrink them is
autocroissant-psd-extraction-campaign). `EXCESSIVE_STAT_EXCLUSIONS` (5 names) was deleted on 2026-10-21: since 2026-11-06 a stat is STATS TOO
HIGH only above 20 (`card_models.STAT_LIMIT`, owner; 10 before), and `allow_high_stats` in Card Edits.json allows more; a raid
boss (6 or more stars, `card_models.RAID_STARS`: the 6-star raid bosses in `MDW/Unfinished/6 Stars/`) has no limit. Since 2026-10-25 (cards need no ability) the validator
no longer reads `ABILITY_EXCLUSIONS`; card_standards' R3 waiver was its last reader, and the list went on 2026-11-09
(no live card had a hidden Ability layer left). What it held:

- `ABILITY_EXCLUSIONS` (21, allowed to have no ability text): Crystal Bits, Bugzzy, Electro Probe,
  Galacta Warrior, God Tamer, Mini Bee, Paint Warrior, PoD01Red Bloon, Sabre, Shadow Duelist,
  Sword Knight, Tentacle, Whelp, Warrior Dee, The Master, Panda, Chomp, Abyss Watcher, and since
  2026-10-21 (user) the three minions with an empty Ability layer: Anubisath Guardian, Qiraji Soldier, Silithid.
- **Shadow Duelist is not stale** (BUGS D3): its PNG prints no ability, and its hidden `Ability` layer ("Heals the
  creature this is summoned on by 2 HP at the end of its turn.") is laid out nowhere, so since 2026-10-22 (owner: hidden
  Ability layers don't count, only what is printed) it parses to an empty ability (its hidden
  layer deleted on 2026-11-09). A hidden `Ability` layer counted only when visible text layers over it printed exactly
  its words (the four relaid-out cards of §4.2, renamed into Ability pieces 11-09) until 2026-11-12: now it never
  counts. `tests/test_rulebook_hidden.py` pins the rule.

