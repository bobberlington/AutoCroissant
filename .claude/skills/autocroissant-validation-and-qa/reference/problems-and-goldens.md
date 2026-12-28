# autocroissant-validation-and-qa: problems-and-goldens

Part of `autocroissant-validation-and-qa`; index and scope: `../SKILL.md`.

## 2. The two problem surfaces (read this before counting problems)

Verified against `commands/psd_analyzer.py` on 2026-07-11; Channel A re-verified 2026-10-19.
Problems travel through two distinct channels, and they have different baselines:

**Channel A — parse-time problems, PERSISTED in the card data.**
`CardInfo.problems` is a dataclass field (card_models.py:94). During parsing these problem
kinds are appended to it (line numbers as of 2026-10-19):
- `MISSPELT TYPE: <name>`, for visible pixel layers named undread, tornado or error, until 2026-11-12 (deleted, owner).
- Since 2026-10-19, four icon-font problems, added once each through `_add_problem`
  (psd_parser.py:623): `UNKNOWN ICON TOKEN: [x]`, `UNKNOWN ICON CHARACTER: U+XXXX`,
  `ICON TOKEN NOT IN STOOGEDINGS FONT: [x]` and `ICON TOKEN PARTLY IN STOOGEDINGS FONT: [x]`
  (psd_parser.py:656-688; meanings in impossibility-cards-reference §4.1). On 2026-10-19 no card
  PSD uses the font, and none fires on the corpus (method A in section 4.1), so the baseline below is
  unchanged. Expect them to appear as cards migrate; each firing is a real authoring mistake.
- Since 2026-10-26, `NO STATS FOUND: no HP, DEF, ATK or SPD bars read on this creature` (or minion; `STAT_KINDS`, which
  holds the 7 Auxiliary/Creatures cards too): Channel B then skips its four `... NOT FOUND` lines.

The build writes each CardInfo's `problems` into `db/stats.json` (`card_db.record`; the pickles held the objects
themselves until 2026-10-25), so these problems persist and surface as the `"problem"` key in `to_dict()`.
`inspect_card_data.py --problems` counts exactly this channel.

**Channel B — computed validation problems, OUTPUT-ONLY, never stored.**
`CardValidator.validate(card)` (psd_parser.py:1081-1117 on 2026-10-23) builds a fresh local list from
computed checks — `UNKNOWN TYPE`, `HP/DEF/ATK/SPD NOT FOUND`,
`STATS TOO HIGH` (via `_validate_stats`, psd_parser.py:1014) — then extends it with
the card's Channel-A problems and returns it. The return value is **never stored on the
card**: the data build runs it once over every card it re-parsed (`build`'s loop over `reparsed`, variants included)
into the manifest's `problems`, which the bot's /update_stats shows (the archived local traversal on branch
`archive/local-update-stats` has its own copy of this flow). Since 2026-10-21 the same `validate()` runs in a second place, `commands/card_check.py`
(the push guard's card check, a step of TTSCardMaker card-guards.yml's check job since 2026-10-25, card-check.yml before): per pushed PSD, after `CardEdits.apply` as in the sweep
(card_data.py:506-510), into a report, a commit comment and a Discord line; `tests/test_card_check.py` pins the clone's
cards to the sweep's output, so a validator change shows there first (autocroissant-run-and-operate §7).
So a sweep's printed problem list = Channel A + Channel B; the pickle stores only Channel A.

Certified baselines (re-measured 2026-10-23 at PICKLE a7c310e; 2026-07-11 values in brackets):

- **Channel A (pickled): 0 problem cards** [1: 20 Creature Types, `MISSPELT TYPE: tornado`; the PSD was fixed upstream
  on 2026-10-22, TTSCardMaker 100511d3: its `tornado` layer is now `wind`].
  ```bash
  python3 $SCRIPTS/inspect_card_data.py --problems
  # (prints nothing)
  ```
- **Full validation (A+B over the whole DB): exactly 1 problem card** [5]. Read-only; no
  sweep needed; safe to run anytime (psd-tools and pandas: `~/.venvs/ac-py314-fork/bin/python`):
  ```bash
  python3 -c "
  import sys; sys.path.insert(0, '.')
  from os.path import expanduser
  from commands.card_db import read_cards
  from commands.psd_analyzer import stats_db
  from commands.psd_parser import CardValidator
  stats_db.stats, stats_db.old_stats = read_cards('origin/data', expanduser('~/Desktop/TTSCardMaker'))
  bad = {n: p for n, p in ((n, CardValidator.validate(c)) for n, c in stats_db.stats.items()) if p}
  print('cards failing full validation:', len(bad))
  for n, p in sorted(bad.items()): print(' ', n, p)
  "
  ```
  Output on 2026-10-23: `Computer Virus` (HP/DEF/ATK/SPD NOT FOUND). Since 2026-10-26 the parser stores one `NO STATS FOUND` for it
  instead (at its next re-parse; all four stats or a `creatures` edit answer it) and the owner adds its stat bars. On 2026-07-11 it also
  listed `20 Creature Types` (MISSPELT TYPE: tornado) and `Anubisath Guardian`, `Qiraji Soldier`, `Silithid`
  (ABILITY TEXT NOT FOUND — 2026-06 World of Warcraft additions whose pickled `ability` is the empty string); those
  three joined ABILITY_EXCLUSIONS in e4e0a58 (2026-10-21), registered debt rather than a fix.

**The acceptance gate is: neither count may increase.** A decrease is progress and must be
explained (which card, which fix), then the baselines in this file get updated.

## 3. The golden inventory (certified 2026-07-11; all three re-pinned 2026-10-22)

Goldens are the strongest evidence because each was chosen from a battle scar: The Freezer
and Mini Doomer WERE the bug cards of the 2026-02-08 whitespace saga (8 commits in one
day — 7 parser commits plus a mid-saga PICKLE — 1c26747 through 3bbaa2b "Fix the issue of
collapsing spaces"/4bcee6b; chronology in autocroissant-failure-archaeology Entry 2); The
Lich King pinned the single-gap + prune-threshold path until 2026-10-22, when the stoogedings
batch put both cards' inline types in the text as tokens (gap injection is still exercised by the
Twin Emperors, Irithyll and 00_Table_of_Contents goldens). All PSD paths are relative to the
TTSCardMaker clone at `~/Desktop/TTSCardMaker`.

**This table is the CANONICAL home of the golden expected values.** Other skills quote
them only as dated snapshots that defer here — when a golden legitimately changes, update
THIS table (and the date-stamps) first; the snapshots point back to this section.

| Golden | PSD path | What it certifies | Expected values (certified 2026-07-11) |
|---|---|---|---|
| **Mini Doomer** | `Auxiliary/Minions/Mini_Doomer.psd` | Minion classification; stars counted from visible pixel layers (two visible "Warpstar" smartobjects under a "Stars" group); 3 creature types; summed stat digits | `type=minion`, `stars=2`, `types=['wind', 'defensive_minion', 'light']`, `hp=5 def=2 atk=5 spd=5`, ability ends `(BOT) Destroy this creature.` (`(BOT) Die.` until TTSCardMaker 19db3675, 2026-10-25), validator problems `NONE` (re-pinned 2026-10-22: blob e0b11bab -> 197c3e76, TTSCardMaker 38c55bd3 (queue A gradient badges); every parsed field and the validator unchanged. The `(BOT)` is now a stoogedings badge run in Text/Ability with an `Ability FX: (BOT)` pixel layer (2165-2251) over it, so psd_details `icons` is `mixed` and the Ability layer's bbox bottom moved 2245 -> 2251 (psd_edit's padded region 2258 -> 2264), 96 layer records) |
| **The Freezer** | `Field/1 Stars/The_Freezer.psd` | Field classification; inline types at line START and line END (since 2026-10-22 as stoogedings `[token]` runs, icon layers hidden: 0 gaps, 0 below-midline icons; before, 4 gaps filled from 4 icon layers); parse output equals the stats.pkl entry byte-for-byte | `type=field`, `stars=1`, `types=['field']`, problems `NONE`, ability EXACTLY:<br>`For friendly creatures:`<br>`[water] Turns into [ice]. [ice]: +1 DEF`<br>`(1GCD) Choose a friendly creature to turn into a [ice] and lower its speed by 1.`<br>(re-certified 2026-10-22: equal to the stats.pkl entry character-for-character from PICKLE 3888392 on; the line read `(1PGT)` before the 2026-10-21 cooldown update, impossibility-simulator-rules §3; re-pinned 2026-10-22: blob 90fa61f4 -> 8505c4f0, TTSCardMaker 91fcda38, every parsed field and the validator unchanged) |
| **The Lich King** | `Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd` | Above-midline creature types beside an inline `[undead]` token (until 2026-10-22: single gap + single below-midline type, prune-threshold arithmetic) | `gap_trace.py` (2026-10-22, blob c69f7c24, TTSCardMaker 1c24dd48): above-midline creature types `['ice', 'undead']`; 1 text layer (y=1767) reading `Minions inherit [undead].`; 0 gaps, 0 below-midline icons (gap count 0 vs kept types 0, match); final line `Minions inherit [undead].`; `hp=7 def=6 atk=7 spd=5`, problems `NONE`. Through blob 1732d9bf it was: text layer y=1773, `Minions inherit<GAP:7>.`, icon `undead @ (x=734, y=2239)`, prune `max(746, 1200) = 1200`, kept `['undead']`; the parse was the same |

Commands to reproduce (each takes a few seconds; read-only):

```bash
python3 $SCRIPTS/parse_one.py ~/Desktop/TTSCardMaker/Auxiliary/Minions/Mini_Doomer.psd
python3 $SCRIPTS/parse_one.py ~/Desktop/TTSCardMaker/"Field/1 Stars/The_Freezer.psd"
python3 $SCRIPTS/parse_one.py ~/Desktop/TTSCardMaker/"Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd"
python3 $SCRIPTS/gap_trace.py ~/Desktop/TTSCardMaker/"Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd"
```

**Equality rules.** A fresh `parse_one.py` run has `timestamp: 0.0` and no `author` —
those two fields come from traversal metadata (git commit dates / DB preservation,
psd_parser.py:355-361, which also keeps `series` and `subseries`; card_data.py:501-506), not from the PSD. So:

- *Golden vs the stored card* (`inspect_card_data.py "Name"`, the card data): all fields must match EXCEPT `timestamp` and `author`; ability
  text is compared byte-for-byte.
- *Golden before-vs-after a change*: save both `parse_one` outputs to files and `diff`
  them — must be empty (both are fresh parses, so timestamp/author cancel out). This is
  the comparison the acceptance procedure uses.

### How to NOMINATE a new golden

1. **Qualify it.** A golden must have exercised a real bug or a distinct algorithm edge
   (precedent above: the Feb-8 bug cards became the goldens). Do not add cards that merely
   duplicate an existing golden's mechanism — keep the set small and orthogonal.
2. **Record it.** Run `parse_one.py` (and `gap_trace.py` if injection is involved) and
   save the full outputs with today's date and the repo-relative PSD path.
3. **Certify it.** Cross-check the parse against the current stored entry
   (`python3 $SCRIPTS/inspect_card_data.py "Card Name"`); confirm ability byte-equality and
   note any known deviations. If the card is currently mis-parsed, it is a CANDIDATE
   golden — record the current (wrong) output AND the intended output, clearly labeled;
   it graduates to certified when the fix lands.
4. **Register it.** Add a row to the table above with the certification date and what
   mechanism it pins. Update the frontmatter/baseline dates.
