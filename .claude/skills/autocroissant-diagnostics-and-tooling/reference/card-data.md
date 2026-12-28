# autocroissant-diagnostics-and-tooling: card-data

Part of `autocroissant-diagnostics-and-tooling`; index and scope: `../SKILL.md`.

## 4. inspect_card_data.py — DB health and single-card lookup

**Purpose**: read-only view of the card data — the bot's `card_data/` by default, or with `--db` any `db/` folder,
`stats.json` or data commit: a health summary, the list of cards with recorded problems, or one card in full detail
with its archived history.

**Invocations**:

```bash
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py              # summary
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py --problems   # problem cards
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py "the lich king"  # one card
# the data build: a db/ folder, or a data commit of a TTSCardMaker clone (fetch it first, as in Workflow 4)
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py --db ~/Documents/Tools/wt/scratch/carddata/db
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py --db origin/data --git ~/Desktop/TTSCardMaker "Metal General"
```

The summary's first two lines read `stats     : N cards` and `old_stats : N cards with history, N archived
versions total` since 2026-10-23 (the file names left the labels). A card lookup also prints its `version` record
(start, cause) when it has one. Measured 2026-10-23 on a Mac rebuild from seed 077337a9 at TTSCardMaker
7b48db05: 818 cards, 355 names with 453 versions, 2 archived (1 backfilled).

**The last baseline on the pickles** (PICKLE a7c310e, the 2026-10-23 05:00 run; `python3` from the repo root; the data
branch's counts are in Workflow 4):

```
stats     : 818 cards
old_stats : 354 cards with history, 446 archived versions total
archived cards (PSD deleted): 2 (1 backfilled)
card_type distribution: creature 297, item 188, minion 91, debuff 52, field 49, aux item 48, rulebook 48, nme 26, buff 12, creatures 7
cards with recorded parse problems: 0
cards without author (orphans)    : 0
rulebook entries                  : 48
newest timestamp: Clot White @ 2026-10-22 20:56:26
entries with suspicious (non repo-relative) paths: 0
```

818 = 812 PSDs plus 6 alt-art duplicate rows (A Snack2/3, All Purpose Medical Kit2, Regeneration Potion2,
Watermelon2, NME Stock2). Item 188 and field 49 since 2026-07-11: new items, and White Palace moved to MDW/The
Morgue. 0 problem cards: 20_Creature_Types has a `wind` layer since TTSCardMaker 100511d3. **Expected next:** the
first /update_stats after the 2026-10-23 10:36 deploy recovers history from the bot's PICKLE commits (old_stats
446 versions / 354 names -> about 1,155 / 670; autocroissant-run-and-operate §7).

**Annotated summary output** (the 2026-07-11 snapshot, kept for its annotations; the labels then read `stats.pkl` /
`old_stats.pkl` and there was no archived-cards line):

```
stats.pkl     : 813 cards
old_stats.pkl : 218 cards with history, 223 archived versions total
                    ^- watch this number across updates: sudden ballooning =
                       duplicate-archiving regression (the cca0aaf/eb9aa84 incident)
card_type distribution:
  creature     297
  item         182
  minion       91
  debuff       52
  field        50
  aux item     48
  rulebook     48
  nme          26
  buff         12
  creatures    7      <- yes, both 'creature' and 'creatures' exist; a known
                         classification anomaly, see impossibility-cards-reference
cards with recorded parse problems: 1
cards without author (orphans)    : 0
rulebook entries                  : 48
newest timestamp: Anubisath Guardian @ 2026-06-18 02:47:02
                    ^- should match the latest TTSCardMaker activity; a stale value
                       means updates haven't run
entries with suspicious (non repo-relative) paths: 0
                    ^- MUST be 0. See heuristic note below.
```

`--problems` prints nothing on 2026-10-23 (0 stored problem cards): anything it lists is new. On 2026-07-11 it
listed exactly one card, `20 Creature Types [Auxiliary/Rulebook/20_Creature_Types.psd]: ['MISSPELT TYPE: tornado']` (a rule page; rule pages aren't cards since 2026-10-30).

**Card lookup** (`"the lich king"`): resolution order is exact name → case-insensitive match →
substring candidates printed as `did you mean: ...` (up to 10) with exit 1. Verified: lowercase
`the lich king` resolves to `=== The Lich King ===` and prints every stored field (timestamp
rendered human-readable) followed by the archive:

```
old versions: 2
  [0] ts=2026-01-30 18:58:46 type=creature ability[:60]='(OFS) Equip Frostmourne.\n(1PG)...'
  [1] ts=2026-05-28 04:53:59 type=creature ability[:60]='...'
```

Each `[i]` line is one archived CardInfo (timestamp, type, first 60 ability chars) — use it to
see when a card's stored text last changed.

**The "suspicious paths" heuristic** (read the code before trusting it blindly): it flags any
entry whose path's top folder is not in
`("Creatures", "Items", "Field", "Auxiliary", "N.M.E", "MDW", "Types")`.
It exists to catch exactly the removeprefix corruption signature (paths starting `Users/...`; that
bug was fixed 2026-10-19, but keep the check: it is cheap and catches any future path regression).
Two caveats: (a) a legitimately NEW top-level folder in TTSCardMaker would false-positive —
update the tuple in the script if the card repo grows one; (b) 0 here does not prove every path
is *correct*, only that top folders look sane.

**Failure modes**: loads the repo root's `card_data/` (present once the bot synced; else pass `--db`) unless `--db`
names other data; data it can't read (no such folder, file or commit) → `ERROR loading the card data: ...`, exit 2.
Missing card name → `not found` + suggestions, exit 1.

**Questions it answers**: Is the DB healthy? What is stored for card X and when did it last
change? Which cards are flagged? Did old_stats balloon?

---

## 5. diff_stats.py — the numbers between two snapshots (the data build's JSON)

**Purpose**: diff two card data snapshots into added/removed/modified with per-field
counts. The measure of a data commit (the data gate, autocroissant-change-control) — it turns "the data looks fine"
into numbers. (Until 2026-10-25 it also read pickles, the legacy plain-dict ones too.) It also diffs history: `--history
<old old_stats.json> <new old_stats.json>` (or an `old_stats.json` beside each stats.json) adds a `-- history --`
section: names and versions on each side, versions added and dropped per name, starts moved (a
`version` record's `from`, on stored versions and current cards), archive tags changed, kept versions
whose data changed, and cards with another blob or parser version. Without history it prints a note.
Measured 2026-10-23 on the post-deploy rehearsal (main's cleanup vs work/history-fixes): `0 modified`,
`versions added: 1 ... dropped: 25`, `starts moved: 18`, `archive tags changed: 2`.

Both sides take any form of the card data (`card_db.read_cards`): a `stats.json`, a `db/` folder, or a data commit of
`--git DIR`'s repo. The history matches one name's versions up before counting: the same
timestamp and blob; else the same blob (re-dated from git). So the data build's bookkeeping shows as `starts moved`
and `kept versions with other data`, not as versions added and dropped; a kept version's data is compared without its
timestamp.

**Exit codes** (all verified 2026-07-11): `0` = no changes; `1` = changes found; `2` = usage or
load error. Do not pipe through grep/head when you consume the exit code.

**Relative paths resolve against your shell's cwd** (diff_stats.py does not chdir); a missing file or unknown commit
exits 2 with `ERROR loading the card data: <arg>: no such file or folder, nor a commit of <git dir> with db/stats.json`.

**Invocation A — the data gate** (a Card sync data commit vs the one before):

```bash
GIT_NO_LAZY_FETCH=1 git -C ~/Desktop/TTSCardMaker fetch -q origin +data:refs/remotes/origin/data   # no --depth: full history since 2026-11-10
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/diff_stats.py origin/data~1 origin/data \
    --git ~/Desktop/TTSCardMaker
echo $?
```

exit 0 — no data change between the two commits (a run that only moved the posted cursor).
(Until 2026-10-25 Invocation A was the pre-push gate, HEAD's pickles vs the working copy.)

**Invocation B — what changed between two runs/snapshots** (any two data commits or db/ folders, e.g.
`diff_stats.py origin/data~5 origin/data --git ~/Desktop/TTSCardMaker`; the annotated output below is the 2026-07-11
run on the two PICKLE commits newest then, 8753489 -> 284d13c, kept for its annotations):

Annotated real output (8753489 → 284d13c):

```
old: 808 cards   new: 813 cards
added: 6   removed: 1   modified: 114
-- added --
  + Anubisath Guardian [Auxiliary/Minions/Anubisath_Guardian.psd]
  ...
  + Z!!!!! [Creatures/Other/5 Stars/Z!!!!!.psd]
-- removed --  (unexpected removals = traversal problem!)
  - ZOEY!!!!! [Creatures/Other/5 Stars/ZOEY!!!!!.psd]
        ^- before panicking, look for a matching "added" entry: ZOEY!!!!! -> Z!!!!!
           is a RENAME (same folder), which is expected, not data loss.
-- modified --
  field change counts: {'series': 111, 'timestamp': 3, 'ability': 1, 'types': 1}
        ^- READ THIS LINE FIRST. It is the mass-change detector. 111 'series'
           changes across 114 modified cards = one deliberate bulk series edit,
           not 111 independent regressions. Counts can exceed the modified-card
           count sum-wise: one card may change several fields.
  * 20 Creature Types: ['ability', 'timestamp']
  * A Snack: ['series']
  ...
```
exit 1 (changes found). Add `--verbose` to print `old -> new` values per field per card.

**Red flags** (from the script's docstring; each maps to a known incident):

| Signal | Meaning | Where the story lives |
|---|---|---|
| `removed` cards you did not delete (and no matching `added` rename) | traversal missed files — wrong mode or path | autocroissant-failure-archaeology |
| mass `path` changes in field counts | a path regression (the removeprefix local-path bug's signature, fixed 2026-10-19) — STOP, do not push | autocroissant-failure-archaeology Entry 1 |
| hundreds of modified cards whose only changed field is `timestamp` | pickles from a local-timestamp sweep (docs/BUGS_AND_IMPROVEMENTS.md B6; since 2026-10-20 only the archived traversal on branch `archive/local-update-stats` can produce them); old_stats.pkl will have grown by one archived copy per card — STOP, do not push | autocroissant-run-and-operate §7 |
| mass `type` → unknown (check with `--verbose`) | classification broke | impossibility-cards-reference for what classify should do |
| huge growth in archived old_stats versions | duplicate-archiving regression (cca0aaf → eb9aa84 revert; the 2026-10-22 15:41 run: +280) — UNLESS the run printed `History: N versions recovered from the bot's PICKLE commits ...`: the one-time recovery (2026-10-23) is expected. Compare with the rehearsal instead of stopping: "698 versions recovered (553 cards), 171 starts moved earlier; 64 cards gone before archiving archived; 42 type misreads merged; 12 impossible values set to unknown; 32 brought to today's series ...; 299 carried starts given their commit", old_stats 446 versions / 354 names -> about 1,155 / 670, plus about 219-236 re-parsed B2 PSDs; a second History line "103 carried starts given their commit" is known noise | the `-- history --` section's `versions added` (with `--history`, 2026-10-23); SESSION3_NOTES 07:5x and 10:3x |

**Failure modes**: fewer than two args → prints usage, exit 2; unreadable/missing/incompatible
data (a pickle holding anything but the card classes, a folder without card data, an unknown commit) →
`ERROR loading the card data: ...`, exit 2.

**Questions it answers**: What exactly did the last Card sync run change? How did two snapshots differ?
Did a parser change touch cards it shouldn't have?

---
