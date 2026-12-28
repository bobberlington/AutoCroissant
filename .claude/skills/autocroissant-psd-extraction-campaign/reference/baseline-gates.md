# autocroissant-psd-extraction-campaign: baseline-gates

Part of `autocroissant-psd-extraction-campaign`; index and scope: `../SKILL.md`.

## Phase 0 — Restore a trustworthy foundation: DONE (2026-10-19)

**What it was.** `_process_local_files` computed
`relative_path = full_path.removeprefix("TTSCardMaker").strip('/')`, a no-op on the absolute paths
`walk()` yields, so a local-mode `/update_stats` classified every card from a top folder of `Users`
(UNKNOWN type, wrong paths, mass archiving). Introduced by cythonization commit f7c915c
(2025-12-02). Full story: **autocroissant-failure-archaeology** Entry 1.

**What landed** (2026-10-19, committed in 53db8ee):
exactly the Gate 0b candidate this phase specified, plus the `relpath` import:

```python
relative_path = relpath(full_path, local_path).replace('\\', '/')   # psd_analyzer.py:1226 on 2026-10-19
```

(Since 2026-10-20 this line lives in `archive/local_update_stats.py` on branch `archive/local-update-stats`,
not in main: local mode was archived out of the bot, see below.)

**Measured results (2026-10-19)** — procedure in autocroissant-validation-and-qa §4.1:
- Sandboxed forced LOCAL sweep: 813 cards, 0 typed UNKNOWN, "0 cards changed location", and
  types, paths and stats identical to the stored remote-sweep data.
- 59 ability and 2 star differences, all reproduced by the git-HEAD parser, so they are upstream PSD
  edits newer than the bot's last sweep (docs/BUGS_AND_IMPROVEMENTS.md D5), not effects of the fix.
- Old parser vs new parser on all 813 PSDs: 0 differences.

**Prediction vs measurement.** Option 1 (`solutions-and-wrong-paths.md`) predicted Tier A would change only `timestamp`. The 61
extra rows broke that prediction, and the explanation (stale stats.pkl, proven by the old parser
reproducing them) was found before promotion — the methodology working as intended. Lesson: Tier A's
precondition "stats.pkl matches the clone" must be checked first, or an old-vs-new parser run
(method A) used to separate code effects from upstream edits.

**What is still true about local mode.** The fix makes local mode path-correct, not
timestamp-compatible: with `use_local_timestamp=True`, every card's mtime is newer than its stored
commit date (813/813 on 2026-10-19), so a local run with local timestamps re-archives everything
(option 1's own Tier A prediction said so; docs/BUGS_AND_IMPROVEMENTS.md B6). On 2026-10-20 `/update_stats` first
defaulted to remote mode, then local mode was ARCHIVED: the options are gone from the command, and the
traversal survives as `update_stats_local()` on branch `archive/local-update-stats`, for sandbox sweeps only
(operating rule owned by autocroissant-run-and-operate §7; story: autocroissant-failure-archaeology
Entry 10.12).

### Gate 0a — Regression check (keep running it after parser refactors)

```bash
python3 - <<'EOF'
from os import walk
from os.path import expanduser, join as path_join, relpath
local_path = expanduser('~/Desktop/TTSCardMaker')
for folder, _, files in walk(local_path):
    for file in files:
        if file.endswith('.psd'):
            full_path = path_join(folder, file)
            print('full_path :', full_path)
            print('relpath   :', relpath(full_path, local_path))
            raise SystemExit
EOF
git grep -n "relative_path = " archive/local-update-stats -- archive/local_update_stats.py   # :115
```

**EXPECTED (2026-10-19; file path updated 2026-10-20):** `relpath` prints a clean repo-relative path
(first walked PSD on this machine: `MDW/cardback_item.psd`), and the grep shows the
`relpath(full_path, local_path)` line in `_process_local_files`. If the grep shows a string operation (`removeprefix`, `split`, slicing)
instead, the bug has been reintroduced — stop and read the fenced-off fix below.

### FENCED-OFF wrong fix — do not do this (kept as a lesson)

`relative_path = full_path.removeprefix(local_path).strip('/')` (string-prefix stripping with the
absolute clone path) LOOKS equivalent and is not. It breaks when `local_path` carries a trailing
slash, when the walk yields a symlink-resolved or differently-normalized prefix, and it silently
degrades to the same no-op failure mode when the prefix mismatches by one character — the exact
shape of the original bug. `os.path.relpath(full_path, local_path)` normalizes both sides and
fails loudly (`ValueError`/`..`-prefixed result) instead of silently mangling. The whole incident
happened because a string operation was assumed to be a path operation; do not re-assume it.

---

## Phase 1 — Baseline measurement (all read-only)

Run all of these from the repo root before changing anything, and again after every landed change.
Record results as a new scoreboard row.

### Gate 1a — Pickle summary

```bash
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py 2>&1 | grep -v "Git token\|Trying to open\|Loaded existing"
```

**EXPECTED (2026-10-23, PICKLE a7c310e):** 818 cards; old_stats 354 names / 446 archived versions, 2 archived cards
(1 backfilled); distribution creature 297, item 188, minion 91, debuff 52, field 49, aux item 48, rulebook 48, nme 26,
buff 12, creatures 7; `cards with recorded parse problems: 0`; 0 orphans; newest `Clot White @ 2026-10-22 20:56:26`;
`entries with suspicious (non repo-relative) paths: 0`. (2026-07-11: 813; 218 / 223; item 182, field 50; 1 problem;
newest Anubisath Guardian @ 2026-06-18.) The first run after the 2026-10-23 deploy grows old_stats to about 1,155
versions / 670 names once (the history recovery: autocroissant-run-and-operate §7).

- Higher card count / newer newest-timestamp → TTSCardMaker gained cards and a sweep ran; fine,
  update the scoreboard.
- Suspicious paths > 0 → a local-mode sweep ran with the bug (since 2026-10-20 only the archived
  traversal on branch `archive/local-update-stats` walks the clone). STOP the campaign; this is now a
  data-recovery incident: autocroissant-debugging-playbook ("stats look wrong") +
  autocroissant-change-control (pickle discipline). Do not proceed on corrupted baseline.
- Problem count > 0 → run Gate 1b and classify each new entry before continuing.

### Gate 1b — Stored problems

```bash
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py --problems 2>&1 | grep -v "Git token\|Trying to open\|Loaded existing"
```

**EXPECTED (2026-10-23):** no lines (0 stored problems). On 2026-07-11 exactly one:
`20 Creature Types [Auxiliary/Rulebook/20_Creature_Types.psd]: ['MISSPELT TYPE: tornado']` (a rule page; rule pages aren't cards since 2026-10-30)

### Gate 1c — Exclusion lists (driven to zero: none left since 2026-11-09)

```bash
git grep -c "_EXCLUSIONS" -- commands/
```

**EXPECTED (2026-11-21):** nothing (2026-11-09: `commands/card_history.py:1`, a comment on the old stat list). `ABILITY_EXCLUSIONS`
held 21 names until 2026-11-09 (18 until e4e0a58 on 2026-10-21); the stat list went on 2026-10-21.
(Cross-check that imports agree with source, with the fork venv:
`~/.venvs/ac-py314-fork/bin/python -c "import sys; sys.path.insert(0,'.'); from commands.psd_parser import CardValidator as V; print(hasattr(V, 'ABILITY_EXCLUSIONS'))"`
→ `False`. If source and import disagree, a stale compiled `.so` is shadowing the `.py` — see
autocroissant-build-and-env §5: delete the leftover `.so` beside its `.py`.)

### Gate 1d — Golden parses, byte-checked against the card data

```bash
python3 - <<'EOF' 2>&1 | grep -v "Git token\|Trying to open\|Loaded existing"
import sys; sys.path.insert(0, '.')
from os.path import expanduser
from commands.card_check import clone_vocabulary
from commands.card_db import read_cards
from commands.psd_analyzer import stats_db
clone = expanduser('~/Desktop/TTSCardMaker')
stats_db.stats, stats_db.old_stats = read_cards('origin/data', clone)
parser = clone_vocabulary(clone).parser()       # fresh: an empty database (2026-11-09; _icons_from_local went 11-06)
goldens = [
    ('Mini Doomer',   'Auxiliary/Minions/Mini_Doomer.psd'),
    ('The Freezer',   'Field/1 Stars/The_Freezer.psd'),
    ('The Lich King', 'Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd'),
]
for name, rel in goldens:
    card = parser.parse(clone + '/' + rel, rel)
    db = stats_db.stats[name]
    print(f'{name:15s} ability_byte_equal={card.ability == db.ability} '
          f'types={card.types == db.types} card_type={card.card_type == db.card_type} '
          f'stats={card.stats.to_dict() == db.stats.to_dict()}')
EOF
```

**EXPECTED (2026-10-23, re-run at a7c310e):** three lines, every flag `True`. (A stats.pkl older than PICKLE 3888392 still holds The
Freezer's `(1PGT)` and prints its `ability_byte_equal=False`: pull the pickles first.) Pinned golden values (snapshot of
2026-07-11 from `parse_one.py`, re-runnable — see Provenance; canonical current expected values
live in autocroissant-validation-and-qa §3 — if these stop matching, check there before assuming
a regression):

- **Mini Doomer** → type=minion, stars=2, types=['wind','defensive_minion','light'],
  hp=5 def=2 atk=5 spd=5, ability ends `(BOT) Die.`, problems NONE.
- **The Freezer** → type=field, stars=1, types=['field'], problems NONE, ability
  character-for-character:
  `For friendly creatures:\n[water] Turns into [ice]. [ice]: +1 DEF\n(1GCD) Choose a friendly creature to turn into a [ice] and lower its speed by 1.`
  (`(1PGT)` before the 2026-10-21 cooldown update, impossibility-simulator-rules §3; stats.pkl reads `(1GCD)` from PICKLE 3888392.)
- **The Lich King** → ability's last line `Minions inherit [undead].` (a font token since TTSCardMaker 1c24dd48,
  2026-10-22; full trace in Phase 2).

Any `False` → the parser in your working tree no longer reproduces the database. Either you changed
parsing code (intended? then this is your regression signal) or a stale `.so` shadows the source
(autocroissant-build-and-env). Diagnose with Phase 2 on the failing card before proceeding.

### Gate 1e — Deep censuses (the metrics the summary hides)

```bash
python3 - <<'EOF' 2>&1 | grep -v "Git token\|Trying to open\|Loaded existing"
import sys, re; sys.path.insert(0, '.')
from os.path import expanduser
from commands.card_db import read_cards
from commands.psd_analyzer import stats_db
from commands.psd_parser import CardValidator
stats_db.stats, stats_db.old_stats = read_cards('origin/data', expanduser('~/Desktop/TTSCardMaker'))
val = [(n, CardValidator.validate(c)) for n, c in sorted(stats_db.stats.items())]
val = [(n, p) for n, p in val if p]
print(f're-validation problems: {len(val)}')
for n, p in val: print('  ', n, p)
gap = re.compile(r'\s{3,}')
res = sorted(n for n, c in stats_db.stats.items() if c.ability and gap.search(c.ability))
print(f'residual-gap cards: {len(res)}'); print('  ', res)
empty = sorted(n for n, c in stats_db.stats.items() if c.ability == '')
print(f'empty-string abilities: {len(empty)}'); print('  ', empty)
EOF
```

**EXPECTED (2026-10-23):** `re-validation problems: 1` (Computer Virus); `residual-gap cards: 10` (00 Table of
Contents, 04 Table3, 06 Reading Cards, 08 Global Turn, Michael's Blessing, Miracle Matter, Pile Of Swords, Twin
Emperors, Warcraftian Druid, Warcraftian Hunter); `empty-string abilities: 20` (the exclusion names but Shadow
Duelist). 2026-10-25 on origin/data f804ac9f: 1; 7; 21 (Shadow Duelist too). (2026-07-11: 5; 10; 20 = 17 exclusion-list names + Anubisath Guardian, Qiraji Soldier, Silithid.)

- New names in re-validation → new problem cards arrived from TTSCardMaker; add them to the
  Phase 3 option-4 target table and classify with the burn-down recipe.
- Residual-gap count grew → a card with unfilled gaps was committed upstream OR an injection
  regression landed; gap_trace it (Phase 2).

### Gate 1f — No-op diff check (proves the bot's card_data/ copy matches the data branch)

```bash
git -C ~/Desktop/TTSCardMaker fetch -q origin +data:refs/remotes/origin/data
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/diff_stats.py origin/data card_data \
    --git ~/Desktop/TTSCardMaker
```

**EXPECTED:** `added: 0   removed: 0   modified: 0`, exit code 0 (2026-07-11, then stats.pkl against HEAD). Anything
else means the copy is behind the data branch: `/update_stats` syncs it (autocroissant-run-and-operate §12).

---

## Phase 2 — Instrumented understanding

For ANY suspect card, run the injection tracer before forming a theory:

```bash
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/gap_trace.py "<path/to/card.psd>" 2>&1 | grep -v "Git token"
```

It re-drives the real `PSDParser` methods and prints 6 numbered steps. What each step can reveal:

| Step | Shows | A wrong parse looks like |
|---|---|---|
| [1] creature-types above midline | which icons became `card.types` tags | an inline icon stolen into tags (icon y just above `card_mid_y`) → its gap goes unfilled |
| [2] raw ability text layers + bbox | text layer presence and y-position | 0 layers → NO ABILITY LAYER; text present but blank (`'\r'`) → empty ability; an extra text layer joining in wrong order |
| [3] joined text with `<GAP:n>` markers | every 3+ space run the injector will target | a gap that is really table formatting; a missing gap where an icon sits (author used ≤2 spaces) |
| [4] below-midline icons, sorted + prune decision | injection candidates, row grouping (40px), `max(last_y//3, card_mid_y)` threshold | a legitimate icon in `dropped:` (prune too aggressive); row grouping merging two visual rows |
| [5] gap count vs kept types | the ordinal balance | MISMATCH → leftovers appended to last line, or gaps left unfilled |
| [6] final text after injection + punctuation cleanup | what would be stored | `[type]` in the wrong slot; punctuation cleanup (`\s+([:;,\.\?!])`→`\1`, psd_parser.py:947 on 2026-10-23) having eaten a legitimate gap before punctuation |

### Worked example — Nebulous Precipice (measured 2026-10-23, TTSCardMaker a7d1fe56)

```bash
~/.venvs/ac-py314-fork/bin/python .claude/skills/autocroissant-diagnostics-and-tooling/scripts/gap_trace.py "$HOME/Desktop/TTSCardMaker/Field/3 Stars/Nebulous_Precipice.psd"
```

**EXPECTED:** PSD 1200x1800, card_mid_y=900. [1] tags `['field']`. [2] one text layer at (x=26, y=1229).
[3] one gap: `Friendly<GAP:5>gain +0.5 DEF and +1 SPD.` [4] one icon: `darkmatter` at (x=269, y=1207); prune
threshold `max(1207//3=402, 900)=900`, kept `['darkmatter']`, dropped `[]`. [5] `gap count = 1 vs kept types = 1
(match)`. [6] first line `Friendly [darkmatter] gain +0.5 DEF and +1 SPD.` Due to become a `[darkmatter:glow]` token
once the glow font lands (owner); then use another `images` card.

**The Lich King, the 2026-07-11 example:** then `[3] Minions inherit<GAP:7>.` filled by a visible `undead` icon at
(734, 2239) (prune `max(746, 1200)`, 1 vs 1, `undead` both a tag above the midline and an inline icon below: why the
midline exists). Since TTSCardMaker 1c24dd48 (2026-10-22) its text holds the `[undead]` token and the icon layer is
hidden: no GAP, 0 icons, 0 vs 0 (match), the same final text. It now tests the token path, not injection.

### Counterexample — Warcraftian Hunter (why gap-counting alone cannot be a validator)

```bash
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/gap_trace.py "$HOME/Desktop/TTSCardMaker/Creatures/World Of Warcraft/4 Stars/Warcraftian_Hunter.psd" 2>&1 | grep -v "Git token"
```

**EXPECTED (2026-07-11):** [3] shows FOUR gaps — `<GAP:23>Turtle<GAP:17>Cat` /
`<GAP:23>Hawk<GAP:16>Wolf` — which are a two-column visual table of pet names, not icon slots.
[4] shows ZERO below-midline icons. [5] `gap count = 4 vs kept types = 0` — mismatch — and the
final text is CORRECT precisely because nothing was injected. This card is in the residual-gap
census by design. Any validator or "fix" that treats every gap as an icon slot breaks this card;
any whitespace normalization destroys its columns (see Known wrong paths).

Classify every suspect into exactly one bucket before proposing a fix: missing/blank text layer |
icon misrouted by midline | icon wrongly pruned | ordinal gap/type mismatch | leftover-append
surprise | punctuation-cleanup artifact | legitimate layout (no fix; certify). If a card fits no
bucket, the pipeline model in **impossibility-cards-reference** is incomplete — update understanding
before code.

---
