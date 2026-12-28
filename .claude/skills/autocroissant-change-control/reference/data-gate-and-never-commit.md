# autocroissant-change-control: data-gate-and-never-commit

Part of `autocroissant-change-control`; index and scope: `../SKILL.md`.

## The data gate (the card data)

**The user-ranked #1 costliest failure class in this project is card data corruption** (in the pickle era: cca0aaf,
2025-11-10, old_stats.pkl ballooned by duplicate archiving; reverted the same day as eb9aa84). The card data now has
gates in the build (G1 floor, G2 archive ceiling, G3 round trip, G4 same-blob re-parses, G5 quality, G6 one writer;
DATA_BUILD_ACTION.md §13): a refusal commits nothing and uploads the would-be db/. What passes them is reviewed in the
data commit's per-card lines and the run's job summary; to measure it, diff two data commits:

```
GIT_NO_LAZY_FETCH=1 git -C ~/Desktop/TTSCardMaker fetch -q origin +data:refs/remotes/origin/data   # no --depth: full history since 2026-11-10
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/diff_stats.py origin/data~1 origin/data \
    --git ~/Desktop/TTSCardMaker
```

Exit 0 = no changes; 1 = changes found — read them; 2 = load error. Red flags: cards "removed" that nobody deleted,
mass path changes, type counts shifting, hundreds of cards whose only change is `timestamp`, old_stats growing more
than about 10% in one run (the `-- history --` section). A version is archived only when a card's data changes
(`card_history.record_versions`), so a `cards:`/`force_update` re-parse of unchanged PSDs should not grow it at all. Bad data
that passed: pin the builder ref or disable card-sync.yml, then dispatch `restore=<good data commit>` (DATA_BUILD_ACTION.md
§13). Interpretation guide and the other scripts: **autocroissant-diagnostics-and-tooling**. The full acceptance
procedure for parser changes (goldens → old-vs-new sweep → diff review): **autocroissant-validation-and-qa**.

**The reminder store** (`reminder.json`, gitignored; `reminder.pkl` before 2026-10-24) is
volatile per-host scheduling state: never committed. Edit `reminder.json` by hand only with the bot stopped (the bot
rewrites it on every firing and refuses an unreadable one: reminders off). Its saves are atomic (temp file, fsync,
replace), as card_db's writes are.

## What must NEVER be committed

Verified against `.gitignore` and `git ls-files`, 2026-07-11; line numbers re-read 2026-10-20 (53db8ee
added `reminder.pkl.tmp` and `.claude/settings.local.json` and fixed the `*.pyd`/`*.dll` patterns;
05c643e dropped the `models/` lines with the AI code; repo_history.json and type_emojis.json lines added 2026-10-20 shifted the rest by 6)
and 2026-10-23 (the font and card-data lines shifted the rest again) and 2026-11-12 (the build-artefact block deleted):

| Path | .gitignore line | Why |
|---|---|---|
| `config.py` | 13 | Secret tokens (TOKEN, GIT_TOKEN...). Per-machine. A leaked token means rotation, not deletion — git history is forever |
| `.ssh/` | 14 | Credentials, same reasoning |
| `/reminder.json`, `reminder.json.tmp` | 71-72 (2026-10-26) | Volatile per-host scheduling state (see above). Production's copy is committed to `backup/reminder.json` by the bot (commands/backup.py, from a separate clone; run-and-operate §9), so pull before pushing main |
| `/forum_votes.json`, `forum_votes.json.tmp` | 74-75 (2026-11-09) | The proposal forum's per-host settings and steps done (commands/forum_votes.py); edit by hand only with the bot stopped |
| `repo_history.json`, `.tmp` | 17-18 (added 2026-10-20) | Per-machine map of repo path -> commit that last changed it, rebuilt from the history clone by commands/repo_history.py |
| `type_emojis.json`, `.tmp` | 20-21 (added 2026-10-20) | Per-machine map of bot application id -> {type emoji name -> icon blob it was made from} (commands/type_emojis.py); if deleted, startup adopts the existing emojis as current (an icon edited meanwhile then needs `/sync_emojis refresh:True`) |
| `card_data/` | 23 (2026-10-22) | The bot's copy of the Card sync data (the data branch's `db/`; commands/card_sync.py) |
| `card_tree.json`, `.tmp` | 27-28 (2026-10-25) | The card repo's last tree and its ETag, the card list at startup (commands/query_card.py) |
| `.claude/settings.local.json` | 34 (added 2026-10-19) | Personal Claude Code settings; the shared `.claude/skills/`, `agents/` and `credits-roles/` ARE committed |
| `music/` | 31 | yt-dlp downloads; bulky, regenerable (dir kept by the tracked `music/.gitignore` stub — no `.gitkeep` exists despite the `!music/.gitkeep` exception) |
| `*.log`, `logs/`, `*.csv`, `*.txt` | 48-51 (`requirements-dev.txt`, `requirements-cards.txt` and `requirements-bot.txt` re-included at 52-54) | Logs and the /export_cards //export_rulebook exports (`stats.csv`, `stats.txt`, `rules.txt`) land in the repo root; the globs keep them out |

**Trap inside that table:** `*.txt` is gitignored, yet `requirements.txt` is
tracked — only because already-tracked files ignore .gitignore. Any NEW `.txt` (or
`.csv`) file you create will be **silently skipped by `git add .`**. If a new text file genuinely belongs in the repo, that is a
deliberate change-control decision: either force-add it or (better) amend
.gitignore in a reviewed code commit.
