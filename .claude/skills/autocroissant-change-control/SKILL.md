---
name: autocroissant-change-control
description: "How AutoCroissant changes are classified, gated and shipped. Use before: committing, pushing, merging or reverting; adding, renaming or removing a slash command; editing requirements files (requirements-bot.txt: the jetson's pins) or .gitignore; an import in a module the bot loads (the card toolchain stays out); moving CardInfo/CardStats or a commands/*.py module; touching the card data or the /pull and /update self-update; \"cleaning up\" odd code (x[len(x)-1], func = to_thread(func))."
---

# AutoCroissant change control

How changes get classified, gated, and shipped in this repo. AutoCroissant is a
personal Discord bot with **no CI** (a short `README.md` since 2026-10-20) and only an offline pytest suite (`tests/`) — the rules below are the
real safety system, and every one of them exists because something broke.
Facts and line numbers verified 2026-07-11 (repo at commit 284d13c, 192 commits); re-verified 2026-10-20
(HEAD 9fb3093, 207 commits), after that day's optimization pass (working tree on 167f30a), and on 2026-10-23
(main 2ada357, 635 commits: counts, line numbers, the deploy rules and the history recovery).

**Jargon, defined once:**

- **The card data**: `db/` on TTSCardMaker's orphan branch `data` (`stats.json`, `old_stats.json`, `psd_details.json`,
  `manifest.json`, `changelog/`), written only by its Card sync Action (the builder is this repo's
  `commands/card_data.py`); the bot syncs a gitignored copy into `card_data/`. Its history is the data branch's commits.
- **The pickles** (history): `stats.pkl`, `old_stats.pkl`, `aliases.pkl` and `psd_details.json` were this repo's committed
  database until 2026-10-25 (DATA_BUILD_ACTION.md step 10 deleted them, with `/push` and the `CARD_SYNC` switch). Their
  **PICKLE commits** (message literally `PICKLE`, made by the bot's `/push`) stay in git history; nothing reads them since 2026-10-25 (the seed and the
  allow-list unpickler went at step 10).
- **Dev machine**: where a human edits code and runs `git push`.
- **Running host**: whichever machine currently runs the bot. Production is the Jetson
  (systemd `autocroissant.service`, Python 3.14 venv `~/venvs/autocroissant` since 2026-10-20); the owner's Mac at other times. It
  writes no card data.
- **TTSCardMaker**: the separate repo of ~904 card PSDs (`MichaelJSr/TTSCardMaker`,
  cloned at `~/Desktop/TTSCardMaker`). Card artwork/text lives THERE, not here. Since 2026-10-19 it also
  holds the stoogedings icon font, the card website, the Card sync Action and the card data's `data` branch
  (**ttscardmaker-companion**).

## The four change classes and their gates

| Class | Examples | Ships how | Gate before shipping |
|---|---|---|---|
| (a) Code | any `.py`, requirements files, skills | `git push` from a dev machine → on the Jetson: the `jetson-deploy` skill (pull, `requirements-bot.txt` wheels, leftover build files removed, restart (always), journal check). Nothing is compiled since 2026-11-11, so Discord `/pull` + `/restart_bot` or `/update` also bring the new code, but they install nothing: a `requirements-bot.txt` change needs the deploy. **Deploy rule:** push main and deploy the jetson in one sitting (2026-10-22/23: a pull next to stale `.so` files failed at import; the jetson's leftovers went 2026-11-11). A psd-tools fork tag change is one line in `requirements-cards.txt` (the one pin; the card Actions install that file from main): nothing on the jetson, which has no fork since 2026-11-11 | The offline suite passes before every push: `~/.venvs/ac-py314-fork/bin/python -m pytest -n auto -q tests` (1350 passed at AC 541feb9c with `AC_SITE_SRC` at TC 25077c28; at `-n 3` under nice 15 and the utility clamp 3 to 18 minutes on 2026-11-22/23 (3:08 to 18:05, most 4 to 10), by the box's load; the full command: autocroissant-validation-and-qa row 1c). Then the Fable push review (non-negotiable 9). A change to the parser or any card module also needs the 769-PSD old-vs-new parse gate (every live PSD on 2026-11-21) (validation-and-qa §4.1 method A: 0 differences, or every difference intended and written down first). A parser change that must reach the stored cards bumps `PARSER_VERSION` (psd_parser.py:27; 7 since 2026-11-09): the next Card sync re-parses every card once (769 PSDs over budgeted runs, approved through gate G4; validation-and-qa §4). A change to what `card_plates` writes (a new picture kind, cuts, crops) reaches the live plates only through one Card checks `all` dispatch once it is on AC main (a plate is made again only when its PSD is checked again), as a `psd_details` VERSION bump makes the build gather records again: whoever lands it dispatches it. **Deploy only when the push changed a file the bot loads** (the 21-module closure, autocroissant-architecture-contract; main.py, global_config.py, requirements-bot.txt); card-side modules ship through TTSCardMaker's Actions, which check them out from main. **Two repos, one change:** land first the side the other runs (AC first when TTSCardMaker's workflows call a new AC flag or CLI, e.g. card-preview.yml's `--take`, 2026-11-13; TC first when the bot or the AC tests read a new TC file); after a TC push the AC suite needs `AC_SITE_SRC` at that TC head. Never push a test or work branch to TTSCardMaker (owner 2026-11-11: every push there posts in #github-updates): Actions are tried by dry dispatches on main or locally. Checklist below if it adds a command; non-negotiables table always |
| (b) Data (the card data) | db/ on TTSCardMaker's `data` branch | Written ONLY by the Card sync Action (stage `build`, `python -m commands.card_data`; at most one data commit per run, never forced; gates G1-G6); people change it through its inputs: the PSDs, PNGs and `site/` files on TTSCardMaker main (class (d)). A data rollback is a `restore=<good data commit>` dispatch (DATA_BUILD_ACTION.md §13). Until 2026-10-25 the pickles here, written by `/update_stats` and committed by `/push` | **The data commit's review** (its per-card lines and the job summary; `diff_stats.py` between two data commits, below) |
| (c) Config | config.py values (TOKEN, ADMINS, GIT_TOKEN, browser_cookies, ...) | Edited by hand per machine. NEVER committed (gitignored, `.gitignore:13` as of 2026-11-12). Values are secret — never print or quote them | New config *fields* route through autocroissant-config-and-flags |
| (d) Card content | a card's art, ability text, stats, folder; Types/ icons, the stoogedings font and its manifest | Edit in TTSCardMaker (or on the website) and push THERE; Card sync re-parses and commits the data, the bot syncs it (and re-syncs emojis via `/sync_emojis`) | TTSCardMaker's own process; then the data gate applies to the re-parse. Renaming or deleting a Types/ PNG is a cross-repo change — ttscardmaker-companion §1.7. **Our scripted card commits** (sweeps, fixes): one rewrite per card per pass; the guards' dry run with `--repo` (nothing to tell); a Photoshop 2023 open test of every rewritten PSD on a copy; each card's blob on origin/main re-checked right before the push (never overwrite a card maker's newer Photoshop work); the trailer `Card-sweep: <kind>` when nothing in the card really changes, else Card sync posts it as New art. A wording fix is a real change: its own commit, no trailer. Invisible fixes (fonts, leading, stray styles) ship when two independent judges both answer YES (certain) (Fable on credits, `.claude/credits-roles/judge.md`); wording waits for the owner (2026-11-19) |

If your change mixes classes, split it. The card data is never committed by hand: a hand build is published only as the
Card sync fallback (DATA_BUILD_ACTION.md §13, "By hand on the Mac").

## The self-update machinery (what /pull and /update actually do)

All in `commands/update_bot.py` (registered in `main.py`). **The canonical
step-by-step anatomy — every message each command prints, the failure table, the
rebase fallback, and the restart mechanics — lives in autocroissant-run-and-operate
§5.** What change control needs you to know:

- **/pull** → `git_pull()`: fetch + merge, never a reset. On merge **CONFLICT** every file takes the remote side
  (`checkout --theirs`), committed as `AUTO-RESOLVE: Merge conflict resolved (accepted remote)`. The bot's clone commits
  nothing else (the reminder backup pushes from a separate clone), so a /pull is normally a fast-forward.
- **/update** → `update_bot()`: `/pull`, then stops the five loops and restarts (a failed pull leaves the bot running, 2026-12-25). With `force_reset:True` it instead
  runs `git reset --hard origin/main` (`git_reset_hard`) and restarts: it discards local code changes only (the card
  data is gitignored in `card_data/` and on GitHub).
- **/push** was removed on 2026-10-25 (step 10). Until then it committed the pickles as `PICKLE`, rebased onto new code
  and pushed, and /pull kept the pickles "ours" on a conflict and rescued cards a file-by-file merge dropped
  (`_rescue_merged_cards`): autocroissant-failure-archaeology.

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

## Checklist: add a new slash command

Worked example to imitate: the `/update_stats` block in main.py (its options are admin-gated).

1. **Write the worker function** in the right `commands/*.py` module (query logic in
   query_card.py, parsing in psd_parser.py, the card data's sync and /update_stats in card_sync.py (the build is
   commands/card_data.py, run by the Card sync Action), GitHub access in
   github_api.py, admin in management.py, etc.). Plain
   `def` is fine — it will be thread-wrapped. The body must follow the queue rules:
   never `await` Discord or call `interaction.followup` directly from worker code;
   send via `queue_message` / `queue_file` / `queue_edit` / `queue_command`
   (commands/utils.py:36-60). **autocroissant-architecture-contract** owns the
   full contract (queues, 15-minute interaction-token fallback, `lacks_admin`,
   which returns True when the user is NOT an admin, utils.py).
2. **Register it in main.py**, copying the house pattern exactly:
   ```python
   my_worker = to_thread(my_worker)                # rebind FIRST, on its own line
   @tree.command(name="my_command", description="...")
   @app_commands.describe(
       some_arg='What this argument does.',
   )
   async def slash_my_command(interaction: Interaction, some_arg: Optional[bool] = True):
       await interaction.response.defer()          # or send_message(...) for quick acks
       await my_worker(interaction, some_arg)
   ```
   `to_thread` (utils.py:80-89) wraps blocking functions in `asyncio.to_thread` and
   passes `async def` workers through unchanged, so the rebind line is correct for
   both. Keep the `func = to_thread(func)` line immediately BEFORE the decorated
   wrapper — that is the convention every block follows; see "looks safe but isn't"
   for why you must not delete or fold it.
   Admin-only commands start with the `if lacks_admin(interaction): ... return`
   block (copy it from /pull). A whole admin command block to copy: `/sync_emojis`
   (2026-10-19; `grep -n 'name="sync_emojis"' main.py`).
3. **Add `@app_commands.describe`** for every parameter. Description wording and
   style: **autocroissant-docs-and-style**. Note Discord quirks that already shaped
   signatures here: big integers (guild/user IDs) are passed as `str` because Discord
   ints cap around 15 digits.
4. **Add a help entry** in `commands/help.py`: pick the right dict
   (`general_commands`:7, `text_commands`:30, `card_commands`:43,
   `stats_commands`:86, `music_commands`:121), key format
   `"/my_command <required> [optional]:"`, value = description string.
   `print_help` dispatches on the category word.
5. **Mind the import closures** if you created a NEW module or a new import. The bot's (main.py's, lazy imports
   included) must never reach the card toolchain (psd_tools, scipy, fontTools, uharfbuzz, freetype, aggdraw):
   `tests/test_bot_env.py` walks it and fails, and every third-party package it imports needs a pin in
   `requirements-bot.txt` (the jetson installs that file alone since 2026-11-11). Card-side code a bot module would
   otherwise carry gets its own module (2026-11-11: `RemotePSD` left github_api for `psd_remote`; /fonts reads the data
   build's report instead of psd_details). TTSCardMaker's Actions
   sparse-check out bot modules by path (card-guards.yml: its list is `card_guards.SPARSE_FILES`, 27 entries on 2026-11-11 including `psd_edit`,
   `card_bake`, `txt2_repair`, `png_export`, `psd_diff`, `psd_remote` (until 2026-11-12, when card_check's range reads went) and the card and font checks it runs since 2026-10-25; card-sync.yml, the live bake, build and save since the cutover
   2026-10-24, checks out `card_data.SPARSE_FILES`, whose test runs `--help` on the build, the bake and the save with
   exactly that list), so renaming or moving one of those files, or adding an import to one, breaks an Action; the lists
   have a test that copies exactly it and runs `--help` (tests/test_card_bake.py, test_card_guards.py, which also runs the
   two checks' `--help` from it and checks card-guards.yml's list is `card_guards.SPARSE_FILES`, and test_card_data.py;
   card-edits.yml and tts-save.yml, deleted at the cutover, and card-check.yml and font-check.yml, folded into the guards on
   2026-10-25, had lists of their own). A module imported only inside a function must still be in `SPARSE_FILES` and in
   TC card-guards.yml's `BOT_FILES` (the same order); card_guards imports such modules at the top (`status_font`,
   `psd_details`, `# noqa: F401`) so `test_action_shaped_copy` enforces it. 2026-11-09: `psd_details.py` was missing, and
   `standard_folders` counts every exception as a refusal, so the folders fix never ran on GitHub (AC 7735f28d, TC
   4fa6f6a4). 2026-11-11: card_plates imports `psd_details` at the top for the same reason (card-checks.yml's list,
   `card_checks.SPARSE_FILES`, lacked it: template-bar cards got no bar pictures in Actions). A new file in a list lands in TTSCardMaker first (a path
   that does not exist yet checks out nothing), then here. Nothing is compiled (Cython went 2026-11-11, autocroissant-build-and-env §5).
6. **Ship and sync.** Push from the dev machine, then deploy on the Jetson as in class (a)
   (`/update` or `/pull` + `/restart_bot` work too, but install no `requirements-bot.txt` change). Commands register with Discord at startup:
   `on_ready` (main.py:115-144) records every command in `slash_registry` (which is
   also what lets reminders invoke commands) and syncs per guild
   (`sync_guild_commands`, main.py:102-110). If the command does not appear after
   restart, run `/sync_global` (main.py:757). Client-side, Discord may need a
   reload before new commands show up.
7. **Verify** by invoking the command in Discord; do not run `python3 main.py`
   casually to test — starting the bot connects it to the live guilds
   (autocroissant-run-and-operate owns safe start procedure).

## Non-negotiables

Each rule cites the incident that created it. Rules without their incident get
ignored — read the story before you decide the rule doesn't apply to you.

| # | Rule | Rationale + incident |
|---|---|---|
| 1 | **Don't churn `x[len(x)-1]`, and never sweep code mechanically.** Nothing is compiled since 2026-11-11, so `x[-1]` is fine in new code; the old idiom stays where it is. | Cythonization (f7c915c, 2025-12-02) set `wraparound=False`, making `x[-1]` undefined behavior in compiled code. dd800bc (2026-01-30) is a one-line commit converting `bboxes[-1]` → `bboxes[len(bboxes)-1]`. The same mechanical negative-index purge in f7c915c also introduced the `removeprefix` local-path bug, live until 2026-10-19 — full story in **autocroissant-failure-archaeology** Entry 1 |
| 2 | **Never collapse runs of whitespace in ability text.** | Gaps of 3+ spaces are where type icons sit; they are the injection signal for `_inject_type_names`. The 2026-02-08 whitespace saga (8 commits in one day — 7 parser commits plus a mid-saga PICKLE — 1c26747 through 3bbaa2b/4bcee6b; chronology in autocroissant-failure-archaeology Entry 2) added `\s{2,}` collapsing to fix two cards, broke others, and ended with 3bbaa2b "Fix the issue of collapsing spaces" deleting the collapsing entirely. Whitespace is load-bearing |
| 3 | **All Discord sends from worker code go through `queue_*`.** No direct awaits of Discord from workers. | Single event loop + deferred dispatch with a fallback chain that survives the 15-minute interaction-token expiry. Detail owned by **autocroissant-architecture-contract** |
| 4 | **No AI on main.** Since 2026-10-20 the AI generation code lives only on branch `archive/ai-generation`; main must run with requirements.txt alone and gets no torch-family imports. | The diffusion capability is an experiment by owner doctrine; the bot must run perfectly without it. Verified 2026-07-11: clean venv with requirements.txt only → `import main` succeeds, torch absent. Detail owned by **autocroissant-ai-boundary** (branch `archive/ai-generation`) |
| 5 | **Every data change is reviewable.** The card data is JSON, one card per line, on a branch whose commits carry per-card lines; the build's gates refuse the known bad shapes, and diff_stats.py measures any two data commits. | cca0aaf (2025-11-10) pushed a bad pickle snapshot (old_stats.pkl 3196 → 12041 bytes, duplicate archiving); it shipped because nobody could see what changed inside a binary blob. Reverted same day (eb9aa84). Hence the JSON data and the gates (DATA_BUILD_ACTION.md, 2026-10-22) |
| 6 | **Data from the archived local traversal (branch `archive/local-update-stats`) never reaches the card data.** It exists for sandbox sweeps only. | History: until 2026-10-19 local mode no-op-stripped "TTSCardMaker" from absolute paths and would have misclassified every card (the removeprefix bug, fixed with `relpath`; archaeology Entry 1). Still true after the fix: with its default `use_local_timestamp=True`, local mtimes are compared with stored GitHub commit dates — 813/813 newer on 2026-10-19 — so a local run archives every card into old_stats.pkl, the cca0aaf/e5f5393 balloon pattern (docs/BUGS_AND_IMPROVEMENTS.md B6). The slash default became remote on 2026-10-20 and the same day local mode was archived: `use_local_repo`/`use_local_timestamp` no longer exist on the command, and stored reminders naming them fail binding when due (the `RETIRED_OPTIONS` dropping shim was removed 2026-10-25) |
| 7 | **Never overwrite a card maker's newer Photoshop work.** Re-check each card's blob on origin/main right before a card push. | 2026-11-11: the guards rewrote Croissant's own push (TC 4047d03e over his 78756b52; TC 91142142 put his Tyler and Pizza back as he pushed them); the owner paused the guards' rewrites for about 25 minutes (archaeology 10.39) |
| 8 | **Every scripted card commit without a real card change carries `Card-sweep: <kind>`** (`changelog.SWEEP_TRAILER`). | 2026-11-09: batches without it posted about 950 cards to Discord as New art |
| 9 | **A Fable review on API credits before every code push, both repos.** Code = `.py`, `.lua`, `.js`, `.html`, `.css`, `.yml`, `.sh`, requirements files; a push with none (docs, skills, `reminder.json`, data, PSD/PNG cards) skips it. After fetch, rebase and the suite: `credits_review` with `role_file=/Volumes/Work/AutoCroissant/.claude/credits-roles/push-review.md` (absolute, for both repos), `diff="@{u}...HEAD"` (three dots), `repo=<repo>`, the touched code files in `files`. Workflow agents: `claude-credits review -q "<question>" --role-file <same> --diff '@{u}...HEAD' --repo <repo> -f <file>...`. Check each finding against the code; fix a real BLOCKER, rerun the suite, push (no second review unless the fix is large). If the tool has no credit, one Opus agent review instead. A diff touching `site/logins/` never goes as `diff` (diffs are not path-filtered; the tool refuses those paths only as files): write `git diff @{u}...HEAD -- . ':!site/logins'` to a file in `$TMPDIR` and pass that in `files`. | Owner 2026-12-10: the plans' monthly API credits are free and expire; a second model catches what one light pass misses (the `claude-credits` MCP server) |

## Changes that look safe but aren't

- **Renaming a `CardInfo`/`CardStats` field (commands/card_models.py).** The card data's records are CardInfo's
  attribute names (`card_db.record`), read by the bot, the build and TTSCardMaker's site build (`CARD_FIELDS`): a rename
  needs a data migration and the site's field lists in lockstep (precedent: the "Big massive refactor", 366c8d9,
  2025-10-20, rebuilt the pickles in the same commit).
- **A sweep "cleaning up" `x[len(x)-1]` to `x[-1]`** (harmless since nothing is compiled, 2026-11-11, but churn:
  non-negotiable #1), or `.removeprefix()`-style "modernizations" without checking what the original expression did —
  that exact move created the local-path bug that lived from 2025-12-02 to 2026-10-19.
- **Deleting or merging a slash handler block in main.py, or changing its `name=`.** Each
  `@tree.command` registers its function at def time and `slash_registry` keys on `cmd.name`, so the
  Python def name is decorative: the two duplicate names (C5) were renamed on 2026-10-20 to
  `slash_set_repo` and `slash_delete_all_music` with no registration change (`tests/test_robustness.py`
  checks names are unique and map to the right commands). Deleting a block, or editing `name=`,
  does change what is registered and breaks stored reminders. Detail: **autocroissant-architecture-contract**.
- **Removing or moving the `func = to_thread(func)` rebind lines** because they look
  redundant next to the decorator. The rebind is what makes a blocking worker
  awaitable; break it and the command fails (or blocks the event loop) only when
  first *invoked*, not at startup — so it survives a smoke test and dies in
  production. Keep rebind-then-decorator, one block per command.
- **Adding a new `.txt`/`.csv`/`.log` file and assuming git tracks it.** The
  gitignore globs (lines 48-51 as of 2026-11-12) silently exclude it (see the trap note above).
- **Adding torch/diffusers or other AI deps to `requirements.txt`.** That breaks
  non-negotiable #4 (AI lives only on `archive/ai-generation`).
- **Pushing a hand build to `data`** outside the Card sync fallback (DATA_BUILD_ACTION.md §13): Card sync is the one
  writer; gate G6 refuses a run whose data tip moved under it.
- **Letting a test or script write the live reminder store.** `tests/conftest.py`'s `live_files_untouched` fixture
  hashes reminder.json around the run and fails it on any change; tests run in a temp cwd.
- **Editing card text or stats in this repo.** Ability text and stats live in
  TTSCardMaker PSDs (class (d)) and the website's `site/Card Edits.json`; the card data is the build's output.
- **Renaming a Types/ icon PNG in TTSCardMaker "to fix a name".** Image-layer type names,
  font tokens, emoji names and website icons all key off the file stem; the font manifest
  keeps the old entry, so old tokens keep parsing while the card shows letters. Add an alias
  instead (ttscardmaker-companion §1.7).
- **Turning a pixel miss back into a refusal** in the bake (`psd_edit.baseline`, `gate_idempotence`) or the push guards'
  PNG export (`png_export`, G6; landed 2026-10-23, off until the TTSCardMaker repo variable CARD_GUARDS is set). Since 2026-10-23 (owner: "let's not refuse bakes for failing
  the pixel check anymore. rather, we should improve psd-tools and fix these as we come across them") a box past the
  parity bar is baked or written and its miss told (report, commit note or comment); only `psd_edit.PARITY_FLOOR` (more
  than 25% of the box's pixels past 24; a card the guards draw whole, new or beside its PNG, per text and stat box, not
  over the card), a missed box whose render shows no change (a blank render) or a read-back that is not the edit
  refuses. A miss is fixed in the psd-tools fork, not by refusing the card; a new pixel refusal needs the owner.
  Since 2026-11-13 (owner) the bar for the bot's drawings is: looks the same by eye. No sweep only for parity; a review
  never rejects a change for a sub-visible Photoshop difference.
- **"Simplifying" /update's diverged-checkout handling** (commands/update_bot.py `git_pull`: the merge-base check, the
  merge pull taking theirs on a conflict, the `--rebase` fallback). The owner kept it on purpose on 2026-10-26 (don't
  re-ask); OJWikibot's commands/update_bot.py keeps the same handling.
- **`git stash` in any repo or worktree.** The stash is shared by every worktree of a repo (2026-11-13: two fixers
  popped each other's). Commit to your own branch or save a patch file.
- **Changing `ICON_MANIFEST_PATH` (global_config.py) / `ICON_FONT_PREFIX` (psd_parser.py) or `emoji_name` rules
  in type_emojis.py** without the matching TTSCardMaker change. These are cross-repo contracts
  (values: autocroissant-config-and-flags).

## When NOT to use this skill

- Diagnosing why something is broken → **autocroissant-debugging-playbook**.
- The history/root-cause behind an incident cited here (removeprefix bug, eb9aa84
  revert, whitespace saga, the 2026-10-19 fix batch) → **autocroissant-failure-archaeology**.
- The TTSCardMaker side (icon font, card website, Types/ naming) → **ttscardmaker-companion**.
- Queue/threading/registration internals and invariants → **autocroissant-architecture-contract**.
- Running, restarting, syncing, or handing the bot between machines → **autocroissant-run-and-operate**.
- diff_stats.py and the other scripts' usage/outputs → **autocroissant-diagnostics-and-tooling**.
- Evidence standards and the parser-change acceptance procedure → **autocroissant-validation-and-qa**.
- Adding/altering config fields or flags → **autocroissant-config-and-flags**.
- Environments, requirements files, dependency installs → **autocroissant-build-and-env**.
- Anything AI/diffusion-side → **autocroissant-ai-boundary** (branch `archive/ai-generation`).
- Command-description and help-text wording → **autocroissant-docs-and-style**.
- Card semantics (folders, layers, injection) → **impossibility-cards-reference**.

## Provenance and maintenance

All file:line references verified 2026-07-11 at commit 284d13c; the ones changed in this file
re-verified 2026-10-20 (HEAD 9fb3093). Line numbers drift;
re-verify with the commands below (run from `/Users/michaelsrouji/Desktop/AutoCroissant`)
before relying on any of them. If a check disagrees with this file, trust the check
and update this file.

| Fact | Re-verify with |
|---|---|
| The pickles are gone; their PICKLE history stays | `git ls-files '*.pkl'` (nothing); `git log --oneline -3 -- stats.pkl` (the deletion first) |
| No /push; the bot commits nothing | `grep -n "git_push\|PICKLE\|commit(" commands/update_bot.py` (only the AUTO-RESOLVE commit) |
| Merge strategy: theirs on a conflict | `grep -n -- "--ours\|--theirs" commands/update_bot.py` (--theirs only) |
| The data's one writer and its gates | DATA_BUILD_ACTION.md §13; `grep -n "^def gates\|G6" commands/card_data.py` |
| force_reset behavior and its "dangerous!" label | `grep -n "force_reset" main.py commands/update_bot.py` |
| restart: `./startup.sh` if present, else re-exec main.py (the Jetson has no startup.sh) | `grep -n "execv\|execl" commands/update_bot.py` |
| Gitignore coverage (config.py, .ssh, reminder.json, music, txt/csv/log) | `git check-ignore -v config.py reminder.json music/x a.txt a.csv a.log` |
| Grandfathered requirements.txt | `git ls-files '*.txt'` |
| Incident hashes and their diffs | `git show --stat cca0aaf eb9aa84 366c8d9 f7c915c` ; `git show dd800bc` ; `git show 3bbaa2b 4bcee6b` |
| Nothing compiled; the bot's closure free of the card toolchain (2026-11-11) | `ls setup.py` (none); `python -m pytest -q tests/test_bot_env.py` |
| to_thread passes coroutines through; queue_* helpers | `grep -n "def to_thread\|def queue_" commands/utils.py` |
| /update_stats is remote-only; local mode archived (since 2026-10-20) | `grep -rn "use_local" main.py commands/` (finds nothing since 2026-10-25); `git cat-file -e archive/local-update-stats:archive/local_update_stats.py && echo archived` |
| Rule 6 history: local-path fix lives on in the archive branch | `git grep -n "relpath(full_path" archive/local-update-stats -- archive/local_update_stats.py` (:115); `git grep -c "removeprefix(" archive/local-update-stats -- archive/local_update_stats.py` (no output: the word only appears in the header's history note) |
| No reminder retirement shims (removed 2026-10-25) | `grep -n "RETIRED_\|_drop_retired" commands/analytics.py` (finds nothing) |
| Handler names unique (C5 fixed 2026-10-20) | `grep -n "def slash_set_r\|def slash_delete_" main.py` (5 distinct names) |
| Registration pattern example block | `grep -n "update_stats = to_thread" main.py` |
| Help dict names and lines | `grep -n "_commands = {\|def print_help" commands/help.py` |
| Offline suite before a push | the command and count in autocroissant-validation-and-qa row 1c |
| The one-sitting rule | memory `jetson-server` |
| No pickle constants or switch | `grep -n "PKL\|CARD_SYNC" global_config.py` (no hit) |
| diff_stats.py gate exists and documents its exit codes | `head -20 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/diff_stats.py` |
| Commit count / current head (date-stamp anchor) | `git rev-list --count HEAD` ; `git log --oneline -1` |
| Atomic writes of the card data copy | `grep -n "^def write_text\|^def write_bytes" commands/card_db.py` |
| The guards' sparse list (27 entries on 2026-11-11) and its top-level imports of lazy modules | `grep -n -A6 "^SPARSE_FILES" commands/card_guards.py`; `grep -n "noqa: F401" commands/card_guards.py` (status_font, psd_details) |

2026-10-21: atomic locked pickle saves (B10) added to class (b) and the pickle discipline; `*.pkl.tmp` row; line numbers re-pointed.

2026-10-21 (titles): class (a) gate names the PARSER_VERSION rule (version 2: the printed title; suite 356 passed, 18 skipped; the class (a) row now says 356 tests, 74 s).

2026-10-21 (S7): `/bake_cards` is the newest admin command block (checklist step 2; help dict lines re-pointed, `card_runner` named among the uncompiled modules in step 5); tests/test_robustness.py counts 52 commands; main.py, repo_traverser.py and help.py citations re-pointed.
2026-10-21 (review): the offline-suite row reads 380 passed, 24 skipped (the S6/S7 working tree after the review fixes).

2026-10-21 (details): `psd_details.json` joins the pickle discipline (jargon bullet, the /push bullet, the reminder.pkl paragraph; `psd_details` named among the uncompiled modules in step 5). The never-commit list is unchanged: the file is a derived, committed artifact like the pickles, its `.tmp` gitignored. repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-21 (card check): `card_check` named among the uncompiled modules in step 5, with the four TTSCardMaker Actions whose sparse lists pin bot file paths; the offline-suite row reads 417 passed, 24 skipped; the sparse-list test clause names the three Actions that have one (tts-save.yml has none).

2026-10-22 (data build): the /update_stats traversal moved to the uncompiled commands/card_data.py (checklist step 1);
`card_data`, `card_history`, `card_db` and `changelog` named among the uncompiled modules in step 5, with
`card_data.SPARSE_FILES` (card-sync.yml, planned) beside the Actions' sparse lists.

2026-10-22 (card-sync.yml landed): step 5 no longer calls card-sync.yml planned (on TTSCardMaker main, dispatch only) and counts its sparse-list test, test_card_data.py, among the five.

2026-10-23 (docs drift): ~818 entries; the class (a) gate counts 1346 tests and names the two deploy rules (never
05:00-05:40; push and deploy in one sitting) and the fork-tag step; the pickle gate's one expected exception (the
one-time history recovery, undone by reverting its PICKLE); the /pull rescue in the PICKLE definition and the /pull
bullet; the never-commit table re-pointed with font_names.json, fonts_cache/ and card_data/; step 4 names
`card_sync_commands`; step 5 says bounds checks and wraparound are on and lists card_sync, discord_archive,
discord_match and txt2_repair; the facade-import bullet narrowed; the push guards landed (off until CARD_GUARDS); every
main.py, update_bot.py, help.py, psd_parser.py and card_models.py citation re-pointed at 2ada357.

2026-10-25 (retire): the Discord writers and /bake_cards, /update_tts_save retired (branch archive/discord-edits); the admin-block example is /sync_emojis.

2026-10-25 (step 10, work/pickles): the pickles, psd_details.json, /push, the /pull rescue and the `CARD_SYNC` switch removed: the jargon, class (b) (the card data, written by Card sync only), the self-update section, the data gate (the data commit's review, diff_stats on data commits), non-negotiables 5 and 6, the looks-safe list and the re-verify rows rewritten; 10 Cython modules.

2026-10-25 (grid): `card_grid` named among the uncompiled modules in step 5.

2026-10-25 (wrap-up): the class (a) row's `PARSER_VERSION` citation re-pointed (:24, version 4).

2026-11-09 (forum votes): `forum_votes.json` and its temp file in the never-commit table (.gitignore 95-96).

2026-11-10 (sparse list): step 5 counts 25 entries and adds the lazy-import rule (psd_details, AC 7735f28d); a provenance row for it.

2026-11-11 (docs check): no README claim dropped (one since 2026-10-20); nothing reads the pickles (`card_db.ALLOWED` gone); `PARSER_VERSION` 7 (:25); /update stops five loops; the data gate's fetch has no --depth (the Mac's clone has full history since 2026-11-10).

2026-11-11 (nocython): class (a) ships without a build or a fork step (requirements-bot.txt; fork releases re-pin
requirements-cards.txt only); step 5 is the import closures (tests/test_bot_env.py, psd_remote, sparse lists TC first);
rule 1 no longer about compiled modules; the type-hint bullet (Cython's enforcement) deleted; .gitignore lines re-pointed.

2026-11-12 (dead code): the never-commit table's Cython build-artifact row dropped with its .gitignore block (nothing compiles; deploy.sh's cleanup ignores .gitignore); .gitignore lines re-pointed.

2026-11-21 (wrap-1121): class (a)'s suite count (1289 at AC ea0db694 + TC 0cb95c33), the 769-PSD parse gate,
PARSER_VERSION at :27, the deploy rule (bot closure only) and the cross-repo order; class (d) names our card-push rules;
non-negotiables 7 (never overwrite newer Photoshop work) and 8 (the Card-sweep trailer); the by-eye bar; `git stash`. Checked at AC ea0db694, TC 0cb95c33.

2026-11-23 (wrap-1122): class (a)'s suite count and time (1350 at AC 541feb9c + TC 25077c28; the session's suite logs
3:08 to 18:05 under the utility clamp) and the provenance row's. Checked at AC 541feb9c, TC 25077c28.

2026-12-10 (owner): non-negotiable 9, the Fable push review on API credits (role files in `.claude/credits-roles/`).
