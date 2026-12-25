# autocroissant-failure-archaeology: entries-10.01-10.19

Part of `autocroissant-failure-archaeology`; index and scope: `../SKILL.md`.

## Entry 10 — The 2026-10-19/20 fix batch

These fixes landed together on 2026-10-19 alongside the stoogedings icon-font parsing (impossibility-cards-reference
§4.1), `commands/type_emojis.py` and the reminder rewrite. "Working tree" below means uncommitted when written; 10.1-10.13 were
committed in 53db8ee, 10.15 in bacab06 and 9fb3093, 10.16 in 05c643e, 10.17-10.19 in e13d754, bad0496, ce94585 and
c4caaf9, 10.26 in df01761; 10.20-10.25, 10.27 and 10.28 are the 2026-10-20 optimization pass; 10.29-10.30 the
2026-10-21 owner decisions. Line numbers are
2026-10-19 readings unless an entry says otherwise.

### 10.1 Scheduled `/update_stats` inherited the dangerous default (was B2)

- **Symptom (latent)**: a reminder with `command:/update_stats` and no options ran local mode unattended, which
  while Entry 1 was live meant corrupting stats.pkl on a schedule.
- **Root cause**: reminders call the slash callback from `slash_registry`, so they get the slash defaults
  (`use_local_repo=True` at the time, main.py:365; the default became False on 2026-10-20, which makes
  this pin redundant but harmless).
- **Fix**: `SCHEDULED_DEFAULTS = {"update_stats": {"use_local_repo": False}}` (commands/analytics.py:38). It is
  applied when a reminder is created (the reply says "Added `use_local_repo:False`"; an explicit value is kept), when
  a pre-v2 reminder is migrated (forced, because old values were never checked), and at fire time (forced for
  legacy reminders with no creator).
- **Verified**: code read 2026-10-19. Still worth keeping after Entry 1's fix, because local mode with local
  timestamps re-archives everything (docs/BUGS_AND_IMPROVEMENTS.md B6).
- **Superseded 2026-10-20** (Entry 10.12): with local mode archived the option no longer exists, so
  `SCHEDULED_DEFAULTS` was removed. `RETIRED_OPTIONS` stripped (removed 2026-10-25) `use_local_repo`/`use_local_timestamp` from
  stored reminders instead.

### 10.2 Remote-mode temp PSD downloads leaked (was C7)

- **Symptom**: every remote `/update_stats` left one `urlretrieve` temp file per parsed PSD in the OS temp dir.
- **Fix**: `try: card = self.parser.parse(local_file, path)` / `finally: remove(local_file)` (psd_analyzer.py:1178-1181 on 2026-10-19; 1664-1668 on 2026-10-20, now around a blob download; repo_traverser.py:364-368 after the split; card_data.py:481-488 from 2026-10-22; since then `_download` writes a temp file and `finally: self._release(source)` drops it, card_data.py:495-508 on 2026-10-25).
- **Verified**: code read 2026-10-19. The next live remote sweep is the first real exercise.

### 10.3 `.DS_Store` became a 36th card type on macOS (was C8)

- **Symptom**: local type population (`_populate_types_from_local`) listed `.ds_store` as a type. Harmless, since
  no layer is named that, but it polluted `all_types`.
- **Fix**: `if not file.startswith('.')` (psd_analyzer.py:1079 on 2026-10-19; 1502 on 2026-10-20 and repo_traverser.py:212 after the split, card_data.py:301 from 2026-10-22, :208 on 2026-10-25, in `_populate_types_from_local`; removed 2026-11-12: make_goldens and the diagnostics read `card_check.clone_vocabulary`).
- **Verified**: the 2026-10-19 sandboxed local sweep (Entry 1) ran through this code with 0 type differences.

### 10.4 `update_stats()` Python default force-reparsed everything (was C9)

- **Symptom (trap)**: the Python default was `force_update=True` and only the slash wrapper passed False, so a bare
  programmatic call re-parsed all 813 cards.
- **Fix**: the Python default is now `force_update: bool = False` (psd_analyzer.py:1401 on 2026-10-19; repo_traverser.py:486 after the 2026-10-20 split, :59 from 2026-10-22; `traverse_remote`, card_data.py:152 on 2026-10-25, repo_traverser.py deleted that day), matching main.py:404.
  Code that wants a forced re-parse must now say `force_update=True` (the validation recipes already do).

### 10.5 management.py stopped compiling under Cython 3.3

- **Symptom**: `python3 setup.py build_ext --inplace` failed with
  `commands/management.py:210:12: 'target_message' redeclared`. `cythonize()` raises `CompileError` before
  `setup()` runs, and `clean_artifacts()` has already deleted old artifacts, so a host that tried to compile got NO
  compiled modules and ran plain Python without anyone noticing.
- **Root cause**: in `add_reactions`, the `else` branch re-declared the variable with an annotation
  (`target_message: Message | None = None`) after the `if` branch had assigned it. Plain Python accepts that;
  Cython 3.3 does not.
- **Fix**: declare `target_message: Message | None = None` once before the `try`.
- **Verified 2026-10-19**: all 8 INCLUDE_FILES modules compile with Cython 3.3.0 and setup.py's directives in a
  scratch build. Re-checked while writing this entry: HEAD's management.py raises `CompileError`, the working-tree
  one compiles to C. Consequence: hosts that silently ran uncompiled will compile from now on, so the stale-.so
  trap (autocroissant-build-and-env §5) now applies to them.

### 10.6 Reminder catch-up replayed every missed run

- **Symptom**: after a stall while running, the old `check_reminder` advanced a repeating reminder by one
  `frequency` per pass (`when += frequency`), so it fired once a second until it caught up. The startup path
  (Entry 8.6) used a `while when <= now` loop.
- **Fix**: `_next_run(when, frequency, now)` jumps to the first slot after now in one step (analytics.py:203; `next_run`, :235 on 2026-10-25),
  used at startup and in the scheduler.

### 10.7 The old reminder command parser turned True into False

- **Symptom**: a stored command like `/update_stats True True False` ran with every boolean False.
- **Root cause**: the old scheduler used `utils.parse_named_args` → `convert_value`, which checks
  `value.lower() in {"true", "false"}` and then returns `value == "true"`. Only lowercase `true` became True.
- **Fix**: analytics.py now has its own parser (`_tokenize`, `_bind`, `_convert`). Options are written as
  `name:value` and checked against the real slash signature. Pre-v2 reminders are read with the old boolean meaning
  (`legacy=True`), so they keep doing what they actually did, and are rewritten to canonical form once
  `slash_registry` is filled.
- **Deleted 2026-10-20 (was C10)**: `convert_value` and `parse_named_args` had no callers after the rewrite and were
  deleted from main. They were put on an archive branch first, but the owner had that branch deleted the same day
  (dead code is deleted, not archived). The code is still in a7a4bb3: `git show a7a4bb3:commands/utils.py`. See 10.13.

### 10.8 Reminders ran with the bot's own permissions

- **Symptom**: any scheduled command passed admin checks.
- **Root cause**: the fake interaction's user is the bot (`FakeUser` id 1011264680683110433 in
  `utils.make_fake_interaction`), and that id is in `ADMINS` in the dev Mac's config. `/set_reminder` was already
  admin-only, but a reminder kept admin power after its creator lost it. `/remove_reminder` had no gate at all.
  Also, a stored command that failed to parse hit `continue` before the reschedule step, so it re-fired its error
  message every second.
- **Fix**: reminders store `creator_id`/`creator_name` and fire as a `_ReminderUser` stand-in, so the slash
  callback's own `lacks_admin` runs again at fire time. Legacy reminders with no creator ran as the bot
  (`LEGACY_RUNS_AS_BOT`) until 2026-10-26, when it and the old-entry migration were deleted: one with no creator now
  runs as an unknown non-admin user, labelled "unknown". `/remove_reminder` is limited
  to admins or the creator. Each reminder is isolated (a crash disables only that one), and a bad command reports
  once per due slot.
- Operating detail: autocroissant-run-and-operate §9. Flow and invariant: autocroissant-architecture-contract.

### 10.9 .gitignore gaps (was C11, plus a Cython-era quirk)

- **Symptom (latent)**: the reminder rewrite's atomic save writes `reminder.pkl.tmp` in the repo root,
  which nothing ignored, so a crash-leftover could be committed by `git add -A`. Separately, since
  f7c915c the lines `*.so      # Linux/Mac`, `*.pyd     # Windows`, `*.dll     # Windows (rare)` matched
  nothing, because .gitignore has no trailing comments; `*.so` was covered by another line, `*.pyd` and
  `*.dll` by none.
- **Fix** (working tree, 2026-10-19): `reminder.pkl.tmp` added (line 41), the three patterns split from
  their comments, and `.claude/settings.local.json` ignored (personal settings; the skills stay committed).
- **Verified**: `git check-ignore -v reminder.pkl.tmp a.pyd a.dll` matches all three.

### 10.10 Local mode was the default, and local timestamps re-archive everything (B6, mitigated 2026-10-20, then retired by 10.12)

- **Symptom (latent, found 2026-10-19)**: with the path bug fixed, a default `/update_stats` (local mode,
  `use_local_timestamp:True`) would still have treated all 813 cards as updated: every local PSD's mtime
  was newer than its stored timestamp (a GitHub commit date), because the TTSCardMaker clone is shallow
  and freshly checked out. Each such card is re-parsed, its current version appended to old_stats.pkl
  (the Entry 3 balloon pattern) and its timestamp replaced by an mtime.
- **Root cause**: `_should_update_card` compares the stored timestamp with whatever timestamp the
  traversal supplies; local mtimes and commit dates are not comparable. (`_should_update_card` survives only on
  `archive/local-update-stats`; main compares blob shas, Entry 10.15.)
- **Mitigation (2026-10-20)**: the DEFAULT changed. `use_local_repo` now defaults to False in the slash
  command (main.py:365, describe string "Parse the local clone instead of GitHub (default False). Pair
  with use_local_timestamp:False.") and in `update_stats()` (psd_analyzer.py:1399); help.py says the same.
  Local mode is opt-in; the safe recipe is `git pull` the clone, then
  `use_local_repo:True use_local_timestamp:False`.
- **Verified**: the coordinator re-measured 813/813 newer mtimes and the 1-commit clone; defaults read
  from code 2026-10-20.
- **Superseded the same day** by Entry 10.12: the options were removed rather than defaulted.

### 10.11 Parser accepted token spellings the font draws as letters (was C13(a), fixed 2026-10-20)

- **Symptom (latent)**: `IconVocabulary.normalize` dropped whitespace, `_`, `-`, dots and apostrophes, so
  e.g. `[fragile.equip]`, `[fragile  equip]` or `[ fire]` set in stoogedings parsed as known icons with no
  problem recorded, while the font (which only accepts words joined by one space, `_`, `-` or nothing)
  drew them as letters on the card. Variants were stripped too, so `[fire: no]` was accepted.
- **Fix**: `IconVocabulary.spellings(text)` registers exactly the font's forms (words split on `[ _-]`,
  rejoined with " ", "_", "-" or ""), and `lookup` is an exact lowercase match; variants are matched
  without stripping spaces. Those examples are now `UNKNOWN ICON TOKEN`. `[N.M.E]` still works through
  the manifest alias `n.m.e`.
- **Verified 2026-10-20** (coordinator): the Photoshop test card parses as before, plus lookup checks.
- **Part (b), fixed the same day**: the manifest never deletes entries, so tokens for a renamed or deleted icon
  still parsed cleanly while the rebuilt font drew letters. `IconVocabulary.build` now skips manifest entries
  whose name is not in the current Types/ or Types/Stars/ listing (codepoint included). Verified with a fake
  removed entry (token and alias rejected, codepoint dropped) and the Photoshop test card (unchanged).

### 10.12 Local mode archived (2026-10-20)

- **Why**: local mode (`/update_stats use_local_repo:True`) was the source of Entry 1 (wrong paths, live
  2025-12-02 → 2026-10-19) and of B6 (Entry 10.10: with its default `use_local_timestamp:True` every card
  counts as updated). Production only ever ran remote mode, so the second traversal was a second set of bugs to
  maintain. The owner asked on 2026-10-20 to deprecate it and take it off the command.
- **What changed** (working tree): `/update_stats` and `update_stats()` lost `use_local_repo` and
  `use_local_timestamp` (main.py:361-365, psd_analyzer.py:1287); `traverse_local` and `_process_local_files`
  moved, as plain functions taking a `RepositoryTraverser`, to `archive/local_update_stats.py` with
  `update_stats_local()` for sandbox sweeps (never imported by the bot, not in INCLUDE_FILES). The same day,
  at the owner's request, that file left main for its own local branch, `archive/local-update-stats`
  (commit e2835a7 on a7a4bb3); main has no `archive/` folder. The offline
  helpers `_populate_types_from_local` and `_icons_from_local` stayed in psd_analyzer.py (repo_traverser.py since the split, card_data.py since 2026-10-22) for parse_one.py and
  gap_trace.py (both gone by 2026-11-12: they read `card_check.clone_vocabulary`). In analytics.py, `SCHEDULED_DEFAULTS` (Entry 10.1) became `RETIRED_OPTIONS` (analytics.py:44; removed 2026-10-25, 8a1e629):
  stored reminders drop the two options at load (`REMINDER_VERSION` 2 → 3) and at fire time, pre-v2
  positional values are mapped by the old option order first, and a new reminder naming one gets a
  "Dropped ..." note instead of an error.
- **Verified 2026-10-20**: all 8 INCLUDE_FILES compile with Cython 3.3.0; an offline migration test with fake
  reminders (`/update_stats use_local_repo:False` → `/update_stats`; legacy `/update_stats True False True True`
  → `output_problematic_cards:False force_update:False`, the old parser reading capitalised `True` as False;
  `/sync_emojis refresh:True` unchanged); the archived traversal parsed a one-card temp clone with a
  repo-relative path.
- **Status**: done (53db8ee). Revive local mode only after fixing its change signal (B6).

---

### 10.13 Dead helpers deleted (2026-10-20)

- **Why**: the owner first asked that deprecated code go to archive branches. Later the same day they had the two
  branches made for it deleted, along with the code. Rule now (autocroissant-architecture-contract, "Retiring a
  feature"): dead code with no callers is deleted; archive branches are only for retired features. A vulture scan of main.py, global_config.py, commands/ and the skill scripts (callers
  included), plus grep for every call site, found these with no callers:
  - `utils.convert_value` and `utils.parse_named_args`: the old scheduler's argument parser (10.7, was C10).
  - `utils.url_to_pilimage`, `utils.cv2_to_pil`, `utils.pil_to_cv2`: image conversions from the diffusion work. The
    bot uses only `url_to_cv2image`/`cv2discordfile` (/frankenstein) and `pildiscordfile` (/ai, since moved off main, 10.16).
  - `CardRepository._exact_match_pattern` (query_card.py `__post_init__`): compiled in 366c8d9 (Entry 5) and
    never read. It was broken too: the string isn't an f-string, so it matched the literal text `{pattern}`.
  - All of these are deleted. Old code: `git show a7a4bb3:commands/utils.py` and
    `git show a7a4bb3:commands/query_card.py`. The branches `archive/old-scheduler-arg-parser` (3d3b571) and
    `archive/unused-helpers` (3b2effd) were deleted on the owner's request.
- **What changed** (working tree): the functions, the attribute, and the imports only they used (`cvtColor`,
  `COLOR_BGR2RGB`, `COLOR_RGB2BGR`, `lru_cache`) were deleted. `convert_value` carried `@lru_cache(maxsize=128)`.
  Watch for that when cutting functions: the decorator must go with the function, or it silently decorates the next
  one (here it would have cached `split_long_message`).
- **Verified 2026-10-20**: all 8 INCLUDE_FILES compile with Cython 3.3.0 using setup.py's COMPILER_DIRECTIVES. The
  compiled and source modules import offline (update_bot and music_player need GitPython and yt-dlp, which the
  scratch venv lacked). grep finds no remaining references.
- **Kept on purpose** (reachable, or used by tooling): gap/type injection (fallback for cards not in the icon font),
  `RETIRED_OPTIONS` and the reminder migration (removed 2026-10-25), `_populate_types_from_local`/`_icons_from_local` (diagnostics
  scripts; both gone by 2026-11-12), `global_config.LOCAL_DIR_LOC` (diagnostics scripts), every slash command and the AI and music features (AI later moved off main, 10.16).
  `analytics.parse_time_str` (a one-line public wrapper of `_parse_when`, written in the rewrite and uncalled) was
  left in place as a candidate, and deleted in the 2026-10-20 code-health pass.

### 10.14 History rewritten to drop an attribution trailer (2026-10-20)

- **Why**: 9280fea (a PICKLE commit made on the jetson) carried a `Co-Authored-By` line; the owner asked to remove it.
- **What changed**: 9280fea, 2d5e85c, c2a9c2a were re-created as c7f2d19, 53db8ee, f2013eb (same trees, authors and
  dates; 2d5e85c's message shortened) and force-pushed with a lease. The jetson was moved to c7f2d19 (same tree).
  Anyone who pulled before: `git fetch && git reset --hard origin/main`.
- **Prevention**: the jetson now has the Mac's global commit-msg hook (`~/.git-hooks`), which strips such lines.

### 10.15 /update_stats: timestamp sweep replaced by blob shas (2026-10-20)

- **Why**: every run asked GitHub for each PSD's commits (~1,600 requests, minutes) even when nothing changed, and
  only saved when a PSD changed, so author/edit/duplicate changes were lost on quiet runs.
- **What changed**: `card.blob_sha`; tree with If-None-Match (304 ends the run); PSDs by blob sha, 4 downloads
  ahead; small files cached by sha; `cards:` option; save when anything changed. Each re-parsed card still costs one commit lookup
  (`_get_remote_timestamp`). The ETag cache is in memory, so the first run after a restart gets the full tree.
  First run adopted shas with 31 requests. Measured: nothing changed = 1 request, 0.4 s.
- **Follow-up (9fb3093, same day)**: old_stats history is appended only when the blob changed or the card moved, so
  re-parsing unchanged PSDs via `cards:` or `force_update` no longer archives them (Entry 3).

### 10.16 AI generation moved off main (2026-10-20)

- **Why**: the owner asked to take the torch/AI code out of main.
- **What changed**: branch `archive/ai-generation` (ed21cd2) is main at faebfc7 with AI intact, plus a note. On main:
  `commands/diffusion.py`, the six AI commands, `init_pipeline`, the "ai" help category, `pildiscordfile`,
  `requirements2.txt`, `models/` and its .gitignore lines are gone; setup.py builds 7 modules. S1 fixed:
  `config.browser_cookies` (old configs keep `vram_usage == "mps"`). C4 fixed. Bug B3 lives on with the branch.

### 10.17 Card image links pinned to commit shas (was C14, 2026-10-20)

- **Symptom**: `/query` and ability-search images linked `raw.githubusercontent.com/<repo>/main/<path>`, so an old
  Discord message showed whatever the PNG looks like today.
- **Root cause**: `get_card_url` built the URL from `main`, not from the commit that last changed that PNG.
- **Evidence**: e13d754, query_card.py: `-return f"https://raw.githubusercontent.com/{self.repository}/main/{quote(...)}"`
  → `+return raw_url(self.repository, path, self.blobs.get(path))`; new commands/repo_history.py walks the history
  clone (`~/Documents/TTSCardMaker-history.git`) for {path: (blob, commit)} into repo_history.json; refreshed at
  startup and on /update_stats with a changed tree; falls back to `main` when a path is unknown.
- **Status**: fixed in e13d754.

### 10.18 Emoji sync moved inside /update_stats; weekly reminder retired (was Task 1b, 2026-10-20)

- **Symptom**: the startup sync only uploaded MISSING emojis, so an edited icon kept its old emoji. A weekly
  reminder (`f590a57e`, `/sync_emojis`, Sun 3 AM) covered new icons between restarts.
- **Root cause**: no record of which icon blob each emoji was made from.
- **Evidence**: e13d754, type_emojis.py `sync_changed_emojis` (+ `_load_blobs`/`_save_blobs`, type_emojis.json):
  on a changed tree, upload or replace emojis whose blob changed (with `_no` variants) and delete the ones whose icon
  is gone; `update_stats` queues it when `traverser.tree is not None`. Then the reminder was removed with
  `/remove_reminder reminder_id:f590a57e`.
- **Status**: fixed in e13d754. `/sync_emojis refresh:True` is still the manual full re-upload (checked offline 2026-11-10).

### 10.19 TTS save kept current by the bot (was Task 2, 2026-10-20)

- **Symptom**: the Tabletop Simulator save drifted from the repo (new cards missing from decks, unpinned links,
  old names), and it was fixed by hand.
- **Root cause**: nothing tied the save to card changes.
- **Evidence**: bad0496 (`python -m commands.tts_save`), ce94585 (`/update_tts_save`; `update_after_stats` after a
  /update_stats whose tree touched images, TTS/decks.json, MDW/Card Edits.json or the save), c4caaf9 (when
  `GIT_TOKEN` can't write: commit through the history clone and push over SSH, no force).
- **Status**: shipped; operations in autocroissant-run-and-operate §TTS save. The run after /update_stats
  (`save_affected`, `update_after_stats`, `_retry`, `_watched`) was deleted later on 2026-10-20: TTSCardMaker's
  `.github/workflows/tts-save.yml` runs `python -m commands.tts_save` on PNG / `TTS/decks.json` /
  `site/Card Edits.json` pushes (`MDW/Card Edits.json` before the website files moved, 2026-10-20), daily and on dispatch
  (ttscardmaker-companion §2.6); it first symlinked its
  workspace to `~/Desktop/TTSCardMaker`, replaced by the `AUTOCROISSANT_LOCAL_DIR` / `AUTOCROISSANT_HISTORY_CLONE`
  env overrides in global_config.py. `/update_tts_save` stays as the manual run. At the cutover (2026-10-24)
  tts-save.yml was deleted: card-sync.yml's TTS save step runs the same updater.

