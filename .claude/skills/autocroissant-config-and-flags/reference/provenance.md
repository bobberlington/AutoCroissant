# autocroissant-config-and-flags: provenance

Part of `autocroissant-config-and-flags`; index and scope: `../SKILL.md`.

## Provenance and maintenance

Everything above was verified 2026-07-11 by the commands below; the rows touched on 2026-10-19
and 2026-10-20 were re-run those days. Flags drift: regenerate each
table with its command before quoting it in the future.

| Fact / table | Re-verification command (cwd = repo root) |
|---|---|
| Master getattr map (all config.py consumers + defaults) | `grep -rn "getattr(config" --include="*.py" .` |
| TOKEN is the only hard import; run site | `grep -rn "from config import" --include="*.py" .` and `grep -n "client.run" main.py` |
| config.py field names (NAMES ONLY — never print values) | `python3 -c "import config; print(sorted(k for k in dir(config) if not k.startswith('_')))"` |
| config.py mode 0700 + gitignored | `ls -l config.py` and `git check-ignore -v config.py` |
| lacks_admin gate list + the ungated /restart_bot | `grep -n "lacks_admin" main.py` then read each hit's enclosing `@tree.command`; `grep -n -A2 'name="restart_bot"' main.py` |
| lacks_admin polarity | `grep -n -A2 "def lacks_admin" commands/utils.py` |
| card-module constants (psd_analyzer split 2026-10-20; moved 2026-10-22) | `grep -n "^UPDATE_RATE\|^EXCLUDE_FOLDERS\|_WORKERS =" commands/card_data.py`; build constants: `grep -n "^BUDGET\|^RATE_FLOOR\|^MIN_CARDS\|^ARCHIVE_\|^REPARSE_MAX\|^QUALITY_\|^DETAILS_SHARE" commands/card_data.py`; `grep -n "TYPE_REGION_RATIO\|^ICON_\|^EFFECT_\|STAR_CORE" commands/psd_parser.py`; `grep -n "EXPORTED_\|COLUMN_ORDER" commands/psd_analyzer.py`; repo paths: `grep -n "CARD_\|_BASE\|_DIR\|_PATH" global_config.py` |
| PARSER_VERSION | `grep -n "^PARSER_VERSION" commands/psd_parser.py` |
| UPDATE_RATE cadence usage | `grep -n "% UPDATE_RATE" commands/card_data.py` |
| query_card defaults | `grep -n "DEFAULT_MATCH_RATIO\|repository: str" commands/query_card.py` |
| BREAK_LEN | `grep -n "BREAK_LEN = " commands/utils.py` |
| music constants + browser_cookies + ydl_opts | `grep -n "MUSIC_BASE_DIR\|SKIP_FILES\|browser_cookies\|cookiesfrombrowser\|keepvideo\|postprocessors\|preferredquality" commands/music_player.py` |
| No AI code on main | `ls commands/diffusion.py` fails; `grep -n "set_model\|set_lora\|set_scheduler\|set_device" main.py` is empty |
| Branch only: diffusion folders/schedulers | `git grep -n "MODELS_FOLDER\|LORAS_FOLDER\|POSSIBLE_SCHEDULERS" archive/ai-generation -- commands/diffusion.py` |
| Branch only: vram modes, model='' disables init, HF_TOKEN Flux-only, setters → lazy re-init | `git grep -n "device_map\|float32\|if not MODEL\|HF_TOKEN\|_clear_pipelines\|if not txt2img_pipe" archive/ai-generation -- commands/diffusion.py` |
| GIT_TOKEN consumers/rate-limit prints | `grep -rn "GIT_TOKEN" commands/ main.py` (defined once in github_api.py) |
| tts_save constants | `grep -n "^[A-Z_]* = " commands/tts_save.py` |
| git_commit constants and its caller | `grep -n "^[A-Z_]* = \|^cant_write" commands/git_commit.py`; `grep -n "commit_files(" commands/card_guards.py` |
| font_check constants (no alias table since 2026-10-23) | `grep -n "^[A-Z_]* = " commands/font_check.py`; `grep -rn "FONT_ALIASES" --include="*.py" .` (no output) |
| card_check constants and its sparse list | `grep -n "^[A-Z_]* = " commands/card_check.py`; `grep -n -A1 "^SPARSE_FILES" commands/card_check.py` |
| card_preview constants and its sparse list (2026-10-23) | `grep -n "^[A-Z_]* = \|^[A-Z_]*, [A-Z_]* = " commands/card_preview.py commands/card_preview_branch.py`; `grep -n "secrets\.\|vars\." <TTSCardMaker>/.github/workflows/card-preview.yml` (only `secrets.GITHUB_TOKEN`) |
| No card_runner, repo_traverser or CARD_SYNC (2026-10-25) | `ls commands/card_runner.py commands/repo_traverser.py` (absent); `grep -rn "CARD_SYNC" global_config.py main.py commands/ \| grep -v changelog` (nothing) |
| global_config env overrides (two: LOCAL_DIR_LOC, HISTORY_CLONE) | `grep -n "environ.get" global_config.py`; `grep -rn "AUTOCROISSANT_" --include="*.py" commands/ global_config.py` (global_config.py only) |
| Module environment reads | `grep -rn "environ.get" --include="*.py" commands/` (FONT_DIRS_ENV, WORK_ENV = RUNNER_TEMP, GITHUB_TOKEN, DISCORD_ARCHIVE, DISCORD_MATCH_REPO, SSH_AUTH_SOCK) |
| ACTIONS_TOKEN and the card_sync knobs | `sed -n '38,56p' commands/card_sync.py` |
| Push-guard, parity and bake knobs | `grep -n "^MODES\|^LINE\|^CHANGES_COMMENT\|^ANCHOR_WINDOW\|^POOL_\|^EARLIER_\|^OLD_FONT" commands/card_guards.py`; `grep -n "^AUTO_FIX\|^OLD_GLYPH_BAD\|^EARLIER_\|^DRAWN_ODD\|^LAID_OFF\|^FONT_\|^RAZOR\|^EDGE_NEAR" commands/card_standards.py`; `grep -n "^WORKERS\|^EARLIER_KINDS" commands/card_sweep.py`; `grep -n "^TOL\|^BESIDE_CUT" commands/png_export.py`; `grep -n "^PARITY_\|^DIRTY_VERIFY" commands/psd_edit.py`; `grep -n "^MAX_BAKES\|^BUDGET" commands/card_bake.py` |
| Setters never write config.py | `sed -n '954,997p' commands/query_card.py`; confirm zero `open(`/`write` there |
| update_stats defaults (force_update False both places; use_local_repo / use_local_timestamp removed 2026-10-20) | `grep -n "force_update: \|use_local" main.py commands/card_sync.py commands/card_data.py` (no use_local hits; every force_update default is False) |
| Icon-font constants | `grep -n "^ICON_" commands/psd_parser.py global_config.py` |
| type_emojis constants | `sed -n '14,26p' commands/type_emojis.py` |
| Reminder constants | `sed -n '28,81p' commands/analytics.py` |
| Bot identity (names only) | `grep -n "^#" config.py` shows which identity's TOKEN line is active (comments only — never print values) |
| global_config constants | `cat global_config.py` (45 lines) |
| The jetson's pins | `cat requirements-bot.txt`; `python -m pytest -q tests/test_bot_env.py` |
| Gitignore coverage (config.py, reminder.json, music/, *.csv, *.txt) | `grep -n "config.py\|reminder\|music/\|csv\|txt" .gitignore` |

When any command's output disagrees with this file, the repo wins: update the table, re-date the
"as of" stamps, and note the change here.

2026-10-21: query_card.py and main.py line numbers re-pointed after the atomic-save and 0.1 s tick changes (no flag or default changed; review: client.run, MAX_CONTENT, /set_ratio).

2026-10-21 (later): `FONT_ALIASES` moved from commands/psd_edit.py:47 to global_config.py:26 (32 lines now) and commands/font_check.py's
constants catalogued; no flag or default changed. Review the same day: main.py citations re-pointed after the /fonts block (:278-285, lazy
font_check import; `fonttools` added to requirements.txt).

2026-10-23: `FONT_ALIASES` deleted (owner: "change the fonts to the exact ones and delete the aliases"): `Papyrus-Regular` is
MDW/Fonts/Papyrus.ttf's own PostScript name and Kung Fu Panda Regular.ttf was renamed `Kung-Fu-Panda` (TTSCardMaker work/kfp-name
be8c96ff); font_check matches PostScript names exactly, the fork's FontMap gets no aliases.

2026-10-21 (audit fixes): the commit path of tts_save.py and card_bake.py folded into commands/git_commit.py (its table above; `GIT_TOKEN`
row and the tts_save table re-pointed); font_check gained `COMMITS_PAGE`, `POOL_MIN`, `POOL_CHUNK` and takes the Action token through
`github_api.token_from_env()`. No flag or default changed.

2026-10-21 (review): git_commit gained `limited` (a rate limit keeps one tts_save run on SSH, as the old `via_git` did); its table row and grep.

2026-10-21 (titles): `PARSER_VERSION` row added (2); `EXCESSIVE_STAT_EXCLUSIONS` row removed (deleted; `allow_high_stats` in Card Edits.json replaces it); psd_parser.py and repo_traverser.py citations re-pointed.

2026-10-21 (review): psd_analyzer.py citations re-pointed (+2 for the PARSER_VERSION/title_text imports; `EXPORTED_*`, `COLUMN_ORDER`), repo_traverser.py `UPDATE_RATE` check :391, psd_parser.py `ABILITY_EXCLUSIONS` :950-969 after the WX-78 title fix. Gate re-run: `EXPORTED_STATS_NAME` uses are :398, :405.

2026-10-21 (S7): commands/card_runner.py catalogued (bake_lock, _last_edits_sha, REPORT_FILE, the dry-run hold line, /bake_cards defaults); the lacks_admin table re-derived (13 gates); main.py, repo_traverser.py and help.py citations re-pointed. No flag added: the hold is a literal in the code.

2026-10-21 (hook removed): `_last_edits_sha` and the dry-run hold line are gone from card_runner.py (the user: the Action is the one live runner; /bake_cards is the manual fallback and nothing in the bot queues a bake); the card_runner table and its re-verification row updated. No cited line moved.

2026-10-21 (details): `DETAILS_JSON` row; commands/psd_details.py's constants catalogued; no flag or default changed. repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-21 (card check): commands/card_check.py's constants catalogued (`SPARSE_FILES`, `LINE`, `CLOSING`, `UNREADABLE`; the rest imported from font_check); no flag or default changed. Same day: `CLOSING` reworded (the validator's notes never reach the website's Parser notes).

2026-10-22 (data build): the traverser's constants (`UPDATE_RATE`, `DOWNLOAD_WORKERS`, `LOOKUP_WORKERS`, `COMMITS_PAGE`,
`EXCLUDE_FOLDERS`) and body moved to the uncompiled commands/card_data.py; citations and the re-verification greps
re-pointed there (repo_traverser.py keeps `update_stats`, :59, and the ETag/file caches). The build's own constants
catalogued (`BUDGET` 400, `RATE_FLOOR`, the gate thresholds, `SPARSE_FILES`, the exit codes, changelog `MESSAGES_MAX`).
2026-10-22 (admin gates): the ADMINS gate table re-derived (20 call sites): /purge, /update_metadata, /mass_replace, /alias, /set_repo, /delete_song and /delete_all_music are admin only (owner decision).

2026-10-23 (docs drift): the 8th config field `ACTIONS_TOKEN` (card_sync.py:34) and the trigger words ACTIONS_TOKEN,
CARD_SYNC, CARD_GUARDS; config is imported by utils and music_player, optionally by github_api and card_sync;
global_config is 45 lines with three env overrides (BOT_CLONE) plus the modules' own env reads; rows for BOT_CLONE,
FONTS_CACHE, FONT_DIRS_ENV, CREATED_PATHS, CARD_SYNC, DATA_BRANCH, CARD_DATA_DIR; the HISTORY_CLONE row (log --raw, no
lazy fetch, one .mailmap blob, full clone); ICON_VARIANTS has six values on main; setup.py: 11 modules, bounds checks and
wraparound on; card_runner's TEMP_PSD/TEMP_AGE and the fonts fallback (fonts_cache); new tables for card_sync, the push
guards, psd_edit parity and card_bake, and the TTSCardMaker repo settings; 21 lacks_admin sites (the conditional
/update_stats gate); every main.py, query_card.py, card_data.py, psd_parser.py and psd_analyzer.py citation re-pointed.

2026-10-23 (unbatch): query_card.py citations re-pointed (card_repo, set_match_ratio, set_repository) after /query_ability went back to one message per card.

2026-10-24 (py314, branch work/py314): the fork pin section (six workflows on 3.14, one cache entry, the pyoxipng
marker), the `card-guards-quiet` environment among the repo settings, `png_export.UNCHECKED`. The guards take no fonts
(R7 dropped; no `--fonts`).
2026-10-25 (refresh on use, work/refresh): card_sync's REFRESH_SECONDS and READERS; card_sync.py citations re-pointed (ACTIONS_TOKEN at :38).

2026-10-25 (retire): five Discord edit commands retired (branch archive/discord-edits); the lacks_admin table re-derived (16 gates); card_runner's REPORT_FILE and /bake_cards defaults gone; analytics gained `RETIRED_COMMANDS`; git_commit's `limited`/`ssh_on_limit` (the bot's TTS save only) removed.

2026-10-25 (step 10, work/pickles): `ALIAS_PKL`, `STATS_PKL`, `OLD_STATS_PKL`, `DETAILS_JSON`, `CARD_SYNC`, card_data's `LOOKUP_WORKERS`/`COMMITS_PAGE`, font_check's `CACHE_JSON`/`BATCH` and the card_runner and repo_traverser tables removed; `BOT_CLONE` now serves the build's seed only; /push's gate row gone (15 gates); psd_details' CLI needs `--clone` and `--out`.

2026-10-25 (clean, work/clean): BOT_CLONE, REMIND_PKL, FONTS_CACHE and card_check.SPARSE_FILES removed; the *_PATHS tuples collapsed to the single paths; the card and font checks run in card-guards.yml's check job.

2026-10-25 (grid): commands/card_grid.py's constants.
2026-10-25 (cardlist, work/cardlist): `CARD_TREE_JSON`.
2026-10-25 (wrap-up): `PARSER_VERSION` is 4 (3: a PSD's pictures, d6d2f5e; 4: the census fixes, 1b17aba); card_data.py citations re-pointed.
2026-10-25 (wrap-up review): `ADD_ABILITY_LIVE` and env `PSD_DIRTY_VERIFY` in the psd_edit table.
2026-10-26 (stars lane): `STAR_CORE_ALPHA` 129/255.
2026-11-05 (ring badges): the badge widths and old-font constants (card_guards `EARLIER_FONTS`, `OLD_FONT`; card_standards `OLD_GLYPH_BAD`, `EARLIER_FIT`, `EARLIER_GAIN`, `DRAWN_ODD`, `LAID_OFF`, `RAZOR`, `EDGE_NEAR`) and card_sweep's `WORKERS`, `EARLIER_KINDS` in the push guards table (card_sweep.py in its heading), at AutoCroissant 3641756; `POOL_MIN`'s runner threshold of 2 (efc7808); the fork pin is `cards-20261104` (1258fcbd).
2026-11-09 (forum votes): `FORUM_JSON` and the four `FORUM_*` defaults in global_config's table; commands/forum_votes.py's constants; `/forum_votes` in the ADMINS table and the one setter that persists.
2026-11-10 (fork release): the fork's version list runs to `cards-20261110`.
2026-11-11 (fork release): the fork's version list runs to `cards-20261111`.
2026-11-11 (fork release): the fork's version list runs to `cards-20261112`.
2026-11-12 (fork release): the fork's version list runs to `cards-20261112b`.
2026-11-12 (fork release): the fork's version list runs to `cards-20261112c`; re-pin step 3 without `test_card_bake.py -k "fork or 314"` (it selected nothing); step 2 on TTSCardMaker's `--uploaded-prior-to`.
2026-11-12 (fork release): the fork's version list runs to `cards-20261112d`.
2026-11-13 (fork release): the fork's version list runs to `cards-20261113`.
2026-11-13 (fork release): the fork's version list runs to `cards-20261113b`.
2026-11-14 (fork release): the fork's version list runs to `cards-20261114`.
2026-11-21 (fork release): the fork's version list runs to `cards-20261121`.
2026-11-21 (fork release): the fork's version list runs to `cards-20261121b`.
2026-11-22 (fork release): the fork's version list runs to `cards-20261122`.
2026-11-23 (fork release): the fork's version list runs to `cards-20261123`.

2026-12-02 (fork release): the fork's version list runs to `cards-20261202`.

2026-11-11 (docs check): `ADD_ABILITY_LIVE` True; `PARSER_VERSION` 7 and its card_data.py citations; setup.py table without `EXCLUDE_FILES` (10 compiled modules).

2026-11-11 (nocython): the setup.py section became requirements-bot.txt's; card_sync's `ERRORS_SHOWN` (the /fonts
reply reads the manifest's fonts report); the re-pin's step 4 is the Mac's alone; section headers lose "not compiled".

2026-11-11 (ratings off the site): `RATINGS_PATH`: only TTS sessions add ratings, the website shows none.

2026-11-12 (asks-1112, owner G4): `/set_ratio` and `/set_repo` deleted (no runtime setters on main; 15 lacks_admin call sites), query_card's `DEFAULT_REPOSITORY` folded into `CARD_REPO`, analytics' `ON_LOAD_ERROR` deleted, card_sync's `READERS` 7 names (/frankenstein and /view_old_metadata deleted).

2026-11-12 (asks-1112, owner G5/G6): `RATINGS_PATH`: the TTS-session import `tts_ratings` deleted (the file is data only; a card rename moves its entries); `ability_art` gone from card_edits.

2026-11-13 (grid thumbs): card_grid's `THUMB_W` and `AVIF`; grid pictures from the website's thumbs first.

2026-11-21 (wrap-1121): psd_details `VERSION` 13 (12 and 13 landed 2026-11-21, re-read to data e111f436); PARSER_VERSION
at psd_parser.py:27 and card_data.py:203/:1361, 769 PSDs; card_preview_lane's block; the workflow schedules row.
Checked at AC ea0db694, TC 0cb95c33.

2026-11-22 (actbake-1122): re-pin step 5, one Card checks dispatch after the AutoCroissant push builds the runners' venv;
psd_details `VERSION` 15 (14 `faces`, 15 `rim`/`rims`); card-guards.yml's venv jobs are check and checks.

2026-11-23 (wrap-1122): card_plates' `icons@<n>` and `COVER_MIN`/`COVER_RIM`; psd_details `GRADIENT_SPREAD`;
psd_edit's `fit_title`, `REVEAL_*`, `OK_FONTS`, `MGP_FONT` and `LINE_INK` rows; the query_card.py heading's line.
Checked at AC fdc718af, TC 2838c3e8.
