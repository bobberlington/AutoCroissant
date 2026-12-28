# autocroissant-change-control: provenance

Part of `autocroissant-change-control`; index and scope: `../SKILL.md`.

## Provenance and maintenance

All file:line references verified 2026-07-11 at commit 284d13c; the ones changed in this skill
re-verified 2026-10-20 (HEAD 9fb3093). Line numbers drift;
re-verify with the commands below (run from `/Users/michaelsrouji/Desktop/AutoCroissant`)
before relying on any of them. If a check disagrees with this skill, trust the check
and update this skill.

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
