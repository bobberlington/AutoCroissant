# autocroissant-run-and-operate: provenance

Part of `autocroissant-run-and-operate`; index and scope: `../SKILL.md`.

## Provenance and maintenance

Written 2026-07-11 against the working tree at commit 284d13c ("PICKLE"); sections 1, 5, 7, 8, 9, 11
and the line numbers in 3, 4 and 10 re-verified 2026-10-19 against HEAD a7a4bb3 plus the uncommitted
working tree (adds commands/type_emojis.py); sections 1, 3, 5, 7, 8 again 2026-10-20 (HEAD
9fb3093), and sections 1, 3, 7, 8 and the line numbers after that day's optimization pass. Every claim was verified by
reading main.py, commands/update_bot.py, commands/analytics.py, commands/management.py,
commands/help.py, commands/psd_analyzer.py (and since the split repo_traverser.py, github_api.py; since 2026-10-22 card_data.py),
commands/query_card.py, commands/music_player.py,
commands/utils.py, global_config.py, and .gitignore. Line numbers drift —
re-find volatile facts with these before trusting them:

| Volatile fact | Re-verify with |
|---|---|
| on_ready order / loop starts / startup prints | `grep -n "queue_command(\|_start(loop)\|Bot initialization complete\|Reconnected" main.py` (133-137 queued, 125/140 starts, 126, 142) |
| No card toolchain in the jetson venv (2026-11-11) | on the jetson: `readlink ~/venvs/autocroissant` (`autocroissant-bot-3.14.10`); `~/venvs/autocroissant/bin/pip freeze \| grep -ciE "psd-tools\|scipy\|fonttools\|cython"` (0) |
| Shadow state | `gh run list -R MichaelJSr/TTSCardMaker --workflow card-sync.yml --limit 5`; `gh api repos/MichaelJSr/TTSCardMaker/branches/data` (404 until the first live run) |
| Slash-command count (46 on 2026-10-25: five Discord edit commands retired, then /push; 52 on 2026-10-21) | `grep -c "@tree.command" main.py` |
| Members intent off, so no /list_guild_members (removed 2026-10-20, C6) | `grep -n "Intents\|list_guild_members" main.py` (Intents lines only) |
| /restart_bot still ungated | `grep -n -A4 'name="restart_bot"' main.py` |
| /update stops loops first | `grep -n -B2 -A6 'name="update"' main.py` |
| startup.sh still absent from repo | `ls startup.sh; git ls-files startup.sh` |
| execv/execl fallback | `grep -n -A4 "def restart_bot" commands/update_bot.py` |
| /pull merge strategy (theirs on a conflict) | `grep -n "\-\-rebase\|--theirs\|AUTO-RESOLVE" commands/update_bot.py` |
| Push remote is ssh | `git remote -v` |
| update_stats options are output_problematic_cards, force_update, cards (local mode archived 2026-10-20) | `grep -n -A4 "def slash_update_stats" main.py`; `grep -n -A4 "^def update" commands/card_sync.py`; `grep -rn "use_local" main.py commands/` (finds nothing since 2026-10-25) |
| Local traversal archived on its own branch, not in main | `git cat-file -e archive/local-update-stats:archive/local_update_stats.py && echo archived`; `ls archive 2>/dev/null` (nothing: main has no archive folder) |
| No reminder retirement shims (removed 2026-10-25) | `grep -n "RETIRED_\|_drop_retired" commands/analytics.py` (nothing); `grep -n "^REMINDER_VERSION" commands/analytics.py` (3) |
| The legacy /update_stats path is gone (2026-10-25) | `grep -c "def update(\|legacy\|_commit_page" commands/card_data.py` (0, 0, 0); `ls commands/repo_traverser.py` (absent) |
| Reminder formats, limits, defaults | `grep -n "^TIME_FORMATS\|^WEEKDAYS\|^MAX_INTERVAL\|^CHANNEL_RETRY\|^INTERVAL_UNITS" commands/analytics.py` |
| Reminders run as creator; changes gated | `grep -n "_ReminderUser(\|def can_edit\|Only an admin or the reminder" commands/analytics.py` |
| Reminder files ignored | `git check-ignore -v reminder.json reminder.json.tmp` |
| TTS save wiring (none in the bot since 2026-10-25) | `grep -c "tts_save" main.py` (0) |
| Type emoji sync wiring | `grep -n "init_type_emojis\|sync_emojis" main.py`; `grep -n "^EMOJI_SIZE\|^MAX_NAME_LEN\|^NO_SUFFIX" commands/type_emojis.py` |
| Font check wiring (/fonts from the card data; the Action is a step of TTSCardMaker's card-guards.yml) | `grep -n "fonts_text\|name=\"fonts\"" main.py`; `grep -n "^ROLE_ID\|^FONT_NOTE" commands/standards_post.py` |
| Card check (CLI only; no main.py or help.py wiring; the Action is a step of TTSCardMaker's card-guards.yml) | `grep -c "card_check" main.py commands/help.py` (0, 0); `grep -n "^LINE\|^CLOSING" commands/card_check.py` |
| Card bake wiring (none in the bot since 2026-10-25) | `grep -c "bake_cards" main.py` (0); `ls commands/card_runner.py` (absent) |
| Data branch, card_data/ / timezone | `cat global_config.py` |
| Per-machine files | `cat .gitignore` |
| Music/export paths | `grep -n "MUSIC_BASE_DIR\|outtmpl" commands/music_player.py; grep -n "EXPORTED_" commands/psd_analyzer.py` |
| No switch any more (step 10) | `grep -rn "CARD_SYNC" global_config.py main.py commands/ \| grep -v changelog` (nothing) |
| Card/rulebook counts, newest card timestamp | `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py` (reads card_data/) |

Maintenance: update the date stamps and counts above whenever the card data moves a lot or commands
are added. If local mode is ever revived from branch `archive/local-update-stats`, it must first stop comparing
mtimes with commit dates (B6); then revisit section 7's operating rule and the removed-options note in
section 9, keeping the pointer to autocroissant-failure-archaeology for the history.

2026-10-20 (later): the optimization-pass pointers above moved from `~/Documents/ac-optimization/` to
`.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/` (scripts) and `docs/Finished/optimization-pass-2026-10-20/` (reports).

2026-10-21: the queue drains tick every 0.1 s and `process_reminders` is the 1 s reminder heartbeat (section 1); main.py line numbers re-pointed (review: on_ready start range, /update range). Review: the "Loaded N cards" print is query_card.py:472 (:1237 on 2026-11-23).

2026-10-21 (later): `/fonts` added (section 7's Font check subsection, section 8's `font_names.json` row, 51 commands). main.py grew by eight
lines at :278-285 (the /fonts block; its font_check import is lazy, so fontTools loads only when /fonts runs): every main.py citation in
this file re-pointed by grep the same day (review). The Action sends the Discord message before the commit comment (review).

2026-10-21 (audit fixes): `--all` parses in a process pool (section 7's standalone line re-measured); the TTS save commit path is
commands/git_commit.py (section 7's by-hand paragraph). main.py's /fonts block (:278-285) unchanged in size: the lazy import now binds the
module, not a shadowing name.

2026-10-21 (titles): section 7 gained the one-time re-parse paragraph (PARSER_VERSION 2 reads the printed title; ~813 downloads on the next /update_stats).

2026-10-21 (review): section 7 notes that `/query` titles its embed with the printed title (`query_card.printed_title`; 157 cards, case/spacing-only ones shown as printed per the user; printed titles join the name lookup); psd_analyzer.py `init_psd` :478; repo_traverser.py `update_stats` :472, `_send_summary` :443, the `UPDATE_RATE` check :391.

2026-10-21 (S7): `/bake_cards` and the edits-file notice (section 7's Card bake subsection, section 8's work-dir row, 52 commands: main.py grew by 17 lines at :21 and :399-414, every main.py, repo_traverser.py and help.py citation in this file re-pointed by the old-to-new line map). The automatic bake is a dry run under the PSD hold; one live runner when it lifts.

2026-10-21 (hook removed): the edits-file notice is gone, decided by the user: the Action is the one live runner, the jetson a manual fallback (/bake_cards only; nothing in the bot queues a bake). Section 7's Card bake subsection, section 8's work-dir row and the wiring row rewritten; repo_traverser.py lost its last two update_stats lines (:541-542), so no cited line in this file moved.

2026-10-21 (details): section 5 (/push adds psd_details.json; /pull keeps it; the /update message), section 7's PSD details subsection, section 8's `psd_details.json` row; repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-21 (card check): section 7's Card check subsection (commands/card_check.py, CLI only; TTSCardMaker's card-check.yml staged in /tmp/card-check until the orchestrator commits it) and its wiring row; nothing in main.py or help.py changed, so no cited line moved. Same day: the subsection no longer says the website shows the validator's notes (only the parser's own reach the site's Parser notes); the error-line sentence names MDW/Markers PSDs and failed API calls (exit 0 kept).

2026-10-22 (data build): /update_stats' traversal moved to commands/card_data.py (`card_data.update`, legacy mode);
the entry point, summary, download, temp-file and re-parse citations and the re-verification greps re-pointed; the
saving bullet names the per-PSD failure messages (an unreadable PSD, a failed commit lookup) that replaced a whole-run
abort.
2026-10-22 (one commit per run): section 7's Card bake subsection says one commit per run and that card-edits.yml bakes live every 30 minutes behind its `pending` gate; no cited line moved. Same day: the 40-card cap and the failed-run Discord message, then `--pending` and once-per-streak messages.
2026-10-22 (bake --local): section 7's Card bake subsection gains the `--local` bullet; no cited line moved.
2026-10-22 (cutover, bot side): section 12 (the `CARD_SYNC` switch, off until the cutover commit; commands/card_sync.py and
`card_db.sync`), pointers in sections 5, 7 and the Font check subsection, the `card_data/` row in section 8 and a
re-verification row. main.py grew by 13 lines (an import at the top, the switched texts at /pull, /push, /update, /website and
/update_stats, the option gate) and update_bot.py by 14: cited lines after those points drift; re-find them with the greps.
2026-10-22 (card guards): section 7's Card guards subsection (the CARD_GUARDS switch, dispatches, re-runs, the failure alert); no cited line moved.
2026-10-22 (card guards, review 4): the Card guards subsection gains the any-case switch, the refused dispatch, the dispatch's author, the streak artifact and the unread-comment re-run; the Card bake `--local` bullet no longer calls card-sync.yml planned; no cited line moved.
2026-10-22 (card guards, review 5): the Card guards subsection gains the dispatch outside CARD_GUARDS, `land`'s refusal of a non-`on` plan, the retried lookup, the alert's own lookup on a re-run, the re-run's window and the unstarted site build; no cited line moved.
2026-10-22 (card guards, review 6): report mode tells the PNG it would make, R11 told until the owner says yes (AUTO_FIX), a PNG pushed before its PSD, a re-run's unread branch and refresh, a cancel by hand; no cited line moved.
2026-10-23 (card guards, review 7): a new card's PNG pushed before its PSD is current too; no cited line moved.
2026-10-23 (docs drift): section 1's startup sample is the jetson journal of 10:36 (764 cards, `Repo history`, emojis
ready) with the sweep and reconnect lines; the init table gains `sweep_temp_psds` and the run-once rule; section 3's
production paragraph names the deploy window, the one-sitting rule, the fork reinstall and the journal check; section 5's
gate reads history; section 7 gains range reads, the History cleanup and recovery subsection, the new archive messages,
the .mailmap authors bullet, today's problem baselines and the bake's current refusals (soft parity, refused layers, line
splice; the jetson has the fork and fonts_cache); the card guards and card check headings say landed; section 8's temp-file,
fonts_cache and bake rows; section 12's status, step 1 done and the seed precondition; every main.py, update_bot.py,
card_data.py, psd_parser.py, query_card.py, psd_analyzer.py and analytics.py citation re-pointed at 2ada357.
2026-10-23 (BUG 2, work/fx-rebuild): section 7's Card bake subsection gains the Ability FX layers bullet (the bake runs Effect Layers.jsx's Update all; unstyled word layers still refuse); no cited line moved.
2026-10-23 (BUG 2 review, work/fx-rebuild): the Ability FX bullet names the two new refusals (a badge typed as text on a badge card; Goofy's whole-word "1") and the `1#2` rename.
2026-10-23 (BUG 2 phase 2 review, work/fx-rebuild): the typed badges bullet gains the deleted-letter badge, the typed "★", the tint refusal (any overlay, non-Normal blend), missing glyphs and edits inside own-style FX phrases; no cited line moved.
2026-10-24 (BUG 2 phase 2 review round 3, work/fx-rebuild): the typed badges bullet gains the "[fire:]" refusal; no cited line moved.

2026-10-23 (previews; revised after review the same evening: two jobs, card_preview_branch, no PNG on the branch): section 7's Card bake subsection gains the Previews bullet (card-preview.yml, `commands/card_preview.py`,
the `previews` branch; design section 16); no cited line moved.

2026-10-23 (unbatch): query_card.py citations re-pointed (prep_dataframes, init_query) after /query_ability went back to one message per card.

2026-10-24 (py314, branch work/py314): the card guards' quiet window as an environment, R7 left to font-check, G2
rendered anyway; no cited line moved.
2026-10-24 (BUG 2 phase 6, work/fx-rebuild): section 7's Card bake subsection gains the Content flags bullet (owner ruling: content problems bake, told); the FX and typed-badge bullets say told for refused; no cited line moved.
2026-10-25 (refresh on use, work/refresh): section 12 gains the card-commands-on-use row (card_sync.on_use/check, 2-minute throttle); the 30-minute /update_stats reminder (be1b0bcd) is no longer needed.
2026-10-25 (split, work/split): section 12's clock row describes card-sync.yml's two lanes (data at once, bake and save after the window, the after job); the retry is no longer followed; no cited line moved.
2026-10-25 (retire): /update_metadata, /mass_replace, /alias, /bake_cards and /update_tts_save retired (branch archive/discord-edits): 47 commands; the TTS save and Card bake subsections, the artifact rows, section 12's table and READERS list rewritten; manual runs are 'Run workflow' on Card sync.
2026-10-25 (step 10, work/pickles): the pickles, psd_details.json, /push, the `CARD_SYNC` switch, the legacy /update_stats path (repo_traverser.py) and the legacy /fonts cache removed: the intro, section 1's startup lines and init table, sections 5, 6 and 7 rewritten, the PSD details and Font check subsections, the artifact rows, section 12's intro and rows; 46 commands.

2026-10-25 (clean, work/clean): the card and font checks as steps of card-guards.yml's check job; R8 always set, rewraps redrawn; the reminder.pkl conversion, the fonts_cache row and the deploy window removed.

2026-10-25 (cardlist, work/cardlist): `card_tree.json` (B-3a): the card list from the saved tree at startup, `init_query` run by `init_psd` after its sync (on_ready queues four inits); the startup output, the init table and the artifacts table; `init_query` runs even when `init_psd` fails.

2026-10-25 (wrap-up): section 7's TTS save names each variant picture by its own PNG; the bake's census fixes bullet.

2026-11-01 (chapters): the startup output's rulebook line; §11 searches a chapter.

2026-11-05 (ring badges): the fork tag today (`cards-20261104` = 1258fcbd, on the jetson since 3641756; the re-verify
row checked there by `pip freeze`), `--repo` in the guards' local check, the bake's below-the-box overflow note.

2026-11-09 (forum votes): §13 the proposal forum (/forum_votes, the live test CLI); `forum_votes.json` in §8.

2026-11-10 (fork release): the fork tag today is `cards-20261110` = 170a3fce.

2026-11-11 (fork release): the fork tag today is `cards-20261111` = da069245.

2026-11-11 (fork release): the fork tag today is `cards-20261112` = aa6e38ee.

2026-11-12 (fork release): the fork tag today is `cards-20261112b` = e2fee3b1.

2026-11-12 (fork release): the fork tag today is `cards-20261112c` = 75264966.

2026-11-12 (fork release): the fork tag today is `cards-20261112d` = 7a9d1beb.

2026-11-13 (fork release): the fork tag today is `cards-20261113` = 94b1ea42.

2026-11-13 (fork release): the fork tag today is `cards-20261113b` = 476072de.

2026-11-14 (fork release): the fork tag today is `cards-20261114` = 6d384060.

2026-11-21 (fork release): the fork tag today is `cards-20261121` = 82be96d2.

2026-11-21 (fork release): the fork tag today is `cards-20261121b` = 619b5f4b.

2026-11-22 (fork release): the fork tag today is `cards-20261122` = e5915747.

2026-11-23 (fork release): the fork tag today is `cards-20261123` = baa9a901.

2026-12-02 (fork release): the fork tag today is `cards-20261202` = c5e1ebfe.

2026-11-11 (nocython): the deploy paragraph (requirements-bot.txt, leftover build files removed, always restarts, 47
commands; OJWikibot builds while it has a setup.py), the no-toolchain rule (fork releases: no jetson
action), /fonts from the manifest's fonts report, the handoff and /update without a build, the jetson-venv re-verify row.

2026-11-12 (asks-1112, owner G4): /frankenstein, /view_old_metadata, /volume, /set_ratio and /set_repo deleted: card_sync.READERS lists 7 commands; the card list and emojis always follow the card repo.

2026-11-12 (asks-1112, owner G5): `site/Card Ratings.json` is data only (`python -m commands.tts_ratings` deleted).

2026-11-21 (wrap-1121): deploy.sh's OJWikibot lock, the jetson's power cycle (never sudo reboot) and deploy-only-for-bot
files as standing rules; the TTS save's guarded-push lanes (P-2 amended 2026-11-19 and 2026-11-21: the early save);
psd_details text 2000 characters and version 13; a Card checks subsection (flags, schedule, shards, today's counts) and
a card timelines pointer. Checked at AC ea0db694, TC 0cb95c33.

2026-11-22 (actbake-1122): card guards' Follow up and Tell Discord in the check job (the post and tell jobs gone); the
cancel-by-hand timeouts (check 60, checks 40).

2026-11-23 (wrap-1122): §7 Card checks: 2026-11-22 counts (0 name), the records' `unredrawable` and what the fork
draws since `cards-20261122` and `cards-20261123` (Reduce Noise, unredrawable 0); psd_details version 15. Checked at
AC 541feb9c, TC 25077c28, data b954baaf, fork baa9a901.

2026-12-28 (forum-1228): §13 early ends by the developers' majority after each midnight Pacific; no :abstain: from the bot.
