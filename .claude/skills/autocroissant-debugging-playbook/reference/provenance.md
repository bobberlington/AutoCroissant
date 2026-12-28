# autocroissant-debugging-playbook: provenance

Part of `autocroissant-debugging-playbook`; index and scope: `../SKILL.md`.

## Provenance and maintenance

Written 2026-07-11 against the working tree (branch `main`, HEAD 284d13c) and discord.py 2.7.1.
Sections 1, 2 (reminder row), 3, 9 and 10 updated 2026-10-19 against HEAD a7a4bb3 plus the
uncommitted working tree; sections 1, 3, 4, 6, 8 and all line numbers refreshed 2026-10-20 (HEAD 9fb3093); sections 1,
2, 4, 5, 8 and the line numbers again 2026-10-23 (main 2ada357).
Every claim above was verified by reading the cited code or git output on that date. Line numbers
drift; before trusting one, re-find it:

```bash
# Section 1 - card data corruption
grep -n "^def gates\|^def can_prune" commands/card_data.py              # the build's gates and its prune gate
grep -n "def prune_clean_cards" commands/card_models.py                  # deletion handling
grep -n "def load_local\|def sync\|Card data sync failed" commands/card_sync.py   # the bot's load and sync
git log --format='%h %ad %s' --date=short -1 eb9aa84                     # pickle-era revert precedent 2025-11-10
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py | tail -6   # the bot's card_data/

# Section 2 - dispatch/edit chains
grep -n "except (HTTPException, AttributeError)" main.py                 # both fallbacks (_dispatch, _edit)
grep -n 'kwargs.pop("ephemeral"\|dropped a message' main.py              # ephemeral dropped; per-item logs
grep -n "process_command_queue.stop()" main.py                           # 3 stop sites (171, 184, 226)
grep -n "Reconnected: inits skipped" main.py                             # 127: a reconnect revives failed loops
grep -n "def queue_message\|def queue_command" commands/utils.py         # append-only, never raise (~42, ~59)
grep -n "BREAK_LEN = " commands/utils.py                                 # 1950 (~19)

# Section 3 - slash sync
grep -c "@tree.command" main.py                                          # 47 as of 2026-10-25
grep -n "async def slash_set_r\|async def slash_delete_" main.py        # 4 distinct names (C5 fixed)
grep -n "clear_commands" commands/management.py                          # /sync_global mechanics (~86)
grep -c "on_guild_join" main.py                                          # 0 - no join-time sync

# Sections 4/7 - hangs and AI (diffusion.py exists only on branch archive/ai-generation)
git grep -n "in_progress = " archive/ai-generation -- commands/diffusion.py    # 127, 208, 255, 683, 782; no try/finally in diffusion()
git grep -n "Request queued" archive/ai-generation -- commands/diffusion.py    # ~670
git grep -n "No model configured" archive/ai-generation -- commands/diffusion.py   # ~203
grep -n "UPDATE_RATE" commands/card_data.py                              # progress every 25 cards

# Section 6 - music
grep -n 'browser_cookies\|cookiesfrombrowser' commands/music_player.py   # ~37, ~38, ~56
grep -n "FFmpegOpusAudio" commands/music_player.py                       # playback sources (/volume, which always refused, deleted 2026-11-12)
grep -n "If stuck" commands/music_player.py                              # ~415

# Section 8 - self-update
grep -n "execl" commands/update_bot.py                                   # the restart (2, 27)
grep -n "checkout('--theirs'" commands/update_bot.py                     # theirs on every conflict
grep -n "'--rebase'" commands/update_bot.py                              # /pull divergent fallback

# Section 9 - reminders (2026-10-19 rewrite)
grep -n "skipped its command\|Reminders are off\|crashed the scheduler\|not found (deleted or no access)" commands/analytics.py   # user-visible messages
grep -n "Rescheduled reminder\|migrated command" commands/analytics.py  # startup log lines
grep -n "^CHANNEL_RETRY" commands/analytics.py
grep -n "queue_command(check_reminder)" main.py                          # fires only while loops run (928)
grep -n "reminder" .gitignore                                            # not synced across machines

# Section 10 - type emojis
grep -n "Emoji sync failed\|No longer in Types" commands/type_emojis.py
grep -n "discord" requirements.txt                                       # discord.py>=2.5

# tasks.loop stop-on-exception (discord.py version-dependent)
python3 -c "import discord; print(discord.__version__)"                  # 2.7.1 as of 2026-07-11
```

Volatile facts to re-check when they matter: all line numbers above; the 818/446/52 counts; the
local-timestamp re-archive hazard (docs/BUGS_AND_IMPROVEMENTS.md B6 - retired with local mode on 2026-10-20; the
section 1 row stays for pickles produced by the archive);
the dispatch loop's per-item guard (B5, fixed 2026-10-20). If a cited hash stops matching the described diff, re-run `git show <hash>` and fix
the story here rather than deleting it.

2026-10-21: the queue loops tick every 0.1 s (reminders keep a 1 s loop); main.py line numbers re-pointed (review: stop() ranges, _fallback_send, reminder loop wording).

2026-10-21 (titles): card_models.py and repo_traverser.py citations re-pointed (PARSER_VERSION 2: the first /update_stats after the deploy re-parses every card once, expected, not a fault).

2026-10-21 (review): repo_traverser.py citations land on their code (`update_stats` :472, history append :371-372, `_send_progress` :434, the end-of-run queue_commands :526-527).

2026-10-21 (S7): the registered-command count is 52 (/bake_cards); main.py and repo_traverser.py citations re-pointed. A "Card bake refused: this Python has no text engine" line was then the jetson venv without the fork's psd-tools. Since 2026-10-22 the jetson has the fork (tag cards-20261023 since 2026-10-23), so on the jetson that line means the fork install is broken: reinstall the tag (autocroissant-build-and-env §4).

2026-10-21 (hook removed): no bake follows /update_stats any more (the `notice_edits` hook is gone; the user: the Action is the one live runner, the jetson a manual fallback), so a "Card bake refused: this Python has no text engine" line can only follow /bake_cards. No cited line moved.

2026-10-21 (details): repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-22 (data build): /update_stats' traversal moved to the uncompiled commands/card_data.py; the history, save-gate,
progress and path greps re-pointed there (repo_traverser.py keeps update_stats and the follow-up queue_commands).

2026-10-23 (docs drift): B9's blob half fixed (0166948: a failed file drops the ETag; only a tree 5xx stays open);
healthy-pickle numbers at a7c310e (818 / 446 versions over 354 names / 2 archived) and the expected recovery growth;
rows for the one-time History recovery, "History cleanup skipped" and "History clone ... not read"; silent-loss mode
(3) names the reconnect revive; section 5 has a hard-crash (signal) row (ba27fb7, 9919a14, the pandas/datetime
scripts); section 8 has the /pull rescue rows and the "Nothing to push" reply; the recovery procedure uses
`diff_stats.py --history`; ~812 PSDs and the followed Action run after the cutover; every main.py, update_bot.py,
card_models.py and repo_traverser.py citation re-pointed at 2ada357.

2026-10-25 (retire): 47 registered commands (/update_metadata, /mass_replace, /alias, /bake_cards, /update_tts_save retired: branch archive/discord-edits).

2026-10-25 (step 10, work/pickles): section 1 rewritten for the card data (sync, data commits, gates, restore); the startup-unpickling and /update_stats-hung rows, section 8's /push rows and the re-verify lines follow; the pickle-era revert procedure lives in autocroissant-failure-archaeology Entry 3.

2026-11-09 (forum votes): §11 the proposal forum's symptoms.

2026-11-11 (docs check): `restart_bot` only re-execs (startup.sh went 2a79ed6e); no vram_usage cookie fallback; `record_versions` for the history; Card sync progress edits (card_sync.follow); five loops; main.py citations re-pointed.

2026-11-11 (nocython): the SIGSEGV, stale-.so and missing-dependency rows without a Cython build (nothing is compiled;
the jetson's deploy installs requirements-bot.txt and removes leftover .so files); yt-dlp's fix is its pin.

2026-11-12 (asks-1112, owner G4): the `/volume` row went with the command; /set_repo (deleted) left the emoji rows; opencv is no bot package (/frankenstein deleted).

2026-11-21 (wrap-1121): §1 rows for Card sync's one-off 403 at its data push and the TTS save reading older data names
(fixed); §8 deploy.sh waiting on the OJWikibot deploy lock; §12 the jetson's power cycle (never sudo reboot), processes
left after a suite run, the two load-flaky timing tests. Checked at AC ea0db694, TC 0cb95c33.

2026-11-22 (cards-1122): §12 suites slowed by `taskpolicy -b` while the owner games (utility clamp instead).

2026-11-23 (wrap-1122): §12 the two load-flaky guards tests (the 2026-11-21 timing pair fixed, AC 5700e58e). Checked
at AC fdc718af, TC 2838c3e8.
