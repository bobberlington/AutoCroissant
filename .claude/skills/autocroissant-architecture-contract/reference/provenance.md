# autocroissant-architecture-contract: provenance

Part of `autocroissant-architecture-contract`; index and scope: `../SKILL.md`.

## Provenance and maintenance

Line numbers were verified 2026-07-11 at HEAD `284d13c`, re-verified 2026-10-20 at HEAD `9fb3093`, re-mapped after that
day's optimization pass (psd_analyzer split, `refs6.py`) and re-verified 2026-10-23 at `2ada357`
(expected values below are the 2026-10-23 readings). They WILL drift.
Re-find before citing:

| Fact | Re-verify with (cwd = repo root) |
|---|---|
| Three woken drains + the 1 s reminder loop | `grep -n -e "tasks.loop" -e "async def process_" main.py` (806-807 reminders at 1 s; 823-824 / 847-848 / 884-885 at `seconds=0`, paced by the wait) |
| Wake-ups: every queue_* sets its wake; the stop wakes them | `grep -n "^class Wake\|_wake.set()\|^FALLBACK" commands/utils.py` (35, 4 sets, 32); `grep -n "_stop_loops" main.py` (3 calls, def 895) |
| check_reminder queued by its own 1 s loop | `grep -n "queue_command(check_reminder)" main.py` (808, inside `process_reminders`) |
| Loops started once in on_ready (revived on a reconnect) / stopped in restart/stop/update | `grep -n "_start(loop)\|def _loops" main.py` (129 revive, 144 start, 890); `grep -n "_stop_loops()" main.py` (207 / 217 / 242) |
| Five queued inits; run once; reminder client binding | `grep -n "queue_command(init\|queue_command(refresh_history\|bind_reminder_client(client)\|_started = True" main.py` |
| The three deques | `grep -n "= deque()" commands/utils.py` (26-28) |
| queue_* helpers | `grep -n "^def queue_" commands/utils.py` (69/75/81/87/93/99) |
| to_thread coroutine passthrough | `grep -n -e "def to_thread" -e "iscoroutinefunction" commands/utils.py` (116, passthrough 118-120) |
| run_command + reserved `executor` kwarg | `grep -n "async def run_command" main.py` (716); `grep -rn "executor=executor" commands/music_player.py` |
| Registration rebind count | `grep -c "= to_thread(" main.py` (39 on 2026-11-21) |
| One sync at a time; no bot module imports the bake | `grep -n "_sync_lock\|_run_lock" commands/card_sync.py`; `grep -ln "card_bake" main.py commands/card_sync.py commands/psd_analyzer.py` (empty) |
| slash_registry population | `grep -n "slash_registry\[cmd.name\]" main.py` (135) |
| Reminder resolve/bind/queue | `grep -n "slash_registry.get\|queue_command(_run_reminder_command" commands/analytics.py` |
| Reminders fire as creator; single-flight | `grep -n "_ReminderUser(\|_check_lock" commands/analytics.py` |
| FakeInteraction + default bot user id | `grep -n "def make_fake_interaction\|1011264680683110433" commands/utils.py` (160, 174) |
| lacks_admin polarity | `grep -n -A2 "def lacks_admin" commands/utils.py` (returns `not in ADMINS`) |
| Unique handler names (was duplicate defs) | `grep -n -e "async def slash_set_re" -e "async def slash_delete_" main.py` (4 distinct names) |
| Deque shuffle | `grep -n "shuffle(music_queue)" commands/music_player.py` (321) |
| Ephemeral dropped in fallback; get_channel None guarded | `grep -n 'pop("ephemeral"\|def _fallback_send\|not found")' main.py` (699, 697, 705) |
| Temp files removed after parse (weak point 4 fixed) | `grep -n "mkstemp(\|remove(" commands/card_data.py` |
| Local mode archived 2026-10-20 (weak point 5) | `git grep -n "relpath(full_path" archive/local-update-stats -- archive/local_update_stats.py` (:115); `grep -rn "use_local" main.py commands/` (finds nothing since 2026-10-25) |
| Module-level cycles + lazy breaks | `grep -n "from commands.query_card import card_repo" commands/psd_analyzer.py commands/type_emojis.py` (module level in the first; inside a function in type_emojis); `grep -n "from commands.psd_analyzer import" commands/query_card.py` (all inside functions: 460, 1002, 1211, 1344, 1352, 1717, 1755, 1786); `grep -n "^from commands" commands/query_card.py` (24-32: card_edits, card_db, card_history, card_models, github_api, repo_history, rulebook, type_emojis, utils) |
| Singletons | `grep -n "stats_db = StatsDatabase()" commands/card_models.py` (343); `grep -n "card_repo = CardRepository()" commands/query_card.py` (2433); `grep -n "state = MusicState()" commands/music_player.py`; `grep -n "^reminders = \|^type_emojis:" commands/analytics.py commands/type_emojis.py` |
| config import chain | `grep -ln "^import config" commands/*.py` (music_player, utils); `grep -n "import config" commands/github_api.py` (try/except) |
| Invariant 11: the bot's closure free of the card toolchain | `python -m pytest -q tests/test_bot_env.py`; `ls setup.py` (none: nothing compiled) |
| update_bot bypasses queues | `grep -n "followup.send" commands/update_bot.py`; `grep -n "from commands" commands/update_bot.py` (6: repo_history at module level; 38: card_models inside `_rescue_merged_cards`); `grep -n "from git" commands/update_bot.py` (19, 27: inside `_git`/`_repo`) |
| History step before the traversal (data flow b) | `grep -n "line = cleaned\|history_index()\|again = cleaned\|db.save()" commands/card_data.py` (1137-1138, 1153, 1159) |

Maintenance rule: if any grep above stops matching, the architecture moved — update this contract in
the same change, and check whether the corresponding invariant row still holds before assuming it does.

2026-10-20 (later): profile.md, cited in weak point 10, moved from `~/Documents/ac-optimization/` to `docs/Finished/optimization-pass-2026-10-20/`.

2026-10-21: the drains tick every 0.1 s and `process_reminders` keeps the 1 s reminder heartbeat (weak point 10 done, invariant 7; reminder data flow (c) starts at that loop; review re-pointed run_command, executor, _fallback_send, invariant 4
reworded); card pickle saves atomic and locked through `card_models.save_pickle` (weak point 11 rewritten); main.py, card_models.py,
query_card.py and help.py line numbers re-pointed.

2026-10-21 (audit fixes): commands/git_commit.py added to the module map (the commit plumbing tts_save and card_bake used to carry
twice); tts_save's dependency line re-pointed (github_api now reached through git_commit).

2026-10-21 (titles): card_models.py and repo_traverser.py citations re-pointed (`CardInfo.parser_version`; `_psd_changed` re-parses older stamps).

2026-10-21 (review): repo_traverser.py `update_stats` :472.

2026-10-21 (S7): commands/card_runner.py in the module map; invariant 10 (one Lock for update_stats and the card bake) and the queue-trio bullet on concurrent queued commands; data flow (b) ends with the edits-file notice; rebind count 50; every main.py, repo_traverser.py and help.py citation re-pointed by the old-to-new line map (main.py +1 from :21, +17 from :399; repo_traverser.py +1 from :22, +14 inside update_stats; help.py +5 from :89).

2026-10-21 (hook removed): `notice_edits` and `_last_edits_sha` deleted from card_runner.py, the call at repo_traverser.py:541-542 with them (the user: the Action is the one live runner, the jetson a manual fallback). Data flow (b) now ends with the dataframe refresh; the queue-trio bullet, invariant 10 (bake_lock stays), the module map and the re-verification row updated; no other cited line moved.

2026-10-21 (details): commands/psd_details.py in the module map (lazy from repo_traverser); data flow (b) gathers the Details record per parsed card and saves psd_details.json beside the pickles; the downstream line names the file. repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-22 (data build): /update_stats' traversal moved to the uncompiled commands/card_data.py (`CardBuild`,
`card_data.update`); repo_traverser.py is the Discord wrapper (bake lock, messages, follow-ups). The /update_stats data
flow, the bake-lock and temp-file citations and the module map re-pointed; card_data's own entry (no discord, pandas,
config or utils) added. The lazy-import cycle break is unchanged (repo_traverser still imports card_repo at module level).

2026-10-22 (cutover, bot side): data flow (b2) for /update_stats with `CARD_SYNC` on, commands/card_sync.py in the module map,
invariant 10's after-the-cutover note, and the successor paragraph under "Why pickles-in-git". main.py grew by 13 lines (an
import, the switched texts, the option gate) and repo_traverser.py by 5, so their cited line numbers drift by up to that;
re-find them by grep.

2026-10-23 (docs drift): 17-skill map (impossibility-simulator-rules added); WHY #4 and invariant 3 name sweep_temp_psds,
the run-once inits and the reconnect revive (`_loops()`/`_start()`); invariant 10 says the jetson has the fork; the lazy-import
section says query_card takes stats_db from card_models at module level; module map: query_card, discord_edits, update_bot
(repo_history; card_models and GitPython lazily) and the CLI/Action-only modules; data flow (b) starts with the history
cleanup/recovery; (b2) and the successor paragraph: merged and deployed off, shadow schedule on; weak point 7: git never
prompts; every main.py, card_models.py, query_card.py, card_data.py and update_bot.py citation re-pointed at 2ada357
(main.py had drifted by about 50 lines, not 13).

2026-10-23 (unbatch): invariant 10 says /query_ability sends one message per card again (the 10-per-message listing reverted); query_card.py citations re-pointed (-1, -9 after query_ability).

2026-10-25 (retire): /update_metadata, /mass_replace, /alias, /bake_cards and /update_tts_save retired (branch archive/discord-edits); invariant 10, the module map (card_runner, tts_save, card_dates (was discord_edits) now outside the bot) and data flow (b) updated.

2026-10-25 (step 10, work/pickles): the pickles, /push, `CARD_SYNC`, repo_traverser.py (the legacy /update_stats) and card_runner.py (bake_lock, the startup sweep) removed: data flows (b) and (b2), invariants 6 and 10, on_ready's five inits, the module map, "Why the card data is JSON on a git branch" and weak points 4, 6 and 11 rewritten.

2026-10-25 (B-1, work/instant): the drains wake on enqueue (`Wake`, `call_soon_threadsafe`, 1 s fallback poll) instead of
the 0.1 s tick; `_stop_loops()`; the execution model, the queue trio, WHY #3, invariants 3 and 7, data flows (a) and (c),
weak point 10 and the re-verify rows updated; main.py and utils.py citations re-pointed.

2026-10-25 (grid): weak point 10: /query_ability answers two or more cards with grid images (commands/card_grid.py in the module map; the wrapper defers).
2026-10-25 (cardlist, work/cardlist): WHY #4: four queued inits; `init_psd` loads the card list from `card_tree.json` (query_card `load_saved`) and runs `init_query` after its sync.
2026-11-09 (work/forum-votes): the proposal forum's votes: a fifth loop `process_forum_votes` in `_loops()` (started, stopped
and revived with the others), `on_thread_create`, commands/forum_votes.py in the module map and the sanctioned async workers.
2026-11-10 (work/forum-rem-1110): `on_raw_thread_delete` drops a deleted post; the /reminders panel merges the forum's
open posts on the loop (read-only).

2026-11-11 (docs check): invariant 6 and the JSON paragraph: nothing reads the pickles since 2026-10-25; `_stop_loops()` stops five loops (main.py:937).

2026-11-11 (nocython): invariant 11 (the bot never imports the card toolchain, even lazily; tests/test_bot_env.py);
invariant 10's fork remark dropped; the module map loses its compiled/NOT compiled tags (nothing is compiled), gains
psd_remote and card_sync's /fonts from the manifest; the outside-the-bot list names the card-side modules.

2026-11-12 (asks-1112, owner G4): /frankenstein (module and its cv2 helpers in utils), /volume, /set_ratio, /set_repo and
/view_old_metadata deleted; the module map loses commands.frankenstein, the facade holds no metadata command.

2026-11-21 (wrap-1121): the map points at the card timelines and the desktop app's site hook; data flow (d) card
timelines; the bot's closure listed (21 modules; 47 card side) in place of the old outside-the-bot list; rebind count 39;
archive worktrees under ~/Documents/Tools/wt (reboots wipe /tmp). Checked at AC ea0db694.

2026-11-21 (final-1121): data flow (d) names owner.json `morgue_list` (the Morgue by the owner's word); card
timelines closed by the owner, the archive and the first repo on the owner's external SSD. Checked at AC add5194d.

2026-11-23 (wrap-1122): invariant 5's singleton lines and the lazy-import cycle breaks' query_card.py lines
re-pointed; every other main.py, utils.py, analytics.py, update_bot.py and music_player.py line here re-pointed (the
overview, the queue trio, invariants 1-3 and 7-9, data flows (a) and (c), weak points 2, 3 and 7, bounded parallelism,
the re-verify rows), the 2026-11-11 history line kept. Checked at AC 541feb9c.
