# autocroissant-change-control: new-slash-command

Part of `autocroissant-change-control`; index and scope: `../SKILL.md`.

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
