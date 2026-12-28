# autocroissant-architecture-contract: modules

Part of `autocroissant-architecture-contract`; index and scope: `../SKILL.md`.

## Module dependency map

```
config.py  (SECRET - tokens; names only)      global_config.py  (paths, the data branch, TIMEZONE)
     ^                                              ^
     | import config (module level)                 |
     |  utils, music_player                         |  main, analytics, card_models, github_api,
     |  (github_api: try/except, getattr defaults;  |  psd_analyzer, psd_parser, query_card,
     |   everyone else reads it through github_api) |  repo_history, card_data, tts_save,
     |                                              |  type_emojis, update_bot
     |
main.py  (registration + queue loops; imports every commands module)
 |- commands.utils         queues, to_thread, say/queue_long_message, lacks_admin, FakeInteraction  <- everyone's base
 |- commands.help          -> utils
 |- commands.management    -> utils
 |- commands.analytics     -> utils, global_config
 |- commands.music_player  -> utils, config
 |- commands.github_api    -> global_config, config (optional): GIT_TOKEN, fetch_tree/fetch_blob, get_with_retry
 |                            [2026-10-20; the one home for GitHub access; no psd-tools: RemotePSD is psd_remote's, 2026-11-11]
 |- commands.query_card    -> utils, global_config, github_api, type_emojis (module level, 2026-10-19), repo_history,
 |                            card_models (stats_db), card_edits, card_history (start);
 |                            psd_analyzer LAZILY (the facade-only names)
 |- commands.type_emojis   -> utils, global_config, github_api, repo_history; query_card.card_repo LAZILY inside _list_type_icons
 |                            [2026-10-19]
 |- commands.repo_history  -> global_config ONLY  [2026-10-20; commit-pinned image links]
 |- commands.git_commit    -> github_api, repo_history, global_config: one commit on the card repo (Git Data API; git objects in the
 |                            history clone pushed over SSH when the token can't write), shared by the edit pipeline's card_bake
 |                            and card_guards (Actions) [2026-10-21; no discord or config]
 |- commands.tts_save      -> git_commit, repo_history, card_models, card_edits, global_config: `python -m commands.tts_save
 |                            <save.json>`, no bot module imports it (TTSCardMaker's
 |                            card-sync.yml's TTS save step does (tts-save.yml until 2026-10-24), with the AUTOCROISSANT_LOCAL_DIR / AUTOCROISSANT_HISTORY_CLONE env
 |                            overrides global_config reads) [2026-10-20; /update_tts_save retired 2026-10-25]
 |- commands.card_models   -> global_config ONLY: CardType, CardStats, CardInfo, StatsDatabase, stats_db,
 |                            card_name  [2026-10-20 split]
 |- commands.card_edits    -> card_models: CardAuthors, CardEdits
 |- commands.psd_parser    -> card_models, global_config, psd_tools: PSDParser, CardClassifier, CardValidator,
 |                            IconVocabulary  [no Discord, network or pandas; card side: the bot never imports it]
 |- commands.psd_details   -> font_check, psd_regions, psd_parser, card_models, github_api, global_config, psd_tools (Pillow's ImageCms
 |                            optional): gather, load/save/prune, the clone CLI  [2026-10-21; no discord or config; card side:
 |                            card_data imports it LAZILY inside its functions; the bot never does since 2026-11-11]
 |- commands.card_data     -> card_models, card_edits, psd_parser, psd_remote, github_api, global_config; psd_details, card_history, card_db,
 |                            changelog LAZILY: CardBuild (the parse and REST blobs), GitBuild (the clone), build (the Card sync
 |                            Action's db/ JSON, its manifest's fonts report: font_check.fonts_report)  [2026-10-22; no discord,
 |                            pandas, config or utils: card-sync.yml checks out card_data.SPARSE_FILES alone]
 |- commands.psd_remote    -> github_api; psd_tools LAZILY: RemotePSD (a PSD at a commit by range requests) for card_data
 |                            [2026-11-11, out of github_api: the bot's closure stays toolchain-free; card_check's use gone 2026-11-12]
 |- commands.card_sync     -> card_db, github_api, psd_analyzer (stats_db, the facade's), utils, global_config, config (optional);
 |                            query_card, type_emojis, repo_history, analytics LAZILY: the bot's card data (sync, /update_stats,
 |                            admins' Card sync runs, /fonts from the manifest's fonts report: no psd_details or font_check since
 |                            2026-11-11). main imports it; psd_analyzer LAZILY (init_psd) [2026-10-22]
 |- commands.psd_analyzer  -> the three above, query_card, utils, pandas: the FACADE. Re-exports what the bot takes (CardInfo,
 |                            CardEdits, card_name, get_stats_as_dict, stats_db, EDITS_PATH), holds the export commands,
 |                            /list_orphans and init_psd; other card classes come from card_models.
 |- commands.card_grid     -> PIL, requests ONLY: grid images of many cards, the card_images/ cache (query_card LAZILY)
 |                            [2026-10-25; no discord]
 |- commands.forum_votes   -> utils, global_config: the proposal forum's votes (/forum_votes, on_thread_create and
 |                            on_raw_thread_delete, the /reminders panel's read-only entries, the
 |                            5-minute loop)
 |                            [2026-11-09; async worker; forum_votes.json beside reminder.json]
 '- commands.update_bot    -> repo_history (batch_overrides);
                              GitPython LAZILY inside its functions  (no utils: bypasses queues on purpose, invariant 3)

The bot's closure (main.py's imports, lazy ones too; 21 modules on 2026-11-21): analytics, backup, card_db,
card_edits, card_grid, card_history, card_models, card_sync, forum_votes, github_api, help, management, music_player,
psd_analyzer, query_card, reminder_panel, repo_history, rulebook, type_emojis, update_bot, utils. Every other module in
commands/ (47) is card side: CLIs, TTSCardMaker's Actions and the timelines tools (psd_parser, psd_details, psd_edit,
card_data, card_bake, card_guards, card_checks, card_plates, card_preview*, tts_save, changelog, the discord_* modules
...); no bot module imports one, even lazily (invariant 11, tests/test_bot_env.py). A jetson deploy is owed only when a
push changes one of the 21, main.py, global_config.py or requirements-bot.txt.
(/update_metadata, /mass_replace and /alias are on branch archive/discord-edits.)

(not in main) branch archive/local-update-stats: archive/local_update_stats.py  (2026-10-20)
     -> commands.psd_analyzer, commands.query_card, global_config   [the archived local /update_stats mode]
```

**The deliberate lazy-import cycle breaks (two of them).** The facade `psd_analyzer` imports
`card_repo` from `query_card` at module level because it uses the repo object throughout. `query_card` takes
`stats_db` from `card_models` at module level (query_card.py:27, since 5835139, 2026-10-21):
card_models imports nothing of the facade, so that is no cycle, and nothing is compiled since 2026-11-11, so the old
"two `stats_db` objects" risk of a stale compiled facade is gone. The names only the facade holds
(`get_stats_as_dict`, `CardEdits` through it, `_format_metadata`) it imports **inside the function**
(query_card.py:460, 1002, 1211, 1344, 1352, 1717, 1755, 1786: `load_saved`, `_populate_edit_names`, `prep_dataframes`,
the card lookups and the history ones). The same shape repeats since 2026-10-19: `query_card` imports `render_type_tokens` from
`type_emojis` at module level, and `type_emojis` needs `card_repo` only when listing icons, so `_list_type_icons`
imports it inside the function. Hoist either import to module level and you get a circular-import crash at startup
(psd_analyzer → query_card → psd_analyzer before it finished executing). The lazy side is the one
whose need is deferred anyway — keep it that way.
