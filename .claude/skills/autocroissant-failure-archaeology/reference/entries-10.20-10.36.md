# autocroissant-failure-archaeology: entries-10.20-10.36

Part of `autocroissant-failure-archaeology`; index and scope: `../SKILL.md`.

### 10.20 help.py and describe strings matched to the code (was C1, C2, C3, 2026-10-20)

- **Symptom**: /help and the /pull description said /pull "does a hard reset" (main.py also said "than"); 4 of 51
  commands had no /help entry; /export_cards said only_ability defaults to True.
- **Root cause**: help.py and the describe strings were edited separately from the code (docs-and-style §2.4's
  checklist was skipped), and the only_ability describe string stated no default.
- **Evidence**: help.py /pull, /export_cards and 3 new entries (`/list_guild_channels`, `/get_channel_messages`,
  `/view_old_metadata`; the fourth, /list_guild_members, was removed: 10.23); main.py /pull description and the
  /export_cards describe strings with `Default = ...`. `tests/test_robustness.py::test_help_covers_every_command`
  (50 registered = 50 documented) and `::test_help_and_describe_match_the_code`.
- **Status**: fixed 2026-10-20 (robustness pass; uncommitted when written).

### 10.21 /play outside a voice channel raised TypeError (was B4, 2026-10-20)

- **Symptom**: `/play` with the caller not in voice logged `TypeError: object NoneType can't be used in 'await'
  expression`; the reply "You are not in a voice channel." still arrived because it was queued first.
- **Root cause**: `init_vc` did `await queue_message(...)`; queue_message is sync and returns None. The exception
  also stopped `slash_play` before `play_music`, so nothing was downloaded: just dropping the `await` would have
  started downloads with no voice client.
- **Evidence**: `init_vc` now returns False after queueing the reply and True when connected; `/play` and
  `/play_all` return on False. `test_init_vc_outside_voice_replies`: reply queued, no exception, `play_music`/`play_all`
  never called.
- **Status**: fixed 2026-10-20 (robustness pass).

### 10.22 Dispatch/edit loops no longer die on one bad message (was B5, 2026-10-20)

- **Symptom**: one poisoned send stopped `process_dispatch_queue`/`process_edit_queue` for good and the bot went
  silent until a restart. Vectors: a deleted or invisible channel (`client.get_channel()` None, AttributeError inside
  the fallback), content over 2,000 characters (a 2,001+-char /query_ability, /play or /query_rulebook option echoed
  back, a long /queue), Forbidden in a channel without Send Messages, or any non-HTTP error (ValueError, TypeError).
  The fallback also re-sent attachments as 0-byte files (the failed send had read them to the end).
- **Root cause**: a `tasks.loop` stops on an uncaught exception, the except caught only HTTPException/AttributeError,
  and the fallback ran inside the except with no guard.
- **Evidence**: main.py `_dispatch`/`_edit`/`_fallback_send`/`_split_content`; each drained item is in its own try
  that logs `Dispatch: dropped a message for channel N: <error>`; the fallback calls `File.reset()` and skips a None
  channel; long content is split with `split_long_message` (edits: first chunk edited, the rest sent). The command loop
  guards each item too and keeps a reference to each task; `run_command` logs a failed function with its name and
  traceback. 9 tests in `tests/test_robustness.py` (all fail on 7f6bd05): missing channel, Forbidden/400/ValueError/
  TypeError in the fallback, a 6,000+-char /queue-like message (4+ chunks, each <= 2,000, file on the last),
  1,000-byte file re-sent whole, edit loop, command loop.
- **Status**: fixed 2026-10-20 (robustness pass). The 2026-10-19 `_channel_missing` reminder guard stays.

### 10.23 /list_guild_members removed: it needed the members intent (was C6, 2026-10-20)

- **Symptom**: `/list_guild_members` always answered "Intents.members must be enabled to use this."
- **Root cause**: main.py builds `Intents.default()` + `message_content`; `guild.chunk()` needs the privileged
  members intent. Setting `intents.members = True` in code without turning on Server Members Intent in the Developer
  Portal makes login fail (PrivilegedIntentsRequired), so the bot would not start.
- **Evidence**: the command, its import, `management.list_guild_members` (and its `__all__` entry, plus the now
  unused `ClientException` import) were deleted; it never had a help entry. 50 commands registered.
- **Status**: removed 2026-10-20. To bring it back: enable the intent in the portal first, then in code (with
  `Client(chunk_guilds_at_startup=False)`), then restore the function from 7f6bd05.

### 10.24 Startup survives a GitHub 5xx (was B7, 2026-10-20)

- **Symptom**: after a restart during a GitHub outage, /query found nothing until the next /update_stats and the
  emoji sync failed, so [fire]-style tokens stayed text (seen on the jetson 2026-10-20). A `/set_repo` typo had the
  same effect mid-session, and blocked the event loop while it fetched.
- **Root cause**: `populate_files` called `response.json()` on whatever came back and cleared `git_files` first (a
  JSON 401/403/404 body emptied the list; an HTML 5xx page raised JSONDecodeError in `run_command`). The emoji
  listing raised on the 5xx and published nothing.
- **Evidence**: `github_api.get_with_retry` (in utils.py until the 2026-10-20 code-health pass; 3 tries, 1 s then 2 s apart, on a connection error, 429 or 5xx);
  `populate_files` keeps the last good tree, list and ETag on any non-200/304 or bad body and prints
  "Card list: GitHub tree fetch for <repo> failed (...); keeping the last good list (N entries)"; `set_repository`
  defers, fetches in a thread and restores the old repository on failure; `_list_type_icons` retries and falls back to
  `card_repo._tree` ("using the last good card tree"); `sync_type_emojis` still loads the bot's existing emojis
  when the listing fails ("using the N existing emojis"). Tests: 503 x3, HTML 200, 401, connection errors, non-dict
  JSON, retry-then-success, /set_repo 404, emoji fallback.
- **Status**: fixed 2026-10-20 (robustness pass). /update_stats' own tree fetch is unchanged (B9).

### 10.25 Duplicate slash function names renamed (was C5, 2026-10-20)

- **Symptom**: main.py defined `slash_set_ratio` twice (the second was /set_repo's handler) and `slash_delete_song`
  twice (the second was /delete_all_music's).
- **Root cause**: copy-paste; harmless because `@tree.command` registers the function object at def time and
  `slash_registry` keys on `cmd.name`.
- **Evidence**: the second defs are now `slash_set_repo` and `slash_delete_all_music`; no `name=` changed.
  `test_handler_names_are_unique` checks every top-level def in main.py is unique and that set_ratio, set_repo,
  delete_song and delete_all_music map to the right callbacks.
- **Status**: fixed 2026-10-20 (robustness pass).

### 10.26 Pillow and PyNaCl declared (was C12, 2026-10-20)

- **Symptom**: requirements.txt listed neither, yet type_emojis.py imports PIL at module level and voice needs PyNaCl;
  both arrived only as transitive dependencies (psd-tools, PyGithub).
- **Root cause**: requirements written from direct imports of the original code; type_emojis.py (2026-10-19) added PIL.
- **Evidence**: df01761, requirements.txt `+Pillow`, `+PyNaCl` (autocroissant-build-and-env §3).
- **Status**: fixed in df01761.

### 10.27 psd_analyzer.py split behind a facade; shallow-path crash fixed (code-health pass, 2026-10-20)

- **Symptom**: psd_analyzer.py was 2,347 lines mixing models, edits, parser, traversal and commands. Compiled,
  `CardClassifier.classify("Card.psd")` segfaulted (exit 139) and `"Items/Card.psd"` died with SIGBUS (138): with
  `boundscheck=False` the folder indexing read out of bounds (the .py raised IndexError/ValueError). No such PSD
  existed, but one stray commit would have killed the jetson bot during /update_stats.
- **Root cause**: growth by accretion; the classifier assumed every path had its folder rule's depth.
- **Evidence**: commands/card_models.py, card_edits.py, psd_parser.py, repo_traverser.py hold the code (the traversal moved on to the uncompiled card_data.py on 2026-10-22);
  psd_analyzer.py re-exports it and keeps the metadata/export commands and init_psd. `CardInfo.__module__ =
  CardStats.__module__ = "commands.psd_analyzer"` (card_models.py:151; removed with the pickles 2026-10-25, 8f433f4): re-dumped stats.pkl and old_stats.pkl were
  byte-identical in all four .py/.so combinations. The four modules joined INCLUDE_FILES (11 compiled) so the moved
  code keeps its compiled semantics; query_card imports through the facade so a stale monolithic .so cannot leave
  two `stats_db` objects. `classify` returns UNKNOWN for a path too shallow for its rule (psd_parser.py:243-253; :331-341 on 2026-10-25).
  Gates: parse_all/compare over 813 cards, 0 differences on .py and compiled; `tests/test_split_contract.py`.
  Also deleted as dead: `analytics.parse_time_str`, `get_old_stats_as_dict`, `CardInfo.from_dict`, two unread
  FakeInteraction attributes; GitHub access moved to commands/github_api.py (uncompiled); renames `perms_check` ->
  `lacks_admin`, `num_new` -> `num_changed`, `dirty_files` -> `seen_cards`.
- **Status**: done 2026-10-20 (uncommitted when written). Deploys must rebuild: a stale analytics .so imports
  `perms_check` and stops the bot at startup (autocroissant-run-and-operate §3).

### 10.28 Network and speed pass (2026-10-20)

- **Symptom**: /query_ability plain queries took ~17 ms of fuzzy matching each; /update_stats waited ~0.9 s per
  changed PSD on 2 serial commit lookups; startup fetched the 598 KB tree twice; `import main` took ~1.1 s / 185 MB.
- **Root cause**: no upper-bound prefilter before `SequenceMatcher.ratio()`; `totalCount` + `commits[0]` on a
  per_page=1 client; each tree user kept its own fetch; cv2, yt_dlp and PyGithub imported at module level.
- **Evidence**: query_card `_fuzzy_labels` (skip when `2*min(la,lb)/(la+lb) <= match_ratio`: 60 short queries
  1138 → 63 ms, results identical) and the exact-key fast path in `_find_closest_match` (100 exact names 424 → 0 ms);
  repo_traverser `_commit_page` (per_page=100, 2-thread pool: 6 PSDs 16-18 s → 6.5-8.7 s, commit requests 25 → 6;
  forced sweep 2,714 → 1,810 requests by the audit's count, which took all 904 tracked PSDs; the 813 outside
  Markers/MDW give ≈ 2,450 → 1,630, analysis-toolkit Recipe 4) with one PyGithub client per thread (a shared one
  returned another PSD's commits 5-6 times in 500 under load); the tree ETag handed to the card list and shared with
  the emoji listing (startup 200 + 200 → 200 + 304); lazy imports (`import main` 1059-1278 → 646-720 ms, 185 →
  122.5 MB RSS); TTS save objects cached by sha (repeat no-change run 9 requests / 6.4 MB → 3 / 0 MB). Tests:
  `tests/test_network_speed.py`. Parser gate: 813 cards, 0 differences (.py and compiled).
- **Status**: done 2026-10-20 (uncommitted when written). Not done: lazy GitPython, per-thread `requests.Session`
  for blobs (the tick latency and the one message per result: 10.30); details in
  (`docs/Finished/optimization-pass-2026-10-20/network-speed-results.md`).

### 10.29 Card pickle saves made atomic and locked (was B10, 2026-10-21)

- **Symptom**: `StatsDatabase.save` and `save_aliases` wrote stats.pkl, old_stats.pkl and aliases.pkl in place with
  no lock, so a kill mid-write (`/restart_bot`, `/update`) or two writers (`/update_stats` beside `/mass_replace`, a
  reminder's `/update_stats` beside `/push`) could leave a truncated pickle that the load only catches as EOFError.
- **Root cause**: the plain `open(path, 'wb'); dump(...)` path. reminder.pkl got the safe pattern on 2026-10-19; the
  card pickles never did.
- **Evidence** (all removed with the pickles 2026-10-25, 8f433f4): `card_models.save_pickle` (card_models.py:20-34: temp file beside the target, flush + fsync,
  `os.replace`, temp removed on any failure) under one module-level `threading.Lock` per pickle (`_stats_lock`,
  `_old_stats_lock`, query_card's `_alias_lock`); loads unchanged and unlocked. Bytes identical to the old path
  (`pickle.dumps` equality in `tests/test_pickle_saves.py`, which also kills a write after partial bytes and runs
  two saving threads). `.gitignore` ignores `*.pkl.tmp`. Parser gate: 813 cards, 0 differences.
- **Status**: done 2026-10-21 (uncommitted when written).

### 10.30 Queue tick 0.1 s; /query_ability listed cards 10 per message (owner decisions, 2026-10-21; the listing reverted 2026-10-23)

- **Symptom**: a reply waited for the next 1 s drain (502 ms mean, ~99% of /query's bot-side time, 10.28), and
  /query_ability sent one message per matching card (85 on average, max 763) through the one dispatch loop.
- **Root cause**: `@tasks.loop(seconds=1)` on the three drains; one `queue_message` per result in `query_ability`.
- **Evidence**: the three drains tick every 0.1 s (main.py:880-912; ordering, per-item try, `_running`, the fallback
  and the split untouched); `check_reminder` moved to its own 1 s loop `process_reminders` (main.py:874-876), started
  and stopped with the drains, so the reminder heartbeat is unchanged. Idle cost (a 10-20 one-off script, deleted, in git history; on a snapshot, 10 s,
  no Discord): 1.29 ms CPU/s with 0 reminders, 1.53 with 200 (0.33 / 0.40 at 1 s), 2 threads alive.
  `query_ability` (query_card.py:577-623; :966 on 2026-10-25; :1943 on 2026-11-23) posts one match as before (its image URL, a preview; since 2026-10-21 its name when
  the PNG is not in the tree: `get_card_url` returned None and the content=None message was dropped by Discord); more as
  `<name> — <url>` lines, `RESULTS_PER_MESSAGE` = 10 per message through `queue_long_message`.
  Tests: `tests/test_query_output.py` (0, 1, 10, 11, 25 results; limit; long links; a card without an image, alone or listed).
- **Status**: done 2026-10-21 (uncommitted when written). The listing was reverted 2026-10-23 (owner: "discord has a
  limit on the number of images it shows per message", so a 10-link message previewed only a few cards): one message
  per card again, its image URL alone, its name when the PNG is not in the tree; `RESULTS_PER_MESSAGE` deleted. The
  0.1 s tick stayed until 2026-10-25, when the drains began waking on enqueue (B-1, branch work/instant; reply hop
  50 ms → about 1 ms, 1 s fallback poll; autocroissant-architecture-contract). Do not re-batch image links. Since
  2026-10-25 (branch work/grid; owner: "we can only do the query_ability ... improvement if we send a grid or some big
  image with all the cards") two or more results come as grid images (commands/card_grid.py, `post_grids`): 20 cards
  per JPEG, one message per grid with its cards' list; 'damage' (186-188 cards) 188 sends → 10. Measured offline with a
  fake channel (~/Documents/Tools/wt/scratch/grid/measure.py: 150 ms per send, 4 MB/s upload, 5 sends per 5 s): about
  191 s → 9 s (cached pictures; 13 s with all 186 decoded from local PNGs, the jetson's first run adds their download).

### 10.31 Deleted PSDs archived, not deleted (was B8, 2026-10-22)

- **Symptom**: a card whose PSD was deleted stayed in stats.pkl until some other card changed (`prune_clean_cards`
  ran only when `num_changed > 0`); once pruned, its record sat in old_stats untagged, indistinguishable from history.
- **Root cause**: the prune sat behind the change gate; nothing marked a record as "deleted".
- **Evidence**: 0166948 and f50f0a2 prune on every full run (`_can_prune`: no failed new-name download, truncated or
  empty tree). The owner then asked to archive rather than delete ("to preserve history for potential future features
  or views"): `CardInfo.archived` (plain-dict tag: at, path, blob, commit, renamed_to, backfill), `StatsDatabase.archived()`
  the one read filter, `restore()` for a PSD back, psd_details records of archived blobs kept. A review found a kill between
  the saves after a same-blob restore lost the record (restore popped it, old_stats.pkl was written first); fixed by
  restoring a copy and dropping the tagged copy only after stats.pkl is written (`save()`, `drop_stale_archives`), and by
  `add_history` replacing an equal last version (a kill after an edit doubled history). A second review found: a kill
  after a same-blob move doubled history (the old record's path already followed the card), a kill during a re-parsed
  restore left the card untagged in old_stats only, a `/update_metadata` stub under an archived name was archived over the
  real card, and a blobless record matched any stub at its path. Fixed: `add_history` compares all but the path and keeps
  a tagged copy for `save()` to untag; `_tagged_copy` needs full equality without a blob; `/update_metadata` refuses
  archived names. Also `/pull` (as before this work) could drop a card from both pickles (stats.pkl from the archiving
  side, old_stats.pkl from the other); `update_bot._rescue_merged_cards` now restores it after the merge. A third
  review: a rescued listed card sat untagged (a permanent fake old version), so it is tagged now; another PSD under an
  archived name took the old author (restore needs the tag's path or blob); star moves moved any off-rule card and
  could clobber a CustomDeck key. Tests:
  `tests/test_archive.py`, the archive and kill cases in `tests/test_update_stats.py`.
- **Status**: done 2026-10-22 on branch work/archive-deleted (not yet on main when written). TTSCardMaker e0e26b2f on
  branch work/archived-field (the site build knows the `archived` field; was 1acc2862) lands first, before the first
  pickle push: every re-parsed card carries `archived = None`, so each build would warn of an unknown field.

### 10.32 The pickles, /push and the legacy /update_stats retired (data build step 10, 2026-10-25)

- **Symptom**: after the cutover (2026-10-24 23:02) the bot read the Card sync Action's `data` branch, but the repo
  still carried the frozen `stats.pkl`, `old_stats.pkl`, `aliases.pkl` and `psd_details.json`, the `CARD_SYNC` switch
  (its False branch the rollback), `/push` (a reply saying it was retired), the legacy `/update_stats` parse
  (repo_traverser.py, `card_data.update` with its commits-API lookups and the one-time history cleanup/backfill), the
  legacy `/fonts` cache and every pickle writer.
- **Root cause**: decision 6 of docs/Campaigns/DATA_BUILD_ACTION.md (step 10, "within a day of clean runs"); owner
  ruling 2026-10-25 ~04:00: do it now.
- **Evidence**: branch work/pickles. Deleted: the four root files, commands/repo_traverser.py, commands/card_runner.py
  (bake_lock, the startup temp-PSD sweep), commands/history_backfill.py with its two JSON files (their once-only fixes are
  in the data), `card_db.export_pickles`/`dump_pickle`/`from-pickles`, `card_models.save_pickle`/`StatsDatabase.save`/
  `load`/`rescue_dropped`, query_card's aliases.pkl registry, update_bot's push and /pull rescue, font_check's
  `repo_fonts` cache, card_data's legacy flag, `CardBuild`'s commits API and aliases.pkl reads, `card_edits.ALIASES_MOVED`,
  `card_history.record_edits`/`dedupe`/`commits_of`, the `CardInfo.__module__` pin. Kept (read-only, historical):
  card_db's allow-list unpickler (`load_pickle`, `read_pickles`, `read_cards`), the build's `--seed` from an
  AutoCroissant commit (with the PICKLE-commit recovery, `card_history.bot_pickles`), `card_history refine` (now
  read-only), changelog's `history --pickles`, inspect_card_data.py and diff_stats.py. TTSCardMaker work/pickles: site.yml
  always checks out `data` (no `CARD_DATA` switch) and build_site.py lost its pickle loader and `aliases.pkl`.
- **Status**: built 2026-10-25 on work/pickles in both repos; 46 slash commands. The pickles stay in git history.

### 10.33 The rest of the pickle era and finished tools removed (cleanup, 2026-10-25)

- **Symptom**: after 10.32 the read-only pickle side (10.32's "Kept" list) and several finished one-time tools stayed.
- **Root cause**: owner rulings 2026-10-25 ~06:00-07:00: delete deprecated and dead code, all pickle-era code included.
- **Evidence**: branch work/clean. Removed: card_db's allow-list unpickler (`SeedUnpickler`, `load_pickle`,
  `read_pickles`, `ALLOWED`) and `read_cards`' pickle forms; the build's `--seed` (`_seed_folder`, `_bot_file`,
  `bot_pickles`, `BOT_CLONE`; `--empty` starts new card data instead) with card_history's PICKLE recovery, seed pass
  (`refine`, `collapse`, `normalize`, `misreads`) and `refine` CLI; changelog's `history --pickles`; the diagnostics
  scripts' pickle sides; the rules skill's loadpkl.py; the reminder.pkl conversion; the jetson's fonts cache
  (`refresh_cache`, `FONTS_CACHE`); `discord_archive.py`, `discord_match.py`, `png_recompress.py`, psd_details' backfill
  CLI and txt2_repair's `--check`/`--in-place`; the Discord edit credit (`changelog.CREDIT`, `card_bake.DISCORD`); the
  one-path `*_PATHS` tuples. TTSCardMaker work/clean: card-sync.yml's seed, bootstrap and rollback switches; the card and
  font checks folded into card-guards.yml's check job. Kept: the read-only diagnostics on db/ JSON.
- **Status**: built 2026-10-25 on work/clean in both repos.

### 10.34 Bake bugs: kerning, typed colour, dropped characters, text past the panel (was B12 and plan items, 2026-10-25)

- **Symptom**: (a) Binge Eater's ", 1T" typed after its olive "SPD" printed olive; (b) a whole-ability edit dropped
  what the parser's reading strips (Deepnest's "reroll :3" baked "reroll:3"), and a part edit removing a space before
  punctuation ("+100% Lifesteal ." -> ".") was skipped as redundant; (c) Autopsy Report's appended sentence printed a
  third line under its panel (told, not fitted); (d) B12: Pandamonium's Health is kerned off in its Txt2 story, on in
  TySh, and `story_style_drift` passed it.
- **Root cause**: (a) `edit_styles` gave an insertion the nearest character's fill, the coloured word beside it;
  (b) the single-layer path set the website's text (the parser's reading, `normalize_ability`) as given, and
  `_part_same` compared parts by that rule; (c) no fit rule in the bake (the website's preview shrinks the text);
  (d) the Txt2 kerning (story feature 11: 0 off) is no STORY_MIRROR key, and the engine kerns as TySh says.
- **Evidence**: branch work/bakebugs. (a) text typed between two runs or at a line's end in a line of several colours
  takes `body_fill`; inside a run, that run's. (b) `from_reading` projects the edit over the layer (`project`, as over
  several layers); `_part_same` keeps quotes and spaces. (c) `fit_below`: past the old text onto the design below
  (`ink_beyond`) or off the canvas, the Ability is scaled by 0.94 down to 40% (the preview's `fit`) until it is no lower
  than the old text; a tabbed layer or no fitting size: as before, told (r32: text off the card takes the largest
  size on it no lower than the old text, unless `lift`, 11-08, keeps it on the card printing over no more; r49: a
  stacked box tries each size with its blank rows above its line kept first (in its row), then risen; `lift` stops
  2 px under the text above, a line that rises onto it moves back down, and `inks_over` counts text drawn above too). (d) `story_style_drift` compares kerning on
  characters that end a pair (Photoshop writes a paragraph's first character's TySh kerning off); 220 of 813 PSDs differ
  (196 the template's Health label, 42 Abilities, 10 titles), so the bake does not refuse it: `follow_kerning` sets the
  edited layer's TySh from its story, `whole_redraw` too, and the after-save gate refuses only new drift. Measured over
  the 57 drifted titles and Abilities: 4 drew closer to their pixels (Soul Sanctum IoU 0.67 -> 0.995, Colosseum of Fools
  0.55 -> 0.98), none worse; an edit on them spliced instead of redrawn whole (17.3% and 7.7% bad -> 0.3% and 0.6%).
  Proof bakes (`PSD_DIRTY_VERIFY=1`, base vs branch): 11 other cards byte-identical (Mini Doomer's title too), The Hive
  keeps its trailing blank, Frostmourne's off-canvas line fitted at 88%.
- **Status**: built 2026-10-25 on work/bakebugs. (a) narrowed 2026-11-22: a line whose commonest colour holds
  `LINE_INK` (75% of 15+ letters) gives typed text that colour, else `body_fill` (Toriel's purple last line took its pink;
  52 lines on 42 cards; Binge Eater's 54% line unchanged); the mock-up's `bakeInk` mirrors it. Colours count by 8-bit
  value (`_hex`, the mock-up's): Yin Yarn's tan, stored as float variants, held 61% by exact fill and 85% seen.
  Widened 2026-12-28: a word typed after "+4 DEF" sits after its space, which is mostly the plain run's, so it counted as
  typed inside that run and took the blue (61 of 131 such places, 49 cards: Stalwart Shell, Kel, Frog); the line's own
  colour now, where it has one. The mock-up reads the layer's own runs, blanks too (`layerInk`), not cards.json `ink`.
  First build rejected: psd_details' `_runs` joins a blank with a run of its own to the word before, so the mock-up
  called "+1 DEF| +1.5 ATK" typed inside the blue (Shield of the Guilty; 8 cards got worse); after an accent word it
  takes the body's there now, as before. And "cabbage" made "cabbages" lost the word's colour: letters typed onto a
  word (`TYPED_ON`) take it, bake and mock-up. Left: a line with no colour of its own whose space is the coloured
  word's (Mom's Knife) bakes the word's, the mock-up shows the body's (exact only with the blanks' runs in the record).

### 10.35 The ring badge rollout: lessons (2026-11-04/05)

- **Symptom**: (a) a review workflow of the ring design dropped an owner pick (the thin outer arcs for starts more than
  a lap below zero) without asking; (b) `git write-tree` in the batch replay stops on the partial clone; (c) array loops
  written for bash went wrong in the Mac's zsh; (d) batch 1's push took 22 minutes; (e) a local
  `card_guards check` judged badge widths otherwise than the Action; (f) Koro-Sensei's re-lay was refused: the fork
  broke its lines unlike Photoshop.
- **Root cause**: (a) the review weighed the pick as one option among its own; (b) the index read from origin/main
  holds blobs only the remote has (Card sync's commits), and write-tree checks every object; (c) zsh arrays start at
  1, bash's at 0; (d) pushes are upload-bound (1.2-1.3 GB a batch); (e) `check` reads the icon font's earlier
  versions only with `--repo` (`if jobs and repository`); (f) Photoshop on the dev Mac drew it with Apple's Futura,
  wider than MDW/Fonts' Futura-Bold, until MDW's was installed.
- **Evidence**: (a) owner ruling 2026-11-04 evening: the arcs replaced by a thinner band with up to 2 inner lap rings
  (`RING_DEEP_IN`, `RING_LAPS`, TC 0ade8c3d); (b) `~/Documents/Tools/wt/scratch/ring-sweep-final/reparent.py`
  (`write-tree --missing-ok`); (c) its `batch_push.sh` and `chain.sh` are bash; (d) `go/b1/`: the check done 23:43,
  the push of 1.23 GB (1,228,532,202 bytes) done 00:05; batches 2 and 3 (1.27 GB each) about 6 minutes each
  (`go/b2/`, `go/b3/`: push.log 00:18-00:24, 00:36-00:42); (e) commands/card_guards.py `check`; goday-r1-1 in the
  round-4 plan (`opt-round4/plan.json` `go_day`, cited by `opt-1104/round2-plan.json`'s `batch_procedure`; both deleted 12-09); (f) `scratch/futura-research/`, `ring-sweep-final/owner-cards.md`; Koro-Sensei
  landed in batch 7 (TC e43b7f3c) once MDW's Futura-Bold was installed (with it: Lucida Grande Bold, Rockwell Bold,
  Elephant Italic, Myriad Arabic and Roboto Black).
- **Design reversals the same days** (owner): the ring beside the pill (website only, TC 675e4bda, about 1.3 em)
  became design B, the ring as the pill's round left end (0ade8c3d); the ring's soft green glow when ready went
  (card strokes and shadows traced it into a lump; no cue replaces it), and its number is green only when ready, red
  below zero, else light grey (it read like a cost coin); Changa One labels became Roboto
  Black; the trigger orange stayed as it was (a darker `#cc7614` was tried and dropped before the font landed: this
  library's 498cbb5, back in 57604ea).
- **Status**: rules since: an owner pick is never dropped without asking; plumbing on the partial clone uses
  `--missing-ok`; array loops run under bash (`bash -c` from zsh); plan 6-22 minutes per 1.2-1.3 GB pushed (batch 1
  22, batches 2 and 3 about 6); a local guards check always passes `--repo MichaelJSr/TTSCardMaker`. The guards render
  with `PSD_TOOLS_FONT_DIRS` = MDW/Fonts, so they need no installed fonts; Photoshop fixes on this Mac need MDW's faces
  installed (Koro-Sensei). Procedure: ttscardmaker-companion §1.10.

### 10.36 macOS segfault: FreeType's HarfBuzz bound to uharfbuzz's (2026-11-10)

- **Symptom**: a guards run on fewer than 8 cards (unpooled) died with rc 139 in libfreetype's
  `hb_collect_glyphs_context_t::recurse` (the autohinter's coverage pass, the fork's light hinting, on stoogedings'
  chained-context lookups).
- **Root cause**: freetype-py's libfreetype (FreeType 2.13.2 with its own older HarfBuzz) and uharfbuzz's
  `_harfbuzz.abi3.so` export five weak C++ symbols of the same name (`*::dispatch_recurse_func<...>`,
  `hb_buffer_t::_cluster_group_func`). dyld binds weak symbols to the first unhidden image that defines them:
  uharfbuzz, an extension (global), loaded first (fontTools' first `name`/`glyf` read imports it through otBase)
  takes FreeType's calls. ctypes loads libfreetype RTLD_LOCAL (hidden), so FreeType first keeps both to their own.
- **Evidence**: `DYLD_PRINT_BINDINGS` (libfreetype binds to `_harfbuzz.abi3.so` only when uharfbuzz loads first);
  a scratch proof run on the fork: macos-latest rc 139, ubuntu x64 and arm64 rc 0 in every order (`LD_DEBUG`: each
  library binds to itself); the jetson the same. macOS only.
- **Status**: fixed: `import freetype` first in font_check.py and psd_edit.py (every font reader imports one;
  `tests/test_font_check.py::test_freetype_loads_before_harfbuzz`). Not taken: skipping the autohinter (changes every
  raster), `sys.setdlopenflags(RTLD_LOCAL)` around uharfbuzz (process-wide flags, same first-import problem).

