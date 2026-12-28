# autocroissant-architecture-contract: known-weak-points

Part of `autocroissant-architecture-contract`; index and scope: `../SKILL.md`.

## Known-weak points, stated plainly

No sugarcoating. Each verified 2026-07-11; items 4, 5, 8 and 9 updated or added 2026-10-19; item 5
updated and line numbers re-checked 2026-10-20; items 1, 7, 8 updated and 10-11 added after that day's
optimization pass.

1. **(Fixed 2026-10-20) `main.py` used to define two function names twice.** The second `slash_set_ratio`
   (the `/set_repo` handler) became `slash_set_repo` (both commands deleted 2026-11-12), and the second
   `slash_delete_song` (`/delete_all_music`) is `slash_delete_all_music`. Registration never depended on the names (`@tree.command` captures each
   function at `def` time and `slash_registry` keys on `cmd.name`); `tests/test_robustness.py` asserts every
   top-level def is unique. Changing `name=` is still not safe (invariant 4). Archaeology Entry 10.25.
2. **`shuffle(music_queue)` shuffles a deque** (music_player.py:321; `music_queue` is a `deque`,
   music_player.py:32). `random.shuffle` does indexed swaps and deque middle-indexing is O(n), so the
   shuffle is O(n²)-ish. Correct, and fine at hobby-scale queue lengths; would hurt at tens of
   thousands of entries. Not worth fixing until it is.
3. **The dispatch fallback drops `ephemeral`** (main.py:699, in `_fallback_send`: `kwargs.pop("ephemeral", None)`
   before `channel.send`). A reply the user expected to be private — e.g. an ephemeral
   reply — posts publicly to the channel if the send lands in the fallback path (token
   expired, or any FakeInteraction send). `channel.send` simply has no ephemeral concept.
4. **(Fixed 2026-10-19) Remote traversal used to leak temp files.** Each downloaded temp file is now
   removed right after parsing (`_release` in card_data; `_download` removes its own on a failed write). The bot parses
   no PSD since 2026-10-25 (the startup sweep, `sweep_temp_psds`, went with it). Kept here as a pointer: archaeology
   Entry 10.2.
5. **(Retired 2026-10-20) Local mode's change signal did not match the stored data.** The local-mode PATH
   bug (removeprefix, 2025-12-02 → 2026-10-19) was fixed with `relpath` (story:
   **autocroissant-failure-archaeology** Entry 1). What remained: with `use_local_timestamp:True` (the
   default) local mode compared file mtimes with timestamps that came from GitHub commit dates, and every
   clone's mtimes are newer (813/813 on 2026-10-19), so a default local run archived every card into
   old_stats.pkl (docs/BUGS_AND_IMPROVEMENTS.md B6). The default became remote on 2026-10-20 and the same day local
   mode was archived: `/update_stats` and `update_stats()` no longer take `use_local_repo` /
   `use_local_timestamp`, the traversal lives on branch `archive/local-update-stats` (not in main, so the bot
   can't import it), and stored reminders naming them fail binding (the dropping shim was removed 2026-10-25). Revive it only
   after fixing the change signal.
6. **(Gone 2026-10-25) Pickles-as-database implications** — see "Why the card data is JSON" in `orientation.md`; the card data's gates live in the
   build (DATA_BUILD_ACTION.md §13) and its review in **autocroissant-change-control**.
7. **`/pull` blocks the event loop.** `git_pull` is `async def` running blocking GitPython network
   calls directly on the loop (update_bot.py:30; `to_thread` passes coroutine functions through,
   utils.py:115-117). For `/update` and `/restart_bot` that's fine — the queues are stopped and the
   process is about to be replaced — but `/pull` (main.py:227-234) does NOT stop the queues, so all
   sends and heartbeats stall for the duration of the fetch/merge. Deliberate simplicity; know it's
   why the bot "freezes" briefly during a pull. Since 2026-10-20 each git network call has
   `kill_after_timeout=NET_TIMEOUT` (120 s, update_bot.py:6), so a stalled fetch or push ends; since 2026-10-21
   git runs non-interactively (`_git()`/`_repo()` set `repo_history.batch_overrides`: GIT_TERMINAL_PROMPT=0, ssh
   BatchMode), so a host-key or credential prompt fails instead of hanging.
8. **(Fixed 2026-10-20) The dispatch and edit loops used to die for good** (was B5). Each drained item now
   runs in its own `try` that logs one line (`Dispatch: dropped a message for channel N: ...`); the
   fallback (`_fallback_send`) rewinds files, and skips a channel `client.get_channel` can't find (logged);
   content over 2,000 characters is split with `split_long_message` before sending (edits keep the first
   chunk and post the rest). `run_command` logs a failed queued function with its name and traceback.
   Archaeology Entry 10.22.
9. **Icon names are a cross-repo contract.** The parser (`ICON_FONT_PREFIX`, `ICON_MANIFEST_PATH`,
   `IconVocabulary`), the emoji names (`type_emojis.emoji_name`) and the website all derive names from
   TTSCardMaker's `Types/` file stems and the stoogedings manifest. Since 2026-10-20 the parser accepts
   exactly the font's spellings; emoji names and the website still normalize differently. Renaming or
   deleting an icon PNG breaks things on both sides without an error, because the manifest keeps the old
   entry (ttscardmaker-companion §1.6-1.7; docs/BUGS_AND_IMPROVEMENTS.md C13).
10. **The queue tick was most of a reply's latency** until 2026-10-21 (measured 2026-10-20, Mac:
   `queue_message` to send 502 ms mean, p95 966 ms, against 3.9 ms of /query work), and a search sent one
   message per result (85 per /query_ability on average, max 763) through the single dispatch loop. The
   drains ticked every 0.1 s from 2026-10-21 and wake on enqueue since 2026-10-25 (B-1; reminders keep a 1 s
   heartbeat). Simulated with the real loops on the Mac (`~/Documents/Tools/wt/scratch/opt/bot/instant/`): reply hop
   50 ms mean / 95 ms p95 before, 0.4-1.0 ms / 1-3 ms after; the four loops' idle CPU 1.67 → 0.54 ms/s. /query_ability
   listed name and image link 10 per message from 2026-10-21 until the owner reverted it on 2026-10-23
   (Discord previews only a few images per message): it sent one message per card again, the image URL alone.
   Since 2026-10-25 (branch work/grid) two or more cards come as grid images (commands/card_grid.py: 20
   numbered cards per JPEG, each with its list of names linking to /c/<slug>/, one message per grid; one card is still
   its image link): 'damage' 188 sends → 10. The pictures are downloaded once per PNG blob into `card_images/`
   (gitignored; since 2026-11-13 the website's 360 px AVIF thumb named by the blob, else the raw PNG, cached only from
   a commit-pinned link, a branch link's CDN can lag), 4 at a time, in the query's worker thread (archaeology 10.30; `docs/Finished/optimization-pass-2026-10-20/profile.md` items 1-2).
11. **(Gone 2026-10-25) Pickle saves.** The bot writes no card data; its copy in `card_data/` is replaced file by file
   atomically by `card_db.sync` (temp file, fsync, `os.replace`; the manifest and `sync.json` last, so a cut-off sync
   is reloaded whole by the next; archaeology 10.29 for the pickle era).
