# autocroissant-architecture-contract: data-flows

Part of `autocroissant-architecture-contract`; index and scope: `../SKILL.md`.

## Data-flow diagrams

### (a) A slash command, end to end

```
Discord user runs /query
      |
      v  (event loop, discord.py)
tree dispatch -> async wrapper slash_query_name (main.py:301-304)
      |   await query_name(...)        # query_name was rebound: to_thread(query_name), main.py:294
      v
asyncio.to_thread -> WORKER THREAD runs sync query_name()
      |   does the work; never awaits; never sends
      |   queue_message(interaction, ...) / queue_file(...)      # appends to dispatch_queue
      v
dispatch_queue (deque, utils.py:23)
      |
      |   ... and dispatch_wake.set(): call_soon_threadsafe wakes the loop
      v  (at once, back on the event loop; 1 s poll if a wake were missed)
process_dispatch_queue (main.py:799) -> the channel's lane
      |- interaction.response.send_message(**kw)     if response not yet done
      |- interaction.followup.send(**kw)             if already responded/deferred
      '- client.get_channel(channel_id).send(**kw)   on HTTPException/AttributeError
      |                                              (token expired, or fake interaction;
      v                                               NOTE: drops `ephemeral` — weak point 3)
Discord
```

### (b) The card data build (TTSCardMaker's Card sync Action, on the runner)

```
card push / website edit / schedule / an admin's dispatch
      v
card-sync.yml: python -m commands.card_data (this repo's builder, checked out sparse: card_data.SPARSE_FILES)
      |  db/ before (the data branch), the tree and index from git (GitBuild: ls-tree, log --raw; no commits API)
      |  changed PSDs only (new, moved, another blob, an older PARSER_VERSION, cards, full): blobs from the clone, else
      |    range reads or REST within the budget; one open for PSDParser.parse and psd_details.gather; one bad PSD fails
      |    its card only
      |  authors, Card Edits.json, duplicates, created dates, the archive (dated from git), versions (card_history)
      |  changelog events, gates G1-G6 (a refusal commits nothing)
      v
db/ JSON (stats.json, old_stats.json, psd_details.json, manifest.json, changelog/) -> one commit on the data branch;
the site build dispatched; the posts; the bake and the TTS save on main
```

Design and stages: docs/Campaigns/DATA_BUILD_ACTION.md §6-§7. Until 2026-10-25 the jetson ran a "legacy mode" of the same
traversal inside `/update_stats` and saved the pickles (`card_data.update`, repo_traverser.py): gone at step 10.

### (b2) `/update_stats` (the bot's sync)

```
/update_stats  (wrapper: with force_update or cards, admins only; then defers)
      v
WORKER THREAD: card_sync.update()
      |  force_update / cards: POST actions/workflows/card-sync.yml/dispatches (ACTIONS_TOKEN), then GET the run every
      |    15 s (state edited into the reply, queue_edit), 30 min at most; a cancelled run: dispatched once more or said
      v
card_sync.sync()  (one at a time: _sync_lock)
      |  card_db.sync(card_data/): GET commits/data with If-None-Match (304: free, nothing else) -> new commit:
      |    raw db/manifest.json, then only the files whose sha256 differ, checked and parsed before any is written,
      |    each replaced atomically, manifest and sync.json last
      |  new commit: card_db.read_db -> stats_db.stats / old_stats swapped whole (readers hold the old dict or the new)
      v
the reply (say), then queue_command(refresh_history), queue_command(_refresh_cards: populate_files, prep_dataframes,
      then queue_command(sync_changed_emojis) over that tree)
```

Nothing parses and nothing is written but `card_data/` (gitignored). Startup (`init_psd`: `card_sync.load_local`, then
`sync`) loads `card_data/` first and syncs once; card commands queue the same sync on use (at most every 2 minutes,
`card_sync.on_use`).

### (c) A reminder firing (slash_registry + FakeInteraction), as of 2026-10-19

```
process_reminders 1 s tick (main.py:751-753) -> queue_command(check_reminder)
      v  the woken command loop (main.py:775)
check_reminder() in a worker thread (analytics.py:956)
      |  _check_lock non-blocking acquire (overlapping pass -> return) ; then under _lock:
      |  for each due reminder that is on and has no problem -> _process_due -> _fire (analytics.py:885):
      |- channel gone? (_channel_missing: bot ready AND get_channel is None) -> skip, log
      |- fake = make_fake_interaction(channel, guild); fake.user = _ReminderUser(creator_id)
      |         (legacy reminder without creator: fake.user stays the bot's FakeUser)
      |- msg?     queue_message(fake, chunk) per chunk
      '- command? resolve_command(stored text): shlex-split, slash_registry.get(name),
                  bind name:value options against the callback's signature and convert them
                  -> queue_command(_run_reminder_command, callback, fake, values, id, name)
                        |
                        v  at once: run_command (main.py:672) -> coroutine passthrough
                  _run_reminder_command awaits callback(fake, **values) on the event loop;
                  the callback runs lacks_admin(fake) as the CREATOR (invariant 9), then awaits
                  its to_thread'd worker exactly like a real invocation. Exceptions are reported
                  in the channel ("⚠ Reminder <id>: /<name> failed ...").
      then: repeating -> when = next_run(when, frequency, now) (one jump, no replay);
            one-shot delivered -> removed; one-shot whose channel is gone -> retry in 1 h;
            any change -> save_reminders() (reminder.json: temp file + fsync + rename)
      an off reminder (`enabled: false`) or one with a `problem` is skipped: no fire, no reschedule
```

**FakeInteraction (utils.py:140-207) — what and why.** Both send-queues store
`(interaction, kwargs)` and the drain loops call interaction methods on them. A reminder fires with
no real interaction — no token, no response object. `make_fake_interaction(channel_id, guild_id)`
builds an object with just enough surface (`response.is_done/send_message/defer`, `followup.send`,
`edit_original_response`, `user`, `channel_id`) so worker code written against real interactions runs
unmodified. Its default `user` is a FakeUser with the bot's own id (1011264680683110433); reminders
replace it with `_ReminderUser` (invariant 9), which also carries `name`, `display_name`, `mention`
and `bot=False`. Its delivery trick is deliberate: `FakeResponse.send_message` doesn't send — it
**re-queues** the kwargs via `queue_any` with a bare `discord.Object` carrying only `channel_id`
(utils.py:165-171). When the dispatch loop pops that Object, `interaction.response` raises
`AttributeError`, which lands in the fallback branch → `client.get_channel(channel_id).send(...)` —
the one send that needs no interaction. FakeInteraction rides the error path **by design**; do not
"clean up" the dispatch loop's `AttributeError` handling without rerouting reminders first.

### (d) Card timelines (by hand on the Mac; 2026-11-13..19; the tools on branch `archive/card-timelines` since 2026-12-25)

```
the Discord archive + the first repo's store (~/Documents/Tools/firstrepo.git; both outside every repo)
      v
commands/discord_match, discord_verdicts, discord_chain, discord_morgue -> discord_preview build, check
      (owner answers: scripts/apply_rulings.py; the Morgue's labels and repeat pictures: owner.json morgue_list)
      v
scripts/history_branch.py --push -> TTSCardMaker's orphan `history` branch (per card: pictures + timeline.json; _morgue/)
      v
site.yml's build (HISTORY_DIR = that branch's checkout); pictures load from raw.githubusercontent at the branch's commit
```

Created dates go in by hand as commits to TTSCardMaker's `site/Card Creation Dates.json` (bb87cb30, 86d446ea:
Pacific days, 2026-11-17). No workflow and no bot module takes part. Design and status: docs/Future/CARD_TIMELINE.md.
