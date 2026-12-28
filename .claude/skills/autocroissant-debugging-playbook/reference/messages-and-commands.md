# autocroissant-debugging-playbook: messages-and-commands

Part of `autocroissant-debugging-playbook`; index and scope: `../SKILL.md`.

## 2. "Message never arrived / bot said nothing" (Discord API quirks - second costliest class)

The dispatch chain (main.py:786-929: `_fallback_send` :786, `_dispatch` :801, which also turns a `links` kwarg into
link buttons; `_edit` :818-834), drained the moment it is queued (1 s fallback poll):

```
worker thread --queue_message/queue_file--> dispatch_queue --loop-->
  0. content over 2,000 chars: split (split_long_message) and requeued at the front, files on the last chunk
  1. interaction.response.send_message(...)      if response not yet done
  2. else interaction.followup.send(...)
  3. on HTTPException/AttributeError: _fallback_send
       drop the 'ephemeral' flag, rewind files
       client.get_channel(interaction.channel_id).send(...)   <- plain channel message
       (channel None -> "Dropped a message: channel N not found")
  any other error, or one raised in 3 -> "Dispatch: dropped a message for channel N: <error>"; the loop goes on
```

The edit chain (`process_edit_queue`/`_edit`) tries `interaction.edit_original_response(...)` (over-long
content: first chunk edited, the rest queued as new messages after it, ephemeral if the original is); on the
same exceptions it falls back to `_fallback_send` - i.e. a NEW message instead of an edit; if that finds no
channel, the rest is dropped too. Failures log "Edit: dropped a message ...".
Since 2026-10-20 (B5 fixed) one bad message can no longer stop either loop.

Two Discord facts drive most of this: interaction tokens expire after 15 minutes (Discord-documented),
after which responses/followups/edits raise HTTPException; and fallback channel sends are ordinary
messages with no reply linkage, no ephemeral support.

| Symptom | First check | Likely cause | Discriminating experiment | Fix / pointer |
|---|---|---|---|---|
| Bot says nothing, no error visible anywhere | Is the process alive? Then stdout for `Unhandled exception in internal background task` | Dispatch loop crashed, or all loops were deliberately stopped | Run a trivial command like `/help`: reply -> dispatch alive, your problem is worker-side; no reply -> loops dead | `/restart_bot` (works with dead loops: it replies via `interaction.response` directly and exec-restarts, main.py:167-175; note it has NO permission check) |
| Bot mute right after a failed `/update` | Is the running code older than 2026-12-25? | Until then `/update` stopped all five loops before its git work and nothing restarted them on a failure | Those builds alone: since 2026-12-25 `/update` never stops them, so a failed pull leaves the bot answering | `/restart_bot` |
| Reply arrived as a plain message; the slash command shows "The application did not respond" | How long did the worker run? | Work exceeded 15 min -> token expired -> fallback path 3 | Expected: reply content still arrives, unattached; the "did not respond" banner is cosmetic | Working as designed. Long jobs (`force_update` update_stats, big exports) always end like this |
| An ephemeral ("only you") reply became public or seems lost | Was the interaction old/expired? | Fallback pops `ephemeral` (main.py:872) - ephemeral cannot survive the channel.send fallback | Same reply within 15 min is ephemeral; after, it is public | Known weak point (listed in **autocroissant-architecture-contract**); don't rely on ephemeral for slow commands |
| Progress "edits" arrive as a stream of new messages | Which interaction were they attached to? | Edit-queue fallback sends new messages (`_edit`, main.py:818-834). Progress user: `/update_stats force_update` or `cards:` following its dispatched Card sync run (`card_sync.follow`: the run's state edited into the reply when it changes, looked at every `POLL_SECONDS` = 15 s for up to `WAIT_MINUTES` = 30, edits only in the first `EDIT_MINUTES` = 14, card_sync.py:43-47); the bot itself re-parses nothing since 2026-10-25 | Starts as edits, degrades to sends at the 15-min mark | Cosmetic; ignore |
| Nothing sent AND stdout shows a Python traceback | Read the traceback (often logged late as "Task exception was never retrieved") | The worker crashed before queueing; `queue_*` never raise (they just append, utils.py:36-60), so anything queued BEFORE the crash still arrives | Partial output followed by silence = mid-worker crash | Fix the worker bug; file the story in **autocroissant-failure-archaeology** |
| One message missing, the rest fine | stdout: `Dispatch: dropped a message for channel N: ...` or `Dropped a message: channel N not found` | That send failed twice (e.g. Forbidden: no Send Messages; deleted channel; bad kwargs). Before 2026-10-20 this killed the loop (B5, archaeology 10.22) | The log line names the channel and error | Fix permissions or the sender; nothing to restart |
| Reminder fired but message missing | Reminder messages ALWAYS deliver via fallback path 3 (FakeInteraction -> plain Object -> AttributeError by design, utils.py:124-191) | Since 2026-10-19 the scheduler skips channels the bot can't see (`_channel_missing`), so a deleted channel no longer kills the loop through reminders; stdout shows "Reminder <id>: channel <id> not found (deleted or no access); skipped." | Check stdout for that line, or for a `Dispatch: dropped a message` line | Remove the stale reminder (`/reminders`, `/remove_reminder`) |

Silent-loss modes, summarized: (1) `queue_*` functions never raise to callers - a full deque with no
drainer is indistinguishable from success at the call site; (2) the three loops are stopped by
`/restart_bot`, `/stop_bot`, and `/update` (main.py:170-173, 183-186, 225-228 as of 2026-10-23) - a failed update
leaves them stopped; (3) a crashed loop stays crashed until a reconnect revives it (since 2026-10-21 a repeat
`on_ready` after a failed RESUME restarts every loop whose task failed: look for `Reconnected: inits skipped, revived
<loops>`) or the process restarts; loops stopped on purpose stay stopped; (4) ephemeral flags are
dropped in fallback. The discriminating experiment is always the same: compare bot stdout (worker
prints, tracebacks, loop-crash lines) against what reached Discord.

---

## 3. "Slash command missing / stale / duplicated in Discord"

Sync model: `on_ready` copies global commands to each guild and syncs per guild
(main.py:102-128; a reconnect syncs only guilds not synced yet) and prints `Synced commands to guild: <name> (<id>)` per guild plus
`Registered N slash commands for reminder system.` (47 since 2026-10-25: five Discord edit commands retired; 52 from 2026-10-21; built from `tree.get_commands()` at main.py:130-132, including
`/sync_emojis` - a quick sanity number). There is NO `on_guild_join` handler. Full ops detail: **autocroissant-run-and-operate**.

| Symptom | First check | Likely cause | Discriminating experiment | Fix / pointer |
|---|---|---|---|---|
| New/changed command not in Discord after deploying code | Did the bot process restart since the code change? | Registration happens at import time; sync at on_ready | stdout has the "Synced commands to guild" lines with a fresh timestamp? | Restart the bot; per-guild sync applies within seconds |
| Command missing in ONE server only | Was the bot added to that guild after the last restart? | No on_guild_join -> new guilds get no sync until restart | Works in old guilds, missing in the new one | Restart, or `/sync_global` (admin) which also re-syncs every guild (commands/management.py:84-97) |
| Every command listed TWICE | Client shows two entries per name | Commands registered in both global and guild scope | `/sync_global` clears the global set then re-syncs guilds (management.py:87-94) | Run `/sync_global`; expect "Commands synced globally and to N guilds." |
| Stale parameter list / description in the client | Try in a different client (mobile vs desktop) | Discord client-side cache | Fresh client shows the new schema | Ctrl+R (desktop client reload); guild syncs are near-immediate, global scope can take up to ~1 hour (Discord-documented) |
| `CommandAlreadyRegistered` on startup | The failing command NAME in the traceback | Two `@tree.command` decorators with the same `name=` | - | Rename one; add-a-command checklist: **autocroissant-change-control** |
| "Were the duplicate functions in main.py the bug?" | No, and they are gone | C5: the second `slash_set_ratio` (/set_repo) and `slash_delete_song` (/delete_all_music) were renamed `slash_set_repo` / `slash_delete_all_music` on 2026-10-20; registration never depended on the def names | - | - |

---

## 4. "Command seems to hang"

Nothing in this bot blocks the event loop by design: slash handlers `await` workers wrapped by
`to_thread`, and all sends go through the queue loops. "Hangs" are therefore one of four
things:

| Symptom | First check | Likely cause | Discriminating experiment | Fix / pointer |
|---|---|---|---|---|
| `/update_stats` "hung" | Is it following a dispatched run (force_update or cards)? It edits the state into the reply ("waiting for its turn", "running: Build") | A dispatched Card sync run is followed for 30 minutes at most (a full re-parse continues over the next runs); a plain sync is one request | The Action's run page | Wait; the reply ends with the run's link either way. The bot itself parses nothing (the legacy parse, which took minutes, went 2026-10-25) |
| Every command mute | `/help` test from section 2 | Queue loops stopped/crashed - all dispatch shares them | See section 2 | `/restart_bot` |
| (branch `archive/ai-generation` only; main has no /ai) `/ai` says "Request queued. You'll be notified when generation starts." forever | `/ai_queue` - is the queue only ever growing? | The `in_progress` flag (diffusion.py:127) is wedged True. `diffusion()` sets it at diffusion.py:683 and clears it at :782 with NO try/finally - any exception mid-generation (OOM, bad image URL, NoneType pipeline) wedges it permanently. (`init_pipeline` DOES clear it in a finally, diffusion.py:255) | stdout has a generation traceback from the first failed request; every later `/ai` only queues | `/restart_bot`. Only one generation runs at a time by design; a try/finally is an open candidate fix - route via **autocroissant-change-control** |
| Music download "hung" | stdout for a yt-dlp traceback | Downloads run on a dedicated 2-worker pool (music_player.py:35); two stuck downloads block the third | "Downloading: url" arrived but no "Queued song:" - the completion hook only fires on finish (music_player.py:268-269) | Section 6; update yt-dlp first |

---
