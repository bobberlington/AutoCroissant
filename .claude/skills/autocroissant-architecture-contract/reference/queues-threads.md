# autocroissant-architecture-contract: queues-threads

Part of `autocroissant-architecture-contract`; index and scope: `../SKILL.md`.

## The queue trio (this skill owns this detail)

| Queue (utils.py:23-25) | Entry shape | Filled by | Drained by | What draining does |
|---|---|---|---|---|
| `command_queue` | `((args, kwargs), func)` | `queue_command(func, *a, **kw)` (utils.py:90) | `process_command_queue` (`_drain_commands`, main.py:763-777) | `create_task(run_command(...))` per entry — each func runs in a worker thread of asyncio's default pool (threads are reused: 2 alive at idle, measured 2026-10-20), or in a given threadpool (see below) |
| `dispatch_queue` | `(interaction, send_kwargs)` | `queue_message` (utils.py:72), `queue_file` (utils.py:78), `queue_any` (utils.py:66) | `process_dispatch_queue` (`_drain_dispatch`, main.py:786-801: one ordered lane task per channel, `_drain_lane`; `_dispatch` 711-724, which also turns a `links` kwarg into link buttons) | Sends via fallback chain: `interaction.response.send_message` → `interaction.followup.send` → `client.get_channel(channel_id).send` |
| `edit_queue` | `(interaction, edit_kwargs)` | `queue_edit` (utils.py:84) | `process_edit_queue` (`_drain_edits`, main.py:826-838; `_edit` 727-743) | `interaction.edit_original_response`, falling back to a fresh `channel.send` |

Mechanics you must know:

- **Wake-ups (B-1, 2026-10-25).** Each deque has a `Wake` (utils.py:32-60: `command_wake`, `dispatch_wake`,
  `edit_wake`); every `queue_*` appends, then calls `wake.set()`, which does `loop.call_soon_threadsafe(event.set)`, so a
  worker thread wakes the loop without touching it (skipped while the event is already set, so a burst costs one wake).
  Each loop is `@tasks.loop(seconds=0)`: drain, then `await wake.wait()`, which returns on the wake or after `FALLBACK`
  (1 s, utils.py:29) and clears the event before the next drain, so an item queued during a drain wakes the next wait.
  A missed wake-up is only slower (the 1 s poll), never lost. Code that appends to a deque directly must call its
  wake too (`_edit` queues its extra chunks with `queue_any`). `_stop_loops()` (main.py:846) stops the five loops and
  sets the three wakes, so a waiting drain ends at once (as with the old tick, a drain already between iterations runs once more). The `Wake` binds to the loop of its
  first `wait()` (a new loop, as in each test's `asyncio.run`, gets a new Event); before that, `set()` does nothing.
  Order within a queue and rate-limit handling are unchanged. Tests drain by calling `_drain_*` directly.
- **`to_thread(func)`** (utils.py:113-122) wraps a sync function so awaiting it runs it in a thread via
  `asyncio.to_thread`. Critical subtlety: if `func` is already a coroutine function it is returned
  **unchanged** (utils.py:115-117). This passthrough is what lets `run_command` (main.py:672-680) execute
  both sync workers and the async slash callbacks stored in `slash_registry` with one code path.
- **`to_threadpool(func, executor)`** (utils.py:125-134) is the bounded variant. `run_command` routes to
  it when the queued kwargs contain `executor` (main.py:675-676) — so **`executor` is a reserved kwarg
  name** for anything sent through `queue_command`; a worker function with its own `executor` parameter
  would have it silently popped. Sole current user: music downloads, capped at a 2-worker
  `ThreadPoolExecutor` (music_player.py:35, used at music_player.py:265 and 278) so a playlist can't
  spawn unbounded yt-dlp threads.
- **Queued commands run concurrently** (one `create_task` + thread per entry), so two workers that must not overlap
  need their own lock: card_sync's `_sync_lock` (one sync at a time) and `_run_lock` (one followed Card sync run), the
  reminders' `_check_lock`. The bot never bakes or parses PSDs: card-sync.yml is the one runner (`/bake_cards` retired
  2026-10-25; the bot's own /update_stats parse and its `bake_lock` went at step 10).
- Plain `deque` + append/popleft is safe here without locks because CPython deque append/popleft are
  atomic, producers are threads, and the only consumer is the event loop.
- The `async def slash_*` wrappers in main.py ARE allowed to await Discord directly (`defer()`,
  permission denials) — they run on the event loop. The queue discipline binds the **sync worker
  functions** in `commands/*.py`.
- **Sanctioned async workers** (they run ON the event loop because `to_thread` passes them through):
  `commands/update_bot.py` (invariant 3), parts of `management.py`, and since 2026-10-19
  `commands/type_emojis.py`; since 2026-11-09 `commands/forum_votes.py` (the proposal forum: tags, reactions, the
  day-6 ping and the day-7 close awaited in order on the loop, its JSON written with `asyncio.to_thread`; one pass at a
  time under an asyncio Lock). `sync_type_emojis` awaits Discord's application-emoji API directly
  (`client.fetch_application_emojis`, `create_application_emoji`, `emoji.delete`) and pushes its
  blocking work — the GitHub listing and every image download/resize — into threads with
  `asyncio.to_thread`. Its user-facing report still goes through `queue_message`. Copy that split if
  you write another async worker: await only cheap Discord calls on the loop, thread everything else.
- **The /reminders panel answers directly** (2026-10-24, `commands/reminder_panel.py`): a View, a
  modal and `edit_message` need the live interaction, so its callbacks call `interaction.response.*` themselves
  (3 s to answer) and run every read or change of the reminders in a thread (`to_thread(snapshot | set_enabled |
  delete | reschedule | create)`: `_lock` may be held by a scheduler pass). Rights are checked in analytics.py under
  the lock, not only by the disabled buttons. Views are built on the loop, never in a worker thread. The proposal
  forum's open posts are merged in ON THE LOOP (`forum_votes.upcoming`: its records are the loop's; never the file),
  read-only, soonest first with the reminders (2026-11-10).

### WHY this design (the load-bearing reasons)

1. **Thread safety.** discord.py's client and event loop are not thread-safe. A worker thread that
   calls `interaction.response.send_message(...)` gets a coroutine object it cannot await — the message
   silently never sends — and any attempt to drive the loop from the thread risks corrupting it. The
   queues mean worker code never needs the loop at all.
2. **Centralized fallbacks survive interaction-token expiry.** Discord interaction tokens die after
   15 minutes. Long jobs (full `/update_stats` sweep, playlist download) outlive them.
   The dispatch loop's chain — `response.send_message` if not yet responded, else `followup.send`, and
   on `HTTPException`/`AttributeError` a raw `channel.send` (`_fallback_send`, main.py:697-708) — means a late result
   degrades to a plain channel message instead of vanishing. Every send written as `queue_*` gets this
   for free; every send written by hand does not.
3. **Serialization + self-throttling.** One drain point per queue (woken on enqueue since 2026-10-25; every 0.1 s
   from 2026-10-21, 1 s before) keeps each queue's order; discord.py's own rate-limit handling covers the rest without
   explicit rate-limit code. Cost since the wake-ups: about 1 ms per hop (simulated 2026-10-25: reply hop mean
   0.4-1.0 ms, p95 1-3 ms; a reminder's two hops about 1 ms; the 0.1 s tick gave 50 ms mean / 95 ms p95 per hop and
   150 ms for two hops).
4. **Deferred init without blocking login.** `on_ready` queues four commands instead of running them:
   `init_reminder`, `init_psd` (the card data: `card_data/`, the card list from `card_tree.json`, a sync, then
   `init_query`'s tree fetch even if those raise, a 304 on the saved ETag), `refresh_history`, `init_type_emojis(client)`. (Until 2026-10-25 a `sweep_temp_psds` of the parse's temp PSDs ran first.) The card data
   load and the GitHub tree fetch happen in worker threads after the bot is already up. `init_type_emojis` is async: it runs on the loop and threads
   its own downloads. The inits run **once** (the `_started` flag, 778c2ce, 2026-10-21): discord.py calls `on_ready`
   again after a failed RESUME, and that repeat only syncs any guild not synced yet, restarts the loops whose task
   failed and prints `Reconnected: inits skipped, revived <loops>` (main.py:124-132). Loops stopped on purpose (by
   `/update`) stay stopped. main.py also calls `bind_reminder_client(client)` at import time (main.py:254) so the
   scheduler can tell when a reminder's channel is gone.
