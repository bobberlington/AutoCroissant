# autocroissant-analysis-toolkit: api-budget-and-queue-timing

Part of `autocroissant-analysis-toolkit`; index and scope: `../SKILL.md`.

## Recipe 4 — Measure an API budget before running (the legacy remote /update_stats; history since 2026-10-25)

The worked example is the bot's own `/update_stats` parse, removed at step 10 (2026-10-25); the method stands. Today's
build budgets its REST downloads itself (`--budget`, 400 a run; `RATE_FLOOR`) and reads dates from git: DATA_BUILD_ACTION.md §15.

**When to reach for it:** BEFORE any run that talks to the GitHub API in a loop — remote-mode
`update_stats`, or the archived local traversal with `use_local_timestamp=False`. Predict the request count first;
if you can't, you're not ready to run it. (Do not run update_stats during analysis at all — this
recipe exists so the OPERATOR knows the cost; operations guidance lives in
autocroissant-run-and-operate.)

**Steps**

1. **Count the inputs:**

   ```bash
   find ~/Desktop/TTSCardMaker -name "*.psd" | wc -l                      # 904
   find ~/Desktop/TTSCardMaker -name '*.psd' | grep -cE '/(Markers|MDW)/' # 91  (EXCLUDE_FOLDERS, skipped)
   find ~/Desktop/TTSCardMaker -name '*.psd' | grep -vcE '/(Markers|MDW)/'# 813 (processed — equals stats.pkl entry count)
   ```

2. **Read the loop and tag every network call** (`commands/card_data.py` since 2026-10-22, re-pointed 2026-10-23 at 2ada357):
   - `traverse_remote` — one tree GET (`self._fetch_tree`, :269), sent with If-None-Match
     unless `force_update` or `cards:` is set. A 304 ends the run (:270). The ETag
     (`_tree_etags`) and the small-file cache (`_file_cache`) were module dicts in repo_traverser.py (removed 2026-10-25), in
     memory only, so the first sweep after a restart always got a 200.
   - Small files (icon manifest, authors, edits, Card Creation Dates.json; `_repo_text`, :154) — one git/blobs
     request each, only when its blob sha changed or the bot restarted: **up to 4**, plus `.mailmap` once a run
     when a new card needs an author (2026-10-23).
   - Changed cards are found by comparing tree blob shas with `card.blob_sha` (`_psd_changed`,
     :237) — **no request per unchanged card**. The PyGithub repo is lazy (`_repo()`, :136): 0 requests.
   - Per CHANGED card: one commit page (`_commit_page`, :145-148; per_page=100, run in a 2-thread pool beside the
     reads) that holds the newest commit and, for a new or authorless card, the first; a file with 100+ commits adds
     one (`.reversed[0]`, :222). The PSD itself, **since 2026-10-23 with range reads** (always tried since
     2026-11-12, when the `RANGE_READS` switch went; a psd-tools with `range_reader`: the Actions and `~/.venvs/ac-py314-fork`; RemotePSD in psd_remote.py): HTTP range
     requests to raw.githubusercontent at the tree's commit, which are **not REST API requests**; a run with changed
     cards adds one `branches/<CARD_BRANCH>` request to find that commit (`_tree_commit`, :702). With range reads off,
     or as the fallback (3 refusals turn them off for the run), the whole blob from api.github.com git/blobs
     (`_download`, :164): **2 REST requests per card**. Before 2026-10-20 it was 3 requests plus (commits − 1) for a
     new card.
   - Legacy cards with no `blob_sha` (one-time): `_committed_since_update` (:124) costs 1
     `get_repo` + the `get_commits(since=)` pages + 1 request per commit for `.files`.
   - Before 2026-10-20 (blob shas) every sweep called `get_commits(path=)` for every PSD: ≈815 requests even
     when nothing changed.

3. **Do the arithmetic against the limits.** The code prints its own reminder
   (github_api.py:39-42, `print_token_status`): 60 req/hr anonymous, 5000 req/hr with a token.

   | Sweep | REST requests, range reads on (2026-10-23) | Range reads off | Verdict |
   |---|---|---|---|
   | Nothing changed | 1 (a 304; free with a token) | 1 | Trivial |
   | First after a restart, nothing changed | 1 + ≤4 = 5 | 5 | Trivial |
   | k changed cards | 1 + ≤4 + 1 + k (+1 per new/authorless card with 100+ commits; +1 `.mailmap` with a new card) | 1 + ≤4 + 2k | Anonymous: about 50 (on) or 28 (off) cards per hour; with a token, no practical limit |
   | `force_update` | ≈ 813 + ~6 ≈ 820 | ≈ 2 × 813 + 5 ≈ 1,630 (≈ 2,450 before 2026-10-20) | About a sixth (on) or a third (off) of the hourly budget with a token; impossible without one |

**Conclusive result:** a predicted request count derived from the loop, checked against the input
count, BEFORE anything runs — and the prediction is falsifiable (if a sweep rate-limits earlier
than predicted, your reading of the loop is wrong; re-read it). The general form: fixed calls +
(per-item calls × items surviving filters) + (per-changed-item calls × expected changes).

---

## Recipe 5 — Reason about queue timing

**When to reach for it:** "the bot took N seconds to answer / the reminder fired late / is the
queue stuck?" — decide from first principles whether the delay can even BE queue delay before
digging anywhere else.

**The mechanism** (verify at main.py:806-911; the deques and `Wake` commands/utils.py:26-63, queue helpers :69-102): three
module-level deques (`command_queue`, `dispatch_queue`, `edit_queue`), each drained by a `tasks.loop` that every
`queue_*` wakes through `call_soon_threadsafe` (since 2026-10-25, B-1), with a 1 s fallback poll (0.1 s ticks from
2026-10-21, 1 s before). Each wake drains the WHOLE deque (`while q: popleft()`), so backlog does not add a
per-item delay. Worker code never awaits Discord; it appends via
`queue_message`/`queue_file`/`queue_edit`/`queue_command`. Mechanics: autocroissant-architecture-contract.

**Derived latency budget:**

| Path | Hops | Queue-added latency |
|---|---|---|
| Slash command reply | wrapper awaits the `to_thread` worker immediately (no command-queue hop) → worker enqueues send → dispatch wake | ~1 ms (≤ 1 s if a wake were missed) |
| Queued command (reminder-fired via `queue_command(_run_reminder_command, ...)` in analytics.py `_fire`, on_ready's queued commands main.py:136-140 incl. refresh_history, music chaining) | enqueue → command wake → `create_task` + thread runs → worker enqueues send → dispatch wake | ~1-2 ms (≤ 2 s if both wakes were missed) |

Two structural caveats, both visible in the code: (a) `process_reminders`, a separate 1 s loop (main.py:806-808), enqueues
`check_reminder` and the woken command loop starts it at once — reminders are still checked every second, then their
commands take the queued-command path above; (b) each channel's dispatch lane (`_drain_lane`, main.py:863) awaits its
sends SEQUENTIALLY, so one slow Discord HTTP call delays the sends behind it in that channel — that is Discord I/O time,
not queue design time.

**Measured 2026-10-20** (Mac, sandbox; `docs/Finished/optimization-pass-2026-10-20/profile.md`; its 10-20 one-off
scripts deleted, in git history): `queue_message` to send 502 ms mean (p95 966 ms) against 3.9 ms of /query work, so
the tick is ~99% of /query's bot-side time; a reminder takes 2 hops (~1 s). An ability query queues one message per
result (85 per /query_ability on average, median 15, max 763), all through the one dispatch loop; idle cost of the
1 s loops was 0.33 ms CPU/s. **Changed 2026-10-21** (owner decisions, archaeology 10.30): the drains tick every 0.1 s, so
the queue bound is ≤ ~100 ms per hop and ≤ ~200 ms for a reminder's two hops. /query_ability listed cards 10 per
message from then until 2026-10-23, when it went back to one message per card (Discord previews only a few images per message); since 2026-10-25 two or more cards come as grid images, 20 per message (archaeology 10.30). Idle cost of the four loops (a 10-20 one-off script, deleted, in git history; on a snapshot, 10 s, no Discord): 1.29 ms CPU/s with 0
reminders, 1.53 with 200; 2 threads alive. **Changed 2026-10-25** (B-1, wake on enqueue): simulated with the real
loops and fake channels (`~/Documents/Tools/wt/scratch/opt/bot/instant/sim_instant.py`, results.jsonl and idle.txt there):
reply hop 48-51 ms mean / 93-96 ms p95 → 0.4-1.0 ms / 1.2-2.9 ms; two hops 150 ms → 0.6-1.1 ms; the four loops' idle
CPU 1.67 → 0.54 ms/s (most of it now the 1 s reminder heartbeat); per-producer order kept with 8 threads × 250 messages.

**The diagnostic implication (the point of the recipe):** the queues contribute milliseconds (at most ~1 s per hop
if a wake-up were ever missed).
**Any "hang" over ~1 second is thread work (the worker function itself) or Discord I/O
(send/edit HTTP, or the fallback chain after a 15-minute interaction-token expiry — see
autocroissant-debugging-playbook), never queue scheduling.** Don't investigate the deques for a
30-second stall; time the worker.

**Conclusive result:** you state the expected latency for the exact path the command took (one or two hops of
about a millisecond each), compare with the observed delay, and the difference tells you which
component to profile next. This recipe never requires running the bot — it's arithmetic over
main.py:806-911.

---
