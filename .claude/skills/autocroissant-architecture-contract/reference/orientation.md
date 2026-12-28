# autocroissant-architecture-contract: orientation

Part of `autocroissant-architecture-contract`; index and scope: `../SKILL.md`.


## New here? The 17-skill map

- Run / stop / deploy / machine handoff / run update_stats → autocroissant-run-and-operate
- Something is broken RIGHT NOW → autocroissant-debugging-playbook
- Install / env / requirements (nothing is compiled) → autocroissant-build-and-env ; every config axis → autocroissant-config-and-flags
- BEFORE any commit, push, or card-data touch → autocroissant-change-control ; is it safe/finished → autocroissant-validation-and-qa
- What cards/PSDs/queries mean → impossibility-cards-reference ; measuring tools → autocroissant-diagnostics-and-tooling
- How the game is played (timing tags, damage, status effects) → impossibility-simulator-rules
- Improving the parser → autocroissant-psd-extraction-campaign ; proving things → autocroissant-analysis-toolkit
- "Has this been tried?" / why is this code weird → autocroissant-failure-archaeology
- AI/diffusion: removed from main 2026-10-20; code and its skill are on branch `archive/ai-generation` ; future ideas → autocroissant-research-frontier
- "How do I know I'm right" → autocroissant-research-methodology ; help text / style / skill upkeep → autocroissant-docs-and-style
- The TTSCardMaker side (icon font, Types/ icons, card website, Photoshop scripting) → ttscardmaker-companion
- Card timelines (the `history` branch, Created dates, the Morgue's lost cards; by hand on the Mac; closed 2026-11-21) →
  ttscardmaker-companion §2 and docs/Future/CARD_TIMELINE.md
- The desktop app's site hook (`window.cardApp`, read-only) → ttscardmaker-companion §2
- THIS skill: how the system works + the invariants. Read "The execution model" before writing code.

Facts and line numbers verified 2026-07-11 (HEAD `284d13c`); re-verified 2026-10-20 against
`main` HEAD `9fb3093`, after that day's optimization pass (module split, robustness fixes), and again on 2026-10-23
at `2ada357`.
Line numbers drift; every load-bearing one has a re-find grep in "Provenance and maintenance" at the end.

This skill is the contract: the design decisions that everything else leans on, why they were made,
the invariants you must not break, and the weak points the codebase actually has. If you are about to
write or move code in this repo, read "The execution model" and "Invariants" before touching anything.

---

## The execution model in one paragraph

`main.py` runs ONE discord.py client on ONE asyncio event loop. Every slash command's real work is a
plain **sync** function in `commands/*.py`, pushed off the loop into a worker thread via
`asyncio.to_thread`. Worker threads are forbidden from touching Discord directly; instead they append
their output to three module-level deques in `commands/utils.py` (`command_queue`, `dispatch_queue`,
`edit_queue`, utils.py:23-25). Three `tasks.loop` coroutines in `main.py` (`process_command_queue` main.py:775,
`process_dispatch_queue` main.py:799, `process_edit_queue` main.py:836) drain those deques **on the event loop** the
moment something is queued (2026-10-25: each `queue_*` wakes its loop, below; every 0.1 s from 2026-10-21, once a
second before) and perform the actual Discord I/O, with a built-in fallback chain; a fourth loop,
`process_reminders` (main.py:751-753), keeps the reminder heartbeat at 1 s, and a fifth (2026-11-09),
`process_forum_votes`, runs the proposal forum's due steps every 5 minutes (commands/forum_votes.py, an async worker;
new posts also come through `on_thread_create`, deleted ones through `on_raw_thread_delete`). That is the whole model: loop owns
Discord, threads own work, deques are the only bridge.

## Why the card data is JSON on a git branch (and was pickles in this repo)

The bot runs on the jetson (production, systemd `autocroissant.service`) or the owner's Mac — whichever machine is on,
never both (user-stated 2026-07-11). Until 2026-10-25 the database was three pickles (`stats.pkl`, `old_stats.pkl`,
`aliases.pkl`) **committed to this repo** and moved by the bot's own `/push` and `/update`: one transport, zero extra
infrastructure, git history for free (a bad `old_stats.pkl` was cleanly reverted, cca0aaf → eb9aa84, 2025-11-10). What it
traded away: no locking, no merges (binary; take-ours on a conflict), no schema migration (366c8d9), Python-only access
(the website stubbed the classes to unpickle them), and corruption replicated by design — the top-ranked costliest
failure class.

**Now (DATA_BUILD_ACTION.md; cutover 2026-10-24 23:02, step 10 2026-10-25):** TTSCardMaker's Card sync Action is the one
writer. It builds the card data with this repo's `commands/card_data.py` and commits `db/` (JSON, one card per line, a
sha256 manifest) to the orphan branch `data`: readable diffs per card, gates before every commit (G1-G6), a `restore`
dispatch for rollback, and no host that must be on. The bot only reads it (data flow b2) into `card_data/` and memory; the
website builds from it too. The pickles stay in this repo's history only: nothing reads them since 2026-10-25 (the seed
and the allow-list unpickler went at step 10). The change discipline (the data commit's review) is owned by **autocroissant-change-control**.

## Where do I put new code (quick answers)

- **New slash command**: a plain sync function in the topical `commands/*.py` module; every output via
  `queue_*`; then in main.py the `func = to_thread(func)` rebind + `@tree.command` wrapper (invariant
  4). Full checklist with gates: **autocroissant-change-control**.
- **New recurring/background work**: do NOT add another `tasks.loop` (the fifth, the proposal forum's, was the owner's
  spec, 2026-11-09). One-shot deferred work →
  `queue_command(fn, ...)` (runs at once in a thread). Recurring work on a schedule → prefer a
  reminder that runs a slash command (`/set_reminder ... frequency:1d command:/update_stats` is the
  usual example); only if that can't work, follow the `check_reminder` pattern: cheap per-tick
  body, single-flight, heavy work queued onward (invariant 7).
- **Long-running work** (parsing sweeps, downloads): it already runs in a thread — report
  progress with `queue_edit`, expect your interaction token to expire, and rely on the fallback chain
  (write nothing that only works pre-expiry).
- **Work that must await Discord APIs other than sending messages** (emoji, guild management): an
  `async def` worker in the style of `sync_type_emojis` — await the Discord calls, thread every blocking
  step with `asyncio.to_thread`, report through `queue_message`.
- **Bounded parallelism**: pass `executor=<ThreadPoolExecutor>` through `queue_command` (main.py:675-676)
  as the music downloader does; remember `executor` is a reserved kwarg name.
- **Retiring a feature (owner's rule, 2026-10-20: archives go on branches)**: delete the code from main and
  commit it to its own branch `archive/<topic>`, made from main in a separate worktree so uncommitted work on
  main is untouched (`git worktree add ~/Documents/Tools/wt/<topic> -b archive/<topic> HEAD`, add the file, one
  commit, `git worktree remove ~/Documents/Tools/wt/<topic>`; reboots wipe /tmp). Never merge it. Main carries no `archive/` folder. The archived file's header
  says when and why, and docs point at the branch. Example: local mode on branch `archive/local-update-stats`
  (list archive branches with `git branch --list 'archive/*'`). **Dead code with no callers is just deleted**,
  not archived (owner, 2026-10-20). The old reminder argument parser and the unused image helpers were deleted
  that way; their short-lived archive branches were removed too. Old code stays readable in history
  (`git show a7a4bb3:commands/utils.py`).
  Read one with `git show archive/local-update-stats:archive/local_update_stats.py`. Cut decorators with the
  function they decorate (Entry 10.13 in failure-archaeology). If a slash option goes away, stored reminders naming it fail binding when due (invariant 4; the
  `RETIRED_OPTIONS` shim was removed 2026-10-25).
