# autocroissant-run-and-operate: start-stop-update

Part of `autocroissant-run-and-operate`; index and scope: `../SKILL.md`.

## 1. Starting the bot

Prerequisites (see autocroissant-build-and-env for building the environment):

- [ ] cwd is the repo root. Every path in the bot is relative (`card_data/`, `reminder.json`, `music/`,
      `./startup.sh`). Started from anywhere else the bot fetches a fresh `card_data/` there and misses the
      reminders.
- [ ] `config.py` exists in the repo root with a valid `TOKEN`. It is SECRET (never print or commit it).
      main.py:13 does `from config import TOKEN` — a missing/invalid config.py kills the process at import.
- [ ] No leftover compiled artifacts: nothing is compiled since 2026-11-11, but an old checkout's `*.so` would shadow
      the `.py` files you just pulled (`find . -name "*.so" -not -path "./.git/*"` must be empty; the jetson's deploy
      removes them; autocroissant-build-and-env §5).

Start it:

```bash
python3 main.py
```

### What healthy startup output looks like (the jetson journal of 2026-10-23 10:36)

```
Git token found, API limited to 5000 requests/hour.    <- import time: main.py:89 print_token_status() (github_api.py); "No git token in config..." if GIT_TOKEN unset
We have logged in as AutoCroissant#....                <- on_ready (main.py:114-118)
Registered 42 slash commands for reminder system.      <- slash_registry populated; 42 since 2026-11-12 (/volume, /set_ratio, /set_repo, /view_old_metadata, /frankenstein deleted; 47 from 2026-11-09)
Bot initialization complete                            <- the four loops started (main.py:139-142)
Synced commands to guild: <name> (<id>)                <- one line per guild, async (main.py:110)
Trying to open reminder.json.                          <- init_reminder (or "No reminder.json yet: an empty schedule.")
                                                       <- plus any "Rescheduled reminder <id> from <t1> to <t2>" lines
Card data loaded from card_data: 819 cards             <- init_psd: card_sync.load_local's local copy (no network)
Card list: 1101 entries from the saved tree           <- the card list from card_tree.json (no network; since 2026-10-25)
Card data is already current: built 12 min ago from TTSCardMaker@1a2b3c4d (run: <...>).   <- its sync (one conditional request)
Loaded 771 cards                                       <- prep_dataframes (query_card.py); counts vary
Loaded 24 rulebook chapters                            <- the same, from db/rulebook.json
Stats database initialized.
Card list: 1131 entries, tree unchanged               <- init_query: GitHub's tree, a 304 on the saved ETag ("fetched" when it moved)
Repo history: 2268 files at f219a126 (0.3s)            <- refresh_history (repo_history.py:230); 2026-10-23
Type emojis: 126 icons and crossed-out variants in MichaelJSr/TTSCardMaker, 0 uploaded, 126 ready.   <- init_type_emojis (2026-10-19); N uploaded = 0 once synced
```

Lines after "Bot initialization complete" come from queued async work and can interleave. After a failed RESUME
discord.py calls `on_ready` again; since 2026-10-21 that repeat runs no init, syncs only new guilds, restarts the loops
whose task failed and prints `Reconnected: inits skipped, revived <loops or "no loops">` (main.py:123-126).
The token-presence line prints ONCE, from main.py (`print_token_status`; since the 2026-10-20 split the card modules print nothing at import, so scripts show no token line).

### on_ready init order (main.py:114-142)

`on_ready` spawns a per-guild command sync task, populates `slash_registry` (command name -> callback; this is what
lets reminders run bot commands), then QUEUES four commands (main.py:136-139) and finally starts the reminder heartbeat
and the three queue-drain loops through `_start()` (main.py:139-140). It does all that once (`_started`; a reconnect
only revives failed loops, above). Queued work only executes once the loops
start draining — so the loops effectively start first, and nothing is sent to Discord before they run.

| Init (queued in this order) | What it does | Failure/no-op behavior |
|---|---|---|
| `init_reminder` (analytics.py:1474) | Loads `reminder.json` (the 2026-10-24 conversion from `reminder.pkl` was removed on 2026-10-25), rolls past-due REPEATING reminders that are on forward to their next future slot in one step, saves atomically | No file: an empty schedule. Unreadable file: "ERROR: reminder.json could not be read ... Reminders are OFF" (the file is left untouched; every reminder command replies "✗ Reminders are off"). |
| `init_psd` (psd_analyzer.py) | `card_data/` into `stats_db`, the card list from `card_tree.json` (`load_saved`, no network; 2026-10-25), the query DataFrames, one sync, then `init_query` (in a `finally`: it runs even when the load or sync raises) | No `card_data/` and GitHub unreachable: no cards until a sync works ("No card data yet" on /update_stats) |
| `init_query` (query_card.py; run by `init_psd` after its sync since 2026-10-25, so titles and renames are the synced data's) | Fetches the TTSCardMaker GitHub file tree with the saved tree's ETag (1 API call, a 304 when unchanged; 3 tries 1 s and 2 s apart on a connection error, 429 or 5xx, `github_api.get_with_retry`), rebuilds the list and rewrites `card_tree.json` when the tree or Card Edits.json changed | A failed or non-tree reply keeps the last good list: "Card list: GitHub tree fetch for <repo> failed (...); keeping the last good list (N entries)" and "Warning: Failed to populate files from repository (status N)"; the saved tree's list stays (rebuilt with the loaded data) until the next sync's refresh. No `card_tree.json` (first start) or a corrupt one ("Card list: ignoring card_tree.json (...)"): no list until this fetch, as before |
| `refresh_history` (repo_history.py:198) | Fetches the bare history clone (`~/Documents/TTSCardMaker-history.git`) and maps each card PNG to the commit that last changed it, for sha-pinned image links | Never raises; on failure the old map stays and links fall back to `main` |
| `init_type_emojis(client)` (type_emojis.py:413; added 2026-10-19) | Uploads any MISSING type emojis for the logged-in bot identity and fills the `[token]` → emoji map (section 11). Shares the card list's tree (since 2026-10-20 the second startup tree fetch is a 304, 0 bytes; since 2026-10-25 it starts from `card_tree.json`'s ETag, so it never waits on a full download when the tree is unchanged) + 1 Discord list call; uploads only on first start per identity | A failed GitHub listing falls back to the card list's last tree ("using the last good card tree"); any other failure prints "Emoji sync failed: <err> (using the N existing emojis)" and the existing emojis still render. Nothing else depends on it |

AI generation (and its `init_pipeline`) lives only on branch `archive/ai-generation`; main has none.

The three drains (main.py:812-887) run the moment something is queued (since 2026-10-25; 1 s fallback poll): `process_command_queue`,
`process_dispatch_queue` (message/file sends), `process_edit_queue` (edits). A fourth loop, `process_reminders`
(main.py:806-808), enqueues `check_reminder` once a second — that is the reminder heartbeat. All bot output rides
these queues; a hop costs about a millisecond. Depth: autocroissant-architecture-contract.

## 2. Command anatomy (30-second version)

Every slash command in main.py follows one pattern: `func = to_thread(func)` then a
`@tree.command(...)` wrapper that calls it. Worker code never awaits Discord directly; it calls
`queue_message` / `queue_file` / `queue_edit` / `queue_command` (commands/utils.py:36-60) and the
loops deliver. If an interaction token has expired (Discord kills them after 15 minutes), delivery
falls back to a plain `channel.send` — so output from long jobs arrives as a normal channel message
instead of a reply. That is expected, not a bug. Admin gating is a `lacks_admin(interaction)` call at
the top of the wrapper. Full contract: autocroissant-architecture-contract.

## 3. Stopping and restarting

| Way | Gate | What happens |
|---|---|---|
| `/stop_bot` | admin | Stops the four loops, replies "Stopping bot!", `client.close()`, `exit(0)` (main.py:178-189) |
| `/restart_bot` | NONE (verified main.py:167-175 on 2026-10-23 — no lacks_admin; anyone in the guild can restart) | Stops the loops, replies "Restarting bot!", then `restart_bot()` |
| Ctrl-C in the terminal | local | discord.py shuts down; main.py:988-989 prints "Bot shutting down via keyboard interrupt". Any other fatal error prints "Fatal error: ..." and exits 1 |

`restart_bot()` (commands/update_bot.py:71-75) does `execv('./startup.sh', argv)`; on
`FileNotFoundError` it falls back to `execl(python, python, main.py ...)` — i.e. re-exec the same
interpreter on main.py. The process is REPLACED, so silence after "Restarting bot!" is normal.

**Production (the jetson, 2026-10-20):** systemd `autocroissant.service`; no startup.sh, so /restart_bot
re-execs main.py. Deploy (2026-10-25): the `jetson-deploy` skill (~/.claude/skills/jetson-deploy, outside the repo) sends its
`deploy.sh` to the jetson over ssh, at any time of day (its 05:00-05:40 window was dropped 2026-10-25): `git pull --ff-only`,
`~/venvs/autocroissant/bin/python -m pip install --only-binary :all: -r requirements-bot.txt` (the bot's pins; a no-op
when nothing moved), then, since there is no `setup.py` (2026-11-11), the removal of untracked build files (every
`*.so`, a `*.c` beside its `.py`/`.pyx`, `build/`; it fails if any remain), `sudo systemctl restart autocroissant` (always:
no skip gate, owner 2026-11-11), then waits up to 90 s for `Registered N slash commands` (42) and `Bot initialization
complete` in the new process's journal (`_PID=` its MainPID; a Traceback from it, or a changed MainPID, fails early) and
prints OK, else the last 30 journal lines and FAILED (exit 1; a failed pull or install stops before the restart).
`--bot ojwikibot` does the same for ~/Documents/OJWikibot, with its own `setup.py build_ext --inplace` while that
repo has a `setup.py` (its session deletes it). Later lines, not checked: `Repo history: ...` and `Type emojis:
... ready`. Every deploy (both bots) first takes `flock -w 900` on `~/opt/ojw-sync/state/deploy.lock` (OJWikibot's game
sync deploys too, 2026-11-12): it may wait minutes; let it (after 15 minutes it fails by itself), never kill it or
remove the lock. Standing rules (memory jetson-server):

- **Restart the jetson (the machine) only with** `ssh jetson sudo sync`, then `~/.local/bin/jetson-powercycle cycle` on
  the Mac (Shelly plug; owner 2026-11-10), and only with the owner's go. Never `sudo reboot` or `poweroff`: one hung the
  board and the LAN's DNS (its AdGuard) for an hour.
- **Deploy only when the push changed a file the bot loads** (the 21-module closure, autocroissant-architecture-contract;
  main.py, global_config.py, requirements-bot.txt). Card-side modules reach TTSCardMaker's Actions from main by
  themselves.

- **Push main and deploy in one sitting.** /pull or /update bring the new code too since nothing is compiled, but install
  nothing: a `requirements-bot.txt` change needs the deploy. (2026-10-22/23: a pull beside stale `.so` files failed at
  import; the 05:00-05:40 rule was for the pickle era's schedules, dropped 2026-10-25.)
- **No card toolchain on the jetson** (2026-11-11, owner): its venv `~/venvs/autocroissant` -> `autocroissant-bot-3.14.10`
  is `requirements-bot.txt` alone (no psd-tools fork, scipy, fontTools, uharfbuzz, Cython). A psd-tools fork release
  only re-pins `requirements-cards.txt` (the Mac and the Actions install it): no jetson action. The card tools (guards,
  bakes, PSD renders) run on the Mac and in TTSCardMaker's Actions only.
Hand-run scripts need `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`; push from the box with
`SSH_AUTH_SOCK=/run/autocroissant/ssh-agent.sock git push`. Memory: jetson-server.

**startup.sh is a deploy-machine artifact, NOT in the repo** (verified absent 2026-07-11; the repo has
no startup.sh and .gitignore would not exclude it — it simply was never committed). Operators may
create one per machine (e.g. `exec python3 main.py` with an environment), but its contents are per-machine and
UNVERIFIED (the jetson has none). Two traps:

- Only `FileNotFoundError` triggers the fallback. A startup.sh that exists but is not executable
  raises `PermissionError`, which is NOT caught: the restart fails, the process stays alive with all
  three queue loops stopped (they were stopped before the exec), and `/restart_bot` will keep failing
  the same way. Fix: `chmod +x startup.sh` or delete it, then restart manually. `/stop_bot` still works.
- Because argv is passed through, startup.sh receives the original arguments; keep it argument-agnostic.

## 4. Command sync model

- On EVERY start, `sync_guild_commands` (main.py:102-110) runs per guild (a reconnect: only guilds not synced yet): `tree.copy_global_to(guild)`
  then `tree.sync(guild=guild)`. Guild-scoped syncs take effect essentially immediately, so after a
  restart the commands are current in every guild the bot is in (a stale Discord client may need a
  restart/reload to show them — client-side cache, not the bot).
- `/sync_global` (admin; main.py:757-762 -> management.py:75-97) clears the tree's global command set,
  syncs that (now-empty) global set, then re-copies and re-syncs each guild, finishing with
  "Commands synced globally and to N guilds." Use it to clean up duplicated/stale command entries
  (e.g. commands appearing twice because a global copy lingers). Discord platform note (not
  repo-verified): GLOBAL command changes can take up to ~1 hour to propagate; guild ones do not —
  which is exactly why this bot syncs per guild.
- If commands are missing/duplicated after a deploy: restart first (re-registers and re-syncs
  everything), then `/sync_global` if duplicates persist. Deeper triage: autocroissant-debugging-playbook.

## 5. The self-update flow (/pull, /update)

Both are admin-gated: how the bot updates its own code from Discord. Remote: fetch over https
(`ssh://git@github.com/bobberlington/AutoCroissant.git` for pushes by hand; the gitignored `.ssh/` directory in the repo
root holds the deploy key: never commit or print it). The bot commits nothing: `/push` and the pickles it pushed were
removed on 2026-10-25 (DATA_BUILD_ACTION.md step 10; until then a PICKLE commit carried `stats.pkl`, `old_stats.pkl`,
`aliases.pkl` and `psd_details.json`, kept "ours" on a /pull conflict: autocroissant-failure-archaeology).

### /pull — fetch and merge (update_bot.py)

**/pull does NOT hard-reset anything.** Actual behavior:

1. "Fetching from remote..." — `git fetch`.
2. If local HEAD != origin/main and the histories diverged: "Branches have diverged. Attempting to
   resolve..." then `git pull origin main --no-edit`. Clean merge: "Merge successful!".
3. On CONFLICT: "Merge conflict detected. Resolving automatically..." — every conflicted file gets "Accepting remote
   version of X" (`checkout --theirs`), committed as "AUTO-RESOLVE: Merge conflict resolved (accepted remote)", then
   "Merge conflict resolved automatically!".
4. Final `git pull origin main` -> "Pull complete:" with the git output in a code block.
5. On `GitCommandError`: "Git pull failed: <err>"; if the error mentions divergent branches it tries
   `git pull --rebase` ("Attempting to reconcile divergent branches..." -> "Rebase successful!" or
   "Rebase also failed: <err>" + "Manual intervention may be required." — at that point ssh to the
   machine and resolve by hand).

Normally a fast-forward: nothing in the bot's clone commits (the reminder backup pushes from a separate clone, §9).

### /update — pull, restart (main.py -> update_bot.py)

Sequence: stop all four loops -> "Doing a complete update of the bot!" -> "Pulling latest changes from remote!" ->
git_pull -> "Restarting bot!" -> `restart_bot()` (process replaced; per-guild sync runs on the way back up). The jetson's
deploy is the jetson-deploy skill (pull, requirements-bot.txt, restart): /update installs no package.

`force_reset:True` replaces the pull with `git fetch` + `git reset --hard origin/main`
("Force reset mode: Local changes will be discarded!" / "Hard reset complete" / "Warning: All local
changes have been discarded!" — `git_reset_hard`). It discards local code changes only (the card data is in
`card_data/`, gitignored, and on GitHub). Use it when the clone is wedged (a half-finished merge or rebase the bot cannot
resolve); autocroissant-change-control owns the gate.

### Failure messages you may see, and what they mean

| Message | Meaning / action |
|---|---|
| "Git pull failed: <err>" | Merge machinery failed; read the git error. Rebase fallback may follow. |
| "Rebase also failed: ..." + "Manual intervention may be required." | Bot cannot self-heal the clone. SSH in, `git status`, resolve, restart. |
| "Update failed: <err>" + "Bot was NOT restarted due to errors." | /update aborted mid-way. CRITICAL QUIRK: the queue loops were stopped BEFORE the update and nothing restarts them on failure — the bot looks alive but every queue-delivered reply (most commands) goes silent. Recover with `/restart_bot` (sends directly, still works) or a manual restart. `/pull` alone does NOT stop the loops. |
| "Restarting bot!" then nothing | Process replaced by execv/execl. Watch the terminal/host for the fresh startup lines. |

## 6. Multi-machine handoff runbook

No card state moves with the bot: every host syncs the card data from TTSCardMaker's `data` branch (section 12).
Per-machine and NOT synced (verified in .gitignore): `config.py`, `.ssh/`, `reminder.json`, `card_data/`, `music/`, all
`*.csv`/`*.txt` exports, venvs. Both machines need their own config.py (with `ACTIONS_TOKEN` for
force_update/cards) and deploy key already in place.

Moving hosting from machine A (currently running) to machine B:

1. **Stop A**: `/stop_bot` in Discord (or Ctrl-C on A's terminal). Do not run two hosts at once — both would answer
   every command.
2. **On B, refresh the clone BEFORE starting**: `git pull` from B's repo root (and `pip install -r requirements-bot.txt`
   in its venv when that file moved; autocroissant-build-and-env).
3. **Start on B**: `python3 main.py` from B's repo root; check the startup output against section 1 ("Card data loaded"
   or, on a first start, the sync's "Card data loaded: built …").
4. **Recreate reminders.** `reminder.json` is gitignored — reminders DO NOT follow the bot across
   machines. Copy it from A with both bots stopped (or production's last copy, `backup/reminder.json`), or browse `/reminders` on A and re-`/set_reminder` on B what the
   group relies on (section 9).
5. **Type emojis follow the bot identity, not the machine.** If B logs in with a different token than A,
   B's first startup uploads its own 126 emojis (section 11). Same token on both = nothing to do.

