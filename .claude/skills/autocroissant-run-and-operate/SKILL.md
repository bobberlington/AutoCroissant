---
name: autocroissant-run-and-operate
description: Day-to-day runbook for the AutoCroissant bot. Use for start, stop, restart, healthy startup output, command sync, /pull and /update, machine handoff, running /update_stats and card sync (card_data/, the data branch), reminders (/reminders, /set_reminder, reminder.json), /sync_emojis, the proposal forum (/forum_votes), the TTS save, card guards and stale PNGs, /fonts, where files land. Jetson deploys use jetson-deploy.
---

# AutoCroissant: Run and Operate

Operational runbook, verified against the code on 2026-07-11; sections 1, 5, 7, 8, 9 and 11 re-verified
2026-10-19 against the uncommitted working tree (HEAD a7a4bb3); sections 1, 3, 5, 7 and 8 re-verified
2026-10-20 (HEAD 9fb3093; sections 1, 3, 7, 8 again after that day's optimization pass); sections 1, 3, 5, 7, 8, 9, 10
and 12 re-verified 2026-10-23 (main 2ada357, deployed on the jetson at 10:36). Audience: an operator (human or model)
with zero prior context. All commands assume cwd = repo root (`/Users/michaelsrouji/Desktop/AutoCroissant`
on this Mac). "Admin" means your Discord user ID is in the `ADMINS` list in `config.py`
(`lacks_admin`, commands/utils.py: True when you are NOT an admin).
On the dev Mac (2026-10-19) `config.TOKEN` logs in as the "Waxwell" bot identity; the AutoCroissant
token line is commented out. Which identity is logged in matters for type emojis (section 11).

Production topology (2026-10-20): the bot runs on the jetson as systemd `autocroissant.service`
(section 3); the Mac is for development. The card database is TTSCardMaker's `data` branch (`db/`, written by the Card
sync Action only); the bot keeps a gitignored copy in `card_data/` and syncs it (section 12). AutoCroissant's committed
pickles (`stats.pkl`, `old_stats.pkl`, `aliases.pkl`) and `/push` were removed on 2026-10-25 (DATA_BUILD_ACTION.md step 10);
they stay in git history. Everything else is per-machine.
Section 6 is only for a (rare) host move.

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

## 7. Operating /update_stats

`/update_stats` syncs the bot's copy of the card data and says what changed (section 12); card commands do the same
on use. The card data is built by TTSCardMaker's Card sync Action with this repo's builder (`commands/card_data.py`;
what it re-parses, its gates, budget and history rules: docs/Campaigns/DATA_BUILD_ACTION.md §6, §7, §13,
§15). Until 2026-10-25 `/update_stats` parsed changed PSDs on the jetson and saved the pickles (the "legacy mode", its
commits-API lookups and the one-time history cleanup, `card_data.update`); that path is gone (autocroissant-failure-archaeology).
`site/Card Ratings.json`: card ratings from the TTS sessions, data only (the import `tts_ratings` deleted 2026-11-12); never read by the bot.

### TTS save (a TTSCardMaker Action since 2026-10-20; /update_tts_save from 2026-10-20 until its retirement 2026-10-25)

The Tabletop Simulator save lives in the card repo at `TTS/Impossibility Simulator.json` (`TTS_SAVE_PATH`).
commands/tts_save.py updates it: image links pinned to commit shas, renames followed, missing cards added to
complete decks (an empty one filled from a template card at its own Transform), new cards added to hand-picked decks
with `add_new_since`, Nicknames set to the website's names (each variant picture by its own PNG since 2026-10-25,
`tts_save.db_names`: A_Snack.png had read "Supper"), the Lua resizeTargets table regenerated. An existing card's
Description, GMNotes, Memo, Tags and scripts are the team's: never changed (role tags were cleared once, until
2026-10-22); new cards start with them empty.

- **The Steam Workshop item** (2202286126, "THE Card Game", the owner's account; since 2026-11-26): TTSCardMaker's
  Workshop workflow (`.github/workflows/workshop.yml`) uploads main's save after every Card sync run (workflow_run, a
  10-minute wait, a newer run cancels a waiting one), as the BSON TTS itself uploads (`.github/scripts/workshop.py`)
  through TTS's own legacy update over Steam's CM network (`.github/workshop/steam.mjs`, node-steam-user; never
  steamcmd `workshop_build_item`: it converts the item to a folder item TTS can't load). Main's save always wins (hand
  uploads from TTS are replaced; the item is re-checked at least daily). The change note lists the card changelog's
  player-facing events. By hand: Run workflow, mode `upload` (forces), `check` (read-only login), `build` (artifact).
  Login token: `cd .github/workshop && npm ci --ignore-scripts && node mint.mjs` on the Mac (QR in the Steam app),
  about every 200 days only if auto-renewal fails; failures ping the owner in the standards channel once a day.
- **Automatic: TTSCardMaker's Card sync Action** (`.github/workflows/card-sync.yml`, its "TTS save" step, since the
  cutover 2026-10-24): one updater run per Card sync run with work, the save committed in Card sync's one main commit M
  (section 12; docs/Campaigns/DATA_BUILD_ACTION.md §6). Guarded pushes (P-2, owner 2026-10-25, amended twice): a push
  whose guards have fixes to land saves in the run their landing starts; when every fix keeps each card picture (the
  check job's "Pictures kept") the push's own lane saves at their Decided, alone, and that run re-pins after the landing
  (owner 2026-11-19); since 2026-11-21 (owner, TC d01f81cd, 79d79682) a push's lane whose own data commit comes before
  that Decided saves at once, fixes or not (its names are that commit's), and with fixes stops there. Each amendment
  accepts one more save commit and #github-updates post on such pushes (the save may show the pushed picture until the
  follow-up). Not yet proven live: the early save (the next guarded push whose guards re-export a PNG). tts-save.yml, described next as it ran until then, is deleted
  (ttscardmaker-companion §2.6 keeps its history). Until 2026-10-24 `.github/workflows/tts-save.yml` ran daily at 11:41 UTC when its inputs changed since the last successful run (a PNG, `TTS/decks.json`,
  `site/Card Edits.json`, the save, or the card browser's names: a hash of cards.json's png -> name map, cached per set
  the updater ran with; TTSCardMaker 075e6c43, 2026-10-22), or
  by hand (`workflow_dispatch`), it sparse-checks out the updater and its imports from `bobberlington/AutoCroissant`
  main (no config.py: github_api reads it in a try/except), runs `python -m commands.tts_save` on the checkout's save
  with the two env overrides `AUTOCROISSANT_LOCAL_DIR=$GITHUB_WORKSPACE` (where it reads `TTS/decks.json` and
  `site/Card Edits.json`) and `AUTOCROISSANT_HISTORY_CLONE=~/TTSCardMaker-history.git` (its own bare blobless clone;
  global_config.py reads both with `environ.get`), and commits the save as AutoCroissant when it changed (message:
  the updater's `_commit_message`, which it writes to `<stem>.message.txt`; since 2026-10-22). The report is the job log.
  The Action's own save commits don't count as changed inputs.
- **By hand: 'Run workflow' on Card sync in the Actions tab.** `/update_tts_save` (the bot's own run, committing through
  git_commit) was retired 2026-10-25 (branch `archive/discord-edits`); a reminder that still runs it says so.
- **`/update_stats` does not run it.** Until 2026-10-20 a changed-tree /update_stats queued a run
  (`save_affected` / `update_after_stats`); the Action replaced that and the code was deleted.
- **Players' download link:** `https://raw.githubusercontent.com/MichaelJSr/TTSCardMaker/<commit>/TTS/Impossibility%20Simulator.json`
  (the commit just made; with no change, the `main` link). The 5.5 MB save is never attached in Discord.
- **Rules file:** `TTS/decks.json` in the card repo (deck GUID -> folder globs, include/exclude, copies per card,
  `partial` for hand-picked decks; `add_new_since: <sha>` on a hand-picked rule adds every rule card the save at
  that commit lacked, renames followed (nothing is recorded: a card taken out by hand comes back unless the rule
  excludes it; a card moved to other stars moves to that stars' `add_new_since` deck, a fresh CustomDeck id if its key
  shows another image there; other hand-picked cards stay): the four "Creatures Developer Version" decks since 318001ea, 2026-10-22; a rule
  without `count` leaves its deck alone). Edit it in TTSCardMaker and push; the Action
  picks it up. A rule that matches no PNG, or a malformed deck entry, leaves its deck alone and is listed
  under Errors. Rules only cover PNGs: a .jpg/.jpeg card in a complete deck is never removed.
- **Standalone:** `python -m commands.tts_save <save.json> --names <db/stats.json>` (from the bot's root; what the Action
  runs; the names come only from the card data since 2026-11-12, the website fallback deleted) updates a
  local file in place and, when it changed, writes `<stem>.<time>.bak.json`, `<stem>.report.md` and
  `<stem>.message.txt` (the commit subject) beside it. `TTS/decks.json` and
  `site/Card Edits.json` come from the checkout at `LOCAL_DIR_LOC` (else raw main / nothing).
- Save commits do not rebuild the card website (`paths-ignore: TTS/**` in TTSCardMaker's site.yml).

### Font check (/fonts, added 2026-10-21; the automatic path is a step of TTSCardMaker's card-guards.yml check job since 2026-10-25, font-check.yml before)

commands/font_check.py (card side: psd-tools + fontTools, no Discord or config imports; the bot never imports it since 2026-11-11) lists the PostScript names
a card's visible type layers ask for and which of them `MDW/Fonts` in the card repo does not supply. Hidden layers are
ignored; a font counts as present only when a face has exactly its PostScript name (no aliases or loose matches since
2026-10-23, owner). It reports and never rejects: a missing font is a message to a person, not a revert.

- **Automatic: the Font check step of TTSCardMaker's `card-guards.yml` `checks` job (a dispatch: its check job)** (font-check.yml until 2026-10-25;
  ttscardmaker-companion §3). On a push to main that changes a PSD or `MDW/Fonts/`, whatever `CARD_GUARDS` says, it uses
  the fonts folder (cached by its tree sha) and the guards' bot checkout (`card_guards.SPARSE_FILES`, the card packages from
  the shared venv cache), reads the push's PSDs by blob sha
  (`--repo --before --after`, each blob's sha1 verified), writes the markdown to the job summary and, when something is
  missing, comments on the commit and puts the fonts the push made missing on a card (its PSD before the push did not ask
  for them) in the standards channel's one post per push (the check job's Tell Discord, `commands/standards_post.py`, owner 2026-11-11:
  "<login> pushed <card>: the <font> font is not in MDW/Fonts (<layers>), bite this user. [sha8](commit)", role
  546427268751294475 pinged once on the first line, only then). A dispatch with `all` scans every card PSD by blob (~813 downloads).
- **By hand: `/fonts`** (anyone) reads the fonts report in the card data's manifest (`fonts`: written by the data build
  from psd_details.json, `font_check.fonts_report`; `card_sync.fonts_text`, section 12; since 2026-11-11, so the bot needs
  no psd-tools or fontTools): no PSD or font is downloaded. Reply: `**font**: card (layers)` per missing font, errors.
  (Until 2026-10-25 a legacy path read every PSD through the API with a per-blob cache, `font_names.json`; the jetson
  may still hold that file: delete it.)
- **Standalone:** `python -m commands.font_check --fonts <dir> --psd <files>` (the batch pre-push check), `--json <out>`,
  `--discord <payload out>` (this check's part of the standards post alone); `--help` lists the --repo options the Action uses.
  (`--all <checkout>` deleted 2026-11-12, owner: `/fonts`' report and the guards' `all` dispatch cover the whole tree.)

### Card check (added 2026-10-21; CLI only, no slash command; the automatic path is a step of TTSCardMaker's card-guards.yml check job since 2026-10-25, card-check.yml before)

commands/card_check.py (imports psd_parser, card_models, card_edits, font_check, github_api and global_config, nothing with
Discord or config; the guards' `card_guards.SPARSE_FILES` holds that closure) tells what the bot's parser and validator note about a card
PSD: the lines /update_stats prints for it (`NO STARS FOUND`, `NO STATS FOUND`, `HP/DEF/ATK/SPD NOT
FOUND`, `STATS TOO HIGH`, `UNKNOWN TYPE`; the parser's own, the first two, are also the website's Parser
notes, the validator's are printed only), after the card's `site/Card Edits.json` entry (`problems_ok`, `allow_high_stats`, `creatures` ...).
The second push-guard rule (docs/Campaigns/CARD_STANDARDIZATION_CAMPAIGN.md section 5). It reports and never
rejects: exit 0 always; an unreadable PSD, a PSD under `MDW/` or `Markers/` (no card) or a failed API call (a 5xx after the retries, no
network, a truncated tree) is one error line.

- **Automatic: the Card check step of TTSCardMaker's `card-guards.yml` `checks` job (a dispatch: its check job)** (card-check.yml until 2026-10-25, which
  also ran on `Types/` and `site/Card Edits.json` pushes and so checked nothing there). On a push to main that changes a PSD,
  whatever `CARD_GUARDS` says, it runs from the guards' bot checkout and the shared venv cache, and reads the push's PSDs by blob sha (`--repo --before --after`, `font_check.pushed_files`); `Types/`, the icon manifest and
  the edits file come from the tree at the pushed commit (`font_check.tree_blobs`). The markdown goes to the job summary; when a card has
  notes it comments on the commit and its notes the push made new (the PSD before the push lacked them; owner 2026-11-11) go
  in the standards channel's one post per push (`commands/standards_post.py`, posted by the check job's Tell Discord), no ping. The message pings nobody (`allowed_mentions` `{"parse": []}`): one line per card, "<login> has pushed <card name> with: <note>; <note>.", and last
  "The bot's next /update_stats prints these too; the parser's own notes (no stars or stats found, several creatures) also show
  on the website as Parser notes." (under 2000 characters; "... and N more cards" when cut). A push that changes only `Types/` or the edits file
  lists no PSD, so it reports nothing.
- **Dispatch:** Actions > Card guards > Run workflow with `all` reads every card PSD of the tree (~813 blob downloads, 16 GB, 25-30 min) into
  the job summary only (no Discord message or comment on a dispatch); without `all`, the head commit's PSDs.
- **By hand:** `python -m commands.card_check --psd <files>` (each file in the checkout of its nearest ancestor holding `Types/`: its path
  from there classifies it and that checkout's `Types/` and edits file apply; a file outside any checkout is `UNKNOWN TYPE`),
  `--repo OWNER/NAME --after <sha> [--before <sha>] [--whole-tree] [--clone <dir>]`, `--json <out>`, `--discord <out>` (`--all <checkout>`
  and the range reads without `--clone` deleted 2026-11-12, owner: the `all` dispatch checks the whole tree). On the clone at e4e0a58 the notes
  are Bubble and God Tamer `NO STARS FOUND`, 20 Creature Types `MISSPELT TYPE: tornado`, Tainted Lazarus, Pix and Twin Emperors
  `SEVERAL CREATURES` (gone 2026-11-08: every creature bakes), Computer Virus `HP/DEF/ATK/SPD NOT FOUND` (since 2026-10-26 one parse-time `NO STATS FOUND` instead, stored at its
  next re-parse; all four stats or a `creatures` edit answer it); Anubisath Guardian, Qiraji Soldier, Silithid, Mini Doomer and Royal
  Eradicator Main Cannon (`allow_high_stats`) are clean (`tests/test_card_check.py` pins these). On TTSCardMaker 07589cc7
  (2026-10-22) only Computer Virus has notes (812 PSDs); the test reads the three fixed cards' old versions from the clone's history.

### Card checks (TTSCardMaker card-checks.yml, 2026-11-07; AutoCroissant commands/card_checks.py, card_plates.py)

The automatic card flags, off Card sync's path: **hand** (the picture says other than the data, old-style bars, a stat
edit that can't bake), **bars** (special bars), **name** (website name, printed title and file name disagree), plus
each card's plate on the `plates` branch (the website's mock-up). Card sync starts it at a data job's start (it waits
for that job's Commit data); only PSDs or PNGs without a result are read, so a fixed card clears on its next push;
daily at 06:41 UTC (owner D18); a dispatch with `cards` re-checks those, `all` the whole tree in eight shards. Results
in `db/card_checks.json` on `data` (its own commits; gate G6 lets them by); the website shows them. No Discord, no
commit comment, no block. 2026-11-22 (data 85d6f44a, run 45111548362): 769 records, 0 hand, 33 bars, 0 name
(Beholster's names marked intended, TC b62f36de). Each record's `unredrawable`: the linked pictures Card sync could not
draw again if their file changed (`psd_links.why_not_redrawn`: a warp, smart filters, or a placement the redraw can't
reproduce), a hand note only once that file changes (`card_checks.LINK_STUCK`: '... Card sync could not draw it again
(<why>); update it in Photoshop.'). Since the pin `cards-20261122` the fork draws Puppet Warp, a one-quad Perspective
Warp, Invert, Gaussian and Motion Blur, Mosaic on the canvas's grid, master-only Hue/Saturation, untinted Black & White
and Relative Selective Color (`SmartObject.can_draw_filters`), and 4 x 4 warpCustom warps (a file of another size only
on an upright quad, as Photoshop's Update): 46 pictures on 40 cards -> 1 (Burly Bomb's Reduce Noise). Since the pin
`cards-20261123` (baa9a901) also a Reduce Noise at Strength 10 alone (Preserve Details 0%, nothing else on; its filter
mask off or white): 1 -> 0 (Card checks 45169866141, cards='Burly Bomb', data b954baaf, 2026-11-23).

### Card timelines (2026-11-17)

Built and published by hand on the Mac (`python -m commands.discord_preview build`, `check`, then
`python scripts/history_branch.py --push`); no workflow. Data flow: autocroissant-architecture-contract (d); design and
status: docs/Future/CARD_TIMELINE.md.

### PSD details (psd_details.json, added 2026-10-21; the data behind the website's card Details dropdown, plan item 23)

commands/psd_details.py (stock psd-tools; no Discord or config imports, like font_check) gathers one record per card PSD:
fonts of the visible type layers with their layers and a `supplied` flag (MDW/Fonts has the face; null when no index was at hand),
every type layer's text (2000 characters, `TEXT_CHARS`), font, size, colour and visibility, effects per layer (`(off)` when disabled), smart objects,
canvas (size, mode, depth, ICC description), type-icon style (images / tokens / mixed / none), the stat-row encoding per stat
(template / two-row / pixel / other / none), `FX:` and overlay word layers, the title layer the parser reads (2026-10-23: a
root `Name`, a layer named after the card or the one named after its own text is no deviation) and the Ability layers with the ledger's cheap deviations, and a
compact layer tree (80 children per group, depth 8). Records are keyed by the PSD's git blob sha
in the card data's `db/psd_details.json` (`{"version": 15, "cards": {sha: record}}` since 2026-11-22, the VERSIONs: autocroissant-config-and-flags; one card per line so diffs stay per
card; the AutoCroissant root file it was until 2026-10-25 is in git history).

- **In the build** (`card_data`, the Card sync Action): after each re-parsed card's parse, `_details` reads the same open
  PSD and the record is stored under the blob sha (a failure is one console line `<path>: details not gathered (...)`,
  never a failed build); the records are pruned to the tree's blobs and their `supplied` flags refilled from MDW/Fonts.
- **Readers:** TTSCardMaker's site build (from the data branch, one small file per card for the dropdown:
  ttscardmaker-companion) and `/fonts`.

### Card bake (the one runner is TTSCardMaker's card-sync.yml Action since the cutover 2026-10-24, card-edits.yml before; /bake_cards, the jetson's manual fallback, retired 2026-10-25)

The edit pipeline (`commands/card_bake.py`, docs/EDIT_PIPELINE_DESIGN.md) bakes the website's PSD-kind edits in
`site/Card Edits.json` (stats, name, ability text) into the card PSDs and PNGs, one commit per run (one per card until
2026-10-22). The bot never bakes: `/bake_cards` (commands/card_runner.py, design section 8 "Jetson") was retired 2026-10-25
(branch `archive/discord-edits`); card_runner.py, left with `bake_lock` and the startup temp-PSD sweep, was deleted 2026-10-25 (step 10).

- **No automatic bake in the bot (decided by the user 2026-10-21): the Action is the one live runner.** The bot never queues a bake on
  its own; `/update_stats` ends with the emoji sync and the card-list refresh. The `notice_edits` hook (a dry-run `bake_cards`
  queued at the end of `/update_stats` when `site/Card Edits.json`'s blob sha changed) landed and was removed the same day.
  Since the cutover (2026-10-24) TTSCardMaker's `card-sync.yml` bakes (its Bake step, `--local`, section 12): a run a
  card push starts (at once since 2026-11-03, owner; a 30-minute timer until then; the bake's grace `card_bake.RECENT` removed 2026-11-04) (its main lane; the data lane runs at once since 2026-10-25), a run it chains for
  leftover work, or its hourly safety cron (:17), with `--pending`; its main gate also goes for a put-off edit. card-edits.yml is deleted. From 2026-10-22 until then `card-edits.yml` baked live every 30 minutes when its gate (`card_bake.pending`: a PSD-kind
  edit without a refused verdict for exactly its values on the current PSD) finds work, bakes only those cards (`--pending`;
  a dispatch re-checks every card), at most 40 a run, and posts to Discord (`DISCORD_CHANGELOG_WEBHOOK`) when a streak of
  failed scheduled runs starts (once, not every tick); nothing in this repo triggers it.
- **`--local <clone>`** (2026-10-22, for card-sync.yml, the live bake since the cutover 2026-10-24,
  docs/Campaigns/DATA_BUILD_ACTION.md §6.3 stage 1): the tree and blobs come from that clone (blobless is enough; a
  missing blob by REST, never a lazy fetch) and the run's commit B is made there on `--head` (default its HEAD) and pushed
  by nobody; a checkout at `--head` fast-forwards to B. Same gates.
- **By hand: 'Run workflow' on Card sync in the Actions tab.**
- **What refuses since 2026-10-23 (owner):** a pixel miss no longer refuses. Only `psd_edit.PARITY_FLOOR` (more than 25%
  of an edited box past 24 levels), a blank render or a read-back that differs from the edit refuses; a smaller miss is
  baked and written in the bake report and the commit note. The bake also takes the layers it used to refuse
  (refused-layers): a printed-title layer named after the card (no `Name` layer, or outside the Text group) or, failing
  those, after its own text (title-own-text: Papyrus, Sans; the bake's rename after the new title went 2026-11-12:
  the layer keeps its old name and the parser reads the new title by its place (rule P)), and a single
  visible Ability layer under another name; since 2026-10-25 an ability over several layers is edited box by box
  (`parts`, `psd_edit.set_parts`, copies following; a plain edit there refuses at bake time: "N title layers", "N ability layers"). Text bakes are line-spliced (fork feat/line-splice): only the edited lines
  are re-set, so the rest keeps Photoshop's own ink. An edit takes the colour and style of what it replaces, part by part.
  A stat bar with a digit mask wholly off the canvas (Green Mage's four bars, the only ones) refused `unsupported-card`
  from 2026-10-23 until 2026-11-12 (the check deleted: no card has one).
- **Census fixes (2026-10-25, 1b17aba; deployed at 8b0ce02):** a stars edit moves a card out of any "N Stars" folder,
  debuffs too (`psd_edit.STAR_PATH`), except the folders whose stars come from the PSD; a copied smart object's star
  IDs are derived, so star edits on a PSD with several pictures bake; a type icon touching the title at the template's
  first spot bakes; an edited split title keeps its pieces (`PSDParser._named_pieces`); a hidden star layer
  of another size (Toy Freddy's 'star test') is no star of the row.
- **`+ability` (2026-10-25, f92fb5e; live since 2026-10-26, d7a6641e):** an ability added on the website to a card with
  no Ability layer makes one from the card kind's template (`psd_edit.insert_ability`/`add_ability`), flagged.
- **Ability FX layers (BUG 2, work/fx-rebuild, landed 2026-10-24):** an ability bake makes the card's `Ability FX: ...`
  layers again as Effect Layers.jsx's Update all does (badge layers apart: retired 2026-10-25, deleted, told): each cut in place over
  its words' new places, its own style and place kept (q6); a status layer stays on its status's own words (a numbered
  one renumbered, Standstill's `Frozen In Time#2` -> `#3`; "Frozen" made "Frozen In Time" drops the Frozen layer and
  makes a Frozen In Time one in the chart's style). The report says when a layer is deleted (its words left the text,
  or they are no longer its status: "'Frozen In Time' is no Frozen"), renamed (a phrase dropped or renumbered) or cut
  again clean. Since 2026-10-23 (owner) an FX layer whose style is no chart status's (Fire Staff's Smoldering stroke,
  Mr Krabs' `2T`) is rebuilt in its own style too, staying on its own words; a typed word joining such a layer is told
  ("... also covers the typed 'Smoldering', in its own style"; "moved to" when its old words left) and takes the
  phrase's colour (a stroke alone shows the fill). Where a layer can't follow its words (on Monkey D Goofy a whole-word
  "1" anywhere in the ability, an own-style phrase edited, deleted and typed elsewhere or glued into a longer word,
  a phrase the ability lacks) the layer is deleted, told, its words printing plain (owner 2026-10-24; they refused
  before); a "1" typed before its "1" renames the layer `1#2`.
  The commit line and the website's verdict reason carry the FX notes too.
- **Typed badges and icons (owner 2026-10-23, same branch):** a timing tag ("(1CD)", any case) or a token the icon
  font draws ("[fire]", "[fire:no]", "[Ice:Sticker]") typed anywhere in an ability is set in the stoogedings font at
  the card's own badge or token style (on a card with none, at the text's style, the font added to the PSD). Under an
  enabled Color, Gradient or Pattern Overlay on the Ability or its group every badge and `:sticker`, typed or kept, gets
  Stylistic Alternates: the icon font's one-colour shapes (owner 2026-10-25; ttscardmaker-companion §1.9).
  A typed "★" is set in the icon font (the gold star). A typed badge or token is unstretched (`unstretch`: its
  HorizontalScale set so it prints as the font draws it under the layer's scales, as designers set theirs; Monster
  Meat's [fire] printed 2.6x wide). Told, not refused (owner 2026-10-24): another badge or icon under a tinted Ability
  (an overlay for a colour icon, a Pin Light or other non-Normal blend for any: the Pin Light Isaac items), a `[type]` token on a card whose type icons are image layers in the text (Nebulous
  Precipice), letters left in the icon font it draws no badge of ("(1GCD)" cut to "(GCD)"; words typed in place of a
  whole badge or token, "Unknown" or "(abc)", take the Ability's own font and colour), a token the website shows as an
  icon but the font prints as letters ("[fire:]"), a typed character its font has no glyph for, a timing badge typed in a title (printed as plain words, as the website shows it). An edit
  keeps the card's own icon spellings ("[dark:sticker]" where
  the website shows "[dark]"). Typed `:glow`/`:darkglow` tokens bake on the `cards-20261024b` pin (its halo as
  Photoshop draws it). Also told: a title or Ability whose saved pixels are in another font than the layer names
  (`drawn_in_font`: Dull Knife, Shiny Knife, Dark Tentacle and Snow Angel's Omori titles). A text layer with tabs
  bakes (the fork lays Photoshop's 36 pt default stops). A
  deleted line or word is cut whole, so the text after it keeps its own colours and badge size; an Ability's new line
  printed past the old text onto the design below it bakes all the same (`ink_beyond`, 18 of 503 cards given a line).
- **Content flags (owner 2026-10-24 ~18:30, same branch; the soft ones told nowhere since 2026-11-07, `psd_edit.SOFT_NOTE`):**
  "In general I do not want to refuse bakes": the editor
  previewed the edit, so a content problem bakes best-effort and is told as `<code>: <field>: <why>` in the bake report,
  the commit line and the baked verdict's reason (the preview's notes too): text that won't fit (`overflow`: off the canvas,
  more title lines, past the design below: `ink_beyond`), typed badges and tokens, FX layers that can't follow (deleted, told), font stand-ins (`font`: a face no
  file holds is drawn in the fork's stand-in, `font_map`), new validator problems (`validator: new problems: ...`), and
  a stale Txt2 story (synced by `txt2_repair.sync_stories`, told). Still refused: the waits (`head-moved`,
  `edit-changed`, `blob`, `capped`; `recent` removed 2026-11-04), impossible cases (no PSD, a numbered PNG copy, a creatures list setting the
  stats, a stat above 20), the bake's own checks (`bytes`, `region`, `size`, `shape`, `reparse` but new problems,
  `idempotence`, `parity` past the 25% floor) and what the bake can't edit yet (`unsupported-card`: split or several
  titles, stat bars painted into the art or a cell with no lit or dark picture, stars the layouts can't place clear
  of the title (layout support, docs/Finished/session-2026-10-25/LAYOUT_SUPPORT.md "Built", 2026-10-25), FX layers that are no pixel
  layers, two FX layers one name; `stat>10` on one bar row).
- **card-edits.yml** (deleted at the cutover 2026-10-24) was paused from 2026-10-22 ~21:5x (split titles would have baked wrongly, and B2 was rewriting the
  same cards) and re-enabled on 2026-10-23 ~10:36, pinned to `cards-20261023` (dry run 39996528699 dispatched then).
- **Previews (2026-10-23; TTSCardMaker's `card-preview.yml`, design section 16):** the website dispatches one card's edit
  (inputs `card`, `edit` JSON, `request` id) and the Action's read-only first job runs `python -m commands.card_preview`:
  `card_bake.bake_card` on that card alone, with the bake's gates, fonts, chart, vocabulary and fork pin, never committing
  to main. Its second job, the only one that writes, runs `python3 -m commands.card_preview_branch` (standard library, no
  install) to put `result.json` (state baked / redundant / refused / error, the bake's reason, notes, base blob shas, the
  edit as sent), `preview.avif` (720 px) and `before.avif` (the card before, for the Diff; `.webp` until 2026-11-10) under `previews/<request>/` on the orphan branch `previews`, one commit per run,
  rewritten as one fresh commit past 200 previews or 7 days. No Discord, no secret beyond GITHUB_TOKEN, nothing for the bot
  to do; previews are public like the repo. A red run is a bad request (nothing published), a bad edit (published as an
  input error) or a runner error, a failed install too (published as "try again"). By hand on the Mac, read-only on the
  clone: `python -m commands.card_preview --card "Mini Doomer" --edit edit.json --out /some/dir --clone
  ~/Desktop/TTSCardMaker` (stat 6-14 s, ability 26 s here; preview.png in the out dir is the full-size render).
- **Design and status:** EDIT_PIPELINE_DESIGN.md sections 8 (runner), 13 (S7) and 16 (previews); the PSD-edit ledger is
  docs/Campaigns/CARD_STANDARDIZATION_CAMPAIGN.md.

### Card guards (added 2026-10-22; TTSCardMaker's card-guards.yml Action; landed 2026-10-23 on AutoCroissant main 2ada357 and TTSCardMaker a7d1fe56, off while `CARD_GUARDS` is unset)

The push guards (`commands/card_guards.py` with `png_export.py` and `card_standards.py`; design and
failure table: docs/Campaigns/PUSH_GUARDS.md sections 8 and 10). On a push changing a card PSD or PNG: a PSD pushed
without its PNG gets the PNG the bake would make (owner's ruling 2026-10-22: the fork pinned at `cards-20261023`
renders the changed layers in the card's ICC export mode and the old PNG takes the change; the PSD's stored composite is
never written, only a cross-check that can refuse; a refusal is told as "PNG not made: ...; export it in Photoshop";
nothing when the PNG already shows the PSD, pushed before it, a new card's too), the pushed PSDs are checked against the
card standards (fonts, R7, until 2026-10-24: since then the font check's alone, branch work/py314) (the owner's easy fixes: R9's Txt2 sync until 2026-11-12, when R9 and its fix were deleted, owner; since 2026-10-25, R8's Single-line Composer, always set and never told: no comment, no post, only the bot commit's message "Single-line Composer on N cards"; box text that rewraps is redrawn and its PNG re-exported, as unsaid; R11 is told
(its exact-name rename was deleted 2026-11-12); R3 and R4 keep only the real issues, several visible Ability layers, a hidden one
with words the parser reads nowhere and a hidden or rasterized Name layer (kept unattended, for the owner to confirm): their
template layout was dropped by the owner on 2026-10-23), one commit comment, one Discord post to the standards channel
(`DISCORD_STANDARDS_WEBHOOK`; since 2026-11-11 ONE post per push with the card check's and the font check's notes, by the
check job's Tell Discord: only issues and notes new on a card, the role pinged only for a missing font) and at most one bot commit,
both right after the check since 2026-11-03 (owner: no wait, no environment; Follow up and Tell Discord are check job steps since 2026-11-22, the post and tell jobs before; `RECENT`, `QUIET_MARGIN` and `--quiet-from` removed 2026-11-04); until then after a 30-minute quiet window from the push (since 2026-10-24; from the push, not the check's end, since 2026-10-25, P-1:
the post job waited in the TTSCardMaker environment `card-guards-quiet`'s 25-minute timer, counted from the check's end, and
Land sleeps out the rest; no runner sleeps; a PSD saved without
Maximize Compatibility gets its PNG anyway, nothing told since 2026-11-07 (every save strips the merged image, the
render record keeps each card's look: psd_edit.use_record); docs/Campaigns/PUSH_GUARDS.md section 20). Since the owner's ruling of 2026-10-23 the bot's drawing refuses only past 25% bad;
a smaller miss is made and told in the comment and the bot commit ("made with a pixel difference ..."). On the 34
replayed commits the PNG is made on 29 and refused on 5 (PUSH_GUARDS.md sections 17 and 18). The comment and the post
carry each card's semantic PSD diff (`psd_diff`, 0a34292): "{login} pushed {card}{changes} with these issues: ...", the
changes cut to 120 characters on Discord and 600 in the comment. A new PSD pushed beside its PNG counts as current only
within 8 levels (`png_export.BESIDE_CUT`, owner); with no stored image, up to 300 px past it the PNG is kept, nothing
told (`png_export.KEPT_PX`; owner 2026-11-07: soft notes are no issue), past that redrawn.

- **The switch: repo variable `CARD_GUARDS`** (TTSCardMaker Settings > Variables, not a secret; any letter case). Unset or
  `off` (or any other value): the guards' own steps skip (the card and font checks in the same job still run and post at
  once). `on`: check, comment, post and land the PNGs and fixes. Rollout (owner, 2026-10-22): no variable, then dry
  dispatches, then `report` for about 3 days, then `on`; `report` mode was deleted 2026-11-12 (owner: only off/on, plus
  dry dispatches).
- **Dispatch (Actions > Card guards > Run workflow):** `dry_run` defaults to true (job summary and the `card-guards`
  artifact only: plan.json, report.md, discord.json, the planned PNGs and fixed PSDs, crops); `sha` checks one commit
  against its first parent; `cards` limits it; `all` audits every card PSD (about 40 minutes, always dry). `dry_run` off
  comments, posts and lands at once on the blob check alone (no quiet window), so it refuses ("still in its quiet
  window") while a push run of that commit, or of a later one, is unfinished: dispatch again once it has finished.
  `CARD_GUARDS` does not bind a dispatch: unset or off, a dispatch with `dry_run` off still comments, posts and lands. An
  author with no GitHub account is named by the git author name there, never the dispatcher.
- **Locally, read-only:** `python -m commands.card_guards check --clone <card repo clone> --after <sha> [--before <sha>]
  --repo MichaelJSr/TTSCardMaker --out <dir>` (any clone with the history; blobs it lacks come by API; without `--repo`
  it reads none of the icon font's earlier versions, so badge widths judge otherwise than the Action:
  ttscardmaker-companion §1.2), then `land --plan <dir>/plan.json --dry-run` or `--local <clone>` (commits there,
  pushes nothing). A bare `land` commits to TTSCardMaker with config.py's token, so it refuses a plan not checked with
  `--mode on` (exit 2). Needs the fork's psd-tools (`~/.venvs/ac-py314-fork`).
- **Re-runs:** "Re-run jobs" edits the same commit comment and never posts twice (the told mark on any guards comment;
  the lookup is tried 3 times, and a re-run that still cannot read the comments counts the push as told: neither its
  failure alert nor its post goes out, and its error says the push may be untold, so re-run again once GitHub answers).
  A re-run that fails in Check looks the mark up in the alert step, so a push already told gets no "was not guarded".
  The quiet window counts from the push, so a late re-run does not wait again. After a run that landed, the re-run finds
  its blobs on the branch ("already on the branch"), writes nothing and starts the card sync again with `bake=pending`
  (the first attempt's may not have started; the card sync's data commit starts the site build). A re-run (or a dispatch) that cannot read the branch tells no write as
  "not made" (an earlier run may have landed it); its comment says this run committed nothing.
- **Failures (2026-11-11):** a broken push run sends one message to the standards channel, "Card guards failed on <login>'s
  push <sha8>: <failed steps> <run link>" (no ping, no preview), unless its post went out whole and told it (a card error,
  a write that did not land) with the checks job, Follow up and Tell Discord sound. Once per push, across Card guards and
  Card sync: the alert leaves a commit comment holding `<!-- discord-failure-told -->` and posts nothing when one is there
  (no failure streak any more). A card the guards could not finish is told in the post and turns the run red ("Fail on card
  errors"); re-check it with a dispatch (`sha`, `cards`). When the card sync does not start after the
  bot's commit, the comment and the post say so and the run is red (its cron catches up; a re-run starts it
  again). Cancelling a run by hand (before the check job's 60-minute timeout, 150 for `all`, or the checks job's 40) sends
  no message.
- **Loops:** GITHUB_TOKEN pushes start no run (no actor filter since 2026-10-25); inside a range the guards skip the
  files only bot commits changed.

## 8. Artifact conventions — where files land

All paths relative to the CWD the bot was started from (= repo root, always).

| Artifact | Produced by | Location | Committed? |
|---|---|---|---|
| `reminder.json` | /set_reminder, /reminders, every firing (schema_version 2, `ReminderStore` in analytics.py) | repo root | NO (gitignored) — per-machine; production's copy is committed to `backup/reminder.json` (§9). Edit by hand only with the bot stopped |
| `reminder.json.tmp` | every reminder save (written, fsynced, then renamed over reminder.json) | repo root, normally gone within milliseconds | NO (gitignored). If a hard kill leaves one behind, delete it |
| `forum_votes.json` (+ `.tmp`) | /forum_votes and every step of the proposal forum (commands/forum_votes.py) | repo root | NO (gitignored) — per-machine, not backed up; a lost one costs no repeat ping, note or forward (the bot looks for its own message in the post, or in the results channel, first) |
| `repo_history.json` | startup and every /update_stats (commands/repo_history.py; a failed refresh retries on the next one) | repo root; its bare clone at `~/Documents/TTSCardMaker-history.git` | NO (gitignored) — per-machine, rebuilt from the clone if deleted |
| `stats.csv` / `stats.txt` | /export_cards (`as_csv` picks which) | repo root | NO (gitignored via `*.csv`/`*.txt`) |
| `rules.txt` | /export_rulebook | repo root | NO (gitignored) |
| Music downloads | /play | `music/`, named `%(title)s-%(id)s.%(ext)s` (restrictfilenames on); playlists get a `music/<playlist title>/` subfolder (music_player.py:52-53, 250-251) | NO (`music/` gitignored) |
| Temp PSDs | the card bake and card check on the bot's machine (when a PSD downloads whole) | OS temp dir via `mkstemp`; deleted after each parse. (Until 2026-10-25 startup deleted the ones a cut-off run left: `sweep_temp_psds`, c0fc117; the bot parses no PSDs since.) | n/a |
| Card bake work dir | card-sync.yml's Bake step (card_bake.run) | OS temp dir via `mkdtemp(prefix="card-bake_")` per run (`$RUNNER_TEMP/card-bake` on the Action), kept: edited PSD, merged PNG, before/after/diff crops, `report.md`, the rewritten edits file; the report is also posted in Discord as `card_bake_report.md` | n/a (commits go to the card repo) |
| Type emojis | /sync_emojis, startup sync, /update_stats on a changed tree | Discord-side application emojis owned by the logged-in bot identity; `type_emojis.json` (repo root) records each one's icon blob, per bot identity | NO (gitignored) — per-machine; if deleted, startup adopts the existing emojis as current |
| `card_data/` | startup, every /update_stats and card commands on use (commands/card_sync.py, `card_db.sync`) | repo root: the card repo's `data` branch's `db/` (`card_db.BOT_DATA_FILES`: `stats.json`, `old_stats.json`, `rulebook.json`; `manifest.json`; never `psd_details.json`, the build's and card tools' alone, a leftover deleted at the next data move) plus `sync.json` (the data commit held and its ETag); each file replaced atomically, the manifest and `sync.json` last | NO (gitignored) — the Card sync Action's output; delete it and the next sync fetches it again (about 3 MB) |
| `card_tree.json` | startup (read), every card list fetch whose tree or Card Edits.json changed (commands/query_card.py) | repo root: the card repo's last tree (paths and blob shas), its ETag and Card Edits.json's text, with a sha256; written atomically | NO (gitignored) — delete it and the next start fetches the tree whole |
| `.ssh/` deploy key | operator-provisioned | repo root | NO (gitignored) — per-machine, SECRET |
| Offline test suite | developers (`python -m pytest -q -n auto tests`, before a push) | `tests/` (goldens in `tests/goldens/`, re-pinned only by `tests/make_goldens.py`) | YES — code; never writes the reminder store |
| 2026-10-20 optimization-pass audits and regression scripts | the optimization pass (read-only audits; sandboxes in /tmp) | reports on (`docs/Finished/optimization-pass-2026-10-20/`: profile.md, network-robustness.md, network-speed-results.md, code-health.md, docs.md, refs_table.md); scripts in `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/` | YES — scripts on main (same commit as this row), reports on the archive branch only |

## 9. Reminders operations

Rewritten 2026-10-19; panel, on/off and `reminder.json` 2026-10-24 (commands/analytics.py, the panel UI in
commands/reminder_panel.py). Times are Pacific — `TIMEZONE = ZoneInfo("America/Los_Angeles")` (global_config.py:20), so
they follow daylight saving. `check_reminder` is queued once per second by its own loop, `process_reminders`
(main.py:920). History of what the rewrite fixed: autocroissant-failure-archaeology Entries 10.1 and 10.6-10.8. Flow
and invariants: autocroissant-architecture-contract. OJWikibot has a near-copy of this module (same parser, panel and
store shape; its own adapter block at the top of its analytics.py; no drift check).

### /reminders (the panel, anyone)

An ephemeral panel (only the invoker sees and uses it), soonest first, on the first reminder in this channel: an embed card (message,
command, next run in Pacific time, repeat, channel, creator, On/Off/⚠ problem), `◀ ↻ ▶`, a jump list (over 25
reminders: 23 per page plus earlier/later), and Reschedule (a form: when, repeat; `when` also takes a delay like
`30m`), Turn off/on, Delete (with a confirm) and New (a form: message, command, when, offset, repeat; created in this
channel as you). Reschedule, Turn off/on and Delete need an admin or the reminder's creator (no creator: admins only);
New needs an admin. An off reminder keeps its schedule and never fires; on again, a repeating one skips the runs it
missed and a one-shot whose time passed must be rescheduled first. Every click re-reads the list ("That reminder is
gone." when it fired or was deleted elsewhere). It closes after 10 idle minutes; after a restart open panels fail
("This interaction failed"): run `/reminders` again. A failed conversion shows in its footer.
Since 2026-11-10 the proposal forum's open posts show among them (§13), read-only: "Proposal forum · <title>", the
post's link, its vote ping (until done) and close times; Reschedule, Turn off and Delete are disabled (settings stay in
`/forum_votes`). None while the votes are off, or in another server. A post a person closed (as last seen) is left
out here and in `/forum_votes`' "Open posts" count.

### /set_reminder (admin only, main.py:238; the gate at :252; the panel's New does the same)

| Option | Accepts | Notes |
|---|---|---|
| `msg` | text | Posted in this channel when it fires (split into chunks if long) |
| `when` | `13:00`, `1PM`, `1:30PM` (case and spaces tolerated), optionally after `today`, `tomorrow`/`tmrw`, a weekday (3+ letters: `sun 3AM` = the next Sunday 3AM, never in the past) or a date (`2026-12-25 9AM`) | A bare time that already passed today fires right away, and the reply suggests `when:tomorrow ...` or `offset:1d`. A date in the past is refused. Blank `when` is allowed only together with `offset` (counts from now) |
| `offset` | number + `s/m/h/d/w`, combinable (`30m`, `1d12h`) | Added to the first run. Must be over 0 and at most 366 days (`MAX_INTERVAL`) |
| `frequency` | same format as `offset` | Repeat interval; blank = one-shot |
| `command` | `/name option:value ...` | Checked against the command's real slash signature when you create it: unknown options, wrong types and missing required options are refused with "✗ Reminder NOT set: <reason>". Quote multi-word values (`command:/query query:"The Freezer"`). Booleans accept true/false/yes/no/on/off/1/0 in any case. Positional values still work if they come before any `name:value`, but named options are clearer. Stored in canonical `/name option:value` form |

At least one of `msg` / `command` is required. The reply looks like: "Reminder `a1b2c3d4` set for
**2026-10-25 03:00 PDT (in 5 days)**, repeats every 1w, runs `/sync_emojis` with your permissions.
Output goes to this channel."

**Removed options and commands are refused, not dropped** (the `RETIRED_OPTIONS`/`RETIRED_COMMANDS` shims were removed 2026-10-25). A reminder naming an option its command no longer has (e.g. /update_stats `use_local_repo`) fails binding like any unknown option; one naming a removed command posts "`/x` is not a bot command" when due. The only live reminder has no command.

Copy-paste examples:

```
/set_reminder when:22:00 frequency:1d command:/update_stats
/set_reminder when:sun 3AM frequency:1w command:/sync_emojis
/set_reminder when:tomorrow 9AM msg:Game night tonight!
```

The first is stored as `/update_stats`. The second is a weekly full emoji sync, only an example: the live one (f590a57e) was removed on 2026-10-20 because /update_stats keeps emojis current
(section 11).

### Whose permissions a reminder uses

- A reminder runs **as its creator**. It stores `creator_id`/`creator_name`, and the fake interaction it fires
  with carries a stand-in user with that id (`_ReminderUser`, analytics.py:95). The slash wrapper's own
  `lacks_admin` therefore runs again at fire time: if the creator has left `ADMINS`, an admin command replies
  "You do not have permission." in the channel instead of running.
- **Reminders with no creator** (saved before 2026-10-19) run as an unknown non-admin user since 2026-10-26: their
  admin commands are refused. `/reminders` labels them "unknown". Re-create one to give it a creator.

### When things go wrong

| Situation | What happens |
|---|---|
| The command crashes | "⚠ Reminder `<id>`: `/<name>` failed (<Error>: <text>)" in the channel; the reminder still repeats |
| The stored command no longer resolves (command renamed, option removed) | The message (if any) still posts, then "⚠ Reminder `<id>` skipped its command: <reason>. Re-create it, then `/remove_reminder reminder_id:<id>`." The reminder still repeats or completes normally |
| Channel deleted or no longer visible | Skipped, with a terminal log line. A repeating reminder moves to its next slot; a one-shot is retried every hour (`CHANNEL_RETRY`) until the channel is back or you remove it |
| Bot was offline, or stalled, past one or more runs | A one-shot fires right after startup. A repeating reminder fires once, then jumps straight to its next future slot. Missed runs are not replayed |
| A reminder crashes the scheduler itself, or its stored data is unreadable | Only that reminder stops (its `problem`, e.g. "crashed the scheduler"); `/reminders` shows "⚠ <problem>". Reschedule it (clears the problem) or delete it |
| reminder.json unreadable at startup | Reminders are OFF for the session and the file is left untouched. Every reminder command replies "✗ Reminders are off: ...". Fix it, or move it aside and restart for a fresh schedule |
| Two scheduler passes overlap | The second is skipped (single-flight lock), so nothing double-fires |

### /remove_reminder, persistence

- **/remove_reminder** `reminder_id`: the shortcut of the panel's Delete (admins, or the reminder's creator; anyone
  else gets "✗ Only an admin or the reminder's creator can change it."). Case and backticks are ignored.
- **Persistence**: `reminder.json` (`ReminderStore`, schema_version 2) is rewritten atomically on every change
  (temp file, fsync, rename, fsync of the folder). Per guild a list of reminders in creation order: `id`,
  `channel_id`, `msg`, `when` (ISO with that instant's Pacific offset; read back into Pacific, so a daily 05:00 stays
  05:00 across daylight saving), `frequency` (seconds or null), `command`, `enabled`, `creator_id`, `creator_name`,
  `v` (`REMINDER_VERSION`), `problem`; ids are text. A save is canonical (a no-op save changes nothing). An entry
  with an older `v` is migrated on load: its command is rewritten to canonical form keeping what it actually did,
  (retired options were stripped here until 2026-10-25; now none are).
- **The conversion (once, 2026-10-24; its code removed 2026-10-25)**: the first start found no `reminder.json`, loaded `reminder.pkl` as before,
  writes `reminder.json`, reads it back and compares every field, and only then renames the pickle
  `reminder.pkl.bak`. Ids, creators, schedules and commands carry over (the cutover's `/remove_reminder` of
  d2664752 and 054b5933 still works). On any failure the half-made JSON is removed and the session keeps running
  and saving from the pickle (the panel footer and /set_reminder replies say so). The pickle path goes once every
  host has converted.
  Per-machine file: reminders DO NOT
  follow a machine handoff (section 6 step 6).
- **Backup** (2026-10-25, commands/backup.py): 10 s after a save (and once at startup) the production service
  (systemd's `INVOCATION_ID`; a dev run never) commits the file to `backup/reminder.json` on main from a separate
  shallow clone, `~/Documents/AutoCroissant-backup`, pushed over SSH (the GitHub tokens can't write this repo); 3 tries
  when main moved. A failure prints "Backup: reminder.json not committed" and changes nothing else. Restore: copy
  `backup/reminder.json` over `reminder.json` with the bot stopped. Pull before pushing main: these commits land there.
- **Not yet observed live** as of 2026-10-19 (docs/BUGS_AND_IMPROVEMENTS.md V2): watch the first startup's migration
  lines and the first firing.

## 10. Guild admin quick table

| Command | Gate | Notes |
|---|---|---|
| `/purge [user] [num] [bulk]` | admin (since 2026-10-22) | Deletes messages in the current channel; defaults to the BOT's own messages, num 100 (`-1` = up to 1,000,000); `bulk:True` is faster but needs the bot to have Manage Messages (main.py:715-730; the gate at :725). A reminder cannot run it (`user` has no default) |
| `/list_guilds` | admin | Name, ID, member count per guild |
| `/leave_guild guild_id` | admin | Numeric ID required |
| `/list_guild_channels guild_id` | admin | Works with default intents |
| `/get_channel_messages guild_id channel_id [limit]` | admin | Default 50, `-1` = all (1M cap); text channels only; oldest first; permission failure -> "I don't have permission to read messages in that channel." |
| `/react reactions [message_id]` | none | Space-separated emojis (`👍 👎` or `<:custom:1234567890>`); no id = most recent message; replies "Added X/Y reactions..." |
| `/sync_global` | admin | Section 4 |

## 11. Type emojis (/sync_emojis)

Added 2026-10-19 (`commands/type_emojis.py`). The bot turns `[fire]`-style tokens in its
replies into emoji icons. As of 2026-10-19 only `/query_rulebook` uses this; it now sends plain escaped
text instead of a code block, because code blocks don't render emojis.

- **What gets uploaded**: Discord *application* emojis (owned by the bot application, usable wherever the
  bot posts, not guild emojis) made from the PNGs in TTSCardMaker `Types/` (35) and `Types/Stars/` (56) on the
  card repo (`MichaelJSr/TTSCardMaker`, branch main), plus a crossed-out `<name>_no`
  copy of each `Types/` icon (35): **126 emojis** as of 2026-10-19. Names and images: see the rules below.
- **They belong to the logged-in bot identity.** On the dev Mac that is "Waxwell" (2026-10-19); the
  production AutoCroissant identity has its own set, uploaded on its own first startup. Same token on two
  machines = same emojis.
- **Startup**: `init_type_emojis` uploads only the MISSING ones (none deleted, none re-uploaded), records existing
  emojis that `type_emojis.json` lacks as current, and loads the token map. Terminal line: "Type emojis: 126 icons and crossed-out variants in <repo>, N uploaded, 126
  ready." Until it finishes, or if it fails ("Emoji sync failed: ..."), tokens stay as plain text.
- **/update_stats keeps them current** (2026-10-20): after a changed, complete tree of the card repo
  (never on "Nothing changed", never from a tree without `Types/` icons),
  `sync_changed_emojis` compares each icon's blob sha with `type_emojis.json` (bot application id -> {emoji
  name -> blob it was made from}, gitignored) and replaces only emojis whose icon is new or edited (with its
  `_no` copy), deletes the ones whose icon is gone, and says one line: "Type emojis: 2 updated, 1 removed"
  (silent when nothing changed; no Discord call then). Icons download from raw links (commit-pinned when
  repo_history knows the blob) and are checked against the blob sha; only a lagging raw main falls back to
  the git/blobs API, so syncs cost no API quota. An emoji with no recorded blob (first start after deploy,
  JSON deleted, a new bot identity) counts as current, so nothing is re-uploaded; an icon edited meanwhile
  needs `/sync_emojis refresh:True`. On any failure the tree ETag is dropped and the line ends "(next
  /update_stats retries)".
- **/sync_emojis `[refresh]` `[prune]`** (admin only): the manual full sync, reported in the channel. Uploads
  missing icons and icons edited since their emoji was made; `refresh:True` re-uploads every icon.
  `prune:True` deletes bot emojis whose icon is no longer in the repo; without it they are only listed ("No
  longer in Types/ (kept, use prune:True to delete)"). It retries failed uploads (not deletes) right away.
- **Rendering rules** (`render_type_tokens`): a known token becomes its emoji; `[fire:no]` becomes the
  `fire_no` emoji, or 🚫 followed by the fire emoji if `fire_no` doesn't exist; unknown brackets such as `[X]`
  or `[Status]` stay as text.
- **Naming and image rules** (needed when a Types/ file is renamed): lowercase; dots and apostrophes
  dropped; any other run of non-alphanumerics becomes `_`; at most 32 characters, cut at a word boundary
  (`thunderfury_blessed_blade_of_the`). Images are 128x128 transparent PNGs, the icon cropped to its visible
  pixels and centered; small pixel art is enlarged nearest-neighbor so it stays crisp; `_no` adds a red ring
  and slash in the same red as the font's `:no`. The font side of these names: ttscardmaker-companion.
- **Requires discord.py 2.5+** (application-emoji API; `requirements.txt` says `discord.py>=2.5`).
- Startup and /update_stats syncs run live on the jetson. `refresh:True` was checked offline on 2026-11-10 (the real
  code and icons, a fake client with Discord's emoji rules): 126 re-uploaded, none refused.

## 12. The bot reads Card sync's data

Built 2026-10-22 (design docs/Campaigns/DATA_BUILD_ACTION.md §11 and §14 steps 8 and 10), switched on at the cutover
(2026-10-24 23:02, the `CARD_SYNC` constant, then `True`) and the only path since 2026-10-25 (step 10: the constant, the
pickle fallback and `/push` removed; the jetson's root pickles are deleted by the pull). The owner's reminders: 05:30 /push
(054b5933) and 05:00 /update_stats (d2664752) were to go at the cutover; a /push reminder left now posts that the command
now posts "is not a bot command": `/remove_reminder reminder_id:054b5933`. The 30-minute `/update_stats` reminder (be1b0bcd) is not needed for
fresh data (card commands refresh on use, below); it still posts new builds' problem cards to its channel.

**What each command does** (commands/card_sync.py):

| Command | What it does |
|---|---|
| startup (`init_psd`) | `card_data/` loaded (no network; a copy a sync left half-written loads with no commit, so the sync reloads it whole), then one sync; with neither (GitHub down at a first start), no cards until a sync works. The startup sync queues nothing: on_ready queues the card list, image links and emojis itself |
| card commands, on use (2026-10-25, owner: "Refresh on use") | `/query`, `/query_ability`, `/query_rulebook`, `/fonts`, `/export_cards`, `/export_rulebook`, `/list_orphans` (`card_sync.READERS`) and every autocomplete: main.py's `on_interaction` (and a reminder firing one of them) calls `card_sync.on_use`, which on the event loop only reads the clock and, when no look ran for 2 minutes (`REFRESH_SECONDS`; the process start, startup's and every /update_stats sync count, so none runs beside startup's), queues `card_sync.check`. That runs in the command queue's thread, beside the reply: the same sync as /update_stats (one conditional request, a 304 when nothing moved), quiet (a reload's "Card data built …: N changed …; reloaded." goes to the console only; its counts and problem cards are kept, `_unreported`, for the next /update_stats reply, a reminder's too), then on a reload the same refreshes; with nothing moved, the website's card ids alone (one conditional request to the site, so a new card's "Card page" link appears once the site has it). **The reply that triggered it uses the data already loaded; the next one has the new data**: /query and autocomplete must answer within Discord's 3 seconds (autocomplete on the event loop), and a reload's card list and query tables are rebuilt after the swap, so waiting would slow every reply and still answer half-new. One look at a time: skipped while a sync runs (it is the look) or a force_update/cards run is followed (its own sync loads the run, with its counts and problem cards); a failed look is logged ("Card data check failed (…); keeping the loaded data"), never said, and the command is untouched. New data is thus seen within 2 minutes of use after the data commit (Card sync lands it 30 minutes after a card push). The 30-minute /update_stats reminder is not needed for fresh data; its only remaining use is posting new builds' problem cards on its own (otherwise the next /update_stats shows them) |
| `/update_stats` | `card_db.sync`: one conditional `GET repos/MichaelJSr/TTSCardMaker/commits/data` (sha media type, `If-None-Match` from `card_data/sync.json`; a 304 is free); on a new commit its `db/manifest.json` and only the data files whose sha256 differ, raw at that commit, each checked against the manifest and parsed before any is written. Then the database is reloaded from JSON, never a pickle, and the card list (a 304 when the tree is unchanged), query tables, type emojis and image links are refreshed |
| `/update_stats` reply | "Card data built 12 min ago from TTSCardMaker@1a2b3c4d (run: <…>): 1 new, 3 changed, 2 new art, 1 renamed, 1 archived; reloaded." (Card sync's words, `card_sync.COUNTS`: new art = only the PSD blob differs, moved = only the path, renamed = a gone card whose archive tag's renamed_to is a card now; parser-version stamps alone count as no change; counted against the database it held at the last reply, so a check's reload in between is counted too; duplicates left out), "Card data is already current: built …", or "Card data loaded: built …" (it held no data). Then, when they apply: "Re-parse in progress: N cards still to re-parse"; "Could not read N PSDs (…)"; "The card repo has card changes not in the data yet: the next card sync picks them up within minutes of the push (website edits are baked into the PSDs 30 minutes after the first card push of a burst)" or "the card sync under way picks them up (<run>)" (any unfinished run counts; one compare request: a 422, GitHub giving up on a big diff, counts as changes, and any other failed compare drops this line only); "The last card data build failed: <run>; the bot keeps the last good card data" and "The last bake and save failed: <run>; website edits wait for the next one" (each lane's outcome in the newest of the last 5 runs where its job ended, read from the jobs list, one request a run: a cron that ran only the data lane does not hide a failing bake; dry runs and cancelled jobs left out). `output_problematic_cards` shows the new builds' `manifest.problems` (only when new data loaded since the last reply, by this sync or a check) |
| Card sync's clock (2026-10-24, owner: "Move it into GitHub", a fixed window; split 2026-10-25, owner: "pushes to any branch other than main do not need to wait") | `/update_stats` starts no run: card-sync.yml has a `push` trigger on the card inputs (`card_sync.card_input`'s paths, the hand-edited save). Two lanes a run. **Data** (job `data`, "Card data", group `card-data`): at once on every push, cron and dispatch (not a retry): re-reads main's head, commits `data`, posts the changelog, dispatches the site, so the bot and the website have a push within minutes. **Main** (job `main`, "Bake and save", group `card-main`): a card push's goes at once (owner, 2026-11-03: the 30-minute window and environment `card-sync-quiet` are gone; job `Quiet window` now waits only for that push's guards): it syncs main's head, one lane at a time (a newer pending one replaces an older one); a push's lane needs no timer job since 2026-11-14 (it starts with its data job), so a push made while another lane holds `card-main` queues behind it (one that lane already synced finds nothing to commit). The main lane bakes (`--pending`; the per-card RECENT guard removed 2026-11-04), updates the save and commits M to main (fast-forward only), re-pins the baked PNGs' save links (a second commit), then job `after` ("Card data after the bake", group `card-data`, no wait) re-reads M into `data` without the dispatch's inputs and dispatches the site (every data job passes `card_data --own` the lane's `Card sync:` commits since the last build, so M's push posts as "Website edits baked into the PSDs" whichever reads it first). A failure tells Discord once per failing streak of its lane. A live run with work left dispatches the next run itself (since 2026-10-25, TTSCardMaker 3ca08fda; job `chain`: at once for a re-parse in progress, unmerged bake records, edits over the cap (chain=wait, for edits held by a recent push, removed 2026-11-04); it stops after 3 runs without a commit, or 12). The cron is one hourly safety run at :17 (GitHub starts it late or not at all; `0,30` until then): the data lane, and the main lane for put-off website edits (over the 40 cap) or card commits since the last run whose Bake and save succeeded; its main lane rides along with a push run's unfinished Quiet window job (DATA_BUILD_ACTION.md's status notes). The bot refreshes its copy of the data on use (above; until 2026-10-25 a 30-minute /update_stats reminder did) |
| `/update_stats` from a reminder | quiet: the first line goes to the console only, unless the sync failed or new data has problem cards |
| `force_update` / `cards:` | admin only (a non-admin gets "You do not have permission.", a non-admin's reminder too). Dispatches Card sync with `ACTIONS_TOKEN`: `dry_run=false` and `full=true`, or `cards=<names>`; the run comes from the dispatch reply (`return_run_details`). The run's **Card data job** (jobs list; the run itself only while it lists none) is looked at every 15 s for 30 minutes at most, its state ("waiting for its turn", "running: Build") edited into the reply for its first 14 minutes (Discord's interaction lasts 15; a reminder's run gets none). Once it ends, "Card sync run's card data finished" (or "ended (failure)") and the sync, without waiting for the run's Bake and save (since 2026-10-25). A full re-parse continues over the next scheduled runs (the "Re-parse in progress" line) |
| a cancelled run | judged by its Card data job: group `card-data` keeps one pending, so a newer run's (a push's, the cron's) replaced it before it started (no steps, even while the run's main lane runs): dispatched once more; said ("replaced by a newer request (<run>) … ask again once it is done") when another dispatch (not Card sync's retry) is unfinished, and "was cancelled." when it was seen running or nothing newer exists (cancelled by hand). A second cancel is said. Since 2026-10-25 Card sync's own retry ("Card sync (retry)", main moved during the bake) redoes only the main lane, so the run's data stands and the retry is not followed (until then a green run whose data was dropped was followed by its retry) |
| no `ACTIONS_TOKEN` | the reply links the Action and gives `gh workflow run card-sync.yml -R MichaelJSr/TTSCardMaker -f full=true -f dry_run=false` (or `-f cards="…"`), then syncs. A refused token (401, 403, 404) is said the same way, a rate limit as one, and a dispatch with no answer as "the run may have started: look on <Action> before asking again"; the token is never printed |
| `/update` | pull, then restart (section 5) |
| `/pull` | a conflict takes the remote's file for every path ("AUTO-RESOLVE: Merge conflict resolved (accepted remote)"). Normally a fast-forward: the bot's clone commits nothing (its backups go from a separate clone, §9) |
| `/fonts` | from `card_data/manifest.json`'s fonts report (since 2026-11-11; the build judged each current card PSD's fonts against MDW/Fonts in psd_details.json): `**font**: card (layers)` per font with `supplied: false`; a PSD without a record, or with fonts not judged, is an error line (10 shown). First line "From the card data (built …): N card PSDs." |
| `/update_metadata`, `/mass_replace`, `/alias`, `/bake_cards`, `/update_tts_save` | retired 2026-10-25 (branch `archive/discord-edits`): cards are edited on the website (its Rename everywhere replaces /mass_replace); Card sync bakes and updates the TTS save. A reminder running one posts "`/<name>` is not a bot command" (the "was retired" shim was removed 2026-10-25) |
| `/website` | "**Card browser:** <site>/ Editors fix card data there; the card sync brings it to the bot within minutes and to the card pictures a few minutes later." |

**API cost:** one conditional request per sync (free when nothing moved), so at most one per 2 minutes of card commands
on top of /update_stats; raw downloads on a new commit are not API calls;
every /update_stats that replies adds two status requests (the run list, a compare; a reminder's adds none); a followed
run about two requests per look.

## 13. The proposal forum (/forum_votes, 2026-11-09)

commands/forum_votes.py, owner's spec 2026-11-09. In the watched forum (default 1569539619471499324):

| When | What the bot does |
|---|---|
| a post is made (`on_thread_create`), or found open at a start / when turned on / another forum set (active posts without Closed, and archived ones not locked and without Closed) | the tag Open if missing; 👍 👎 :abstain: on the first message |
| 6 days after the post was made | "<@&role> please vote on this change. Voting closes in 24 hours." (the hours left; "now" when overdue; that role only may ping); tag Closing Soon |
| 7 days | "Voting is closed. Most votes: 👍 (5)." (any emoji, the bot's own vote and :abstain: not counted; ties all named; "No votes."); a winner that is not 👎 (and does not tie with 👎) gets one message in the results channel (default 1087579710428565526): "Most votes: 👍 (5). <post link>" and the proposal's first message quoted below it (cut to 2,000 characters; no forward since owner 11-09: the link shows the title); Open and Closing Soon off, Closed on; locked and archived |

Steps already due run at once, in order (an old post found open is pinged, then closed). A deleted post leaves
`forum_votes.json` at once (`on_raw_thread_delete`), else at the next start or within the hour (the open posts the
gateway does not list are read: only Discord's Unknown Channel drops one; any other error keeps it, logged once). A
post given Closed or locked and archived by a person is dropped; a post a person only locks waits (no step runs) until it is unlocked,
then its overdue steps run. Each part is recorded in `forum_votes.json` when done, so a restart repeats nothing. The
tags and the lock need **Manage Threads** in the forum (the bot's role; tags on a person's post, lock, archive): without
it, or when Discord refuses one, that part WAITS (since 11-16: logged once, `Forum votes: post N: lock waits (...)`, kept
in the post's `waiting` list, tried again every pass, never recorded as done; `/forum_votes` shows "⚠ N posts wait"); the
note and winner message still go, and the post closes at the first pass after the permission is granted (Open and
Closing Soon, moot by day 7, are skipped). Any other part Discord refuses for good (a 4xx such as the 20-reactions
limit) is logged once (`... reactions failed: ...`) and skipped, so the later steps still run; a server error, rate
limit or network failure is retried next pass (5 minutes). A failed winner message is logged and the close goes on; the
winner message is sent once (after a restart mid-close the bot finds them in the results channel's
last 50 messages). A failed listing of the forum's archived posts at a start is asked again every pass until it works.

- `/forum_votes` (admin): no options show the state; `enabled`, `forum`, `role`, `results` (IDs or mentions) change it.
- One bot identity per server: a second identity running the votes (the Mac's Waxwell) skips a ping, note or
  winner message any bot already sent, but adds its own 👍 👎 :abstain:, which the other identity counts as votes (only
  the counting bot's own reaction is taken off). Turn it off there before its first start: `forum_votes.json` holding
  `{"schema": "autocroissant.forum-votes", "settings": {"enabled": false}, "posts": {}}`.

## When NOT to use this skill

- Building or fixing the Python environment, ffmpeg/opus, the requirements files ->
  **autocroissant-build-and-env**.
- Something is BROKEN (won't start, commands missing, silent bot, stats look wrong, music
  failures) -> **autocroissant-debugging-playbook** (this skill only tells you what healthy looks like).
- Changing code, data-in-git decisions, what may be committed, force_reset approval ->
  **autocroissant-change-control**.
- The story behind the local-mode bug and other incidents -> **autocroissant-failure-archaeology**.
- The icon font, the card website, and Types/ icon naming on the TTSCardMaker side ->
  **ttscardmaker-companion**.
- How reminders and type emojis fit the queue architecture (flow, invariants) -> **autocroissant-architecture-contract**.
- Judging whether an update's output is GOOD (golden cards, diff review, problem-count gates) ->
  **autocroissant-validation-and-qa**.
- Script usage details for inspect_card_data/diff_stats/parse_one (the card data, historical pickles) -> **autocroissant-diagnostics-and-tooling**.
- What a config field or module constant means -> **autocroissant-config-and-flags**.

## Provenance and maintenance

Written 2026-07-11 against the working tree at commit 284d13c ("PICKLE"); sections 1, 5, 7, 8, 9, 11
and the line numbers in 3, 4 and 10 re-verified 2026-10-19 against HEAD a7a4bb3 plus the uncommitted
working tree (adds commands/type_emojis.py); sections 1, 3, 5, 7, 8 again 2026-10-20 (HEAD
9fb3093), and sections 1, 3, 7, 8 and the line numbers after that day's optimization pass. Every claim was verified by
reading main.py, commands/update_bot.py, commands/analytics.py, commands/management.py,
commands/help.py, commands/psd_analyzer.py (and since the split repo_traverser.py, github_api.py; since 2026-10-22 card_data.py),
commands/query_card.py, commands/music_player.py,
commands/utils.py, global_config.py, and .gitignore. Line numbers drift —
re-find volatile facts with these before trusting them:

| Volatile fact | Re-verify with |
|---|---|
| on_ready order / loop starts / startup prints | `grep -n "queue_command(\|_start(loop)\|Bot initialization complete\|Reconnected" main.py` (133-137 queued, 125/140 starts, 126, 142) |
| No card toolchain in the jetson venv (2026-11-11) | on the jetson: `readlink ~/venvs/autocroissant` (`autocroissant-bot-3.14.10`); `~/venvs/autocroissant/bin/pip freeze \| grep -ciE "psd-tools\|scipy\|fonttools\|cython"` (0) |
| Shadow state | `gh run list -R MichaelJSr/TTSCardMaker --workflow card-sync.yml --limit 5`; `gh api repos/MichaelJSr/TTSCardMaker/branches/data` (404 until the first live run) |
| Slash-command count (46 on 2026-10-25: five Discord edit commands retired, then /push; 52 on 2026-10-21) | `grep -c "@tree.command" main.py` |
| Members intent off, so no /list_guild_members (removed 2026-10-20, C6) | `grep -n "Intents\|list_guild_members" main.py` (Intents lines only) |
| /restart_bot still ungated | `grep -n -A4 'name="restart_bot"' main.py` |
| /update stops loops first | `grep -n -B2 -A6 'name="update"' main.py` |
| startup.sh still absent from repo | `ls startup.sh; git ls-files startup.sh` |
| execv/execl fallback | `grep -n -A4 "def restart_bot" commands/update_bot.py` |
| /pull merge strategy (theirs on a conflict) | `grep -n "\-\-rebase\|--theirs\|AUTO-RESOLVE" commands/update_bot.py` |
| Push remote is ssh | `git remote -v` |
| update_stats options are output_problematic_cards, force_update, cards (local mode archived 2026-10-20) | `grep -n -A4 "def slash_update_stats" main.py`; `grep -n -A4 "^def update" commands/card_sync.py`; `grep -rn "use_local" main.py commands/` (finds nothing since 2026-10-25) |
| Local traversal archived on its own branch, not in main | `git cat-file -e archive/local-update-stats:archive/local_update_stats.py && echo archived`; `ls archive 2>/dev/null` (nothing: main has no archive folder) |
| No reminder retirement shims (removed 2026-10-25) | `grep -n "RETIRED_\|_drop_retired" commands/analytics.py` (nothing); `grep -n "^REMINDER_VERSION" commands/analytics.py` (3) |
| The legacy /update_stats path is gone (2026-10-25) | `grep -c "def update(\|legacy\|_commit_page" commands/card_data.py` (0, 0, 0); `ls commands/repo_traverser.py` (absent) |
| Reminder formats, limits, defaults | `grep -n "^TIME_FORMATS\|^WEEKDAYS\|^MAX_INTERVAL\|^CHANNEL_RETRY\|^INTERVAL_UNITS" commands/analytics.py` |
| Reminders run as creator; changes gated | `grep -n "_ReminderUser(\|def can_edit\|Only an admin or the reminder" commands/analytics.py` |
| Reminder files ignored | `git check-ignore -v reminder.json reminder.json.tmp` |
| TTS save wiring (none in the bot since 2026-10-25) | `grep -c "tts_save" main.py` (0) |
| Type emoji sync wiring | `grep -n "init_type_emojis\|sync_emojis" main.py`; `grep -n "^EMOJI_SIZE\|^MAX_NAME_LEN\|^NO_SUFFIX" commands/type_emojis.py` |
| Font check wiring (/fonts from the card data; the Action is a step of TTSCardMaker's card-guards.yml) | `grep -n "fonts_text\|name=\"fonts\"" main.py`; `grep -n "^ROLE_ID\|^FONT_NOTE" commands/standards_post.py` |
| Card check (CLI only; no main.py or help.py wiring; the Action is a step of TTSCardMaker's card-guards.yml) | `grep -c "card_check" main.py commands/help.py` (0, 0); `grep -n "^LINE\|^CLOSING" commands/card_check.py` |
| Card bake wiring (none in the bot since 2026-10-25) | `grep -c "bake_cards" main.py` (0); `ls commands/card_runner.py` (absent) |
| Data branch, card_data/ / timezone | `cat global_config.py` |
| Per-machine files | `cat .gitignore` |
| Music/export paths | `grep -n "MUSIC_BASE_DIR\|outtmpl" commands/music_player.py; grep -n "EXPORTED_" commands/psd_analyzer.py` |
| No switch any more (step 10) | `grep -rn "CARD_SYNC" global_config.py main.py commands/ \| grep -v changelog` (nothing) |
| Card/rulebook counts, newest card timestamp | `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py` (reads card_data/) |

Maintenance: update the date stamps and counts above whenever the card data moves a lot or commands
are added. If local mode is ever revived from branch `archive/local-update-stats`, it must first stop comparing
mtimes with commit dates (B6); then revisit section 7's operating rule and the removed-options note in
section 9, keeping the pointer to autocroissant-failure-archaeology for the history.

2026-10-20 (later): the optimization-pass pointers above moved from `~/Documents/ac-optimization/` to
`.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/` (scripts) and `docs/Finished/optimization-pass-2026-10-20/` (reports).

2026-10-21: the queue drains tick every 0.1 s and `process_reminders` is the 1 s reminder heartbeat (section 1); main.py line numbers re-pointed (review: on_ready start range, /update range). Review: the "Loaded N cards" print is query_card.py:472 (:1237 on 2026-11-23).

2026-10-21 (later): `/fonts` added (section 7's Font check subsection, section 8's `font_names.json` row, 51 commands). main.py grew by eight
lines at :278-285 (the /fonts block; its font_check import is lazy, so fontTools loads only when /fonts runs): every main.py citation in
this file re-pointed by grep the same day (review). The Action sends the Discord message before the commit comment (review).

2026-10-21 (audit fixes): `--all` parses in a process pool (section 7's standalone line re-measured); the TTS save commit path is
commands/git_commit.py (section 7's by-hand paragraph). main.py's /fonts block (:278-285) unchanged in size: the lazy import now binds the
module, not a shadowing name.

2026-10-21 (titles): section 7 gained the one-time re-parse paragraph (PARSER_VERSION 2 reads the printed title; ~813 downloads on the next /update_stats).

2026-10-21 (review): section 7 notes that `/query` titles its embed with the printed title (`query_card.printed_title`; 157 cards, case/spacing-only ones shown as printed per the user; printed titles join the name lookup); psd_analyzer.py `init_psd` :478; repo_traverser.py `update_stats` :472, `_send_summary` :443, the `UPDATE_RATE` check :391.

2026-10-21 (S7): `/bake_cards` and the edits-file notice (section 7's Card bake subsection, section 8's work-dir row, 52 commands: main.py grew by 17 lines at :21 and :399-414, every main.py, repo_traverser.py and help.py citation in this file re-pointed by the old-to-new line map). The automatic bake is a dry run under the PSD hold; one live runner when it lifts.

2026-10-21 (hook removed): the edits-file notice is gone, decided by the user: the Action is the one live runner, the jetson a manual fallback (/bake_cards only; nothing in the bot queues a bake). Section 7's Card bake subsection, section 8's work-dir row and the wiring row rewritten; repo_traverser.py lost its last two update_stats lines (:541-542), so no cited line in this file moved.

2026-10-21 (details): section 5 (/push adds psd_details.json; /pull keeps it; the /update message), section 7's PSD details subsection, section 8's `psd_details.json` row; repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-21 (card check): section 7's Card check subsection (commands/card_check.py, CLI only; TTSCardMaker's card-check.yml staged in /tmp/card-check until the orchestrator commits it) and its wiring row; nothing in main.py or help.py changed, so no cited line moved. Same day: the subsection no longer says the website shows the validator's notes (only the parser's own reach the site's Parser notes); the error-line sentence names MDW/Markers PSDs and failed API calls (exit 0 kept).

2026-10-22 (data build): /update_stats' traversal moved to commands/card_data.py (`card_data.update`, legacy mode);
the entry point, summary, download, temp-file and re-parse citations and the re-verification greps re-pointed; the
saving bullet names the per-PSD failure messages (an unreadable PSD, a failed commit lookup) that replaced a whole-run
abort.
2026-10-22 (one commit per run): section 7's Card bake subsection says one commit per run and that card-edits.yml bakes live every 30 minutes behind its `pending` gate; no cited line moved. Same day: the 40-card cap and the failed-run Discord message, then `--pending` and once-per-streak messages.
2026-10-22 (bake --local): section 7's Card bake subsection gains the `--local` bullet; no cited line moved.
2026-10-22 (cutover, bot side): section 12 (the `CARD_SYNC` switch, off until the cutover commit; commands/card_sync.py and
`card_db.sync`), pointers in sections 5, 7 and the Font check subsection, the `card_data/` row in section 8 and a
re-verification row. main.py grew by 13 lines (an import at the top, the switched texts at /pull, /push, /update, /website and
/update_stats, the option gate) and update_bot.py by 14: cited lines after those points drift; re-find them with the greps.
2026-10-22 (card guards): section 7's Card guards subsection (the CARD_GUARDS switch, dispatches, re-runs, the failure alert); no cited line moved.
2026-10-22 (card guards, review 4): the Card guards subsection gains the any-case switch, the refused dispatch, the dispatch's author, the streak artifact and the unread-comment re-run; the Card bake `--local` bullet no longer calls card-sync.yml planned; no cited line moved.
2026-10-22 (card guards, review 5): the Card guards subsection gains the dispatch outside CARD_GUARDS, `land`'s refusal of a non-`on` plan, the retried lookup, the alert's own lookup on a re-run, the re-run's window and the unstarted site build; no cited line moved.
2026-10-22 (card guards, review 6): report mode tells the PNG it would make, R11 told until the owner says yes (AUTO_FIX), a PNG pushed before its PSD, a re-run's unread branch and refresh, a cancel by hand; no cited line moved.
2026-10-23 (card guards, review 7): a new card's PNG pushed before its PSD is current too; no cited line moved.
2026-10-23 (docs drift): section 1's startup sample is the jetson journal of 10:36 (764 cards, `Repo history`, emojis
ready) with the sweep and reconnect lines; the init table gains `sweep_temp_psds` and the run-once rule; section 3's
production paragraph names the deploy window, the one-sitting rule, the fork reinstall and the journal check; section 5's
gate reads history; section 7 gains range reads, the History cleanup and recovery subsection, the new archive messages,
the .mailmap authors bullet, today's problem baselines and the bake's current refusals (soft parity, refused layers, line
splice; the jetson has the fork and fonts_cache); the card guards and card check headings say landed; section 8's temp-file,
fonts_cache and bake rows; section 12's status, step 1 done and the seed precondition; every main.py, update_bot.py,
card_data.py, psd_parser.py, query_card.py, psd_analyzer.py and analytics.py citation re-pointed at 2ada357.
2026-10-23 (BUG 2, work/fx-rebuild): section 7's Card bake subsection gains the Ability FX layers bullet (the bake runs Effect Layers.jsx's Update all; unstyled word layers still refuse); no cited line moved.
2026-10-23 (BUG 2 review, work/fx-rebuild): the Ability FX bullet names the two new refusals (a badge typed as text on a badge card; Goofy's whole-word "1") and the `1#2` rename.
2026-10-23 (BUG 2 phase 2 review, work/fx-rebuild): the typed badges bullet gains the deleted-letter badge, the typed "★", the tint refusal (any overlay, non-Normal blend), missing glyphs and edits inside own-style FX phrases; no cited line moved.
2026-10-24 (BUG 2 phase 2 review round 3, work/fx-rebuild): the typed badges bullet gains the "[fire:]" refusal; no cited line moved.

2026-10-23 (previews; revised after review the same evening: two jobs, card_preview_branch, no PNG on the branch): section 7's Card bake subsection gains the Previews bullet (card-preview.yml, `commands/card_preview.py`,
the `previews` branch; design section 16); no cited line moved.

2026-10-23 (unbatch): query_card.py citations re-pointed (prep_dataframes, init_query) after /query_ability went back to one message per card.

2026-10-24 (py314, branch work/py314): the card guards' quiet window as an environment, R7 left to font-check, G2
rendered anyway; no cited line moved.
2026-10-24 (BUG 2 phase 6, work/fx-rebuild): section 7's Card bake subsection gains the Content flags bullet (owner ruling: content problems bake, told); the FX and typed-badge bullets say told for refused; no cited line moved.
2026-10-25 (refresh on use, work/refresh): section 12 gains the card-commands-on-use row (card_sync.on_use/check, 2-minute throttle); the 30-minute /update_stats reminder (be1b0bcd) is no longer needed.
2026-10-25 (split, work/split): section 12's clock row describes card-sync.yml's two lanes (data at once, bake and save after the window, the after job); the retry is no longer followed; no cited line moved.
2026-10-25 (retire): /update_metadata, /mass_replace, /alias, /bake_cards and /update_tts_save retired (branch archive/discord-edits): 47 commands; the TTS save and Card bake subsections, the artifact rows, section 12's table and READERS list rewritten; manual runs are 'Run workflow' on Card sync.
2026-10-25 (step 10, work/pickles): the pickles, psd_details.json, /push, the `CARD_SYNC` switch, the legacy /update_stats path (repo_traverser.py) and the legacy /fonts cache removed: the intro, section 1's startup lines and init table, sections 5, 6 and 7 rewritten, the PSD details and Font check subsections, the artifact rows, section 12's intro and rows; 46 commands.

2026-10-25 (clean, work/clean): the card and font checks as steps of card-guards.yml's check job; R8 always set, rewraps redrawn; the reminder.pkl conversion, the fonts_cache row and the deploy window removed.

2026-10-25 (cardlist, work/cardlist): `card_tree.json` (B-3a): the card list from the saved tree at startup, `init_query` run by `init_psd` after its sync (on_ready queues four inits); the startup output, the init table and the artifacts table; `init_query` runs even when `init_psd` fails.

2026-10-25 (wrap-up): section 7's TTS save names each variant picture by its own PNG; the bake's census fixes bullet.

2026-11-01 (chapters): the startup output's rulebook line; §11 searches a chapter.

2026-11-05 (ring badges): the fork tag today (`cards-20261104` = 1258fcbd, on the jetson since 3641756; the re-verify
row checked there by `pip freeze`), `--repo` in the guards' local check, the bake's below-the-box overflow note.

2026-11-09 (forum votes): §13 the proposal forum (/forum_votes, the live test CLI); `forum_votes.json` in §8.

2026-11-10 (fork release): the fork tag today is `cards-20261110` = 170a3fce.

2026-11-11 (fork release): the fork tag today is `cards-20261111` = da069245.

2026-11-11 (fork release): the fork tag today is `cards-20261112` = aa6e38ee.

2026-11-12 (fork release): the fork tag today is `cards-20261112b` = e2fee3b1.

2026-11-12 (fork release): the fork tag today is `cards-20261112c` = 75264966.

2026-11-12 (fork release): the fork tag today is `cards-20261112d` = 7a9d1beb.

2026-11-13 (fork release): the fork tag today is `cards-20261113` = 94b1ea42.

2026-11-13 (fork release): the fork tag today is `cards-20261113b` = 476072de.

2026-11-14 (fork release): the fork tag today is `cards-20261114` = 6d384060.

2026-11-21 (fork release): the fork tag today is `cards-20261121` = 82be96d2.

2026-11-21 (fork release): the fork tag today is `cards-20261121b` = 619b5f4b.

2026-11-22 (fork release): the fork tag today is `cards-20261122` = e5915747.

2026-11-23 (fork release): the fork tag today is `cards-20261123` = baa9a901.

2026-12-02 (fork release): the fork tag today is `cards-20261202` = c5e1ebfe.

2026-11-11 (nocython): the deploy paragraph (requirements-bot.txt, leftover build files removed, always restarts, 47
commands; OJWikibot builds while it has a setup.py), the no-toolchain rule (fork releases: no jetson
action), /fonts from the manifest's fonts report, the handoff and /update without a build, the jetson-venv re-verify row.

2026-11-12 (asks-1112, owner G4): /frankenstein, /view_old_metadata, /volume, /set_ratio and /set_repo deleted: card_sync.READERS lists 7 commands; the card list and emojis always follow the card repo.

2026-11-12 (asks-1112, owner G5): `site/Card Ratings.json` is data only (`python -m commands.tts_ratings` deleted).

2026-11-21 (wrap-1121): deploy.sh's OJWikibot lock, the jetson's power cycle (never sudo reboot) and deploy-only-for-bot
files as standing rules; the TTS save's guarded-push lanes (P-2 amended 2026-11-19 and 2026-11-21: the early save);
psd_details text 2000 characters and version 13; a Card checks subsection (flags, schedule, shards, today's counts) and
a card timelines pointer. Checked at AC ea0db694, TC 0cb95c33.

2026-11-22 (actbake-1122): card guards' Follow up and Tell Discord in the check job (the post and tell jobs gone); the
cancel-by-hand timeouts (check 60, checks 40).

2026-11-23 (wrap-1122): §7 Card checks: 2026-11-22 counts (0 name), the records' `unredrawable` and what the fork
draws since `cards-20261122` and `cards-20261123` (Reduce Noise, unredrawable 0); psd_details version 15. Checked at
AC 541feb9c, TC 25077c28, data b954baaf, fork baa9a901.
