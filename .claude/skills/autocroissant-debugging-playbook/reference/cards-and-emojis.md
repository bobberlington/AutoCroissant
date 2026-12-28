# autocroissant-debugging-playbook: cards-and-emojis

Part of `autocroissant-debugging-playbook`; index and scope: `../SKILL.md`.

Symptom-indexed triage for the failure modes this bot actually has, verified against the code and
git history on 2026-07-11; counts, history-step rows and line numbers re-verified 2026-10-23 (main 2ada357). Find your symptom's section, run the "First check", then use the
discriminating experiment to separate look-alike causes before touching anything.

Ground rules while debugging:

- The diagnostic scripts in `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/`
  (`inspect_card_data.py`, `diff_stats.py`, `parse_one.py`, `gap_trace.py`, `dump_psd_layers.py`) are
  read-only and safe to run any time. Usage and golden outputs: **autocroissant-diagnostics-and-tooling**.
- Never debug by dispatching Card sync runs or publishing card data "to see what happens" - the card data is the
  `data` branch's `db/`, written only by the Card sync Action. Any fix that touches it routes through
  **autocroissant-change-control**.
- `config.py` is secret (tokens). Check that it exists; never print its values.
- All commands below assume cwd = repo root (`/Users/michaelsrouji/Desktop/AutoCroissant`).

Jargon used throughout: the bot drains three module-level deques the moment something is queued (a 1 s poll if a wake-up is missed; 0.1 s ticks 2026-10-21 to 10-25) from `tasks.loop`
coroutines in `main.py` - `command_queue` (deferred function calls), `dispatch_queue` (message/file
sends), `edit_queue` (edits of a command's original response). Workers run in threads and only ever
call `queue_message` / `queue_file` / `queue_edit` / `queue_command` (commands/utils.py:36-60).
Design rationale lives in **autocroissant-architecture-contract**. A "PICKLE commit" (history) was a commit of the
pickle files alone, made by the bot's `/push` until 2026-10-25.

---

## 1. "Stats/cards look wrong" (card data corruption - costliest failure class)

The database is `db/` on TTSCardMaker's `data` branch (`stats.json`, `old_stats.json`, `psd_details.json`,
`manifest.json`, `changelog/`), built by the Card sync Action with this repo's `commands/card_data.py`; the bot syncs it
into `card_data/` (one conditional request; on startup, `/update_stats` and card commands on use). Until 2026-10-25 it
was this repo's pickles, written by the jetson's `/update_stats` and moved by `/push` (that era's incidents:
**autocroissant-failure-archaeology** Entries 1, 3 and 10.32).

| Symptom | First check | Likely cause | Discriminating experiment | Fix / pointer |
|---|---|---|---|---|
| The bot shows old data | `/update_stats`: "already current: built … from TTSCardMaker@…" or a sync failure line | The data branch has not moved (Card sync not run yet, its window, a failed run) or the bot's sync failed | `gh run list -R MichaelJSr/TTSCardMaker --workflow card-sync.yml --limit 5`; the reply's notes ("card changes not in the data yet", "The last card sync failed: <run>") | Wait for the run or dispatch one (`/update_stats cards:<name>`, admins); a failed sync keeps the last good data and says why (**autocroissant-run-and-operate** §12) |
| The bot shows no cards at all after a start | console: "Card data sync failed (...)" and no "Card data loaded from card_data" line | No `card_data/` yet (a new host, the folder deleted) and GitHub unreachable | `ls card_data/` | `/update_stats` once GitHub answers; nothing else to fix |
| Many cards changed, removed or "unknown" in one data commit | `diff_stats.py origin/data~1 origin/data --git ~/Desktop/TTSCardMaker` (autocroissant-diagnostics-and-tooling Workflow 1) | A builder regression on main (the Action runs main's builder unless `CARD_DATA_BUILDER_REF` pins one) or a bad input | Field counts dominated by one field; the run's job summary and the data commit's per-card lines | Pin `CARD_DATA_BUILDER_REF` (or `gh workflow disable card-sync.yml -R MichaelJSr/TTSCardMaker`), then dispatch `restore=<good data commit>` (DATA_BUILD_ACTION.md §13); fix and re-enable |
| One card's stats/ability wrong | `inspect_card_data.py "Card Name"` (the bot's `card_data/`) - is the stored record itself wrong? | Parser issue (gaps/type injection) vs query-layer issue | Record correct but `/query` output wrong -> query layer (alias shadowing, fuzzy match at match_ratio 0.6, stale dataframes). Record wrong -> parser, or a stale read (`/update_stats cards:<name>`) | Parser root-causing recipes: **autocroissant-analysis-toolkit**; improving the parser: **autocroissant-psd-extraction-campaign** |
| old_stats grew a lot in one data commit | `diff_stats.py --history` between the two data commits (`versions added`) | Duplicate archiving regression (the Card sync build's `card_history.record_versions` keeps a version only when a card's data changed; an applied edit or authors change is an `edit` / `authors` version) | Versions added vs the run's changed/edited events | As above: pin, restore, fix |
| Card sync refused (red run, "Gate refusals" in its summary) | the run's summary and artifact (the would-be db/) | A gate (G1 floor, G2 archive ceiling, G4 same-blob re-parses, G5 quality, G3 round trip, G6 another writer) caught a change | `diff_stats.py origin/data <artifact>/db` | Review, then dispatch with the gate's input (`allow_archive`, `full`, `cards`) or fix the cause (DATA_BUILD_ACTION.md §13) |
| Query results stale right after a sync | Did `populate_files`/`prep_dataframes` run? A sync queues them (`card_sync._follow_ups`) | Command queue stopped before the refresh ran | `/query` a card you know changed; restart fixes it | Restart the bot; see section 2 for why queues stop |
| /query finds no card at all after a restart | stdout: "Card list: GitHub tree fetch for <repo> failed (...); keeping the last good list (N entries)" | GitHub was down or rate-limited at startup (3 tries, 1 s and 2 s apart); right after a start the last good list is empty | The line names the HTTP status or error | Wait for GitHub, then `/update_stats` (it refreshes the card list) or restart |
| Card sync red at its data push: 403 "Permission denied to github-actions[bot]" | the run's log | GitHub, once (2026-11-15, run 43799339543; the workflow has Contents: write) | A re-run of the failed job passes | Re-run it; the failure alert went to the standards channel once (marker in the head commit's comments) |
| The TTS save says an old card name right after a cards dispatch | Which data commit the save's lane read | The Bake and save lane cloned `data` before its own run's data commit (2026-11-19, Grapes, run 44565900401) | The run's data commit time vs the lane's clone | Fixed: the save takes its run's data names, and a newer data commit that moves names makes the save again (AC fccbfa96, TC 31cc6f7c); else one Card sync for the card |

---

## 10. Type emojis (/sync_emojis, added 2026-10-19)

Live on the jetson since 2026-10-20 (`refresh:True` checked offline 2026-11-10). Operations:
**autocroissant-run-and-operate** §11.

| Symptom | First check | Likely cause | Fix / pointer |
|---|---|---|---|
| `/query_rulebook` shows `[fire]` as text instead of an icon | stdout at startup: "Type emojis: ... ready." or "Emoji sync failed: ..." | The startup sync failed or has not finished, so the token map is empty. Since 2026-10-20 a failed GitHub listing falls back to the card list's last tree, and if that is missing too the sync still loads the existing emojis ("using the N existing emojis") | Run `/sync_emojis`; read its report |
| "Emoji sync failed: ... has no attribute 'fetch_application_emojis'" | `python3 -c "import discord; print(discord.__version__)"` | discord.py older than 2.5 | `pip install -U "discord.py>=2.5"` (**autocroissant-build-and-env** §2) |
| "Emoji sync failed: 403/404 ..." on the GitHub listing | Is GIT_TOKEN set? | Rate limit without a token | Fix the token, then `/sync_emojis` |
| Report lists "Failed: <name> (...)" | The error text per emoji | Discord rejected an upload (name, size, or the application's emoji limit) | Fix the icon or name; rerun |
| An edited Types/ icon still shows the old image | Did an /update_stats since the edit say "Type emojis: ... updated"? | /update_stats refreshes emojis only when the card repo's tree changed; an emoji with no recorded blob for this bot (JSON missing, new identity) is adopted as current | `/sync_emojis refresh:True` |
| Emojis work on one host but not another | Which bot identity is logged in (config.py comment lines only - never print values) | Application emojis belong to the identity; each identity syncs its own set at its first startup | Let the other identity start once, or run `/sync_emojis` there |
| A renamed icon left an old emoji behind | Report line "No longer in Types/ (kept, ...)" | /update_stats deletes only emojis listed in this bot's `type_emojis.json` entry, and never when the tree has no `Types/` icons; /sync_emojis without prune never deletes | `/sync_emojis prune:True` (and see **ttscardmaker-companion** §1.7 before renaming icons) |
