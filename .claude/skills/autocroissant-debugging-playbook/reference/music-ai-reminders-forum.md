# autocroissant-debugging-playbook: music-ai-reminders-forum

Part of `autocroissant-debugging-playbook`; index and scope: `../SKILL.md`.

## 6. "Music silent / download fails"

| Symptom | First check | Likely cause | Discriminating experiment | Fix / pointer |
|---|---|---|---|---|
| "Downloading: url" then nothing | stdout for a yt-dlp traceback | YouTube churn breaking yt-dlp (the perennial cause) | Run the same URL with the standalone `yt-dlp` CLI | Update yt-dlp FIRST, before debugging anything else: the Mac `pip install -U yt-dlp`; the jetson: bump its pin in `requirements-bot.txt` (pinned since 2026-11-11), push, deploy (deploy.sh installs it). Then retry |
| Download errors mentioning cookies / Safari | Is `browser_cookies` set in config.py? | yt-dlp uses Safari's cookies when `config.browser_cookies` is True (`cookies_from_browser`, music_player.py:37, applied at :55; the `vram_usage` fallback went 2026-10-26, 4ad02e38) | Toggle `browser_cookies` and retry the same URL (age-gated videos NEED cookies) | Terminal needs macOS disk access to read Safari cookies. Flag catalog: **autocroissant-config-and-flags** |
| "Now playing: **song**" but silence | stdout for `ClientException` ("ffmpeg was not found") or a voice error | ffmpeg missing, or voice deps (PyNaCl/opus) missing | Since 2026-12-25 the message follows a `vc.play` that worked (`play_next_song`); ffmpeg can still die right after it | Install ffmpeg; env checklist: **autocroissant-build-and-env** |
| Bot thinks it is/isn't in voice ("stuck") | `/disconnect` reply | `state.vc` (music_player.py:41) out of sync with reality | Reply "Not currently in a voice channel. If stuck, use `/play` then `/disconnect`." (music_player.py:427) is the built-in escape hatch | Do exactly that: `/play` (reconnects), then `/disconnect` (resets state) |
| `/play` replied "You are not in a voice channel." | Was the user in voice? | `init_vc` returns False and `/play`/`/play_all` stop there (nothing downloaded). Before 2026-10-20 it raised `TypeError` after queueing the reply (B4, archaeology 10.21) | - | Join a voice channel first |
| Song skipped with "File not found: path" | Was music/ cleaned between queueing and playing? | Queue holds paths, not files (music_player.py:141-142); it auto-advances | - | Re-queue |

---

## 7. "AI generation fails / OOM"

> **AI left main on 2026-10-20:** this section applies to branch `archive/ai-generation` (main has no AI code).


VRAM modes, model routing, and enable/disable runbooks are owned by **autocroissant-ai-boundary** (branch `archive/ai-generation`).
Triage layer only:

| Symptom | First check | Likely cause | Discriminating experiment | Fix / pointer |
|---|---|---|---|---|
| `/ai` replies "PyTorch is not installed." | Intentional? | torch absent = the AI boundary doing its job (diffusion.py:661-662); core bot runs fine without it | `python3 -c "import torch"` in the bot's env | Enable via requirements2.txt if wanted: **autocroissant-ai-boundary** (branch `archive/ai-generation`) |
| stdout: `INFO: No model configured for initialization` | config.py `model` field empty | `init_pipeline` returns without building pipelines when model is '' (diffusion.py:202-204) | TRAP (verified code path): with torch installed but model empty, `/ai` prints "Initializing AI pipeline...", init does nothing, then the NoneType pipeline call crashes and WEDGES `in_progress` (section 4) | Set a model (`/set_model` or config.py), `/restart_bot`, retry |
| OOM / dtype / device errors mid-generation | stdout traceback | Wrong VRAM mode for the machine | - | Mode table: **autocroissant-ai-boundary** (branch `archive/ai-generation`). Then `/restart_bot` - the failed run wedged `in_progress` (diffusion.py:683 vs :782, no try/finally) |
| "Request queued" but never starts | `/ai_queue` | Wedged `in_progress` | See section 4 row | `/restart_bot` |

---

## 9. Reminder quirks (rewritten system, 2026-10-19)

Reminders live in `reminder.json` (gitignored - NOT synced across machines; they die with
the machine, see **autocroissant-run-and-operate** §6 and §9). `check_reminder` is queued every
second by `process_reminders` (main.py:920) and run by the command drain, so reminders only fire while the loops run. The scheduler
logs to stdout; most reminder problems are visible there first.

| Symptom | First check | Likely cause | Discriminating experiment | Fix / pointer |
|---|---|---|---|---|
| "✗ Reminder NOT set: ..." | The reason after the colon | `when`/`offset`/`frequency` unparseable or out of range (max 366 days), a date in the past, or the command failed its signature check (unknown option, bad value, required option missing) | The reason names the field | Fix that field; formats in **autocroissant-run-and-operate** §9 |
| "⚠ Reminder `<id>` skipped its command: ..." at fire time | `/reminders` - the stored command | The command or one of its options was renamed or removed since the reminder was made (it is re-checked on every firing) | Compare with the current `/help` entry | Re-create the reminder, then `/remove_reminder reminder_id:<id>` |
| "⚠ Reminder `<id>`: `/<name>` failed (...)" | stdout traceback "ERROR: reminder <id> command /<name> raised" | The command itself crashed | Run the same command by hand | Fix the command; the reminder keeps repeating |
| A scheduled admin command replies "You do not have permission." | `/reminders` - who is the creator? | Reminders run as their creator since 2026-10-19 and the creator is not (or no longer) in ADMINS | Creator shown as `<@id>`; check ADMINS on this host | An admin re-creates it. One without a creator ("unknown") runs as a non-admin since 2026-10-26 |
| Every reminder command replies "✗ Reminders are off: ..." | stdout at startup: "ERROR: reminder.json could not be read" | Unreadable reminder.json (hand edit? a newer schema_version?), left untouched on purpose | `python -c "import json; json.load(open('reminder.json'))"` | Fix the file (stop the bot first), or move it aside and restart (fresh schedule). A deleted reminder.json starts an empty schedule (the reminder.pkl conversion was removed 2026-10-25) |
| A reminder shows "⚠ <problem>" in `/reminders` | stdout "is broken and was stopped" / "can't run (...)" | It crashed the scheduler or its stored data is unreadable; only that reminder stopped | - | Reschedule it (clears the problem) or delete it |
| A reminder never fires, no log line | `/reminders` - Status Off? | It was turned off (kept, frozen) | - | Turn it on: a repeating one skips its missed runs; a past one-shot needs Reschedule first |
| A panel button says "This interaction failed" | Was the bot restarted since the panel opened, or was it idle 10 minutes? | Panels don't survive a restart and close after 10 idle minutes | - | Run `/reminders` again |
| Repeating reminder "skipped" runs while bot was down | stdout at startup: `Rescheduled reminder <id> from ... to ...` | By design: it fires once (if due) and jumps to its next future slot; missed runs are not replayed. Past-due ONE-SHOT reminders fire right after startup | - | By design |
| One-shot reminder never fires, keeps moving an hour later | stdout "channel ... not found (deleted or no access); skipped." | Its channel is gone or invisible; it retries hourly (`CHANNEL_RETRY`) | - | Remove it, or restore the bot's access to the channel |
| Reminder fired at the wrong hour | What timezone did you assume? | Times are Pacific: `TIMEZONE = ZoneInfo("America/Los_Angeles")` (global_config.py), following daylight saving | The list shows a Discord relative timestamp next to the Pacific time | State times in Pacific time |
| A stored `/update_stats use_local_repo:...` changed to plain `/update_stats` | stdout at start: "Reminder <id>: migrated command ... (dropped retired `use_local_repo:False`)" | Historical: until 2026-10-25 `RETIRED_OPTIONS` stripped the removed options (local mode archived 2026-10-20); removed 2026-10-25, so such a reminder now posts "`use_local_repo` is not one of its options" when due | - | Nothing to do; operating rule in **autocroissant-run-and-operate** §7 |
| An old reminder behaves differently after the 2026-10-19 rewrite | stdout at first start: "Reminder <id>: migrated command `old` -> `new`" | Migration kept the OLD meaning (old parser read only lowercase `true` as True; pre-v2 positional values follow the old option order) | Compare old and new command strings in the log | Re-create the reminder with the options you actually want |

## 11. The proposal forum (/forum_votes, added 2026-11-09)

Operations: **autocroissant-run-and-operate** §13. Every problem prints one `Forum votes: ...` line, once per post and
part (`journalctl -u autocroissant | grep "Forum votes"` on the jetson).

| Symptom | First check | Likely cause | Fix / pointer |
|---|---|---|---|
| New posts get no tag or reactions | `/forum_votes`: on? the right forum? | Off, another forum, or the forum is not visible ("the forum N can't be read") | `/forum_votes enabled:True forum:<#id>` |
| "post N: lock waits (...)" (or open tag, closing tag, closed tags); `/forum_votes` "⚠ N posts wait"; a post voted on but never Closed or locked | The bot's role in the forum | No Manage Threads there (tags on others' posts, lock, archive; 11-16: the bot's role never had it) | Grant it: waiting parts run at the next pass. Before 11-16 a refused part was recorded done ("... failed: Forbidden"): take it out of the post's `done` (and `end`) with the bot stopped |
| "post N: reactions failed: HTTPException: 400 ... (error code: 30010)" (or another 4xx) | The post's first message | Discord refused for good (here: 20 different reactions already) | None needed: that part is skipped, the ping and the close still run |
| "the forum N's archived posts can't be read (again next pass)" | The bot's Read Message History in the forum; Discord's status | A refusal or a Discord outage at the start | Asked again every pass; the archived open posts are included once it works |
| "the forum N has no tag \"Closing Soon\"" | The forum's tags (any case) | The tag is missing; never made by the bot | Add the tag in the forum's settings |
| Over half of the developers voted the same, but the post stays open | The time; "post N: the developers' votes can't be read" in the journal; the post's `day` in `forum_votes.json`; who holds the role | Checked once a day, after midnight Pacific; a voter without the role; 👎 tied with another reaction; Discord refused the role's member count | Run-and-operate §13, Early end; day 7 closes it at the latest |
| The ping showed but nobody was notified, "the role N can't be pinged" | The role's "Allow anyone to @mention" | Role not mentionable and the bot lacks Mention All Roles | Either setting |
| A post was never closed | `forum_votes.json`: its `end` | Given Closed, or locked and archived, by a person before day 7 (dropped), or deleted | By design |
| A deleted post still in `forum_votes.json` or /reminders | "post N was deleted: dropped" in the journal; "post N can't be checked (kept)" | Discord did not answer Unknown Channel (rate limit, 5xx, Forbidden): kept on purpose | Asked again every hour; never hand-edit the file with the bot running |
| "post N is locked: its steps wait until it is unlocked" | The post | A person locked it (not archived, no Closed) | Unlock it: its overdue steps run at the next pass |
| Each post has 2 of every 👍 👎 from the bots, or "👍 and 👎, tied (1 each)" with no real votes | Which bots reacted | A second bot identity runs the votes in the server | Turn the votes off on that machine (run-and-operate §13) |
| "✗ Forum votes are off: forum_votes.json can't be read" | The file | A hand edit broke it; left untouched on purpose | Fix it or move it aside, restart |

---
