# autocroissant-run-and-operate: reminders

Part of `autocroissant-run-and-operate`; index and scope: `../SKILL.md`.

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
out here and in `/forum_votes`' "Open posts" count. An early end (§13) can come before the times shown.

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
| Channel deleted or no longer visible (Discord is asked first: an archived thread leaves the bot's cache but still gets its reminder, 2026-12-25) | Skipped, with a terminal log line. A repeating reminder moves to its next slot; a one-shot is retried every hour (`CHANNEL_RETRY`) until the channel is back or you remove it |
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

