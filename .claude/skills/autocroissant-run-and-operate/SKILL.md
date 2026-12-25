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

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/autocroissant-run-and-operate/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `start-stop-update.md` | 19 KB | §1, 2, 3, 4, 5, 6 | starting, healthy output, stopping, command sync, /pull, /update, moving hosts |
| `card-bake.md` | 12 KB | §7, Card bake | the card bake, its flags and failures, moving the psd-tools fork tag |
| `card-guards.md` | 8 KB | §7, Card guards | the push guards, stale PNGs, their repairs |
| `update-stats-checks.md` | 18 KB | §7, the rest | /update_stats, the TTS save, font check, card check(s), timelines, PSD details |
| `files-admin-emojis.md` | 9 KB | §8, 10, 11 | where files land, guild admin commands, /sync_emojis |
| `reminders.md` | 9 KB | §9 | /reminders, /set_reminder, permissions, reminder.json |
| `card-data-sync.md` | 11 KB | §12 | card_data/, how the bot syncs the data branch |
| `forum-votes.md` | 3 KB | §13 | the proposal forum, /forum_votes |
| `provenance.md` | 18 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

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

