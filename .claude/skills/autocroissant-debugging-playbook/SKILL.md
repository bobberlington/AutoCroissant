---
name: autocroissant-debugging-playbook
description: 'Symptom-to-triage tables for live AutoCroissant failures. Use when something is broken: bot not responding or message never arrived, stats or cards look wrong or everything unknown type, slash command missing or duplicated, command hangs, bot won''t start, music silent or yt-dlp errors, /pull or /update broke the bot, reminder didn''t fire or "You do not have permission", emojis show as [fire] text or "Emoji sync failed".'
---

# AutoCroissant Debugging Playbook

Symptom-indexed triage for live failures: find the symptom's section, run its "First check", then the discriminating
experiment, before touching anything.
The diagnostic scripts are read-only. Never dispatch Card sync or publish card data "to see what happens".
`config.py` is secret: check that it exists, never print its values.

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/autocroissant-debugging-playbook/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `cards-and-emojis.md` | 9 KB | intro, ground rules and jargon, §1, §10 | stats or cards look wrong, all unknown type; emojis show as [fire] text |
| `messages-and-commands.md` | 10 KB | §2, §3, §4 | message never arrived; slash command missing or duplicated; command hangs |
| `startup-update-jetson.md` | 8 KB | §5, §8, §12, verify the diff | bot won't start; /pull or /update broke it; the jetson and the test suite |
| `music-ai-reminders-forum.md` | 11 KB | §6, §7, §9, §11 | music silent or yt-dlp errors; AI/OOM; reminder quirks; /forum_votes |
| `provenance.md` | 9 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

## When NOT to use this skill

- Planning a parser/extraction improvement (not fighting a live symptom) -> **autocroissant-psd-extraction-campaign**;
  acceptance procedure for such changes -> **autocroissant-validation-and-qa**.
- Understanding the design ("why queues?", "where does new code go?", invariants) -> **autocroissant-architecture-contract**.
- The full story behind an incident hash, dead ends, reverts -> **autocroissant-failure-archaeology**.
- How to run/interpret the diagnostic scripts, golden outputs -> **autocroissant-diagnostics-and-tooling**.
- Committing, pushing, reverting, or any pickle/commit discipline question -> **autocroissant-change-control**.
- Installing/rebuilding the environment, requirements files -> **autocroissant-build-and-env**.
- Normal operations (start/stop/deploy/handoff/reminder ops) -> **autocroissant-run-and-operate**.
- What a config field/flag means or how to set it -> **autocroissant-config-and-flags**.
- Enabling/disabling AI, VRAM modes, torch install -> **autocroissant-ai-boundary** (branch `archive/ai-generation`).
- Card-domain semantics (folder classification, layer rules, query DSL) -> **impossibility-cards-reference**.
- The icon font, Types/ icon naming, the card website, Photoshop scripting -> **ttscardmaker-companion**.

---
