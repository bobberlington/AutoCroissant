---
name: autocroissant-architecture-contract
description: How AutoCroissant works as a system, plus the start-here map of all 17 skills. Use for orientation (how does the bot work, which skill do I need, where does new code go), invariants, the event loop and threads, queue_message / queue_file / queue_edit / queue_command, to_thread, tasks.loop, slash_registry, reminders firing via FakeInteraction, import cycles, singletons. Live breakage is autocroissant-debugging-playbook.
---

# AutoCroissant Architecture Contract

How AutoCroissant works as a system and why: the execution model, the queue trio, the invariants, data flows, modules.
Also the start-here map of all 17 skills (`reference/orientation.md`): read it when you do not know which skill you need.
Worker code never awaits Discord; it sends through `queue_*` (the invariants say what breaks otherwise).

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/autocroissant-architecture-contract/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `orientation.md` | 8 KB | intro, 17-skill map, execution model, where new code goes, why JSON | which skill to read, how the bot works in one paragraph, where to put new code |
| `queues-threads.md` | 8 KB | the queue trio and why | queue_message / queue_file / queue_edit / queue_command, threads, tasks.loop |
| `invariants.md` | 8 KB | invariants | what breaks if you violate one |
| `data-flows.md` | 8 KB | data-flow diagrams (a), (b), (b2), (c), (d) | slash command, card build, /update_stats, reminders and FakeInteraction, timelines |
| `modules.md` | 8 KB | module dependency map | what imports what, the lazy-import cycle breaks |
| `known-weak-points.md` | 7 KB | known-weak points | a suspected design flaw, before "fixing" it |
| `provenance.md` | 13 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

## When NOT to use this skill

- **A live symptom to triage** (bot silent, commands missing, stats look wrong, music dead) →
  **autocroissant-debugging-playbook**. This skill explains why the design is what it is; that one
  gets you from symptom to cause.
- **Card-domain semantics** (folder classification, PSD layer rules, type injection, query DSL,
  exclusion lists) → **impossibility-cards-reference**.
- **Building the environment, requirements files** → **autocroissant-build-and-env**.
- **Making a change** (checklists, the data gate, what may never be committed) →
  **autocroissant-change-control**.
- **Incident history and the removeprefix bug's full story** → **autocroissant-failure-archaeology**.
- **Operating reminders and type emojis day to day** → **autocroissant-run-and-operate** §9, §11.
- **The TTSCardMaker side of icons, the font manifest and the website** → **ttscardmaker-companion**.
- **AI/diffusion doctrine and enablement** → **autocroissant-ai-boundary** (branch `archive/ai-generation`).
