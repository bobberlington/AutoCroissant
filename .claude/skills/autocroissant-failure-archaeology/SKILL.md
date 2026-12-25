---
name: autocroissant-failure-archaeology
description: "The record of AutoCroissant's settled investigations, dead ends, rejected fixes and reverts, with commit evidence. Use for: why is this code like this, has this been tried before, who broke or fixed X, why was X removed, post-mortems, and before re-proposing an old idea; removeprefix, the whitespace saga, the reverted PICKLE, TYPE/WHITESPACE MISMATCH, \"am forehead\", 366c8d9, cythonization, the cooldown ring."
---

# AutoCroissant Failure Archaeology

Date of record: **2026-07-11**, extended **2026-10-19** (Entry 1 closed, Entry 10 added), **2026-10-20** (Entries 10.10-10.28), **2026-10-21** (10.29-10.30), **2026-10-25** (10.32: the pickles retired; the entries before it describe the pickle era), **2026-11-21** (10.38-10.43), **2026-11-22** (10.44), **2026-11-26** (10.45) and **2026-12-02** (10.46). Repo: `/Users/michaelsrouji/Desktop/AutoCroissant`, branch `main` (193 commits at a7a4bb3 when Entry 10 was written) plus archive branches `archive/ai-generation` and `archive/local-update-stats`, no CI (an offline pytest suite in `tests/` since 2026-10-20). Every claim below was verified against `git show` diffs, not commit messages — **messages here are sometimes jokes** (see "am forehead", Entry 8.4). When you extend this file, do the same.

Entry format, always:

- **Symptom** — what a user or the owner saw.
- **Root cause** — the mechanism, stated so it predicts all observations.
- **Evidence** — commit hashes, the exact diff lines, byte counts, measurements.
- **Status** — `fixed in <hash>` / `reverted in <hash>` / `OPEN` / `superseded by <hash or skill>`.

Read-only git commands (`git log`, `git show`, `git diff`) are always safe here. Never run mutating git commands or the bot itself while investigating.

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/autocroissant-failure-archaeology/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `entries-10.01-10.19.md` | 22 KB | Entries 10.01-10.19 | the fix batch of 2026-10-19/20, local mode archived, blob shas |
| `entries-10.20-10.36.md` | 29 KB | Entries 10.20-10.36 | the optimization pass, atomic saves, pickles retired, bake bugs, ring badges, the HarfBuzz segfault |
| `entries-10.37-10.46.md` | 13 KB | Entries 10.37-10.46 | deleted commands, forum votes, guards, previews, erased characters, ninja stars, newer Photoshop |
| `entries-1-4.md` | 17 KB | Entries 1-4 | removeprefix, the whitespace saga, the reverted PICKLE, TYPE/WHITESPACE MISMATCH |
| `entries-5-9.md` | 16 KB | Entries 5-9 | the Big Refactor, cythonization, dead ends, small battles, wrong lore |
| `provenance.md` | 9 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

Entry 10, by title:

- 10.1 Scheduled `/update_stats` inherited the dangerous default (was B2)
- 10.2 Remote-mode temp PSD downloads leaked (was C7)
- 10.3 `.DS_Store` became a 36th card type on macOS (was C8)
- 10.4 `update_stats()` Python default force-reparsed everything (was C9)
- 10.5 management.py stopped compiling under Cython 3.3
- 10.6 Reminder catch-up replayed every missed run
- 10.7 The old reminder command parser turned True into False
- 10.8 Reminders ran with the bot's own permissions
- 10.9 .gitignore gaps (was C11, plus a Cython-era quirk)
- 10.10 Local mode was the default, and local timestamps re-archive everything (B6, mitigated 2026-10-20, then retired by 10.12)
- 10.11 Parser accepted token spellings the font draws as letters (was C13(a), fixed 2026-10-20)
- 10.12 Local mode archived (2026-10-20)
- 10.13 Dead helpers deleted (2026-10-20)
- 10.14 History rewritten to drop an attribution trailer (2026-10-20)
- 10.15 /update_stats: timestamp sweep replaced by blob shas (2026-10-20)
- 10.16 AI generation moved off main (2026-10-20)
- 10.17 Card image links pinned to commit shas (was C14, 2026-10-20)
- 10.18 Emoji sync moved inside /update_stats; weekly reminder retired (was Task 1b, 2026-10-20)
- 10.19 TTS save kept current by the bot (was Task 2, 2026-10-20)
- 10.20 help.py and describe strings matched to the code (was C1, C2, C3, 2026-10-20)
- 10.21 /play outside a voice channel raised TypeError (was B4, 2026-10-20)
- 10.22 Dispatch/edit loops no longer die on one bad message (was B5, 2026-10-20)
- 10.23 /list_guild_members removed: it needed the members intent (was C6, 2026-10-20)
- 10.24 Startup survives a GitHub 5xx (was B7, 2026-10-20)
- 10.25 Duplicate slash function names renamed (was C5, 2026-10-20)
- 10.26 Pillow and PyNaCl declared (was C12, 2026-10-20)
- 10.27 psd_analyzer.py split behind a facade; shallow-path crash fixed (code-health pass, 2026-10-20)
- 10.28 Network and speed pass (2026-10-20)
- 10.29 Card pickle saves made atomic and locked (was B10, 2026-10-21)
- 10.30 Queue tick 0.1 s; /query_ability listed cards 10 per message (owner decisions, 2026-10-21; the listing reverted 2026-10-23)
- 10.31 Deleted PSDs archived, not deleted (was B8, 2026-10-22)
- 10.32 The pickles, /push and the legacy /update_stats retired (data build step 10, 2026-10-25)
- 10.33 The rest of the pickle era and finished tools removed (cleanup, 2026-10-25)
- 10.34 Bake bugs: kerning, typed colour, dropped characters, text past the panel (was B12 and plan items, 2026-10-25)
- 10.35 The ring badge rollout: lessons (2026-11-04/05)
- 10.36 macOS segfault: FreeType's HarfBuzz bound to uharfbuzz's (2026-11-10)
- 10.37 Five bot commands deleted: /volume, /set_ratio, /set_repo, /view_old_metadata, /frankenstein (owner, 2026-11-12)
- 10.38 Forum votes counted refused steps as done (2026-11-16)
- 10.39 The guards over a card maker's newer work (2026-11-11)
- 10.40 Preview presses found by check suites: reverted (2026-11-18)
- 10.41 The TTS save read the data before its own run's (2026-11-19)
- 10.42 Re-setting a character its font can't draw erases it (D15, 2026-11-16)
- 10.43 Settled this session, and what stays open (2026-11-10..21)
- 10.44 Settled 2026-11-22
- 10.45 The Bloons' ninja stars (2026-11-26)
- 10.46 Newer Photoshop crashed on cards without text layout (2026-12-01/02)

## Index

| # | Battle | Status |
|---|---|---|
| 1 | The removeprefix local-mode bug (flagship) | **FIXED** 2026-10-19 (relpath; committed in 53db8ee); local mode itself archived 2026-10-20 (Entry 10.12) |
| 2 | The Feb 8 2026 whitespace saga | settled by 3bbaa2b + 4bcee6b |
| 3 | The reverted PICKLE & duplicate archiving | fixed in e7befd5 (+4e03190) |
| 4 | TYPE/WHITESPACE MISMATCH check | removed in 081b1fd; smarter revival = campaign candidate |
| 5 | The Big Massive Refactor | settled (366c8d9) |
| 6 | The cythonization wave | **REVERSED** 2026-11-11 (no gain measured; plain Python everywhere); caused Entry 1 (fixed) |
| 7 | Dead ends & deleted artifacts | each closed, see table |
| 8 | Smaller settled battles | each fixed, see subsections |
| 9 | Lore corrections (wrong attributions refuted by diffs) | reference |
| 10 | The 2026-10-19/20 fix batch (B2, C7, C8, C9, C11, Cython 3.3, reminder parser and privileges, .gitignore; B6 mitigated, then retired by archiving local mode; C13(a) fixed; C10 and other dead helpers deleted; blob-sha updates; AI moved off main; sha links, emoji sync in /update_stats, TTS save (10.17-10.19); C12 (10.26); optimization pass: C1-C3, B4, B5, C6, B7, C5 (10.20-10.25), psd_analyzer split (10.27), network/speed (10.28); 2026-10-21: B10 atomic locked pickle saves (10.29), the 0.1 s queue tick and grouped /query_ability output (10.30; the grouping reverted 2026-10-23); 2026-11-04/05: the ring badge rollout's lessons (10.35); 2026-11-11..21: forum votes, the guards over newer work, check-suite presses, the save's data names, D15's erased characters (the bake fix landed 2026-11-22), what the session settled (10.38-10.43); 2026-11-22: what that session settled (10.44)) | committed 2026-10-20: 53db8ee (10.1-10.13), bacab06 + 9fb3093 (10.15), 05c643e (10.16), e13d754 (10.17-10.18), bad0496 + ce94585 + c4caaf9 (10.19), df01761 (10.26) |

---

## How to add an entry

Put it at the end of the newest `reference/entries-*.md` and add its title to the list above. Use this template (the evidence bar — one mechanism must explain ALL observations including negatives, numbers predicted before measured — is owned by autocroissant-research-methodology; retired ideas from the idea lifecycle land here too):

```markdown
## Entry N — <name> (<date>)
- **Symptom**: what was observed, by whom, in which mode/command.
- **Root cause**: the mechanism. It must explain every observation, including "why didn't X also break".
- **Evidence**: commit hashes + the exact diff lines (`git show <hash> -- <file>`), byte counts,
  measurements, script outputs. Quote diffs, never trust commit messages.
- **Status**: fixed in <hash> / reverted in <hash> / OPEN / superseded by <hash or skill-name>.
```

Rules: date-stamp volatile facts; label unproven fixes "candidate"; if the entry closes an OPEN item, update the Index table and Entry 1-style operating rules; if it retires an idea, say what replaced it. Keep the "one home per fact" discipline — summarize + point to sibling skills rather than duplicating them.

## When NOT to use this skill

- **A live symptom to triage right now** ("bot won't start", "stats look wrong today") → **autocroissant-debugging-playbook**. Come back here only to check whether the battle was already fought.
- **You are about to make/ship a fix** → **autocroissant-change-control** (gates, pickle discipline) and **autocroissant-psd-extraction-campaign** (the executable plan for parser work; its Phase 0 was Entry 1's fix, done 2026-10-19).
- **Operating the bot** (running /update_stats safely, machine handoff) → **autocroissant-run-and-operate**.
- **How the parser/schema works today** (not how it got here) → **impossibility-cards-reference**; system design/invariants → **autocroissant-architecture-contract**.
- **Evidence standards for new investigations** → **autocroissant-research-methodology**; measurement scripts → **autocroissant-diagnostics-and-tooling**.

