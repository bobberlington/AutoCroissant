---
name: autocroissant-psd-extraction-campaign
description: The gated campaign to make PSD ability/type/stat extraction perfect, with scoreboard commands and fenced-off wrong paths. Use for improving the parser in commands/psd_analyzer.py, [type] landing in the wrong place, gaps vs icons, ABILITY_EXCLUSIONS burn-down, problem cards, fixing STATS TOO HIGH. What the data means is impossibility-cards-reference.
---

# The PSD Extraction Campaign

The gated campaign to make PSD ability, type and stat extraction 100% correct with zero per-card exclusion lists.
Success is measured, never judged by eye: every phase ends at a gate with an expected number.
Baseline commands are read-only. Anything that writes card data runs only in a sandbox (autocroissant-validation-and-qa);
code ships through autocroissant-change-control.

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/autocroissant-psd-extraction-campaign/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `goal-and-scoreboard.md` | 10 KB | goal, rules of engagement, glossary, the scoreboard | what the campaign is, current counts, gap / icon / token / midline |
| `baseline-gates.md` | 16 KB | Phase 0 (Gate 0a), Phase 1 (Gates 1a-1f), Phase 2 | measuring the baseline, gap censuses, worked traces |
| `solutions-and-wrong-paths.md` | 18 KB | Phase 3 (Options 1-4), Phase 4, known wrong paths | choosing a fix, the exclusion burn-down, promotion, what not to try |
| `provenance.md` | 7 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

## When NOT to use this skill

- Understanding the parser/domain without changing it (folder classification, layer semantics,
  query DSL, card counts) → **impossibility-cards-reference**.
- How to run/interpret the five diagnostic scripts themselves → **autocroissant-diagnostics-and-tooling**
  (this skill only consumes them).
- A live symptom that is not extraction (bot won't start, commands missing, messages not sending,
  music) → **autocroissant-debugging-playbook**.
- The removeprefix bug's full story, evidence, and fix → **autocroissant-failure-archaeology** Entry 1.
- Migrating cards to stoogedings tokens (the font, the JSX prototype, Photoshop pitfalls) →
  **ttscardmaker-companion**; how the parser reads tokens → **impossibility-cards-reference** §4.1.
- Operating a sweep on the live bot (`/update_stats` etiquette, multi-machine handoff) →
  **autocroissant-run-and-operate**.
- Sandbox construction and the general acceptance procedure → **autocroissant-validation-and-qa**;
  commit/push/pickle discipline → **autocroissant-change-control**.
- The evidence bar and idea lifecycle in the abstract → **autocroissant-research-methodology**;
  the two long-horizon ambitions → **autocroissant-research-frontier**.
