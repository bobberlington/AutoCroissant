---
name: autocroissant-analysis-toolkit
description: "Worked first-principles recipes for PROVING a cause in AutoCroissant instead of pattern-matching it. Use for: root-causing a mis-parsed card or a wrong [type] injection, proving which code path produced stored data, bisecting behavior with git log -S / git show (which commit introduced X), API-budget arithmetic for /update_stats, queue-latency reasoning, comparing old card-data snapshots across git history."
---

# AutoCroissant analysis toolkit

Worked recipes for proving a cause instead of pattern-matching it. One mechanism must explain all observations,
including the negative ones, and should predict numbers before you measure.
Read the ground rules (`reference/ground-rules-and-misparse.md`) before running a recipe.

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/autocroissant-analysis-toolkit/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `ground-rules-and-misparse.md` | 9 KB | intro, ground rules, Recipe 1 | a mis-parsed card or wrong [type] injection |
| `attribution-and-bisect.md` | 11 KB | Recipes 2, 3 | which code path produced data; when did X change (git log -S, git show) |
| `api-budget-and-queue-timing.md` | 9 KB | Recipes 4, 5 | API request arithmetic; "why did the bot take N seconds" |
| `pickle-history.md` | 7 KB | Recipe 6 | old card data in the pickles in git history, JSON aliases |
| `provenance.md` | 7 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

## When NOT to use this skill

- **Routine symptom triage** (bot won't start, commands missing, messages not sending, music
  silent, OOM): use **autocroissant-debugging-playbook** first. This skill is for when its tables
  don't cover the symptom and you must build the explanation yourself.
- **Running the extraction-improvement campaign** (baselines, gates, ranked solution menu): use
  **autocroissant-psd-extraction-campaign**. It sequences these recipes; this file teaches them.
- **Accepting a parser change** (golden cards, scratch full build, problem-count gate): use
  **autocroissant-validation-and-qa**.
- **Script flag reference and full golden-output catalog**: **autocroissant-diagnostics-and-tooling**.
- **The incident stories themselves** (what happened, when, status): **autocroissant-failure-archaeology**
  owns the timeline; this skill only borrows incidents as worked examples of method.

---
