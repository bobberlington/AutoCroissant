---
name: autocroissant-diagnostics-and-tooling
description: "Usage and golden outputs for the five read-only diagnostic scripts in this skill's scripts/ folder. Use for: dump_psd_layers.py (what is in a PSD), parse_one.py (parse one card), gap_trace.py (why a [type] landed there), inspect_card_data.py (DB health, one card's record), diff_stats.py (diff two data snapshots, review a Card sync data commit), adding a diagnostic script."
---

# AutoCroissant diagnostics and tooling

Usage and golden outputs of the five read-only diagnostic scripts in `scripts/`: dump_psd_layers.py, parse_one.py,
gap_trace.py, inspect_card_data.py, diff_stats.py. Measure, don't eyeball.
None of the five writes card data, touches the network or runs the bot. The PSD readers need
`~/.venvs/ac-py314-fork/bin/python` (`$P` in the topic files); commands assume cwd = the repo root.

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/autocroissant-diagnostics-and-tooling/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `tools-overview.md` | 12 KB | intro, which tool answers what, shared mechanics, adding a script, the other measurement and optimization scripts | picking a tool, which Python, writing a new diagnostic |
| `layers-and-parse.md` | 9 KB | §1 dump_psd_layers.py, §2 parse_one.py | what is in a PSD; what the build would extract for one card |
| `gap-trace.md` | 7 KB | §3 gap_trace.py | why a [type] landed where it did |
| `card-data.md` | 12 KB | §4 inspect_card_data.py, §5 diff_stats.py | DB health, one card's record, diffing two snapshots, red flags |
| `workflows.md` | 7 KB | Standard workflows 1-4 | reviewing a Card sync data commit, one-card investigation, health cadence |
| `provenance.md` | 10 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

## When NOT to use this skill

- **Interpreting card-domain semantics** (what a folder maps to, why `creatures` vs `creature`,
  what stars/subtypes mean, the injection algorithm's constants) → **impossibility-cards-reference**.
- **Deciding whether measured results are acceptable** (golden-card inventory, acceptance
  procedure for parser changes, when a problem-count increase blocks a change) →
  **autocroissant-validation-and-qa**.
- **Fixing what you found**: parser/heuristic changes → **autocroissant-psd-extraction-campaign**;
  committing, pushing, or reverting anything (including pickles that passed the gate) →
  **autocroissant-change-control**.
- **Live bot symptom triage** (bot won't start, commands missing, messages not sending) →
  **autocroissant-debugging-playbook**.
- **The stories behind the red flags** (removeprefix bug, whitespace saga, old_stats ballooning)
  → **autocroissant-failure-archaeology**.
- **Whole-corpus parser regression checks** (old parser vs new parser on every PSD; sandboxed local
  sweep) → **autocroissant-validation-and-qa** §4.1 (method A is scripted: `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/parse_all_ns.py` + `compare.py`, table in `reference/tools-overview.md`).
- **First-principles analysis beyond these five tools** (API budgets, queue timing, designing a
  new experiment) → **autocroissant-analysis-toolkit**.
