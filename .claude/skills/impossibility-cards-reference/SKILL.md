---
name: impossibility-cards-reference
description: What AutoCroissant's card data means. Use for cards, PSD layers and the midline, ability text, the type-injection algorithm and [type] tokens, hp/def/atk/spd, stars, folder-to-classification, CardInfo/CardStats and db/ stats.json / old_stats.json, aliases and ambiguous names, the /query, /query_ability and /query_rulebook syntax, what UNKNOWN TYPE means. Game rules are impossibility-simulator-rules.
---

# Impossibility Simulator: the card data model, as encoded here

All counts and line numbers verified 2026-07-11; §3.3, §4.1, §6 timestamp semantics and §8-9
updated 2026-10-19 (icon font, `.DS_Store` fix, `force_update` default) and 2026-10-20 (exact token
spellings, remote-mode default, blob-sha re-parsing, new CardInfo fields incl. the database-only `subseries`, §6 line refs). Line numbers drift; every volatile fact has a
re-verification one-liner in `reference/provenance.md`. Commands assume
cwd = `/Users/michaelsrouji/Desktop/AutoCroissant` (this repo's root).

This skill explains what a mid-level newcomer cannot infer from the code alone: what the folders
mean, what the PSD layers mean, how ability text and stats are actually extracted, what the pickles
contain, and how the query language behaves. It documents the system as it IS, including its
anomalies — do not "fix" anything you learn about here without reading
`autocroissant-change-control` first.

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/impossibility-cards-reference/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `repos-folders.md` | 13 KB | §1, 2 | the two repos, folder to classification, excluded folders |
| `psd-anatomy.md` | 11 KB | §3, 3.1, 3.2, 3.3, 3.4, 3.5 | PSD layers, the midline, stats, sorting |
| `type-injection.md` | 14 KB | §4, 4.1, 4.2 | [type] injection, icon-font tokens in the parser, word effects |
| `validation.md` | 5 KB | §5 | what each CardValidator problem means |
| `data-schemas.md` | 23 KB | §6 | CardInfo, CardStats, db/ files, history records |
| `querying.md` | 23 KB | §7, 7.1, 7.2 | /query names and aliases, the /query_ability DSL |
| `provenance.md` | 11 KB | §9 | re-verifying a fact after editing this skill |

## 8. When NOT to use this skill

- Running the bot, running `/update_stats`, pushing/pulling pickles, machine handoff →
  **autocroissant-run-and-operate** (it owns the operating rule: since 2026-10-20 `/update_stats` reads
  GitHub only; local mode was archived because local timestamps re-archive every card; history in
  **autocroissant-failure-archaeology** Entries 1, 10.10 and 10.12).
- The icon font itself (token grammar, badges, codepoints, rebuilding it), Types/ icon naming across
  repos, the card website → **ttscardmaker-companion**.
- Diagnosing or FIXING a mis-parsed card, shrinking the exclusion lists, changing injection
  heuristics → **autocroissant-psd-extraction-campaign** (executable plan) with
  **autocroissant-validation-and-qa** as the acceptance gate.
- How to invoke `parse_one.py` / `gap_trace.py` / `dump_psd_layers.py` / `inspect_card_data.py` /
  `diff_stats.py` and read their output → **autocroissant-diagnostics-and-tooling**.
- Constants as CONFIG (defaults, what is runtime-settable) → **autocroissant-config-and-flags**.
- Committing pickles or any schema/code change discipline → **autocroissant-change-control**.
- Queue/threading mechanics behind these commands → **autocroissant-architecture-contract**.

