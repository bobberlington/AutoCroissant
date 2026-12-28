---
name: autocroissant-validation-and-qa
description: "What counts as evidence that an AutoCroissant change is safe or finished. Use before: calling a change safe or done, reviewing a Card sync data commit (the data gate policy), or changing commands/psd_analyzer.py or CardValidator; also for test, validate, regression, the golden cards (Mini Doomer, The Freezer, The Lich King), the pytest suite in tests/, adding a validator check."
---

# AutoCroissant validation & QA: what counts as evidence

What counts as evidence that a change is safe or finished: the evidence hierarchy, problem counts, golden cards, parser
acceptance, the data gate policy. "Looks right" is not evidence; numbers are.
A number that moved without an explanation means unsafe. Never publish a hand build to the `data` branch outside the
Card sync fallback; never print or commit `config.py`.

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/autocroissant-validation-and-qa/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `evidence.md` | 13 KB | intro and jargon, §1 | which evidence is enough, the test suite, card image parity |
| `problems-and-goldens.md` | 10 KB | §2, §3 | counting problem cards; golden card expected values (canonical); nominating one |
| `parser-acceptance.md` | 11 KB | §4, §4.1 | accepting a parser change, old-vs-new parser over all PSDs, PARSER_VERSION |
| `data-gate-and-checks.md` | 5 KB | §5, §6, §7 | the data gate policy, adding a CardValidator check, what a regression is |
| `provenance.md` | 12 KB | §9 Provenance and maintenance | re-verifying a fact after editing this skill |

## 8. When NOT to use this skill

- **Tool invocation details** (script flags, output-field meanings, all five diagnostics
  scripts incl. `dump_psd_layers.py`) → **autocroissant-diagnostics-and-tooling** (the
  scripts live in its `scripts/` dir; this skill only states which numbers gate what).
- **The extraction campaign's specific phases/gates and the solution menu for the
  type-injection problem** → **autocroissant-psd-extraction-campaign**.
- **Shipping**: committing, pushing, the data gate, what must never be
  committed → **autocroissant-change-control**; the /pull//update flow anatomy →
  **autocroissant-run-and-operate** §5.
- **Incident history** (removeprefix bug and its 2026-10-19 fix, eb9aa84 revert, whitespace saga
  details) → **autocroissant-failure-archaeology**.
- **TTSCardMaker-side checks** (font rebuild byte-identity, migrating PSDs to tokens, the website
  build) → **ttscardmaker-companion**.
- **Card-domain semantics** (classification table, layer rules, injection algorithm,
  schemas) → **impossibility-cards-reference**.
- **Debugging a live symptom** (bot misbehaving now) → **autocroissant-debugging-playbook**.
