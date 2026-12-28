---
name: impossibility-simulator-rules
description: "How the Impossibility Simulator card game is played, per the website rulebook's chapters. Use for: explain the rules, what a timing tag means ((1CD), (1GCD), (2U), (1/2CD)), cooldowns and charge, turn order and pair turns, damage (ATK - DEF), minions, field cards, items and the N.M.E. shop, reactions, status effects, defeat, which chapter says X, rule changes from Discord, checking a /query_rulebook answer."
---

# Impossibility Simulator: the rules of the game

The game's rules live only in the website's chapters, `~/Desktop/TTSCardMaker/site/rulebook/NN-slug.md`: quote them.
(08) or (ch 08) is a chapter number. Where the chapters are silent or disagree, say so (`reference/answering-and-gaps.md`,
"Known gaps and ambiguities"); never fill a gap by guessing. Use the rulebook's words only.
Also here: `reference/glossary.md` (every defined term and tag by chapter) and `reference/data-facts.md` (card-data counts).

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/impossibility-simulator-rules/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `overview-setup-winning.md` | 8 KB | §1, §2, §11, §12 | the game in one page, starting hand, death and winning, a worked turn |
| `timing-tags.md` | 13 KB | §3 | turn order, pair turns, every timing tag, cooldowns and charge |
| `stats-creatures-items-types.md` | 11 KB | §4, §5, §6, §10 | HP/DEF/ATK/SPD and damage, minions, Auxiliary cards, items and shops, types |
| `abilities-field-status.md` | 8 KB | §7, §8, §9 | reactions, negation, how ability text reads, field cards, status effects |
| `answering-and-gaps.md` | 11 KB | intro (card-data counts), §13, §14, rule changes from Discord, known gaps | answering a rules question, checking /query_rulebook, where chapters disagree |
| `data-facts.md` | 53 KB | card counts, types, status effects, tags, TTS table (its own §0-8) | numbers behind the rules |
| `glossary.md` | 33 KB | every defined term and tag, by chapter | what a word means |
| `provenance.md` | 5 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

## When NOT to use this skill

| Task | Use instead |
|---|---|
| How card DATA is encoded: folders, PSD layers, stats extraction, type injection, card data schemas, the /query DSL | impossibility-cards-reference |
| The icon font, [type] tokens, timing-tag badges, the card website or deck builder, anything in ~/Desktop/TTSCardMaker | ttscardmaker-companion |
| Running the bot, /update_stats (the card data, which also carries the chapters as db/rulebook.json) | autocroissant-run-and-operate |
| A card whose ability text or type parsed wrong | autocroissant-psd-extraction-campaign, autocroissant-diagnostics-and-tooling |
| Help text, describe strings, skill-writing conventions | autocroissant-docs-and-style |
| An AI that answers rules questions (RAG, /ask) as a future feature | autocroissant-research-frontier |
