# Session 2026-12-24: leaner Claude Code process

Owner-approved housekeeping, from a brief another session relayed. No bot or parser code changed (two skill
helper scripts, one test line, the corpus pin); the jetson is unchanged (5553f8da). The Fable push review ran: its blocker (the worker lacked the
`Card-sweep` trailer rule) and the other agent-rule gaps are fixed, the fixes not reviewed again.

## Done

- **Skills split.** The five largest are now a 4-10 KB index over `reference/<topic>.md`, moved verbatim by script (one
  `---` separator dropped, no text lost; section numbers unchanged): ttscardmaker-companion (193 KB), failure-archaeology
  (110), run-and-operate (110), cards-reference (102), config-and-flags (93). The rule is docs-and-style §7.4.
  `provcheck.py` and `grepcheck.py` now read the topic files too; same hits before and after (26 and 40).
- **Agents.** `.claude/agents/ac-scout.md` (read-only, Sonnet) and `ac-worker.md` (edits, Opus). They skip CLAUDE.md, so
  their safety rules are in their bodies. The scout starts at ~4,500 tokens, a main session here at 21,000-26,000. The
  worker has not been test-run.
- **Settings** (this Mac only): claude.ai connectors and the clangd/swift LSP plugins off for this project.
- **Workflows** run without asking when the work is truly parallel or very large (global CLAUDE.md); ultracode stays off,
  so the plan's starting prompt no longer opens with it.
- **Dead path** `/tmp/ac_sandbox` fixed in validation-and-qa.
- **TTSCardMaker clone.** Today's test-blob fetches (~3.5 GB) and the small 12-09 packs merged: 49 packs to 2.

## Tests

1352 passed, 0 failed. The first push went out with 3 `test_corpus` tests red: they needed 293 old PSDs (4.07 GB) the 12-09
re-clone left out. Then (owner: "do this") the corpus pin moved from TC 2fda705b (11-10) to e5259412 (12-05), whose PSDs are
all local: 772 PSDs, 780 parses. Checked: the 390 cards with an unchanged file parse the same; all 780 match the published
`db/stats.json` on ability, stats, stars and types (24 printed titles differ from the published name, as the build intends).
`test_corpus` now also covers a card in the top folder (it matched none before).

## Lesson

After a re-clone a failing test names only its first missing blob, so "run, fetch, rerun" took ~8 rounds while the owner
was gaming. List a test's blobs up front (`git cat-file --batch-check`) and hold a multi-GB fetch until the game is closed.
Ask first whether the pin still has to be that old: moving it needed no download.

## For the owner

`pacman.psd` and `pacman.png` sit in TTSCardMaker's top folder (Croissant, 11-26): the card's type is `unknown` on the site
until it moves into a card folder.
