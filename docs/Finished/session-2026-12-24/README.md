# Session 2026-12-24: leaner Claude Code process

Owner-approved housekeeping, from a brief another session relayed. No bot, parser or test code changed (only two
skill helper scripts); the jetson is unchanged (5553f8da). The Fable push review ran: its blocker (the worker lacked the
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

1347 passed, 1 skipped, 3 failed at a missing file, not on a parse: `test_corpus[Auxiliary]`, `[Creatures]` and `[Items]`
need 293 old PSDs (4.07 GB) the 12-09 re-clone left out. Pushed without them on the owner's word (nothing
here touches the parser). The fetch is in the plan, "Where to start".

## Lesson

After a re-clone a failing test names only its first missing blob, so "run, fetch, rerun" took ~8 rounds while the owner
was gaming. List a test's blobs up front (`git cat-file --batch-check`) and hold a multi-GB fetch until the game is closed.
