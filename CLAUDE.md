# AutoCroissant

A Discord bot (`main.py`, `commands/`) and the card toolchain for TTSCardMaker (`~/Desktop/TTSCardMaker`: card PSDs, the website `site/`,
the TTS save, the Actions). The jetson runs the bot; TTSCardMaker's Actions run the toolchain from this repo's main.

## Start of a session

Read `docs/NEXT_SESSION_PLAN.md` (what is open). Then only what the task needs: each skill's `SKILL.md` is an index, read one
`reference/<topic>.md`; `autocroissant-architecture-contract` says which skill. Before proposing a change: `docs/RULED_OUT.md`.

Every turn re-reads the whole context, so what you load is paid for again on each later call. Grep, then read ranges; keep a
command's output under about 5 KB; big reads and log digging go to `ac-scout`. One script instead of ten calls.

## Ship

1. Work in a worktree under `~/Documents/Tools/wt/` on `work/<name>`; never in the Desktop checkouts.
2. `python3 scripts/gate.py [TTSCardMaker tree]`: the whole suite, affected tests first, then what the push owes.
3. A code change gets one review (role `.claude/credits-roles/push-review.md`): Fable on API credits, else one Opus `ac-worker`. Fix the blockers.
4. `python3 scripts/ship.py`: checks, locks, pushes. Deploy (`jetson-deploy`) only when it says the bot's files changed.
5. Two repos: the side the other runs lands first. A TTSCardMaker push holds its lock until its Actions are green.

The non-negotiables and the longer rules: `autocroissant-change-control` (`SKILL.md`, `reference/standing-rules.md`). `.claude/hooks/guard.py`
refuses the commands that broke something before; its message names the right one.

## Who does the work

- Inline: up to about 10 tool calls, lookups, docs, memory, housekeeping.
- One agent: a job that would flood this context, or a judgment that must not be yours. `ac-scout` (Sonnet) returns evidence, never a
  verdict; `ac-worker` (Opus) builds or reviews.
- A workflow, without asking: several lanes at once or research rounds.
- A second pair of eyes only where a mistake costs: card data, PSDs and pictures, the parser, the bot's sends, the push itself. Anything else rides on the gate.
- A new check names the incident it prevents and costs less than it.

## The machine

The owner's games and other projects come first: heavy work under `taskpolicy -c utility nice -n 15`, one full suite at a time, at
most 2 workflows; `gate.py` picks the worker count. Kill by exact PID. Scratch in `$TMPDIR`, long-lived files in `~/Documents/Tools/wt/scratch/`.

## Always

- User-facing text uses the rulebook's terms, in a few words. Commit subjects are short, with no Claude attribution.
- Secrets (config.py, tokens, webhook URLs, `site/logins/`) are never printed.
- End of a session: the plan updated, a report in `docs/Finished/session-<date>/`, memory for what the repo doesn't hold, worktrees and branches gone.
