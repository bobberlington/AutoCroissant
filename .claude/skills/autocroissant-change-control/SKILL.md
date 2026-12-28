---
name: autocroissant-change-control
description: "How AutoCroissant changes are classified, gated and shipped. Use before: committing, pushing, merging or reverting; adding, renaming or removing a slash command; editing requirements files (requirements-bot.txt: the jetson's pins) or .gitignore; an import in a module the bot loads (the card toolchain stays out); moving CardInfo/CardStats or a commands/*.py module; touching the card data or the /pull and /update self-update; \"cleaning up\" odd code (x[len(x)-1], func = to_thread(func))."
---

# AutoCroissant change control

How a change is classified, gated and shipped: code, data, config and TTSCardMaker changes, what may never be
committed, and the new-command checklist.
Every change is bound by the non-negotiables below. Classify it (`reference/change-classes.md`) before shipping.

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/autocroissant-change-control/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `change-classes.md` | 8 KB | intro and jargon, the four change classes, what /pull and /update do | which gate a change needs, review and deploy, self-update |
| `data-gate-and-never-commit.md` | 5 KB | the data gate, what must never be committed | reviewing card data, gitignored files and secrets |
| `new-slash-command.md` | 6 KB | checklist: add a new slash command | adding a command |
| `safe-looking-changes.md` | 5 KB | changes that look safe but aren't | before a cleanup, rename or simplification |
| `standing-rules.md` | 13 KB | the owner's working rules: attended or not, commits, load, tests, research, workflows, clones, shipping, fork releases, card pushes, Photoshop, browser, jetson | the one bullet for what you are about to do |
| `provenance.md` | 9 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

## Non-negotiables

Each rule cites the incident that created it. Rules without their incident get
ignored — read the story before you decide the rule doesn't apply to you.

| # | Rule | Rationale + incident |
|---|---|---|
| 1 | **Don't churn `x[len(x)-1]`, and never sweep code mechanically.** Nothing is compiled since 2026-11-11, so `x[-1]` is fine in new code; the old idiom stays where it is. | Cythonization (f7c915c, 2025-12-02) set `wraparound=False`, making `x[-1]` undefined behavior in compiled code. dd800bc (2026-01-30) is a one-line commit converting `bboxes[-1]` → `bboxes[len(bboxes)-1]`. The same mechanical negative-index purge in f7c915c also introduced the `removeprefix` local-path bug, live until 2026-10-19 — full story in **autocroissant-failure-archaeology** Entry 1 |
| 2 | **Never collapse runs of whitespace in ability text.** | Gaps of 3+ spaces are where type icons sit; they are the injection signal for `_inject_type_names`. The 2026-02-08 whitespace saga (8 commits in one day — 7 parser commits plus a mid-saga PICKLE — 1c26747 through 3bbaa2b/4bcee6b; chronology in autocroissant-failure-archaeology Entry 2) added `\s{2,}` collapsing to fix two cards, broke others, and ended with 3bbaa2b "Fix the issue of collapsing spaces" deleting the collapsing entirely. Whitespace is load-bearing |
| 3 | **All Discord sends from worker code go through `queue_*`.** No direct awaits of Discord from workers. | Single event loop + deferred dispatch with a fallback chain that survives the 15-minute interaction-token expiry. Detail owned by **autocroissant-architecture-contract** |
| 4 | **No AI on main.** Since 2026-10-20 the AI generation code lives only on branch `archive/ai-generation`; main must run with requirements.txt alone and gets no torch-family imports. | The diffusion capability is an experiment by owner doctrine; the bot must run perfectly without it. Verified 2026-07-11: clean venv with requirements.txt only → `import main` succeeds, torch absent. Detail owned by **autocroissant-ai-boundary** (branch `archive/ai-generation`) |
| 5 | **Every data change is reviewable.** The card data is JSON, one card per line, on a branch whose commits carry per-card lines; the build's gates refuse the known bad shapes, and diff_stats.py measures any two data commits. | cca0aaf (2025-11-10) pushed a bad pickle snapshot (old_stats.pkl 3196 → 12041 bytes, duplicate archiving); it shipped because nobody could see what changed inside a binary blob. Reverted same day (eb9aa84). Hence the JSON data and the gates (DATA_BUILD_ACTION.md, 2026-10-22) |
| 6 | **Data from the archived local traversal (branch `archive/local-update-stats`) never reaches the card data.** It exists for sandbox sweeps only. | History: until 2026-10-19 local mode no-op-stripped "TTSCardMaker" from absolute paths and would have misclassified every card (the removeprefix bug, fixed with `relpath`; archaeology Entry 1). Still true after the fix: with its default `use_local_timestamp=True`, local mtimes are compared with stored GitHub commit dates — 813/813 newer on 2026-10-19 — so a local run archives every card into old_stats.pkl, the cca0aaf/e5f5393 balloon pattern (docs/BUGS_AND_IMPROVEMENTS.md B6). The slash default became remote on 2026-10-20 and the same day local mode was archived: `use_local_repo`/`use_local_timestamp` no longer exist on the command, and stored reminders naming them fail binding when due (the `RETIRED_OPTIONS` dropping shim was removed 2026-10-25) |
| 7 | **Never overwrite a card maker's newer Photoshop work.** Re-check each card's blob on origin/main right before a card push. | 2026-11-11: the guards rewrote Croissant's own push (TC 4047d03e over his 78756b52; TC 91142142 put his Tyler and Pizza back as he pushed them); the owner paused the guards' rewrites for about 25 minutes (archaeology 10.39) |
| 8 | **Every scripted card commit without a real card change carries `Card-sweep: <kind>`** (`changelog.SWEEP_TRAILER`). | 2026-11-09: batches without it posted about 950 cards to Discord as New art |
| 9 | **A Fable review on API credits before every code push, both repos.** Code = `.py`, `.lua`, `.js`, `.html`, `.css`, `.yml`, `.sh`, requirements files; a push with none (docs, skills, `reminder.json`, data, PSD/PNG cards) skips it. After fetch, rebase and the suite: `credits_review` with `role_file=/Volumes/Work/AutoCroissant/.claude/credits-roles/push-review.md` (absolute, for both repos), `diff="@{u}...HEAD"` (three dots), `repo=<repo>`, the touched code files in `files`. Workflow agents: `claude-credits review -q "<question>" --role-file <same> --diff '@{u}...HEAD' --repo <repo> -f <file>...`. Check each finding against the code; fix a real BLOCKER, rerun the suite, push (no second review unless the fix is large). If the tool has no credit, one Opus agent review instead. A diff touching `site/logins/` never goes as `diff` (diffs are not path-filtered; the tool refuses those paths only as files): write `git diff @{u}...HEAD -- . ':!site/logins'` to a file in `$TMPDIR` and pass that in `files`. | Owner 2026-12-10: the plans' monthly API credits are free and expire; a second model catches what one light pass misses (the `claude-credits` MCP server) |

## When NOT to use this skill

- Diagnosing why something is broken → **autocroissant-debugging-playbook**.
- The history/root-cause behind an incident cited here (removeprefix bug, eb9aa84
  revert, whitespace saga, the 2026-10-19 fix batch) → **autocroissant-failure-archaeology**.
- The TTSCardMaker side (icon font, card website, Types/ naming) → **ttscardmaker-companion**.
- Queue/threading/registration internals and invariants → **autocroissant-architecture-contract**.
- Running, restarting, syncing, or handing the bot between machines → **autocroissant-run-and-operate**.
- diff_stats.py and the other scripts' usage/outputs → **autocroissant-diagnostics-and-tooling**.
- Evidence standards and the parser-change acceptance procedure → **autocroissant-validation-and-qa**.
- Adding/altering config fields or flags → **autocroissant-config-and-flags**.
- Environments, requirements files, dependency installs → **autocroissant-build-and-env**.
- Anything AI/diffusion-side → **autocroissant-ai-boundary** (branch `archive/ai-generation`).
- Command-description and help-text wording → **autocroissant-docs-and-style**.
- Card semantics (folders, layers, injection) → **impossibility-cards-reference**.
