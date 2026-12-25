---
name: autocroissant-config-and-flags
description: Catalog of every AutoCroissant setting, its default and where it lives (config.py field names, global_config.py, module constants, TTSCardMaker repo settings). Use for config, flag, setting, default, where is X configured, why did my setting reset (nothing set at runtime persists), TOKEN, ADMINS, GIT_TOKEN, ACTIONS_TOKEN, CARD_GUARDS, SITE_URL, LOCAL_DIR_LOC, ICON_* and EFFECT_* constants.
---

# AutoCroissant: Configuration and Flags

All facts verified against the working tree on 2026-07-11; re-verified 2026-10-19 against HEAD a7a4bb3 plus
the uncommitted working tree (new: icon-font constants in psd_analyzer, commands/type_emojis.py, the
reminder constants in analytics.py, `force_update` default); re-verified 2026-10-20 against HEAD 9fb3093
(AI code only on branch `archive/ai-generation`, `browser_cookies`, `SITE_URL`); re-verified 2026-10-23 against main 2ada357
(ACTIONS_TOKEN, the global_config additions, the push guards, parity and bake knobs, the admin gates). Line numbers and defaults DRIFT —
before relying on any table here after the repo has moved, rerun the one-line commands in
`reference/provenance.md`. The master drift check is:

```
grep -rn "getattr(config" --include="*.py" .
```

(cwd = repo root `/Users/michaelsrouji/Desktop/AutoCroissant` for every command in this file.)

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/autocroissant-config-and-flags/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `config-py.md` | 10 KB | config.py; The 8 fields main reads; AI fields; browser_cookies; ADMINS; vram_usage | config.py fields, ADMINS, browser_cookies, AI fields |
| `global-config.md` | 8 KB | global_config.py | global_config.py constants |
| `actions-constants.md` | 17 KB | the push guards; commands/card_preview.py; commands/card_preview_branch.py; commands/card_preview_lane.py; commands/card_plates.py; psd_edit parity and card_bake limits | constants of the guards, previews, plates, psd_edit parity and the bake |
| `module-constants.md` | 25 KB | Module-constant catalog; card modules; the card data build; commands/query_card.py; commands/card_grid.py; commands/utils.py; commands/music_player.py; commands/diffusion.py; commands/github_api.py; commands/type_emojis.py; commands/tts_save.py; commands/git_commit.py; commands/font_check.py; commands/card_check.py; commands/psd_details.py; commands/card_runner.py; commands/analytics.py; commands/forum_votes.py; commands/card_sync.py | every other commands/*.py constant |
| `repo-settings.md` | 9 KB | TTSCardMaker repo settings; The psd-tools fork pin; requirements-bot.txt | TTSCardMaker variables and secrets (names), the psd-tools pin, requirements-bot.txt |
| `runtime-traps-adding.md` | 5 KB | Runtime-settable vs restart-required; Defaults-mismatch traps; How to add a new config field | runtime-settable or restart, default mismatches, adding a config field |
| `provenance.md` | 16 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

## The four configuration layers

| Layer | Where | Committed to git? | Takes effect |
|---|---|---|---|
| Secrets + per-machine knobs | `config.py` (repo root) | NO — gitignored, mode 0700 | on restart only (read once at import) |
| Shared constants | `global_config.py` | yes | on restart (code edit) |
| Module constants | the `# Configuration` block at the top of each `commands/*.py` | yes | on restart (code edit) |
| Runtime setters | none on main since 2026-11-12 (`/set_ratio` and `/set_repo` deleted, owner; the four AI setters are on branch `archive/ai-generation`) | n/a | immediately — and LOST on restart |

Mental model: `config.py` is read ONCE, at import time, into module-level constants via
`getattr(config, "field", default)`. Nothing in the codebase ever re-reads it, and nothing ever
writes it. Consequences: (a) editing `config.py` does nothing until restart; (b) `/set_*` changes
do nothing after restart. Both directions of that asymmetry confuse people — see the
"Runtime-settable vs restart-required" section.

## When NOT to use this skill

- Setting up an environment from scratch, installing requirements
  → **autocroissant-build-and-env**.
- What a flag's SUBSYSTEM actually does beyond the flag (diffusion pipeline internals →
  **autocroissant-ai-boundary** (branch `archive/ai-generation`); card parsing/validation semantics →
  **impossibility-cards-reference**; queue/dispatch machinery →
  **autocroissant-architecture-contract**).
- Starting/operating the bot, reminders in practice, the /pull//update flow →
  **autocroissant-run-and-operate**.
- Diagnosing a misbehaving flag at runtime → **autocroissant-debugging-playbook**.
- The history of why a default changed → **autocroissant-failure-archaeology**.

