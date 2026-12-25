---
name: autocroissant-docs-and-style
description: AutoCroissant's docs of record and house code style. Use for /help text in commands/help.py, app_commands.describe strings, keeping both in sync with the commands, docstrings, module layout and section banners, import style, a new module in commands/, and writing or updating a skill (SKILL.md template, frontmatter, provenance, which skill owns which fact).
---

# AutoCroissant docs and style

House style and docs-of-record maintenance for a personal Discord bot with **no
CI** and only a short `README.md` (since 2026-10-20: run, test, deploy, where the docs are) and an offline pytest
suite in `tests/`. The documentation users actually see is generated from code: the `/help` command reads dictionaries in
`commands/help.py`, and Discord's slash-command UI shows the
`@app_commands.describe` strings from `main.py`. Those two surfaces plus this
skill library are the docs of record (the README and `docs/` point into them) — keeping them truthful is the
whole job. Facts and line numbers verified 2026-07-11 (repo at commit 284d13c);
sections 2-5 and 7 re-verified 2026-10-20 (HEAD 9fb3093; AI generation now lives
only on branch `archive/ai-generation`). Re-verify with the commands in
"Provenance and maintenance" before trusting a line number.

The repo was READ-ONLY during this skill's authoring, so the drift found below
is **recorded, not fixed**. Fixing it is a real change: route it through
`autocroissant-change-control` like any other edit.

---

## 1. The three docs of record

| Doc | Where | Audience | Renders as |
|---|---|---|---|
| Help dictionaries | `commands/help.py` (five category dicts) | Discord users running `/help` | Code-fenced message, split at 1950 chars |
| Describe strings | `main.py` `@app_commands.describe(...)` on each command | Discord users typing a command | Grey hint text under each parameter in the Discord UI |
| Skill library | `.claude/skills/*/SKILL.md` and `reference/*.md` | Engineers and models working on the repo | Loaded on demand by trigger match |

Nothing else counts. Comments in module code are helpful but nobody is promised
they exist; these three surfaces are the ones with a maintenance contract.

## 2. help.py anatomy

`commands/help.py` (101 lines as of 2026-11-21) is five module-level dicts, a
router function, and `__all__`. The style rules in section 5 apply to it too.

### 2.1 The five dicts

The cutover's override dict (`card_sync_commands`, `_with_card_sync`) went with `CARD_SYNC` on 2026-10-25: its texts are
the five dicts' own now.

| Dict | help.py line | Entries (2026-11-12) | /help category |
|---|---|---|---|
| `general_commands` | 7 | 13 (`/list_guild_channels`, `/get_channel_messages` added 2026-10-20; `/forum_votes` 2026-11-09) | `general` (also the fallback) |
| `text_commands` | 24 | 3 (rewritten 2026-10-19 for the new reminder system; 2026-10-24 `/reminders` replaced `/list_reminders`) | `text` (reminders) |
| `card_commands` | 31 | 6 keys = 5 commands (incl. `/sync_emojis` and `/website`) + 1 `"Query syntax"` pseudo-entry | `card` |
| `stats_commands` | 50 | 5 (`/update_metadata`, `/mass_replace`, `/update_tts_save`, `/bake_cards` retired 2026-10-25; `/view_old_metadata` deleted 2026-11-12) | `stats` |
| `music_commands` | 59 | 16 (`/volume` deleted 2026-11-12) | `music` |

Total: 43 keys, 42 real commands documented (2026-11-12; 47 from 2026-11-09, with `/forum_votes`) (all of them, 2026-10-25: the five Discord commands that pushed to the card repo, `/alias` among them, retired to branch `archive/discord-edits`). The `"Query syntax"` key is a sanctioned pseudo-entry — a non-command key used to document the `/query_ability` DSL.

### 2.2 Entry format

Since 2026-11-04 (owner: concise): one line per command. Key = the signature, `<angle>` required, `[square]`
optional, no trailing colon; value = one short sentence, `(admin)` when gated. No per-option bullets: Discord's
picker shows each option's hint (main.py's describe strings). The `"Query syntax"` pseudo-entry keeps its lines
(the picker can't show them). print_help writes `key: value` per line in one code block. A real entry:

```python
    "/react <reactions> [message_id]":       "Adds reactions to a message (default: the latest).",
```

### 2.3 How print_help routes

`print_help(interaction, help_wanted)` (help.py:78-93) is a plain if/elif
chain: `"text"` → text_commands, `"card"` → card_commands, `"music"` →
music_commands, `"stats"` → stats_commands (help.py:86-87), and **anything
else falls through to general_commands** (else at help.py:88-89). The
`"general"` choice works only via the fallback (there is no explicit
`elif help_wanted == "general"`). The slash command's Choice list
(main.py:197-203) offers exactly: text, card, music, stats, general.

Rendering: one `f"{cmd}: {desc}"` line per entry inside a ` ``` ` code fence (help.py:91), sent with
`queue_long_message` (split at the 1950-char BREAK_LEN, one
`queue_message` per part) — never a direct await (see section 5.6).

Adding a category = three edits in lockstep: new dict in help.py, new `elif` in
`print_help`, new `Choice` in main.py:197-203 — plus updating `/help`'s own
signature key (skipping it left `stats` out of `/help`'s entry until 2026-10-20).

### 2.4 THE CHECKLIST (the rule this skill exists to enforce)

Every new or changed slash command updates **all three** in the SAME change:

1. `main.py`: the `@tree.command(name=, description=)` + `@app_commands.describe(...)` strings.
2. `commands/help.py`: the entry in the correct category dict (matching
   signature, matching defaults, matching admin marker).
3. If behavior/defaults changed: re-read the existing help.py entry and
   describe strings and correct them.

Rationale: the 2026-07-11 audit (section 3) found 4 undocumented commands and
3 factual lies that accumulated precisely because these were treated as
separate chores. The
2026-10-19 additions followed the checklist: `/sync_emojis` landed with its main.py
describe strings and a help.py entry in the same change, and the reminder rewrite
updated both surfaces together (`(admin only)` now appears in BOTH places for
`/set_reminder`). The full
add-a-slash-command procedure (sync, registration pattern, gates) is owned by
`autocroissant-change-control`; this checklist is the documentation slice of it.

## 3. Known drift (audited 2026-07-11, re-audited and fixed 2026-10-20)

### 3.1 Coverage drift: none (0 of 42 missing, 2026-11-12)

The four missing entries (`/view_old_metadata`, deleted 2026-11-12, `/list_guild_channels`, `/get_channel_messages`,
and `/list_guild_members`, which was removed instead: C6) were fixed 2026-10-20; `tests/test_robustness.py`
asserts help.py covers exactly the registered commands. Nothing in help.py refers to a nonexistent command.
**Extraction trap**: do NOT grep for bare `name=` — `Choice(name=...)`
lines (e.g. main.py:198-202) will pollute the list. Use the anchored pattern:

```bash
grep -oE '@tree\.command\(name="[^"]+"' main.py | sed 's/@tree.command(name="//;s/"//' | sort > /tmp/main_cmds.txt
grep -oE '^    "/[a-z_]+' commands/help.py | sed 's|    "/||' | sort -u > /tmp/help_cmds.txt
comm -23 /tmp/main_cmds.txt /tmp/help_cmds.txt   # registered but undocumented
comm -13 /tmp/main_cmds.txt /tmp/help_cmds.txt   # documented but unregistered
```

### 3.2 Behavior drift: none open

D1 (/pull claimed a hard reset) and D2 (/export_cards `only_ability` said default True) were fixed
2026-10-20 in help.py and the main.py description/describe strings: **autocroissant-failure-archaeology**
Entry 10.20. Lesson kept: a describe string that states its default (`Default = False.`) is what
stops this class of drift.

When you fix any of these, delete its row here and re-run the section 3.1
extraction to confirm 0 missing — this section must describe the current tree,
not history (history belongs to `autocroissant-failure-archaeology`).

## 4. Command description conventions (main.py describe strings)

Derived from the live registrations (47 on 2026-10-25); follow these when writing new ones.
Re-find line numbers by quoting the example text. The cleanest recent end-to-end example is
`/sync_emojis` (main.py:583 + its help.py entry): admin marker in both surfaces, defaults
stated in every describe string. Discord caps a command description and each describe string at 100 characters.

| Convention | Real example (verified 2026-10-20) |
|---|---|
| State the default, in the string | `'Should we output the file as a csv? Default = True.'` (/export_cards); `'How many recent messages to search (-1 = all). Default = 100.'` (/purge) |
| State units and scale | `"Delay added to the first run (s/m/h/d/w, e.g. 30m or 1d). Default = none."` (/set_reminder's `offset`) |
| Mark admin gating in the command description | `description="Lists all guilds the bot is currently a member of (admin only)."` (every `lacks_admin`-gated command carries it; the list is autocroissant-config-and-flags' gate table; `tests/test_admin_gates.py` checks both surfaces) |
| Enums use `@app_commands.choices` with a `Choice` list, not free text | `help_type` (main.py:197-203) |
| Optional params carry their default in the Python signature | `num: Optional[int] = 100`, `force_update: Optional[bool] = False`, `play_next: Optional[bool] = False` |
| "Leave blank to view" pattern for getter/setter commands | `"Turn the votes on or off. Default = unchanged."` (/forum_votes: with no options it shows its settings; /set_ratio and /set_repo had the shape until 2026-11-12) |
| Big ints from Discord come in as `str` | `guild_id: str` / `channel_id: str` (main.py:563, 603, 621-622): `.isdigit()` check in main.py, `int()` in management.py (e.g. management.py:66). Snowflake IDs overflow Discord's integer options. Copy this pattern, don't fight it |
| Sentence case, trailing period | pervasive; keep it |

New admin commands put the "(admin only)" marker in BOTH places (`/stop_bot`, `/pull`, `/push` (removed 2026-10-25) and `/update`
lacked it in main.py until 2026-10-20).

## 5. House code style (derived from the code, not aspiration)

### 5.1 Module layout skeleton

Verified against `commands/psd_analyzer.py`, `commands/query_card.py`,
`commands/music_player.py`, `commands/help.py`, `commands/update_bot.py`; 2026-10-19
additions checked against `commands/type_emojis.py` and the rewritten `commands/analytics.py`.
Canonical order (psd_analyzer.py and query_card.py are the cleanest exemplars; type_emojis.py, 421 lines on 2026-10-20, is the smallest complete one —
Configuration, Helper Functions, Public API Functions, Initialization, Module Exports):

1. **Imports** — `from x import y` block; then a blank line; then `import config`,
   `from global_config import ...`, `from commands.utils import ...`.
2. Logger/warnings silencing if needed (psd_parser.py:22, music_player.py:24).
3. **`# Configuration` banner + CONSTANTS** — UPPER_SNAKE constants; config.py
   fields read via `getattr(config, "field", default)` so a sparse config.py
   never crashes an import (github_api.py:24, utils.py:17).
4. **Dataclasses / classes** (`@dataclass` heavily used; Enum where apt).
5. **Helper functions** (private-ish; `_underscore` names inside classes).
6. **Public API functions** — the sync functions main.py wraps as commands
   (banner named "Public API Functions", "Discord Command Functions", "Music
   Functions", etc. — name it for the content).
7. **`# Initialization` banner** — module-level singleton + `init_x()` function
   (`stats_db = StatsDatabase()` at card_models.py:343 and `init_psd` at the end of psd_analyzer.py;
   `card_repo = CardRepository()` + `init_query` at query_card.py:2433-2434).
8. **`# Module Exports` banner + `__all__`** — every bot command module ends with
   an explicit `__all__` list (even help.py, whose `__all__ = ['print_help']`),
   except utils.py (the shared toolbox), backup and card_grid; 16 card-side modules (the timelines tools,
   ability_place, era_bars, ...) have none either (2026-11-21).

Sanctioned variants (don't "normalize" them): analytics.py keeps its globals in a
`# Global State` section near the top (analytics.py:72) and adds topical banners between
Configuration and Public API (`Time Parsing`, `Command Parsing`, `Storage`, `Scheduler`);
music_player.py puts `state = MusicState()` immediately after its dataclass
(music_player.py:44) and has no bottom init section. main.py uses a different banner style —
`####################` boxes per command category (e.g. main.py:189-191) — keep
that style in main.py only.

Section banner format everywhere else, exactly 24 `=`:

```python
# ========================
# Configuration
# ========================
```

### 5.2 Import style

`from x import y` named imports are the house rule: 987 from-import lines vs 66 plain `import` lines in main.py,
global_config.py and commands/ on 2026-11-21 (the plain ones mostly card code's `import commands.psd_edit as psd_edit`
style aliases and `import numpy as np`). The 2026-10-20 census (after the code-health pass) was 207 vs 7; the 7 are `import config` ×2 —
music_player and utils; github_api reads it in a try/except — `import pandas as pd`, `import logging`,
tts_save's `import commands.repo_history as repo_history`, and setup.py's `shutil`/`sys` (setup.py went 2026-11-11)).
The standard library comes in by name too (`from dataclasses import dataclass, field`, card_models.py:7). The
deliberate exception: `import config` as a module, so
optional secret fields can be read with `getattr(config, "X", default)`. Follow
both halves of that pattern.

### 5.3 Docstrings

Triple-quoted. One-liners for simple functions
(`"""Send a message to the last active channel."""`, music_player.py:90).
Args/Returns sections for anything with non-obvious parameters — real shapes:
`get_card_url` has `Args:` and `Returns:` blocks (query_card.py:1305-1309); `update_bot`
has an `Args:` block (update_bot.py:120-122). No Sphinx/Google tooling
enforces this; match the neighbors.

### 5.4 The `x[len(x) - 1]` idiom (from the cythonized modules; nothing is compiled since 2026-11-11)

Nothing is compiled since 2026-11-11 (autocroissant-build-and-env §5), so `x[-1]` is fine in new code; the existing
`x[len(x)-1]` stays where it is (no sweep either way). The history below explains why the idiom exists.

It was the rule in the 10 modules setup.py compiled: analytics, card_edits, card_models, frankenstein, help, management,
music_player, psd_analyzer, psd_parser, query_card (repo_traverser until 2026-10-25). Until 2026-10-23 they built with
`wraparound=False`, where negative indexing was undefined behavior, and a past `bboxes[-1]` was
mechanically purged for exactly this reason (commit dd800bc; the mechanical
purge's semantic slip became the removeprefix local-path bug, fixed 2026-10-19). The
2026-10-20 census: 21 `x[len(x) - 1]` occurrences, **zero** negative indexes in
commands/ or main.py (the 2026-10-19 icon-font code uses `piece[1:len(piece) - 1]` and
`name[:MAX_NAME_LEN - len(NO_SUFFIX)]`, staying inside the rule); on 2026-11-21, with the card code grown, 96 and 119. A second compiled-module
rule (Cython 3.3: declare an annotated variable once) went with the build. Why the idiom is not swept away either:
`autocroissant-change-control` non-negotiable 1.

### 5.5 f-strings

Standard for all interpolation (`f"{cmd}: {desc}"` help.py:91;
`f"Synced commands to guild: {guild.name} ({guild.id})"` main.py:114). No
`%` or `.format()` in new code.

### 5.6 queue_* discipline in command functions

Worker functions are **sync** and never await Discord directly; they call
`queue_message` / `queue_file` / `queue_edit` / `queue_command`
(commands/utils.py:66-101) and main.py's queue loops do the actual sends.
`print_help` (help.py:78-93) is the minimal canonical example: sync def,
takes `Interaction`, ends in `queue_long_message`. The whole execution model and
why violating it deadlocks or drops messages: `autocroissant-architecture-contract`.

### 5.7 Type hints

Modern built-in generics and unions: `dict[str, str]`, `deque[str]`,
`Optional[VoiceClient]` (music_player.py:41; the code-health pass replaced `X | None` with
`Optional[X]` on 2026-10-20), `Optional[...]` in slash signatures. Annotate public API signatures; module constants get annotations
when non-obvious (`GIT_TOKEN: str = getattr(...)`, github_api.py:24).

## 6. Templates

### 6.1 help.py entry

```python
    "/my_command <required_arg> [optional_arg]": "One short sentence of what it does (admin).",
```

Drop "(admin)" if not perms-gated; option details go in main.py's describe strings, not here.

### 6.2 New module skeleton (commands/my_module.py)

```python
from discord import Interaction

import config
from commands.utils import queue_message

# ========================
# Configuration
# ========================
MY_CONSTANT = 42
MY_TOKEN: str = getattr(config, "MY_TOKEN", "")

# ========================
# Helper Functions
# ========================
def _helper() -> int:
    """One-line summary."""
    return MY_CONSTANT

# ========================
# Public API Functions
# ========================
def my_command(interaction: Interaction, arg: str) -> None:
    """Sync worker: never awaits Discord; ends in a queue_* call."""
    queue_message(interaction, f"Result: {_helper()} {arg}")

# ========================
# Initialization
# ========================
def init_my_module() -> None:
    """Called from on_ready via queue_command, not at import time."""

# ========================
# Module Exports
# ========================
__all__ = [
    'my_command',
    'init_my_module',
]
```

(Real modules put a blank line before each banner and use Args/Returns
docstrings on non-trivial functions — §5.3; dataclasses go between the
Configuration block and the helpers.)

Remember: a new module is not live until main.py imports it, wraps the
function (`my_command = to_thread(my_command)`), registers `@tree.command`,
and keeps the card toolchain out of the bot's import closure (`tests/test_bot_env.py`). Gates for all of that:
`autocroissant-change-control`.

### 6.3 SKILL.md skeleton

```markdown
---
name: autocroissant-<topic>
description: Load this skill when <trigger words, symptoms, command names —
  front-loaded>. Contains <one dense sentence of contents>.
---

# AutoCroissant <topic>

One-paragraph scope statement. Date-stamp: facts verified YYYY-MM-DD.

## <Body sections: tables and checklists over prose; a story/rationale
## attached to every rule; file:line for every load-bearing claim>

## When NOT to use this skill

| Task | Use instead |
|---|---|
| <adjacent task> | <sibling-skill-name> |

## Provenance and maintenance

- Fact X: `grep -n "..." file.py` (expect: ...)
- Refresh all date-stamps when you touch this file.
```

## 7. Maintaining this skill library

### 7.1 Frontmatter contract

`name` + `description`, nothing else. The description is the **retrieval
surface**: a cheap model decides whether to load your skill by reading only
that paragraph. Front-load trigger words; name concrete symptoms ("my edits
don't take effect"), command names (/update_stats), file names
(stats.pkl), and error strings. Then one dense sentence of what the
skill contains. A vague description ("helpful information about X") means the
skill never loads and might as well not exist.
Length: 250-450 characters (every agent's listing pays for it): a one-sentence purpose, then "Use for:" and the triggers; no history, dates or counts.

### 7.2 Provenance and maintenance sections

Every skill ends with one (`reference/provenance.md` in a split skill). Every volatile fact — line numbers, counts,
defaults, dates — gets a one-line re-verification command with the expected
value in a comment. When you touch a skill for ANY reason: re-run its
provenance lines, fix what drifted, and refresh its "as of" date-stamps in the
same edit. A skill whose provenance lines fail is worse than no skill — it
states falsehoods with confidence.

### 7.3 One home per fact — ownership map

Each fact lives in exactly ONE skill; everyone else points there with a 1-2
line summary at most. When editing a skill and tempted to explain a
neighboring fact, check this map and link instead.

| Skill | Owns |
|---|---|
| autocroissant-change-control | Change classes/gates, pickle-commit discipline, never-commit list, add-a-slash-command checklist, force_reset danger |
| autocroissant-debugging-playbook | Symptom → triage tables for live failures |
| autocroissant-failure-archaeology | Incident timeline, root causes with commit hashes, the removeprefix bug story (fixed 2026-10-19), the 2026-10-19 fix batch, dead ends/reverts |
| autocroissant-architecture-contract | Queue trio + to_thread model, module graph, singletons, registration pattern, invariants, known-weak points |
| impossibility-cards-reference | Card domain: folder classification, PSD layer semantics, type injection, parser side of stoogedings icon tokens (§4.1), validation, pickle schemas, query DSL |
| autocroissant-config-and-flags | Every config axis: config.py field names, constants, runtime-settable vs restart-required |
| autocroissant-build-and-env | Env setup, the requirements files (requirements-bot.txt: the jetson's), why nothing is compiled, stale-.so trap |
| autocroissant-run-and-operate | Start/stop/deploy, command sync, self-update flow ops, multi-machine handoff, /update_stats operating rule, reminders and type-emoji operations, artifact locations, TTS-save operations (card-sync.yml's TTS save step; tts-save.yml until 2026-10-24, /update_tts_save until 2026-10-25) |
| autocroissant-diagnostics-and-tooling | The 5 read-only scripts + golden outputs |
| autocroissant-validation-and-qa | Evidence standards, golden-card inventory, parser-change acceptance procedure, pickle-push gate |
| autocroissant-ai-boundary (archived: only on branch `archive/ai-generation`, not on main) | Toggleable-AI doctrine, lazy imports, requirements2 enablement, VRAM modes |
| autocroissant-psd-extraction-campaign | The executable extraction-improvement campaign |
| autocroissant-analysis-toolkit | First-principles investigation recipes with worked examples |
| autocroissant-research-frontier | The two ambitions + first steps + milestones |
| autocroissant-research-methodology | Evidence bar, idea lifecycle, keep-it-fun clause, research rounds (finders, builders, skeptics; the owner's bar) |
| ttscardmaker-companion (added 2026-10-19) | The TTSCardMaker side: stoogedings icon font (tokens, badges and their ring, manifest, codepoints, rebuild, renderer facts), a font rollout (card_sweep, the batch pushes; 2026-11-05), the status effect cards' Krabby Patty standard (§1.12, 2026-11-09), cross-repo icon-name contracts, the card website and its Pages workflow, the TTS save (card-sync.yml's step since 2026-10-24; tts-save.yml's history, §2.6), the missing-fonts audit, Photoshop automation recipes, the PSD migration prototype, the card timelines on the website (the `history` branch), the desktop app's site hook (`window.cardApp`, read-only) |
| impossibility-simulator-rules (added 2026-10-20) | How the game is played: rulebook rules, timing tags, damage arithmetic, status effects, glossary, known rulebook gaps |
| autocroissant-docs-and-style (THIS) | help.py/describe formats + sync checklist + drift audit; house code style; skill-library meta-rules; templates |

### 7.4 Add a new skill vs extend an existing one

Extend when the fact has an owner in the map (a new incident → archaeology; a
new flag → config-and-flags; a new command → its checklist already exists).
Add a new skill only when a genuinely new AXIS appears — a capability or
workflow no current owner covers — and then: claim ownership by adding a row
to the map above (this file), write the frontmatter to the 7.1 contract,
include "When NOT to use" naming the nearest siblings, and end with
provenance. Prefer 17 sharp skills over 30 overlapping ones; overlap is how
two skills drift into contradicting each other.

A SKILL.md is loaded whole, so keep it under about 60 KB. A bigger one becomes an index (scope, a file table with sizes,
"When NOT to use") over `reference/<topic>.md`; the five largest were split on 2026-12-24. Section numbers stay as they
were, so "§1.2" is still found through the index. New detail goes in the topic file, and briefs name the topic file.

### 7.5 Skills never route around change-control

No skill may instruct a reader to commit, push, edit pickles, or ship a code
change by a path that skips `autocroissant-change-control`'s gates, and no
skill may contradict `autocroissant-architecture-contract`'s invariants. If
your new content collides with either, the fix is a conversation with those
skills' text (and the owner), not a competing instruction. A skill library
that disagrees with itself trains readers to ignore all of it.

## When NOT to use this skill

| Task | Use instead |
|---|---|
| Actually shipping the doc fix / any commit, push, command add/rename, pickle touch | autocroissant-change-control (gates and procedure) |
| Understanding the queue/threading rules the style encodes, or where new code goes architecturally | autocroissant-architecture-contract |
| A live symptom (bot won't start, command missing, message not sending) | autocroissant-debugging-playbook |
| What a flag/constant does or its current default | autocroissant-config-and-flags |
| Why nothing is compiled (and why wraparound=False once existed) | autocroissant-build-and-env §5 |
| Card-domain semantics referenced by command descriptions | impossibility-cards-reference |

## Provenance and maintenance

All claims verified 2026-07-11 against commit 284d13c; re-verified 2026-10-20 against the working tree on 167f30a
(after the optimization pass).
Re-run before trusting; line numbers drift. Expected values in comments are the
2026-10-20 readings.

```bash
# Five dicts + router exist; help.py length
grep -nE '^(general|text|card|stats|music)_commands = \{|^def print_help' commands/help.py   # lines 7,24,31,50,59,78
wc -l commands/help.py                                                                       # 101

# print_help routes "stats"; else-fallback is general
grep -n -A1 'help_wanted == "stats"' commands/help.py        # 86-87 → stats_commands

# Slash choices for /help include stats (Choice noise is exactly why extraction is anchored)
grep -n 'Choice(name="stats"' main.py                        # 201

# Registered-vs-documented drift audit (expect 42 vs 42; 0 missing, §3.1)
grep -oE '@tree\.command\(name="[^"]+"' main.py | wc -l      # 42
grep -oE '^    "/[a-z_]+' commands/help.py | sort -u | wc -l # 42
# full diff procedure: §3.1 comm commands

# D1 fixed: only /update force_reset mentions a hard reset
grep -n 'hard reset' commands/help.py main.py                # main.py:240 (/update force_reset) only
# D2 fixed: both say default False
grep -n 'only_ability' commands/help.py main.py              # help.py:54 (signature only), main.py:378 "Default = False.", main.py:382 "= False"

# /help entry lists every category (fixed 2026-10-20)
grep -n '"/help <' commands/help.py                          # 8 (the categories are the Choice list)

# Module skeleton: banners in the exemplar modules
grep -n -A1 '^# ========================$' commands/psd_analyzer.py commands/query_card.py commands/type_emojis.py commands/music_player.py | grep -v '^\-\-$'

# Singletons + init functions
grep -n 'stats_db = StatsDatabase()\|card_repo = CardRepository()\|state = MusicState()' commands/*.py   # card_models:343, query_card:2433, music_player:44

# __all__ ends every command module except utils.py
grep -L '__all__' commands/*.py                              # 19: utils, backup, card_grid + 16 card-side (2026-11-21)

# Import-style census (from-imports should dwarf plain imports)
grep -hE '^(from|import) ' main.py global_config.py commands/*.py | grep -cE '^from '    # 987 on 2026-11-21
grep -hE '^(from|import) ' main.py global_config.py commands/*.py | grep -cE '^import '  # 66 on 2026-11-21

# len-1 idiom census; negative-index ban holds
grep -rnE '\[len\([a-z_]+\) - 1\]' commands/ main.py | wc -l # 96 (2026-11-21)
grep -rnE '\[-1\]|\[-2\]' commands/*.py main.py | wc -l      # 119 (fine since 2026-11-11)

# Nothing compiled (the len-1 idiom's reason gone, 2026-11-11)
ls setup.py                                                  # No such file

# queue_* wrappers
grep -n 'def queue_' commands/utils.py                       # defs at 66,72,78,84,90,96: queue_any/message/file/edit/command/long_message

# Skill inventory matches the §7.3 ownership map (17 dirs on main as of 2026-10-20)
ls .claude/skills/ | wc -l                                    # 17
```

Maintenance rules for this file: when a §3 drift instance is fixed, delete its
row and re-run the audit; when a command is added, re-run the §3.1 diff and
update the counts (42/42) and dict-entry table; when an 18th skill appears, add
its ownership row in §7.3. Refresh the date stamps whenever you touch this file.

2026-10-21: help.py's /query_ability entry describes the grouped output (155 lines; 157 with the /fonts entry); help.py and main.py line numbers re-pointed (review: admin-gate examples, guild_id/channel_id, pickle import).

2026-10-21 (review): github_api.py citations re-pointed (:17; the module gained two imports above it).

2026-10-21 (titles): card_models.py citation re-pointed (`CardInfo.parser_version` added).

2026-10-21 (S7): `/bake_cards` added to stats_commands (help.py 162 lines, 53 keys / 52 commands; `tests/test_card_runner.py` asserts the help entry and describe strings state the same defaults and the admin marker); section 4 names the 100-character cap; help.py and main.py line numbers re-pointed.

2026-10-21 (details): help.py's /pull, /push and /update entries and main.py's three describe strings (:177, :187, :197) name psd_details.json / the PSD details beside the pickles (same line count; the pull describe is 97 characters, under the 100 cap); no new command (52). repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-23 (docs drift): help.py's dict lines re-pointed and the sixth dict `card_sync_commands` (the cutover's overrides) named; §5.4 says `wraparound=False` was the build until 2026-10-23 (both bounds checks and wraparound on since 9919a14).

2026-10-23 (unbatch): help.py is 207 lines; query_card.py citations re-pointed (`init_query`, the pickle import, `populate_files`' docstring); its main.py citations not re-pointed (several are stale).

2026-10-25 (retire): /update_metadata, /mass_replace, /alias, /bake_cards and /update_tts_save retired (branch archive/discord-edits): 47 commands, help.py 182 lines; cards are edited on the website.

2026-10-25 (step 10, work/pickles): help.py has no override dict (no `CARD_SYNC`); 10 compiled modules; /push removed.

2026-11-05 (ring badges): §7.3's ttscardmaker-companion row owns font rollouts (card_sweep, the batch pushes: its §1.10).

2026-11-09 (forum votes): `/forum_votes` in general_commands and main.py (admin marker in both); 47 commands; §2.1's dict
lines re-pointed (help.py 99 lines).

2026-11-10 (status cards): §7.3's ttscardmaker-companion row owns the status effect cards' standard (its §1.12).

2026-11-11 (docs check): the intro says there is a short README (since 2026-10-20).

2026-11-11 (nocython): 5.4 says nothing is compiled (x[-1] fine in new code, no sweep); help.py no longer called
cythonized; the new-module reminder names the bot's import closure; the setup.py census lines.

2026-11-12 (asks-1112, owner G4): /volume, /set_ratio, /set_repo, /view_old_metadata and /frankenstein deleted (help.py and main.py together): 42 commands; §4's examples that quoted them re-pointed.

2026-11-21 (wrap-1121): help.py (101 lines; /query_rulebook and the series line added 2026-11-21) and main.py line
numbers re-pointed (§2, §3.1, §4, §5); §2.3's rendering is one `key: value` line per entry; §5.1-§5.4 censuses
re-run (__all__ exceptions, 987/66 imports, the pickle import example gone); the ownership map's research-methodology
and ttscardmaker-companion rows; provenance expectations re-read. Checked at AC ea0db694, TC 0cb95c33.

2026-11-23 (wrap-1122): query_card.py lines re-pointed (§5 the Initialization banner, `get_card_url`'s docstring, the
singletons census). Checked at AC fdc718af, TC 2838c3e8.
