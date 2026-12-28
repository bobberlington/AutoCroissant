# autocroissant-diagnostics-and-tooling: tools-overview

Part of `autocroissant-diagnostics-and-tooling`; index and scope: `../SKILL.md`.

Measure, don't eyeball. This repo has no CI and only an offline pytest suite (`tests/`); the card data is the Card sync
Action's `db/` JSON on TTSCardMaker's `data` branch (the bot's copy in `card_data/`; this repo's pickles until
2026-10-25, in git history), and the costliest historical failures were corrupted pickle commits and silent parse
regressions. The five scripts in `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/` turn "it looks fine"
into numbers you can compare, diff, and re-run. All five are read-only: they never write card data, never touch the
network, never run the bot.

All commands below assume cwd = repo root `/Users/michaelsrouji/Desktop/AutoCroissant`.
Two of the five (`parse_one.py`, `gap_trace.py`) also work from anywhere —
they derive the repo root from their own location and `chdir` there at import. `inspect_card_data.py`
reads the repo root's `card_data/` from anywhere without a chdir (2026-10-25). `diff_stats.py`
does NOT chdir: relative arguments resolve against your SHELL's cwd (pass data commits with `--git`, or absolute
paths). `dump_psd_layers.py` has no repo-root logic
at all and runs from anywhere — it needs only psd-tools and an absolute/`~` PSD path.

**Which Python (2026-10-23).** `diff_stats.py` and `inspect_card_data.py` run on the Mac's plain `python3` (Homebrew
3.14.10 since 2026-11-11). `parse_one.py`, `gap_trace.py` and `dump_psd_layers.py` need psd-tools and pandas, which that `python3` lacks
("No module named pandas" / "psd_tools"): use the production-equivalent venv `~/.venvs/ac-py314-fork` (the psd-tools fork at
the pin, `cards-20261202` = c5e1ebfe since 2026-12-02; the jetson has none since 2026-11-11). Below, `$P` means `~/.venvs/ac-py314-fork/bin/python` for those three.

**The card data in any form (2026-10-23).** `diff_stats.py` and `inspect_card_data.py` read it through
`commands.card_db.read_cards`: a `db/` folder (or a folder holding `db/`: `card_data/`, an Actions artifact), a
`stats.json` (the old_stats file beside it is the history), a data commit of `--git`'s repo (`origin/data` in a
TTSCardMaker clone). Neither needs `config.py`. Historical pickles (`stats.pkl`, until 2026-10-25) are no longer read:
their allow-list unpickler went with the rest of the pickle-era code on 2026-10-25 (owner).

**Noise lines**: since 2026-10-20 the `Git token found, API limited to 5000 requests/hour.` line is
printed only by main.py (`print_token_status`), so scripts print none; the `| grep -v "Git token"`
filters below are harmless leftovers. `dump_psd_layers.py` imports no
bot code and prints no noise. WARNING: do not pipe `diff_stats.py` through grep when you need
its exit code — the pipeline exit is grep's, not the script's (see the push gate below).

Golden outputs quoted below are dated snapshots (2026-07-11, some re-measured 2026-10-23) — the canonical current expected values
live in **autocroissant-validation-and-qa §3**; if a golden output stops matching, check there
before assuming a regression.

## Which tool answers which question

| Question | Tool | Invocation shape |
|---|---|---|
| Is the DB healthy right now? | `inspect_card_data.py` summary (the bot's `card_data/`) | no args |
| Which cards have recorded parse problems? | `inspect_card_data.py --problems` | one flag |
| What is stored for card X, and its history? | `inspect_card_data.py "Card Name"` | name (case-insensitive) |
| Why did THIS card parse wrong? | `dump_psd_layers.py` → `gap_trace.py` → `parse_one.py`, in that order | see the pipeline workflow |
| What does the parser physically see in this PSD? | `dump_psd_layers.py` (`--text` for raw text) | psd path |
| Why is a `[type]` injected in the wrong place / missing? | `gap_trace.py` | psd path |
| What would the card data build extract for one card? | `parse_one.py` (add `--with-db` to match a real run) | psd path |
| What did a Card sync run change? (the data gate) | `diff_stats.py origin/data~1 origin/data --git ~/Desktop/TTSCardMaker` | Workflow 1 |
| What changed between two runs / two snapshots? | `diff_stats.py` old vs new | two db/ folders, `stats.json` files or data commits |
| What does the data build hold for card X? | `inspect_card_data.py --db <db/ or data commit> [--git DIR] "Card Name"` | as above |
| Did old_stats balloon? | `diff_stats.py --history` between two data commits (`versions added`) | — |

What these tools do NOT answer: whether a measured value is *acceptable*
(autocroissant-validation-and-qa), what a card-domain value *means*
(impossibility-cards-reference), or how to *fix* what you found
(autocroissant-psd-extraction-campaign via autocroissant-change-control).

## Shared mechanics (read once)

- Scripts live in `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/`. Repo-root
  handling differs per script (re-verified 2026-10-23): `parse_one.py` and `gap_trace.py` compute
  `REPO_ROOT = Path(__file__).resolve().parents[4]`, insert it on `sys.path`, and `os.chdir(REPO_ROOT)`
  at import (`card_data/` is repo-relative). `inspect_card_data.py` and `diff_stats.py`
  only put REPO_ROOT on `sys.path` and import `commands.card_db` (and card_models / card_history); neither chdirs.
  inspect_card_data reads the repo root's `card_data/` by default; diff_stats's relative arguments resolve against the
  shell's cwd.
  `dump_psd_layers.py` imports only `sys` + psd-tools: no repo-root logic, no `config.py` needed.
- No script needs `config.py`: `parse_one.py` and `gap_trace.py` import `commands.card_check`, `card_models` and
  `psd_parser` (no config in that chain) since 2026-11-09, `diff_stats.py` and `inspect_card_data.py` only
  `commands.card_db` and `card_models` since 2026-10-23. parse_one and gap_trace need psd-tools (the fork venv).
- `parse_one.py` and `gap_trace.py` additionally need the TTSCardMaker clone at
  `~/Desktop/TTSCardMaker` (`LOCAL_DIR_LOC`, global_config.py:5) — both for the PSD itself and
  to populate the known-types list from the clone's `Types/` folder.
- Because `parse_one.py` and `gap_trace.py` `chdir` to the repo root at import, a **relative**
  PSD argument resolves against the repo root, not your shell's cwd and not the clone. Always
  pass absolute or `~/` PSD paths — to every script. Verified 2026-07-11:
  `parse_one.py Auxiliary/Minions/Mini_Doomer.psd` →
  `ERROR: file not found: /Users/michaelsrouji/Desktop/AutoCroissant/Auxiliary/...`.
- Stale-`.so` trap (old checkouts only: nothing is compiled since 2026-11-11): `parse_one.py` and `gap_trace.py` import
  `commands.card_check`, `card_models` and `psd_parser`; a leftover Cython `.so` beside one of them would shadow the
  `.py`, so your parser edits silently won't be what these tools exercise. `find . -name "*.so" -not -path "./.git/*"`
  must be empty (autocroissant-build-and-env §5).

---

## Adding a new diagnostic script

Conventions (match the existing five — read one before writing):

1. `#!/usr/bin/env python3` and a module docstring that states usage, what it prints, and the
   read-only guarantee. Scripts print `__doc__` on missing args.
2. If it imports bot code that reads repo-relative paths (the pattern parse_one/gap_trace follow; a script that only
   reads the card data should import `commands.card_db.read_cards` with no chdir, like inspect_card_data and diff_stats):
   ```python
   REPO_ROOT = Path(__file__).resolve().parents[4]   # scripts/ is 4 levels below repo root
   sys.path.insert(0, str(REPO_ROOT))
   os.chdir(REPO_ROOT)  # card_data/ and the clone paths in global_config are repo-relative
   ```
   (no token line: `print_token_status` runs only in main.py since 2026-10-20).
3. READ-ONLY, always: never call `update_stats()`, anything network-mutating, and never
   write card data. If a script needs scratch output, write to `~/Documents/Tools/wt/scratch/` (reboots wipe /tmp) or a
   scratchpad, never the repo.
4. Prefer re-driving REAL parser methods over copying their logic; where orchestration must be
   mirrored, add a MAINTENANCE NOTE naming the mirrored function (see gap_trace.py's docstring).
5. `def main() -> int` + `sys.exit(main())`; document exit codes if callers branch on them.
6. THEN update this SKILL.md: add a routing-table row, a per-tool section (purpose, invocation,
   annotated output, failure modes, questions answered), and a provenance re-run line. A script
   without a section here does not exist as far as the skill library is concerned.

## Measurement tools beyond the five (2026-10-20)

Not part of the five, and not read-only in the same sense (most need a sandbox copy), but kept:

| Tool | Where | What it measures |
|---|---|---|
| Offline test suite | `tests/` (`~/.venvs/ac-py314-fork/bin/python -m pytest -q -n auto tests`) | Behaviour contracts, parser goldens; owner: autocroissant-validation-and-qa row 1c |
| Whole-corpus parser gate | `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/parse_all_ns.py <out.json> <sandbox root>` + `compare.py a.json b.json` (table below; venv interpreter) | Every field of all 813 card PSDs, old vs new code (validation-and-qa §4.1 method A) |
| Profiling and benches | `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/import_ns.py` (sandbox root as first argument) | Import time and RSS; results in `docs/Finished/optimization-pass-2026-10-20/profile.md` and `network-speed-results.md` on that branch |
| Skill line-ref check | `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/grepcheck.py` runs every quoted grep; `provcheck.py` checks the line numbers after them | Stale `file:line` references after code moves |
| Repo growth (2026-11-11, owner) | `python scripts/repo_growth.py CLONE [WEEKS]` or `CLONE BASE..HEAD` | What main's history adds a week by writer and file type, or what a range adds before a sweep's push; read-only, never a fetch |
| Card timelines tools (2026-11-13..19; on branch `archive/card-timelines` since 2026-12-25) | `scripts/history_branch.py`, `apply_rulings.py`, `oldgit_*.py`, `era_readers.py`, `timeline_text.py` (+ its Swift OCR reader) | Build and publish the `history` branch, apply the owner's answers, read the first repo; by hand on the Mac (docs/Future/CARD_TIMELINE.md) |

### Optimization-pass scripts

`.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/` (moved byte-identical from `~/Documents/ac-optimization/`
on 2026-10-20); the invocations below are relative to that folder. ROOT is a sandbox copy of the repo (`git archive HEAD` plus
config.py and a `card_data/` copy, under /tmp). parse_all_ns.py and import_ns.py import the bot (psd_tools, discord): run them
with `~/.venvs/ac-py314-fork/bin/python`, not the system `python3`; compare.py and the line-ref tools are stdlib.

| Script | Invocation | What it does |
|---|---|---|
| parse_all_ns.py | `parse_all_ns.py <out.json> [ROOT]` (ROOT defaults to `/tmp/psdreg/ac`) | Parses every card PSD of the `~/Desktop/TTSCardMaker` clone with ROOT's parser (16 processes); dumps every field plus the validator's list, `timestamp`/`author` dropped |
| compare.py | `compare.py a.json b.json` | Field-by-field differences between two parse_all_ns dumps; expect `813 cards, 0 differences` |
| import_ns.py | `import_ns.py ROOT [N]` | `import main` wall time, RSS and heavy modules loaded, best of N fresh processes (default 5) |
| grepcheck.py | no arguments | Runs every read-only grep quoted in the skills; lists the ones that now print nothing |
| provcheck.py | no arguments | For `grep -n ...` commands followed by expected line numbers, flags numbers the grep does not hit |

provcheck.py `chdir`s to `/Users/michaelsrouji/Desktop/AutoCroissant`. The line-ref rewriters (refs5/refs6, apply, apply6
and their JSON) were deleted on 2026-10-25: they read a folder that no longer exists.
