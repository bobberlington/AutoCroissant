# autocroissant-validation-and-qa: parser-acceptance

Part of `autocroissant-validation-and-qa`; index and scope: `../SKILL.md`.

## 4. Parser-change acceptance procedure (decision-gated)

Use this for ANY change to parsing/classification/validation (`commands/psd_parser.py`, or any card module:
`psd_analyzer.py`, `card_models.py`, `card_edits.py`, `card_data.py`, `card_history.py`)
behavior, and for anything else that could alter what a build writes. Per-iteration
debugging uses goldens and `gap_trace.py` (cheap); method A (4.1) and the full build are the **expensive
promotion gates you run ONCE at the end**, not per-iteration tools.

**Step 0 — SANDBOX. Never experiment against the live data.**
Scratch copies only, under `~/Documents/Tools/wt/scratch/` (reboots wipe /tmp):

```bash
W=~/Documents/Tools/wt/scratch/accept; mkdir -p $W/code $W/data
git -C /Users/michaelsrouji/Desktop/AutoCroissant archive HEAD | tar -x -C $W/code      # or your working tree, copied
git -C ~/Desktop/TTSCardMaker fetch -q --depth 1 origin +data:refs/remotes/origin/data
git -C ~/Desktop/TTSCardMaker archive origin/data db | tar -x -C $W/data                 # db/ before, a plain folder
```

- The TTSCardMaker clone (`~/Desktop/TTSCardMaker`) is SHARED read-only: the build reads its objects as `--blobs`.
- A plain folder has no `origin`, so gate G6 is off there and nothing can reach the data branch.
- Footgun: `parse_one.py` / `gap_trace.py` derive the repo root from their own file location and `chdir` there. Run
  the SANDBOX's copies (`$W/code/.claude/skills/.../scripts/...`) to exercise the changed code.

Gate: sandbox exists; ALL experimentation happens there. The live repo gets the change at step 5, through
autocroissant-change-control.

**Step 1 — Golden parses, BEFORE and AFTER.**

```bash
cd $W/code
S=.claude/skills/autocroissant-diagnostics-and-tooling/scripts
mkdir -p golden_before golden_after
# BEFORE applying your change (or run from a pristine second copy):
python3 $S/parse_one.py ~/Desktop/TTSCardMaker/Auxiliary/Minions/Mini_Doomer.psd > golden_before/mini_doomer.txt
python3 $S/parse_one.py ~/Desktop/TTSCardMaker/"Field/1 Stars/The_Freezer.psd" > golden_before/freezer.txt
python3 $S/parse_one.py ~/Desktop/TTSCardMaker/"Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd" > golden_before/lich_king.txt
python3 $S/gap_trace.py ~/Desktop/TTSCardMaker/"Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd" > golden_before/lich_king_trace.txt
# ... apply your change, then repeat into golden_after/ ...
diff -r golden_before golden_after
```

Gate: the diff is empty, OR every differing line is exactly the intended change (e.g. your
fix targets a golden — then the AFTER output must match the intended expected values, and
this skill's inventory table gets updated at promotion time). Any other byte of drift =
stop, you changed more than you think.

**Step 2 — Full build IN THE SANDBOX (the expensive gate).** The Card sync fallback's command (DATA_BUILD_ACTION.md
§13), run from the sandbox's code on a full blobless clone, the Mac's clone as the blob store (no API):

```bash
git clone -q --bare --filter=blob:none https://github.com/MichaelJSr/TTSCardMaker $W/tc.git
cp -r $W/data/db $W/before
cd $W/code && ~/.venvs/ac-py314-fork/bin/python -m commands.card_data --repo MichaelJSr/TTSCardMaker --checkout $W/tc.git \
    --blobs ~/Desktop/TTSCardMaker --db $W/data/db --full --summary $W/summary.md
```

- `--full` re-parses every card (it also lifts gates G4 and G5: read their notes in the summary anyway). Exit 0 =
  written, 2 = a gate refused (the summary says which), 1 = an error.
- `--cards "A, B"` re-parses only those cards; without either, only changed blobs (nothing, on a fresh copy).

Gate: the build exits 0 and wrote `$W/data/db`. Proceed to steps 3–4.

**Step 3 — diff_stats: the build vs the data before.**

```bash
python3 $S/diff_stats.py $W/before $W/data/db             # exit 0 = identical, 1 = changes, 2 = load error
python3 $S/diff_stats.py $W/before $W/data/db --verbose   # per-field old -> new for every modified card
```

Gate: **every added/removed/modified row is explained by the intended change** (the `--verbose` field diffs and the
aggregated field-change counts make mass effects obvious). Expected explainable classes: cards your change
intentionally re-parses differently; cards genuinely edited upstream since the data was built (separate them with
method A in section 4.1). Red flags = reject: unexplained `removed` rows, mass `path` changes, mass `type → unknown`,
timestamp-only churn you can't account for, and `-- history --` growth (a version is archived only when a card's data
changes, so a forced re-parse of unchanged PSDs adds none; unexplained ballooning is the eb9aa84 duplicate-archiving
family).

**Step 4 — Problem counts must not increase (both surfaces).**

```bash
cd $W/code
python3 $S/inspect_card_data.py --db $W/data/db --problems      # Channel A: baseline 0 (2026-10-23; 1 on 2026-07-11)
# Channel A+B: run the full-validation one-liner from section 2 — baseline exactly 1 (Computer Virus)
```

Gate: stored count ≤ 0 and full-validation count ≤ 1 (2026-10-23 baselines), and any
DECREASE is attributed to your change on purpose. An increase = regression, full stop —
either your change broke extraction on some card, or it surfaced a real pre-existing
problem; in the second case the finding is valuable but the change still doesn't promote
until the new problem is understood and either fixed or explicitly accepted (with the
baseline in this skill updated in the same breath).

### 4.1 The two regression methods used on 2026-10-19

Both ran for the icon-font change and the local-path fix. Method A was scripted on 2026-10-20 and kept:
`.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/parse_all_ns.py <out.json> <sandbox root>` (every card PSD,
every field plus the validator's list, `timestamp`/`author` dropped) and `compare.py a.json b.json`
(field-by-field; expect `813 cards, 0 differences`). Build each sandbox with `git archive` (HEAD, or the
working tree copied) in /tmp; never check out HEAD in the live repo. Method B's scripts were not kept.

**Method A — old parser vs new parser on every PSD (no card data, no API).**
1. Put HEAD's code next to the working one: a `git archive` of HEAD in a scratch dir (since the
   2026-10-20 split the parser spans psd_parser.py, card_models.py and the facade, so copy the whole
   tree, not one file).
2. In one script, build a `PSDParser` from each module with the same `all_types` (and, for the new
   one, the same `IconVocabulary`), then parse every `.psd` under `~/Desktop/TTSCardMaker` outside
   `MDW/` and `Markers/` with both. Each parser needs a `StatsDatabase`-like object because
   `parse` reads the existing card's author; give both the same loaded copy.
3. Compare `to_dict()` of the two results field by field, including `problems` and the exact
   `ability` bytes.
4. Gate: 0 differences, or every difference is the intended change.

Result on 2026-10-19: all 813 card PSDs parsed identically by the git-HEAD parser and the new one.
Layers that don't use the stoogedings font go through the old code path byte-for-byte. A
Photoshop-built test card exercising every token case also parsed as designed. Why this method
matters: it separates "my code changed output" from "the PSDs changed upstream", which a sweep
diff cannot do.

**Method B (history: the pickles and local mode are gone) — sandboxed forced LOCAL sweep vs the stored remote data.**
1. Sandbox per Step 0 (copy of the repo and pickles in /tmp), checked out at 795fd23: the archived
   traversal calls `RepositoryTraverser._should_update_card`, which bacab06 removed, and `db.dirty_files`
   (renamed `seen_cards` 2026-10-20), so on current main it raises AttributeError.
2. In the sandbox (local mode was archived on 2026-10-20; on 2026-10-19 this step was
   `update_stats(interaction=None, use_local_repo=True, force_update=True)`):
   the archived traversal is not in main, so first copy it out of its branch (the sandbox is a `cp -r`,
   so its `.git` knows the branch):
   `mkdir -p archive && git show archive/local-update-stats:archive/local_update_stats.py > archive/local_update_stats.py`
   then `python3 -c "import sys; sys.path.insert(0,'.'); from archive.local_update_stats import update_stats_local; update_stats_local(force_update=True)"`
3. Diff the sandbox `stats.pkl` against the pre-sweep copy, field by field, ignoring `timestamp`
   (local mtimes replace commit dates on every card in a local-timestamp run).
4. Gate: 0 cards typed `unknown`, summary line "0 cards changed location", `type`/`types`/`path`/
   `stats` identical to the stored data; every ability or star difference explained by method A
   (if the old parser also produces it, it is an upstream PSD edit, not a regression).

Result on 2026-10-19: 813 cards, 0 UNKNOWN-typed, 0 path changes; types, paths and stats identical
to the stored remote-sweep data; 59 ability and 2 star differences, all reproduced by the HEAD
parser, so they are PSD edits newer than the bot's last sweep. This is the measurement that retired
"local mode corrupts every path" (autocroissant-failure-archaeology Entry 1).

**The `PARSER_VERSION` rule (2026-10-21).** The build re-parses only PSDs whose blob changed, so a parser change
never reaches the stored cards by itself. When it must (a new field, a changed reading of the same bytes), bump
`PARSER_VERSION` in `commands/psd_parser.py` (every parse stamps `CardInfo.parser_version`): the next Card sync sees
every stored card stamped older and re-parses them all once (~813 PSDs over budgeted runs; gate G4 wants the approval,
`/update_stats force_update` or a `full` dispatch; no history: the blobs are unchanged), then goes quiet again. Version 2 (the printed title) is the first bump; 3 (a PSD's pictures, d6d2f5e) and 4 (the census
fixes, 1b17aba) followed on 2026-10-25, and 4's full re-parse changed only Pike Beam's stars (3 -> 2) and Leeroy Jenkins'
title (data 122f9065, 7c52c2b5). The gate for such a change is this section's method A with
the intended differences written down beforehand; on 2026-10-21 that was exactly 157 `display_name` additions and 2
`STATS TOO HIGH` (Sonic spd 20, Royal Eradicator Main Cannon atk 12, both allowed by `allow_high_stats` in the edits
file, so the live validation stays at the section 2 baselines). A change that reads a handful of cards differently needs
no bump: `/update_stats cards:A, B` (admins) dispatches a Card sync run re-parsing those cards (`card_data._todo` reads a
card again when it is named in `--cards`), or by hand: `gh workflow run card-sync.yml -R MichaelJSr/TTSCardMaker -f
cards="A, B" -f dry_run=false`. 2026-10-23: the title named after its own text changed
only Papyrus and Sans (`/update_stats cards:Papyrus, Sans` and the card-sync dispatch; the order with the bake is
BUGS_AND_IMPROVEMENTS V6).

**Step 5 — Promote via change-control.**

Only after gates 1–4 pass: apply the code change to the live repo through
autocroissant-change-control. The live data follows through Card sync (a `PARSER_VERSION` bump, or a `cards`/`full`
dispatch); review that data commit (section 5). Never publish the sandbox's db/. Then remove `$W`.
