# autocroissant-diagnostics-and-tooling: provenance

Part of `autocroissant-diagnostics-and-tooling`; index and scope: `../SKILL.md`.

## Provenance and maintenance

All facts and golden outputs verified 2026-07-11 by running the scripts on this Mac (Python
3.10.20, clone at `~/Desktop/TTSCardMaker`). Counts (813/218/223/1/0), the newest-card line, and
the two-snapshot diff figures drift with every PICKLE commit — re-run before quoting.
Updated 2026-10-19 by code reading only (the scripts were not re-run): the types count, the
local-path fix and the new red-flag row; 2026-10-20: the scripts' icon-vocabulary change. On 2026-10-19 the Mac's
`python3` (Homebrew 3.14.8) has no psd-tools, so the scripts need a venv first
(autocroissant-build-and-env §1). On 2026-10-20 parse_one.py and gap_trace.py gained the icon
vocabulary and parse_one.py's note on the removeprefix bug was rewritten; diff_stats.py's docstring
(line 21) still names "the removeprefix local-path bug" as the meaning of mass path changes, which
reads as history. After that day's psd_analyzer split, parse_one.py, gap_trace.py and inspect_card_data.py were
re-run on Mini Doomer and the live pickles (imports through the `commands.psd_analyzer` facade): same output.

Re-verification one-liners (from repo root):

```bash
S=.claude/skills/autocroissant-diagnostics-and-tooling/scripts
ls .claude/skills/autocroissant-diagnostics-and-tooling/scripts/
# expect: diff_stats.py dump_psd_layers.py gap_trace.py inspect_card_data.py parse_one.py (plus optimization/, 2026-10-20)

P=~/.venvs/ac-py314-fork/bin/python                 # psd-tools + pandas; plain python3 runs inspect_card_data and diff_stats
# golden: DB summary (2026-10-23 at a7c310e: 818 cards, 354/446 old_stats, 2 archived, 0 problems, 0 orphans, 0 suspicious)
python3 $S/inspect_card_data.py

# golden: Mini Doomer (minion, stars 2, ['wind','defensive_minion','light'], 5/2/5/5, problems NONE)
$P $S/parse_one.py ~/Desktop/TTSCardMaker/Auxiliary/Minions/Mini_Doomer.psd

# golden: The Freezer ability text matches stats.pkl character-for-character
$P $S/parse_one.py ~/Desktop/TTSCardMaker/"Field/1 Stars/The_Freezer.psd"

# golden: Twin Emperors trace (5 layers, "Vek'nilash: Immune to 3 star and below debuffs.", 0 vs 0 match, no DRIFT line)
$P $S/gap_trace.py "$HOME/Desktop/TTSCardMaker/Creatures/World Of Warcraft/4 Stars/Twin_Emperors.psd"
# token case: The Lich King (no GAP, 0 icons, 0 vs 0 match, "Minions inherit [undead].")
$P $S/gap_trace.py "$HOME/Desktop/TTSCardMaker/Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd"

# golden: clean-tree gate is 0/0/0 with exit 0
H=~/Documents/Tools/wt/scratch/head; mkdir -p $H; git show HEAD:stats.pkl > $H/stats.pkl && python3 $S/diff_stats.py $H/stats.pkl stats.pkl; echo $?

# exit codes: no-args is 2; two differing snapshots is 1
python3 $S/diff_stats.py >/dev/null 2>&1; echo $?

# dump header (1200 x 2400, mid-y 1200)
$P $S/dump_psd_layers.py "$HOME/Desktop/TTSCardMaker/Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd" | head -2
```

Cited code locations (line numbers drift; re-find with these):

```bash
grep -n "TYPE_REGION_RATIO = " commands/psd_parser.py               # 0.5 (psd_parser.py since the 2026-10-20 split)
grep -n "_extract_from_layers" commands/psd_parser.py               # gap_trace's mirrored method (404)
grep -n "EFFECT_LAYER_TAG\|stars_from_psd" .claude/skills/autocroissant-diagnostics-and-tooling/scripts/gap_trace.py   # the mirror's skip and folders (RULEBOOK_DIR removed 2026-11-04)
grep -n "def _process_layer" commands/psd_parser.py                 # gap_trace calls it with titles, header, psd (2026-11-12)
grep -n "Preserve author and series" commands/psd_parser.py         # parse_one --with-db semantics
git grep -n "relpath(full_path" archive/local-update-stats -- archive/local_update_stats.py   # the 2026-10-19 local-path fix; local mode archived 2026-10-20
grep -n "clone_vocabulary" .claude/skills/autocroissant-diagnostics-and-tooling/scripts/*.py   # parse_one.py and gap_trace.py load the icon vocabulary (2026-11-09)
grep -n "LOCAL_DIR_LOC" global_config.py                           # "~/Desktop/TTSCardMaker" (line 5)
grep -n "def to_dict" commands/card_models.py                      # field-omission behavior in output
```

If `_extract_from_layers` or `_process_abilities` changes shape, update gap_trace.py (its docstring says so; its DRIFT line shows it). If
TTSCardMaker grows a new top-level folder, update inspect_card_data.py's known-top-folders tuple.
If a script is added, this document must gain a routing row, a section, and a provenance line.

2026-10-20 (later): the optimization-pass scripts and their JSON moved from `~/Documents/ac-optimization/` into
`scripts/optimization/` (byte-identical, described above); the reports went to `docs/Finished/optimization-pass-2026-10-20/`.

2026-10-22 (data build): RepositoryTraverser's body moved to commands/card_data.py (`CardBuild`); the `*_from_local` helpers the scripts call are there, unchanged.

2026-10-23 (work/shadow-prep): `diff_stats.py` and `inspect_card_data.py` read the data build's `db/` JSON and data
commits (`card_db.read_cards`, `--git`), need no `config.py`, and diff_stats matches versions the seed pass dated
(also a legacy version given a blob and re-dated, by its data);
Workflow 4 (the shadow's daily check) and its numbers were measured on a Mac rebuild from seed 077337a9;
`tests/test_diagnostics.py` runs both scripts on pickles, a db/ folder, a stats.json and a data commit.

2026-10-23 (docs drift): which interpreter each script needs (`$P` = the fork venv for the three PSD readers); only
parse_one and gap_trace chdir (inspect_card_data and diff_stats import card_db, no chdir, no psd_analyzer); diff_stats's
load error quoted as it reads now; the Lich King examples re-measured (token `[undead]`, the Undead icon hidden since
TTSCardMaker 1c24dd48) and the gap walk-through moved to Nebulous Precipice; gap_trace.py's mirror gained the
effect-layer skip, `RULEBOOK_DIR` and `stars_from_psd()` (outputs unchanged on Nebulous Precipice, The Lich King,
Gasoline, Miracle Matter, Dark Daroach and PoD02Black Bloon), its docstring names `_process_abilities`; a dated
2026-10-23 baseline (818 / 354 / 446 / 2 archived / 0 problems / Clot White); the one-time recovery growth in the red-flag
row and Workflow 1; the gate snapshots go to `~/Documents/Tools/wt/scratch/head/` like the script's docstring.

2026-10-25 (step 10, work/pickles): the pickles left the repo: inspect_card_data.py reads `card_data/` by default, parse_one.py's `--with-db` loads it, diff_stats.py's examples are data commits (the last PICKLE by git show); Workflow 1 is the data commit's review, Workflow 4 is history; commits_ns, e2e_update_ns, etag_handoff_ns and race_ns deleted with the legacy /update_stats.

2026-10-25 (clean, work/clean): diff_stats.py and inspect_card_data.py read db/ JSON only (the pickle sides and card_db's unpickler removed); the line-ref rewriters deleted; tests/test_diagnostics.py runs both scripts on db/ JSON.

2026-11-05 (ring badges): the fork venv's pin is `cards-20261104` (1258fcbd).

2026-11-09 (cardsdata r1-3): parse_one.py, gap_trace.py and parse_all_ns.py build the vocabulary with `card_check.clone_vocabulary` (they crashed on the `_icons_from_local` that 3bf99d74 deleted on 11-06) and need no config.py; gap_trace prints the Ability span step.

2026-11-10 (fork release): the fork venv's pin is `cards-20261110` (170a3fce).

2026-11-10 (housekeeping, owner): inspect_pickle.py renamed inspect_card_data.py (it reads the card data, db/ JSON).

2026-11-11 (docs check): the data-branch fetches have no --depth (full-history clone since 2026-11-10); diff_stats reads no pickles; the stale-`.so` bullet names card_check, card_models and psd_parser.

2026-11-11 (fork release): the fork venv's pin is `cards-20261111` (da069245).

2026-11-11 (fork release): the fork venv's pin is `cards-20261112` (aa6e38ee).

2026-11-12 (fork release): the fork venv's pin is `cards-20261112b` (e2fee3b1).

2026-11-12 (fork release): the fork venv's pin is `cards-20261112c` (75264966).

2026-11-12 (fork release): the fork venv's pin is `cards-20261112d` (7a9d1beb).

2026-11-13 (fork release): the fork venv's pin is `cards-20261113` (94b1ea42).

2026-11-13 (fork release): the fork venv's pin is `cards-20261113b` (476072de).

2026-11-14 (fork release): the fork venv's pin is `cards-20261114` (6d384060).

2026-11-21 (fork release): the fork venv's pin is `cards-20261121` (82be96d2).

2026-11-21 (fork release): the fork venv's pin is `cards-20261121b` (619b5f4b).

2026-11-22 (fork release): the fork venv's pin is `cards-20261122` (e5915747).

2026-11-23 (fork release): the fork venv's pin is `cards-20261123` (baa9a901).

2026-12-02 (fork release): the fork venv's pin is `cards-20261202` (c5e1ebfe).

2026-11-11 (nocython): the stale-.so note for old checkouts only (no setup.py clean).

2026-11-12 (asks-1112, owner: keep gap_trace and fix it): gap_trace.py passes the parser's titles, header and psd to `_process_layer`, joins `[3]` with `_rows`/`_labels`/`_join_parts` and counts `[5]` on `_inject_type_names`' lines, calls `_process_abilities` with the raw icons, and prints a DRIFT line when `[6]` differs from `parser.parse()`; the walk-through moved to Twin Emperors (no card injects from an icon layer now). Checked on Twin Emperors, Bulborb Larva, Tomato, Nebulous Precipice, The Lich King, Tainted Lazarus, Irithyll, Dark Bramble, Michael's Blessing, Warcraftian Hunter and Pile Of Swords: no DRIFT.

2026-11-21 (wrap-1121): the measurement table names AC `scripts/` by-hand tools (repo_growth.py, the card timelines'
scripts). Checked at AC ea0db694, TC 0cb95c33.
