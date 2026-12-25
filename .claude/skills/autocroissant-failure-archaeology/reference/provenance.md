# autocroissant-failure-archaeology: provenance

Part of `autocroissant-failure-archaeology`; index and scope: `../SKILL.md`.

## Provenance and maintenance

Written 2026-07-11 against HEAD = 284d13c ("PICKLE", 2026-06-20). Extended 2026-10-19 against HEAD = a7a4bb3 ("skills and memories", which also committed the requirements split) plus the 2026-10-19 working-tree batch (Entry 10, since committed in 53db8ee). Re-verification one-liners for every volatile fact (cwd = repo root):

| Fact | Re-verify with |
|---|---|
| New history since this file | `git log --oneline -5` (anything above 167f30a, or the commits of the 2026-10-20 optimization pass, → review entries) |
| Entry 1 fixed | `git grep -n "relpath(full_path" archive/local-update-stats -- archive/local_update_stats.py` (:115 on the archive branch; was psd_analyzer.py:1226 before the archive) and `grep -rn removeprefix commands/` (expect empty); `git log -S removeprefix --oneline -- commands/psd_analyzer.py` shows the fix 53db8ee above f7c915c |
| Entry 1 origin diff | `git show f7c915c -- commands/psd_analyzer.py \| grep -B5 -A5 removeprefix`; old code: `git show 366c8d9:commands/psd_analyzer.py \| grep -n 'relative_path ='` |
| Local mode archived (Entry 10.12) | `grep -rn 'use_local' main.py commands/` (finds nothing since 2026-10-25); `git cat-file -e archive/local-update-stats:archive/local_update_stats.py && echo archived`; `grep -n '^REMINDER_VERSION' commands/analytics.py` (3) |
| Dead helpers deleted (Entry 10.13) | `git branch --list 'archive/*'` (two branches: archive/ai-generation, archive/local-update-stats); `grep -rn 'convert_value\|parse_named_args\|url_to_pilimage\|cv2_to_pil\|pil_to_cv2\|_exact_match_pattern' main.py commands/` (expect empty) |
| Exact token spellings (Entry 10.11) | `grep -n -A8 "def spellings" commands/psd_parser.py` |
| Entry 10 fixes present | `grep -n "self._release(source)\|startswith('.')\|force_update: bool = False" commands/card_data.py` (508, 208, 152 on 2026-10-25; repo_traverser.py deleted 2026-10-25); `grep -n '^RUN_AS_CREATOR\|^def next_run' commands/analytics.py`; `grep -n 'target_message: Optional\[Message\]' commands/management.py` (one hit, before the `try`) |
| B6 hazard (only relevant if local mode is revived from the archive) | unpickle stats.pkl with stub classes and compare each `card.timestamp` with `os.path.getmtime(~/Desktop/TTSCardMaker/<card.path>)`: 813/813 newer on 2026-10-19 |
| Data still healthy / counts | `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py` (813 cards, 218/223 old, newest 2026-06-18 — all drift with TTSCardMaker) |
| old_stats byte trace | `for c in 793abf1 e380cee cca0aaf eb9aa84 637698b 76baa15 e5f5393 532b34f d31b948 8753489 284d13c; do echo "$c $(git cat-file -s $c:old_stats.pkl)"; done` |
| Whitespace-saga diffs | `git show 1c26747 3bbaa2b 4bcee6b -- commands/psd_analyzer.py`; surviving cleanup line: `grep -Fn "ability_text = sub" commands/psd_parser.py` (:1160-1161 on 2026-10-25: line padding, then punctuation) |
| MISMATCH lifecycle | `git show fed8a83 \| grep -A8 MISMATCH`; `git show 081b1fd \| grep -B3 MISMATCH`; leftover-append: `grep -n 'Append remaining types' commands/psd_parser.py` (:1259 on 2026-10-25) |
| Archive guard | `git show e7befd5`; current: `grep -n '^def record_versions' commands/card_history.py` (483 on 2026-10-25: a version only when the card's data changed) |
| Save gate ("am forehead") | `git show 4e03190 \| grep 'num_new > 0'`; `git show fb47b5d \| grep 'num_updated > 0'` |
| Deleted artifacts list | `git log --diff-filter=D --name-only --format='DELETED-IN %h %ad %s' --date=short \| head -40` |
| Cython include/exclude + directives (until 2026-11-11) | `git show "$(git log --diff-filter=D -1 --format=%h -- setup.py)^:setup.py" \| sed -n '8,36p'`; nothing compiled since: `ls setup.py` (none) |
| Line numbers cited (drift-prone) | since the 2026-10-20 split: repo_traverser.py's `update_stats` (59 from 2026-10-22) went with the file on 2026-10-25; `grep -n '_gap_pattern = \|MISSPELT_CARD_TYPES = \|ABILITY_EXCLUSIONS: ' commands/psd_parser.py` → 420 / 26 / 1271 on 2026-10-25 (1827 / 686 / 50 / 1262 in psd_analyzer.py before the split) (`relpath(full_path` and `expanduser(LOCAL_DIR_LOC)` left with local mode; the 2026-07-11 values quoted in Entries 1-8 were relpath-line 1002 / 1173 / expanduser 1207 / 348 / 42 / 649) |
| Commit dates quoted | `git log --format='%h %ad %s' --date=format:'%Y-%m-%d %H:%M' --no-walk <hash>...` |
| Entries 10.29-10.30 present | 10.29's `save_pickle` and locks went with the pickles (8f433f4, 2026-10-25: `git show 8f433f4^:commands/card_models.py \| grep -n '^def save_pickle'`); `RESULTS_PER_MESSAGE` gone since 2026-10-23; `grep -n "tasks.loop" main.py` (806 at 1 s; 823, 847, 884 at seconds=0, paced by the wake-up wait) |

2026-10-20 (later): the optimization-pass reports moved from `~/Documents/ac-optimization/` to `docs/Finished/optimization-pass-2026-10-20/`
(`docs/Finished/optimization-pass-2026-10-20/`); its scripts to `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/`.

2026-10-21: Entries 10.29-10.30 added; main.py, card_models.py, query_card.py and help.py line numbers re-pointed. Review: archive-branch and "at the time" main.py numbers kept as they were; bench path spelled out.

2026-10-21 (audit fixes): entry 10.30's query_ability citation re-pointed (:577-623) and its one-result-without-a-PNG hole noted as fixed.

2026-10-21 (titles): psd_parser.py, repo_traverser.py and card_models.py citations re-pointed (PARSER_VERSION 2 reads the printed title; `EXCESSIVE_STAT_EXCLUSIONS` deleted).

2026-10-21 (review): psd_parser.py citations re-pointed (+7 after `_printed_title`) after the WX-78 title fix.

2026-10-21 (S6/S7 gate): main.py, repo_traverser.py and help.py line numbers re-pointed after the /bake_cards block, the bake_lock in update_stats and the /bake_cards help entry; nothing else in this skill changed.

2026-10-21 (details): repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-22 (data build): the traverser's code moved to the uncompiled commands/card_data.py; the Entry 10 fix citations and the re-verification greps re-pointed (history is kept as it was).

2026-10-23 (unbatch): entry 10.30's /query_ability listing reverted to one message per card; the 10.29-10.30 re-verification row re-pointed.

2026-10-25 (step 10, work/pickles): Entry 10.32 (the pickles, /push, `CARD_SYNC`, the legacy /update_stats and their writers retired); the entries before it stay as history.

2026-10-25 (grid): entry 10.30: /query_ability grids.
2026-10-25 (docs lane): current-code citations re-pointed at 6a87179 (psd_parser.py, card_data.py, setup.py, utils.py, analytics.py, query_card.py, main.py); code removed that day (repo_traverser.py, the pickle saves, the `__module__` pin, `RETIRED_OPTIONS`) marked so in Entries 10, 10.12, 10.27, 10.29 and the re-verify rows.

2026-11-05 (ring badges): Entry 10.35 (the ring rollout's lessons and design reversals), against AutoCroissant 3641756, TTSCardMaker 0ade8c3d to e43b7f3c and the scratch folders it names; the push times
from `ring-sweep-final/go/b1/`-`b3/`.

2026-11-11 (nocython): Entry 6 records the reversal of the cythonization with the jetson measurement (22.6-23.3 ms
compiled, 21.9-22.0 ms plain for 58 real queries; 70 replayed queries identical); index row 6 and the setup.py
re-verify row reads setup.py from before its deletion.

2026-11-12 (asks-1112): Entry 10.37 (five bot commands deleted by the owner's G4 answer).

2026-11-21 (wrap-1121): Entries 10.38 (forum votes' refused steps), 10.39 (the guards over Croissant's newer work), 10.40
(check-suite presses reverted), 10.41 (the save read older data names), 10.42 (D15's erased characters; the bake fix
still open), 10.43 (settled by the owner, the research rejects and their retries, r60-2's numbers). Checked at AC ea0db694, TC 0cb95c33.

2026-11-23 (wrap-1122): 10.42's bake fix landed (x31, 2026-11-22); 10.43's x31 and x37 landed; Entry 10.44 (what
2026-11-22 settled: the JSX PNG exports, `taskpolicy -b`, research5's ship skips, the 11-08 pushes, the refused fork
release, the retries not kept); the index row and date of record; query_ability's line. Checked at AC fdc718af, TC
2838c3e8 (10.42's owner answer dated 11-21 ~23:58, the session brief).

2026-12-02 (wrap-1201): Entry 10.46 (newer Photoshop crashed on lines per paragraph without strikes; fork
`cards-20261202`). Checked at AC 640445a6, TC 00bf65da, fork c5e1ebfe.
