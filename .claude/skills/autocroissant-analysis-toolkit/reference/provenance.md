# autocroissant-analysis-toolkit: provenance

Part of `autocroissant-analysis-toolkit`; index and scope: `../SKILL.md`.

## Provenance and maintenance

Everything above was verified on 2026-07-11 against working tree + git history (repo at 192
commits, branch `main`). On 2026-10-20 the rows below that cite code were re-pointed to that day's
line numbers (HEAD 9fb3093), and again after that day's optimization pass; the worked examples' OUTPUTS are still the
2026-07-11 measurements. Volatile facts and their one-line re-checks:

| Fact | Re-verify with |
|---|---|
| Scripts exist / arg handling (full paths needed) | `ls .claude/skills/autocroissant-diagnostics-and-tooling/scripts/` ; `grep -n 'expanduser().resolve()' .claude/skills/autocroissant-diagnostics-and-tooling/scripts/parse_one.py` |
| Nebulous Precipice golden trace ([1]-[6] numbers); The Lich King's token case | rerun the `gap_trace.py` command in Recipe 1 (with `~/.venvs/ac-py314-fork/bin/python`) |
| Gap regex `\s{3,}` :348; punctuation cleanup :947; leftover-append :1045 (2026-10-23) | `grep -n '_gap_pattern = \|\[:;,\|Append remaining types' commands/psd_parser.py` |
| removeprefix no-op line — FIXED 2026-10-19 | `grep -c 'relpath\|removeprefix' commands/psd_analyzer.py` (0; local mode archived 2026-10-20); story in autocroissant-failure-archaeology Entry 1 |
| stats.pkl = 813 entries, 0 `Users/` paths, newest 2026-06-18 | first two one-liners in Recipe 2, or `inspect_card_data.py` |
| Timestamp clustering (103 distinct; 769 shared; max cluster 64 @ 2026-02-08 04:11:26Z) | the Counter one-liner in Recipe 2 (drifts with every sweep — recompute, don't reuse) |
| Newest-card commit-time match | the `git -C ~/Desktop/TTSCardMaker log -1` + `stat -f '%Sm'` pair in Recipe 2 (mtime changes on every pull — only the COMMIT time is stable) |
| `-S` results (f7c915c; fed8a83/081b1fd) and commit dates | rerun the two `git log -S` commands in Recipe 3; `git log -1 --format='%h %ad %s' --date=short <hash>` |
| fb47b5d gate ineffective / 4e03190 real fix / 2ff52b2 cosmetic | `git show fb47b5d`, `git show 4e03190`, `git show 2ff52b2` (read increments, not names) |
| `num_changed` gates at HEAD | `grep -n 'can_prune(\|num_changed + num_moved' commands/card_data.py` (649, 1221, 1721) |
| Range reads and the branch-head request | `grep -n '^RANGE_REFUSALS\|def _raw_ref' commands/card_data.py`; `grep -n 'def _tree_commit\|def _fetch_psd' commands/card_data.py` (702, 716) |
| PSD counts 904 / 91 excluded / 813 processed | the three `find` commands in Recipe 4 (drift EXPECTED as cards are added — recompute, don't reuse) |
| get_commits only for re-parsed cards; rate-limit warning | `grep -n '_get_remote_timestamp\|get_commits' commands/card_data.py; grep -n 'requests/hour' commands/github_api.py` (card_data.py since 2026-10-22, github_api.py since the 2026-10-20 split) |
| Queue loops drain the whole deque on each wake (1 s fallback); reminders on a 1 s loop | `grep -n 'tasks.loop\|while command_queue\|while dispatch_queue\|while edit_queue\|_wake.wait()' main.py` (806 at 1 s; 823/847/884 at `seconds=0`, paced by the waits, on 2026-10-25) |
| Slash option `use_local_repo` (default True through 2026-10-19, which is why the remote-mode ops rule existed; False on 2026-10-20 because of local timestamps, docs/BUGS_AND_IMPROVEMENTS.md B6; removed the same day when local mode was archived) | `grep -rn 'use_local' main.py commands/` (finds nothing since 2026-10-25, when the reminder shims were removed); `git cat-file -e archive/local-update-stats:archive/local_update_stats.py && echo archived` |
| old_stats byte trace incl. 637698b=12,039 never reverted | `git log --format='%h %ad %s' --date=short main -- old_stats.pkl` + `git cat-file -s $(git rev-parse <hash>:old_stats.pkl)` |
| cca0aaf/eb9aa84 load + 39/13 counts | rerun the Recipe 6 extraction + one-liner |
| Problem card list (2026-10-23: none stored; full validation 1, Computer Virus) | the `c.problems` one-liner in Recipe 6 over `card_db.read_cards('origin/data', <TTSCardMaker clone>)`; `CardValidator.validate` over those cards with the fork venv |

Line numbers drift with every edit to the card modules (`psd_parser.py`, `card_data.py`, `repo_traverser.py`, `card_models.py`, `psd_analyzer.py`) and `main.py` — trust the greps
above over the numbers in this skill. If `PSDParser._extract_from_layers` changes shape, gap_trace's
mirror must be updated (see the MAINTENANCE NOTE in gap_trace.py itself). When a recipe's worked
example stops reproducing, that is itself a finding: apply Recipe 3 to find out what changed, then
update this skill.

2026-10-20 (later): the profile and bench scripts cited in Recipe 5 moved from `~/Documents/ac-optimization/` to branch
`docs/Finished/optimization-pass-2026-10-20/`.

2026-10-21: Recipe 5 re-derived for the 0.1 s tick (≤0.2 s bound) and the separate 1 s reminder loop; main.py line numbers re-pointed. Review: bench path spelled out.

2026-10-21 (review): github_api.py citation re-pointed (:26-29; the module gained two imports above it).

2026-10-21 (titles): psd_parser.py and repo_traverser.py citations re-pointed (the parser reads the printed title into `display_name`; PARSER_VERSION 2).

2026-10-21 (review): psd_parser.py citations re-pointed after the WX-78 title fix; repo_traverser.py `update_stats` :472, history append :371-372.

2026-10-21 (details): repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-22 (data build): the traversal loop, its network calls and the save gates moved to the uncompiled commands/card_data.py (legacy mode for /update_stats); the recipe citations and greps re-pointed there. The API arithmetic is unchanged; a failed commit lookup now fails only its card.

2026-10-23 (docs drift): Recipe 1's worked example re-run on Nebulous Precipice (The Lich King became a font-token card
in TTSCardMaker 1c24dd48: its numbers kept as the token case); psd_parser.py citations re-pointed; Recipe 3's gates
(`can_prune`, the save gate with the History lines and stale archives); Recipe 4 gains range reads (REST cost about one
commit page per changed card; force_update about 820) and four small files plus .mailmap, with card_data.py and
github_api.py lines re-pointed; Recipe 5's main.py lines; Recipe 6 loads through `card_db.load_pickle`, problem
baselines 0 stored / 1 full (Computer Virus), old_stats 193,937 B at a7c310e, and points to the history rules.

2026-10-23 (unbatch): Recipe 5 says /query_ability posts one message per card again.

2026-10-25 (step 10, work/pickles): the pickles left the working tree: the why-paragraph, ground rules and jargon say so; Recipe 4 is marked history (the build budgets itself); Recipe 6 reads the pickles from git history and the JSON alike.

2026-10-25 (B-1, work/instant): Recipe 5 re-derived for the wake-on-enqueue drains (milliseconds per hop, 1 s fallback); simulation numbers added.

2026-10-25 (grid): Recipe 5: /query_ability grids.

2026-11-11 (docs check): Recipe 3's gates now live in the Card sync build (`card_data.update` went at step 10); Recipe 6: `record_versions` / `date_archive`, diff_stats and inspect_card_data read JSON only.

2026-11-21 (wrap-1121): Recipe 3 bisects the blobless card clone (GIT_NO_LAZY_FETCH, one batched blob fetch) and names
the first repo's store for history before the 2023-11-05 wipe. Checked at AC ea0db694, TC 0cb95c33.
