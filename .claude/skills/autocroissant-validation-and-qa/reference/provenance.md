# autocroissant-validation-and-qa: provenance

Part of `autocroissant-validation-and-qa`; index and scope: `../SKILL.md`.

## 9. Provenance and maintenance

All facts verified 2026-07-11 directly against the working tree and by running the
read-only diagnostics; the rows marked (2026-10-19) or (2026-10-20) were re-verified on that day against HEAD a7a4bb3 plus
the uncommitted working tree. The section 4.1 numbers are as reported by the 2026-10-19 runs (their
sandbox was not kept). Line numbers drift — re-find with the greps below. If any
re-verification below disagrees with this skill, the repo wins; update this skill
(baselines, counts, line numbers, dates) in the same change.

| Volatile fact | Re-verify with (cwd = repo root) |
|---|---|
| `update_stats` signature (force_update=False; cards=""; no local options since 2026-10-20; repo_traverser.py gone 2026-10-25) | `grep -n -A4 "def update_stats" commands/card_sync.py main.py` |
| No exclusion lists (2026-11-09) | `~/.venvs/ac-py314-fork/bin/python -c "import sys; sys.path.insert(0,'.'); from commands.psd_parser import CardValidator as V; print(hasattr(V, 'ABILITY_EXCLUSIONS'), hasattr(V, 'EXCESSIVE_STAT_EXCLUSIONS'))"` (False False) |
| `PARSER_VERSION` (4) and its stamp, re-parse (psd_parser.py:24, :452; card_data.py:144) (2026-10-25) | `grep -n "PARSER_VERSION" commands/psd_parser.py commands/card_data.py commands/card_models.py` |
| Printed title read into `display_name` (psd_parser.py:409, `_printed_title` :422) (2026-10-21) | `grep -n "_printed_title\|^def title_text" commands/psd_parser.py` |
| Parse-time problem sites (404, 486; icon problems 593-625) (2026-10-20) | `grep -n "card.problems.append\|_add_problem(card" commands/psd_parser.py` |
| validate() once per re-parsed card, in build (the traversal's own pass and `_format_problems` removed 2026-11-12; the archive has its own) | `grep -n "CardValidator.validate" commands/card_data.py` |
| Pickled problems key in to_dict (113) (2026-10-20) | `grep -n '"problem"' commands/card_models.py` |
| Local-path fix present (method B precondition) (2026-10-20: moved to branch `archive/local-update-stats`) | `git grep -n "relpath(full_path" archive/local-update-stats -- archive/local_update_stats.py` (:115) |
| Channel-A baseline (0 on 2026-10-23) | `python3 $SCRIPTS/inspect_card_data.py --problems` |
| Full-validation baseline (exactly 1) | one-liner in section 2 |
| DB shape (818 cards; 354/446 old_stats; 2 archived; newest Clot White @ 2026-10-22, at a7c310e) | `python3 $SCRIPTS/inspect_card_data.py` |
| Golden expected values | the three `parse_one.py` + one `gap_trace.py` commands in section 3 |
| Freezer byte-equality vs stats.pkl | compare `parse_one` ability block to `python3 $SCRIPTS/inspect_card_data.py "The Freezer"` |
| The last data commit's diff (the data gate) | `python3 $SCRIPTS/diff_stats.py origin/data~1 origin/data --git ~/Desktop/TTSCardMaker` (after a depth-2 fetch of origin/data) |
| Slash-command force_update default (main.py:383) (2026-10-20) | `grep -n "force_update" main.py` |
| MISMATCH check history | `git show -s --oneline fed8a83 081b1fd` and `git show fed8a83 -- commands/psd_analyzer.py` |
| eb9aa84 revert exists | `git show -s --oneline eb9aa84` |
| Remote-sweep API cost (blob + one commit page per re-parsed PSD, post-gate) | `grep -n "_get_remote_timestamp\|_commit_page\|COMMITS_PAGE =\|_blob\|_psd_changed" commands/card_data.py` |
| Offline suite | the full run in row 1c (the count lives there); the font pin: `grep -n '^RING' tests/conftest.py` |
| Method A scripts kept | `ls .claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/parse_all_ns.py .claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/compare.py` |
| PSD count (~904) | `find ~/Desktop/TTSCardMaker -name "*.psd" \| wc -l` |

Maintenance triggers: any accepted parser/validator change (update baselines + golden
table + date-stamps); a new golden nomination (section 3 procedure); the first
card migrated to stoogedings tokens (expect Channel-A icon problems to become possible; add a
token golden); exclusion-list membership changes (update counts here AND the acceptance
explanation); TTSCardMaker growth (PSD count and API-cost estimate drift).

2026-10-20 (later): method A's scripts moved from `~/Documents/ac-optimization/scripts/` into
`.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/` (byte-identical).

2026-10-21: suite count refreshed (310 passed; `tests/test_pickle_saves.py`, `tests/test_query_output.py` added); main.py and card_models.py line numbers re-pointed. Parser gate re-run: 813 cards, 0 differences.

2026-10-21 (later): PARSER_VERSION 2 reads the printed title into `display_name` (157 cards) and `EXCESSIVE_STAT_EXCLUSIONS` is gone (rows 1b, 1c, 4; §4 rule; §6, §7, §9); 8 goldens re-pinned (display_name; Royal Eradicator's validator now lists STATS TOO HIGH); suite 352 passed, 18 skipped; psd_parser.py and repo_traverser.py line numbers re-pointed.

2026-10-21 (review): the gate is 157 `display_name` + 2 `STATS TOO HIGH` (159): WX-78's title "wx-" beside an image layer named "78" now reads as the file name (new golden `Creatures/DST/3 Stars/WX-78.psd`; suite 356 passed, 18 skipped); psd_parser.py citations re-pointed; repo_traverser.py `_format_problems` :451 (called :404), `update_stats` :472, the end-of-run queue_commands :526-527. Gate re-run: the re-verify row for `ABILITY_EXCLUSIONS` now says :950.

2026-10-21 (details): repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-21 (card check): §2 names `commands/card_check.py` as the second place `validate()` runs (per pushed PSD, after the edits, into TTSCardMaker's card-check.yml report); validate :975-1011, `_validate_stats` :1014, the mutation :1005-1008, the sweep's gate :391-392 and `_format_problems` :466 (called :410) re-pointed; suite row 417 passed, 24 skipped (tests/test_card_check.py: 22, among them an API-failure exit-0 test and a readers-parity test against repo_traverser).

2026-10-22 (stoogedings batch): The Freezer and The Lich King re-pinned with `tests/make_goldens.py` (blobs 90fa61f4 -> 8505c4f0, 1732d9bf -> c69f7c24); every parsed field, alt_names and the validator are unchanged, only the blob moved. Their inline types are now tokens, so §3 lists the new `gap_trace` facts. `tests/test_psd_details.py` follows Royal Eradicator's new layers (icons `mixed`, the Blazing overlay now an `Ability FX: Blazing` layer). Suite 688 passed, 38 skipped against TTSCardMaker 5034c4cf.

2026-10-22 (queue A, L11, L14): 14 goldens re-pinned with `tests/make_goldens.py` after proving each against its old blob from the clone's history: 12 parse identically (Mini Doomer, Tainted Lazarus, Pix, Twin Emperors, Royal Eradicator, Wham Bam Bone, Sniffle Thwomp, Little Guy, P.A.N.D.A., The Radiance, Poison Circle, Poison); God Tamer stars 0 -> 5 (L14 Stars group, NO STARS FOUND gone); 20_Creature_Types `tornado` -> `wind` (types gain `wind`, MISSPELT TYPE gone). No clone card shows NO STARS FOUND or MISSPELT TYPE now (card_check over 812 PSDs: only Computer Virus), so tests/test_card_check.py reads God Tamer, Bubble and 20_Creature_Types from the clone's history (OLD); tests/test_rulebook_hidden.py compares the four H1 pages before and after 100511d3 (to_dict equal); the JSX-FX comparison reads Gasoline and Royal Eradicator from before the JSX ran on them. Fork-only: four psd_edit FX tests on Mini Doomer fail because an ability edit deletes the `Ability FX: (BOT)` badge layer (FX layers are rebuilt only for chart status words); closed the same day: such an edit refuses `unsupported-card` (`psd_edit.kept_fx`) and the FX tests read Mini Doomer from before the badges (`conftest.PLAIN_DOOMER`). Suite 704 passed, 30 skipped against TTSCardMaker 07589cc7.

2026-10-22 (data build): the sweep's code moved from repo_traverser.py to the uncompiled commands/card_data.py
(validate and `_format_problems`, the change check, the download and commit-lookup cost, the timestamp source); those
citations and greps re-pointed. The card data build (`python -m commands.card_data`) has its own gates G1-G6 and tests
(tests/test_card_data.py, test_card_history.py, test_card_db.py, test_changelog.py).

2026-10-23 (fixes-1023): `_process_abilities` drops a line's leading gap that no type fills (layout padding). Method A over
812 PSDs: 5 differences, all that padding (Twin Emperors, Warcraftian Druid, Warcraftian Hunter, Miracle Matter,
00_Table_of_Contents); the Twin Emperors and 00_Table_of_Contents goldens re-pinned (ability only). PARSER_VERSION not
bumped: re-parse those five with `/update_stats cards:...`. Miracle Matter's icons are unnamed layers ("Layer 1/2/3"), so
they never become types: a card fix, not a parser one. The trade-off: the 4-space gaps before its "Fire:", "Earth:" and
"Ice:" were the only sign of those icons, and they go too, so the website and /query no longer show an icon was there
(its blank icon-row lines stay; no validator checks gaps). Naming the layers, or stoogedings tokens, brings them back.

2026-10-23 (docs drift): ABILITY_EXCLUSIONS 21 everywhere (row 4, the validate() side effect, the regression list,
provenance); problem baselines 0 pickled / 1 full validation (Computer Virus); the suite row counts 1346 tests; row 2
and the DB shape at a7c310e (818; 354/446) with the history recovery as the one explained old_stats growth;
psd_parser.py and card_data.py citations re-pointed.

2026-10-23 (title-own-text): row 1b's third measurement (812 PSDs, 2 intended `display_name` differences) and the
no-bump case of the `PARSER_VERSION` rule (re-parse a handful with `/update_stats cards:`; during the shadow also a
card-sync dispatch with `cards`, review of the same day).

2026-10-25 (step 10, work/pickles): the pickles and the legacy /update_stats left the repo: the intro and jargon (full build, sandbox), the safety note, row 2, section 4's steps 0, 2, 3 and 5 (a scratch full build with card_data), method B marked history, the PARSER_VERSION rule and section 5 (the data gate) rewritten.

2026-10-25 ("Destroy" update): TTSCardMaker 19db3675 reworded Mini Doomer (`(BOT) Die.` -> `(BOT) Destroy this
creature.`) and The Lich King's middle lines; both re-pinned with `tests/make_goldens.py` (blobs 764b6a06 -> 563305eb,
c69f7c24 -> 0640adac). Only the ability text changed; types, stars, stats, alt_names and the validator are as before.

2026-10-25 (wrap-up): `PARSER_VERSION` 4 (§4 rule, its provenance row; 4's re-parse changed two cards).

2026-11-05 (ring badges): row 1c names the font pin `conftest.RING` (0ade8c3d) and test_badge_parity.py; 689 tests collected at 3641756 (not a pass count).

2026-11-12 (asks-1112, owner G7): §1c's lean rule: the website tests cut to one smoke test per site piece plus the checks of the bot against the site; the workflow YAML/shell tests cut to the ones above; the tool and old-site skips and the listed TTSCardMaker-file skips removed.

2026-11-13 (cards-1110 r20-2): §1c: a missing TTSCardMaker file fails, never skips (G7's rule finished: the site, workflow, clone and pin file skips and the yaml importorskips removed; `has()` kept).

2026-11-21 (wrap-1121): row 1c's baseline 1289 passed at AC ea0db694 + TC 0cb95c33 with the full command and what the
suite reads (AC_SITE_SRC, HISTORY, FETCH; CARD_GUARDS_YML read by no test); the by-eye bar for drawings; background
jobs and pools end with their test or parent. Checked at AC ea0db694, TC 0cb95c33.

2026-11-22 (cards-1122 r3-0): §1c: an `AC_SITE_SRC` tree without `TTS/checks` stops the run (its two test_tts_save tests
skipped in 4 of the session's 5 sparse trees).

2026-11-22 (cards-1122 r7-3): §1c: a site test never skips for a TTSCardMaker feature (`has()` and its 31 guards, the
old-site and feature skips of 7 more files removed; a lane's TC tree without x37, x31, Papyrus and r52-1 had skipped 4).

2026-11-23 (wrap-1122): row 1c baseline 1350 passed at AC 541feb9c + TC 25077c28 (the Reduce Noise pin's suite; 1349
at the last ship's heads), the session's suite times (3:08 to 18:05), the utility clamp, the two load-flaky guards
tests; the provenance row's count. Checked at AC 541feb9c, TC 25077c28.
