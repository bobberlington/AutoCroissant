# impossibility-cards-reference: provenance

Part of `impossibility-cards-reference`; index and scope: `../SKILL.md`.

## 9. Provenance and maintenance

Every load-bearing claim above is from `commands/psd_analyzer.py` (since 2026-10-20 also `psd_parser.py`,
`card_models.py`, `card_edits.py`, `repo_traverser.py`, `card_data.py`), `commands/query_card.py`,
`global_config.py`, `main.py`, the TTSCardMaker clone, and live script runs on 2026-07-11.
Line numbers drift — re-find facts with these before relying on cited lines:

| Fact | Re-verify with |
|---|---|
| Constants (ratio, gaps, folders) | `grep -n "TYPE_REGION_RATIO\|re_compile(r'\\\\s{3,}')" commands/psd_parser.py; grep -n "EXCLUDE_FOLDERS\|UPDATE_RATE" commands/card_data.py` |
| Classification table | `sed -n '/class CardClassifier/,/class PSDParser/p' commands/psd_parser.py` |
| Exclusion list (21 names) | `sed -n '/class CardValidator/,/def validate/p' commands/psd_parser.py` |
| Injection / prune / sort internals | `grep -n "_inject_type_names\|_prune_type_bboxes\|_sort_by_position\|row_threshold" commands/psd_parser.py` |
| Stat summing + hidden→10 default | `grep -n "else 10" commands/psd_parser.py` |
| Stars-from-PSD folder list | `grep -n "Auxiliary/Items" commands/psd_parser.py` |
| CardInfo/CardStats mapping | `sed -n '/^class CardStats/,/^class StatsDatabase/p' commands/card_models.py` (approx; or grep `def to_dict`) |
| DSL internals | `grep -n 'FIELD_PATTERN\|_FIELDS = \|SYNONYMS = \|ability_search_engine\|SequenceMatcher\|duplicated' commands/query_card.py` |
| subseries is database-only | `grep -n subseries commands/card_models.py commands/card_edits.py commands/query_card.py commands/psd_analyzer.py commands/psd_parser.py` (psd_parser: only the preserve block in `parse()`, nothing reads a layer) |
| Edit kinds psd/folder/database and the `_psd` meta (2026-10-20, S1 of docs/EDIT_PIPELINE_DESIGN.md; states baked/refused only, review fix the same day) | `grep -n "KIND = " commands/card_edits.py` (19 fields: 8 psd, 3 folder, 8 database; `tests/test_card_edits.py::test_kind_table`) |
| Defaults (repo, match ratio) | `grep -n "DEFAULT_MATCH_RATIO\|repository: str" commands/query_card.py` (the repo: global_config `CARD_REPO`) |
| Clone location | `grep -n LOCAL_DIR_LOC global_config.py` |
| Slash surface + update_stats defaults | `grep -n 'tree.command(name="query\|name="alias\|name="update_stats' main.py` and `sed -n '359,365p' main.py` |
| Folder tree | `ls ~/Desktop/TTSCardMaker ~/Desktop/TTSCardMaker/Auxiliary ~/Desktop/TTSCardMaker/Items` |
| PSD/PNG counts + 813 reconciliation | `find ~/Desktop/TTSCardMaker -name "*.psd" \| wc -l` and same with `! -path "*/MDW/*" ! -path "*/Markers/*"` |
| Pickle counts, distribution, problem cards, newest card | `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py` |
| Alias count | `python3 -c "import pickle;print(len(pickle.load(open('aliases.pkl','rb'))))"` |
| The 7 "creatures" cards | `ls ~/Desktop/TTSCardMaker/Auxiliary/Creatures/*.psd` |
| Golden parses (Mini Doomer / Freezer / Lich King) | `parse_one.py` / `gap_trace.py` with the paths used in sections 3-4 (absolute paths into the clone; outputs include ignorable "Git token found" lines) |
| Types vocabulary (35 remote and, since the 2026-10-19 dotfile fix, 35 local) | `git -C ~/Desktop/TTSCardMaker ls-files Types/ \| grep -vc Stars` vs the `known types` line of any `parse_one.py` run |
| Icon-font parsing hooks (2026-10-19) | `grep -n "^ICON_\|class IconVocabulary\|def _icon_font_spans\|def _read_icon_tokens\|def _flag_misplaced_tokens" commands/psd_parser.py` |
| Exact token spellings (2026-10-20) | `grep -n -A8 "def spellings" commands/psd_parser.py` (words joined by " ", "_", "-" or ""; `lookup` = exact lowercase match) |
| Manifest size / codepoint range | `python3 -c "import json;m=json.load(open('$HOME/Desktop/TTSCardMaker/MDW/Fonts/stoogedings-src/stoogedings.json'))['icons'];p=sorted(int(v['pua'],16) for v in m.values());print(len(m),hex(p[0]),hex(p[-1]))"` (91 0xe000 0xe05a) |
| Emoji count (126) and `_no` rule | `grep -n "NO_SUFFIX\|ICON_FOLDERS" commands/type_emojis.py`; count = Types PNGs × 2 + Stars PNGs |
| README citation | `head -3 ~/Desktop/TTSCardMaker/README.md` |

Maintenance: after any parser or repo change, re-run `inspect_card_data.py` and the three golden
parses and update the numbers here (counts, distribution, exclusion-list sizes, duplicated
basenames) plus the date stamps. If `TYPE_REGION_RATIO`, the gap regex, or the exclusion lists
change, sections 4-5 are stale until rewritten.

2026-10-21: §7.2 gotcha 10 describes the grouped /query_ability output; query_card.py, card_models.py and main.py line numbers re-pointed (review: CardRepository, card_repo, populate_files, manage_alias).

2026-10-21 (later): the parser reads the printed title into `display_name` (PARSER_VERSION 2; §6 table and the pickle-only list, `parser_version`); `EXCESSIVE_STAT_EXCLUSIONS` deleted (§3.4, §5); psd_parser.py line numbers re-pointed.

2026-10-21 (review): frontmatter and the `display_name` row (157 cards; WX-78's "wx-" + image layer "78" reads as the file name; case/spacing-only titles shown as printed, the user's call); `commands/psd_parser.py` citations with the folder prefix re-pointed (`card_name` :337, `CardClassifier` :230-315) and the rest after the WX-78 title fix; repo_traverser.py `update_stats` :472, history append :371-372.

2026-10-23 (title-own-text): the `display_name` row gains the last rule, a title layer named after its own text (Papyrus, Sans; 812 PSDs re-parsed old vs new: only their `display_name` changes).

2026-10-21 (S6/S7 gate): main.py, repo_traverser.py and help.py line numbers re-pointed after the /bake_cards block, the bake_lock in update_stats and the /bake_cards help entry; nothing else in this skill changed.

2026-10-21 (details): repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-21 (card check): §5 names `commands/card_check.py` as the second place the validator runs; the `CardValidator` range is :948-1038. Same day: the parse-time list gained `NO STARS FOUND` (:420), the effect layer's (:626) and `SEVERAL CREATURES` (:862), `MISSPELT_CARD_TYPES` re-pointed to line 24, and the card-check line says only those reach the website. Gate: the :626 entry names `_add_problem` and its effect-layer and icon-token callers.

2026-10-21 (D3, idea 14): §4.2 WORDS NOT IN TEXT also covers a `#n` past the last match (orphaned effect layers) and records the corpus and trial-copy counts; §5 says why Shadow Duelist stays excluded; psd_parser.py citations re-pointed (+1 to +3 inside the effect check, +18 after it); the §5 table rows, stale before, re-pointed to the validator (:1008-1050) and MISSPELT TYPE to :566-567.

2026-10-22 (data build): the traversal's citations (EXCLUDE_FOLDERS, the type list, the commit lookup, the history rule, `_update_old_stats_paths`) re-pointed to the uncompiled commands/card_data.py; `_update_old_stats_paths` noted as legacy-mode only. The db/ JSON schemas (`version`, the manifest, the changelog events) are in docs/Campaigns/DATA_BUILD_ACTION.md section 8 until the cutover.

2026-10-23 (docs drift): §4's worked injection example moved to Nebulous Precipice; The Lich King noted as a font-token card since TTSCardMaker 1c24dd48.

2026-10-23 (unbatch): §7.2 gotcha 10: /query_ability posts one message per card again; §7's citations and §6's force_update defaults re-pointed.

2026-10-25 (retire): /update_metadata, /mass_replace, /alias and the alias migration CLI retired (branch archive/discord-edits); name_choices lost old=/cards=.

2026-10-25 (step 10, work/pickles): the intro and §6 describe the card data (db/ JSON records, card_db) and list the pickles as history.

2026-10-25 (grid): §7.2 gotcha 10: two or more results come as grid images.
2026-10-25 (docs lane): every psd_parser.py, card_data.py, query_card.py and psd_analyzer.py citation re-pointed at 6a87179; §3.2/§5: cards need no ability (rule pages do), ABILITY_EXCLUSIONS is R3's waiver; §4 step 5 names the line-padding strip.

2026-10-25 (wrap-up): §2 star counting skips type-icon layers (PARSER_VERSION 4); §6: variant pictures are duplicates (`duplicate_of`), `art` / `ability_art` rows, `variant` fields named.

2026-10-26 (lane 1): §2 star counting is `PSDParser.stars_drawn` (pieces judged together, masks read, layers outside the group named after a star icon), shared with the bake; the `display_name` row gains title rule P. PARSER_VERSION 5.

2026-10-26 (stars lane): §2 a star core is over half opaque (129/255); the bake's 10-26 star cases (shadows, textures, plain banners, banner rows, die faces, V funnel, the closest refusal).

2026-11-01 (chapters): §4.1's old tags, §7.2's `rulebook_dff`, and the Photoshop pages' move to `MDW/Old Rules/`, against TTSCardMaker c6b1e144.

2026-11-09 (site rounds): §7.2 gotcha 7: the fuzzy pass runs only when no card has the text.

2026-11-12 (asks-1112, owner G4): /set_ratio deleted (match_ratio is DEFAULT_MATCH_RATIO only); query_card's DEFAULT_REPOSITORY folded into CARD_REPO.

2026-11-12 (asks-1112, owner G5/G6): Card Ratings.json data only (`tts_ratings` deleted); the `ability_art` field deleted (`art` keeps reading an older record's one string: Soul of Eden's).

2026-11-15: §7.2 gotcha 10: one result posts as /query does (one embed), 'Found 1 result'.

2026-11-21 (wrap-1121): 'single quotes' as quoted terms; any creature meets a stat; Created as Pacific days and Pep
Drink / Wham Bam Bone's "before 2020"; the series-words fallback (x40). Checked at AC ea0db694, TC 0cb95c33.

2026-11-21 (final-1121): §7.1 /query skips `site/` and `TTS/` PNGs (`NO_CARD_FOLDERS`, f4c08596). Checked at AC
add5194d, TC 5f22cef0.

2026-11-22 (cards-1122 x3): §2 a new creature's series is its folder's one shared series (else none), not the folder name
lowercased. The editor's series "PSD value" (build_site.folder_series) stays the folder name lowercased; a series revert
gives back the bot's parsed_values.series.

2026-11-23 (wrap-1122): §7.1 the ban list by its name (/query); §7.2 type== Kind labels, types== as letters and
digits, icons as words, gotcha 9 the ban list's parts and the card pointer; query_card.py citations re-pointed (§7.1,
§7.2, gotcha 7). Checked at AC fdc718af, TC 2838c3e8.
