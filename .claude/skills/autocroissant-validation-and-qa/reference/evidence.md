# autocroissant-validation-and-qa: evidence

Part of `autocroissant-validation-and-qa`; index and scope: `../SKILL.md`.

Certified 2026-07-11; section 2's problem list, section 4 and the new section 4.1 updated 2026-10-19
(icon-font parsing, the fixed local-path bug, the old-vs-new parser method). This repo has **no
CI and no README**, and only one offline test suite (row 1c below). The production database is the card data: `db/`
JSON on TTSCardMaker's `data` branch, built by the Card sync Action with this repo's `commands/card_data.py` (until
2026-10-25 the committed pickles `stats.pkl` / `old_stats.pkl`; they stay in git history). The owner's two costliest
failure classes are (1) card data corruption and (2) Discord API quirks. So QA here is not just "run the tests" — the suite is one row; QA is a small set of **measured numbers with
certified baselines**. A change is safe when the numbers say so, and unsafe when any number
moved without an explanation.

**"Looks right" is not evidence; numbers are.** Every acceptance decision in this project
reduces to comparing today's numbers against the certified baselines (`problems-and-goldens.md`).

Jargon used throughout (defined once):

- **golden card** — a specific PSD with certified expected parse output, chosen because it
  once exercised a real bug or algorithm edge.
- **full build** — one `python -m commands.card_data --full` over every card PSD of the TTSCardMaker repo, by hand
  into a scratch `db/` (the Card sync fallback's command, DATA_BUILD_ACTION.md §13; a "sweep" when it was
  `update_stats()` on the pickles).
- **sandbox** — scratch copies (a `git archive` of the code, a scratch `db/` from `origin/data`) under
  `~/Documents/Tools/wt/scratch/`, where a build can write harmlessly.
- **problem card** — a card for which the validator reports at least one problem string.
  There are TWO distinct problem surfaces (pickled vs computed) — see `problems-and-goldens.md` §2; conflating
  them produces wrong baselines.
- **exclusion list** — a per-card allowlist inside `CardValidator` that silences a check
  for named cards. Registered debt against the owner's "perfect extraction" goal.

All commands assume `cwd = /Users/michaelsrouji/Desktop/AutoCroissant` (repo root) and use:

```bash
SCRIPTS=.claude/skills/autocroissant-diagnostics-and-tooling/scripts
```

Safety notes that govern everything below: never publish a hand build to the `data` branch outside the Card sync
fallback (scratch `db/` only — procedure in `parser-acceptance.md` §4); the diagnostics scripts in `$SCRIPTS` are
read-only and safe; `config.py` holds secrets — never print or commit it.

## 1. The evidence hierarchy (strongest → weakest)

| # | Evidence | How to measure | Baseline (2026-07-11) | What it proves |
|---|---|---|---|---|
| 1 | **Byte-identical golden-card parses** | `parse_one.py` / `gap_trace.py` output diff before vs after; ability text byte-compared to the stats.pkl entry | Golden inventory table in section 3 | The parser produces exactly the same output on cards known to exercise the hard paths. Byte-level: even one changed space in ability text is a real change (whitespace is load-bearing — the gaps are the type-injection signal; see the 2026-02-08 saga, 1c26747 through 3bbaa2b/4bcee6b) |
| 1b | **Old-vs-new parser equality over EVERY PSD** (added 2026-10-19) | section 4.1 method A: import the git-HEAD `psd_analyzer` and the working-tree one side by side, parse all card PSDs with both, compare every field | 2026-10-19: 813 PSDs, **0 differences** (the icon-font change); 2026-10-21: 813 PSDs, **159 differences, every one intended** (157 `display_name` from the printed title, `STATS TOO HIGH` on Sonic and Royal Eradicator Main Cannon); 2026-10-23 (title-own-text): 812 PSDs, **2 differences, both intended** (`display_name` of Papyrus and Sans); 2026-11-06 (layer-comp bars): 768 card PSDs, **0 differences** (only the Alt template has such bars, and MDW/ is outside the run) | The parser change is behavior-neutral on today's corpus, with no pickles, no network, no API budget. Stronger than a sweep diff for "did my code change anything", because it isolates the code from upstream PSD edits |
| 1c | **Offline pytest suite** (added 2026-10-20; cut and run with pytest-xdist 2026-10-25) | `~/.venvs/ac-py314-fork/bin/python -m pytest -q -n auto tests` (`-n auto` is capped at 6 workers in conftest.py, `AC_TEST_WORKERS=N` raises it on a quiet Mac; `-n 0` runs one test serially; no network, no config.py needed, never writes the reminder store; the fork is required: conftest stops a run without it, 2026-11-10) | **2026-12-25: 1170 passed at AC 8b1d2427 + TC 792aaf85 (the timeline tests are on `archive/card-timelines`); 2026-12-24: 1352 passed at TC e5259412; 2026-11-23: 1350 at AC 541feb9c with `AC_SITE_SRC` at TC 25077c28** (at `-n 3` under `nice -n 15`, with `taskpolicy -c utility` while the owner games, 3 to 18 minutes on 2026-11-22/23 by the box's load (3:08 to 18:05, most 4 to 10); never `taskpolicy -b`; two guards tests flake under heavy load: autocroissant-debugging-playbook §12). The full run: `AUTOCROISSANT_LOCAL_DIR=~/Desktop/TTSCardMaker AC_SITE_SRC=<a TTSCardMaker tree as new as the AC tests> ESBUILD=<esbuild> ~/.venvs/ac-py314-fork/bin/python -m pytest -n auto -q -p no:cacheprovider tests`, never with GIT_NO_LAZY_FETCH exported; one full suite on the machine at a time. Without `AC_SITE_SRC` the tests read the clone's checkout (`CARD_GUARDS_YML` is read by no test). A missing tool (node, jq, timeout, git, oxipng, actionlint) stops the run. So does a TTSCardMaker tree without `TTS/checks` (conftest `SITE_NEEDS`, 2026-11-22). A pinned rev the clone lacks is read from `~/Documents/Tools/wt/scratch/tc-history.git` (full history, no blobs; conftest `HISTORY`); a missing blob fails the run and names it (fetch the ids in one batch, conftest `FETCH`). 1349 passed at AC fdc718af + TC 2838c3e8 (before the `cards-20261123` pin). 2026-11-21: 1289 passed (AC ea0db694, TC 0cb95c33). 2026-11-10: 933 passed. 2026-11-06: 694 collected, 693 passed, 1 skipped (111 s; the Alt template's test). 2026-11-05: 689 collected (AutoCroissant 3641756). 2026-10-25 evening: 594 passed with the card pin (112 s). After the cut: **553 collected**, 553 passed, 0 skipped, 66 s wall at load ~25 (1,563 collected and 348 s before the cut); 1346 collected on 2026-10-23 | 10 parser goldens in `tests/goldens/` (the 3 certified ones and 6 parser paths, plus Anubisath Guardian for the card data build; the two rule-page goldens removed 2026-11-04 with the rule-page parsing; since 2026-10-25 every real-card test reads the card repo at one commit, `conftest.CARDS_REV`, from a pinned repo on the clone's objects (`~/.cache/autocroissant-tests/`), so card pushes never move a test; to move the pin change CARDS_REV, then `tests/make_goldens.py`, only after an accepted parser change or a reviewed upstream edit), the card data build's gates G1-G6 and history, the bake, guard and export gates, one happy path per command, the dispatch/edit loops and help coverage (`test_robustness.py`), and the website's tests (`tests/test_site_*.py`; 15 smoke tests, one per site piece, on 2026-10-25). The icon font's tests read TTSCardMaker at `conftest.RING` (0ade8c3d since 2026-11-04, the ring font; re-pin there when the badges change: `test_card_standards`, `test_card_sweep`), and `tests/test_badge_parity.py` keeps the font's, text.js's and mockup.js's badges in step (ttscardmaker-companion §1.2). `tests/test_parser_corpus.py` (2026-11-11) replays every card PSD at `tests/goldens/_corpus.json`'s rev (772 at TTSCardMaker e5259412 since 2026-12-24) from the bytes a lazy parse read of it (records in `~/.cache/autocroissant-tests/corpus/`, 30 MB; a PSD with no record, or one a parser change reads past, is parsed from its blob in the clone and recorded during the run, as `python tests/make_goldens.py --records` does: about 11 min serial once on a fresh cache, never skipped, 2026-11-19) and lists every card a parser change moves; `--corpus` (and `--all`) re-make `_corpus.json` after an accepted change. Run it before every push (autocroissant-change-control class (a)). **Not a parser gate on its own:** 10 goldens cover part of the parser and the corpus only the fresh parse at its rev (no website edits, stored cards or build), so any change to the parser or a card module (`psd_parser.py`, `psd_analyzer.py`, `card_models.py`, `card_edits.py`, `card_data.py`, `card_history.py`) still needs 1b (until Irithyll, 16_The_Field and Termination_Shock were added, `row_threshold` 40->60 and `STAR_CORE_ALPHA` 0.5->0.2 changed 16 of 813 cards and passed the suite) |
| 2 | **diff_stats deltas on a full build** | scratch full build, then `diff_stats.py <the data before> <scratch db>` (history included: old_stats.json beside each) | the pickles' HEAD vs working on 2026-10-23: `818/818, added 0 removed 0 modified 0, exit 0` | Whole-database impact. Every added/removed/modified line must have an explanation; "removed" rows you didn't intend and mass path/type changes are corruption signatures |
| 3 | **Validator problem-card count** (must not increase) | stored surface: `inspect_card_data.py --problems` (card_data/, or `--db`); full surface: re-validation one-liner (section 2) | 2026-10-23: pickled **0**; full validation **exactly 1** (Computer Virus, listed in section 2). 2026-07-11: 1 and 5 | Extraction quality did not regress anywhere the validator can see |
| 4 | **Exclusion-list size** | count the per-card lists in code (`ABILITY_EXCLUSIONS` was deleted on 2026-11-09, `EXCESSIVE_STAT_EXCLUSIONS` on 2026-10-21: a stat above 20 (10 until 2026-11-06) is `STATS TOO HIGH` unless the card's Card Edits.json entry sets `allow_high_stats`, as Sonic's and Royal Eradicator Main Cannon's do) | **0**: ABILITY_EXCLUSIONS went on 2026-11-09 (21 names; 18 until e4e0a58 added the three WoW minions on 2026-10-21), no stat list | Shrinking them is progress toward "perfect extraction" (owner doctrine); growing them is new registered debt |
| 5 | **Eyeballing Discord output** | run a command, look at the message | none | Weakest. Catches only gross breakage; never sufficient alone. Acceptable as a final smoke check AFTER 1–4 pass, never as a substitute |

If evidence levels conflict, the stronger level wins. A change that "looks great" in
Discord but produces one unexplained `diff_stats` row is NOT accepted.

**Keeping 1c lean (owner, 2026-10-24: "We have too many tests - stop bloating our test suite").** A change brings
tests only for a gate that refuses or protects something, one happy path of a new command, or a data-safety property
of the card data; edge cases go into the survivor's asserts. It brings no tests of TTSCardMaker's code (site JS,
build_site.py, its fonts), workflow YAML text, the psd-tools fork's behaviour (its own suite covers it), finished
migrations or transitions, real-card replays beyond the goldens, or more than 3 parametrize cases (a table of cases is
one test looping over it). Shared helpers live in `tests/helpers.py`, never imported from another `test_*.py`.
Website tests (owner, 2026-11-12): one smoke test per site piece, plus the tests that check the bot against the site.
Workflow tests (owner, 2026-11-12): only the ones that catch a bot change breaking the Actions (a bot checkout's list is
the module's `SPARSE_FILES`, steps that run the bot's own code or CLIs), the import closure tests and actionlint. A
missing tool (conftest `TOOLS`) or TTSCardMaker file (site code, workflow, font) fails, never skips; a site test never
skips for a TTSCardMaker feature: TC lands first, then AC.
A test that starts a background job ends it after the test, passed or failed (tests/test_card_guards.py
`steps_end_with_the_test`: 2026-11-16 three loops were left from three runs, 2 h 15 min old; 2026-11-20 one ran about
26 hours). Process pools in card code exit with their parent (`card_bake.exit_with_parent`, 2026-11-12).

**Card images (the edit pipeline's bake, 2026-10-23).** Pixel parity against the official PNG (bad <= 0.5% past 24,
mean <= 2.0) is evidence about the psd-tools fork, not a gate on a card: a miss bakes, and the report and commit note
say `name baked with a pixel difference: bad 1.97%, mean 1.60, max 217` per edited box. Only a broken render (more than
25% bad, `psd_edit.PARITY_FLOOR`, or a missed box whose render shows no change) or a re-parse that does not read the edit
back refuses; a text the engine redrew whole is measured too (`ability redrawn whole, its lines laid out again: ...`).
Since 2026-10-24 (owner) a content problem never refuses: text that won't fit, typed badges and tokens, styled words
and font stand-ins bake, each told as `<code>: <field>: <why>` in the same notes (work/fx-rebuild). A fork round is judged by the misses it removes (the bot-gate scan, `~/Documents/Tools/psd-research/score/r6/botgate`). Of that scan's 118 parity
misses, 117 bake on 2026-10-23 (66 of them refused under the old bar, now with a note) and 1 is refused for its badge
layer; none hits the floor (docs/EDIT_PIPELINE_DESIGN.md §5 step 3). The push guards' PNG export follows the same rule (work/push-guards, docs/Campaigns/PUSH_GUARDS.md §18).
Since 2026-11-13 (owner) the bar for every drawing the bot makes (guards' re-exports, bakes, previews, fork renders) is:
looks the same by eye. Level-by-level drift is fine; no sweep only for parity. A rewritten PSD is opened in Photoshop
2023 on a copy before it is pushed (Photoshop refuses unused smart-object data: ttscardmaker-companion §4).
