# ttscardmaker-companion: provenance

Part of `ttscardmaker-companion`; index and scope: `../SKILL.md`.

## Provenance and maintenance

All facts verified 2026-10-19 (TTSCardMaker HEAD 3a268ca); §1.2 badges and §1.6 matching rules updated
2026-10-20; commit status, Pages, §2.2 workflow and sparse paths re-verified 2026-10-20 against 027fd0d (commit list above extended to 13ac680 the same day from the GitHub API); §2.6 (tts-save.yml,
env overrides instead of the symlink) written 2026-10-20 against the uncommitted working tree on 15a16be; the website-edits
bullet's kinds and badge keys (`PSD_FIELDS`, `pending`/`refused`/`reparsePending`) written 2026-10-20 against the uncommitted
working tree on d7c6c15 (`grep -n "PSD_FIELDS\|valid_verdict\|reparsePending" site/build/build_site.py`); `norm()` re-cited at :102 the same day; §0's font-check row and §3's push-guard paragraph written 2026-10-21 against the
uncommitted font-check.yml on 8393b3b (that day's `--all` numbers; step order, FreeType-style names and the force-push fallback re-checked the same day, review); §2.6's bot checkout list gained
`commands/git_commit.py` 2026-10-21 against the uncommitted tts-save.yml on f5a0e50 (review: tts_save.py:33,37 import it); §6 step 4's
pipeline bullet written 2026-10-21 against AutoCroissant's uncommitted `commands/psd_edit.py` (`fx_name`, `set_text_layer`) on ac3ae57 and the
JSX trial copies under `/private/tmp/fontexplore/fx/mig/out/`. §0's module list, §2.4's four website rows (profiles/People, inline editing, Details dropdown, published decks), §0's card-check row and §3's rule 2 written 2026-10-21 against TTSCardMaker a3451c8 and AutoCroissant df4a439. Run the commands from
`~/Desktop/TTSCardMaker` unless they say otherwise. §2.6 rewritten 2026-10-22 (gate with the bot's data, commit subject, the
save's Lua, `TTS/checks/`) against tts-save.yml and TTS/checks as committed that day ("TTS save: daily gate also counts the bot's pickle
pushes", "TTS checks: the audit's checks, re-runnable"). §0's card-preview row and §2.7 written 2026-10-23 against TTSCardMaker work/card-preview (card-preview.yml, NOTES §19) on 060b24a3 and AutoCroissant work/card-preview; revised the same evening after review (two jobs, `edit` echoed as sent, no PNG on the branch, privacy, error kinds, budget). §2.8 and the token-picker notes in §1.6, §1.8, §2.1, §2.3 and §2.4 written 2026-10-23 on branch work/token-picker of both repos (TTSCardMaker a38003f9, AutoCroissant d9ebf7c), re-checked after that evening's review fixes; site/NOTES.md §20 is the picker's. §3's 2026-10-23 status, the file-name rule and every `MDW/Fonts` file name
re-checked 2026-10-23 against TTSCardMaker 92b5ae6b (`font_check --all`: 812 PSDs, 274 files, 282 faces, 0 missing). §2.4's editor row (previews, drafts, stars and types) written 2026-10-23 against
TTSCardMaker branch work/site2-editor; §2.1's web fonts row and §2.4's image previews row written 2026-10-23
against TTSCardMaker branch work/site2-previews (`grep -n "def web_fonts\|def font_faces" site/build/build_site.py`;
`site/assets/preview.js`, `mockup.js`; AutoCroissant `tests/test_site_previews.py`); both merged on branch
work/site-round-2 (not on main yet; its NOTES sections are 21 and 22 since main took 19 and 20); both rows updated
2026-10-23 evening for that branch's review fixes (tc-site2 c8a432c7: `grep -n "export function bestBlock\|export function strayLines" site/assets/mockup.js`). Refresh the
date-stamps whenever you touch this file.

```bash
# Font identity, icon count, codepoint range, badges, GSUB lookup types (expect on 2026-11-05, TC 0ade8c3d's font: stoogedings-Regular, 0xe000..0xe05a, True, 2898 (1449 badges with their .salt; 341 before 2026-11-03), [1, 6, 4, 2, 1, 1, 1, 6, 7, 7, 7, 7, 7, 7], 1813 SVG docs; [1, 6, 4, 2, 1, 1, 6, 4] and 523 in the 341-badge build; with :glow [1, 6, 4, 2, 1, 1, 6, 4, 7, 7] and 705; lookups [1, 6, 4, 2, 4] before the any-case build, 340 / 522 before 2026-10-22, 70 / 252 before 2026-10-21)
MDW/Fonts/stoogedings-src/.venv/bin/python -I -c "from fontTools.ttLib import TTFont; f=TTFont('MDW/Fonts/stoogedings.ttf'); c=f.getBestCmap(); print(f['name'].getDebugName(6), hex(min(x for x in c if x>=0xE000)), hex(max(c)), 0x2605 in c, sum(n.startswith('badge_') for n in f.getGlyphOrder()), [l.LookupType for l in f['GSUB'].table.LookupList.Lookup], len(f['SVG '].docList))"
# Manifest: 91 icons (35 type / 56 star), contiguous PUA, 15 with aliases
python3 -c "import json,collections as C; m=json.load(open('MDW/Fonts/stoogedings-src/stoogedings.json'))['icons']; print(len(m), C.Counter(v['kind'] for v in m.values()), sum(bool(v['aliases']) for v in m.values()))"
# Byte-identical rebuild: copy Types/, the two input fonts and stoogedings-src/ to /tmp/x/ (same layout), build there, then cmp both outputs (expect no output from cmp)
# Badge vocabulary (expect 10 fixed + Action + 9 patterns over "123456789X" + a/bCD, a/bGCD over a in -1, 0-9, X and b in 1-9, X) and size constants
grep -n "def badge_tags" -A14 MDW/Fonts/stoogedings-src/build_stoogedings.py
grep -n "^BADGE_" MDW/Fonts/stoogedings-src/build_stoogedings.py
# The website's badges carry no extra multi-turn symbol (expect no output)
grep -n "multi::after" site/assets/style.css
# Ignore rules
git check-ignore -v MDW/Fonts/stoogedings-src/.venv site/dist site/.cache          # three hits
# Workflow triggers and sparse paths
grep -n "cron\|workflow_dispatch\|branches\|sparse-checkout:\|filter:" .github/workflows/site.yml
# TTS save (card-sync.yml's step since 2026-10-24; tts-save.yml is gone, expect "No such file"): the two env overrides, --names, the message
ls .github/workflows/tts-save.yml; grep -n "AUTOCROISSANT_\|commands.tts_save\|message.txt" .github/workflows/card-sync.yml
# TTS save checks: all pass once Card sync has run since the last name change (TTS/checks/README.md)
python3 TTS/checks/run_all.py
# Card and font checks: steps of card-guards.yml's check job since 2026-10-25 (font-check.yml and card-check.yml are gone, expect "No such file"; no "discord.com" hit)
ls .github/workflows/font-check.yml .github/workflows/card-check.yml; grep -n "commands.font_check\|commands.card_check\|DISCORD_STANDARDS_WEBHOOK\|discord.com" .github/workflows/card-guards.yml
# Site data source and deck rules
grep -n "^BOT_REPO\|^CARD_REPO" site/build/build_site.py; grep -n "tiers\|FIELD_MAX_STARS =" site/assets/deck.js
# Card data reachable (the site build reads the data branch's db/ via CARD_DATA_DIR; expect one hit)
git ls-remote origin refs/heads/data
# AutoCroissant side (run in ~/Desktop/AutoCroissant)
grep -n "^ICON_FONT_PREFIX" commands/psd_parser.py; grep -n "^ICON_MANIFEST_PATH" global_config.py   # 28, 25 (split 2026-10-20; 25 re-checked 2026-10-21)
grep -n "^MAX_NAME_LEN\|^NO_SUFFIX\|^ICON_FOLDERS" commands/type_emojis.py     # 22, 24, 23
grep -n '^KP\|^TEMPLATE' commands/status_font.py; grep -n '"status font": (' commands/card_standards.py   # KrabbyPatty, the template; the guards' kind (§1.12)
grep -n "^TOLERANCE\|^PATCH\|^VISIBLE" commands/png_changes.py; grep -n "^SWEEP_TRAILER" commands/changelog.py   # 2, 7, 0.05; "Card-sweep"
# Incremental font build and the picture-change cut (TC; expect stoogedings-inputs.json, {"icons": 1, "badges": 1}, 0.05)
grep -n "^RECORD\|^RECIPE" MDW/Fonts/stoogedings-src/build_stoogedings.py; grep -n "^PNG_VISIBLE" site/build/build_site.py
# Missing-font audit inputs still present? (scratch; may be gone after reboot)
ls /private/tmp/fontexplore/build/missing_fonts.json /private/tmp/fontexplore/ps/convert_demo.jsx
```

Maintenance rules:
- If the website's `norm()` is aligned with the parser, update the §1.6 website row.
- If the migration prototype is moved into the repo, replace every `/private/tmp/fontexplore` path.
- When a tag or icon is added, re-run the first two provenance lines and update the counts (91 icons / 1449 badges
  since 2026-11-03 / 126 emojis / U+E05A).
2026-10-21 (details): section 2.1 data-flow row and the `data/details/<id>.json` output line for the card Details dropdown (plan item 23; the bot side is autocroissant-run-and-operate's "PSD details").
2026-10-21 (cooldowns): §1.1, §1.2 (340 badges, the cards' tags, tooltips, size and widths, the three places), §1.4's expected output and byte-equality note, §1.5's SVG count, §5 step 2 and the provenance expectations re-verified against TTSCardMaker 8ec1b92 (font), c3f9d68 and 73904db (site); font line above run on the committed TTF (340, [1, 6, 4, 2, 4], 522); shaping `/tmp/cdverify/shape.py` and site `/tmp/cdverify/harness.mjs` 0 problems.
2026-10-22 (Action): §1.1, §1.2 (341, the `neutral` group, tooltip, the three places), §1.5's SVG count, §5 step 2 and the provenance expectations against TTSCardMaker f6ce500 (font, site) and 6e7fc0c (notes); font line above run on the committed TTF (341, [1, 6, 4, 2, 4], 523); the three-places parity is `tests/test_badge_parity.py`. Later the same day: the batch copies as a fourth place (`test_batches_match_font`), the "clone behind" skip, the walk's font rule and the Stats chart's `neutral` exclusion (TTSCardMaker b686d0c).
2026-10-22 (any case): §1.1, §1.2 (the CASE lookup, its proof, the Photoshop check and fallback, the three places), §1.4 step 3 (the packer pin), §1.5's lookups and the provenance expectations, against TTSCardMaker branch work/badges-any-case.
2026-10-23 (glow): §0's font row, §1.1, §1.4's output, §1.5 (lookups, SVG count, the CoreText row), §1.6 and §1.8 against TTSCardMaker branch work/glow-tokens (3539dc83) and AutoCroissant branch work/glow-tokens; font line below run on its TTF.

2026-10-23 (docs drift): the balance analytics (TTSCardMaker af826714, 2026-10-22) in §0's website-source row, the §2.1 data-flow table, the data files and the feature table (the draft in session-rescue-2026-10-22/resume/companion_analytics_line.md, verified at af826714; `page_chain` folds re-reads by when since 7a87d91a). §4's Photoshop 2023 save row from the 2026-10-22 session notes (SESSION2_NOTES.md 07:3x, 08:3x) and the archived RESUME_2026-10-22.md.

2026-10-23 (BUG 2, AutoCroissant work/fx-rebuild): §4's edit-pipeline bullet says the bake runs Update all on the new text (in place, badge and chart-style layers rebuilt, others refuse), checked against this script's Update all in Photoshop on 8 baked copies.
2026-10-23 (BUG 2 review): §4's bullet adds the follow rule for chart-style layers (Goofy's `1#2`, checked with this script's Update all in Photoshop: IoU 1.0, as for PoD11ZOMG's renamed badge layer) and the typed-badge refusal.
2026-10-24 (round 3): §2.1 output data files (analytics.json ~130 KB with revisions and archived; contributions.json and changelog.json keys) and §2.4 rows (search without has:details, Balance without the cooldown update, Ratings, Stats round 3, Archive tab, person stats, pinned tray), against TTSCardMaker branch work/r3-integ.

2026-10-24 (py314, branch work/py314 of both repos): every Action on Python 3.14; the fork in six workflows (card-check
and font-check join), one wheel cache entry, card-sync one venv; the card guards without R7, G2 rendered anyway, the
quiet window an environment (AutoCroissant docs/Campaigns/PUSH_GUARDS.md section 20).

2026-10-24 (speed pass): §2.4's Speed pass row, against TTSCardMaker branch work/site-perf (front end, stamps by content, site.yml `paths`, `build.txt`); §2.1 cache-busting.

2026-10-24 (BUG 2 phase 6, AutoCroissant work/fx-rebuild): §1.8's bake bullet and §2's Website edits bullet say content problems bake, told; what the site lacks to show a baked verdict's notes.

2026-10-24 (pictures): §2.4 Card images (AVIF, IMAGE_BUDGET, no service worker), §2.1 cache-busting (deploy gate back, icon stamps) and the link-preview row, against TTSCardMaker branch work/site-img.

2026-10-25 (retire): /update_tts_save retired (branch archive/discord-edits).

2026-10-25 (step 10, AutoCroissant and TTSCardMaker work/pickles): §2.1's inputs are the data branch only (no pickles, `aliases.pkl`, `load_bot_*` or `CARD_DATA` switch), the build's failure rule and §2.5 (the data commit reaches the site, not a /push) rewritten.

2026-10-25 (clean, work/clean): the card and font checks as card-guards.yml check-job steps (font-check.yml and card-check.yml folded in), the shared cards-python composite action, site.yml on site code only, the guards' R8 always switching and their Follow up (card sync, bake=pending).

2026-10-25 (P-2, TTSCardMaker work/mainlane): §0's card guards row: one main lane per guarded push.

2026-10-25 (wrap-up): §2.1 Duplicates row and §2.5 (variant pictures are duplicates; /query's duplicate and artwork lines); §2.4 gained the Filters and the card page / editor rows, and the speed pass row the kept grid and the first screen's return.

2026-11-01 (chapters, field cards): §0's rulebook row, §1.2's old tags and tooltips, §2.4's vocabulary, §2.6's drift baseline, against TTSCardMaker c3eb51a6 and c6b1e144; the save's tiles renamed in 2fecc66d: 1f4935, 0942e7 "Field Card Holder", 1c6e7f "Field Cards", b83429 "Field Cards Copy" (and decks.json's where-labels); ban list group "Field Cards".

2026-11-05 (ring badges): §0's font and build-deps rows, §1.1, §1.2 (badge widths without the scaled-tracking refusal, `below_box`, `pixel_notes`, the A1 old-font note, the bake's below-the-box note, the web font), §1.4 steps 2 and 4, §1.5's SVG count, the new §1.10 (card_sweep, the batch pushes) and the font line above (run on the committed TTF) against TTSCardMaker 0ade8c3d and the local batches 8367cec2..e43b7f3c, AutoCroissant 3641756 (commands/card_guards.py `OLD_FONT`, `stale_left`, `earlier_fonts`; card_standards.py `relay_badges`; psd_edit.py `below_box`; card_sweep.py) and the scratch scripts in ring-sweep-final/. Later on 2026-11-05: §1.10's
push times from `go/b1/`-`b3/`, the checks that ran per built batch (`batches/tools/run_checks3.sh`), the fetch's
duplicate packs (the clone's `.git/objects/pack`, `git help index-pack`), the details' build dates.

2026-11-10 (11-08/09 landings): §0's inputs-record and build-deps rows, §1.4 (the Stoogedings Action, the incremental
build and `RECIPE`), §1.10 (the trailer on every scripted card commit), §1.12 (status cards), §2.1 (picture-change
relevance, `ts`, merged text versions) and §4 (pass-through clips), against AutoCroissant 4d45d47a and TC 3accc453.

2026-11-11 (ratings off the site, flag marks): §2.1's contributions keys and §2.4's Ratings, Stats round 3, Person
stats and Card flags rows, against TC 7152a3d5 (siteui) and the flagmarks change (every flag's issue behind an ⓘ).

2026-11-12 (asks-1112, owner G5/G6/G7): §2.4's Ratings row (AutoCroissant's `tts_ratings` deleted), Card page and editor additions (`art` a list, `ability_art` deleted), the editor row's test (one smoke test per site piece).

2026-11-12 (asks-1112, owner G1): Effect Layers.jsx's Convert overlays, isStale/updateStale, abilityLayer and addFx's chart kind and `Effect Layers - All Cards.jsx` deleted (TC); §0 row and §6 trimmed.

2026-11-21 (wrap-1121): P-2 amended twice in the Card guards row (Pictures kept, 2026-11-19; the early save,
2026-11-21); website source as `site/assets/*.js`; §2.4 rows for the card timelines, compare modes, themes, text
colours and the desktop app's site hook, the close-goes-Back speed note, Card flags' schedule and shards; icons' 68 and
34 px copies; §2.2 the Early build's git file list; §2.7 the Poll pace (pollDelay, the 0.25 s hand-over), latency from
the D22 probes and the warm lane's doorbell; TTS Card details, Find a card's order and the rulebook's duration search;
§4 Photoshop runs (open -g, the lock, ~/std-work-1107, quit what you start), the open test and unused lnk2 data;
the mock-up's wave-2b additions (stars under 1, stacked boxes, a growing Ability's room) and §6's moved FX line.
Checked at TC 0cb95c33, AC ea0db694.

2026-11-21 (final-1121): §2 site files list `site/favicon/` (favicon + header logo, TC 92e0e24); the card timelines
row: Morgue labels by the owner's word (`owner.json` `morgue_list`), timelines closed. Checked at TC 5f22cef0, AC
add5194d.

2026-11-22 (actbake-1122): card guards' jobs are check, checks and finish (Follow up and the post in check).

2026-11-23 (wrap-1122): the CardBrowser hook row cut to its contract (owner 2026-11-22: CardBrowser docs as concise as
possible); close-goes-Back without the Navigation API (TC db276d46); TTS Card details' Rules buttons (RULE_WORDS) and a
listed card's twin in DECKS; Find a card by an ability word; run_all in about 30-35 s; PSD details' version 15.
Checked at TC 2838c3e8 (version 15: data b954baaf), AC fdc718af.
