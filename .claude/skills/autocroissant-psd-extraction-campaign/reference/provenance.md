# autocroissant-psd-extraction-campaign: provenance

Part of `autocroissant-psd-extraction-campaign`; index and scope: `../SKILL.md`.

## Provenance and maintenance

Everything dated 2026-07-11 was measured that day on the owner's Mac against stats.pkl at commit
`284d13c` and the local TTSCardMaker clone (upstream latest 2026-06-18). Phase 0, Option 1's status,
the glossary line numbers and the items marked 2026-10-19 were updated that day (HEAD a7a4bb3 plus
the working tree, since committed in 53db8ee; the TTSCardMaker clone is now shallow at 3a268ca). Line numbers drift; each
volatile fact below has a one-line re-verification. After any landed parser change, re-run Phase 1
and append a scoreboard row; if a Phase 3 option ships or retires, move its entry (retirements are
documented in autocroissant-failure-archaeology).

- Phase 0 fix present (psd_analyzer.py:1226 until 2026-10-20; now archive/local_update_stats.py:115 on branch
  archive/local-update-stats) and the old bug gone:
  `git grep -n "relpath(full_path" archive/local-update-stats -- archive/local_update_stats.py; grep -c removeprefix commands/psd_analyzer.py` (0)
- Bug introduction in f7c915c (history):
  `git show f7c915c -- commands/psd_analyzer.py | grep -B3 -A3 removeprefix`
- Local mode archived 2026-10-20 (no `use_local_*` options; slash force_update=False at main.py:383):
  `grep -rn "use_local" main.py commands/` (finds nothing since 2026-10-25); `grep -n "force_update: Optional" main.py`
- Python-side `update_stats` force_update=False default since 2026-10-19 (card_sync.update since 2026-10-25):
  `grep -n "force_update: bool = " commands/card_sync.py`
- The clone's type vocabulary (`card_check.clone_vocabulary`, skips dotfiles; `_populate_types_from_local` removed 2026-11-12):
  `grep -n -A9 "def clone_vocabulary" commands/card_check.py`
- Pipeline line numbers (psd_parser.py, 2026-10-20) — gap regex :318, TYPE_REGION_RATIO :22, card_mid_y :375, prune :831,
  inject :838, leftover-append :876-880, punctuation cleanup :778, `not card.ability` :937:
  `grep -n "_gap_pattern\|TYPE_REGION_RATIO\|card_mid_y = int\|_prune_type_bboxes\|_inject_type_names\|not card.ability" commands/psd_parser.py`
  and for the cleanup line `grep -n "ability_text = sub" commands/psd_parser.py`
- Exclusion lists none (2026-11-09; 21 on 2026-10-23; 18 + 5 on 2026-07-11): the one grep in Gate 1c.
- Scoreboard 777 cards / 0 stored problems / distribution / newest card (2026-11-21): Gate 1a command with `--db origin/data --git ~/Desktop/TTSCardMaker`.
- Scoreboard 0 re-validation / 3 residual-gap / 21 empty (2026-11-21): Gate 1e command (fork venv; without a config.py import `stats_db` from `commands.card_models`, the facade needs one).
- Goldens 3/3 byte-equal: Gate 1d command. Per-card golden output:
  `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/parse_one.py <psd>` on each
  of the three golden paths.
- Lich King and Warcraftian Hunter traces: the two gap_trace commands in Phase 2.
- Crystal Bits / Silithid blank-layer evidence:
  `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/dump_psd_layers.py <psd> --text | grep -B1 "TEXT:"`
- Lich King bboxes used in option 3 — Ability layer (23, 1773, 1176, 2285), inline undead icon
  (734, 2239, 808, 2299):
  `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/dump_psd_layers.py "$HOME/Desktop/TTSCardMaker/Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd" | grep -i "ability\|undead"`
- Mismatch-validator history:
  `git show fed8a83 -- commands/psd_analyzer.py | grep -B4 -A10 MISMATCH` (added) and
  `git show 081b1fd -- commands/psd_analyzer.py | grep -B2 -A8 MISMATCH` (removed).
- Incident commits (3bbaa2b, d0bb28c, dd800bc, f7c915c, cca0aaf/eb9aa84):
  `git log --oneline -1 <hash>` then read the diff, never just the message.
- Manual-entry semantics: website edits only since 2026-10-25 (`grep -c "update_metadata" main.py`: 0)
- `/update_stats` operating rule (GitHub only since 2026-10-20; the archived local traversal is for
  sandbox sweeps): owned by autocroissant-run-and-operate §7.
- Font adoption count (0 of 813 PSDs on 2026-10-19) and the migration backlog (45 PSDs / 81
  smart-object icon layers): ttscardmaker-companion §5.

2026-10-21: main.py and card_models.py line numbers re-pointed (atomic pickle saves, 0.1 s queue tick); no parser change, gate 813 cards / 0 differences.

2026-10-21 (titles): `EXCESSIVE_STAT_EXCLUSIONS` deleted (goal paragraph, the count commands, the suspect table); the parser now also reads the printed title into `display_name` (PARSER_VERSION 2; the gate showed 157 + 2 intended differences).

2026-10-21 (review): goal paragraph says 18 hardcoded names; psd_analyzer.py citations +2 (`manual_metadata_entry` :169, its CardInfo :221); psd_parser.py citations re-pointed after the WX-78 title fix (a title that is part of the file name beside an image layer printing the rest reads as the file name); the gate shows 157 + 2.

2026-10-21 (S6/S7 gate): main.py, repo_traverser.py and help.py line numbers re-pointed after the /bake_cards block, the bake_lock in update_stats and the /bake_cards help entry; nothing else in this skill changed.

2026-10-21 (details): repo_traverser.py citations re-pointed by the old-to-new line map (+3 from :60, +4 from :367, +13 from :407, +16 from :513, +19 from :524: the `psd_details` attributes, the gather hook and the details load/save in update_stats); update_bot.py +1 from :24; global_config.py +1 from :11.

2026-10-22 (data build): `_psd_changed`, `_populate_types_from_local` and the force_update default's greps re-pointed to commands/card_data.py (the traverser's code moved there, uncompiled).

2026-10-23 (docs drift): ABILITY_EXCLUSIONS is 21 (e4e0a58 added the three WoW minions: a scoreboard row notes it as
registered debt), Gate 1c prints 21 and the cross-check `21`; a 2026-10-23 scoreboard row (818 | 0 | 1 | 21 | — | 20 |
10 | 3/3) with the Gate 1a/1b/1e expectations; the Option 4 row and the structural candidate's prediction (21 → 0;
re-validation stays 1); font adoption from `psd_details.json` (275 stoogedings PSDs; icons tokens 45 / mixed 230 /
images 470 / none 68); the Phase 2 worked example and Option 3's numbers moved to Nebulous Precipice (The Lich King
is a token card since TTSCardMaker 1c24dd48); psd_parser.py glossary lines re-pointed.

2026-10-25 (retire): /update_metadata retired (branch archive/discord-edits); the manual-entry row and paragraph point at the website.

2026-10-25 (step 10): the promotion step and the force_update citation follow the card data build (no pickles, no repo_traverser).

2026-11-01 (chapters): the residual-gap list says its four rule pages are not cards.

2026-11-09 (exclusions): ABILITY_EXCLUSIONS deleted (21 → 0; the guards' R3 waiver was its last reader, with no card
left to waive); goal paragraph, a 2026-11-09 scoreboard row, Gate 1c, the target table and the structural candidate.

2026-11-09 (round 8): a round-8 note under the scoreboard (lens dry for code) and the Types/-link wrong path.

2026-11-21 (wrap-1121): a 2026-11-21 scoreboard row (data e111f436: 777 cards, 0/0, 21 empty, 3 residual gaps, goldens
10/10) and the session's parser rules beside it; Gate 1c's grep finds nothing now. Checked at AC ea0db694, TC 0cb95c33.
