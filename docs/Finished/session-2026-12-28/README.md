# Session 2026-12-28 and 29: owner tasks 1 to 10, the rules questions, research rounds 1 to 8

From AC 30b9adbd, TC 792aaf85, jetson 4660bb34. The owner's list: 1 the plan, 2 the process after ModMG, 3 immunity search, 4 a terms index,
5 early proposal votes, 6 food on machines, 7 resources below 0, 8 graveyards and Tabletop Simulator 2.0, 9 the Stats 5 table, 10 (P).

## Landed

| What | Heads | Notes |
|---|---|---|
| Tasks 2 to 10 | AC 0e51f6c7 (16:16 PST), TC 50fce93d (16:16), jetson 0e51f6c7 | gate 1260 passed in 290 s; two Opus reviews (API credits empty until 2027-01-07): 2 blockers, both in the terms index, fixed before the push |
| Ten card edits | TC 5d3474ad (16:31), baked fec57b2c, save bff2c380 | (P) on Barry The Barrel, Pix, Po, Shield Master Pi, The Bull, Warcraftian Priest, Yin Yarn; Po and Shield Master Pi lose "until (ENDGT)"; "at full healing" on Doc, Masked Dedede, WX-78. Published pictures checked by eye; the save copied to the TTS Saves folder |
| Four rulings, two website-only values, points hover | TC 3966c658 (17:50) | gate 1260 |
| Ten rulings, 71 rulebook slips, 23 terms | TC 72dfba2e (19:16) | gate 1260; review 0 blockers |
| 65 rulings, 116 cards reworded, 6 terms | TC 82b6f277 (20:37), baked in three runs (40 cards a run) | gate 1260; two reviews, 0 blockers; 116 of 116 published pictures pixel-equal to the rehearsal on copies |
| gate.py waits for whole suites only; rules skill | AC e8832708 | pushed by `ship.py --help` by mistake, green and reviewed; ship.py now refuses arguments |
| Research rounds 1 to 4 (15 kept) | AC b9996efb, TC 812b49cb (22:06), jetson b9996efb | gate 1282; review 0 blockers, 4 minors fixed first. First Card sync on the new workflow: 94 s; Steam 144 s after the save (before: over 11 min) |
| Five rules, Dead Tainted Lazarus a minion card, Steady Body, 4 card fixes | AC 53c53f12, TC e71684e3 (22:30) | gate 1282; review 0 blockers; save, guards (links), bake landed in that order in 82 s |
| Research rounds 5 to 8 (14 kept), 11 rules, 3 terms (50) | AC 11645cf1, TC 779d5655 (01:14), jetson 11645cf1 | gate 1298; review 0 blockers |
| The four second tries (`rejected.md`), three editor fixes, the PSD library cards-20261229; text outlines whole on the bake, the mock-up and 11 cards | the push this report is in | whole suite and one review before it |

- **Process (2).** Measured first: the last session's context went from 22k to 188k tokens in 8 turns and passed 700k; every turn re-reads it. So: the plan 36 KB
  -> 10 KB (open work only), its rules to change-control's `standing-rules.md`, the noes to `docs/RULED_OUT.md`; `CLAUDE.md`; eight skills split (SKILL.md
  40-62 KB -> 3-8 KB, every line kept, checked by script); `scripts/gate.py` (whole suite, nearest tests first, a receipt, what the push owes), `scripts/ship.py`,
  `.claude/hooks/guard.py` (refuses what broke something before) and `session_box.py`; `/q`, `/unattended`; agents' effort pinned; a skeptic only where a mistake costs.
- **Immune to (3).** `immune:poison` and the sidebar filter: by type, by ability, and cards that give it. Left out: immunity to some sources only (Old Freddy).
- **Terms index (4).** `#/terms`, `site/Terms.json`; 18 starter terms, all showing the rulebook's own sections; 16 of them are on cards (217 cards in TTS).
- **Forum votes (5).** Over half of the Development role (9 members: 5), at the first pass after midnight Pacific; the results channel is #pending-updates, as for won votes.
- **Rulebook (6, 7, 9, 10).** Chapters 2, 4, 11, 14, 20, 23. The Stats 5 table 1.2em -> 2.05em.
- **Save (8).** Graveyards x 86.38 -> 83.64, the one at z +5.53 turned 90 -> 270; gap to the auxiliary mats 0.04 -> 2.78. The table map drew unstretched mats at
  half their width: fixed. The save's script is Global.lua byte for byte (no name rows, no pinned link): 2.0 asks hosts again when a script changes. Six new seats.
  `tts-2.0.txt`: 18 points read from the patch notes, nothing run in the game.
- **(P) (10).** Font BUILD 2 (version 1.002; D24 done as the version, never the name), one new badge.
- **Events (1).** `events.md`: five of the plan's waiting events had happened, all as expected.

## Conservative choices, for a later look

- (P) is red (forced) and time based, as (BOGT) is.
- "Move it to proposed" is the channel won votes already go to.
- Day 7 still counts everyone's votes; only the early end counts developers alone.
- "At full healing" is our wording on Doc, Masked Dedede and WX-78.

## Incidents

- `ship.py --help` pushed AC e8832708: the script took no arguments and ignored the one given. The content was green and reviewed. It now refuses any argument.
- gate.py waited for the agents' small test runs, and crashed when another project's test folder vanished while it looked: both fixed, both tested.
- `watch_runs.sh` called a run a failure that GitHub had replaced with a newer green one: fixed.
- Card checks were asked by printed names and matched only Pandora: the input takes file names.
- psd-tools' macOS job got no runner twice (as on 12-02); its whole suite ran on this Mac instead: 7,256 passed.

## Not checked

Nothing ran in Tabletop Simulator 2.0 or Photoshop. The newest editor and mock-up changes were measured in node and a headless browser, not seen in a signed-in one.
