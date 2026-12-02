# Session 2026-12-01/02

One owner ask: why a developer's newer Photoshop crashed opening 7 Kirby cards after TC 11e932ec, then the fix and
its root cause (Archaeology 10.46; memories `dev-photoshop-2020-strikes`, `owner-decisions-2026-12-01`).

## 1. The crash

| What | Where | Notes |
|---|---|---|
| Symptom | Computer Virus, Dark Matter Swordsman, Fatty Whale, Final Dark Mind Eye, Holo Defense API, Butterfly, Crowned Magolor | A developer's Photoshop 26.5-28.0 (Windows) crashed at open since TC 11e932ec (`Card-sweep: strikes`); our Photoshop 2023 opened them. Not netverk (Photoshop 2020, didn't touch them). |
| Cause | fork `text_edit.drop_strikes` | It deleted a Txt2 story's strikes (Photoshop's laid-out glyphs; stale ones make 2023 draw the old layout) but left its lines per paragraph (view key 1). Photoshop 2025+ crashes on key 1 without strikes. |
| Proof | the developer, 2 rounds | Fatty Whale A (as 11e932ec) crashes; B (keys 1 and 2 gone), C (empty strikes) and D (no Txt2) open. Round 2 in form B: Ice Staff (Txt2 v16), Tainted Lazarus (v14), Computer Virus (v7, 24 stories) all open. |

## 2. What landed

| What | Where | Notes |
|---|---|---|
| Re-saves | TC 28e4eb31, fc661648, f138057b, b0cc4dcd, b051c9cc, 00bf65da (`Card-sweep: strikes`) | Every PSD the old form had reached (196 cards, the status template, pacman.psd), re-saved in Photoshop 2023 with Maximize Compatibility off (it stays Never, owner), links repaired, XMP ingredients stripped. Guards dry runs silent; all runs green. A 2023 save rewrites Txt2 to v7: 25 cards lost newer-Photoshop feature 91 values (owner: leave them). |
| Root fix | fork c5e1ebfe, tag `cards-20261202`; AC 640445a6 (pin, skills, `recolour` docstring) | `drop_strikes` deletes keys 1 and 2, and key 1 already left without strikes (owner: a cache-free form, tested by the developer). Every story edit, TypeLayer redraw and AC `recolour` goes through it. No jetson deploy (card tooling only). |
| Gate | Photoshop 2023, 14 cards (5 Txt2 v14, 5 v16, 4 Kirby v7) as original/old/new | All 42 open; 9 pixel-identical, 5 within 1-2 levels across the whole card (the original too: render dither); Photoshop's save restores every story's strikes. |
| Tests | fork: 8609 passed on this Mac, CI Linux green; AC: 1350 passed | Fork CI run 46858658695's macOS job never got a GitHub runner (3 tries, 0 steps), so the run shows failed. |
| Scan | TC main 00bf65da, 1082 .psd/.psb | No story without strikes is left (nothing to sweep). 765 files at Txt2 v7, 64 at v14, 54 at v16. |

## Owner rulings (memory `owner-decisions-2026-12-01`)

- Root fix: a cache-free form the newer Photoshop accepts, tested by the developer on files we send (not the fork
  writing the cache, not a Photoshop re-save step).
- Meanwhile re-save newly affected cards (no longer needed: the fix is in).
- The 25 cards that lost feature 91: leave them.
- Photoshop's Maximize Compatibility stays Never.

## Cleanup

Scratch `s1201` 53 MB -> 1 MB (kept: scripts and scan records); Photoshop copies in `~/std-work-1107` removed; the
developer's test zips gone from the Desktop. The TC clone's packs from this session hold no duplicates (dedup dry
run); a pack of 11-05's kind from 12-01 was deduped then (3.8 GB). No branches, worktrees or processes left. The
Desktop TC checkout stays at 93e5892f (since 11-23; a blobless clone: a fast-forward fetches the changed pictures).
