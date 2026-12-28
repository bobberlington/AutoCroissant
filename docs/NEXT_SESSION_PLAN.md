# Session plan

Questions: open (`/unattended` holds them, `/q` asks what waits).

What is open, and nothing else. Rules: `CLAUDE.md` and the change-control skill's `reference/standing-rules.md`. What was ruled
out: `RULED_OUT.md`. What happened: `Finished/session-<date>/README.md` (newest: 2026-12-28).

## Start

`git pull --ff-only` in both checkouts (TTSCardMaker with `GIT_NO_LAZY_FETCH=1`), then take the first open item of the Order. Read a
topic file when its subject comes up, not before.

## Order

1. **Research rounds**, about 8 per lane, a ship every 4 (owner 11-21, 11-23: no budget question). Lanes: `actbake` (Actions, bake,
   previews, PNG export, the mock-up) and `cards` (parser and card data, TTS, the website, the bot's queries, the tests). The
   fork lane only if the owner asks. How: the research-methodology skill, "Research rounds".
2. **Finish what the rounds found**: every waiting idea built; each real-gain reject one more try (two judges first). All of it lands
   before the wrap-up.
3. **The open tasks below**, beside the rounds where their ground doesn't clash.

- Seeds from the 11-22 notes: the first maker guarded push after TC cbd4bb1d (see Waiting on events); x3's website
  half (the editor's series "PSD value" vs what a revert restores; x3's parser half landed); the text-colour
  boundaries where the bake and the mock-up still differ (Chris & Jordi, Pix, Grimmchild; report, Watch items); two
  linked-picture updates Card sync still refuses with the "could not draw it again" note (Retro Kirby's Mosaic at 2x
  above the canvas: needs a Photoshop oracle; warps under a trim: Elemental World x2, Mol D Truffy; fork lane only if
  the owner asks).

## Open tasks

- [ ] **D24**: the stoogedings build number in the font's name at the next real font build (owner 11-22: no build just for it).
- [ ] **CardBrowser** v0.1.2: quiet (owner 11-22); the owner tells the makers; Linux only if a maker asks.
- [ ] After a save change: copy main's save into the TTS Saves folder.

### Follow-ups from 11-22

- [ ] The two load-flaky guards tests (Standing rules, Tests): `test_the_checks_reports_come_once_that_job_ends` waits
      for a non-empty checks.result; `test_the_bot_clone_and_records_run_here`'s 15 s clone wait.
- [ ] The guards read `requirements-cards.txt` through the API at ref main, apart from the bot clone: a race at a pin
      change (there before 11-22).
- [ ] Fork-r9-4 kept setup.py's `use_limited_api` on 3.13+ (deliberate, the build identical).
- [ ] r8-2's mock-up on Martlet Prime: the larger line runs close to or just over its space (the skeptic: no blocker).
- [ ] Text colours at a boundary, the bake vs the mock-up (on main before actbake s3): Chris & Jordi 'DEF| lost' (bake
      #1b32bd, mock-up #4381f8), Pix 'Marked For Life| until' (wraps differently too), Grimmchild '+2 ATK| to parent'
      (bake pink, mock-up red).
- [ ] x3's limit: a new card in a folder whose cards share one series takes it even from a related game (1 of 302:
      Godskin Noble would get Dark Souls III); the editor's reset label shows the folder name lowercased.
- [ ] Rulebook search: 'alot' suggests 'slot'; a card's name there draws an unrelated "Did you mean" (Frog -> 'from').
      The renamed headings' old links (`#/rules/abilities/when-abilites-can-be-used`, `basic-abilites`) open the
      rulebook at its top (nothing linked them).

### Still open from 11-21

Closed 11-23 by cards s3: the phone title box (x0) and x25's Navigation API need (x1).

- [ ] x30's trade-off: a press right after a dialog closes, with no pointer move first, can be lost (~100 ms on a
      desktop); phones not measured.
- [ ] Fable fork r1-0's CPU parity nudge is untested on AVX-512 CPUs.
- [ ] x23's known limits (not regressions): its mock-up is worse on Mystery Gift, Warcraftian Mage and Papa Chip;
      Miracle Matter's stacked box 'Ice:'/'Fire:' can be cut at the card's left edge (as on main).
- [ ] Only if they show up: one API call per Quiet poll (if the token runs short); `MALLOC_ARENA_MAX` on the jetson (if
      memory pressure appears); 403s on the guards' reads.
- [ ] The type emojis' 3-line swap (bad3-2), only if type_emojis.py is touched.
- Revisit with their event: published deck buttons with the first public deck (wss-1); SEC-2's `pull_request` filter
  (`startswith`) if PR runs ever appear.

### Older items

- [ ] Fork, low priority: a tracking change breaks kerning (Quick Slash, Ominous Red Circle), tracked badge ligatures,
      Photoshop's underline box (Golden Metronome).

## Waiting on events

- [x] **The first automatic Workshop upload**: proven 11-27 (run 45931742919, `result=updated`); 47 automatic runs
      green to 12-10. If a save change ever goes un-uploaded (workflow_run may not fire for Card sync runs other
      workflows start), add `gh workflow run workshop.yml` to card-sync.yml's save points.
- [ ] **The Steam token's first renewal**: from 2027-05-25 (expiry 2027-06-24) a run renews it and saves it with
      `WORKSHOP_SECRETS_TOKEN` ("login token renewed until ... and saved" in the steam step).
- [ ] The next website text edit or guard redraw after AC 640445a6 (`cards-20261202`): the edited story keeps no Txt2
      view keys 1 or 2, and Photoshop 2025+ opens it (Archaeology 10.46).
- [ ] The next guarded push of a PSD with an embedded star/type picture named unlike its look (AC 74d08d09): it links
      the look's Types file or keeps the picture.

Proven 11-22: the delta-free Land, PNGs recompressed after Decided, the Follow-up window past Landed (runs
44839860535, 44839860345), x12's WebP encode (45082969963), the push-lane Rulebook PDF on its own artifact
(44987581999), psd_details VERSION 13 -> 14 -> 15 through gate G4.

- [ ] **The first maker guarded push after TC cbd4bb1d** (r4-0: Follow up and the post in the check job): run
      `~/Documents/Tools/wt/scratch/s1122/research5/actbake-1122-s1-prep/land/first_push_check.sh` (kept, like
      `scratch/s1122/tasks/jsx-png/`). If its guards re-export a PNG it also proves the early save (r60-1: Land
      retrying, the follow-up's re-pin, the early 'Card sync: TTS save updated' commit and its one extra post). The
      kept push lane needs a push whose fixes keep every picture. The check job's 60 min is far off (longest real push
      445 s).
- [ ] **The first real Preview press since 11-19**: the preview reads at the commit, x20's 250 ms hand-over, x34's
      caption, x37 (the tab in front checks), r5-1 (the blob post takes about 0.4 s: read the lane log).
- [ ] **The first website edit that bakes** (none since 11-19): one Card sync, not a second taking over the after-bake
      job; the first live `+ability` bake (12 of the 18 minions have room); x33 (a moved effect-layer line keeps its
      look); Mosling, Moose Goose and Wickerbottom title copies on their arc; Tainted Jacob's parity; r40-1 (a stars
      edit that undoes a shrink).
- [ ] The next named-cards Card sync dispatch: its site build and Card checks start with its data job.
- [ ] The next runner Python patch (still 3.14.10): the cached venv re-pointed, not rebuilt.
- [ ] Rulebook PDF: the next zip 404 (r5-0 asks again; the 404 hit run 45071425967 before it landed); the next push
      that changes the TTS pages' text (r6-1 ends the push's look); a `--baked` save that takes a new name.
- [ ] The first real change of a linked file on a card the fork releases made redrawable (`cards-20261122`, and
      Burly Bomb's Reduce Noise in `cards-20261123`): Card sync redraws it (no "could not draw it again" note).

## Owner

- [ ] Check `MDW/Templates/Raid_Boss_Template.psd` (from 11-06; 20-cell split bars, 0-40). Raid bosses (6+ stars) have
      no stat limit.
- [ ] Beholster's copied ability: tell Croissant (it prints The Puppet's Ability word for word; owner 11-22: left
      for Croissant).
- [ ] Choices made unattended on 11-22/23, for a later look: the report's section "Conservative choices".

## Open owner decisions

- [ ] **Fork: a missing `composite`** (left 11-23: answer 22 covered docs and docstrings only): `PSDImage.save()`
      still keeps the stored preview with a warning when `composite` can't be imported. Make it an error, now that
      `composite` is required?

## Owner checks (nothing is blocked on them)

- [ ] `pacman.psd` and `pacman.png` sit in TTSCardMaker's top folder (Croissant, 11-26), so the card's type is `unknown` on the
      site: which folder should it go in?
- [ ] Load Workshop item 2202286126 in TTS once (first CI upload 11-26 04:38; save name `auto_update`; restart Steam and
      TTS if it shows the old copy).

- [ ] The ring badges on real cards: the website, the TTS save and the rulebook PDF; deep starts; the one-colour
      version under overlays.
- [ ] TTS, first real-game checks (tested only in the Lua emulator): right-click Card details (in hand too; drag,
      A-/A+, Rules buttons incl. 11-22's Minions, Death, Attacking and The Field, "+ Name" spawns, deck buttons
      (The Beholster's too), Find a card (by an ability word too), the rulebook's Contents and search
      (section titles, status durations), hand zones following seats, turn markers, The Gates of Ahn'Qiraj's
      "+ Silithid", hover help on status effects, timing tags and types, any Lua error.
- [ ] Website, first real use: History "Revert to this version"; the rulebook (its look, TTS pages cut from it, the
      editor's cut marks); preview trash buttons; Mentions and Unused; the Morgue and the compare modes on a phone; a
      turned phone keeps your place (11-22). Safari never ran.
- [ ] Rulebook look-over: see-through pictures wrap text to their edges, pictures hang out of their panels, `out=` on
      Getting Started's Kirby; Make space between list items and lines.
- [ ] The website editor's drags (anchor grid, Make space, blank space, snapping, undo): report what feels off.
- [ ] Photoshop: Computer Virus' stat bars (beside the 1200 px canvas, x 1245-1982: no stat edit can show).
- Eventually, never blockers: Photoshop standardizing (one Name and one Ability layer per card, rulebook Header/Page
  Number layers; Mr Jawsum's name layer); the team's rulings draft; the team's split of Tainted Lazarus.

## Jetson

- [ ] **davey 0.2.0 held**: its DAVE API needs prepare/execute_transition, which discord.py 2.7.1 never calls (voice
      would break). Upgrade with a discord.py release that supports it.
- Notes: bot-only venv, no fork or Cython (11-11); Python 3.14.10 on both bots; Jellyfin keeps running (D25);
  ojwikibot enabled at boot; both units RestartSec=900; the units' ssh-agent drop-ins stay; smartd watches the NVMe;
  OJWikibot's `ojw-game-sync.{service,timer}` are OJWikibot's (never touch them). The jetson's autocroissant.service on
  disk changed 10-20 and was never daemon-reloaded (owner's call).

## Queue (`docs/Future/`)

| File | What is left |
|---|---|
| `CARD_CREATOR.md` | In-browser card creator: designed, not queued (owner 11-10: not yet) |
| `SIMULATOR.md` | Simulator against the AI or by the numbers: designed, not scheduled (owner 11-10: not yet) |
| `TTS_CARD_FORMS.md` | Stage 0 passed; parked (owner 11-13) |
| `CARD_TIMELINE.md` | Built and live 11-17; closed 11-21 (owner: no more timelines work); tools on `archive/card-timelines` |
