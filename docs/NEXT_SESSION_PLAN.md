# Session plan

Questions: open (`/unattended` holds them, `/q` asks what waits).

What is open, and nothing else. Rules: `CLAUDE.md` and the change-control skill's `reference/standing-rules.md`. What was ruled
out: `RULED_OUT.md`. What happened: `Finished/session-<date>/README.md` (newest: 2026-12-28, which ran into the 29th).

## Start

`git pull --ff-only` in both checkouts, then take the first open item of the Order. Read a
topic file when its subject comes up, not before.

## Order

1. **Research rounds** ("more small improvements", owner 12-29), about 8 per lane, a ship every 4 (owner 11-21, 11-23: no budget question). Lanes: `actbake` (Actions, bake,
   previews, PNG export, the mock-up) and `cards` (parser and card data, TTS, the website, the bot's queries, the tests). The
   fork lane only if the owner asks. How: the research-methodology skill, "Research rounds".
2. **Finish what the rounds found**: every waiting idea built; each real-gain reject one more try (two judges first). All of it lands
   before the wrap-up.
3. **The open tasks below**, beside the rounds where their ground doesn't clash.

- Seeds from the 11-22 notes: the first maker guarded push after TC cbd4bb1d (see Waiting on events); x3's website
  half (the editor's series "PSD value" vs what a revert restores; x3's parser half landed); two linked-picture
  updates Card sync still refuses with the "could not draw it again" note (Retro Kirby's Mosaic at 2x above the canvas:
  needs a Photoshop oracle; warps under a trim: Elemental World x2, Mol D Truffy; fork lane only if the owner asks).

## Open tasks

- [ ] **CardBrowser** v0.1.2: quiet (owner 11-22); the owner tells the makers; Linux only if a maker asks.
- [ ] After a save change: copy main's save into the TTS Saves folder.

### Follow-ups from 11-22

- [ ] The two load-flaky guards tests (Standing rules, Tests): `test_the_checks_reports_come_once_that_job_ends` waits
      for a non-empty checks.result; `test_the_bot_clone_and_records_run_here`'s 15 s clone wait.
- [ ] The guards read `requirements-cards.txt` through the API at ref main, apart from the bot clone: a race at a pin
      change (there before 11-22).
- [ ] Fork-r9-4 kept setup.py's `use_limited_api` on 3.13+ (deliberate, the build identical).
- [ ] r8-2's mock-up on Martlet Prime: the larger line runs close to or just over its space (the skeptic: no blocker).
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

### From 12-28 and 12-29

- [ ] A bake that lands after a guards' landing builds the site three times for one commit (b303c57e: runs 52465109012 cancelled, 52465138771,
      52465277386): harmless, about a minute of Actions.
- [ ] A Card sync run bakes at most 40 cards; a bigger batch takes several runs by itself (116 cards: three runs, 9 minutes).
- [ ] The rulebook editor: closing a chapter during its publish is fixed but has no test of its own (the ban list's twin has).
- [ ] The mock-up of a one-line Ability (`pointFit`) prints the bake's size on 681 of 703 test edits, one step (6%) off on the rest, where a pixel
      or two decides; 184 of 203 with lines added or icons changed (77 before). Poorly Drawn Cabbage's text has no size in its record and is drawn the old way.
- [ ] Words typed beside a coloured word: the mock-up is still off the bake on 1,031 of 62,800 measured edits (live before: 2,751). Most of the
      rest needs blank runs in the record (psd_details VERSION 16, every card read again).
- [ ] The changelog's "new art" for a card redrawn in the push that also changes its data (actbake2-r6-0): no bar tells a redraw from a
      re-export; needs another signal than the share of moved pixels.
- [ ] `history-day: No such file or directory` in 81 Card sync logs (a background step, no harm seen).

### Older items

- [ ] Fork, low priority: a tracking change breaks kerning (Quick Slash, Ominous Red Circle), tracked badge ligatures,
      Photoshop's underline box (Golden Metronome).

## Waiting on events

Checked 2026-12-28 against every run since 11-23 (evidence: the session report). Still to come:

- [ ] **The Steam token's first renewal**: from 2027-05-25 (expiry 2027-06-24) a run renews it and saves it with
      `WORKSHOP_SECRETS_TOKEN` ("login token renewed until ... and saved" in the steam step).
- [ ] The next guarded push of a PSD with an embedded star/type picture named unlike its look (AC 74d08d09): it links the look's
      Types file or keeps the picture.
- [ ] **The first real Preview press since 11-19**: the preview reads at the commit, x20's 250 ms hand-over, x34's caption, x37 (the tab
      in front checks), r5-1 (the blob post takes about 0.4 s: read the lane log).
- [ ] Website edits that bake (the plain case is proven, 46164993342): the first live `+ability`; x33 (a moved effect-layer line keeps
      its look); Mosling, Moose Goose and Wickerbottom title copies on their arc; Tainted Jacob's parity; r40-1 (a stars edit that undoes a
      shrink).
- [ ] The next website edit published from the site itself: its picture live in the push's own runs (actbake r3-1, modelled 59-113 s).
- [ ] The next hand-picked TTS card whose stars change: it moves to its version's pile of the new stars (actbake2 r8-0).
- [ ] The next named-cards Card sync dispatch: its site build and Card checks start with its data job.
- [ ] A `--baked` save that takes a new name.
- [ ] The first real change of a linked file on a card the fork releases made redrawable (`cards-20261122`, Burly Bomb's Reduce Noise in
      `cards-20261123`), and the first one a card's PNG can't follow (a `refused` key in `db/links.json`, a hand flag, "Linked redraw" 0
      due on the next run).

## Owner

- [ ] Check `MDW/Templates/Raid_Boss_Template.psd` (from 11-06; 20-cell split bars, 0-40). Raid bosses (6+ stars) have
      no stat limit.
- [ ] Beholster's copied ability: tell Croissant (it prints The Puppet's Ability word for word; owner 11-22: left
      for Croissant).
- [ ] Choices made unattended on 11-22/23, for a later look: the report's section "Conservative choices".

## Open owner decisions

None. (The rules questions of 12-28 and 12-29 are all answered: the rules skill's `answering-and-gaps.md`.)

## Owner checks (nothing is blocked on them)

- `pacman.psd` and `pacman.png` stay in TTSCardMaker's top folder (type `unknown` on the site) until Croissant finishes the card (owner 12-28).
- [ ] Load Workshop item 2202286126 in TTS once (first CI upload 11-26 04:38; save name `auto_update`; restart Steam and
      TTS if it shows the old copy).

- [ ] The ring badges on real cards: the website, the TTS save and the rulebook PDF; deep starts; the one-colour
      version under overlays.
- [ ] Tabletop Simulator 2.0: 18 points to look at in the game (`Finished/session-2026-12-28/tts-2.0.txt`); nothing of ours ran in it yet.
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
| `CARD_CREATOR.md` | In-browser card creator: designed, parked (owner 11-10, again 12-29) |
| `SIMULATOR.md` | Simulator against the AI or by the numbers: designed, parked (owner 11-10, again 12-29); the rules that blocked it are settled |
| `TTS_CARD_FORMS.md` | Stage 0 passed; parked (owner 11-13) |
| `CARD_TIMELINE.md` | Built and live 11-17; closed 11-21 (owner: no more timelines work); tools on `archive/card-timelines` |
