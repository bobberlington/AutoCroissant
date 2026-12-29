# Waiting-on-events evidence, gathered 2026-12-28 (read-only)
Plan lines: /Volumes/Work/AutoCroissant/docs/NEXT_SESSION_PLAN.md:110-131. Lines 114-130 were committed ee792ff8 2026-11-23 15:02Z (126 is older).
Sources: all 430 TTSCardMaker runs since 11-23; 349 logs read (all but Card browser and skipped runs); Actions logs carry no step names ("UNKNOWN STEP").

## Steam token renewal: not yet
- "login token expires 2027-06-24 (200 days)" (steam step, latest); no "renewed until" line. Due from 2027-05-25.

## Txt2 after AC 640445a6 (12-02 10:14Z): events happened; Photoshop opening not checked
- Website bakes 46997099461 (12-02, d90240d8 -> 1c8fd1bd: Bone's Loans, Stalwart Shell) and 47582833865 (12-05, a83c4b4c -> d9d0a30c: Sacred Heart, The Ringed City). No Card guards run after 12-02 04:13Z.
- builder AutoCroissant@edafcefc pins cards-20261202.
- psd-tools (venv ac-py314-fork, cards-20261202) on the 4 PSDs at HEAD: the edited Ability story has no view key 1 or 2. Each card's untouched Name story has key 2 (strikes) without key 1, not the crash form of 10.46.

## Embedded star/type picture named unlike its look (AC 74d08d09): no case shown
- Guard push runs after it: 45931640824, 46100923094, 46159367245, 46365092534, 46803116673, 46808306610 (also the 12-01/02 text-layout sweeps).
- "Converted 15 PSDs; linked files: 10 writes" (45931640824); the files added are art, no Types file.
- Star/icon smart objects in the pushed cards at HEAD are all external (linked), e.g. Ninja Star.png, star.png, Dst Star.png, Computer_Virus - pixel-star.png.
- Cannot tell what was embedded as pushed: every pushed PSD blob is missing from the blobless clone (not fetched).

## First maker guarded push after TC cbd4bb1d: happened, 45511631250 (11-24, 4bc8b130, "3 PNGs re-exported")
first_push_check.sh (only gh reads) printed, exit 0:
    run 45511631250: push completed success attempt 1 head 4bc8b130
      job check/checks/finish: success; caches: skipped
      check / Land, Landed, Checks' reports start, Comment on the commit, Follow up, Told already, Tell Discord: success
      comments with the told mark: 1
    first push run OK (Tell Discord: success)
Early save (Card sync 45511631298):
- "This run's data commit came before the guards' Decided: the TTS save alone is on main as 41aadd9a (13 s into the wait)."
- "...lands fixes: the save went first (41aadd9a); the Card sync run it starts bakes and re-pins after the landing"
- Land: ab0ae687's parent is 41aadd9a (it landed on top). No "retry" line in the check job.
- Follow-up 45511699997: "landed ab0ae687 on main after 2 s"; commit 321ded8d "TTS save: 27 links pinned, 3 cards added".
- The "one extra post": NOT confirmed; no log line found for it.
- Odd: 45511699997 "##[warning]data push failed (try 1)".
Kept push lane: 45555894195 (11-25) "lands fixes that keep every card picture: this lane saves the TTS save now"; also 45703565698, 45709271319, 46100922922, 46159367465, 46365092491.
Longest check job seen since: about 81 s of log span (45931640824).

## Preview press since 11-19: none
- gh run list -w card-preview.yml --created >= 2026-11-19T06:00Z: 0 runs (last: 44465707817, 11-19 05:31Z, a probe).

## Website edit that bakes: happened
- 46164993342 (11-28, 93f0ce27, "## Baked (18)", commit 5ff47598 "20 cards baked"), 46166102324 (11-28, Charge), 46997099461, 47582833865.
- One Card sync each: data job, Bake and save, "Card data after the bake" (one data commit), "Nothing left: no chain."
- Stars edits: "John Ward stars 3 -> 4 ... stars: rows of two"; "Steady Body stars 1 -> 2"; "Cursed Idol stars 1 -> 2 ... a column". No sign any undid a shrink (r40-1).
- No "+ability" bake; no Mosling, Moose Goose, Wickerbottom or Tainted Jacob in the baked lists; no line about a moved effect-layer line (x33).
- "20 cards" vs 18 edits: probably the two moved cards counted twice (guess).

## Named-cards Card sync dispatch: none
- 12 Card sync workflow_dispatch runs since the plan line; no Gate line "dispatched with cards:" in any log (only "dispatched" / "dispatched with force").

## Runner Python patch: happened, 3.14.10 -> 3.14.11, first 50061341228 (12-17 13:14Z, schedule)
- "Cache not found for input keys: ...py3.14.11-ox10.2.1"
- "Cache hit for restore-key: ...py3.14.10-ox10.2.1"
- venv.full.install outcome=skipped, setup-uv skipped (re-pointed, not rebuilt)
- "Cache saved with key: ...py3.14.11-ox10.2.1" (venv.full 9 s)
- The same run's Card data job was still on a 3.14.10 image.

## Rulebook PDF
a) zip 404: happened once, 45138252744 (11-23 08:24Z, BEFORE the plan line's commit 15:02Z):
   "github-pages-a1 (artifact 14800014354) listed after 15.1 s"; "curl: (22) ... error: 404"; "site run 45138253006's artifact 14800014354 served"; "45 pages, as they were (key fc535598 kept; the push's build)". None later.
b) TTS pages' text changed: 45146904961 (11-23 09:25Z, 876f5b70) and 45191599220 (11-23 14:11Z, daca7927), both also before 15:02Z:
   "the push's build did not decide (a page changed); left as it is." then "45 pages, 9 pages changed" (1 in the second); "Card sync: rulebook PDF printed". None later.
c) --baked save taking a new name: none. All 17 "data <sha>:" lines say "the same names"; all 38 "TTS names this data commit moves: 0".

## Linked file change on a redrawable card: none
- git log --since=2026-11-23 --no-renames --diff-filter=M -- MDW/Linked: empty (only adds/deletes).
- All 38 "## Linked redraw": "0 PSDs drawn again (none due at ...)"; no "could not draw it again".

## Runs not success/skipped (all cancelled; 0 failures)
| id | workflow | date (UTC) | where | first error line |
|---|---|---|---|---|
| 45511678843 | Card browser | 11-24 23:38 | build | Canceling since a higher priority waiting request for pages-build exists |
| 45930969184 | Workshop | 11-27 02:53 | wait / Run sleep 600 | ... for workshop-wait exists |
| 46166111361 | Card browser | 11-28 16:37 | build | ... for pages-build exists |
| 46822360881 | Workshop | 12-02 06:08 | wait / Run sleep 600 | ... for workshop-wait exists |
| 46997114077 | Card browser | 12-02 23:43 | build | ... for pages-build exists |

## Odd lines inside green runs
- data push failed (try 1): 45511699997, 45709316087, 46828809977.
- 50389001467 (12-18): card repo fetch failed or took 25 s, and carddata clone took 15 s: both checked out instead.
- Rulebook "Chrome did not answer Target.createTarget in 15s: Chrome started again": 45133398715, 46808389560.
- 'history-day: No such file or directory' (card-sync.yml background step) in 81 logs, e.g. 45178804030, 52169193754.

## Non-AutoCroissant commits on main since 11-23, with their runs
- 792aaf85 2026-12-25 MichaelJSr: Search: timing words find their tags, auto equip finds auto-equip, OS alone is a word -- Card browser 51768902773; 
- a83c4b4c 2026-12-05 hdckighfkvhvgmk: if you don't like it, you shouldn't have abstained :) -- Card browser 47582833888; Card sync 47582833865; 
- d90240d8 2026-12-02 hdckighfkvhvgmk: Stalwart and Loans change -- Card browser 46997099776; Card sync 46997099461; 
- 00bf65da 2026-12-01 MichaelJSr: pacman: text layouts back for newer Photoshop -- Card browser 46828809925; Card guards 46828809957; Card sync 46828809977; 
- b051c9cc 2026-12-01 MichaelJSr: Status effect template: text layouts back for newer Photoshop -- Card browser 46828782526; Card guards 46828782581; Card sync 46828782568; 
- b0cc4dcd 2026-12-01 MichaelJSr: Cards: text layouts back for newer Photoshop (Items, Field, N.M.E, 54) -- Card browser 46823173039; Card guards 46823172995; Card sync 46823173005; 
- f138057b 2026-12-01 MichaelJSr: Cards: text layouts back for newer Photoshop (Creatures, 52) -- Card guards 46822197456; Card browser 46822197605; Card sync 46822197670; 
- fc661648 2026-12-01 MichaelJSr: Cards: text layouts back for newer Photoshop (Auxiliary, 84) -- Card browser 46821735428; Card guards 46821735487; Card sync 46821735427; 
- 28e4eb31 2026-12-01 MichaelJSr: Cards: text layouts back for newer Photoshop (Kirby, 6) -- Card browser 46818629831; Card guards 46818629967; Card sync 46818629943; 
- 3eea7f52 2026-12-02 netverk: CVirus - Labels that say 'Wizard' now say Magician -- Card browser 46808306708; Card guards 46808306610; Card sync 46808306561; 
- c8e71513 2026-12-02 netverk: Computer Virus Appears - 3rd Revision -- Card browser 46803116623; Card guards 46803116673; Card sync 46803116631; 
- 8ff1c80a 2026-11-29 Croissant: ice staff -- Card browser 46365092528; Card guards 46365092534; Card sync 46365092491; 
- 516206c0 2026-11-28 hdckighfkvhvgmk: charge clarification based on ruling -- Card browser 46166102351; Card sync 46166102324; 
- 93f0ce27 2026-11-28 hdckighfkvhvgmk: Website edits: 18 changes -- Card browser 46164993283; Card sync 46164993342; 
- a79a8e70 2026-11-28 hdckighfkvhvgmk: Elwynn forest -- Card browser 46159367260; Card guards 46159367245; Card sync 46159367465; 
- 168d397e 2026-11-27 Croissant: stuff -- Card browser 46100922931; Card guards 46100923094; Card sync 46100922922; 
- 76c1be77 2026-11-26 Croissant: bloons -- Card browser 45931640877; Card guards 45931640824; Card sync 45931640785; 
- 779aefdd 2026-11-26 MichaelJSr: Workshop: the TTS save onto its Steam item after Card sync -- no push run
- f588cae5 2026-11-26 hdckighfkvhvgmk: You are going down you sputnik update -- Card browser 45785481626; Card guards 45785481637; Card sync 45785482072; 
- a1d4e072 2026-11-26 netverk: a few more art sources -- Card browser 45743494886; Card sync 45743494892; 
- b47b2d85 2026-11-25 Croissant: Supreme Jehoul art change -- Card browser 45709271332; Card sync 45709271319; Card guards 45709271530; 
- 585fad13 2026-11-25 Croissant: mach grubba new art -- Card browser 45703565783; Card guards 45703565619; Card sync 45703565698; 
- b9040059 2026-11-25 netverk: the image source for the updated trick room card -- Card browser 45556511856; Card sync 45556511707; 
- c020f417 2026-11-25 netverk: Trick Room Card Art Revision -- Card browser 45555894172; Card guards 45555894213; Card sync 45555894195; 
- c4866968 2026-11-24 Croissant: Merge branch 'main' of ssh://github.com/MichaelJSr/TTSCardMaker -- Card browser 45512513972; Card guards 45512514045; Card sync 45512514181; 
- a3d1de9f 2026-11-24 Croissant: font -- no push run
- 4bc8b130 2026-11-24 Croissant: some updates -- Card guards 45511631250; Card sync 45511631298; Card browser 45511631519; 
