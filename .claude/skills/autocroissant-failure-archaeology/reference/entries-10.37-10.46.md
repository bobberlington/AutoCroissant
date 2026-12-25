# autocroissant-failure-archaeology: entries-10.37-10.46

Part of `autocroissant-failure-archaeology`; index and scope: `../SKILL.md`.

### 10.37 Five bot commands deleted: /volume, /set_ratio, /set_repo, /view_old_metadata, /frankenstein (owner, 2026-11-12)

- **Symptom**: the dead-code sweep (deadcode-1111) found commands nobody used since 10-29 or that could not work:
  /volume always refused (all playback is `FFmpegOpusAudio` since 366c8d9, so its `PCMVolumeTransformer` branch never
  ran); /set_ratio and /set_repo were lost on every restart, and /set_repo mixed another repo's pictures with
  TTSCardMaker's card data (the card data comes from the data branch whatever `card_repo.repository` says);
  /view_old_metadata duplicated `/query as_of` (same `_format_metadata`, archived cards, plus that day's picture);
  /frankenstein was the bot's only opencv-python user (123 MB on the jetson).
- **Decision**: owner, 2026-11-12 (G4): delete all five, /frankenstein entirely (not ported to PIL). With them went
  main.py's `card_list_names` and `card_names` autocompletes, utils' `url_to_cv2image`/`cv2discordfile`,
  opencv-python's pin, query_card's `DEFAULT_REPOSITORY` (now `CARD_REPO`), `populate_files`' repository switch and
  card_sync's "never a /set_repo tree" guard, and analytics' unused `ON_LOAD_ERROR` ("raise" was never set;
  `RUN_AS_CREATOR`, `ALLOW_POSITIONAL` and `FakeUser` stay as OJWikibot twin markers, 10-24 ruling).
- **Status**: deleted on work/asks-1112 (lane asks-1112); 42 commands. History: `git log -S slash_frankenstein`.

### 10.38 Forum votes counted refused steps as done (2026-11-16)

- **Symptom**: voting ended on 2 proposal posts, but neither was closed or locked.
- **Root cause**: the bot's role had no Manage Threads in the proposals forum; every tag or lock edit got 403 50001
  and the code recorded the refused part as done.
- **Evidence**: AC 0ac2f222 "Forum votes: tags and lock wait for Manage Threads", b00003c5 (review fixes); the jetson's
  forum_votes.json repaired with the bot stopped (backup forum_votes.json.bak-20261116).
- **Status**: fixed (tags and lock wait and are retried every pass); the owner gave Manage Threads server-wide on the
  bot's role. No startup check, admin alert or follow-up check (owner, 11-16: don't propose them).

### 10.39 The guards over a card maker's newer work (2026-11-11)

- **Symptom**: Croissant converted his own cards ("standardization", "killing auto croissant") while our lanes and
  the push guards did too; the guards rewrote his push.
- **Evidence**: TC 4047d03e (Card guards on push 78756b52, his "killing auto croissant"); TC 91142142 put his Tyler and
  Pizza back as he pushed them. CARD_GUARDS went to report at 23:50 and back on at 00:15 (2026-11-12) once he had
  finished; no per-author pause was built.
- **Status**: rule since: re-check each card's blob on origin/main right before a push and never overwrite newer
  Photoshop work (autocroissant-change-control non-negotiable 7). His cards may get minimal fixes like anyone's.

### 10.40 Preview presses found by check suites: reverted (2026-11-18)

- **Symptom**: after research3's actbake ship 3, every warm lane ended at its editor's next press ("a newer press
  named no lane"); all presses ran cold.
- **Root cause**: a new run's check suite reads displayTitle 'Card preview' about 2.6 s after the dispatch (the
  run-name is not evaluated yet; the full title at about 3.9 s), so the lane could not tell which press was its own.
- **Evidence**: AC 3df37d59, TC 84c976f5 (the reverts); the D22 probe after them: press 2 warm 8.43 s vs cold 24.67 s.
- **Status**: reverted; the lane finds presses by a commit status the website posts ('preview lane', 2026-11-18, no
  refs). Don't re-propose finding presses by check suites without a suite whose title names its request.

### 10.41 The TTS save read the data before its own run's (2026-11-19)

- **Symptom**: after a `cards=Grapes` dispatch the bot and the site said 'Grapes' but the TTS save kept 'GRAPES Grapes'
  (9 Nicknames).
- **Root cause**: the dispatch's Bake and save job cloned `data` 12 s before the same run's data commit 864851e5, so
  tts_save used the old names ("No changes"). Likely also held3's Tainted Lazarus dispatch.
- **Evidence**: run 44565900401; the fix-up Card sync 44580210620 -> TC 8043da0a (exactly the 9 Nicknames).
- **Status**: fixed: the save takes its run's data names and a newer data commit that moves names makes the save again
  (AC fccbfa96, TC 31cc6f7c).

### 10.42 Re-setting a character its font can't draw erases it (D15, 2026-11-16)

- **Symptom**: the owner's D15 sweep (stray-font ':' and '.' re-set to the card's ability font) landed on Jack-in-the-Box
  Zombie only (TC 7fc41858); on four cards the re-set erased the character, in Photoshop too.
- **Root cause**: Belisa plumilla manual's ':' is an empty glyph (Ancient Fuelweaver, Wickerbottom, Crock Pot);
  MechanicalFREE has no punctuation or digits (Holo Defense API). Gasoline's literal re-set to Cuphead Memphis (owner
  11-19) failed the same way (no '+' or '/' there, and a 7th line).
- **Evidence**: s1110/cardfix-1116-d15/ (session scratch, deleted 12-09); Gasoline variant E/B, TC f52f4a53 (those glyphs stay in
  stoogedings; 'Card-sweep: fonts').
- **Status**: the four cards stay as they are (owner 11-17). The owner's directed bake fix LANDED 2026-11-22 (x31, third
  build; AC 76b171cb + e56b259c, TC f5acb468, bc52b0da; ship d-actbake, AC 6db56432): a typed character the line's font
  can't draw, or draws empty, keeps the font the card prints it in (`psd_edit.glyph_fonts`; `MGP_FONT`, Myriad Pro, is
  only its last pick); psd_details VERSION 14 records each layer's `faces`. Rejected twice before (research round 51;
  x31 on 2026-11-21: a stray run's baseline shift and size stayed, Minecraft Panda's '∞' run). Owner 11-21 (~23:58):
  NiseSegaSonic's side effect (its own huge '"' glyph prints a typed curly quote like '2', Ability ~17% smaller)
  accepted.

### 10.43 Settled this session, and what stays open (2026-11-10..21)

- **Owner rulings (don't re-propose)**: the 152-card Strong-type text redraw (parity only, 11-13); the guards keep
  rewriting link paths (D17; r9-0 stays rejected); comp-bar cards at 0 keep the exact mock-up (reject 15, 11-21); Ze'mer's
  preview flower bits stay (D16); search never links 'die' / 'defeated' / 'kill' (D20, exact words); no startup check
  for forum permissions (10.38).
- **Research rejects**: of the rounds' 62 rejected ideas, 41 had a gain the reviewer confirmed; two judges sent 34 of
  them to one more try (7 dropped: x2, x3, x5, x7, x8, x11, x15) and 28 were rebuilt with the objection fixed, kept by a
  fresh skeptic and landed in wave 2 (2026-11-21). Not kept after the rebuild: x4 (Dr. Robotnik's Roboticizer
  apostrophe), x26 (rulebook icons blank in search results), x27 (10 KB verdicts break Card sync's jq merge), x30
  (focus after closeModal); x31 and x37 (a press before its dispatch answered) were built once more on 11-21 and landed
  2026-11-22 (10.42; x37 TC 34b497f8). The other 34 stay rejected, each
  with its reason in the session report (docs/Finished/session-2026-11-10-21/, research findings).
- **Not kept, numbers for next time**: r60-2, Card data's AWS warm-up: on AWS runners the first step to the venv check
  went 6.61 s -> 3.66 s (median +2.95 s, p=0.0006; 19 of 180 probes landed on AWS), Azure none (3.04 -> 3.22 s); it
  clears the 11-16 bar only on its narrowest reading. Branch deleted at wrap-up: its TC commit abb071f5 is in the
  wrap bundle s1110/bundles/tc-unlanded-1121.bundle (session scratch); the AC branch had no commits of its own.

### 10.44 Settled 2026-11-22

- **Photoshop 2023's JSX PNG exports "up to 55 levels off since 11-16"**: no fault. The 11-16 land agent diffed a raw
  export without the Display -> sRGB conversion; `saveAs(PNGSaveOptions)` always writes the document's values untagged,
  and Display-profile cards' repo PNGs are converted. Chris & Jordi: raw max 55, converted max 1, converted in
  Photoshop 0 px. No setting changed. Evidence: scratch/s1122/tasks/jsx-png/ (session scratch).
- **`taskpolicy -b`** made full suites 2:05 h with false timeout reds (E-cores busy with other sessions); the utility
  clamp since (owner 11-22).
- **research5's ship skips**: its accepted list matched agents' descriptive branch strings, so ships s2 and s3 said
  "nothing to ship" with 15+ verified commits per lane; shipped from snapshot branches (ship2, ship3). Rule: ship from
  git (research-methodology §7).
- **The 11-08 untrailered pushes**: all five posted "New art" (39 cards), the four Single-line batches too (321);
  nothing to undo.
- **The fork release was refused three times**; the third: a fix made before the owner's "Keep the 19-job matrix"
  (11-22 18:35) had cut the fork CI to one job; restored (fork e5915747). The newest owner ruling wins over a prepared
  fix. On 11-23 07:05 the owner chose 2 jobs, Linux + macOS on Python 3.14 (fork bb8c62fc).
- **Research rejects**: actbake x0 (Spur's second paragraph one space right) and x1 (same-length edits preview smaller)
  not kept on retry; cards x8 (r8-3, PSD_DIRTY_VERIFY only in the edit tests) dropped by both judges (owner G3). The
  fork lane's two rejects (Perspective Warp + Mosaic; a warpCustom from a file of another size) landed reworked.

### 10.45 The Bloons' ninja stars (2026-11-26)

- **Symptom**: the owner saw every Bloon minion (PoD01Red_Bloon .. PoD12BAD) show gold stars instead of ninja stars.
- **Root cause**: the 11-07 big pass (TC d4f2b911, batch 3/17; Prince of Darkness in dddef197) linked header pictures to
  Types/ by NAME alone in star and type rows (TypesIndex.match: `if named and rows: return REDRAW, named[0]`, before
  any look). The Bloons' star layers were named 'star' (file 'star.png') but held a 512 px ninja star, so they became
  Types/Stars/star.png and were redrawn gold. Bytes and ink missed: Types/Stars/Ninja Star.png is the same art at
  147x150. The guards run the same match on every push, so a hand restore would have been undone.
- **Evidence**: audit of every automated pass since 11-07 (3171 pairs, 914 relinks; scratch s1126/audit/work/
  relinks.json): row name matches at look distance <= 14 were the same icon (older Wind, Equip, Fragile Equip, Crystal
  Star); the only far ones were the ninja stars (distance 69, nearest Ninja Star.png at 1), 13 cards.
- **Status**: fixed in AC (Links: a row name needs a close look): a name counts only with a look within LOOK_NAMED,
  else the closest-look Types file or the picture kept as its own file; name alone only when either side has no look.
  Test: test_psd_links.py::test_row_name_needs_a_close_look. The 13 cards were left as they are (owner 11-26).

### 10.46 Newer Photoshop crashed on cards without text layout (2026-12-01/02)

- **Symptom**: a developer's Photoshop (26.5-28.0, Windows; newer than our 2023) crashed opening 7 Kirby cards
  (Computer Virus, Dark Matter Swordsman, Fatty Whale, Final Dark Mind Eye, Holo Defense API, Butterfly, Crowned
  Magolor) since TC 11e932ec (the `Card-sweep: strikes` sweep). Our Photoshop 2023 opened them.
- **Root cause**: the fork's `text_edit.drop_strikes` (every story edit, TypeLayer redraw, AC `recolour`) deleted the
  Txt2 story view's strikes (key 2: Photoshop's laid-out glyphs; stale strikes make 2023 draw the old layout, research
  r1-3) but left its lines per paragraph (key 1). Photoshop 2025+ crashes at open on key 1 without key 2.
  Not netverk (Photoshop 2020) and not paragraph feature 29.
- **Evidence**: the developer opened Fatty Whale variants (12-02): A as 11e932ec left it crashes; B (keys 1 and 2
  gone), C (strikes an empty list) and D (no Txt2) open. A's point-text stories (no key 1, no strikes) were the same
  as B's. Round 2: Ice Staff (Txt2 v16), Tainted Lazarus (v14) and Computer Virus (v7, 24 stories) in form B all open.
  Photoshop 2023 gate: 14 cards, original/old/new forms render the same (render dither only); its save restores the
  strikes. D works but leaves the file in legacy text mode (13k px differ); dropping the whole view makes 2023 refuse it.
- **Status**: fixed in the fork (c5e1ebfe, tag `cards-20261202`, AC 640445a6): `drop_strikes` deletes keys 1 and 2,
  and key 1 already left without strikes. Tests: `test_drop_strikes_takes_lines_left_without_strikes`,
  `test_a_story_edit_drops_the_layout`. The 198 PSDs the old form had reached were re-saved in Photoshop 2023 first
  (TC 28e4eb31, fc661648, f138057b, b0cc4dcd, b051c9cc, 00bf65da). That re-save rewrites Txt2 to version 7: 25 cards
  lost newer-Photoshop feature 91 values (owner: leave them). Never restore keys 1 without 2, and don't swap the
  form for C or D.

