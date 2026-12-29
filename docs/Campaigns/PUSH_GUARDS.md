# Push guards: stale PNGs and card standards, checked on every push (2026-10-22)

**Status:** designed and BUILT 2026-10-22 (section 16), the owner's three rulings of 2026-10-22 ~23:00 built (section 17),
the pixel-miss ruling of 2026-10-23 built (section 18, AutoCroissant `work/soft-parity-guards` on `work/push-guards`),
the owner's five decisions of 2026-10-24 built (section 20). **Live:** landed 2026-10-23, `CARD_GUARDS=on` since
2026-10-23 17:34, Python 3.14 and the environment `card-guards-quiet` since 2026-10-24. card-edits.yml and tts-save.yml,
named below, were retired at the 2026-10-24 cutover (Card sync does both). Open owner points: §15, §20.4. R8 (the Single-line Composer) is fixed unsaid since the owner's ruling of
2026-10-25 (AutoCroissant `work/composer`): only the bot commit's message names it; since work/clean (2026-10-25) it
always switches, box text that rewraps redrawn and its PNG re-exported through guard 1's export. Since work/clean too
the card check and the font check (card-check.yml and font-check.yml before) are steps of the guards' check job, each
still posting at once; a push's run in their own `checks` job beside it since 2026-11-07, so Card sync and the post wait
for neither (a dispatch keeps them in check: `all` reads its 813 PSDs once). Two guards in one TTSCardMaker Action, `card-guards.yml` ("Card guards"), run by three new bot modules. Dry run first: a dispatch defaults to `dry_run: true`, and the repo variable `CARD_GUARDS` (unset = off)
switches the push trigger on. Measured read-only on 2026-10-22 at TTSCardMaker origin/main 6e50c3ee (812 card PSDs) with the
psd-tools fork at `cards` da3b0f6d (round 5b + fix/txt2-sync, not tagged yet) and AutoCroissant work/integ-1022.

**The owner's decisions (2026-10-22).**
1. *Stale-PNG guard:* "only re-export a card's PNG if a push pushes the PSD without updating the PNG". A push that changes a card
   PSD but not its PNG, or adds a PSD with no PNG, gets the PNG made by the bot, gated, in one bot commit. When a gate refuses,
   no PNG is written and the refusal is reported.
2. *Standardization guard:* "fix the easy issues, then ping in the channel for the remaining issues (like we do for fonts)".
   The pushed PSDs are checked against the standards of `CARD_STANDARDIZATION_CAMPAIGN.md`. Only what the fork does safely, with
   gates, is fixed (in one bot commit). Everything else is reported in a commit comment and in **one Discord post per push** to
   the standards channel (secret `DISCORD_STANDARDS_WEBHOOK`), worded "<GitHub login> pushed <card> with these issues: ...",
   one line per card, **no role ping**. The stale-PNG guard's refusals go in the same post.

**The owner's rulings (2026-10-22 ~23:00), built in section 17.**
1. *The PNG is a fork render*, the same render the bake uses (`psd_edit.render_region` and `merge_png`, the card's ICC
   export mode by `icc_vote`, the fork pinned at `cards-20261023` as card-edits.yml), **not** Photoshop's stored composite.
   Gated as designed (the old PNG outside the PSD's changed layers, the bake's gates). A refusal is told on Discord and in
   the comment ("PNG not made: ...; export it in Photoshop"). The stored composite stays only as a cross-check that can
   refuse, never as the PNG's source.
2. *font-check.yml posts to the standards channel*: `DISCORD_STANDARDS_WEBHOOK` instead of `DISCORD_FONT_WEBHOOK`, its role
   ping and wording kept. Since 2026-10-23 card-check.yml posts there too, with no ping; `DISCORD_FONT_WEBHOOK` is deleted.
3. *The guard tells font issues (R7)* in its standards-channel post too. (Reversed 2026-10-24: font-check.yml alone
   reports missing fonts, section 20.)

**The owner's decisions (2026-10-24), built in section 20.**
1. *Every Action on Python 3.14*, card-sync in one environment; pyoxipng built from its sdist on the Actions' Linux x86_64.
2. *card-check.yml and font-check.yml install the fork* through requirements-cards.txt and the same wheel cache.
3. *Missing fonts are reported by font-check only*: the guard drops R7.
4. *A PSD saved without Maximize Compatibility (G2) is rendered anyway* under the bake's own gates; the post says "no
   stored image to cross-check" instead of refusing.
5. *The quiet window is a GitHub Environment wait timer* (`card-guards-quiet`, 25 minutes since P-1) on a post job; the check job
   ends at once, and Land sleeps to 30 minutes after the push.

**The owner's ruling (2026-10-23): R3 and R4's template layout dropped.** Where the Ability layer sits (inside the Text
group or not) and which layer holds the title (`Text/Name`, one named after the card or, since title-own-text, after its
own text) are the developers' freedom, and
the bake handles those layouts (2026-11-12, owner: the bake's rename of a title named after its own text deleted; the
parser still reads one). The ruling was first applied as dropping both rules whole (2ada357); R3 and R4 are back
for the real issues only (section 6.1), with their waivers and `card_guards.added()` (R4's new-card rules): a hidden
Ability layer with words the parser reads nowhere (an empty one, on a card with no ability, or until 2026-11-12 one laid
out again in visible pieces is not told), several visible Ability layers (the bake can't pick one), and a hidden or rasterized Name
layer the title can't be read from. Bringing them back was an unattended call during the release's finalize, **not an
owner ruling**: the owner confirms it, and R3's told list, before `CARD_GUARDS=report` (section 15).

**What the measurements changed in the design (section 2).** (The first two bullets argued for the composite as the PNG's
source; ruling 1 overrules them: the PNG is the fork's render, section 17. They stand as measurements.)
- **Photoshop's own composite.** Every card PSD stores the flattened image Photoshop saved ("Maximize Compatibility"): 812
  of 812 at origin/main. Converted the way the card was exported (work/r5-bot's ICC vote), it equals the official PNG
  within 2 levels on 753 cards and within the parity bar on 810. It is now the cross-check (5.2).
- **Replay on 34 real commits, with the PNG withheld.** The guard's PNG equals the author's own export within 2 levels on 30
  of the 31 Photoshop-saved cards; 9 are pixel-identical, and the worst differs by 4 levels. The cards include colour badges,
  gradients and smart filters, which the fork cannot always render. So the fork is only a referee: its full render costs 5-14
  CPU-seconds a card, against 0.3 s to read the composite.
- **Many stale-PNG pushes need no PNG at all.** The one stale push of 2026-10-22 changed 3 PSDs and 0 pixels (God Tamer,
  Bubble, 12_Reactions2), and 69 of the 115 PSDs still at a stale blob match their PNG (2.4). The guard compares the old and
  new composites before writing anything.
- **The fix-it bucket is small today.** At origin/main the only safe automatic fix that applies is the Txt2 story sync (6
  cards at `6e50c3ee`, all synced since: 0 at `b2168617`, R9 in section 6). Every other open issue changes pixels, so it is
  reported (section 6).

## 1. Goal and non-goals

**Goal.**
- Every card PNG on main shows its PSD as last pushed: a forgotten export is made for the author, and the guard says so when it
  can't make one.
- Every pushed card PSD is checked against the card standards. The safe fixes land after the author has gone quiet; the rest is
  told to the author once per push, in the standards channel.

**Non-goals.**
- No PSD or PNG write while an author may still be editing: the 30-minute quiet rule (`card_bake.RECENT`, campaign §5).
- No pixel-changing fix, ever, without a new owner decision (§5 "Pixel-changing classes stay report-only").
- No reverting or rejecting a push.
- No role ping.
- No file renames or deletions (ledger L12).
- Rulebook pages get PNG re-exports only, never a standards fix.
- The parser notes stay card-check.yml's. Missing fonts are font-check.yml's alone (its role ping, in the standards
  channel): the guard told R7 too from ruling 3 (2026-10-22) until the owner's decision 3 of 2026-10-24 (section 20).

## 2. What was measured (2026-10-22)

Evidence (persistent): `~/Documents/Tools/psd-research/evidence/push-guards-2026-10-22/` (scripts in `scripts/`; the scratch
copies are in `~/Documents/Tools/wt/scratch/guards-1022/`).
- The machine was heavily loaded by other workflows during the timings (load average 80-110 on 24 cores), so CPU time is
  quoted next to wall time.
- The Desktop clone was read only (`git cat-file`, file reads); nothing in it was written.

**2.1 The stored composite against the official PNG** (`scan_6e50c3ee.jsonl`, `scan_rules.py`, 812 card PSDs, 470 s with 6
processes).

| | Cards |
|---|---|
| Have a stored composite of the canvas size | 812 of 812 |
| Carry a non-sRGB ("Display") profile | 459 |
| Of those, exported unconverted by the ICC vote | 21 (Block_Hopper, PoD01Red_Bloon, Sabre...; the same 21 work/r5-bot names) |
| Composite (converted as voted) vs PNG: max difference 2 levels or less | 753 |
| Within the parity bar (bad <= 0.5%, mean <= 2.0), not within 2 levels | 57: the 5 bot-baked titles; 28 status effects (18 of them at max 36, on 0.1-0.5% of pixels); 24 others |
| Outside the parity bar | 2: Dark_Mind_Eye (2.4% bad), Kel (1.1%): the lost gradient maps the owner asked to restore |

- Reading the composite takes 0.13 s (median); opening a PSD takes 0.57 s (median, max 2.7).
- 13 PSDs have numbered PNGs (A_Snack2/3, All_Purpose_Medical_Kit2, Regeneration_Potion2, Watermelon2, NME_Stock2, and 7 rule
  pages: 04_Table2-5, 11_Abilities2-7 ...).
- No card PSD lacks a PNG.

**2.2 Replay of the stale-PNG guard on real commits** (`replay_sel.jsonl`, `stale_png_proto.py`).
- 34 card commits since 3a268ca that changed a PSD and its PNG together:
  - 16 by Zomoroko (the 2026-10-21 cooldown edits);
  - 15 by MichaelJSr (standardization batch, queue A, rule pages);
  - 3 bot bakes.
- Each was replayed with only the old PSD, the new PSD and the old PNG. The guard's PNG was then compared with the PNG the
  author actually pushed.

| Result | Cards |
|---|---|
| Photoshop-saved commits (new xmpMM:InstanceID and a later xmp:MetadataDate on all 31) | 31 |
| Guard PNG equal to the author's export: max 0 / max <= 2 / worst | 9 / 30 / 4 levels (Final_Dark_Mind_Eye, 99.998% within 2) |
| Outside-the-change parity against the old PNG passed | 31 of 31 |
| Fork referee over the changed box passed | 28; the 3 failures are cards whose baseline (fork on the old PSD vs the old PNG) fails too (Defcon_Panda 2.0% bad, The_Radiance mean 2.12, Clock 1.5%) |
| Bot bakes (InstanceID and MetadataDate unchanged: the fork does not touch XMP) | 3: referee passes on all 3; truth max 49 on 0.01% (PoD09DDT, PoD10BFB: the bake's merged preview vs its merged PNG) |
| Wall time per card (two PSDs from the local object store, composites, record diff, referee and its baseline) | median 9.8 s, under load |

- Photoshop rewrites volatile blocks on every save: `shmd` on every layer, `SoLd`/`PlLd` on every smart object, and `TySh` on
  type layers whose raster did not change. A cooldown edit therefore "changed" 72 of 72 layer records.
- Ignoring those blocks leaves 1-5 changed records per card, which is the real edit.

**2.3 Today's real stale-PNG push.** Commits dc37f4ad and 100511d3 (MichaelJSr, 08:16, pushed together as 07589cc7) changed
God_Tamer.psd, Bubble.psd and 12_Reactions2.psd without their PNGs (`stale_real.jsonl`). The layer records changed (stars grouped, hidden layers deleted) and
0 composite pixels moved. The guard writes nothing: "PNG still current".

**2.4 How often the stale-PNG trigger fires** (`push_history.jsonl`, `follow_up.py`).
- Data: 1,541 pushes to main from the activity API, diffed in the blobless history clone `wt/tc-full.git`. History before
  2023-11 was rewritten, so it cannot be diffed.
- From 2023-11 to 2026-10-22: 430 people-pushes touched card PSDs, and 81 of them (19%) changed 613 PSDs without their PNGs.
- In the last 3 months: 15 PSD pushes, 1 stale, and that one was 0 pixels (2.3).
- Of the 613 stale PSDs:
  - 442 got a PNG later, only 94 of them from the same person. Only 3 came within 30 minutes; the median wait was 57 days;
  - 171 never got one;
  - of the 115 still at the stale blob today: 69 match their PNG within 2 levels, 44 are within the bar, 2 are outside
    (Dark_Mind_Eye, Kel).
- So an author rarely follows up with the PNG within minutes, but the quiet window still guards the rare case (section 4.5).

**2.5 Render time with the fork** (`render_cpu.jsonl`, `render_da3b0f6d.jsonl`, `render_tag.jsonl`; whole card
`composite(ignore_preview=True)`, ability box `viewport=`, single process).

| Card | Size, layers, bytes | Full render CPU / wall | Ability box CPU / wall | Composite read + ICC | Fork full render vs PNG |
|---|---|---|---|---|---|
| Mini_Doomer | 1200x2400, 83, 30.3 MB | 13.7 s / 43-65 s | 2.0 s / 7-11 s | 0.27-0.36 s | da3b0f6d bad 0%, mean 0.14, max 30 (tag cards-20261022: max 117) |
| Gasoline | 1200x1800, 25, 26.2 MB | 4.8 s / 16-24 s | 1.6 s / 5-9 s | 0.29-0.48 s | bad 0.007%, mean 0.05 |
| The_Lich_King | 1200x2400, 83, 32.1 MB | 13.7 s / 54-70 s | 2.9 s / 13-15 s | 0.27-0.33 s | bad 0%, mean 0.08 |

- The tagged fork (cards-20261022) took about the same time.
- The fork draws a type layer from its stored raster. The colour badges in those rasters are Photoshop's, so the referee is
  valid on badged cards. The one-colour glyph problem is only for text the fork sets itself (bakes).

**2.6 What each standards rule flags at origin/main**: section 6's table (`rules_summary.json`).

## 3. Architecture

```
 git push (PSD/PNG paths) ──> card-guards.yml "Card guards" (check, post, finish since 2026-10-24, checks since 2026-11-07;
                              post and tell folded into check 2026-11-22, section 23;
                              check and checks always run: the card and font checks post at once; with CARD_GUARDS
                              unset/off only the guards' steps skip)
 job check (timeout 40, 150 for all; ends at once, no runner waits for the window)
   1 range    before..after: files, renames by blob sha, deletes, the last writer's login per file
   2 fetch    the pushed PSDs (and for stale-PNG cards the old PSD and old PNG) by blob sha, verified
   3 check    commands.card_guards check: guard 1 (png_export) + guard 2 (card_standards) on each card
              -> plan.json (writes, with the blobs they rest on), report.md, comment.md, discord.json, artifacts
   4 comment  the job summary; one commit comment on `after` (a re-run edits it); the plan for the post job (land=true
              when report has something to tell or on something to tell or write), the `card-guards` artifact
 job post (needs check, only with land=true; timeout 75): waits in the environment card-guards-quiet (its wait
          timer, about 25 min) on a push's first attempt; a dispatch and a re-run take no environment
   5 land     sleep only what the timer left until 30 min after the push (all of it with no timer), drop writes a push
              since the push touched, then (on) one commit: re-exported PNGs + fixed PSDs, only where the blobs are still
              as pushed (git_commit); settle the post (after_window): discord-final.json, report-landed.md
   6 follow   edit the comment ("landed in <sha>", "not landed"); gh workflow run card-sync.yml -f bake=pending (its data
              commit starts the site build); with fixes (check's "Fixes to land") always, landed or not, tried 3 times
   7 tell     one Discord post (standards channel) when something remains
 job finish (needs both; always, unless the mode is off; timeout 10)
   8 finish   a red run for card errors; a failed run (any job: needs.*.result): one alert per failure streak
```

- **Modules (AutoCroissant, Discord-free, no config.py).** Each is runnable as `python -m`, as card_check is.
  - `commands/png_export.py`: guard 1. The bake's render of the changed layers merged into the old PNG (ruling 1), the
    change detection, the gates with the composite as a cross-check (delta transfer for numbered PNGs until 2026-11-12:
    an untagged NameN.png is refused since, "tag its picture in the PSD").
  - `commands/card_standards.py`: guard 2. The rules over an open PSD (`check`), the safe fixes (`fix`), the badge
    vocabulary and the waivers.
  - `commands/card_guards.py`: the driver. Push range, downloads, plan, the reports and the Discord payload, `land`, `--local`
    (for Card sync), `--whole-tree` (the audit).
  - `commands/psd_diff.py`: what changed inside a PSD pushed over an older one, for the reports (7.5).
  - `SPARSE_FILES` is the import closure the workflow checks out. A test runs `--help` on exactly that list, as
    test_card_check does.
- **Reused:**
  - `font_check.is_card_psd`;
  - `github_api.fetch_verified`;
  - `card_bake.Snapshot.png_for` / `duplicate_of` (PNG pairing, case-insensitive, numbered duplicates) and `recent_paths`;
  - `git_commit.commit_files`;
  - `psd_edit`: `_measure`, `_within_bar`, `render_region`, `merge_png`, `save_png`,
    `stale_stories`, `ability_layer`, `name_layer`, `uses_icon_font`, plus `icc_vote` / `export_icc` / `foreign_profile` from
    work/r5-bot;
  - `psd_regions`: `overlay_words`, `fx_pad`;
  - `txt2_repair.repair` / `verify` (deleted 2026-11-12 with R9).
- **Fork pin:** `cards-20261023` (it carries `sync_story`), shared with card-edits.yml and card-sync.yml: guard 1's render
  is the bake's.

## 4. Triggers and change detection

**4.1 The push range.**
- **Paths filter:** `**/*.psd`, `**/*.PSD`, `**/*.png`, `**/*.PNG`. PNG paths are included because a PNG pushed without its PSD
  is checked against the PSD (rule R10).
- **Files:** `git diff --raw --no-renames before after` in a blobless clone (`filter: blob:none`, trees only, as Card sync's
  gate). This has no 300-file cap, unlike the compare API that font_check uses.
- **Logins:** the commits API, once per commit in the range, gives each file's last writer, as `font_check.pushed_files`
  does; `github.actor` is the fallback.
- **A new branch, an all-zero before or a force push** (before is not an ancestor of after): `after` against its first
  parent, with a note in the report (font_check's rule).
- **Card PSDs** are `font_check.is_card_psd`: not under `MDW/` or `Markers/`. Rule pages are cards for guard 1 only.

**4.2 What counts per card (pairing by folder and case-insensitive stem: `Snapshot.png_for`).**

| In the push | Guard 1 | Guard 2 |
|---|---|---|
| PSD modified, PNG not | stale candidate (section 5; G5's burst anchor) | check |
| PSD modified, PNG modified | none | check; R10 (PNG matches the composite; comment only); a PNG that skips the PSD's change (where guard 1's export onto the PNG before moves it, the PNG is still the PNG before, within 1 level over a 7x7 square (12-28), and is past the bar of it) is made again as that export (11-10, silent), unless the PNG's own change is past the floor of the export (kept as pushed, comment only: 11-11, Tomato) |
| PSD added, no PNG in the tree | new-card export (5.5) | check, with the new-card rules (R4) |
| PSD added with its PNG (the usual new card), or with its PNG deleted | none | check, with the new-card rules (R4); R10 |
| PSD added, a PNG of that stem already in the tree and not in the push | stale candidate against that PNG | check |
| PSD renamed (one blob deleted and added under another path, same sha), no PNG at the new path | copy the old PNG's bytes to the new path (no new blob), its numbered PNGs' too where nothing has their new path (2026-12-25); report the old PNGs as left behind (comment only) | none (same blob) |
| PSD renamed with changes (different sha) | a delete plus an add: new-card export; the old PNG is reported as left behind | check |
| PSD deleted, PNG left | report "PNG without PSD" (never deleted; comment only, review 3) | none |
| PNG modified or added, PSD untouched | none | R10 only: the pushed PNG against the PSD's composite ("push the PSD too?"; comment only); with no stored image, a PNG gone back to an earlier picture is put back (11-10, silent) |
| PNG deleted, PSD kept | report only (deliberate or not, it is the author's) | none |
| Numbered PNGs (A_Snack2.png) of a stale PSD | a tagged picture drawn as its picture; an untagged one refused (5.4) | none |
| Case-only stem mismatch (Dark_matter.psd, Dark_Matter.png) | paired; nothing to do (L12) | none |

**4.3 Bot commits and loops.**
- **GitHub itself:** a commit pushed with `GITHUB_TOKEN` triggers no workflow, so the guard's own commits and the bake's, the
  save's and Card sync's never start a run.
- **The job's `if`** also skips `github.actor` AutoCroissant and `github-actions[bot]`.
- **Inside a range**, a file that only commits authored `AutoCroissant` (`git_commit.AUTHOR`) or `github-actions[bot]`
  changed is left out. This covers the jetson's `/bake_cards` fallback and the Discord writers, which push with a personal
  token and so do trigger workflows; bakes carry their PNGs anyway. A file a person also changed in the range is guarded
  (the person's commit is its writer). By author only (review fix, 2026-10-22): a person's commit whose subject starts
  `Card edits` or `TTS save` (the owner's workflow commits are named so) is guarded like any other.
- **Idempotence** is the last line: `land` re-derives everything at the head. A PNG already current, or a story already in
  sync, writes nothing, so a re-run is harmless.

**4.4 Concurrency.**
- `group: card-guards-<sha>` for a push and `card-guards-<run id>` for a dispatch, with `cancel-in-progress: false`.
- Each push keeps its own run. A shared group, as card-check.yml and font-check.yml use, keeps one pending run, so a burst of
  pushes (the badge batch's 6 pushes in 13 minutes) loses the middle ones' reports.
- Parallel `land` steps are safe:
  - each commit lists the blobs it rests on (`land()`'s `expect`);
  - a 409/422 retries from the new head (`COMMIT_TRIES`);
  - a write whose blobs moved is dropped as superseded: a PNG rests on the whole card (PSD, PNG, numbered PNGs), a PSD fix
    (0 pixels) on its PSD alone, so an author's later PNG push does not drop a pending fix.

**4.5 The quiet window.**
- Since 2026-10-24 (decision 5, section 20) no runner sleeps for it: the check job ends after the comment, and the post job
  (Land, Follow up, Tell Discord) waits in the environment `card-guards-quiet`, whose wait timer the owner sets
  (section 20's command). A push's first attempt takes the environment; a dispatch and a re-run take none. `land`
  still gets `--quiet-from`, the push time (the event's `pushed_at`, every attempt; since P-1, 2026-10-25): it sleeps out
  whatever is left of push + 31 minutes (up to the check's length under a 25-minute timer, at most a minute under a 30-minute one,
  the whole window if the environment has no timer), then runs `card_bake.recent_paths` (2 API calls) over
  the pushes since push + 1 minute, not the last 30 minutes before Land (the post job starts the timer's minutes after the check
  job ends; a push made while the check ran counts too; review of 2026-10-24). A write that a later push touched is
  dropped: that push's run owns it.
- Every write also rests on its blobs (G9), looked up in any letter case: a teammate's `foo.png` pushed in the window for a
  new `Foo.psd` drops the bot's `Foo.png` and withdraws a refusal (review 3). A blob that is the bot's own write (a re-run
  after a landing) still holds: the re-run writes nothing and the comment says "already on the branch".
- **A dispatch with `dry_run` off** has no quiet window: the last 30 minutes' pushes would include the checked push
  itself, so every write would be dropped as "a later push touched it" (review 3). It lands at once on the blob check
  alone, which sees every change since the checked commit. So it is refused (the step "No push run in its window",
  review 4) while a push run whose head is that commit, or comes after it, is unfinished: that run's comment has no told
  mark yet, so both would post. A head the checkout lacks (pushed since) counts too. A dry dispatch is never refused.
- **A card whose PSD changed again** is left to the later push's run, but for its issues: that run is checked against this
  push's PSD and tells only what is new on it (2026-11-11), so since 2026-12-25 this run tells its own issues that the PSD
  now on the branch still has (`_still_open`: judged as this push's check would judge that PSD; a PSD only renamed is not
  checked again, so as told). One the later push fixed is told by neither. When the last commit that changed the PSD is a
  bot's (bake, Card sync, another guard run) no run follows it, so the push's other lines are told too (`_bot_changed`, one
  API read per such card).
- **The Discord post waits too** (review 2, 2026-10-22), in report mode as well (`land --dry-run`). After the window, a PNG
  refusal, or in report mode a PNG the bot would make (review 6), is withdrawn when the author pushed that PNG meanwhile, a card whose PSD changed again is left to that push's own
  post (but the issues still open there), and a write that did not land without the author replacing it is told ("PNG not made: ...; export it in Photoshop",
  "... (the bot could not fix it: ...)"). `card_guards.after_window`.
- Until 2026-10-24 a runner slept out the window (free on a public repo). Without the window:
  - a fix could race an author who is still editing;
  - their next push would be rejected, and a binary PSD or PNG conflict is the worst thing a teammate can meet in GitHub
    Desktop.
- History (2.4) says a quick PNG follow-up is rare (3 of 613), but the PSD fixes need the window.
- **A re-run** waits from the push (the push event's `repository.pushed_at`, Unix seconds or an ISO time), not from its
  own Start (the fallback for anything else), so a re-run hours later lands at once (review 5: it used to wait another
  31 minutes); it counts later pushes from now, as before, on the blob check and `recent_paths` (review of 2026-10-24:
  counted from the push, a late re-run's window held the day's pushes, and 100 of them or 300 files dropped every write
  as "too many pushes to tell"; `test_a_late_rerun_counts_pushes_from_now`). It takes no environment either (`github.run_attempt` is
  not 1), so the timer does not hold it again; a re-run of the post job alone reads the check job's first attempt's
  outputs, and its Told before step looks the comment's TOLD mark up itself.
- After the Card sync cutover the wait disappears (section 11).

## 5. Guard 1: the stale-PNG re-export

**5.1 The source is the bake's render** (ruling 1, 2026-10-22; until then the stored composite was written, section 16).
- R, the changed layers' box: the layer records that differ between the old and the new PSD (Photoshop's volatile blocks
  ignored, 2.2), each padded by its effects' reach (`fx_pad`).
- The fork pinned at `cards-20261023` renders R for the old and the new PSD (`psd_edit.render_region`, never the stored
  preview) in the card's ICC export mode: work/r5-bot's `icc_vote` over the old PSD's composite and the old PNG (raw when it
  votes raw, else converted by the embedded profile).
- The old PNG takes the new render's pixels where it differs from the old render (`psd_edit.merge_png`, the bake's
  delta merge); every other pixel stays as Photoshop exported it. F is where the render moved past 2 levels.
- It is written in the old PNG's mode, with its colour chunks (`psd_edit.save_png`).
- The fork draws a type layer from the raster Photoshop stored, so colour badges and Photoshop's text come out as
  Photoshop drew them; the one-colour glyphs are only for text the fork sets itself (the bake's edits), not here.
- **Photoshop's stored composite is never written.** It is a cross-check that can only refuse (G5, G6), converted the
  same way: D is where the old and new composites differ past 2 levels. G2 refuses only a PSD that is not 8-bit RGB, or a
  text the re-read finds changed (its record too) that the render does not show (G2_BLANK); an 8-bit RGB PSD with no stored
  composite is rendered under the bake's own gates and told ("no stored image to cross-check", `unchecked`; owner,
  2026-10-24, section 20).

**5.2 The gates, per card, in order** (a refusal is final for this push; the reasons are worded for card makers and every
one ends "export it in Photoshop").

| # | Gate | Passes when | Refusal (report line) |
|---|---|---|---|
| G1 | blob | every downloaded PSD and PNG hashes to the tree's sha (`fetch_verified`) | an error line, retried by a dispatch |
| G7 | shape | the old PNG is the canvas's size, RGB or RGBA (the gates after the merge, `gate_shape` and `gate_region`, deleted 2026-11-12: the merge writes only inside R) | "PNG not made: the card changed size; export it in Photoshop" |
| G2 | composite | the new PSD has a stored composite of the canvas size, 8-bit RGB. Since 2026-10-24 (decision 4) one saved without Maximize Compatibility is rendered anyway under the bake's own gates (section 20: G5 and G6 (b) skipped, the baseline, the re-read of every changed text whose record changed, G7; beside its PNG no baseline and no pixel refusal, every drawn text shown); the Export is `unchecked` | told, not refused: "no stored image to cross-check the bot's PNG against: save the PSD with Maximize Compatibility on"; a changed text the render shows no change for: "PNG not made: the bot draws nothing for the Ability text (and the PSD has no stored image to check it against); export it in Photoshop"; not 8-bit RGB (CMYK, 16-bit) still refuses: "PNG not made: the PSD is not 8-bit RGB, so the bot cannot check its drawing; export it in Photoshop" |
| G3 | visible change | the render moved past 2 levels (F) or Photoshop's image did (D) | no refusal: "PNG still current", nothing written (2.3) |
| G4 | ICC mode | `icc_vote` over the old composite and the old PNG gives a mode | none |
| G5 | the old PNG | (the **burst anchor**: the PSD as of the PNG's last change, when every PSD commit since is within 2 hours of the push, `ANCHOR_WINDOW`; when the old PNG shows it rather than the PSD before the push, `png_export.shows`, the export is made against it, its refusal kept; else a G5 or G6 refusal is retried once against it; so two quick PSD pushes, the first superseded, still get their PNG) outside R and D, the old PNG matches the new PSD's composite within the parity bar (bad <= 0.5%, mean <= 2.0): the merge keeps the old PNG there. Inside R, when the baseline (G6) fails and the old composite disagrees with the old PNG there too, the PNG was stale already | "PNG not made: the PSD and its old PNG already disagreed outside your change (2.4% of pixels); export it in Photoshop" (today: Dark_Mind_Eye, Kel); "... already disagreed where you changed it (...)" (Restrained in the replay) |
| G6 | the bot's drawing | (a) the bake's parity gate: the fork's render of the old PSD over R matches the old PNG within the bar; (b) the cross-check: wherever the render or Photoshop's image moved (F and D), the new PNG matches the new composite within the bar; F empty while D is not: refused. Since 2026-10-23 (a) and (b) refuse only past the floor (more than 25% bad); a miss of the bar under it is written and told (section 18). D outside every changed layer that disagrees still refuses | (a) "PNG not made: the bot cannot draw this part of the card as its old PNG shows it (1.4% of pixels differ); export it in Photoshop"; (b) "PNG not made: the bot's drawing of your change does not match the PSD's own image (...)"; D outside every changed layer: "PNG not made: the PSD's own image changed where the bot sees no layer change; export it in Photoshop"; a tool save whose composite is stale: "PNG not made: the PSD's stored image no longer shows its layers (it was not saved by Photoshop); save it in Photoshop with Maximize Compatibility, or export it in Photoshop" |
| G8 | numbered PNGs | per numbered file, the delta transfer's condition (5.4); since 2026-11-12 an untagged one is refused | "A_Snack2.png not updated: tag its picture in the PSD" (the base PNG still lands) |
| G9 | quiet | at land, no later push touched the PSD or PNG, and their blobs at the head are still the pushed ones | none: dropped as superseded, and the newer push's run decides |

- `writer` ("photoshop" when the PSD has a new xmpMM:InstanceID and a later xmp:MetadataDate, else "tool") only words a G6
  (b) refusal now; every PSD is rendered.
- `where`, the share of D outside R, is reported. In the replay it is the rule pages whose type layer changed only its
  `TySh` (its stored raster stayed, Photoshop's image moved): the render cannot see that change, so G6 refuses.

**5.3 Outcomes.**
- **re-exported:** in the bot commit, with F's pixel count and box, the baseline and the cross-check in the comment. A
  measure that missed the bar under the floor adds "made with a pixel difference (...): bad X%, mean Y, max Z" to the
  comment's line and the bot commit's line (section 18).
- **current:** no write; job summary only. Also when the PNG in the tree already shows the pushed PSD (review 6): the
  author pushed the PNG first and the PSD minutes later in a push of its own. Over F the PNG is nearer the new render than
  the old, within the bar there, and within the bar of Photoshop's image over the card (`png_ahead`), so the bot does not
  re-export over the author's export. A new PSD beside its PNG (5.5) is current when no pixel of the PNG is more than
  BESIDE_CUT (8 levels; owner 2026-10-23, author exports differ by at most 4) from Photoshop's image: nothing is rendered.
- **refused:** report line and Discord ("PNG not made: ...; export it in Photoshop").
- **superseded:** summary only.
- **error:** the card's line on Discord ("the bot could not finish checking it (MemoryError); PNG not made: export it in
  Photoshop" when it needed a PNG), the error in the comment, the other cards go on, and the step "Fail on card errors"
  turns the run red (`summary.json` `card_errors`; review 3). Errors outside the cards (the manifest, the status chart)
  are in the comment only.

**5.4 Numbered PNGs (delta transfer).** A numbered PNG is the base export with other title layers shown (ledger L12).
2026-11-12 (owner): the delta transfer below is gone for numbered PNGs (every NameN.png is a tagged picture, drawn as
its picture); an untagged one is refused ("tag its picture in the PSD"). Picture-only duplicates still follow by it
(`png_export.follow`).
- The pixels where it differs from the old base PNG by more than 2 levels, dilated by 8 px, are the toggled area.
- When D stays clear of that area, the new numbered PNG is the old one with D's pixels taken from the new base PNG.
- When D touches the toggled area, that file is refused and reported. The base PNG lands regardless.
- The rule pages with numbered PNGs (11_Abilities2-7 and the like) are different pages altogether, so they refuse, as they
  should.

**5.5 A new PSD with no PNG.**
- There is no old PNG or old PSD: the fork renders the whole card, converted (Photoshop's Export As default), RGBA when it
  has transparency, and that render is the PNG.
- G6 (b) is the whole card: the render matches the PSD's composite within the bar, else "PNG not made: the bot's drawing
  of the new PSD does not match its own image (...); export it in Photoshop". No composite: G2.
- A new PSD beside an existing PNG (no old PSD, so no baseline; its PNG pushed first, or a PNG-only card getting its
  PSD): D is where Photoshop's image differs from that PNG past 2 levels. No pixel past the parity threshold: current
  (5.3). Else the whole card is rendered, the PNG takes the render over D only (elsewhere it already shows the PSD), then
  G6 (b) over D (review 7, section 17).
- Since 2026-10-23 both are also held per text and stat box (`png_export._boxes_drawn`; section 18): every visible,
  non-empty type layer drawn at some opacity and every stat row, padded as R is. A box past the floor refuses ("PNG not
  made: the bot's drawing of the Ability text does not match the PSD's own image (34.9% of pixels there); export it in
  Photoshop"), and so does a text box drawn blank: more than 25% of its letters' own pixels (Photoshop's raster of the
  layer, alpha past 0.5) off, and hiding the layer moves no pixel of the render ("PNG not made: the bot draws nothing for
  the Ability text, which the PSD's own image shows; export it in Photoshop").
- The PNG is written beside the PSD, with the PSD's stem in its case.

**5.6 What the bake's gates become.**

| Bake gate (`psd_edit`) | Here |
|---|---|
| `blob` | G1 |
| `recent` | G9 (the same 30 min) |
| `duplicate` | G8 (a tagged picture drawn as its picture; an untagged NameN.png refused since 2026-11-12) |
| `parity` (baseline) | G6 (a), over R, the same render and bar; both refuse only past the floor since 2026-10-23 (section 18) |
| `shape` | G7 (on the old PNG, before the merge) |
| `idempotence` | G6 (b): the merge against Photoshop's own image of the new PSD (the bake re-renders its saved PSD) |
| `size`, `bytes`, `reparse`, `stories` | n/a (no PSD is written by guard 1) |

**5.7 Size.** The guard's PNGs for the 25 replayed cards it makes with the fork render weigh 52.5 MB (PIL's default
deflate), against 121.3 MB for the authors' Photoshop exports of the same cards (the composite build: 60.7 against 164.6
MB for 31). A bot export adds well under half of what a Photoshop export does. Recompressing
PNGs that authors pushed was rejected: it would add a second blob for every push.

## 6. Guard 2: the standards

**6.1 The rules.**
- Scope "651 cards" = creatures, auxiliary creatures, minions, items, auxiliary items and N.M.E. items (the ledger's 651);
  "cards" = all but rule pages.
- "At 6e50c3ee" counts every card that rule flags in the whole tree today; after waivers is what a push of that card would
  report.
- Lists are in `rules_summary.json`.
- R3 and R4 checked the template layout too (L5: the Ability layer under `Text`; L6: the title in `Text/Name`), 47 and
  150 cards at 6e50c3ee. The owner dropped the layout on 2026-10-23 (the developers' freedom; the bake handles those
  layouts); the rows below are what stays, the real issues.

| Rule | Standard (ledger) | Class | Scope | At 6e50c3ee | After waivers |
|---|---|---|---|---|---|
| R1 | timing tags in every ability layer the parser reads (`card_standards.ability_layers`: the visible Ability layers in every picture, until 2026-11-12 else the visible pieces laying a hidden one out again, Empress Bulblax's "text 4"; since 2026-10-26) and in a visible layer named Ability give or take outer spaces are set in stoogedings, so they draw as badges (L1, companion §1.2); any letter case | report (a pixel change; the fork draws badges in one colour until colour glyphs) | cards | 129 cards / 226 tags: 85 creatures, 16 items, 9 field, 8 minions, 5 N.M.E., 4 aux, 1 aux creature, 1 status. Top tags (Action) 35, (1GCD) 33, (1CD) 26, (ENDGT) 18 | 129 (B2's backlog, including the cards held until the fork draws colour glyphs) |
| R2 | no inline icon image layers: `Types/` icons below the midline become `[token]` runs (L1; the parser's own rule: stat-bar layers skipped, and since 2026-12-28 an icon more than `ICON_SPAN_PAD` off every visible Ability layer is art, as Dead Tainted Lazarus's upside-down Light) | report | cards | 16 cards (7 status, 6 field, Tainted_Lazarus, Zess_T_Deluxe, Electric_Dart) and 6 rule pages | 15 (Tainted_Lazarus's header icon is art; waived by name until 2026-12-28) |
| R3 | at most one visible text layer named `Ability`, in any group (`card_standards.rule_ability`; what `psd_edit.ability_layer` bakes), and none hidden with words the parser reads nowhere: several visible are told, and none visible only when a hidden one holds words ("the Ability layer is hidden (the bot reads no ability)"); a hidden empty one (Abyss_Watcher, Warrior_Dee: no ability), one laid out again in visible pieces (`PSDParser._relaid`: Bulborb Larva, Butterfly, Empress Bulblax, Apex_Predator; gone 2026-11-12, their pieces named Ability since 11-09) or none at all (the ability named otherwise; the parser's NO ABILITY LAYER goes out through card-check) is the developer's | report | 651 cards | 6: hidden Shadow_Duelist; several Lit_Bob-omb, Tainted_Lazarus, Miracle_Matter, Twin_Emperors, Warcraftian_Druid; the same at a7d1fe56 | 0: Shadow_Duelist is waived (in the parser's `ABILITY_EXCLUSIONS` since 2026-01-18: "prints no ability"); the 5 several-Ability cards are waived (Q2) |
| R4 | the title is not lost in a hidden or rasterized `Name` layer (`card_standards.title_problem`: told only when the parser reads no title, `PSDParser.title_layers`, and a layer named Name is hidden or not a text layer; a title named otherwise is layout) | report | 651 cards, **new cards and regressions only** (owner: "Leave the 45 Name layers") | 5: hidden Sonic, Baba, Man_Serpent_Shield; rasterized Tyler (smart object), Pandanoko; the same at a7d1fe56 | 0 (every existing one is waived; a new PSD, or a push that hides or rasterizes its title's Name layer, is reported) |
| R5 | status words styled by `Ability FX:` layers, not overlay text layers (L7; since 2026-11-12 every overlay word, the chart-less waiver gone) | report | cards | 23 cards / 29 layers | 15 cards / 18 layers (the 16 chart-less layers on 10 cards waived, decision 2026-10-21): Ancient_Fuelweaver, Skullord, Doctor_Zomboss, Oryx, Pontiff_Sulyvahn, Undyne, Infected_Crossroads, Pananda Peel, Dark_Ritual, Snow_Bunny, Flower_Of_Decay, Freeze_Spell, Crimson_Flag, Pandora's_Box, Standstill |
| R6 | minions, auxiliary items, N.M.E. items: a visible group whose name holds "stars" (L14; the parser's contract, any case) | **dropped 2026-11-12** (owner): the folders fix files loose star layers into a Stars group on every push since 11-09, and the star count is read either way; the parser's NO STARS FOUND (card check) still tells a card with no stars | those 3 folders (165) | 2: Nasty_Patty, Shell_Shield (stars counted from loose layers) | 2 |
| R7 | every font a visible text layer asks for is in `MDW/Fonts` (rule 1, `font_check`) | **dropped 2026-10-24** (decision 3): font-check.yml alone reports missing fonts (its role ping, the standards channel); the guard has no R7, no `--fonts` and no fonts cache | (cards) | 1: Baba (BabaUI) | 0: BabaUI is in `MDW/Fonts` since 2026-10-23 (TTSCardMaker 92b5ae6b), and `font_check --all` finds nothing missing on 812 PSDs |
| R8 | Single-line composer on visible Ability, Name and stat text layers (L10) | **auto-fix, never told** (owner 2026-10-25: "auto fix this and not report it"; `card_standards.single_line`: TySh and the Txt2 story's key 29, gated byte for byte; since work/clean (2026-10-25) every such layer is set; box text whose fork Single-line layout inks a line under `LINE_IOU` 0.9 of the stored one rewraps: the layer is redrawn whole by the fork with the stored preview patched (`card_standards.redraw`, gated: only its pixels, rectangle, TySh and the preview change) and its PNG re-exported by guard 1's `png_export.export` (pushed PSD -> fixed one), a silent PNG write; when the PNG can't follow (no PNG that shows the PSD, a refusal) or the redraw fails a gate, the PSD lands set but not redrawn, plan.json only (so is a render or font failure); box text's fonts: the clone's MDW/Fonts (until 2026-11-12, else only the files its faces look to be in, fetched, `FONT_FETCH_MAX` 12 a run; now without them the redraw is left out, owner); the guards' changes leave the composer out; only the commit message says "Single-line Composer on N cards") | cards | 0 | 0 (4 at 86733bd2: PoD08/09/10/12's Name) |
| R9 | every type layer's Txt2 story holds its text (`psd_edit.stale_stories`) | **dropped 2026-11-12** (owner): 0 cards since 10-23, Photoshop and the bake (`txt2_repair.sync_stories`) keep stories in sync; the check, its auto-fix, `txt2_repair.repair`/`verify` and the guards' told-fix lines (`fixed`, `fix_refused`) deleted; was **auto-fix** (`txt2_repair`) | cards | 6: Clot_White, PoD08MOAB, PoD09DDT, PoD10BFB, PoD12BAD, Springtrap | 6 (release step 4 and B2 plan them anyway) |
| R10 | the PNG matches the PSD's composite (converted as voted) within the bar; with no stored image the fork's render, not past the floor, and a PNG gone back to an earlier picture where the PNG before showed the PSD (png_changes' rule, shown by one of its last 5 versions) is put back, silent (11-10); a PNG pushed with its PSD that skips the PSD's change (png_changes' rule over guard 1's export onto the PNG before; there still the PNG before, within 1 level (12-28: Zebra Bloon, Bag of Evil), and past the bar of the export) is made again as that export, silent (11-10), unless the PNG's own change is past the floor of it (kept, 11-11) | report, **commit comment only** (beyond the owner's two rules, review 2; the switch to post it deleted 2026-11-12) | every push that changes a PNG or a PSD with its PNG | 2: Dark_Mind_Eye, Kel | 2 (the owner's restore is pending) |
| R11 | `Text/Ability`, `Text/Name` and the `Ability FX:` layers that key on them are named exactly so (case, outer spaces) | report (the rename built for it was deleted 2026-11-12, owner) | 651 cards | 0 | 0 |
| R14 | card names in the ability text typed in their card's letter case (owner 2026-10-30): `card_standards.miscased_names`, text.js's rule of which words name a card (any of several words, a capitalised one, a lowercase one after its verb), the names from `db/stats.json` on the data branch (`card_guards.shown_cards`; no data, not checked) | report | every card | 9 cards (Gates of Ahn'Qiraj, Doctor Zomboss, Fawful, Mettaton, Nefarious Chip, Overseer, Papa Chip, Sans, Azamoth the Forgotten King) | 9 |
| R15 | the ability's and title's text inside the card's edges (2026-11-04): `card_standards.rule_off_card`, the visible ability layers (`ability_layers`) and the Name layers (`PSDParser.title_parts`) through `psd_edit._ink_off_canvas` on Photoshop's stored pixels (a layer without them is not off); cut in the PNG and TTS | report, **new cards and regressions** (waived when the old blob had it, as R4) | every card | 1 of 813 at `a4d137bf` (PoD05Lead_Bloon's Ability) | 0 |

Since 2026-10-23, R9 flags 0 cards: the 6 were synced by `7b48db05` (Clot White, Springtrap) and B2's `5a9e0fcf` (the
four PoD minions); `txt2_repair --check` over all 904 PSDs at `b2168617`: 0 stale.

**Not rules (decided).**
- 28 star groups named `stars` or `3 stars` are compliant: the parser reads any case, and a rename is churn.
- Old-system tags on cards: 0. `(nPG)` is current (rules skill §3).
- L2 stat rows (27 creatures refused by `template_rows`) and L9 outlines are not in v1. L9 is not a standard (Q4); L2 is
  pending its rebuild.
- R1's tag list is `build_stoogedings.badge_tags()`. The module mirrors it, and a test pins it against the glyph names in
  `MDW/Fonts/stoogedings.ttf`: `badge_<tag>` with `/` as `_` and `-` as `m`, which is reversible, so the font itself is the
  source.

**6.2 Waivers.**
- **Class waivers** are the owner's decisions, kept in code (`card_standards.WAIVED`), each with its date and ledger entry:
  - Q2: several-Ability and multi-creature cards (R3);
  - cards in the parser's `ABILITY_EXCLUSIONS` (R3: Shadow_Duelist prints no ability; unattended, 2026-10-23; gone
    2026-11-09 with the list: no live card has a hidden Ability layer left);
  - Tainted_Lazarus's header icon (gone 2026-12-28: R2 reads the parser's span);
  - the 16 chart-less overlays (gone 2026-11-12: none left; R5 tells every overlay word);
  - "leave the Name layers" (R4 existing).
- **No font waiver:** BabaUI (R7) was waived until the owner added the font on 2026-10-23 (TTSCardMaker 92b5ae6b); R7
  itself is gone since 2026-10-24.
- **Per-card waivers:** none yet (open point, section 15). The design put them in `site/Card Edits.json` `problems_ok` with
  the rule's code (`STD R5`), but `problems_ok` is a bool that the owner approved for parser problems only; it waives no
  standard.
- An issue the push introduced (absent from the old blob) is marked "(new)".

**6.3 The fixes and their gates.**
- 2026-11-12 (owner): R9 and its fix deleted; no standards issue is fixed or told as fixed, the silent fixes stay. Until then:
- **What is fixed:** R9 only (`card_standards.AUTO_FIX`, the owner's "easy fixes only (today only R9 Txt2 sync)"),
  0-pixel by construction, on the pushed blob, after the quiet window. R11 is told like any other issue (review 6: it
  had been fixed, beyond the owner's rule; the rename was deleted 2026-11-12).
- **Never fixed:** rule pages; when `CARD_GUARDS` is not `on`; the cards a hold names.
- **R9:** `txt2_repair.repair` (the fork's `sync_story`) then `txt2_repair.verify`:
  - only the stale stories changed;
  - every story holds its layer's text and styles;
  - every layer record, the other document blocks, the image resources and the stored composite are the old bytes.
- **Then:**
  - `gate_reparse`: the bot's parse of the fixed PSD equals the parse of the pushed one, so no data change and no changelog
    event;
  - the composite bytes are unchanged, so guard 1's PNG still holds;
  - `gate_size` within 1%.
- **Repo size:** the fork keeps every untouched byte, so git packs the fixed blob as a delta of a few KB against the pushed
  one.
- **R9 needs the fork tag with `sync_story`** (`cards-20261023`, pinned; every install is the pin since 2026-11-10,
  so the guards' and the bake's `story_sync()` probes are gone).
- **Plainly, for the owner:** "fix the easy issues" means R9 (Txt2 sync) only. Everything else is told, R11 included
  (0 cases in the tree today).
- **Report mode tells the fixable issues and the PNGs the bot would make** (nothing is made or fixed there: "PNG not
  exported with the PSD: export it in Photoshop", "no PNG pushed with the new PSD", "PNG not renamed with the PSD",
  "A_Snack2.png not updated with the PSD"; review 6); in `on` they are made and not told, unless the write does not
  land (7.3).

## 7. Outputs

**7.1 The bot commit** (one per push at most, `git_commit.AUTHOR`, through the API with `GITHUB_TOKEN`):
```
Card guards: 2 PNGs re-exported, 1 PSD fixed (push 7cb4c867)

Items/Active/2 Stars/Dirty_Bed.png: re-exported by the bot's render of the PSD (8,957 px changed) (Zomoroko, 7cb4c867)
Auxiliary/Minions/Clot_White.psd: Txt2 story synced (Name)

Guarded-push: 7cb4c867363c10cf5f562fcdf660ff7f94a154fe
```
- The trailers are their own paragraph (git parses them): one `Recompressed: <path>` per PNG only recompressed (§19),
  then `Guarded-push`. No `Edit-by` trailer. build_site leaves AutoCroissant's commits out of contributions
  (`BOT_AUTHOR`), so the author of the PSD keeps the credit.
- No pickles, no `site/` files, no `TTS/`.

**7.2 The commit comment** (on `after`, posted at check time when `summary.json`'s `comment` count is not 0: a card with
something told, a write, a card's error, or comment-only lines (R10, "PNG left without its PSD", "deleted; the PSD
stays"...), so a push whose only finding is a PNG that does not match its PSD gets its comment (review 3); an error outside
the cards (a manifest or status chart fetch) asks for none, so it is in the job summary
and in a comment that goes up anyway (review 4); saying "The bot
will fix"; after `land` it is rewritten from
`report-landed.md`: "Landed in `<sha>`" per landed card, "Fixed by the bot", for a card left out "Not landed (superseded:
...): nothing above was committed for this card", for a failed commit "Not landed: <why>. Nothing was committed.", and
"After the quiet window: ..." notes, and on a re-run after a landing "already on the branch". A broken Land step still
rewrites it: "The bot could not finish this push". A re-run edits the same comment (the oldest guards comment): the
lookup is one call read whole with the bodies (no pipe into `head`, which can kill `gh` under pipefail; the TOLD mark on any
guards comment counts), tried 3 times (0, 10, 30 s); a re-run or a dispatch that still cannot read it counts the push as
told (reviews 4 and 5: a dispatch's commit may have been told by its push run). The comment's id is out before the edit, so
a failed edit still leaves it to Follow up and the mark. A failed comment call fails the run but never stops Land: its
`if` asks only for Check's success.)
- `## Card guards`, then per card:
  - what changed inside its PSD (7.5), as "- Changed: ...", up to 600 characters;
  - its issues (after `land`, less the ones the landed fix settled: R1's tags set as badges; `landed.json`'s `settled`);
  - the guard-1 outcome with D's size, the gates' numbers and the ICC mode;
  - the planned fixes.
- Errors last.
- A dry run writes the same text to the job summary only.

**7.3 The Discord post: exactly one per push, and only when some card has a remaining issue, a refusal, an error or a write that did
not land.**
- **Sent:** after the quiet window (4.5), from `discord-final.json` only (`land` settles it and never raises). Check's
  `discord.json` is never posted: it would tell refusals since withdrawn and miss the writes that did not land. When Land
  ran but settled nothing (killed, timed out), Tell Discord fails and the run-failed message goes out instead. Once sent,
  the comment carries the mark `<!-- card-guards: told on Discord -->`, so a re-run never posts again (nor sends the
  failure alert, review 4; a re-run that fails in Check looks the mark up in the alert step itself, review 5). When the
  Comment step failed, Tell Discord puts up a comment of its own carrying the mark; when that fails too it warns that a
  re-run would post again (review 5).
- **The card sync:** a bot commit's run starts it with `bake=pending` (a `GITHUB_TOKEN` push triggers no workflow; the
  card sync's data commit starts the site build). **One main lane per guarded push (2026-10-25, plan P-2):** a push run
  in `on` mode with writes marks its check job (step "Fixes to land", output `fixes`); that push's Card sync run skips
  its main lane at its window's end (its "Guards' fixes" step: it looks until the check job's `Decided` step or the
  job itself is done, since 2026-11-07; since 2026-11-12 that job alone by conditional reads 1 s apart, a 304 free), and Follow up starts Card sync once Land is done,
  landed, landed nothing or broke (`always()`), tried 3 times, so one main commit pins the fixed PNG. When every write
  keeps each card picture (summary.json's `kept`, check step "Pictures kept" before `Decided`: lossless recompressions,
  PSD writes and the conversions, MDW/Linked files, fonts; no PNG made, no rename, no Types file), that push's lane still
  saves the TTS save at `Decided`, alone (no bake, rulebook PDF or redraw), and the guards' run re-pins after Landed
  (2026-11-19: the save about 18 s sooner, 17 of 25 guarded pushes 11-11..11-18). Card sync's
  schedule and chained runs skip their main lane while any guards run with fixes is unfinished. When it does not start, the comment says so, the run fails, and the
  post says so when it fits in 2,000 characters (its cron catches up); with nothing else to tell, the failure
  alert goes out instead.
- **Not sent:** R10 and "current, but outside the bar" (comment only);
  "X.png is left without its PSD" and "left at the PSD's old name" (neither a standard nor a PNG refusal; comment only,
  review 3).
- **The login:** the commits API's login of the commit's author; an author with no GitHub account: the login in a
  GitHub noreply email, else the pusher's login (`github.actor`, who pushed the card), never the git author name while the
  API answers (review 3). A dispatch passes no pusher (whoever ran it did not push the card), so there it is the git
  author name (review 4).
- **Format:** one line per card, with what changed inside its PSD (7.5, up to 120 characters, whole phrases) and the
  masked link to the commit that last changed it (beyond the brief's literal line: section 15, item 6):
  `Zomoroko pushed Skullord (Ability text: '(1PT)' -> '(1CD)'; added Ability FX: Blazing) with these issues: timing tag (1GCD) not set in the stoogedings badge font. [7cb4c867](https://github.com/MichaelJSr/TTSCardMaker/commit/7cb4c867...)`
  A new PSD, a PNG alone or a PSD whose push changed nothing but Photoshop's re-save noise has no parenthesis.
- **Not in the post:** planned fixes and re-exports in `on` (they are not issues; report mode tells them, as it makes
  nothing, 6.3) and "PNG still current".
- **Payload:** `{"content": ..., "allowed_mentions": {"parse": []}, "flags": 4}`: nobody is pinged, and the links get no
  preview cards. font-check.yml's role mention is not copied.
- **Long pushes:** to fit 2,000 characters the cards lose their changes first (the last card first), then whole lines
  are dropped, ending "... and N more cards: [details](<commit url>)".
- **The webhook:** the URL comes from `DISCORD_STANDARDS_WEBHOOK` into curl's `--data @file` call. It is never echoed,
  logged or written to a file. A failed call is a `::warning::`, and the comment still goes up.

**7.4 Artifacts.**
- For every card: the crops of D (before, after, diff).
- `plan.json`, `report.md`, `discord.json` (its content, no URL); after Land `landed.json`, `report-landed.md`,
  `discord-final.json`.
- The planned PNGs and fixed PSDs (`files/`): since 2026-11-11 not in `card-guards` (Land reads them from disk), but
  in `card-guards-files` (14 days) only when they did not reach main (report, dry, Land skipped or failed).

**7.5 What changed inside the PSD** (`commands/psd_diff.py`, 2026-10-23; NEXT_IDEAS_2026-10-22 section 5, idea 5).
- **For** every card PSD pushed over an older version (cases stale, pair, psd-only): both PSDs are open for the guards
  anyway, so it costs no download; 0.2-0.6 CPU-seconds a card. Plan entries carry the phrases as `changes`.
- **Phrases**, most telling first, the same phrase for several layers merged ("fire x3, machine x2 and Blazing overlay
  hidden"): text edits ("Name text: 'White CLot' -> 'White Clot'", the edited words of a long text with one word of
  context, icons as [name]), layers added or removed (a group with its count), shown or hidden, renamed, moved into or
  out of a group, restacked; a text box widened, narrowed, taller or shorter, a layer moved or resized; font, size,
  colour, leading or alignment on the words that kept their text ("Ability font Perpetua -> stoogedings-Regular on
  '(ENDT)'"); layer styles added, removed, on, off or changed; opacity, fill, blend, clipping; pixels, masks, shapes,
  smart object content and filters, adjustment settings; a text that reads the same: "invisible character removed" (a
  BOM: Cake Mix, Cortez) or "line breaks or spacing changed". An overlay status word (`psd_regions.overlay_words`) is
  named "<word> overlay". The comment and the post escape the phrases' markdown (card text and layer names).
- **Layers pair** by layer id (Photoshop keeps it across saves and renames), else by path; a layer deleted and made again
  under the same group with its name and kind pairs with its old self.
- **Photoshop's re-save noise is left out**, measured on the 465 PSDs of the last 20 PSD pushes (19,801 layer records
  rewritten, most of them by nothing but the save):
  - blocks it rewrites on every save: `shmd` (every layer), `lnsr`, `lyvr`, `cinf`, `lspf`, `lclr`, `fxrp`, `vowv`
    (a version marker newer Photoshops add), the legacy `lrFX` and `PlLd` copies;
  - re-rendered pixels of type, smart object, shape and fill layers (their text, content, transform and paths decide);
  - equal pixels encoded differently (Glaive's Laser Beam mask: 22,269 then 23,144 RLE bytes, the same mask): channels
    whose bytes differ are decoded and compared;
  - a group opened or closed in the Layers panel (`lsct`);
  - smart filter ids and `validAtPosition`, renumbered by a save (Bone's Loans's Puppet Warp: filterID 1002 then 632);
  - descriptors read by meaning: floats rounded, b"Nrml" and b"normal" alike (Tainted Lazarus's 41 styles), and in a
    layer style only the keys both versions write (a newer Photoshop adds `gs99` to old Gradient Overlays: Heavy Mole);
  - text compared as text, style per character, boxes and origins within 1 px.
- **Not read:** the document's own blocks (Txt2, lnk2, cinf, GenI...). Txt2 changes on 49 of 56 plain saves, so a push
  that only rewrote Txt2 stories (7b48db05, Clot White and Springtrap) shows no change.
- **Report only.** A failure leaves the card's line without changes (`card_guards.changes`); nothing is gated on it. The
  comment and the post still go up only when something else is told (the owner's rule, 7.2 and 7.3): a card with changes
  and nothing else is in the job summary (and in the comment when the push has one), not on Discord. Telling every
  push's changes would be a new owner decision.

## 8. Dry run and switches

- **Dispatch inputs** (4):
  - `dry_run` (boolean, **default true**): the job summary and artifacts only; no comment, no Discord, no commit; off, it
    is refused while a push run of the commit, or of a later one, is unfinished (4.5);
  - `sha`: check this commit as if pushed, against its first parent (e.g. 7cb4c867, dc37f4ad); empty means main's head;
  - `cards`: only these, matched like `Card Authors.txt`;
  - `all`: every card PSD of the tree; standards and R10 only, job summary only; about 813 downloads and 40 min.
- **Repo variable `CARD_GUARDS`** (Settings, Variables; not a secret; any letter case: the job's `if` matches `On` too,
  so the Start step lowercases `MODE` for the shell and `--mode`, review 4):
  - unset or `off`: the guards' steps skip (the card and font checks still run and post);
  - `report`: push runs check, comment and post (after the quiet window), and never commit;
  - `on`: report and land.
- **Rollout:**
  1. Land the code and the workflow with no variable.
  2. Dry dispatches with predicted results:
     - `sha=7cb4c867` (Zomoroko's cooldowns (5), 29 cards): 29 PSD+PNG pairs, so no guard-1 work; R10 on 29 PNGs, predicted
       0 flags (2.2); R1 flags the cards the badge batch has not reached yet;
     - `sha=dc37f4ad`: God_Tamer and Bubble "PNG still current";
     - `sha=100511d3`: 12_Reactions2 current;
     - one `all` run: section 6's numbers to within the pushes since.
  3. `CARD_GUARDS=report` for 3 days or 10 card pushes; read every post (a forgotten PNG shows as "PNG not exported
     with the PSD"; the comment says what `on` would re-export).
  4. `on`.
  5. Fold into Card sync at its cutover (section 11).
- **`CARD_GUARDS` switches push runs only.** A dispatch with `dry_run` off comments, posts and lands whatever the variable
  says, unset and `report` included: testers in the `report` phase dispatch dry (the default) to stay commit-free.
- 2026-11-12 (owner): report mode deleted; `CARD_GUARDS` is on or off (any other value = off), dispatches dry or on.

## 9. Runtime and cost on Actions

| Item | Estimate (Mac numbers from section 2; the runner is ubuntu-latest, 4 vCPU, assumed 1.5-2x slower per core) |
|---|---|
| Setup | blobless checkout of TTSCardMaker (1.1 MB, 2 s, as Card sync measured), sparse bot checkout (2 s), setup-python 3.14, requirements-cards.txt from the card workflows' wheel cache (~10 s; a cold miss builds the fork and pyoxipng, section 20); no fonts since 2026-10-24 (R7 dropped): about 30-45 s, and again in the post job |
| Per pushed PSD, check only | blob download 1.5-2 s (25-30 MB; font_check measured 1.4 s for 15 MB), open 0.6-1 s, the rules ~1 s, R10's composite compare 0.5 s: about 4 s |
| Per stale card | plus the old PSD and old PNG (~2.5 s), the fork's two renders of the changed layers' box (measured on the 34 replayed commits, section 17: 3.5 CPU-s median, 25 max on the Mac, so about 5-7 s median and 40-50 s for a whole-card box on the runner), the composites and record diff (0.5 s), the PNG write (~1 s): about 10-15 s, up to a minute; a new card renders the whole card once (10-30 s) |
| Typical push (1-3 PSDs) | about 1-2 min; with writes or anything to tell, the post job after the environment's 30-minute timer (no runner held) and ~1 min to set up and land |
| A batch push (50 PSDs, as the badge batch's) | about 4-6 min with their PNGs; 50 stale PSDs (the PNGs forgotten): about 10-25 min in 2 processes, inside Check's 90 |
| Whole-tree audit (`all`) | 813 downloads, 16 GB: 25-30 min (card-check's measured pass), plus checks in 4 processes (~10 min); the check job's `timeout-minutes: 100` (Check 90) |
| The 28 GB repo | never checked out: trees only, then blobs by sha for the touched cards. The alternative is the partial clone's lazy fetch of exactly those blobs (`git sparse-checkout set --no-cone <paths>` after a blobless clone), which costs no REST calls, for when the API quota gets tight |
| API (`GITHUB_TOKEN`, 1,000 requests an hour per repo, shared with card-check, font-check and card-sync) | per push: 1 commits read per commit, k blob reads (k = pushed PSDs + 2 per stale card), 1 comment (+1 edit), at land 2 activity/compare reads and n+3 writes for n files |
| Price | free: TTSCardMaker is public (checked 2026-10-22, `visibility: public`), so standard runners cost nothing. Since 2026-10-24 no runner sleeps out the window (the environment's timer holds the post job); until then the land step held one for about 31 min on every push with anything to tell or write |
| Storage | a re-export adds one PNG blob, under half a Photoshop export (5.7). A fix adds a delta of a few KB. Nothing is written for the common "PNG still current" case (2.3) |

## 10. Failure modes

| Case | What happens | Recovery |
|---|---|---|
| An unreadable PSD, a failed download, a crashed composite | the card's error told on Discord ("PNG not made" when it needed one) and in the comment; the others go on; check exits 0 so the post and the other writes still go out, then "Fail on card errors" turns the run red (its post went out: no failure alert, and no streak mark, so the next failure is told) | a dispatch with `sha` and `cards` |
| Not checked (the clone lacks the commit, the API is down) | exit 1, red run; "Tell Discord the run failed": one message to the standards channel per failure streak, no ping. The streak is the `card-guards-failure-told` artifact a run leaves when it sent the message or stayed quiet in a told streak: quiet only when the last finished push run left it and is not green (a re-run that passed keeps its first attempt's artifact; review 4: counting red runs hid a push after a red run that had posted its own lines) | re-run the job |
| A gate refuses | report line, Discord, no write | the author exports in Photoshop, or fixes the PSD |
| The author pushes again within 30 min | the older run drops the card's writes (superseded) and tells only its issues still open on the newer PSD (4.5); the newer run owns the rest: the export is made against the burst anchor when the old PNG shows it, else a G5/G6 refusal retries against it | none |
| The head moved during land (409/422) | retry from the new head; cards whose blobs moved stay out | none |
| The land step fails (API 5xx, a requests error such as a reset connection or a GET past its 3 tries, a bad file) | land never raises (review 3: any exception is the error), so landed.json, the comment's "Not landed: ..." and the settled post are written; the post tells each PNG not made and fix not made; red run, the plan in the artifact, nothing half-written (one commit or none) | re-run the job; the idempotent re-check writes only what is still due |
| The Land step is killed (job timeout, a runner lost) | no settled post: the check job's Follow up and Tell Discord do not run (section 23) and the run-failed message goes out | re-run the check job (its Comment step looks the told mark up) |
| The environment `card-guards-quiet` has no wait timer (not created yet, or deleted) | GitHub makes the environment on first use, with no rule: the post job starts at once and Land sleeps out the window (the behaviour before 2026-10-24). Deleting it fails every post job waiting in it | create it with section 20's command; delete it only with no push run waiting (section 20), else re-run their failed jobs |
| A run cancelled by hand | no message: the finish job's alert is quiet when no cancelled job ran to its timeout (the attempt's job list: check 60 minutes, checks 40; GitHub reads a timeout as cancelled; without the list, under 58 minutes since the check's Start), and leaves no failure marker; the comment says "The bot could not finish this push" when Land had begun (review 6) | re-run it, or dispatch |
| The comment call fails | red run; Land, the post and the writes go on (Land waits on Check only); a failed POST: Tell Discord's own comment carries the told mark, or it warns that a re-run would post again; a failed edit: the id is already out, so the mark is still set; with nothing to tell, the alert says the push "was checked, but its run failed"; the lookup is tried 3 times, then on a re-run or a dispatch counts as told (never a second post; the step's error says the push may be untold) | re-run once GitHub answers |
| The card sync does not start after a bot commit | red run; the comment says so, and the post gets a line for it when it fits (with nothing else to tell, the alert goes out); its cron catches up | re-run the job (it finds the writes landed and starts it again; review 6), run it by hand, or wait |
| A re-run (or a landing dispatch) cannot read the branch head | an earlier run may have landed the writes, so none is told as "not made" (Land's `--rerun`): the post keeps the card's other lines, the comment says "Nothing was committed by this run; an earlier run may have landed it" (review 6; a first attempt that cannot read it tells "PNG not made" as before) | re-run once GitHub answers |
| The author pushes the PNG first and the PSD a few minutes later | the PSD's push is a stale case whose PNG already shows the PSD: "PNG already shows the pushed PSD", nothing written (review 6) | none |
| Webhook down or the secret missing | `::warning::`; the comment stands | none |
| The fork pin missing or broken | `--help` fails before any card: red, nothing posted | fix the pin; card-edits.yml shares it |
| A PSD saved without Maximize Compatibility | since 2026-10-24 the PNG is made under the bake's own gates and the post says "no stored image to cross-check" (G2, section 20); a changed text the render does not show still refuses; guard 2 runs as ever | save with it on, or look the PNG over |
| A PSD written by a script without updating the composite | the render shows the new layers, the stale composite does not: G6 (b) refuses past the floor (a hidden title: the whole change disagrees); since 2026-10-23 a smaller disagreement is made and told (section 18) | export in Photoshop |
| The fork draws a changed area otherwise than Photoshop (a layer effect such as a drop shadow's edge, an outer glow, a gradient overlay) | since 2026-10-23 the PNG is made and the miss told in the comment and the bot commit ("made with a pixel difference ..."); past 25% bad G6 (a) or (b) refuses: no PNG, "export it in Photoshop" (section 18) | a fork fix; export in Photoshop when the miss shows |
| A wrong re-export that passed the gates | visible on the site; the commit lists it | `git revert` of the bot commit (PNGs only), then a fix |
| GitHub schedules late | n/a: push runs are not scheduled; only the Card sync fold depends on the cron | none |
| A burst of pushes | each its own run, so no report is lost (4.4); landing commits serialize by retry | none |
| A run re-run by hand | edits its earlier comment; posts to Discord only if the first run had not (the comment's told mark); after a landing, the bot's own blobs count as held: "already on the branch", nothing written or told again; its failure alert stays quiet once the push was told (the mark, looked up by the alert itself when Check failed and the Comment step did not run, or an earlier attempt's streak artifact); its quiet window counts from the push, not from the re-run | none |
| A dispatch with `dry_run` off while the commit's push run waits | refused before Check: a red dispatch run, nothing commented, posted or landed | dispatch again once the push run has finished, or dry |
| `CARD_GUARDS` typed `On` or `Report` | the job's `if` matches it in any case; Start lowercases `MODE` (`--mode` takes any case since review 4; Land's `[ "$MODE" = report ]` test is exact, and `land` refuses to commit a plan not checked with `--mode on`) | none |
| A bot commit (bake, Card sync, another guard run) changes a card's PSD in the window | no run follows it, so the card's lines are still told; its PSD fix is told as not made | none |

## 11. Folding into Card sync (`DATA_BUILD_ACTION.md` §6)

Card sync (every 30 minutes, at most one main commit) is the guard's natural landing slot. Its interval is the quiet window, so
the sleeping step goes.
- **Push run (stays).** `check` and the comment at push time. The plan goes to the artifact only. Without the sleeping
  step the one Discord post goes out at check time again (as before review 2), or Card sync's stage 0 posts it: to decide at
  the fold.
- **Card sync stage 0, guard (new, before bake).**
  - `python -m commands.card_guards land --local "$GITHUB_WORKSPACE" --since <manifest.guard_commit>`.
  - It re-derives the plan for the PSDs and PNGs people pushed since its cursor whose last push is at least 30 min old, with
    the same gates, and writes the PNGs and fixes into the run's local commit B.
  - The bake then skips those cards for this run (its `recent` gate would otherwise see them only after the push).
  - `manifest.guard_commit` advances only on a successful run, as `card_commit` does.
- **Effects.**
  - One main commit M per interval carries the bake's, the guard's and the save's files.
  - The guard's PNGs reach the TTS save through `pending.repin` as baked images do.
  - Guard writes are data-neutral (the reparse gate), so they add no changelog events.
- **When:** at Card sync's cutover (its step 8). Until then `card-guards.yml` lands by itself (section 4.5).

## 12. Workflow sketch (TTSCardMaker `.github/workflows/card-guards.yml`)

The 2026-10-24 layout; the post and tell jobs went into check on 2026-11-22 (section 23).

```yaml
name: Card guards
on:
  push:
    branches: [main]
    paths: ["**/*.psd", "**/*.PSD", "**/*.png", "**/*.PNG"]
  workflow_dispatch:
    inputs:
      dry_run: {type: boolean, default: true, description: "Job summary and artifacts only: no comment, no Discord, no commit"}
      sha: {type: string, default: "", description: "Check this commit as if pushed (against its first parent); empty = main's head"}
      cards: {type: string, default: "", description: "Only these cards (comma separated)"}
      all: {type: boolean, default: false, description: "Every card PSD: standards and PNG-vs-PSD, summary only (~813 downloads)"}
permissions: {contents: write, actions: write}     # commit and comment; gh workflow run card-sync.yml
concurrency:
  group: ${{ github.event_name == 'push' && format('card-guards-{0}', github.sha) || format('card-guards-{0}', github.run_id) }}
  cancel-in-progress: false
jobs:                    # three since 2026-10-24 (section 20): no runner sleeps out the quiet window
  check:
    if: >-
      github.actor != 'AutoCroissant' && github.actor != 'github-actions[bot]' &&
      (github.event_name == 'workflow_dispatch' || vars.CARD_GUARDS == 'report' || vars.CARD_GUARDS == 'on')
    runs-on: ubuntu-latest
    timeout-minutes: 100
    env:   # github, inputs, vars... only: OUT ($RUNNER_TEMP/guards) is set in the first step
      MODE: ${{ github.event_name == 'push' && (vars.CARD_GUARDS || 'off') || ((inputs.dry_run || inputs.all) && 'dry' || 'on') }}   # off | report | on | dry
    outputs: {mode, quiet_from, started, checked, comment, told, land, card_errors}    # the steps' (Start, Check, Comment, Plan)
    steps:
      - name: Start                                     # QUIET_FROM (a re-run's: the push), OUT, MODE lowercased; outputs too
      - uses: actions/checkout@v7                       # trees only: the diff, the pairing, no blobs
        with: {fetch-depth: 1, filter: "blob:none", sparse-checkout: "/.github/", sparse-checkout-cone-mode: false}
        # since 2026-11-10: depth 1; Bot start fetches the history beside it, History start joins it (History waits)
      - name: No push run in its window                 # a dispatch with dry_run off: refused while a push run of the commit (or a later one) is unfinished
      - uses: actions/checkout@v7                       # card_guards.SPARSE_FILES (requirements-cards.txt among them)
        with: {repository: bobberlington/AutoCroissant, path: bot, sparse-checkout-cone-mode: false, sparse-checkout: "..."}
      - uses: actions/setup-python@v7
        with: {python-version: "3.14"}
      # requirements-cards.txt from the card workflows' wheel cache (restore, build on a miss, install by name, save)
      - name: Check                                     # no --fonts since 2026-10-24 (R7 is font-check.yml's)
        working-directory: bot
        env: {GITHUB_TOKEN: "${{ secrets.GITHUB_TOKEN }}", BEFORE: "${{ github.event.before }}", SHA: "${{ inputs.sha }}"}
        run: python -m commands.card_guards check --repo "$GITHUB_REPOSITORY" --after "${SHA:-$GITHUB_SHA}" ... --out "$RUNNER_TEMP/guards" | tee -a "$GITHUB_STEP_SUMMARY"
      - name: Plan for the post job                     # land=true: something to tell (report) or write (on); card_errors
      - name: Fixes to land                             # the mark Card sync reads
      - name: Decided                                   # no-op: Card sync's wait ends here, not at the job's end (2026-11-07)
      - name: Comment on the commit                     # MODE report/on; a re-run edits its own comment
      - uses: actions/upload-artifact@v7                # card-guards: the plan and its files, for the post job
  post:
    needs: check
    if: "!cancelled() && needs.check.outputs.checked == 'success' && needs.check.outputs.land == 'true' && (mode report or on)"
    environment: ${{ (github.event_name == 'push' && github.run_attempt == '1') && 'card-guards-quiet' || '' }}   # the wait timer (25 min since P-1)
    runs-on: ubuntu-latest
    timeout-minutes: 75
    steps:
      - name: Work dir                                  # OUT
      - uses: actions/download-artifact@v8              # the check job's plan
      - name: Told before                               # the check's told; a re-run of this job alone looks the comment's mark up
      # the bot checkout, setup-python 3.14 and the wheels, as in check
      - name: Land                                      # sleep to the quiet mark (nothing left after the timer), recent check, one commit,
                                                        # discord-final.json; --dry-run in report mode; --rerun on a re-run or a dispatch
      - name: Follow up                                 # always(): a commit, fixes, or a re-run finding it landed: gh workflow run card-sync.yml
                                                        # -f bake=pending (not started: said in the comment and the post, red); the
                                                        # comment rewritten
      - name: Tell Discord                              # always(), not told before: discord-final.json only; URL never printed
        env: {WEBHOOK: "${{ secrets.DISCORD_STANDARDS_WEBHOOK }}"}
        run: curl -sS -o /dev/null -f -H "Content-Type: application/json" --data @"$OUT/discord-final.json" "$WEBHOOK" || echo "::warning::..."
      - uses: actions/upload-artifact@v7                # card-guards again (overwrite): the plan and what Land settled
  finish:
    needs: [check, post]
    if: always() && needs.check.result != 'skipped'
    steps:
      - name: Fail on card errors                       # the check's card_errors > 0: red (the errors were told)
      - name: Tell Discord the run failed               # a failed push run whose post did not go out, not told before (the comment's
                                                        # mark, looked up here on a re-run), not cancelled by hand (no cancelled job
                                                        # ran to its timeout): once per failure streak (the last push run's STREAK)
      - uses: actions/upload-artifact@v7                # STREAK (card-guards-failure-told), when the alert told or stayed quiet in a streak
```

## 13. Code plan

1. `commands/png_export.py`:
   - `composite(psd)`, `render_fingerprints(psd)` (the volatile-block list), `changed_layers(old, new)`,
     `photoshop_saved(old, new)`, `export(old_psd, new_psd, old_png, numbered) -> Export` (outcome, PNG bytes, D, the gates'
     numbers), `delta_transfer`;
   - tests: real pairs from the Desktop clone's object store (`replay_sel.json`: Dirty_Bed pixel-identical, Final_Dark_Mind_Eye
     max 4, God_Tamer current), plus synthetic PSDs for G2 and G7.
2. `commands/card_standards.py`:
   - `check(psd, rel, vocab, fonts, old=None) -> [Issue]`, `fix(path, issues, out) -> Fixed`, `BADGE_TAGS`, `WAIVED`;
   - tests: one card per rule from the clone, R9 on Clot_White (the txt2_repair test's card), and the BADGE_TAGS-vs-font test.
3. `commands/card_guards.py`:
   - `check` / `land` / `--whole-tree` / `--local`, the markdown, the Discord payload (no mentions, `flags: 4`, 2,000-character
     fit), `SPARSE_FILES`;
   - tests: the fake GitHub of test_card_check, the loop rules, superseded cards, the `--help` closure.
4. TTSCardMaker `card-guards.yml`, with `TTS/checks` step-order checks as for card-sync.
5. Order:
   - after release steps 1-3: integ landed, the fork tag, work/r5-bot with `icc_vote`;
   - the companion skill's push-guard paragraph and campaign §5 updated with the shas.

## 14. Ideas found on the way (for the tools and the fork; not scheduled)

- **The fork stamps XMP on save:** a new `xmpMM:InstanceID`, `xmp:MetadataDate`, and a History event "psd-tools". Then every
  writer is identifiable and G6 needs no referee for our own bakes. Today a fork-saved PSD looks like its last Photoshop save.
  It is our fork's change (no upstream PR).
- **A fork `render_fingerprint()` per layer** that ignores Photoshop's volatile blocks: the "what really changed between two
  saves" primitive. The data build's history (skip identical versions), the bake's `recent` and this guard would share it.
- **Composite-first previews.** The bake keeps Photoshop's pixels outside its region already. A website or Discord preview of
  a pushed PSD could show its composite at once, before any PNG exists (a preview only: guard 1's PNG is the fork's render,
  ruling 1).
- **Fork fixes that would lift guard 1's refusals** (section 17): the drop shadow's outer edge, the outer glow and the
  gradient overlay on type layers drawn as Photoshop draws them.
- **The PNG encoder:** the bot's PNGs are pixel-equal and about 1/3 the size of Photoshop 2023's (5.7). A standards rule could
  tell authors their export settings bloat the repo (report only).
- **R10 run in reverse catches "PNG pushed, PSD forgotten".** Commit 07589cc7 re-exported Asteroid_Field.png without touching
  its PSD (the L16 stale export). The new PNG matches the composite (max 1 level), so R10 passes it.

## 15. Open points

**For the owner to confirm before `CARD_GUARDS=on`** (each goes beyond the literal brief; everything else follows it):
1. **Decided (ruling 1, 2026-10-22): the PNG is the bake's fork render**, the composite only a cross-check that can
   refuse (section 17). Was: the stored composite written, the fork only a referee.
2. **The Discord post waits out the 30-minute quiet window, in report mode too.** font-check.yml, the model the owner named
   ("like we do for fonts"), posts at once. The wait lets a refusal be withdrawn when the author pushes the PNG, leaves a
   card pushed again to the later push, and tells the writes that did not land. Since 2026-10-24 (decision 5) the wait is
   the environment `card-guards-quiet`'s 30-minute timer on the post job: no runner is held (section 20).
3. **"Fix the easy issues" is R9 only** (6.3): the pin `cards-20261023` has `sync_story`. R11 is told, not fixed
   (`card_standards.AUTO_FIX`; its exact-name rename was deleted 2026-11-12).
   Report mode tells everything, the PNGs the bot would make included.
4. **Decided (rulings 2 and 3, 2026-10-22; decision 3, 2026-10-24): fonts in the standards channel, by font-check
   only.** font-check.yml posts there (`DISCORD_STANDARDS_WEBHOOK`, its role ping and wording kept); the guard told R7 in
   its own post too until 2026-10-24, when the owner dropped it (a font was told twice). card-check.yml posts in the
   standards channel too, no ping (owner, 2026-10-23); the parser's notes stay card-check's.
5. **The login** in "<login> pushed <card>": the commit author's GitHub login; for an author with no GitHub account, the
   pusher's login (7.3).
6. **The commit link.** The brief's line is "<GitHub login> pushed <card> with these issues: ..."; each line also ends with
   a masked link to the card's commit (`[7cb4c867](url)`), and a post too long for Discord ends "... and N more cards:
   [details](url)". Nobody is pinged and previews are off. Dropping the link is one change to `card_guards.LINE` (and the
   "more" line).

- **Questions on the rulings (2026-10-22, section 17)** for the owner:
  1. **Decided 2026-10-24 (decision 3):** the guard leaves R7 to font-check (section 20).
  2. The fork render refuses 9 of the 34 replayed commits (25 made), where the composite made all 34: accept, or start fork
     fixes for the drop shadow's edge, the outer glow and the gradient overlay first?
  3. **Decided 2026-10-24: keep.** Photoshop's image is used beyond refusals in one place: a PNG pushed before its PSD counts as "current" when it
     matches Photoshop's image where the fork draws the change otherwise (4 of 34; else "PNG not made" would be told for a
     PNG already exported). Keep?
  4. **Decided 2026-10-24 (decision 4):** render it with the bake's gates alone and tell "no stored image to
     cross-check" (section 20).
  5. "Parity vs the old PNG outside the PSD's changed layers" is built as the old PNG against Photoshop's image of the
     pushed PSD there (the merge keeps the old PNG outside R). The alternative, a whole-card fork render compared with the
     old PNG outside R, costs a full render (2.5, 5-14 CPU-s on the Mac) and refuses every card the fork draws otherwise
     anywhere.
- **Decided 2026-10-24 (decision 5):** the Environment wait timer (4.5) instead of a sleeping runner. The owner creates the
  environment once, after both branches land (section 20's command and landing order); until then Land sleeps out the
  window as before.
- Per-card standards waivers: `problems_ok` waives no standard since the review (16, change 1). Today it changes nothing (Pix,
  Tainted Lazarus and Twin Emperors report nothing, every issue under a class waiver). A per-rule field (e.g. `standards_ok:
  ["R5"]` in `CardEdits.TYPES`, the editor and build_site) is the owner's call.
- **R3 and R4's real issues, before `CARD_GUARDS=report`** (an unattended call on 2026-10-23, after the owner dropped their
  template layout; section 6.1): keep them as reports? Shadow_Duelist (a hidden Ability layer the card prints nowhere)
  is waived as one of the parser's `ABILITY_EXCLUSIONS`, so R3 tells only a card with several visible Ability layers or
  a hidden one with unread words; R4 tells only new cards and regressions. Dropping them is the R3/R4 block of
  `card_standards.check`.
- Choices beyond the literal brief, to confirm before `CARD_GUARDS=on`: numbered PNGs (A_Snack2.png) are re-made by
  copying the changed pixels into them (G8); R10 now stays in the comment (its Discord switch deleted 2026-11-12: 0
  flags in the last 10 pushes, 2 cards in the tree, Dark_Mind_Eye and Kel, whose restore is pending).
- The 57 cards within the bar but past 2 levels (2.1). With the fork render only the changed layers' box is replaced, so
  their other pixels stay as exported; G6 (b) still compares the change with Photoshop's image.

## 16. Build (2026-10-22)

**What exists** (nothing pushed, dispatched or posted; the Desktop clone was only read):
- AutoCroissant `work/push-guards`: `commands/png_export.py` (guard 1), `commands/card_standards.py` (guard 2),
  `commands/card_guards.py` (the driver: `check`, `land`, `--whole-tree`, `--local`), tests `test_png_export.py` (17),
  `test_card_standards.py` (24 with the parametrized ones), `test_card_guards.py` (31 after the second review). work/r5-bot is merged in for `icc_vote` (one conflict:
  `PARITY_MEAN_MAX` stays 2.0, the owner's value, with r5-bot's ICC constants added).
- TTSCardMaker `work/push-guards`: `.github/workflows/card-guards.yml` (section 12's sketch made whole). Its shape is pinned by
  `test_card_guards.test_workflow_shape` (set `CARD_GUARDS_YML` to the file until it is on the clone's main).
- Run: `python -m commands.card_guards check --clone <card repo clone> --after <sha> [--before <sha>] --out <dir>` writes
  `report.md`, `discord.json`, `plan.json`, `summary.json` and the artifacts (`files/`, `crops/`); `land --plan <dir>/plan.json`
  (commits only a plan checked with `--mode on`; otherwise pass `--dry-run` or `--local <clone>`).
  Scratch scripts and outputs: `~/Documents/Tools/wt/scratch/guards-build/`; evidence:
  `~/Documents/Tools/psd-research/evidence/push-guards-2026-10-22/build-replay-last10/`.

**Measured with the built code** (fork `cards` e0ea34f6, the Mac at load 75-115):
- The 34 replayed commits (2.2): 34 re-exported. The 31 Photoshop saves: 30 within 2 levels of the author's export, 9
  pixel-identical, the worst 4 levels (Final_Dark_Mind_Eye). The 3 bot bakes went to the referee and passed (Springtrap within
  2 levels; PoD09DDT and PoD10BFB max 49 on 0.3%, the bake's merged preview against its merged PNG). The PNGs weigh 66.0 MB
  against the authors' 169.9 MB.
- The whole tree at 6e50c3ee (812 PSDs, 1.7 s a card median): section 6's counts rule for rule. R1 129 cards, R2 15 (+1
  waived), R3 41 (+6 waived), R4 150 all waived, R5 15 (+8 waived), R6 2, R7 1 waived, R8 0, R9 6 to fix, R10 2
  (Dark_Mind_Eye, Kel), R11 0.
- origin/main's last 10 pushes, replayed:

| Push (UTC) | By | Run | Cards | Guard 1 | Writes | Discord lines |
|---|---|---|---|---|---|---|
| 18:13 6ba412ae..6e50c3ee | MichaelJSr | none (no PSD or PNG) | | | | |
| 17:57 c6dc6d08..6ba412ae | github-actions[bot] | none (bot push) | | | | |
| 17:56 7886ac43..c6dc6d08 | github-actions[bot] | none (bot push: the bake) | | | | |
| 17:00 5dd2a408..7886ac43 | MichaelJSr | none (no PSD or PNG) | | | | |
| 16:01 07589cc7..5dd2a408 | github-actions[bot] | none (bot push) | | | | |
| 15:18 38c55bd3..07589cc7 | MichaelJSr | check, 22 s | 19 (15 pairs, 3 stale, 1 PNG alone) | 3 current (God Tamer, Bubble, 12 Reactions2) | 0 | 1 (God Tamer: Ability outside Text) |
| 15:18 5034c4cf..38c55bd3 | MichaelJSr | check, 26 s | 19 pairs | | 0 | 0 |
| 14:44 56a79f4f..5034c4cf | MichaelJSr | none (no PSD or PNG) | | | | |
| 14:41 91fcda38..56a79f4f | MichaelJSr | check, 26 s | 39 pairs | | 0 | 5 (Ability outside Text) |
| 14:39 287e0e5a..91fcda38 | MichaelJSr | check, 36 s | 38 pairs | | 0 | 2 (Lothric, Jevil: "(Action)" not a badge) |

  No pushed PNG failed R10, and nothing would have been written. Every Discord line names a deviation the card already had
  before the push (none marked "(new)").

- The first dry dispatches of section 8, predicted by running them here:
  - `sha=7cb4c867` (Zomoroko's cooldowns (5)): 29 PSD+PNG pairs, no guard-1 work, R10 0 flags of 29 (as predicted). R1 flags all
    29 cards, each "(new)" (the cooldown tags typed in the text font); also R2 3, R3 2, R5 1. The post fits 6 full-sha lines,
    so the links now carry 12 hex digits (GitHub resolves them), about 8 lines, then "... and N more cards: [details](...)".
  - `sha=dc37f4ad`: God Tamer and Bubble "PNG still current"; one line (God Tamer, R3).
  - `sha=100511d3`: 12 Reactions2 current; 12 rule pages' PNGs match (R10); nothing told.

**Changes from the design, found while building:**
1. Per-card waivers: none. The build first read `problems_ok: true` as a blanket waiver of R1-R8; the owner approved that flag
   for parser problems only, so the review removed it (it changed nothing today: the three cards' issues are all
   class-waived, `test_problems_ok_cards_are_waived_by_class_only`). Open point in 15.
2. The Q2 class waiver includes Pix (a multi-creature card): R3 after waivers is 41, not 42.
3. R11's reparse gate refuses a rename that changes the bot's reading. The parser misses an `ability ` layer (trailing space),
   so renaming it changes the card's data: it stays a report. The bot never changes data on its own.
4. G6 also covers a tool save that moved no composite pixel but changed layers (a script that saved without a new composite):
   the referee renders the changed layers' box and refuses when the composite is stale (test on Mini Doomer).
5. "PNG still current", but the PNG and the composite were already outside the bar: told ("does not match the PSD, though this
   push moved no pixel"). Dark_Mind_Eye and Kel get this line when their PSD is pushed. A new PSD beside its PNG says "the PSD
   is new beside it", and gives the mean difference when no pixel passes the threshold.
6. A new PSD beside an existing PNG takes the ICC mode from that PNG's own vote.
7. A PSD pushed with its PNG deleted: the standards only, no PNG made (the deletion is the author's).
8. A rename (same blob) copies the old PNG to the new name and tells that the old PNG is left at the old name.
9. PNGs under `Types/`, `site/` or `TTS/` are not card PNGs (the paths filter still starts a run, which finds nothing).
10. The fixes run at check time, so dry and report runs carry the fixed PSD in the artifact; `land` only re-checks the blobs.
11. The commit comment goes up only when a card has something told, a write or an error (`summary.json`); the job summary
    always has the report.
12. The fork pin is `cards-20261023` (with `sync_story`), as card-edits.yml and card-sync.yml; R9 is a fix in `on`. Replay
    after the release (2026-10-22, main 7b48db05, blobless clone, `--repo`): of the last 10 pushes the Txt2 repair push
    (2 PSDs without PNGs) checks both as current (0 pixels moved, nothing re-exported, no R9) and tells one R1 issue
    (Springtrap's (OD) is set in the card's font); the pin push and 3 others are skipped by the paths filter, 3 bot pushes
    by the job's `if`; 07589cc7 tells God Tamer only, 38c55bd3 nothing. Evidence:
    `~/Documents/Tools/wt/scratch/guards-final/replay_on.log`. The replay found pool workers fetching blobs without the
    token (spawned processes skip main()); `_init_worker` now calls `token_from_env`. Earlier, measured at `cards-20261022`
    (0302b08b, review 2026-10-22): the 34 replayed commits give the same outcome, writer, changed pixels and truth max as at
    e0ea34f6 (34 of 34); the 3 bot bakes pass the referee (PoD09DDT and PoD10BFB max 0, Springtrap max 32 on 0.002%);
    test_png_export 17 of 17. Evidence:
    `~/Documents/Tools/wt/scratch/guards-fix/replay_at_pin.jsonl`.

**Review fixes (2026-10-22):**
- card-guards.yml set `OUT: ${{ runner.temp }}/guards` in the job's `env`, where `runner` is not allowed: GitHub rejects the
  whole file, so every push touching a PSD or PNG would show a failed run even with `CARD_GUARDS` unset. OUT is set in the
  Start step; `actionlint` passes (`test_workflow_lints`).
- A pair (PSD and PNG pushed together) planned its fixes against "no PNG", so `land` always dropped them as superseded.
  `_expect` now takes the pushed PNG's blob (`test_a_psd_fix_lands_beside_its_pushed_png`, and a real R11 fix of Mini Doomer
  landed end to end, `test_a_real_r11_fix_lands_for_a_pair`).
- The comment said "Fixed by the bot" before landing and was never corrected for cards left out; see 7.2.
- Bot commits by author only, a person's change in the range wins (4.3); a pushed PNG pairs with the PSD of its exact case
  first, and one that matches PSDs differing only in case is noted and not checked.
- The two png_export tests that need the fork's renderer skip without it; the change-control skill names card-guards.yml and
  its `SPARSE_FILES`; timeouts 120/90/60.

**Review fixes, second pass (2026-10-22):**
- A PSD added with its PNG (case pair, no old blob) got R4 waived as an existing card; `card_guards.added()` gives every
  added PSD the new-card rules (removed with R4 by 2ada357, back with R4's real issues the same day) (`test_a_new_psd_pushed_with_its_png_gets_the_new_card_rules`, measured first with God_Tamer's
  layers on a scratch repo).
- `card_standards.fix` named its temporaries by card key in a shared folder: two cards of one key in different folders,
  fixed at once in the process pool, could swap bytes. Each call now works in its own `mkdtemp` folder
  (`test_two_cards_of_one_key_fix_in_separate_files`).
- The Discord post moved from check time to after the quiet window (4.5, 7.3), and `land` never raises: a failed commit
  writes `landed.json`, `report-landed.md` (Not landed) and `discord-final.json` (what was not made), then exits 1. Follow up
  and Tell Discord run `always()`. A fix that does not land is told; a PSD fix rests on its PSD alone.
- `check` exits 1 when it cannot check, and a failed push run tells the standards channel once per failure streak.
- A re-run edits its comment and does not post twice (the comment's told mark); the steps' shell is run against a fake `gh`
  and `curl` in `test_workflow_posts_once_and_a_rerun_edits_its_comment`.
- Two quick PSD pushes without a PNG: G5 retries against the burst anchor (5.2), so the PNG is still made; since
  2026-10-24 (section 20) the export takes the anchor whenever the old PNG shows it, not the PSD before the push, with or
  without a stored image (`test_a_burst_of_psd_pushes_still_gets_its_png`; 4 hours apart it refuses as before).
- R10 and "current, but outside the bar" stay in the comment; report mode tells the fixable issues.

**Review fixes, third pass (2026-10-22):**
- `land` caught only `Transient` and `Refused`; a requests error (the commit POSTs, a GET past its 3 tries) escaped, no
  landed.json or settled post was written, and Tell Discord fell back to check's early post (refusals not withdrawn, the
  writes that never landed untold, the failure alert suppressed). It now catches every exception as the error, and Tell
  Discord posts `discord-final.json` only (`test_land_never_raises_and_still_settles_the_post`,
  `test_workflow_tells_only_the_settled_post`).
- A failed comment call skipped Land (no status function: an implicit `success()`); Land now runs on `!cancelled()` and
  Check's success.
- A card's error is told on Discord and turns the run red ("Fail on card errors"; `test_a_card_error_is_told_and_counted`).
- R10 alone (a PNG-only push not matching its PSD) never reached the comment: `summary.json` counts `comment` separately and
  the Comment step gates on it (`test_a_png_mismatch_alone_still_gets_its_comment`).
- A dispatch with `dry_run` off counted its own push as "a later push" and dropped every write; it now lands on the blob
  check alone (`test_a_dispatch_does_not_count_its_own_push_as_a_later_one`).
- A re-run after a landing rewrote the comment to "Not landed"; the bot's own blobs now count as held
  (`test_a_rerun_after_a_landing_says_landed_not_superseded`).
- A card's lines were dropped when a bot commit changed its PSD in the window; they now stand
  (`test_a_bot_change_in_the_window_keeps_the_lines`, `test_bot_changed_in_a_clone`).
- Head blobs are looked up in any letter case (`test_a_png_pushed_in_another_case_counts`).
- "Left without its PSD" and "left at the PSD's old name" are comment only, like R10.
- The login fallback is the pusher's GitHub login, not the git author name (`test_login_falls_back_to_a_github_login`).
- Section 9's timeout is 150, as card-guards.yml has it; the owner's items to confirm are listed at the top of section 15;
  the run-and-operate skill has a card-guards section.

**Review fixes, fourth pass (2026-10-22):**
- The failure alert's streak counted red runs, but four kinds of red run (a card error, a failed comment call, a failed
  commit, a failed follow-up dispatch) post their own lines and never send the alert: the next run that failed in Check
  was quiet and its push went unguarded with nobody told. The streak is now the `card-guards-failure-told` artifact, left
  by a run that sent the alert or stayed quiet inside a told streak, on a last push run that is not green (a re-run that
  passed keeps its first attempt's artifact; `test_workflow_failure_streak_counts_told_runs_only`, with the steps' `--jq`
  run by the real jq).
- A re-run of a red run whose push was told (a card error, say) sent "was not guarded" as a second post: the alert now
  skips a push the comment marks as told, and a re-run of a run that failed in Check finds its earlier attempt's artifact.
- The alert says "was checked, but its run failed" once Check passed (a failed comment call with nothing to tell).
- The Comment step piped the lookup into `head -n 1`: under pipefail a killed `gh` read as "no comment", so a re-run
  posted a new comment and told Discord again. The lookup is read whole; a re-run that cannot read it, or the earlier
  comment, counts the push as told (`test_workflow_comment_lookup_never_posts_twice`).
- A numbered PNG's refusal (G8) is withdrawn when the author pushes that PNG in the window, as the main PNG's is
  (`test_a_numbered_png_pushed_in_the_window_withdraws_its_refusal`).
- `summary.json`'s `comment` counted the context errors, so a standing font-index error would comment on every push; it
  counts cards only (`test_context_errors_alone_ask_no_comment`).
- A dispatch with `dry_run` off on a commit whose push run was still waiting posted and landed first, then the push run
  posted again: it is refused while such a run is unfinished
  (`test_workflow_refuses_a_landing_dispatch_while_a_push_run_waits`).
- `CARD_GUARDS=On` passed the job's `if` (expressions ignore case) and then failed argparse on every push: Start
  lowercases `MODE` (so Land's exact `--dry-run` test holds for `Report`), and `--mode` takes any case
  (`test_workflow_lowercases_card_guards`, `test_mode_takes_any_case`).
- A dispatch named an author with no GitHub account after the dispatcher: a dispatch passes no `--author`, so the git
  author name stands.
- The commit link in each Discord line is listed for the owner (15, item 6).
- `test_card_standards.test_r9_story_sync_on_clot_white` read the live clone, whose Clot White main's Txt2 repair
  (7b48db05) synced: it reads the blob at d8163103, before the repair.

**Review fixes, fifth pass (2026-10-22):**
- A re-run that failed in Check after an earlier attempt had told the push (the TOLD mark set, then red on a card error or
  a failed follow-up) sent "the push ... was not guarded" as a second message: the Comment step does not run after a
  failed Check, so the alert's `told` was empty. On a re-run the alert now looks up the comment's mark itself, with the
  Comment step's lookup and fail-safe (`test_a_rerun_that_fails_in_check_finds_the_told_mark`; the review's simulation,
  re-run with the mark seeded, stays quiet: `~/Documents/Tools/wt/scratch/guards-final/r5/sim.py`).
- The lookup is one call with the bodies (the mark on any guards comment counts), tried 3 times; a dispatch that cannot
  read it counts as told like a re-run (its commit's push run may have posted); the error says the push may be untold
  (`test_workflow_comment_lookup_never_posts_twice`).
- A failed comment POST left the post unmarked without a word: Tell Discord puts up a comment of its own with the mark, or
  warns; a failed edit still hands its id on (`test_workflow_tell_marks_a_comment_of_its_own`).
- A site build or TTS save that did not start after the bot's commit was told nowhere once the post went out: the comment
  and the post say so (`test_workflow_tells_a_site_build_that_did_not_start`).
- A re-run waits out the quiet window from the push (`test_workflow_a_rerun_counts_the_window_from_the_push`) and counts
  later pushes from now (`test_a_late_rerun_counts_pushes_from_now`).
- `land` refuses a plan not checked with `--mode on` unless `--dry-run` or `--local`: it reads only the plan's mode, then
  exits 2 with nothing written (on the Mac its token is config.py's: `check` then a bare `land` would have committed to
  TTSCardMaker; `test_land_commits_only_an_on_plan`).
- The alert's text says "until a push run succeeds or posts its issues" (a red run that posted its own lines ends the
  streak too); section 8 says `CARD_GUARDS` does not bind a dispatch; section 10's case row is exact.
- The `card-guards` artifact upload overwrites, as the streak's does: an artifact name is taken once per run, so a re-run's
  upload would otherwise fail with a conflict.

**Review fixes, sixth pass (2026-10-22):**
- Report mode never told a forgotten PNG: `told()` added only a refused export, so a PSD pushed without its PNG (export
  passing) told nothing, Land held a runner 31 minutes and posted nothing, and the comment said "PNG re-exported" although
  report mode commits nothing. Report mode now tells the PNG the bot would make ("PNG not exported with the PSD: export it
  in Photoshop"; a new card's, a rename's, a numbered PNG's), withdraws it when the author pushes the PNG in the window,
  and the comment says "PNG would be re-exported ... with CARD_GUARDS=on". Land runs in report mode only with something to
  tell (`test_report_mode_tells_the_png_it_would_make`, `test_check_end_to_end`).
- A re-run whose Land could not read the branch head told every write as "PNG not made: the bot's commit failed" and
  rewrote the comment to "nothing above was committed", though attempt 1 had committed them. Land's `--rerun` (a re-run
  or a dispatch) tells no write as not made when the head is unread, and the comment says this run committed nothing
  (`test_a_rerun_that_cannot_read_the_branch_tells_no_write`; the review's `guards-final/rv6/sim.py` case).
- A re-run never retried a site build or TTS save that did not start: Follow up starts them again when a re-run finds
  the writes already landed (`test_workflow_land_and_a_rerun_after_a_landing`).
- Cancelling a run by hand sent "was checked, but its run failed": the alert is quiet for a cancel before the job's
  timeout (`test_workflow_a_cancel_by_hand_sends_no_alert`).
- A PNG pushed first and its PSD a few minutes later in a push of its own: the bot re-exported the composite over the
  author's PNG (G5 passed, the PNG already held the change). `png_export.export` now finds the PNG current when it
  already shows the pushed PSD (`test_a_png_pushed_before_its_psd_is_current`, Photoshop-saved and tool-saved). Replayed
  on the 34 commits of 2.2: with the PNG forgotten, 34 of 34 still re-export; with the author's PNG pushed first, 32 of
  34 are current, and the 2 others are the bot bakes PoD09DDT and PoD10BFB (their merged PNG differs from the merged
  preview, 2.2), re-exported as before; bot commits are never guarded anyway. Evidence:
  `~/Documents/Tools/wt/scratch/guards-final/rv6fix/replay34.log`, `png_first.log`.
- R11 was fixed automatically, beyond the owner's "easy fixes only (today only R9 Txt2 sync)": it is told until the owner
  says yes (`card_standards.AUTO_FIX = ("R9",)`; `test_r11_is_told_until_the_owner_says_yes`; the rename's own tests and
  `test_a_real_r11_fix_lands_for_a_pair` switch it on).
- Section 12's sketch has the real MODE line (an `all` dispatch is always dry).
- Not this branch: `tests/test_metadata_edits.py::test_live_aliases_find_the_same_card_image_after_the_migration` fails on
  live data (KeyError 'grape juice.png'); the file is not in main...work/push-guards.

## 17. The owner's rulings, built (2026-10-22 ~23:00)

Nothing pushed, dispatched or posted; the Desktop clone was only read. AutoCroissant `work/push-guards` and TTSCardMaker
`work/push-guards` (origin/main merged into both first). Evidence and scripts:
`~/Documents/Tools/wt/scratch/guards-rulings/` (`replay34.py` / `replay34.jsonl`: the built code on the 34 commits;
`proto.py`, `why.py` and `why/`: the per-card diagnosis with crops; `png_first4.py`).

**Ruling 1: the PNG is a fork render** (5.1, 5.2, 5.5, 5.6).
- `png_export.export` renders the changed layers' box R of the old and the new PSD with `psd_edit.render_region` (the fork
  pin `cards-20261023`, the card's `icc_vote` mode) and merges the new render into the old PNG with `psd_edit.merge_png`;
  the bake's parity gate is G6 (a). `export_new` writes the fork's whole-card render.
- The stored composite never reaches a PNG. It refuses only: G2 (none to check against), G5 (the old PNG against
  Photoshop's image of the new PSD outside R; inside R when the baseline fails and the old composite disagrees too), G6 (b)
  (the new PNG against Photoshop's image wherever either moved), and it keeps a PNG pushed first "current" (5.3).
- Every refusal line starts "PNG not made:" and ends "export it in Photoshop" (`png_export.EXPORT`); it is told on Discord
  and in the comment as before. A G5 or G6 refusal is retried against the burst anchor.
- The referee (`png_export.referee`, `run_referee`) is gone: every PSD is rendered.

**Measured on the 34 replayed commits (2.2)** with the built code, the PNG withheld (`replay34.jsonl`; the Mac under load
115-138 on 24 cores, numpy single-threaded, 2 processes as the Action's pool):

| | Cards |
|---|---|
| PNG made (re-exported) | 25 of 34: 24 of the 31 Photoshop saves, 1 of the 3 bot bakes (Springtrap) |
| Against the author's own export | all 25 within the parity bar; 99.957% to 100% of pixels within 2 levels; max 0-2 on 6, under 24 on 23, worst 68 (Dirty Bed, a few pixels) and 32 (Springtrap). The composite build: 30 of 31 within 2 levels, worst 4 |
| Refused | 9 (below) |
| The author's PNG pushed first (in the tree) | 34 of 34 current, nothing told (4 of them by Photoshop's image, the change being one the fork draws otherwise) |
| Render CPU (both boxes) | median 3.5 s, max 25.2 s (Zero Two: a 2.6-megapixel box); the whole export median 5.7 s, 90th percentile 20.8 s, max 27.9 s; opening the PSDs 0.2-1.0 s |
| On the runner (ubuntu-latest, 4 vCPU, assumed 1.5-2x slower a core) | about 9-11 s CPU a stale card median, 40-55 s for a whole-card box |
| Bytes | 52.5 MB for the 25 PNGs, against 121.3 MB for the authors' exports |

Why the 9 refuse (diagnosed with `why.py`, the crops in `why/`):

| Card (commit) | Gate | Cause |
|---|---|---|
| Defcon Panda (1b4f36a0) | G6 (a), baseline 1.35% bad | the Ability layer's drop shadow: the fork draws its outer edge otherwise (a thin ring round every glyph) |
| Clock (a90761aa) | G6 (b), 3.6% bad | the same drop-shadow edge on the Ability text, and the changed smart object |
| The Radiance (bb44ec9e) | G6 (b), mean 3.84 | the title's outer glow drawn otherwise (14 records changed, the box is the whole card) |
| Pandamonium (38c55bd3) | G6 (b), mean 3.15 | the Ability text's gradient overlay, up to 9 levels off on every glyph pixel |
| Restrained (5c8cb87b) | G5, where changed (7.1% bad) | the old PNG was stale: the old PSD (its composite and the render) reads "(BOT) -1 Action", the old PNG "-1 Action" |
| 20 Creature Types, 11 Abilities5 (100511d3) | G6, "changed where the bot sees no layer change" | a type layer whose only changed block was `TySh`: its stored raster stayed, Photoshop's image moved (2,612 and 3,487 px outside R) |
| PoD09DDT (705e3d34), PoD10BFB (c9fc1bbd) | the same | bot bakes (never guarded): the bake patched the stored preview beyond the changed records' box |

- **Not the one-colour badge glyphs.** The fork draws a type layer from the raster Photoshop stored, so badges come out in
  Photoshop's colours: 15 of the 34 changed a type layer set in stoogedings, and every refusal among them has a cause
  above. The colour-glyph fork matters for the bake's own text, not here.
- So today about 1 in 4 forgotten PNGs would be "PNG not made: export it in Photoshop", where the composite build made
  all 34. Fork fixes for the drop shadow's edge, the outer glow and the gradient overlay would lift 4 of the 9.

**Ruling 2: font-check.yml posts to the standards channel.** Its Tell Discord step reads `DISCORD_STANDARDS_WEBHOOK`; the
role ping and the wording are `font_check.discord_payload`'s, unchanged. card-check.yml moved there too on 2026-10-23, no ping.
`test_font_check.test_workflow_shape` pins the secret (`FONT_CHECK_YML` points it at the branch's file until it lands).

**Ruling 3: R7 is told in the guard's post.** `card_standards.rule_fonts` no longer marks R7 comment-only; BabaUI stayed
waived until the owner added it on 2026-10-23 (TTSCardMaker 92b5ae6b), and no font is waived now. A missing font is therefore told twice in the standards channel: by font-check at once (role ping) and by the
guard after the quiet window (no ping).

**Tests** (fork venv; `CARD_GUARDS_YML` and `FONT_CHECK_YML` at the TTSCardMaker branch's files):
`test_the_png_is_the_forks_render_merged_into_the_old_png`, `test_a_new_card_is_rendered_and_cross_checked`,
`test_every_refusal_says_export_it_in_photoshop`, `test_the_refusals_of_the_replay` (Restrained G5, Defcon Panda G6 (a),
20 Creature Types G6, Defcon Panda's PNG pushed first current), `test_font_issues_are_told_in_the_standards_post`,
`test_r7_is_told_in_the_standards_post`; the real-card tests re-pinned to the render's numbers. The standards tests and
R10's read the cards at 6e50c3ee from the clone's history: the Desktop clone's later standardization commits changed
Dirty Bed, Blindness and Dark Mind Eye.

**Review fix (2026-10-23): a new PSD beside its PNG** (5.3, 5.5). `_beside` (a PSD added where its PNG is already in the
tree: the PNG pushed first, or a PNG-only card getting its PSD) pasted the fork's render wherever the render differed
from the PNG, so the fork's own drawing errors (drop shadow edges, glows) were the change, and a PNG that already was
the author's export was refused "PNG not made: the bot's drawing of your change does not match the PSD's own image", or
overwritten with the fork's pixels when within the bar. The composite build had found these current. Now D (where
Photoshop's image differs from the PNG past 2 levels) decides: no pixel past the parity threshold is current with
nothing rendered, and otherwise the PNG takes the render over D only, then G6 (b) over D. The review found 7 of 8 live
cards whose R10 passes refused this way (Defcon Panda, Mini Doomer, Militron, Poison Circle, Zero, Dirty Bed, Niko).
Measured with the fixed code (fork `cards-20261022b`, `scratch/guards-rulings/beside/`): those 7 are current, and so are
32 of the 34 replayed new PSDs beside the author's own PNG. Final Dark Mind Eye is one of the 32 (45 px of export noise,
max 4). The 2 left are the bot bakes PoD09DDT and PoD10BFB, refused G6 (their PNG differs from the patched preview by up
to 49; bot commits are never guarded). Beside the old PNG (a PNG-only card getting a newer PSD), 26 of 34 are
re-exported, all within the bar of the author's export (max 0-55, bad at most 0.0004%), and 8 refuse G6 for the causes
of the table above (Defcon Panda, The Radiance, Clock, Pandamonium 38c55bd3, 20 Creature Types, 11 Abilities5, the two
bot bakes). Whole-card render 1-16 s CPU a card (the Mac under load). Tests:
`test_a_new_psd_beside_its_own_png_is_current`,
`test_a_new_psd_beside_an_older_png_takes_the_render_where_photoshops_image_moved`,
`test_a_new_psd_beside_the_authors_png_is_current` (Dirty Bed and Defcon Panda, real blobs), and
`test_a_new_psd_beside_its_pushed_png_tells_nothing` (card_guards end to end). Left open: a tool save beside a PNG whose
stored composite was not updated reads as current (no old PSD to compare its layers with; the composite build did the
same).

**Before `CARD_GUARDS=report`:** merge both branches; the first dry dispatches (section 8); check one of the 57 "within the bar,
past 2 levels" cards in Photoshop (section 15).


## 18. The owner's ruling on pixel misses, built (2026-10-23)

The owner (2026-10-23 ~03:15): "let's not refuse bakes for failing the pixel check anymore. rather, we should improve
psd-tools and fix these as we come across them." For guard 1 the same rule as the bake: write the fork's PNG unless it is
grossly wrong, and tell the miss in the report and the comment. Built on AutoCroissant `work/soft-parity-guards` (from
`work/push-guards`); the bake's side is `work/soft-parity` (EDIT_PIPELINE_DESIGN.md §5 step 3). Nothing pushed.

- **Softened: the checks with the bot's drawing on one side.** G6 (a) the baseline, G6 (b) the cross-check, the new
  card's whole render (G6, 5.5) and the beside case's G6 (b) refuse only past `psd_edit.PARITY_FLOOR`: more than 25% of
  their pixels past 24. A miss of the bar under it is written; `Export.misses` keeps the measure and
  `png_export.miss_notes` words it: "made with a pixel difference (the old PSD drawn against the old PNG): bad 1.35%,
  mean 1.00, max 79", "(against the PSD's own image)" for G6 (b). The line goes on the card's guard-1 line in the comment
  and on the PNG's line in the bot commit, never on Discord.
- **A card drawn whole is held per box** (review 2026-10-23). Over the whole card a blank text box stays far under the
  floor: on real cards with the bake's hidden-layer simulation, Shield of the Guilty's Ability drawn blank was 2.32% of
  the card (mean 4.88), its Text group 3.01%; The Freezer's 7.67% and 10.11%; each was made with only a whole-card note
  (the old bar refused them all). So `export_new` and the beside case also measure each text and stat box (5.5): past the
  floor refuses (The Freezer's Text blank: its Ability box 34.9% bad), and a text box drawn blank refuses as the bake's
  blank render does (Shield's Ability: 10.57% of its box, 100% of its letters' pixels, refused; beside a PNG showing
  another ability, 11.65% over D, refused). Blank means both: the floor counted over the layer's letters (Photoshop's own
  raster of it), and no rendered pixel moves when the layer is hidden. Hiding alone misfired in the first sweep: Sabre's
  Ability layer holds no text and moves nothing, so empty layers are no box; a layer covered by a copy moves nothing
  either, but its letters show, so the letters' count keeps it a miss. A box missing the bar under the floor is told per
  box ("made with a pixel difference (the Name text against the PSD's own image): bad 1.92%, mean 1.55, max 217", The
  Freezer as a new card, whose whole card is within the bar); the whole-card note only when no box missed. The extra
  render (the box with the layer hidden) runs only for a box whose letters are past the floor. Like the bake's, the
  blank-box refusal goes past the owner's literal floor and is the owner's to keep or drop; a box drawn shifted or in a
  wrong font under the floor is still made and told. Measured on 114 real cards pushed as new cards (the bot-gate scan's
  80 parity misses and every fifth card it refused for structure; fork pin `cards-20261022b`,
  `scratch/soft-parity/newcard/sweep_{old,new}.jsonl`): all 114 made before and after; 55 now carry a box note (5 had a
  whole-card note); 98 of 712 boxes miss the bar, the worst 6.78% bad (PoD06Rainbow_Bloon's Health label), the worst
  letters 22.05% (the same box, drawn, so no blank); no hidden render ran; 23.8 s per card median both ways (the Mac
  under load).
- **Still refused, under the floor too.** G5 (outside R, and inside R when Photoshop's old image disagrees with the old
  PNG too): the old PNG was already stale, Photoshop's own image says so, and no psd-tools fix makes the PNG right. G6
  "changed where the bot sees no layer change": the PNG would not show the author's change (a type layer whose stored
  raster stayed), the guard's read-back floor. G2, G7 and G8 as before; the burst anchor still retries a G5 or G6
  refusal. Softening G5 as well, if the owner wants it, is one `_drawn` call in `export`.
- **Measured on the 34 replayed commits** (fork pin `cards-20261022b` at 90508839, `scratch/soft-parity/replay34_soft.jsonl`,
  the Mac under load): 29 PNGs made (25 before), 5 refused (9 before). The 4 that moved are the drawing misses of
  section 17, each now within the parity bar of the author's own export: Defcon Panda (baseline 1.35% bad, cross 12.79%;
  max 79 against the author's PNG), Clock (cross 3.6%; max 107), The Radiance (cross mean 3.84; max 48), Pandamonium
  (cross mean 3.15; max 9). Still refused: Restrained (G5, 7.1%), 20 Creature Types and 11 Abilities5 (G6, unseen), and
  the bot bakes PoD09DDT and PoD10BFB (G6, unseen; bot commits are never guarded). PNG pushed first: 34 of 34 current.
- **Tests** (fail without the change): `test_a_drawing_miss_under_the_floor_is_written_and_told` (one row 30 levels off:
  4.76% bad, made and told; ten rows: 47.6%, refused), `test_a_new_card_drawn_with_a_miss_is_made` (new and beside),
  `test_a_new_card_drawn_blank_in_a_text_box_is_refused` (Shield new and beside, The Freezer's Text group),
  `test_a_new_card_tells_its_missed_box` (The Freezer's title), `test_a_new_card_with_an_empty_text_layer_is_made`
  (Sabre),
  `test_g5_stays_a_refusal_under_the_floor`, `test_the_refusals_of_the_replay` (Defcon Panda now made, its baseline miss
  told), `test_a_drawing_miss_is_told_in_the_comment_and_the_commit` (card_guards: the comment, the bot commit's line,
  nothing on Discord).
- **A blank drawing** (review 2026-10-23; the bake refuses a missed box whose render shows no change, `work/soft-parity`):
  in `export` F empty while Photoshop's image moved is G6 "changed where the bot sees no layer change", refused at any
  floor; a card drawn whole (new, or beside its PNG) has no old render, so its boxes are checked instead (above).
  Not caught, unmeasured: one push that changes a layer the fork draws and a text layer it draws blank in the same box;
  F is the first layer's, and the cross-check over F and D can stay under the floor, so the PNG is made with the old text
  and the miss told. A tool save with a stale composite and a blank drawing has no F and no D: "PNG still current"
  (as before the ruling).
- **Open, not this ruling's:** `test_a_faint_beside_mismatch_note_names_the_case` fails on `work/push-guards` at 0b101e9
  already (BESIDE_CUT 8 makes its 10-level PNG re-exported, not current).

## 19. Lossless PNG recompression (owner, 2026-10-23)

The owner (2026-10-23 ~10:00): recompress the card PNGs losslessly on push (in the guards' bot commit) and once over the
existing ones (Photoshop's exports measured 4.8x too big, below). The thresholds (10%, 64 KiB) are ours; the owner set
none. Built on AutoCroissant `work/png-optimize` and TTSCardMaker `work/png-optimize` (card-guards.yml installs
`pyoxipng==9.1.1`; build_site skips recompressions in Image versions). The two land together: on a TTSCardMaker main
without it, `test_workflow_shape` and `test_a_recompression_is_no_new_image_version` fail. Nothing pushed.

- **oxipng** through `pyoxipng` (wheels for Python 3.9-3.13 on macOS and manylinux, so the Action's 3.12 took a wheel;
  3.14 builds it with cargo, as the Actions do since 2026-10-24, section 20). `png_export.optimize`: level 2, colour type, bit depth and palette never reduced (the bake
  and guard 1 read RGB and RGBA only; an opaque RGBA stays RGBA), no chunk stripped, 120 s at most per PNG. Pillow's
  `optimize=True` saved less (78.1% against 79.3%) and dropped pHYs; level 4 adds 0.3% for 1.8x the time.
- **Proof, per file, before any write** (`png_export.same_png`): IHDR byte for byte, the pixels PIL decodes in the file's
  own mode, and every other chunk in order: iCCP by its profile (oxipng re-deflates it and names it "icc", a label no
  reader uses), zTXt and compressed iTXt by their text, the rest byte for byte (pHYs, gAMA, cHRM, iTXt XMP, eXIf).
  8-bit PNGs only (all card PNGs are).
- **Measured** on the 30 latest card PNGs (Photoshop exports, zlib header 78 01: the deflate stored, IDAT as big as the
  raw pixels): 257.2 MB -> 53.1 MB (79.3%, 4.8x), 30 of 30 the same image; 440 of the 830 card-folder PNGs at origin/main
  a7d1fe56 carry that header.
- **The guards** (`card_guards`): every card PNG a push brought by a person (a pair's PNG, a PNG pushed alone, the
  numbered PNGs, a numbered PNG pushed alone: case `numbered`, or in the `png-deleted` entry when the push deleted the
  main PNG: one entry per PSD) is a write of kind `recompress` when it shrinks by more than `RECOMPRESS_MIN` (10%) and
  `RECOMPRESS_BYTES` (64 KiB); it rests on that PNG alone (a pushed numbered PNG has only its own writes rest on it: this
  one, or since 2026-12-25 a silent fix's redraw, `_pushed_pictures`: when the PNG shows the pushed PSD as its picture and
  nothing on it is visibly apart, else the PSD lands without the redraw and the PNG stays as pushed), lands in the one bot commit ("Card guards: 2 PNGs recompressed (push ...)", one
  `Recompressed: <path>` trailer each), is in the comment ("Fat.png recompressed losslessly (8.7 MB -> 1.8 MB, the same
  pixels)") and never on Discord, nor when it did not land. A failure (a blob unreadable, oxipng raising anything) is a
  comment note ("Fat.png not recompressed (...)"), never the card's error. The PNGs the bot writes (`png_export.encode`, a
  renamed PNG's copy) are recompressed too. Bot commits stay unguarded, so nothing loops. Replay of the push
  38c55bd3..07589cc7: 16 recompress writes (12 rulebook pages 6.2 MB -> 107-801 KB, 4 cards 8.6-11.6 MB -> 1.8-3.4 MB),
  Discord unchanged. oxipng takes about 4 s a card PNG on the Mac (the Action unmeasured), inside Check. Since
  2026-11-19 a push run (on) leaves them to a process of its own that the check starts as it ends (`check --recompress
  later`, nice 19: after `Decided`, beside Normalise; beside the check it slowed it); a pushed PNG not banded yet counts as
  a write to come for "Fixes to land", and Land joins them first (`join_bands`): the same commit, comment and post,
  `Decided` sooner.
- **The batch** (`python -m commands.png_recompress --clone <checkout> [--apply] [--report <json>] [--message <file>]`,
  nothing committed; `--message` writes the commit's text, one `Recompressed` trailer per PNG):
  run on a sparse copy of origin/main a7d1fe56 (scratch `followups/png/tc-batch`): 820 card PNGs, 4.47 GB; 686
  recompressed, 4.18 GB -> 1.14 GB (3.04 GB saved, 68% of all card PNGs); 134 kept (under 10% or 64 KiB, 23 MB
  possible); 0 not the same. An independent check (PIL RGBA and raw arrays, mode, size and info of every rewritten file
  against HEAD's blob) found 686 of 686 identical. 25 minutes on the Mac under load.
- **Landing the batch**: `--apply --message <file>`, then `git -c user.name=AutoCroissant -c
  user.email=autocroissant@gmail.com commit -a -F <file>` (the guards skip it). The trailers keep the website's Image
  versions as they are (TTSCardMaker build_site, site/NOTES.md §18): without them each of the 686 cards would get an
  AutoCroissant version identical to the one before, and a card with one version would start showing the block. The
  TTS save re-pins the 686 links and the site rebuilds. card_history's type-misread merge compares PNG blobs across a
  version's start, so a misread pair spanning the batch commit is no longer merged. The bake (`psd_edit.save_png`,
  card-edits.yml) still writes PIL's deflate.
- **Tests** (fail without the change): `test_recompress_keeps_the_image_and_its_chunks`, `test_same_png_tells_a_changed_pixel_or_chunk`,
  `test_recompress_wants_its_saving`, `test_recompress_leaves_16_bit_and_runs_without_oxipng`,
  `test_the_bots_own_pngs_are_recompressed`, `test_pushed_pngs_are_recompressed_in_the_bot_commit`,
  `test_a_recompression_rests_on_its_png_and_is_never_told`, `test_message` (the trailers), `test_workflow_shape`
  (pyoxipng), `test_the_batch_rewrites_the_heavy_card_pngs`, `test_the_batch_message_names_each_png_in_a_trailer`,
  `test_a_pushed_numbered_png_holds_back_only_its_recompression`, `test_a_deleted_png_and_its_pushed_numbered_png_are_one_card`,
  `test_a_failed_recompression_is_a_comment_note`, test_site_build's `test_a_recompression_is_no_new_image_version`;
  the replay and Mini Doomer's R11 now expect their recompress writes.

## 20. The owner's decisions of 2026-10-24, built

Built on AutoCroissant `work/py314` and TTSCardMaker `work/py314` (both from origin/main of 2026-10-24; nothing pushed,
dispatched or set). The two land together, TTSCardMaker first (below).

**1. Every Action on Python 3.14; card-sync in one environment; pyoxipng built from its sdist.**
- All eight TTSCardMaker workflows set up Python 3.14 in every job that runs Python: card-edits, card-guards (check and post
  jobs), card-sync, card-preview (the publish job too, its stdlib publisher run with `python -S`: no site-packages, as the
  runner's own python3 was), card-check, font-check, site, tts-save. AutoCroissant `tests/test_card_bake.py`
  `test_every_action_runs_python_314` pins it (no `python3 ...` on the runner's own interpreter either).
- card-sync.yml: one venv (`$RUNNER_TEMP/venv`) for the bake, the build, the save and the posts; the step "Python
  environment" runs `--help` on card_data, tts_save and card_bake before any stage. The builder/baker split (3.14 and 3.12)
  and its second cache key are gone; TTSCardMaker `TTS/checks/card_sync_steps.py` uses the one venv's path.
- The six card workflows share one cache entry: `cards-<hashFiles(bot/requirements-cards.txt)>-<OS>-<arch>-py<3.14.x>`.
- `requirements-cards.txt`'s pyoxipng marker: Linux x86_64 at any CPython 3.9+ (the Actions; 3.14 builds the sdist with
  Rust, which GitHub's ubuntu runners ship), elsewhere only where 9.1.1 has a wheel (3.9-3.13 on macOS, Linux aarch64,
  Windows). The jetson (Linux aarch64, 3.14) and the Mac (3.14) skip it: the bot never recompresses (png_export.recompress
  is the guards' and the batch's); `pip install pyoxipng==9.1.1` by hand builds it there with cargo (the oxipng tests and
  `png_recompress` need it). A Linux x86_64 machine on 3.14 without Rust would fail its install: none is ours.
- **Cold install, measured on the Mac (2026-10-24, scratch `py314/measure.sh`; fresh wheel dir, `--no-cache-dir`):**
  `pip wheel -r requirements-cards.txt` on 3.14.8: 16.4 s (14 wheels: the fork's clone and C build, numpy, scipy, Pillow,
  ...; pyoxipng skipped by the marker on macOS); on 3.12.15: 19.3 s (15 wheels, pyoxipng's wheel included). pyoxipng 9.1.1
  from its sdist on 3.14 with a fresh `CARGO_HOME` (every crate downloaded): 19.5 s. The offline install by name into a
  fresh venv (a cache hit): 10.7 s on 3.14, 12.0 s on 3.12. So a cold miss on the Mac is about 16 + 20 + 11 = 47 s; the
  same for each of the six workflows, which run the same install (card-sync now once instead of twice, card-guards in
  both its jobs, card-preview installs without pyoxipng but builds its wheel into the shared entry). **Only a runner shows**
  the runner's numbers: the Rust build on 4 vCPU x86_64 (the Mac has 10+ cores; expect 1-3 minutes), the git clone over
  the runner's network, and whether ubuntu-latest's Rust toolchain builds pyoxipng's crate set as is. card-preview's install
  step has a 5-minute timeout: watch the first cold miss there (the other five allow 10 or 15); any one of the six fills
  the entry for all.

**2. card-check.yml and font-check.yml install the fork.** Both check `requirements-cards.txt` out of AutoCroissant with
their bot files (`card_check.SPARSE_FILES` gained it; font-check's list is in `test_font_check`) and install it from the
shared wheel cache, as the other four do (`fork_install` checks all six), instead of stock `psd-tools fonttools requests`.

**3. Missing fonts are font-check's alone.** R7 is gone from the guard: `card_standards.rule_fonts` and `Context.fonts`
deleted, `card_guards.check`/`build_context` take no fonts and the CLI no `--fonts`, and card-guards.yml lost its fonts
steps (the 215 MB MDW/Fonts cache). Nothing else in the guards used fonts (guard 1 draws type layers from their stored
rasters); the bake's own font handling (`card_bake._fonts_dir`, `psd_edit.set_text_layer`'s FontMap, the preview's) is
unchanged. Tests: `test_fonts_are_font_checks_alone` (card_standards), `test_fonts_are_left_to_font_check` (card_guards).
font-check.yml's push paths gained `**/*.PSD` (Actions path filters are case-sensitive; the guard's R7 read upper-case
PSDs too; none on main today; `test_workflow_shape` in test_font_check).

**4. G2 rendered anyway.** `png_export.export`/`export_new` with no stored composite on an 8-bit RGB PSD
(`_no_composite` now refuses only a PSD that is not 8-bit RGB) go to `_unchecked`:
- an old PSD: the changed layers' box rendered for both (as ever), the bake's baseline (the old PSD drawn against the old PNG:
  past the floor G6, a miss told), the **re-read** (`png_export.reread`: every type layer whose drawn text changed and whose
  record changed past the VOLATILE blocks must show a change in the render, else "PNG not made: the bot draws nothing for
  {what} (and the PSD has no stored image to check it against); export it in Photoshop", the bake's blank render), the delta
  merge; the numbered PNGs as before. G5 and G6 (b) are skipped: they compare with
  Photoshop's image;
- a PNG pushed before its PSD (old PSD): current when, over the pixels the render moved, the PNG is nearer the new render
  than the old and either within the bar of the new render, or not past the floor against it while the old render is
  past the bar (the render-only half of `png_ahead`; review of 2026-10-24: it was re-exported over
  the author's export, or refused G6). The second half is Pandamonium 38c55bd3 with the author's export 85f8030a pushed
  first: the fork draws its gradient Ability up to 9 levels off (section 16), mean 3.15 over F with no bad pixel, the
  old render 82.4% bad, so `_within` alone missed it (re-exported 115,620 px over the author's export, 1,589 px of it
  past 8 levels, with a false "made with a pixel difference (the old PSD drawn against the old PNG): bad 15.58%" note);
  a stale PNG is nearer the old render by mean (the stale-PNG guard of both halves) and within its bar. Round 8: the
  half asked at most `PARITY_BAD_MAX` bad, so PoD06Rainbow_Bloon 38c55bd3 (0.80% bad, mean 7.41; the old render 35.6%)
  and Clot_White d8163103 (1.81%, 2.16 against 3.28%, 9.69) had their author's exports overwritten with a false miss
  note; now not past the floor, as `shows` holds the anchor (below, round 8). On the 34 replayed commits (scratch
  `py314/fix-r4/replay34_g2.jsonl`) all 34 PNG-first cases are now current, as on the checked path (33 before). Test:
  `test_a_png_pushed_before_its_psd_with_no_stored_image_is_current`;
- a new PSD beside its PNG: the whole card rendered (`png_vs_render`, the render against the PNG); current when no pixel
  is past BESIDE_CUT, as with a composite (the owner's 2026-10-23 ruling). Past it: **kept up to `KEPT_PX` (300) px past
  the cut, told (default 2026-10-24, owner to confirm)**: the PNG stays as it is, `numbers["kept"]` holds its px past the
  cut and the post tells `png_export.KEPT` ("PNG kept as it is: the PSD has no stored image, and the bot's drawing
  differs from the PNG in only N px, which may be its own drawing noise; if the PNG is out of date, export it in
  Photoshop") on Discord and as the comment's guard-1 line; nothing written. `after_window` withdraws the line as it does
  UNCHECKED's when the author pushed the PNG in the window. Past `KEPT_PX` the PNG takes the render where it differs past
  BESIDE_CUT, each drawn text layer shown (hiding it changes the render): new art, never a drawing miss nor a refusal
  (review of 2026-10-24: it was the "baseline", told as "the old PSD drawn against the old PNG" with a "made with a pixel
  difference" note, and past 25% a G6 refusal of new art: 52% of a card in `prove_beside_floor.py`); the text check is
  the gate. **Why a px count, not the whole-card bar** (review of 2026-10-24; first default: kept within the parity bar,
  told "too little to tell a change from its own drawing noise"): with no stored image the fork's noise and a small
  stale edit look alike, and the bar over a whole card hides thousands of px. The 34 replayed commits as G2 beside
  pushes (scratch `py314/adv-guards/replay34_beside_stale.jsonl`, `prove_kept_redraw.log`, `replay34_g2.jsonl`):
  - beside the PNG from before the edit, the bar kept 10 real edits stale: Militron 13,496 px, Tainted Isaac 12,004,
    Defcon Panda 10,851, Dirty Bed 8,750, Springtrap 8,206, Baba 6,405, Niko 2,609, 20 Creature Types 2,143, PoD09DDT
    1,727, PoD10BFB 1,684 (the kept PNG 0.03-0.44% bad, mean up to 0.79 from the author's export). Redrawn, all 10 land
    within about 0 of the author's export (bad 0.00-0.01%, mean at most 0.024; px past 8 levels: Dirty Bed 4, Militron
    1, Tainted Isaac 1, Baba 0), as do the other 24;
  - beside the author's own export (the checked path silent on 34 of 34), 9 pass the cut by the fork's noise alone:
    Oryx 2 px, Springtrap 12, Defcon Panda 33, Niko 80, PoD09DDT 98, PoD10BFB 161, Pandamonium 1,589, 20 Creature Types
    2,395, 11_Abilities5 3,312 (median 98). The 12-card sample below agrees (Sword 56, Defcon Panda 33).
  No count separates the two (20 Creature Types' noise, 2,395, passes its own stale edit, 2,143), so the cut errs
  towards the redraw: up to 300 px (six of the nine noise cases) the PNG is kept, told; past it every replayed stale
  edit is redrawn, and the three noisier current PNGs are redrawn within the bar of the author's export (a needless
  write, not a wrong PNG: Pandamonium 1,589 px, bad 0%, mean 0.007, max 9; 20 Creature Types 2,395, 0.010%, 0.024, 25;
  11_Abilities5 3,312, 0.049%, 0.033, 28). Re-run at KEPT_PX (scratch `py314/fix-r4/`): all 34 beside their pre-edit
  PNG redrawn, at most 0.049% bad and mean 0.23 from the author's export (`replay34_beside_stale.jsonl`); beside the
  author's export 25 current, 6 kept (2-161 px), 3 redrawn (`replay34_g2.jsonl`, `beside_author_redraws.log`). A stale edit of 300 px or less (a digit) stays stale, told. The earlier noise sample: on 12
  random cards beside their own PNG (cards-20261024, scratch `py314/final/beside_noise_seed1.log`) 2 pass 8 levels
  (Sword 56 px, max 11; Defcon Panda 33 px, max 17). Tests: `test_g2_keeps_a_png_beside_up_to_kept_px_and_tells`,
  `test_g2_keeps_the_authors_png_beside_its_psd` (Defcon Panda beside the author's PNG, stored image dropped: kept;
  Pandamonium's: redrawn within the bar), the beside half of `test_g2_real_cards_reread_the_parser_and_match_the_checked_png`
  (Dirty Bed and Springtrap beside their stale PNGs: redrawn within the bar of the author's export) (png_export),
  `test_a_png_kept_beside_a_psd_without_a_stored_image_is_told` (card_guards). **`png_vs_render` is not posted
  (default 2026-10-24, owner to confirm):** the guard-1 line "the new PSD drawn against its PNG: bad N%" is gone from the
  comment; the number stays in plan.json (`export.numbers.png_vs_render`), the JSON report, alone. It mostly measured the
  author's own change (`test_a_png_made_without_a_stored_image_is_told_not_refused`);
- a new card with no PNG: the whole render, each drawn text shown;
- the ICC mode (review of 2026-10-24): with no stored image there is no vote (`icc_vote` reads the stored image), so
  every card was drawn converted, and the 21 raw exports were redrawn beside their own PNG (Block_Hopper 1,480,242 px,
  51% of the card) or missed their baseline over an old PSD (Block_Hopper, Speed hidden: mean 9.14, told). With no vote
  and a foreign profile, `_render_voted` draws the card both ways (the old PSD over R against the old PNG's crop; beside,
  the whole card against the PNG) and votes as `icc_vote` does (round 7, `_icc_evidence`): over the pixels the two
  modes draw `ICC_MOVED` or more apart where one of them is within `ICC_MOVED` of the PNG, raw with `ICC_MIN_PX` such
  pixels and an `ICC_RAW_VOTE` share nearer raw, else converted; over an old PSD a box without that evidence votes over
  the whole old card first (`numbers["icc_vote"]`, `["icc_vote_card"]`). It kept the mode nearer by mean until round 7,
  which a near tie flipped: Tainted_Jacob 6c67b1fa (neither PSD stored: means 0.647 converted, 0.646 raw, no pixel the
  modes set 4 apart in the box) was drawn raw, 1,132 px past 24 levels from the author's export, and beside the
  pre-edit PNG Stranger 5a9e0fcf (893 px) and The_Forbidden_One 6d59c949 (1,004 px), where the modes differ only over
  the author's change, which neither shows. Now all three converted, 0 px past 24 (scratch `py314/fix-r7/`
  `e2e_jacob.log`, `stranger.log`, `forbidden_one.log`; the G2b replay `replay.jsonl`: only Tainted_Jacob's two rows
  moved; the 231 sampled beside cases `beside.jsonl`: only Stranger and The_Forbidden_One). No foreign profile, one render. Replayed on all 21 raw cards beside their own PNG, stored image dropped (scratch `py314/fix-r5/raw_beside_all.log`):
  all drawn raw, 14 current, 6 kept (29-201 px), Pessimism redrawn (4,216 px, max 26 from the author's export: the
  fork's noise past KEPT_PX, as Pandamonium's); Buzzo (voted converted) stays converted and current. Block_Hopper with
  Speed hidden and neither PSD stored: raw, baseline mean 0.39, the PNG the stored-vote export's pixel for pixel
  (`raw_stale_synth.log`). Round 7 re-run (`py314/fix-r7/raw_beside_all.log`): the 21 verdicts and modes as before.
  Tests: `test_g2_draws_a_raw_export_raw`, `test_g2_votes_the_icc_mode_as_icc_vote_does` (Tainted_Jacob);
- a burst (review of 2026-10-24): G2 has no G5 to refuse, so the burst anchor's retry never ran and run 2, checked over
  push 1's PSD, left push 1's change out (Niko, Name then Speed hidden: the Name still drawn, 19,954 px past 24 levels).
  A G2 export of a stale card with a burst anchor was made against the anchor, always (refused if the anchor's gates
  refuse). Test: `test_a_burst_without_a_stored_image_is_made_against_the_anchor` (card_guards).
  Round 6 of the review (2026-10-24): only when the old PNG shows the anchor rather than the PSD before the push
  (`png_export.shows`: both drawn over `changed_layers(old, anchor)`'s box, the PNG within the bar of the anchor's render
  where the two differ and nearer it by mean). A PNG pushed before its PSD shows the PSD before the push: over the anchor
  G2 refused G6 (a square recoloured, baseline 91.8% bad) or called the PNG current with a 4-px change missing, nothing
  told. On the 34 replayed commits with no stored image (scratch `py314/fix-r6/shows_real.jsonl`): the author's export
  (PNG first) never shows the anchor (34 of 34 keep the export over the PSD before the push), the PNG at the parent shows
  it on 33 (Restrained's old PNG never showed its old PSD: G5 on the checked path). Test:
  `test_a_png_pushed_before_its_psd_keeps_g2_off_the_anchor` (card_guards; both scenarios, v3 drawn).
  Round 7 (2026-10-24): **the anchor decides on the checked path too, and `shows` holds the PNG to the floor.**
  (a) `shows` asked the PNG to be within the bar of the anchor's render, and the fork draws some changes a few levels
  off or text without the preview's blends, so the PNG before a change was not read as showing its own PSD: Credit_Card
  5a9e0fcf (near bad 11.9%, mean 8.7; far mean 160), Dark_Ritual (0.93%, 0.70), Little_Guy (3.93%, 1.92), Pandamonium's
  own export (mean 6.2, max 9), and a G2 burst wrote the PNG without push 1's change, told only UNCHECKED (Credit_Card
  25,478 px past 24 levels over push 1's change). Now: nearer the anchor's render by mean and **not past the floor**
  (`psd_edit._past_floor`). Over all 711 history modifications (scratch `py314/fix-r7/shows_all.*`, against
  `rr-g2-real-1/replay.jsonl`): the author's export of v2 never shows v1 (693 of 693 in all three stored-image
  variants); the parent PNG is read as showing v1 on 683/682/682 of 704 (pp/pb/bb; 681/680/679 before); left: Spinni
  8af07bcd (the fork draws v1's box 67.8% bad against its PNG, v2's within 1.8) and 22_Negation 100511d3 with v2's
  stored image dropped (the fork then draws v1 and v2 the same there). The 34 replayed commits (`shows_both.jsonl`):
  the author's export shows v2 on 34, v1 on none; the parent PNG v1 on 33 (Restrained), v2 on none.
  (b) On the checked path the anchor was tried only after a G5/G6 refusal, and `export` returns current before G5 when
  push 2 moved nothing, while G5's bar over the card hides a small push-1 change. Now `card_guards._run` asks `shows`
  for every stale job with an anchor: when the old PNG shows it the anchored verdict is taken, a refusal too; else a
  checked G5/G6 refusal is retried as before (kept unless it refuses). The 251 real consecutive pairs as bursts
  (`py314/fix-r7/burst.*`, `burst_diff.txt`; push 1 superseded, the parent PNG left): every checked burst but The_Puppet
  (its PNG stale: G5, not shown) now takes the anchor; the 8 that ended "current" with push 1 missing (Tainted_Lost
  31,509 px past 24, Grimora 48,693, Dogma 67,079, The_Thin_Man 23,267, Tainted_Isaac, Tainted_Eden, Springtrap) are
  re-exported at 0 px past 24 from the author's export where there is one (Tainted_Eden over push 1's change: 82.0% bad
  before, 2.8% now), Clot_White refused G6 over the anchor (told, where it was silently current); the 20 re-exported
  without push 1 (Sweetheart 1,619, Kyle 1,263, Arachnophobia 954, ...) land at 0, YIIK_Panda at 6,668 (8,064 before);
  four G5 refusals became G6 over the anchor (The_Freezer twice, Greenpath, Infected_Crossroads: the fork's drawing),
  Stubborn_King and Utica_Stock_Exchange stay G5. The PNG-first scenario (S2) keeps every checked verdict. End to end through `card_guards.check`
  (`e2e_credit_card.log`, `e2e_dark_ritual.log`, `e2e_little_guy.log`, `e2e_tainted_lost.log`, `e2e_tainted_isaac.log`,
  `burst_e2e.log`, `burst_nudge.log`): anchored with its note on every path; over push 1's change Credit_Card 0 px past
  24 in all three variants, Dark_Ritual 0/0/16, Little_Guy 155/155/1,532 (checked, composite dropped, no stored image;
  the last two the fork's drawing without the stored images). Tests: `test_shows_the_anchor_the_png_shows` (Credit_Card
  both ways, with and without stored images; Pandamonium's export), `test_a_checked_burst_whose_last_push_moved_nothing_keeps_the_first`,
  `test_a_g2_burst_keeps_the_anchors_refusal` (an anchored G7 stays a refusal, never the export over push 1's PSD);
- the re-read's misfires (round 6, 2026-10-24): the full-history replay (711 PSD modifications, each with and without
  the stored image; scratch `py314/adv-r6/replay_all_g2.*`) found G2_BLANK on 6 pushes the checked path calls current
  or re-exports. Stat digits are read from marker layers that draw nothing (The Thin Man 59956ce4: 'Atk Dark/8' hidden,
  '7' shown, bbox empty; Tainted Eden and Tainted Isaac 7d4bce24; Sans 1b4f36a0's def marker refused its whole PNG), and
  a TySh-only text edit draws nothing new (Tainted Lost and Dogma 5a9e0fcf, title case under an all-caps style:
  `changed_layers` (None, 0)). The stat half is gone and a text counts only when its record changed; with nothing to
  re-read and nothing moved the PNG is current, as on the checked path. Re-run (scratch `py314/fix-r6/replay_all_g2.*`): no
  G2_BLANK anywhere; only those 6 verdicts moved (5 current, Sans re-exported, the checked PNG pixel for pixel). Test: `test_g2_rereads_only_texts_whose_record_changed` (The Thin Man and
  Dogma current; Green Mage and Sans re-exported, the checked PNG pixel for pixel);
- a text under the art (round 7, 2026-10-24): a visible text layer that the art covers (Wolfgang's Name under a smart
  object, Doctor Zomboss's second Name under 'Layer 2') moves no pixel when hidden, as in Photoshop, and G2_BLANK refused
  it on all three paths where the checked path makes the PNG or calls it current. Before G2_BLANK, `_covered` hides every
  visible layer drawn above the text (not its groups) and hides the text: when that moves the render the fork draws it
  and the art covers it, so it is no blank render (`_texts_drawn`, and `_unchecked`'s re-read through `_rereads`, which
  keeps each text's layer). Every other card at the clone's HEAD as a G2 new card (`py314/fix-r7/newcards.jsonl`): 407
  of 407 made (Wolfgang and Doctor Zomboss 0 px past 24 from their PNGs; 405 before); beside a PNG stale over 400 px
  both re-exported (`covered_beside.log`); Wolfgang's covered Name retitled: current, as checked (`wolfgang_stale.log`).
  The blank render on real cards still refuses (`test_g2_refuses_a_text_drawn_blank_on_real_cards`). Tests:
  `test_g2_a_text_under_the_art_is_no_blank_render`, the covered case of `test_g2_refuses_a_change_the_render_does_not_show`;
- round 8 (2026-10-24, scratch `py314/rr-g2-real-2/`, `rr-g2-synthetic-2/`; fixed and re-measured in `py314/fix-r8/`):
  (a) **the new PSD drawn as the bake draws an edited one.** The old PSD was drawn with its stored image's text blends
  (the fork reads straight or gamma per type layer off it), the new, with none, all in the gamma, so F took unchanged
  text edges: every card's first G2 push (all 813 PSDs have stored images). Forsaken_City 7fd2aa30 with the author's
  PNG first was overwritten (2,146 px past 8, max 40) with a false "made with a pixel difference" note; pushed stale,
  831 px past 24 from the author's export outside the change. `_render_like` now draws the new PSD with the old one's
  stored image as its text reference and its edited type layers (record changed, `_edited`) pinned to the gamma
  (`text_kwargs(..., edited=)`), as the bake renders an edited PSD that still carries its old preview; the fork takes no
  reference argument, so the old image is put in its reference cache (`_TEXT_REFERENCES`) for that render (all in the
  gamma when the old has none, or the fork lacks it). The reviewer's simpler shape (both PSDs in the gamma) was built
  first and replayed: it fixes Forsaken_City but loses the edited layers' own blend change, Withering 5c8cb87b 0 -> 1,664
  px past 24 and Dark_Ritual 0 -> 16 (`fix-r8/replay.jsonl`, `written_cmp.py`), so it was dropped. Over the 704 stale
  pushes (`replay_g2_B.jsonl`, `cmp_shapes.log`) the written PNGs move from the built ones only on Forsaken_City (831 ->
  0 px past 24) and Little_Guy (5a9e0fcf 211 -> 1,646, 09131c67 1,669 -> 3,315): there Photoshop re-blended the
  unchanged stat labels (SPEED, ATTACK, DEFENSE, HEALTH) in the gamma though their records did not change, so the
  author's export differs from the old PNG's kept pixels by up to 41 levels (`littleguy.log`); no file records that, and
  the delta merge keeps an unchanged layer's pixels, as the bake does. Softened 8af07bcd is now "already shows" as on the
  checked path; Shell_Shock 8af07bcd's parent PNG (G5 on the checked path, current with G2b already) is called current
  (it differs from the author's export by text edges only, max 40). `shows` draws both in the gamma unless both have a
  stored image (it holds the PNG to the floor, not to the blends): over all 711 the verdicts are those of round 7
  (`shows_all.summary`). (b) the render-only `png_ahead` half not past
  the floor (above). (c) **a style edit is told:** with nothing drawn moved but a drawn type layer's TySh (left out of
  `fingerprints` as VOLATILE), the PNG is kept and `png_export.RESTYLED` told ("PNG kept as it is: the PSD has no stored
  image, and the bot draws no change for {what}, which the push changed; if the PNG is out of date, export it in
  Photoshop"; `numbers["restyled"]`): 22_Negation 100511d3 restyled ten texts, Photoshop's image moved over 4,723 px, the
  checked path refuses G6_UNSEEN, G2 said "PNG still current", nothing told. Dogma-style case edits (TySh only) get the
  line too (**default 2026-10-24, owner to decide**), as do saves whose TySh bytes changed with no visible change
  (counts below). (d) **a changed colour profile refuses** (`G2_PROFILE`, gate G6): `changed_layers` cannot see an image
  resource, so Abigail with its 'Display' profile removed was current, or with a text hidden merged an unconverted patch
  into a converted PNG (19,033 px past 8 outside R); the checked path refuses G6_UNSEEN. No such flip in the 711-push
  history. (e) `_render_voted` votes the whole card only for a PNG of the PSD's size (a grown canvas raised ValueError,
  a card error). (f) `_covered`'s "not its groups" filter was dead (`descendants()` yields a group before its layers) and
  is gone. Tests (png_export): `test_g2_draws_the_new_psd_with_the_old_ones_text_blends` (Forsaken_City both ways, Withering),
  `test_g2_a_png_pushed_first_and_drawn_a_little_off_is_current`, `test_g2_a_style_edit_keeps_the_png_and_tells`,
  `test_g2_refuses_a_changed_colour_profile`, `test_g2_votes_over_the_box_when_the_canvas_grew`,
  `test_g2_beside_votes_by_the_pixels_one_mode_shows` (Stranger, The_Forbidden_One: round 7's `_icc_evidence` filter),
  `test_icc_evidence_counts_the_pixels_one_mode_shows` (the filter and `ICC_MIN_PX`), `test_shows_a_small_recolour_by_the_mean`,
  `test_shows_no_anchor_in_a_png_showing_neither` (`shows`' two rules), `test_g2_a_stale_png_within_the_bar_of_both_renders_is_not_ahead`
  (`png_ahead`'s mean), `test_g2_a_text_turned_to_opacity_0_is_reread`; (card_guards)
  `test_a_g2_burst_refusal_is_not_retried_when_the_png_shows_no_anchor`. Each of the 17 mutants of these rules fails a
  test (`fix-r8/mutate.py`, `mut_*.log`). PNG-first over all history (`pngfirst.summary` for G2b, `cmp_shapes.log` for
  G2): no write over the author's export in either (3 of 687 and 2 of 686 as built: Forsaken_City, PoD06Rainbow_Bloon,
  Clot_White). RESTYLED is told on 5 of the 17 stale pushes G2 calls current (`g2B_counts.log`): 22_Negation, the case
  edits of Tainted_Lost and Dogma, and Empowered and 12_Reactions2, whose TySh Photoshop rewrote with no visible change
  (the checked path current): a told line, no write.
  The 251 real pairs as bursts (`burst_B.summary`; the g2m variant `burst_g2m.summary`, on the gamma shape): every
  verdict count as in round 7; one more PNG past the bar over the change, Little_Guy S2 (1,646 px past 24, the stat
  labels above). Full suite: 1,602 passed, 97 skipped; test_token_picker 11 passed (`full-suite-B.log`).
The Export is `unchecked`; `card_guards` keeps `png_export.UNCHECKED` in the plan and tells it on Discord and in the comment
(report mode beside the PNG it would make): "no stored image to cross-check the bot's PNG against: save the PSD with
Maximize Compatibility on". `after_window` withdraws it, as a refusal, when the author pushed the PNG in the window or the
write did not land ("PNG not made: ..." alone). Tests: `test_g2_renders_anyway_with_the_bakes_own_gates`,
`test_g2_refuses_a_change_the_render_does_not_show`, `test_g2_still_refuses_a_16_bit_or_cmyk_psd` (a 16-bit RGB and an
8-bit CMYK PSD with no stored image refused G2_MODE through `export` with an old PSD, beside its PNG and `export_new`),
`test_g2_shape_and_region_gates_refuse` (G7), `test_g2_beside_updates_numbered_pngs` (G8 beside), the G2 halves of
`test_a_png_pushed_before_its_psd_is_current` and `test_a_small_recolour_beside_its_png_is_rendered`, and on real cards
`test_g2_real_cards_reread_the_parser_and_match_the_checked_png` (Dirty Bed's Ability and Springtrap's Name re-read; the
PNG the checked export's, pixel for pixel) and `test_g2_refuses_a_text_drawn_blank_on_real_cards` (G2_BLANK through the
three paths) and `test_g2_rereads_only_texts_whose_record_changed` (png_export; `test_g2_renders_anyway_with_the_bakes_own_gates`
also checks the numbered PNGs, G8, on this path), `test_a_png_made_without_a_stored_image_is_told_not_refused` (card_guards). No real card lacks a composite (812 of 812,
2.1), so no replay measures it.

**5. The quiet window is an environment.** card-guards.yml has three jobs:
- `check` (timeout 100): Start, the checkouts, the refusal of a landing dispatch, Bot commit (the AutoCroissant commit
  checked out, output `bot_sha`), the install, Check, "Plan for the post job" (`land=true` when report mode has something to tell or on mode something to tell or write; the card
  errors), Fixes to land, Decided, Comment, the `card-guards` artifact. It ends at once;
- `post` (needs check; only with `land=true`; timeout 75): `environment: card-guards-quiet` on a push's first attempt (a
  dispatch lands at once; a re-run waits from the push and counts later pushes from now), then Work dir, the artifact, Told before (the check's TOLD answer,
  or on a re-run of this job alone the comment's mark looked up again: never a second post), AutoCroissant at the check's
  `bot_sha` (main may move during the wait: plan and land come from one bot version), the install, Land (still
  `--quiet-from`: it sleeps only what the timer did not cover, all of it without a timer), Follow up, Tell Discord, the
  artifact again (overwrite);
- `finish` (needs both; always, unless the mode is off): Fail on card errors (the check's `card_errors`), Tell Discord
  the run failed (any job's failure: a step's `failure()` and `cancelled()` see only its own job, so the condition also
  reads `contains(needs.*.result, 'failure')` and `'cancelled'`; `test_failure_alert_reads_the_needed_jobs` evaluates it
  against the needed jobs' results. A cancel by hand is told apart from a timeout by the attempt's job list: a cancelled
  job that ran to its timeout, check 40 or post 75 minutes, is a timeout), the streak artifact.
Every behaviour of the window stays (a refusal withdrawn when the author pushes the PNG, a card pushed again left to the
later push, the writes that did not land told; a later push counted from the push, section 4.5, pinned by
`test_a_push_during_the_check_still_supersedes`); `test_card_guards.py`'s step harness runs the three jobs' shell
(`_guard_steps`, `needs.<job>.outputs` resolved through the job's outputs). To confirm on the first live run: that an
empty `environment` expression (a dispatch, a re-run) runs the job with no environment, and that the deployment record
the environment makes on each push run needs no `deployments` permission.

**The environment (the owner runs this once, at landing; nothing here ran it):**
```
gh api --method PUT repos/MichaelJSr/TTSCardMaker/environments/card-guards-quiet \
  -F wait_timer=25 -F can_admins_bypass=true -F deployment_branch_policy=null
gh api repos/MichaelJSr/TTSCardMaker/environments/card-guards-quiet --jq '[.name, (.protection_rules[] | {type, wait_timer})]'
```
The second line should show `{"type": "wait_timer", "wait_timer": 25}` (30 until P-1, 2026-10-25: the timer counts
from the check's end, Land sleeps to 30 minutes after the push; either value is safe). No reviewers, any branch (push runs are main's
only; the job takes the environment on pushes alone).

Undo, only with no push run waiting: GitHub fails every job waiting on a deleted environment's rules ("Any jobs
currently waiting because of protection rules from the deleted environment will automatically fail"), and every push
run's post job waits there about 30 minutes. Such a run gets no Land, no PNG and no settled post, and `finish` tells
"Card guards: the push by X was checked, but its run failed". So list them first and delete only when the list is empty:
```
gh run list -R MichaelJSr/TTSCardMaker --workflow card-guards.yml --status waiting
gh api --method DELETE repos/MichaelJSr/TTSCardMaker/environments/card-guards-quiet
```
Land then sleeps out the window again. If a run was waiting anyway, re-run its failed jobs
(`gh run rerun <id> --failed -R MichaelJSr/TTSCardMaker`, or "Re-run failed jobs"): attempt 2 takes no environment, and
Land sleeps only what is left of the 30 minutes from the push (`--quiet-from`), so at once past them.

**Landing order.**
1. TTSCardMaker `work/py314` to main: the workflows run with AutoCroissant main as it is (the old marker only leaves
   pyoxipng out on 3.14 until step 2: no recompression meanwhile; old card_guards still has `--fonts`, which the new
   workflow no longer passes: R7 is simply skipped). With no environment yet the post job starts at once and main's
   Land sleeps to 30 minutes after the push, so its window (`now()` back 30 minutes) is still right.
2. AutoCroissant `work/py314` to main the same sitting, rebased on main first (`git fetch && git rebase origin/main`; it
   was rebased onto 0c39135, then c249eba, on 2026-10-24, keeping main's pin `cards-20261024` under the branch's header and marker: a
   rebase that took the branch's side of that line would move every card Action and the bot back to an older fork; check
   `grep '^psd-tools' requirements-cards.txt` against main before pushing) (requirements-cards.txt's new marker re-keys the wheel cache: the
   next card run builds the six's entry, pyoxipng from its sdist). The guard modules are uncompiled and the bot never
   imports them, but the one-sitting deploy rule stands: pull, `build_ext`, restart on the jetson (nothing else changes
   there: the marker skips pyoxipng on aarch64).
3. The environment (the command above), only after step 2 and once every push run checked before step 2 has finished
   (its post job lands with the check's `bot_sha`, main's old Land). Not before: behind the timer main's Land starts
   about 30 minutes after the check ends, and its window counted from `now()` misses a push made during the check (the
   new Land counts a first attempt's from `min(now(), mark)`; `test_a_push_during_the_check_still_supersedes`). G9's blob check would
   still drop a content change; only a same-blob touch (a case-only rename) would slip. Until the environment exists the
   post job's runner sleeps out the window, as before 2026-10-24.
4. Watch the first runs: a cold wheel build (card-preview's 5-minute step), card-sync's one venv, then (after step 3) a
   push's post job waiting in the environment.


## 21. Fonts whose tables share data (2026-11-08)

Photoshop 2023 sets no type in a TrueType font with two table records on the very same bytes (EarthboundZero's bdat and
bloc on EBDT's and EBLC's: the 11 cards it could not save, TC ce778210; Fourside, Onett and Twoson the same). A font the
push adds or changes at the top of `MDW/Fonts` with such records (`font_check.shared_tables`) lands in the guards' one
commit with every table its own copy (`split_tables`: each table's bytes as they were, 4-byte aligned, the record
checksums and head's checkSumAdjustment computed again; names untouched): plan.json's `fonts` entry, a `font` write
resting on the pushed blob, silent (no comment, Discord or changelog event; the commit says "N fonts repaired"). Left as
pushed: a collection (.ttc: faces may share tables there) and a record over only part of another's bytes (Goudy-Bold's
glyf, too long: Photoshop sets it, and its split copy draws 3 pixels up to 17 levels apart, so it stays).


## 22. One standards post per push (2026-11-11)

Owner, 2026-11-11 (catalogue s1110/discord-msgs/CATALOGUE.txt, rulings 1, 2 and 7): the standards channel gets ONE post per
push, telling only what the push made new on a card, and one failure alert per broken push.
- The post: card-guards.yml's `tell` job (after check, checks and post; the check job's Tell Discord step since
  2026-11-22, section 23; whatever `CARD_GUARDS` says) runs
  `commands/standards_post.py` on the runner's own python3 (stdlib only, in `SPARSE_FILES`) over the guards' plan.json and
  landed.json and the two checks' report.json: "<login> pushed <card>: <notes>. [sha8](commit)" a line per card in path
  order (until 2026-11-12 a note two checks told was said once: R6 and the parser's DUPLICATE LAYER IDS were deleted then);
  the role pinged on the first line only when a font is missing; no previews. Once per push: the told mark on any of the
  bot's commit comments (the guards' comment, else the first check comment Tell Discord posts).
- New only, whoever pushed: a guards issue is told when `mark_new` marks it (or the card is new), worded without "(new)";
  a fix the bot could not make as its issue; a card check note or a missing font when the PSD before the push lacked it
  (`font_check.old_blobs`: the path's blob at before, else the same blob anywhere there, so an exact rename tells nothing).
  The comments and job summaries keep every note.
- Failures: finish's "Tell Discord the run failed": "Card guards failed on <login>'s push <sha8>: <failed steps> <run>"
  (the attempt's job list; a timed-out step so marked), no ping, flags 4; the failure streak and its artifact are gone. The
  shared marker: a commit comment holding `<!-- discord-failure-told -->` on the push's head; Card sync's alert reads and
  leaves the same, so a push broken in both is told once.
- Landing order: TTSCardMaker's BOT_FILES gains `/commands/standards_post.py` before AutoCroissant lands (card_guards and
  card_check import it; font_check only inside `discord_payload`, as Card sync and Card checks check font_check out alone).


## 23. Follow up and the post in the check job (2026-11-22)

actbake-1122 r4-0: the post and tell jobs are gone; the jobs are check, checks (a push only) and finish.
- Follow up, Told already and Tell Discord are check job steps right after "Comment on the commit", each under
  `!cancelled()` (they still run when Land breaks). Told before went: a re-run re-runs the check job, whose Comment step
  looks the told mark up. "Plan for the post job" is "Plan".
- "Checks' reports start" (after Landed, a push only, in the background): the checks job's end from the jobs API (every
  2 s, 10 s after 2 minutes, minute 50 of the job at most), then its card-checks artifact; Tell Discord joins it. With
  none (that job broke) the post goes out without its notes and is not counted as told whole, as before.
- The workflow's permissions are `{}` (each job its own); finish needs [check, checks] and reads checks' result and check's
  `follow` and `told`; its timeout table is check 60, checks 40. Card sync's and the site build's waits (Decided, Landed,
  Fixes to land, Start Card sync, Follow up by name) never waited for a job's end: unchanged.
- Measured on the 15 push runs since 2026-11-13: the post 13-26 s sooner on a push that lands fixes, the settled comment
  7-12 s sooner. Changed edge cases: a check job at its 60-minute timeout runs no Follow up and no post (the failure
  alert still goes out); a broken bot checkout in check loses the checks' notes from the post too; re-running a failed
  checks job alone posts nothing.
