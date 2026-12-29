# autocroissant-run-and-operate: update-stats-checks

Part of `autocroissant-run-and-operate`; index and scope: `../SKILL.md`.

## 7. Operating /update_stats

`/update_stats` syncs the bot's copy of the card data and says what changed (section 12); card commands do the same
on use. The card data is built by TTSCardMaker's Card sync Action with this repo's builder (`commands/card_data.py`;
what it re-parses, its gates, budget and history rules: docs/Campaigns/DATA_BUILD_ACTION.md §6, §7, §13,
§15). Until 2026-10-25 `/update_stats` parsed changed PSDs on the jetson and saved the pickles (the "legacy mode", its
commits-API lookups and the one-time history cleanup, `card_data.update`); that path is gone (autocroissant-failure-archaeology).
`site/Card Ratings.json`: card ratings from the TTS sessions, data only (the import `tts_ratings` deleted 2026-11-12); never read by the bot.

### TTS save (a TTSCardMaker Action since 2026-10-20; /update_tts_save from 2026-10-20 until its retirement 2026-10-25)

The Tabletop Simulator save lives in the card repo at `TTS/Impossibility Simulator.json` (`TTS_SAVE_PATH`).
commands/tts_save.py updates it: image links pinned to commit shas, renames followed, missing cards added to
complete decks (an empty one filled from a template card at its own Transform), new cards added to hand-picked decks
with `add_new_since`, Nicknames set to the website's names (each variant picture by its own PNG since 2026-10-25,
`tts_save.db_names`: A_Snack.png had read "Supper"), the global script written as `TTS/Global.lua` has it (since 2026-12-28 nothing generated goes into it). An existing card's
Description, GMNotes, Memo, Tags and scripts are the team's: never changed (role tags were cleared once, until
2026-10-22); new cards start with them empty.

- **The Steam Workshop item** (2202286126, "THE Card Game", the owner's account; since 2026-11-26): TTSCardMaker's
  Workshop workflow (`.github/workflows/workshop.yml`) uploads main's save after every Card sync run (workflow_run; a
  minute's wait, then until no Card sync or Card guards run on main is unfinished, 10 minutes at most; a newer run
  cancels a waiting one), as the BSON TTS itself uploads (`.github/scripts/workshop.py`) through TTS's own legacy
  update over Steam's CM network (`.github/workshop/steam.mjs`, node-steam-user; never
  steamcmd `workshop_build_item`: it converts the item to a folder item TTS can't load). Main's save always wins (hand
  uploads from TTS are replaced; the item is re-checked at least daily). The change note lists the card changelog's
  player-facing events. By hand: Run workflow, mode `upload` (forces), `check` (read-only login), `build` (artifact).
  Login token: `cd .github/workshop && npm ci --ignore-scripts && node mint.mjs` on the Mac (QR in the Steam app),
  about every 200 days only if auto-renewal fails; failures ping the owner in the standards channel once a day.
- **Automatic: TTSCardMaker's Card sync Action** (`.github/workflows/card-sync.yml`, its "TTS save" step, since the
  cutover 2026-10-24): one updater run per Card sync run with work, the save committed in Card sync's one main commit M
  (section 12; docs/Campaigns/DATA_BUILD_ACTION.md §6). Guarded pushes (P-2, owner 2026-10-25, amended twice): a push
  whose guards have fixes to land saves in the run their landing starts; when every fix keeps each card picture (the
  check job's "Pictures kept") the push's own lane saves at their Decided, alone, and that run re-pins after the landing
  (owner 2026-11-19); since 2026-11-21 (owner, TC d01f81cd, 79d79682) a push's lane whose own data commit comes before
  that Decided saves at once, fixes or not (its names are that commit's), and with fixes stops there. Each amendment
  accepts one more save commit and #github-updates post on such pushes (the save may show the pushed picture until the
  follow-up). Not yet proven live: the early save (the next guarded push whose guards re-export a PNG). tts-save.yml, described next as it ran until then, is deleted
  (ttscardmaker-companion §2.6 keeps its history). Until 2026-10-24 `.github/workflows/tts-save.yml` ran daily at 11:41 UTC when its inputs changed since the last successful run (a PNG, `TTS/decks.json`,
  `site/Card Edits.json`, the save, or the card browser's names: a hash of cards.json's png -> name map, cached per set
  the updater ran with; TTSCardMaker 075e6c43, 2026-10-22), or
  by hand (`workflow_dispatch`), it sparse-checks out the updater and its imports from `bobberlington/AutoCroissant`
  main (no config.py: github_api reads it in a try/except), runs `python -m commands.tts_save` on the checkout's save
  with the two env overrides `AUTOCROISSANT_LOCAL_DIR=$GITHUB_WORKSPACE` (where it reads `TTS/decks.json` and
  `site/Card Edits.json`) and `AUTOCROISSANT_HISTORY_CLONE=~/TTSCardMaker-history.git` (its own bare blobless clone;
  global_config.py reads both with `environ.get`), and commits the save as AutoCroissant when it changed (message:
  the updater's `_commit_message`, which it writes to `<stem>.message.txt`; since 2026-10-22). The report is the job log.
  The Action's own save commits don't count as changed inputs.
- **By hand: 'Run workflow' on Card sync in the Actions tab.** `/update_tts_save` (the bot's own run, committing through
  git_commit) was retired 2026-10-25 (branch `archive/discord-edits`); a reminder that still runs it says so.
- **`/update_stats` does not run it.** Until 2026-10-20 a changed-tree /update_stats queued a run
  (`save_affected` / `update_after_stats`); the Action replaced that and the code was deleted.
- **Players' download link:** `https://raw.githubusercontent.com/MichaelJSr/TTSCardMaker/<commit>/TTS/Impossibility%20Simulator.json`
  (the commit just made; with no change, the `main` link). The 5.5 MB save is never attached in Discord.
- **Rules file:** `TTS/decks.json` in the card repo (deck GUID -> folder globs, include/exclude, copies per card,
  `partial` for hand-picked decks; `add_new_since: <sha>` on a hand-picked rule adds every rule card the save at
  that commit lacked, renames followed (nothing is recorded: a card taken out by hand comes back unless the rule
  excludes it): the four "Creatures Developer Version" decks since 318001ea, 2026-10-22; a card of any hand-picked deck
  moved to other stars moves to the same version's (`where`) deck of those stars, at that rule's copies, a fresh
  CustomDeck id if its key shows another image there (Developer decks only until 2026-12-29: Steady Body sat a month in
  the Simple Version's 1★ items); with no such deck, and any other hand-picked card: stays; a rule
  without `count` leaves its deck alone). Edit it in TTSCardMaker and push; the Action
  picks it up. A rule that matches no PNG, or a malformed deck entry, leaves its deck alone and is listed
  under Errors. Rules only cover PNGs: a .jpg/.jpeg card in a complete deck is never removed.
- **Standalone:** `python -m commands.tts_save <save.json> --names <db/stats.json>` (from the bot's root; what the Action
  runs; the names come only from the card data since 2026-11-12, the website fallback deleted) updates a
  local file in place and, when it changed, writes `<stem>.<time>.bak.json`, `<stem>.report.md` and
  `<stem>.message.txt` (the commit subject) beside it. `TTS/decks.json` and
  `site/Card Edits.json` come from the checkout at `LOCAL_DIR_LOC` (else raw main / nothing).
- Save commits do not rebuild the card website (`paths-ignore: TTS/**` in TTSCardMaker's site.yml).

### Font check (/fonts, added 2026-10-21; the automatic path is a step of TTSCardMaker's card-guards.yml check job since 2026-10-25, font-check.yml before)

commands/font_check.py (card side: psd-tools + fontTools, no Discord or config imports; the bot never imports it since 2026-11-11) lists the PostScript names
a card's visible type layers ask for and which of them `MDW/Fonts` in the card repo does not supply. Hidden layers are
ignored; a font counts as present only when a face has exactly its PostScript name (no aliases or loose matches since
2026-10-23, owner). It reports and never rejects: a missing font is a message to a person, not a revert.

- **Automatic: the Font check step of TTSCardMaker's `card-guards.yml` `checks` job (a dispatch: its check job)** (font-check.yml until 2026-10-25;
  ttscardmaker-companion §3). On a push to main that changes a PSD or `MDW/Fonts/`, whatever `CARD_GUARDS` says, it uses
  the fonts folder (cached by its tree sha) and the guards' bot checkout (`card_guards.SPARSE_FILES`, the card packages from
  the shared venv cache), reads the push's PSDs by blob sha
  (`--repo --before --after`, each blob's sha1 verified), writes the markdown to the job summary and, when something is
  missing, comments on the commit and puts the fonts the push made missing on a card (its PSD before the push did not ask
  for them) in the standards channel's one post per push (the check job's Tell Discord, `commands/standards_post.py`, owner 2026-11-11:
  "<login> pushed <card>: the <font> font is not in MDW/Fonts (<layers>), bite this user. [sha8](commit)", role
  546427268751294475 pinged once on the first line, only then). A dispatch with `all` scans every card PSD by blob (~813 downloads).
- **By hand: `/fonts`** (anyone) reads the fonts report in the card data's manifest (`fonts`: written by the data build
  from psd_details.json, `font_check.fonts_report`; `card_sync.fonts_text`, section 12; since 2026-11-11, so the bot needs
  no psd-tools or fontTools): no PSD or font is downloaded. Reply: `**font**: card (layers)` per missing font, errors.
  (Until 2026-10-25 a legacy path read every PSD through the API with a per-blob cache, `font_names.json`; the jetson
  may still hold that file: delete it.)
- **Standalone:** `python -m commands.font_check --fonts <dir> --psd <files>` (the batch pre-push check), `--json <out>`,
  `--discord <payload out>` (this check's part of the standards post alone); `--help` lists the --repo options the Action uses.
  (`--all <checkout>` deleted 2026-11-12, owner: `/fonts`' report and the guards' `all` dispatch cover the whole tree.)

### Card check (added 2026-10-21; CLI only, no slash command; the automatic path is a step of TTSCardMaker's card-guards.yml check job since 2026-10-25, card-check.yml before)

commands/card_check.py (imports psd_parser, card_models, card_edits, font_check, github_api and global_config, nothing with
Discord or config; the guards' `card_guards.SPARSE_FILES` holds that closure) tells what the bot's parser and validator note about a card
PSD: the lines /update_stats prints for it (`NO STARS FOUND`, `NO STATS FOUND`, `HP/DEF/ATK/SPD NOT
FOUND`, `STATS TOO HIGH`, `UNKNOWN TYPE`; the parser's own, the first two, are also the website's Parser
notes, the validator's are printed only), after the card's `site/Card Edits.json` entry (`problems_ok`, `allow_high_stats`, `creatures` ...).
The second push-guard rule (docs/Campaigns/CARD_STANDARDIZATION_CAMPAIGN.md section 5). It reports and never
rejects: exit 0 always; an unreadable PSD, a PSD under `MDW/` or `Markers/` (no card) or a failed API call (a 5xx after the retries, no
network, a truncated tree) is one error line.

- **Automatic: the Card check step of TTSCardMaker's `card-guards.yml` `checks` job (a dispatch: its check job)** (card-check.yml until 2026-10-25, which
  also ran on `Types/` and `site/Card Edits.json` pushes and so checked nothing there). On a push to main that changes a PSD,
  whatever `CARD_GUARDS` says, it runs from the guards' bot checkout and the shared venv cache, and reads the push's PSDs by blob sha (`--repo --before --after`, `font_check.pushed_files`); `Types/`, the icon manifest and
  the edits file come from the tree at the pushed commit (`font_check.tree_blobs`). The markdown goes to the job summary; when a card has
  notes it comments on the commit and its notes the push made new (the PSD before the push lacked them; owner 2026-11-11) go
  in the standards channel's one post per push (`commands/standards_post.py`, posted by the check job's Tell Discord), no ping. The message pings nobody (`allowed_mentions` `{"parse": []}`): one line per card, "<login> has pushed <card name> with: <note>; <note>.", and last
  "The bot's next /update_stats prints these too; the parser's own notes (no stars or stats found, several creatures) also show
  on the website as Parser notes." (under 2000 characters; "... and N more cards" when cut). A push that changes only `Types/` or the edits file
  lists no PSD, so it reports nothing.
- **Dispatch:** Actions > Card guards > Run workflow with `all` reads every card PSD of the tree (~813 blob downloads, 16 GB, 25-30 min) into
  the job summary only (no Discord message or comment on a dispatch); without `all`, the head commit's PSDs.
- **By hand:** `python -m commands.card_check --psd <files>` (each file in the checkout of its nearest ancestor holding `Types/`: its path
  from there classifies it and that checkout's `Types/` and edits file apply; a file outside any checkout is `UNKNOWN TYPE`),
  `--repo OWNER/NAME --after <sha> [--before <sha>] [--whole-tree] [--clone <dir>]`, `--json <out>`, `--discord <out>` (`--all <checkout>`
  and the range reads without `--clone` deleted 2026-11-12, owner: the `all` dispatch checks the whole tree). On the clone at e4e0a58 the notes
  are Bubble and God Tamer `NO STARS FOUND`, 20 Creature Types `MISSPELT TYPE: tornado`, Tainted Lazarus, Pix and Twin Emperors
  `SEVERAL CREATURES` (gone 2026-11-08: every creature bakes), Computer Virus `HP/DEF/ATK/SPD NOT FOUND` (since 2026-10-26 one parse-time `NO STATS FOUND` instead, stored at its
  next re-parse; all four stats or a `creatures` edit answer it); Anubisath Guardian, Qiraji Soldier, Silithid, Mini Doomer and Royal
  Eradicator Main Cannon (`allow_high_stats`) are clean (`tests/test_card_check.py` pins these). On TTSCardMaker 07589cc7
  (2026-10-22) only Computer Virus has notes (812 PSDs); the test reads the three fixed cards' old versions from the clone's history.

### Card checks (TTSCardMaker card-checks.yml, 2026-11-07; AutoCroissant commands/card_checks.py, card_plates.py)

The automatic card flags, off Card sync's path: **hand** (the picture says other than the data, old-style bars, a stat
edit that can't bake), **bars** (special bars), **name** (website name, printed title and file name disagree), plus
each card's plate on the `plates` branch (the website's mock-up). Card sync starts it at a data job's start (it waits
for that job's Commit data); only PSDs or PNGs without a result are read, so a fixed card clears on its next push;
daily at 06:41 UTC (owner D18); a dispatch with `cards` re-checks those, `all` the whole tree in eight shards. Results
in `db/card_checks.json` on `data` (its own commits; gate G6 lets them by); the website shows them. No Discord, no
commit comment, no block. 2026-11-22 (data 85d6f44a, run 45111548362): 769 records, 0 hand, 33 bars, 0 name
(Beholster's names marked intended, TC b62f36de). Each record's `unredrawable`: the linked pictures Card sync could not
draw again if their file changed (`psd_links.why_not_redrawn`: a warp, smart filters, or a placement the redraw can't
reproduce), a hand note only once that file changes (`card_checks.LINK_STUCK`: '... Card sync could not draw it again
(<why>); update it in Photoshop.'). Since 2026-12-25 what Card sync's redraw refused (that, or a PNG that can't follow)
stays in the PSD's `db/links.json` record (`refused`: `psd_links._refusal`, handed over in the redraw's records.json): a
hand note, and not due again until the PSD, that file, one of its PNGs, the psd-tools fork or `psd_links.REDRAW_VERSION` (bump it
when the redraw can draw more) changes. Since the pin `cards-20261122` the fork draws Puppet Warp, a one-quad Perspective
Warp, Invert, Gaussian and Motion Blur, Mosaic on the canvas's grid, master-only Hue/Saturation, untinted Black & White
and Relative Selective Color (`SmartObject.can_draw_filters`), and 4 x 4 warpCustom warps (a file of another size only
on an upright quad, as Photoshop's Update): 46 pictures on 40 cards -> 1 (Burly Bomb's Reduce Noise). Since the pin
`cards-20261123` (baa9a901) also a Reduce Noise at Strength 10 alone (Preserve Details 0%, nothing else on; its filter
mask off or white): 1 -> 0 (Card checks 45169866141, cards='Burly Bomb', data b954baaf, 2026-11-23).

### Card timelines (2026-11-17)

Closed; the tools are on branch `archive/card-timelines` (2026-12-25). Built and published by hand on the Mac (`python -m commands.discord_preview build`, `check`, then
`python scripts/history_branch.py --push`); no workflow. Data flow: autocroissant-architecture-contract (d); design and
status: docs/Future/CARD_TIMELINE.md.

### PSD details (psd_details.json, added 2026-10-21; the data behind the website's card Details dropdown, plan item 23)

commands/psd_details.py (stock psd-tools; no Discord or config imports, like font_check) gathers one record per card PSD:
fonts of the visible type layers with their layers and a `supplied` flag (MDW/Fonts has the face; null when no index was at hand),
every type layer's text (2000 characters, `TEXT_CHARS`), font, size, colour and visibility, effects per layer (`(off)` when disabled), smart objects,
canvas (size, mode, depth, ICC description), type-icon style (images / tokens / mixed / none), the stat-row encoding per stat
(template / two-row / pixel / other / none), `FX:` and overlay word layers, the title layer the parser reads (2026-10-23: a
root `Name`, a layer named after the card or the one named after its own text is no deviation) and the Ability layers with the ledger's cheap deviations, and a
compact layer tree (80 children per group, depth 8). Records are keyed by the PSD's git blob sha
in the card data's `db/psd_details.json` (`{"version": 15, "cards": {sha: record}}` since 2026-11-22, the VERSIONs: autocroissant-config-and-flags; one card per line so diffs stay per
card; the AutoCroissant root file it was until 2026-10-25 is in git history).

- **In the build** (`card_data`, the Card sync Action): after each re-parsed card's parse, `_details` reads the same open
  PSD and the record is stored under the blob sha (a failure is one console line `<path>: details not gathered (...)`,
  never a failed build); the records are pruned to the tree's blobs and their `supplied` flags refilled from MDW/Fonts.
- **Readers:** TTSCardMaker's site build (from the data branch, one small file per card for the dropdown:
  ttscardmaker-companion) and `/fonts`.

