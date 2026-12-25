# autocroissant-run-and-operate: card-guards

Part of `autocroissant-run-and-operate`; index and scope: `../SKILL.md`.

### Card guards (added 2026-10-22; TTSCardMaker's card-guards.yml Action; landed 2026-10-23 on AutoCroissant main 2ada357 and TTSCardMaker a7d1fe56, off while `CARD_GUARDS` is unset)

The push guards (`commands/card_guards.py` with `png_export.py` and `card_standards.py`; design and
failure table: docs/Campaigns/PUSH_GUARDS.md sections 8 and 10). On a push changing a card PSD or PNG: a PSD pushed
without its PNG gets the PNG the bake would make (owner's ruling 2026-10-22: the fork pinned at `cards-20261023`
renders the changed layers in the card's ICC export mode and the old PNG takes the change; the PSD's stored composite is
never written, only a cross-check that can refuse; a refusal is told as "PNG not made: ...; export it in Photoshop";
nothing when the PNG already shows the PSD, pushed before it, a new card's too), the pushed PSDs are checked against the
card standards (fonts, R7, until 2026-10-24: since then the font check's alone, branch work/py314) (the owner's easy fixes: R9's Txt2 sync until 2026-11-12, when R9 and its fix were deleted, owner; since 2026-10-25, R8's Single-line Composer, always set and never told: no comment, no post, only the bot commit's message "Single-line Composer on N cards"; box text that rewraps is redrawn and its PNG re-exported, as unsaid; R11 is told
(its exact-name rename was deleted 2026-11-12); R3 and R4 keep only the real issues, several visible Ability layers, a hidden one
with words the parser reads nowhere and a hidden or rasterized Name layer (kept unattended, for the owner to confirm): their
template layout was dropped by the owner on 2026-10-23), one commit comment, one Discord post to the standards channel
(`DISCORD_STANDARDS_WEBHOOK`; since 2026-11-11 ONE post per push with the card check's and the font check's notes, by the
check job's Tell Discord: only issues and notes new on a card, the role pinged only for a missing font) and at most one bot commit,
both right after the check since 2026-11-03 (owner: no wait, no environment; Follow up and Tell Discord are check job steps since 2026-11-22, the post and tell jobs before; `RECENT`, `QUIET_MARGIN` and `--quiet-from` removed 2026-11-04); until then after a 30-minute quiet window from the push (since 2026-10-24; from the push, not the check's end, since 2026-10-25, P-1:
the post job waited in the TTSCardMaker environment `card-guards-quiet`'s 25-minute timer, counted from the check's end, and
Land sleeps out the rest; no runner sleeps; a PSD saved without
Maximize Compatibility gets its PNG anyway, nothing told since 2026-11-07 (every save strips the merged image, the
render record keeps each card's look: psd_edit.use_record); docs/Campaigns/PUSH_GUARDS.md section 20). Since the owner's ruling of 2026-10-23 the bot's drawing refuses only past 25% bad;
a smaller miss is made and told in the comment and the bot commit ("made with a pixel difference ..."). On the 34
replayed commits the PNG is made on 29 and refused on 5 (PUSH_GUARDS.md sections 17 and 18). The comment and the post
carry each card's semantic PSD diff (`psd_diff`, 0a34292): "{login} pushed {card}{changes} with these issues: ...", the
changes cut to 120 characters on Discord and 600 in the comment. A new PSD pushed beside its PNG counts as current only
within 8 levels (`png_export.BESIDE_CUT`, owner); with no stored image, up to 300 px past it the PNG is kept, nothing
told (`png_export.KEPT_PX`; owner 2026-11-07: soft notes are no issue), past that redrawn.

- **The switch: repo variable `CARD_GUARDS`** (TTSCardMaker Settings > Variables, not a secret; any letter case). Unset or
  `off` (or any other value): the guards' own steps skip (the card and font checks in the same job still run and post at
  once). `on`: check, comment, post and land the PNGs and fixes. Rollout (owner, 2026-10-22): no variable, then dry
  dispatches, then `report` for about 3 days, then `on`; `report` mode was deleted 2026-11-12 (owner: only off/on, plus
  dry dispatches).
- **Dispatch (Actions > Card guards > Run workflow):** `dry_run` defaults to true (job summary and the `card-guards`
  artifact only: plan.json, report.md, discord.json, the planned PNGs and fixed PSDs, crops); `sha` checks one commit
  against its first parent; `cards` limits it; `all` audits every card PSD (about 40 minutes, always dry). `dry_run` off
  comments, posts and lands at once on the blob check alone (no quiet window), so it refuses ("still in its quiet
  window") while a push run of that commit, or of a later one, is unfinished: dispatch again once it has finished.
  `CARD_GUARDS` does not bind a dispatch: unset or off, a dispatch with `dry_run` off still comments, posts and lands. An
  author with no GitHub account is named by the git author name there, never the dispatcher.
- **Locally, read-only:** `python -m commands.card_guards check --clone <card repo clone> --after <sha> [--before <sha>]
  --repo MichaelJSr/TTSCardMaker --out <dir>` (any clone with the history; blobs it lacks come by API; without `--repo`
  it reads none of the icon font's earlier versions, so badge widths judge otherwise than the Action:
  ttscardmaker-companion §1.2), then `land --plan <dir>/plan.json --dry-run` or `--local <clone>` (commits there,
  pushes nothing). A bare `land` commits to TTSCardMaker with config.py's token, so it refuses a plan not checked with
  `--mode on` (exit 2). Needs the fork's psd-tools (`~/.venvs/ac-py314-fork`).
- **Re-runs:** "Re-run jobs" edits the same commit comment and never posts twice (the told mark on any guards comment;
  the lookup is tried 3 times, and a re-run that still cannot read the comments counts the push as told: neither its
  failure alert nor its post goes out, and its error says the push may be untold, so re-run again once GitHub answers).
  A re-run that fails in Check looks the mark up in the alert step, so a push already told gets no "was not guarded".
  The quiet window counts from the push, so a late re-run does not wait again. After a run that landed, the re-run finds
  its blobs on the branch ("already on the branch"), writes nothing and starts the card sync again with `bake=pending`
  (the first attempt's may not have started; the card sync's data commit starts the site build). A re-run (or a dispatch) that cannot read the branch tells no write as
  "not made" (an earlier run may have landed it); its comment says this run committed nothing.
- **Failures (2026-11-11):** a broken push run sends one message to the standards channel, "Card guards failed on <login>'s
  push <sha8>: <failed steps> <run link>" (no ping, no preview), unless its post went out whole and told it (a card error,
  a write that did not land) with the checks job, Follow up and Tell Discord sound. Once per push, across Card guards and
  Card sync: the alert leaves a commit comment holding `<!-- discord-failure-told -->` and posts nothing when one is there
  (no failure streak any more). A card the guards could not finish is told in the post and turns the run red ("Fail on card
  errors"); re-check it with a dispatch (`sha`, `cards`). When the card sync does not start after the
  bot's commit, the comment and the post say so and the run is red (its cron catches up; a re-run starts it
  again). Cancelling a run by hand (before the check job's 60-minute timeout, 150 for `all`, or the checks job's 40) sends
  no message.
- **Loops:** GITHUB_TOKEN pushes start no run (no actor filter since 2026-10-25); inside a range the guards skip the
  files only bot commits changed.

