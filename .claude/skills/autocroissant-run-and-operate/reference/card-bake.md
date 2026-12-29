# autocroissant-run-and-operate: card-bake

Part of `autocroissant-run-and-operate`; index and scope: `../SKILL.md`.

### Card bake (the one runner is TTSCardMaker's card-sync.yml Action since the cutover 2026-10-24, card-edits.yml before; /bake_cards, the jetson's manual fallback, retired 2026-10-25)

The edit pipeline (`commands/card_bake.py`, docs/EDIT_PIPELINE_DESIGN.md) bakes the website's PSD-kind edits in
`site/Card Edits.json` (stats, name, ability text) into the card PSDs and PNGs, one commit per run (one per card until
2026-10-22). The bot never bakes: `/bake_cards` (commands/card_runner.py, design section 8 "Jetson") was retired 2026-10-25
(branch `archive/discord-edits`); card_runner.py, left with `bake_lock` and the startup temp-PSD sweep, was deleted 2026-10-25 (step 10).

- **No automatic bake in the bot (decided by the user 2026-10-21): the Action is the one live runner.** The bot never queues a bake on
  its own; `/update_stats` ends with the emoji sync and the card-list refresh. The `notice_edits` hook (a dry-run `bake_cards`
  queued at the end of `/update_stats` when `site/Card Edits.json`'s blob sha changed) landed and was removed the same day.
  Since the cutover (2026-10-24) TTSCardMaker's `card-sync.yml` bakes (its Bake step, `--local`, section 12): a run a
  card push starts (at once since 2026-11-03, owner; a 30-minute timer until then; the bake's grace `card_bake.RECENT` removed 2026-11-04) (its main lane; the data lane runs at once since 2026-10-25), a run it chains for
  leftover work, or its hourly safety cron (:17), with `--pending`; its main gate also goes for a put-off edit. card-edits.yml is deleted. From 2026-10-22 until then `card-edits.yml` baked live every 30 minutes when its gate (`card_bake.pending`: a PSD-kind
  edit without a refused verdict for exactly its values on the current PSD) finds work, bakes only those cards (`--pending`;
  a dispatch re-checks every card), at most 40 a run, and posts to Discord (`DISCORD_CHANGELOG_WEBHOOK`) when a streak of
  failed scheduled runs starts (once, not every tick); nothing in this repo triggers it.
- **`--local <clone>`** (2026-10-22, for card-sync.yml, the live bake since the cutover 2026-10-24,
  docs/Campaigns/DATA_BUILD_ACTION.md §6.3 stage 1): the tree and blobs come from that clone (blobless is enough; a
  missing blob by REST, never a lazy fetch) and the run's commit B is made there on `--head` (default its HEAD) and pushed
  by nobody; a checkout at `--head` fast-forwards to B. Same gates.
- **By hand: 'Run workflow' on Card sync in the Actions tab.**
- **What refuses since 2026-10-23 (owner):** a pixel miss no longer refuses. Only `psd_edit.PARITY_FLOOR` (more than 25%
  of an edited box past 24 levels), a blank render or a read-back that differs from the edit refuses; a smaller miss is
  baked and written in the bake report and the commit note. The bake also takes the layers it used to refuse
  (refused-layers): a printed-title layer named after the card (no `Name` layer, or outside the Text group) or, failing
  those, after its own text (title-own-text: Papyrus, Sans; the bake's rename after the new title went 2026-11-12:
  the layer keeps its old name and the parser reads the new title by its place (rule P)), and a single
  visible Ability layer under another name; since 2026-10-25 an ability over several layers is edited box by box
  (`parts`, `psd_edit.set_parts`, copies following; a plain edit there refuses at bake time: "N title layers", "N ability layers"). Text bakes are line-spliced (fork feat/line-splice): only the edited lines
  are re-set, so the rest keeps Photoshop's own ink. An edit takes the colour and style of what it replaces, part by part.
  A stat bar with a digit mask wholly off the canvas (Green Mage's four bars, the only ones) refused `unsupported-card`
  from 2026-10-23 until 2026-11-12 (the check deleted: no card has one).
- **Census fixes (2026-10-25, 1b17aba; deployed at 8b0ce02):** a stars edit moves a card out of any "N Stars" folder,
  debuffs too (`psd_edit.STAR_PATH`), except the folders whose stars come from the PSD; a copied smart object's star
  IDs are derived, so star edits on a PSD with several pictures bake; a type icon touching the title at the template's
  first spot bakes; an edited split title keeps its pieces (`PSDParser._named_pieces`); a hidden star layer
  of another size (Toy Freddy's 'star test') is no star of the row.
- **`+ability` (2026-10-25, f92fb5e; live since 2026-10-26, d7a6641e):** an ability added on the website to a card with
  no Ability layer makes one from the card kind's template (`psd_edit.insert_ability`/`add_ability`), flagged.
- **Ability FX layers (BUG 2, work/fx-rebuild, landed 2026-10-24):** an ability bake makes the card's `Ability FX: ...`
  layers again as Effect Layers.jsx's Update all does (badge layers apart: retired 2026-10-25, deleted, told): each cut in place over
  its words' new places, its own style and place kept (q6); a status layer stays on its status's own words (a numbered
  one renumbered, Standstill's `Frozen In Time#2` -> `#3`; "Frozen" made "Frozen In Time" drops the Frozen layer and
  makes a Frozen In Time one in the chart's style). The report says when a layer is deleted (its words left the text,
  or they are no longer its status: "'Frozen In Time' is no Frozen"), renamed (a phrase dropped or renumbered) or cut
  again clean. Since 2026-10-23 (owner) an FX layer whose style is no chart status's (Fire Staff's Smoldering stroke,
  Mr Krabs' `2T`) is rebuilt in its own style too, staying on its own words; a typed word joining such a layer is told
  ("... also covers the typed 'Smoldering', in its own style"; "moved to" when its old words left) and takes the
  phrase's colour (a stroke alone shows the fill). Where a layer can't follow its words (on Monkey D Goofy a whole-word
  "1" anywhere in the ability, an own-style phrase edited, deleted and typed elsewhere or glued into a longer word,
  a phrase the ability lacks) the layer is deleted, told, its words printing plain (owner 2026-10-24; they refused
  before); a "1" typed before its "1" renames the layer `1#2`.
  The commit line and the website's verdict reason carry the FX notes too.
- **Typed badges and icons (owner 2026-10-23, same branch):** a timing tag ("(1CD)", any case) or a token the icon
  font draws ("[fire]", "[fire:no]", "[Ice:Sticker]") typed anywhere in an ability is set in the stoogedings font at
  the card's own badge or token style (on a card with none, at the text's style, the font added to the PSD). Under an
  enabled Color, Gradient or Pattern Overlay on the Ability or its group every badge and `:sticker`, typed or kept, gets
  Stylistic Alternates: the icon font's one-colour shapes (owner 2026-10-25; ttscardmaker-companion §1.9).
  A typed "★" is set in the icon font (the gold star). A typed badge or token is unstretched (`unstretch`: its
  HorizontalScale set so it prints as the font draws it under the layer's scales, as designers set theirs; Monster
  Meat's [fire] printed 2.6x wide). Told, not refused (owner 2026-10-24): another badge or icon under a tinted Ability
  (an overlay for a colour icon, a Pin Light or other non-Normal blend for any: the Pin Light Isaac items), a `[type]` token on a card whose type icons are image layers in the text (Nebulous
  Precipice), letters left in the icon font it draws no badge of ("(1GCD)" cut to "(GCD)"; words typed in place of a
  whole badge or token, "Unknown" or "(abc)", take the Ability's own font and colour), a token the website shows as an
  icon but the font prints as letters ("[fire:]"), a typed character its font has no glyph for, a timing badge typed in a title (printed as plain words, as the website shows it). An edit
  keeps the card's own icon spellings ("[dark:sticker]" where
  the website shows "[dark]"). Typed `:glow`/`:darkglow` tokens bake on the `cards-20261024b` pin (its halo as
  Photoshop draws it). Also told: a title or Ability whose saved pixels are in another font than the layer names
  (`drawn_in_font`: Dull Knife, Shiny Knife, Dark Tentacle and Snow Angel's Omori titles). A text layer with tabs
  bakes (the fork lays Photoshop's 36 pt default stops). A
  deleted line or word is cut whole, so the text after it keeps its own colours and badge size; an Ability's new line
  printed past the old text onto the design below it bakes all the same (`ink_beyond`, 18 of 503 cards given a line).
- **An Ability's outline stays on the card (2026-12-29, `psd_edit.outline_on`):** letters on the card with their outline past a
  side the old text's cleared (Paralyzed's comma) move the lone Ability layer across by at most the outline (+6 px), after
  `fit_below`; letters off the card are set smaller as before, not moved (moved at its size, Burning's text ran onto the art).
  The verdict keeps the px (`ability_moved`) and the next edit moves it back first. Wider than the card with its outline:
  one FIT_STEP smaller (owner 12-29, `outline_fit`), then moved. Left: off that side already (the card maker's), onto more
  of the design, a box that wraps as wide again, stacked or with copies. The mock-up does the same (`pointFit`).
- **Content flags (owner 2026-10-24 ~18:30, same branch; the soft ones told nowhere since 2026-11-07, `psd_edit.SOFT_NOTE`):**
  "In general I do not want to refuse bakes": the editor
  previewed the edit, so a content problem bakes best-effort and is told as `<code>: <field>: <why>` in the bake report,
  the commit line and the baked verdict's reason (the preview's notes too): text that won't fit (`overflow`: off the canvas,
  more title lines, past the design below: `ink_beyond`), typed badges and tokens, FX layers that can't follow (deleted, told), font stand-ins (`font`: a face no
  file holds is drawn in the fork's stand-in, `font_map`), new validator problems (`validator: new problems: ...`), and
  a stale Txt2 story (synced by `txt2_repair.sync_stories`, told). Still refused: the waits (`head-moved`,
  `edit-changed`, `blob`, `capped`; `recent` removed 2026-11-04), impossible cases (no PSD, a numbered PNG copy, a creatures list setting the
  stats, a stat above 20), the bake's own checks (`bytes`, `region`, `size`, `shape`, `reparse` but new problems,
  `idempotence`, `parity` past the 25% floor) and what the bake can't edit yet (`unsupported-card`: split or several
  titles, stat bars painted into the art or a cell with no lit or dark picture, stars the layouts can't place clear
  of the title (layout support, docs/Finished/session-2026-10-25/LAYOUT_SUPPORT.md "Built", 2026-10-25), FX layers that are no pixel
  layers, two FX layers one name; `stat>10` on one bar row).
- **card-edits.yml** (deleted at the cutover 2026-10-24) was paused from 2026-10-22 ~21:5x (split titles would have baked wrongly, and B2 was rewriting the
  same cards) and re-enabled on 2026-10-23 ~10:36, pinned to `cards-20261023` (dry run 39996528699 dispatched then).
- **Previews (2026-10-23; TTSCardMaker's `card-preview.yml`, design section 16):** the website dispatches one card's edit
  (inputs `card`, `edit` JSON, `request` id) and the Action's read-only first job runs `python -m commands.card_preview`:
  `card_bake.bake_card` on that card alone, with the bake's gates, fonts, chart, vocabulary and fork pin, never committing
  to main. Its second job, the only one that writes, runs `python3 -m commands.card_preview_branch` (standard library, no
  install) to put `result.json` (state baked / redundant / refused / error, the bake's reason, notes, base blob shas, the
  edit as sent), `preview.avif` (720 px) and `before.avif` (the card before, for the Diff; `.webp` until 2026-11-10) under `previews/<request>/` on the orphan branch `previews`, one commit per run,
  rewritten as one fresh commit past 200 previews or 7 days. No Discord, no secret beyond GITHUB_TOKEN, nothing for the bot
  to do; previews are public like the repo. A red run is a bad request (nothing published), a bad edit (published as an
  input error) or a runner error, a failed install too (published as "try again"). By hand on the Mac, read-only on the
  clone: `python -m commands.card_preview --card "Mini Doomer" --edit edit.json --out /some/dir --clone
  ~/Desktop/TTSCardMaker` (stat 6-14 s, ability 26 s here; preview.png in the out dir is the full-size render).
- **Design and status:** EDIT_PIPELINE_DESIGN.md sections 8 (runner), 13 (S7) and 16 (previews); the PSD-edit ledger is
  docs/Campaigns/CARD_STANDARDIZATION_CAMPAIGN.md.

