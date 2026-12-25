# ttscardmaker-companion: font-variants-rollouts

Part of `ttscardmaker-companion`; index and scope: `../SKILL.md`.

### 1.8 Glow variants `:glow` and `:darkglow` (owner ruling 2026-10-22; branch work/glow-tokens, 2026-10-23)

`[x:glow]` is the color icon on a soft white halo, `[x:darkglow]` on a soft black one, for all 91 icons. Same grammar
as `:sticker`: any case, every separator, aliases. The parser reads both as plain `[x]` (§1.6); the website draws them
(and `:tint`, `:sticker`) with pictures made by the font build's own code since branch work/token-picker (§2.8).
Merged 2026-10-23 (TTSCardMaker and AutoCroissant branches `work/glow-tokens`).

**The model.** The owner's reference is Nebulous_Precipice's darkmatter icon layer, at origin/main blob 81bde4f7
(before the standardization hid it). Its effect is a Drop Shadow: white, Normal, opacity 80%, distance 0, spread 20%,
size 120 px, linear contour, layer knocks out shadow. The icon is 91×93 px and the text 95 px per em. On the card
(original PNG against the standardized one, where the layer is hidden) the glow's alpha is 0.46 at the icon's edge,
0.33 at 20 px, 0.20 at 40 px, 0.10 at 60 px and 0 by about 110 px. This emulation fits it with rmse 0.002: grow the
matte by spread × size, blur with a Gaussian of sigma 0.42 × (1 − spread) × size, multiply by the opacity.

**The size: 0.3 em (owner, 2026-10-23).** At token size the card's glow reaches 1.26 em. The first build cut it to
0.1 em (`GLOW_SIZE` 100), on the belief that Photoshop clips SVG glyphs to the line box. The Photoshop glow test of
2026-10-23 (`~/Documents/Tools/wt/scratch/rulings-0300/ps-results-1023/`: `glow_big_check`, `glow_1263_check`) drew
0.3 em and 1.26 em halos whole, past the line box. The owner then chose 0.3 em: `GLOW_SIZE` 300 units, the same spread,
opacity and model. The vertical metrics stay as they were.
`~/Documents/Tools/wt/scratch/rulings/glow/glow_size_comparison.png` compares the card, 0.1, 0.3 and 1.26 em.

**The glyphs.** Per icon: `icon_x.glow`, `icon_x.glow_bg`, `icon_x.darkglow`, `icon_x.darkglow_bg`, and one shared
`glow_space`. A token draws [halo, advance `GLOW_SIZE` − `SIDE`][color icon][`glow_space`]. It is 520 units wider than
the plain icon, so the halo stays inside its own advance. Each halo is a PNG (`GLOW_UPP` 12 units per px, RGBA; owner 2026-10-23 chose 12 over 8 from an estimate; measured after: 8 cost 0.53 MB more and looked the same) in an OT-SVG
`<image>`, one per icon and color. Its `glyf` is the whole halo's outline, so the non-SVG fallback is a blob, like
`:sticker`'s.
- **Nothing old changes.** The new glyphs come after the `.tk` glyphs and the two new lookups go last. Every old glyph
  id, glyf record, advance, SVG document, cmap entry and the eight old lookups stay byte-identical. The vertical
  metrics are unchanged; `head` yMin/yMax grow to −478/1120 (layout does not use them: the first baseline follows
  the `d` glyph).
- **Extension lookups.** The packer makes the two new lookups Extension (type 7): GSUB grows from 62 to 88 KB. They are
  separate because TOKENS alone (41 KB, one subtable) would have grown to 65 KB, near the 64 KB subtable limit.
- **Size:** 6,966,396 bytes (+1,230,192, +21%), build about 32 s of CPU; wall time follows the machine's load (75-110 s
  on a busy Mac, 2026-10-23).

**Proof, 2026-10-23** (old font 38a19d81 vs the 0.3 em font 3f6d3317, after the 0.1 em one 8a0d9d46 passed the same;
scripts `proof_tables.py`, `proof_hb.py`, `proof_ct.py`, `halo_geometry.py` in
`~/Documents/Tools/wt/scratch/followups/glow/scripts/`; the halo reach is `test_glow_halo_reach` in
tests/test_badge_parity.py):
- **HarfBuzz** (uharfbuzz 0.56.3), under default features, `liga` off and `rlig` off:
  - all 2560 glow spellings (every name and alias, 4 separators, 5 case mixes, both variants: 182 icon × variant
    pairs) shape to [halo, icon, `glow_space`], alone and in a sentence;
  - 1080 old tokens, 2530 badge spellings, 20,240 badge near misses, 8,654 glow near misses (`[x:glo]`, `[x: glow]`,
    `[x:dark glow]`, `[x:glow:no]`…), 6,129 card text lines (stats.pkl, old_stats.pkl, Card Edits.json, the
    standardization runs' texts) and 599
    random mixes shape exactly as before;
  - 4,401 random mixes with a glow token shape as before outside the tokens, and as the triple inside.
- **CoreText** (a Swift tool that loads the file, no install), `liga` on and off: the same sets, all pass.
- **Renders:** CoreText draws the halo whole, and clipping to the line box changes 0 pixels. Samples on four
  backgrounds: `scratch/rulings/glow/samples/`; 8 vs 12 units per px side by side (max 13/255 per channel at 100 px,
  5/255 at 30 px): `scratch/rulings-0300/samples/`.
- **Photoshop** draws the 0.3 em halo whole (installed 2026-10-23; `[darkmatter:glow]` at 100 px: 158 px wide, 112 px
  up and 48 px down from the baseline).
- **Strokes swallow it.** A layer or group Stroke outlines every bit of a halo's alpha, and 652 of 765 cards stroke
  their `Text` group. On Nebulous_Precipice (7 px black stroke) `[darkmatter:glow]` became a black disc with a thin
  white ring, nothing like the old icon layer's white glow, so the card was held (2026-10-23;
  `~/std-work-1022/glow/`, `review/three_way.png`; that folder was deleted 2026-11-10). `:glow` suits unstroked text; the std driver's token gate fails a
  glow token in a stroked layer.
- `[thunderfury blessed blade of the starseeker:darkglow]` has 52 characters inside the brackets, the longest token:
  `ICON_SCAN_PATTERN`, `psd_edit.TOKEN`, `type_emojis.TOKEN_PATTERN` and the site's `text.js` read 1-52 since
  2026-10-23 (48 before; `test_token_limit_fits_every_icon` keeps them in step with the manifest).
- **Bakes set glow tokens** since the fork's `cards-20261024b` (2026-10-24; before, it drew the halo as a solid block and
  the bake refused). A stroked Text group strokes the halo into a black disc, as Photoshop does. Under a tint a glow
  is told as any recoloured icon (owner 2026-10-24: content problems bake, told).

### 1.9 One-colour badges and stickers under overlays (owner 2026-10-25; landed, AC ce89e95)

A Color, Gradient or Pattern Overlay repaints every pixel of the layer, so a colour badge or `:sticker` printed as a
blob. The font now has a one-colour shape for each, picked by OpenType **Stylistic Alternates** (`salt`; Photoshop:
Character panel menu > OpenType > Stylistic Alternates). The text stays as typed, so parsers and searches see no change.
- Badge (341): `badge_*.salt`, a pill outline (`BADGE_LINE` 50 units) with solid letters, same advance. The owner picked
  this look (B) over a cut-out pill (A); the trial `ss01`/`ss02` are gone.
- `:sticker` (91): `icon_*.sticker.salt`, one plain glyph: an outline (`STICKER_LINE` 40 units, the outer edge of the
  sticker's outline) and the `:tint` icon inside, with a gap between. Same advance as the sticker.
- Both take the text color, so the overlay colors them like the letters. The timing colors are lost there (accepted).
- Default glyphs, SVG documents, cmap and default shaping are byte-identical; the 432 new glyphs and the two lookups come
  last. `stoogedings.ttf` 7,269,696 bytes.
- Photoshop keeps the flag only in the document's Txt2 story (feature key `28`, or `/StylisticAlternates`), never in
  the layer's TySh. The fork (branch `badgealt`) reads it there, shapes those runs with `salt`, and its
  `set_span_style(..., StylisticAlternates=True)` writes the story alone.
- The bake (AutoCroissant `psd_edit.one_colour`, `set_alternates`): an Ability whose layer or group has an enabled
  overlay (the layer's Effects switch on too) gets the flag on every badge and `:sticker` set in the icon font, typed
  or kept, and a typed character next to one loses it. A badge typed in a body font is left alone.
- Cards nobody re-bakes (owner 2026-10-30, Butterfly: a Photoshop re-save of its `Section` layers dropped the flag):
  the guards' silent pixel fix `overlay badges` (`card_standards.one_colour_badges`) sets it on every visible text
  layer under an overlay, those glyphs redrawn, the PNG re-exported; one `Card-sweep: overlay badges` commit fixed
  the cards already pushed.
- The badge FX layers (`Ability FX: (1CD)`, 31 cards, std-batch2 and queue A) are retired: an ability edit deletes
  one and says so. Word FX layers (`Ability FX: Burning`) stay as they were. TTSCardMaker `work/badgealt` drops the 31
  (one no-op ability bake each with the new font, on copies; 27 have an overlay and take the alternates). Binge Eater,
  Scapular, Black Hole and How To Jump have a blend and no overlay: without the layer the blend recolours their colour
  badges (Binge Eater's blue (1CD) pale cyan, the red (BOGT)/(ENDGT) pink); the bake's note says so; owner to accept. Their parses are unchanged;
  the goldens of Mini Doomer, Wham Bam Bone and Black Light Bulb need a blob re-pin (`tests/make_goldens.py`).
- The website's mock-up draws the same shapes when the details record shows such an overlay (`mockup.js oneColour`;
  `psd_details` marks every effect " (off)" when the layer's Effects switch is off: Springtrap, The Puppet).
  Under an enabled Gradient Overlay (`gradientOn`) its letters take the old ones' colours top to bottom (`erase`'s
  `shades`, 8 bands; 11-09); a colour from the edit or the card still wins, as in the bake.
- `MDW/Scripts/Effect Layers.jsx`: Add and Update all refuse a phrase that takes in a badge or icon (no new badge
  layers; Update all lists an old one as failed).
- Landing order: (1) fork: fast-forward `main` to `badgealt` (c17e0734), tag `cards-20261025b`, push both; (2)
  AutoCroissant: `requirements-cards.txt` pins `cards-20261025b` (an older fork raises ImportError in every bake that
  meets a badge under an overlay); merge, push, deploy the jetson with the re-pin; (3) TTSCardMaker `work/badgealt`.
- Developers must reinstall the font and restart Photoshop, or Photoshop shows the old glyphs.

### 1.10 Font rollouts: the card sweep and batch pushes (ring badges, 2026-11-04/05)

A badge change leaves the cards' badges drawn in the old font (other widths, other letters), so the cards are re-laid
by the guards' own pixel fix, run over the tree by AutoCroissant `commands/card_sweep.py`, and pushed in batches. The
ring rollout: 390 PSDs had badges at TC 0ade8c3d; 376 card PSDs re-laid (plus Stubborn_Queen.png), the 14 old rulebook
PSDs left alone.

**The sweep** (read-only on the clone; nothing committed or pushed):
`python -m commands.card_sweep run --kind badge-widths --clone ~/Desktop/TTSCardMaker --ref <font commit> --out <worktree> [--cards <names>] [--plan <file>] [--workers 4]`.
One kind per pass, one commit each, every commit carrying the trailer `Card-sweep: <kind>` (its art and text changes
stay off Discord, still on the Changes page); one PSD rewrite per card. **Every scripted TC commit that changes card
PSDs or PNGs carries that trailer** (`changelog.SWEEP_TRAILER`; sweeps, repairs, plumbing batches alike): without it
Card sync posts the cards as "New art" on Discord (2026-11-09: about 950 cards posted by mistake). It writes the PSDs and their PNGs (re-exported,
already oxipng'd) into the worktree at their repo paths (a sparse worktree must hold them) and a plan of the base blobs;
`card_sweep moved --plan <plan> --clone <clone> --ref origin/main` lists cards whose PSD or PNG moved since. Cards it
refuses: fixed in Photoshop on copies, timeboxed, no fix that makes a card unlike the rest; the rest go on the owner's
list (a CSV and its .md). Hand-exported PNGs are recompressed (`png_export.recompress`) before staging.

**Batches:** about 50 cards a push (1.1-1.3 GB with the PNGs, under GitHub's 2 GB; under 150 cards: the compare API
lists 300 files); each PSD touched once since the last data build; titles "batch n/N" with the real N; author
MichaelJSr, no attribution lines. A wording change rides as its own commit without the trailer, so Discord tells it.

**Each push** (scripts in `~/Documents/Tools/wt/scratch/ring-sweep-final/`: `batch_push.sh`, `reparent.py`,
`settle.sh`, `chain.sh`; bash, not zsh: zsh arrays start at 1; every git call with `GIT_NO_LAZY_FETCH=1`):
1. No run still open; `git fetch origin main` (trees only); none of the batch's paths moved on origin/main since the
   font commit (else leave the card out or sweep it again; never settle a binary conflict with the batch's copy).
   Watch the disk: once a re-parented batch has landed, the next fetch's `index-pack --promisor` repacks the local
   objects the fetched commits point to, so each fetch wrote the last batch's card folders whole into a new ~6.3 GB
   promisor pack, mostly duplicates (2026-11-05, git 2.56).
2. Reparent, never rebase: Card sync commits land on main between batches, so `reparent.py <origin/main> <old base>
   <old head>` replays the batch's commits onto it by plumbing (read-tree the new parent into a temporary index,
   `update-index --index-info` with each commit's changed entries, `write-tree --missing-ok`: on the partial clone the
   index holds blobs only the remote has; `commit-tree` with the same message and author; each new commit's diff
   asserted equal to the old one's). No blob is read.
3. The guards' dry check against the new parent, from AutoCroissant at what its main holds:
   `~/.venvs/ac-py314-fork/bin/python -m commands.card_guards check --clone ~/Desktop/TTSCardMaker --repo
   MichaelJSr/TTSCardMaker --author MichaelJSr --before <origin/main> --after <new> --mode dry --out <dir>` (`--repo`,
   or the earlier icon fonts are not read, §1.2). Pass: summary.json `cards` = the batch's PSDs, no writes, errors or
   card_errors, no `redrawn` or `pixel_left` entries, discord.json `{}` (or only names allowed for that batch). That is
   the only check `batch_push.sh` runs. `card_check --psd ... --discord` and `font_check --fonts MDW/Fonts --psd ...
   --discord` (both `{}`) and the font blob (the commit's against `~/Library/Fonts`) ran once per built batch, before
   re-parenting (`batches/tools/run_checks3.sh`, output in `batches/checks/<n>/`); re-parenting keeps the blobs. On
   GitHub those two checks gave up past ~40 PSDs ("GitHub API: 422", the compare API) until AutoCroissant 855de4d
   (2026-11-05) let them read such a push from the clone.
4. `git -c pack.window=0 push origin <new>:refs/heads/main`, never forced (rejected: fetch and start again). The push
   is upload-bound: 6-22 minutes per 1.2-1.3 GB here (batch 1 22, batches 2 and 3 about 6).
5. Settle: every run since the push (Card guards, Card sync with its chain, the site build) finished green
   (`settle.sh`: two quiet checks in a row, at least 4 minutes in); then the next batch at once (owner 2026-11-04: no
   fixed 30-minute spacing; watch GITHUB_TOKEN's 1000 an hour, about 230-350 REST calls a push).

**After the last batch:** the completeness check against the sweep's own lists (its plan's and the Photoshop fixes'
cards, plus extra files such as Stubborn_Queen.png), never a tag pattern; Card sync's last bake on main's head; a
whole-tree guards dry run (`gh workflow run card-guards.yml -R MichaelJSr/TTSCardMaker -f all=true -f dry_run=true`).

The ring rollout's commits as landed on TC main (2026-11-05 00:05-02:02, each followed by Card sync's): 7d5782ca
(`Card-sweep: tags`, 3 cards), the 7 `badge widths` batches 955e780d, e71b3610, 4557a03c, cbe36122, 3b76c75e,
9bb3a287, 9bf14176 (Koro-Sensei in 7: the card maker's 10-20 save, MDW's Futura, through the guards' tags-as-badges fix)
and 94fd83c6 (Drawcia, NME Salesman worded shorter, no trailer). The local pre-push ids below are gone. Details in `~/Documents/Tools/wt/scratch/ring-sweep-final/`: for the 9 final commits
`batches/built.json` (as built on 0ade8c3d, the same changes; batch 7 rebuilt with Koro-Sensei as e36bdd33, checked
in `batches/checks/7k/`), `batches/checks/<n>/` and `go/<batch>/` (the push logs). REPORT.md (369 cards on
54125397) and owner-cards.md/.csv (375 on ad3008ba, without Koro-Sensei) were written before the final build. Also
`opt-1104/round2-plan.json` `batch_procedure` (its 30-minute spacing superseded; the file was deleted 12-09).

### 1.11 The Alt template rollout (2026-11-06)

`MDW/Templates/Creature_Template.psd` (Alt_Creature_Template.psd until 2026-11-07, when it took the path and the digit-row
template went; the 43 cards on digit rows need nothing from the file): one layer-comp smart object per stat (`Stats Bars > Darks`, NORMAL 67%),
comps "0".."20" (11-20: a full top row plus a bottom half row; Photoshop-built, TC 9878d123).
`Raid_Boss_Template.psd` (Alt_Raid_Boss_Template.psd until 2026-11-07): the same on the raid boss's 20-cell bars, comps "0".."40".
`2_Creature_Template.psd`, `3_Creature_Template.psd` (2026-11-07, built by Photoshop's own save): `Stats Bars > Darks` holds
`Creature n` groups of Health, Defense, Attack, Speed, comps "0".."20" on every bar (`Dark` for 0, `Upper k`, nothing for 10, `Lower k` +
`Divider`, `Divider` for 20), one embedded document per row shape cut from the template's row art, and `Shared Health`. The 2 creature
template shows shared HP (Shared Health, `Lines > Shared hp`, `Bars > Shared` shown; each creature's Health, `Hp lines`, `Hp Top`, `Hp Bottom`
hidden); the 3 creature template shows separate bars. Every creature bakes; existing several-creature cards are not converted.
Stats are STATS TOO HIGH only above 20 (impossibility-cards-reference).

Cards moved by the one-time `card_sweep run --kind alt-template` (deleted 2026-11-12; git 054252ab keeps it), §1.10's
batches, trailer `Card-sweep: alt template`: 356 creatures and minions in 8 batches. Each card gets the template's bars on its own rows,
plus three steps where its render moves at most 24 levels: bar art as the template's vector shapes, "Stat Txt" renamed
"Stat Text and Name" with the Name layers inside, the art and ability clip bases as the template's shapes. Text drop
shadows stay. Sweep only: the guards never convert, and old bars pushed later are not reported (owner).
Not converted: hand-drawn or custom bars and several-creature cards; they carry the website's hand or bars flag
(automatic, `commands/card_checks.py`; the problem-cards CSV is gone since 2026-11-07).
**Fixes 2026-11-07** (card_standards): the printed digit row picks each bar's row, not the art's name (18 cards had
Defense and Attack swapped); a row drawn as two halves (`atk top` + `atk bottom`) takes their union; each bar's dark
matched the old digit's see-through look (plain ones near 67% stayed at it). A resized bar draws nearest
when its art is hard-edged (`psd_edit.hard_edged`, `stored_mode`; this Mac's Photoshop redraws them nearest), else bicubic.
Since 2026-11-07 (Croissant) `Creature_Template.psd` links its stars, types and art (`Types/`, `MDW/Linked/`); its stat
bars stay embedded.
Igor Roballtowski has the bars only (the renderer shifts its pattern overlay on any change).

**Photoshop:** a psd-tools save that keeps an embedded smart-object document no layer uses won't open ("program
error"). The conversion's gate refused one. Before pushing PSDs our code rewrote, open every one in Photoshop by script.
Scripts of the 2 and 3 creature templates: `~/Documents/Tools/wt/scratch/s1107/t4/scripts/build_tpl.jsx`, `verify_tpl.py`, `bake_tpl.py`.

### 1.12 Status effect cards in Krabby Patty (owner 2026-11-09)

- All visible text on status effect cards (`Auxiliary/Status Effects/**`) and `MDW/Templates/Status_Effect_Template.psd`
  is in Krabby Patty (`KrabbyPatty`); stoogedings runs (icons, badges) stay stoogedings.
- Each title takes its colour from the chart `MDW/Croissant's Special Folder/Satus Effect Colors.psd` (66 statuses, 15
  styled). A styled status's title also takes the chart's effects; the title's own enabled Stroke is kept. A status
  whose title is not on the chart gets nothing. The template is only converted to the font, not restyled.
- AutoCroissant `commands/status_font.py` (`restyle` for the sweep, `fix` for the guards). The guards' `status font`
  pixel kind (`card_standards.PIXEL_FIXES`, silent) keeps it on later pushes. Landed as TC e4aa8ff9
  (`Card-sweep: status-font`, 64 cards and the template).
- Owner 11-09: Despair's and Withering's titles have a white `#ffffff` stroke, on the card only (TC 04cb8bd0,
  `Card-sweep: status-stroke`); the chart is unchanged.

