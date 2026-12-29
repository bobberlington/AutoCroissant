# autocroissant-config-and-flags: actions-constants

Part of `autocroissant-config-and-flags`; index and scope: `../SKILL.md`.

### the push guards: commands/card_guards.py, card_standards.py, png_export.py, card_sweep.py (2026-10-22/23; card_sweep 2026-11-04; card-guards.yml only, card_sweep by hand)

| Constant | Value | Meaning |
|---|---|---|
| `card_guards.MODES` | `("dry", "on")` | what the Action does; the repo variable `CARD_GUARDS` picks it (unset, off or any other value = the guards' steps skip; the card and font checks still run; `report` deleted 2026-11-12, owner) |
| `standards_post.LINE` | `"{login} pushed {card}: {notes}. [{short}]({url})"` | the standards post's line per card (the guards' lines and the two checks' notes, owner 2026-11-11), what to do and the commit link (owner 2026-11-06: no "what changed", as short as it goes); `TWINS` deleted 2026-11-12 (both its pairs went: R6, the parser's DUPLICATE LAYER IDS) |
| `CHANGES_COMMENT` | `600` | characters of a card's changes in the commit comment (the Discord line has none since 2026-11-06) |
| `QUIET_MARGIN` | removed 2026-11-04 (0 since 2026-11-03; 60 s before) | `land` waited card_bake's `RECENT` plus this after the push |
| `ANCHOR_WINDOW` | 2 h | in a burst, PSD commits this close to the push may stand in for its PNG's PSD |
| `POOL_MIN`, `POOL_MAX` | `8`, `4` | from this many cards the checks run in a process pool, locally; on a GitHub runner (`GITHUB_ACTIONS`) from 2 cards (`least = 2` in `check`, efc7808, 2026-11-04). The pool: every core on a runner (K-2 experiment 2026-10-25; revert: drop that branch of `pool_size`), else half the cores, at most POOL_MAX (each runs git); `--workers N` overrides |
| `card_standards.AUTO_FIX` | deleted 2026-11-12 | was `("R9",)`, the Txt2 story fix; R9 and its fix went (owner), so every standards issue is told (the silent fixes are `PIXEL_FIXES`, R8 and the folders) |
| `card_standards.LINE_IOU` | `0.9` | R8 (the Single-line Composer, always set and never told since 2026-10-25): a box text line inked under this share of the stored one rewraps, so the layer is redrawn and the guards re-export its PNG; no longer a bar to the switch |
| `EARLIER_WALK` | `40` | badge widths (2026-11-04; eras 2026-11-05; every era, drawings too, 2026-11-10): the icon font's newest versions read, every era of them kept (each era's newest version: an icon added keeps the era, an advance or a drawing changed ends it, SVG glyph ids read as names; none laid out and drawn as the current font; 5 eras of 10 versions on 11-10), read once a push, only with `--repo` (ttscardmaker-companion §1.2) |
| `OLDER_PNGS`, `OLDER_MATCH`, `PUT_BACK_REACH` | `5`, `0.1`, `32` | R10 with no stored image (2026-11-10): a pushed PNG that went back to an earlier picture (png_changes' rule against the fork's render and the PNG before it) is put back when one of the PNG's last 5 versions shows it there (differs over at most 10% of the area); the put-back follows the change 32 px past the rule's area |
| `SKIP_REACH`, `SKIP_SAME` | `8`, `1` | R10, a PSD pushed with a PNG that skips its change (2026-11-10, `_skipped`, stored image or not): where guard 1's export of the PSD's change onto the PNG before moves it (png_changes' rule), the pushed PNG is still the PNG before (within 1 level over a 7x7 square, 2026-12-28: Zebra Bloon's and Bag of Evil's good exports, alike there by chance, were redrawn) and has pixels past the bar of the export (a mean alone is the fork's drawing, 11-11); made again as the export (silent) when it changed nowhere more than 8 px past the export's change by more than `PARITY_THRESH` (11-11, Tainted Jacob's shading) and its own change is not past the floor of the export (11-11, Tomato), else kept as pushed (comment only) |
| `OLD_FONT` | "old stoogedings font: pull, reinstall MDW/Fonts/stoogedings.ttf, restart Photoshop, Type > Update All Text Layers, save and push" | told when a layer drawn with another build of the icon font stays so (`stale_left`; owner 2026-11-04, A1) |
| `card_standards.OLD_GLYPH_BAD`, `EARLIER_FIT`, `EARLIER_GAIN` | `0.40`, `= OLD_GLYPH_BAD`, `0.03` | an icon glyph is drawn old past this share of its ink off the current font's render, or when an earlier font's render fits it within EARLIER_FIT and better by EARLIER_GAIN (2026-11-04: the Roboto labels) |
| `card_standards.DRAWN_ODD`, `LAID_OFF`, `RAZOR`, `EDGE_NEAR` | `0.30`, `0.15`, `0.001`, `24` px | badge widths: a moved glyph this far off that no known font draws is refused; a layer's ink its old layout may have off its pixels; breaks that change in a box this share narrower or wider hang on a hair (refused when the last line would drop below the box); ink this near a canvas edge (and nearer than before) is noted |
| `card_standards.FONT_WIDTHS`, `FONT_DRIFT`, `FONT_STEP`, `FONT_TRIES`, `FONT_GRID`, `FONT_FAR`, `FONT_MIN`, `FONT_FIT` | `0.10`, `0.02`, `0.005`, `4`, `0.01`, `100` px, `8`, `0.12` | font-explained re-lays (owner 2026-11-10, `font_cause`): text faces drawn up to 10% wider or narrower (another file of their name; macOS's Futura Bold 2.8%, Rockwell Bold 8.3%), each glyph within 2% of its distance from its line's anchor; widths tried from the glyphs' own estimate (glyphs 100 px or more from the anchor, 8 at least) refined 4 times, then every 1% across the range; text the current fonts draw counts as another width when its glyphs sit 0.5% of their distance off; an explanation's median glyph within 0.12 of its pixels |
| `card_standards.FONT_GLYPHS`, `FONT_RIDGE`, `FONT_NEARER` | `0.25`, `1000` px², `4` | font-explained re-lays, some glyphs at their own widths (`_glyphs_of`, after the widths or where the current fonts draw the text at its own: Lucida Grande's macOS files differ only in the space, digits and a few marks): each glyph's width fitted by least squares from where its pixels sit on lines drawn as stored (each line's own shift and the badges' widths free, so a line placed otherwise or a badge drawn at another width is no text width), 25% off at most, pulled toward one shared width; at least `FONT_MIN` glyphs over 1 px off at the file's widths and 4 times fewer at the fitted ones |
| `card_sweep.WORKERS`, `EARLIER_KINDS` | `4`, `("badge widths", "old glyphs")` | the sweep's process pool at most; the kinds that read the earlier icon fonts (ttscardmaker-companion §1.10) |
| `psd_edit.RENDER_RECORD`, `SPOT_RECORD`, `RECORDS_DIR`, `GLYPH_TOL` | `render_record.json`, `spot_record.json`, env `CARD_RECORDS_DIR`, `0.0001` | each card's ICC vote and text blends read off its stored image before the strip (A16; a raw vote is taken again over the render: `psd_edit._confirmed`), and the icons a redraw moved with their earlier cores; read from the data branch's db/ (`CARD_RECORDS_DIR`, set by the card workflows), else {} (AC's seed copies in commands/ went 11-08); Card sync's data build keeps them (`card_data --records`: the guards', bake's and link redraw's, 11-07), a renamed PSD's moved to its new path before the parse (git's renames, else the one PSD in its folder named alike; psd_edit.merge_records, 11-11); a restyled text's glyphs this near (canvas px) draw nothing new |
| `png_export.TOL` | `2` | the difference a pixel may show and still be unchanged (ICC rounding) |
| `png_export.BESIDE_CUT` | `8` | a new PSD pushed beside its PNG counts as current within this many levels (owner, 2026-10-23) |
| `png_export.KEPT_PX` | `300` | a PNG beside a new PSD with no stored composite is kept, nothing told, up to this many px past BESIDE_CUT of the render, else redrawn (owner 2026-11-07: soft notes are no issue) |

### commands/card_preview.py (2026-10-23; TTSCardMaker's card-preview.yml only; design section 16)

| Constant | Value | Meaning |
|---|---|---|
| `SPARSE_FILES` | 13 paths | the import closure card-preview.yml's preview job checks out of this repo (a test compares the two) |
| `MAX_EDIT` | 16384 bytes | the edit's JSON; past it: an input error |
| `SMALL_WIDTH`, `SMALL_AS` | 720, AVIF q50 4:4:4 speed 6, 8x4 tiles | preview.avif / before.avif: the card view's width and codec |
| `RETRY` | card_bake's `TRANSIENT` + `blob` | refusal codes reported as `error`, `transient` (try again) |
| `PNG_LEVEL` | 1 | preview.png's zlib level, set on `psd_edit.PNG_LEVEL` (6, the commit's) for the bake: never published, same pixels |

### commands/card_preview_branch.py (2026-10-23; standard library only; the publish job of card-preview.yml)

| Constant | Value | Meaning |
|---|---|---|
| `SPARSE_FILES` | 3 paths | its import closure (itself, repo_history, global_config): the publish job's checkout |
| `REQUEST` | `[A-Za-z0-9-]{8,64}` | the client's id: the folder `previews/<request>/` (the workflow's Validate step checks it too) |
| `MAX_CARD` | 200 characters | the card input (longer: an input error); result.json, the index row and the commit message keep it clipped |
| `BRANCH`, `DIR`, `INDEX` | `previews`, `previews`, `index.json` | where it writes on the card repo |
| `KEEP`, `DAYS` | 200, 7 days | more previews or an older one: the next publish is a fresh orphan commit... |
| `KEEP_AFTER`, `DAYS_AFTER` | 150, 6 days | ... keeping the newest this many under this age (so a rewrite comes about daily) |
| `TRIES` | 5 | publish pushes, each from the branch head then (after one on `WARM_REF`'s head when `--warm` ran) |
| `IDENTITY` | AutoCroissant | git_commit's `GIT_IDENTITY`, copied (that module imports requests; a test compares them) |
| `ARTIFACT`, `HANDED`, `ZIP_CAP` | `card-preview`; result.json, preview.avif, before.avif; 16 MB | `--take` (2026-11-14, the job's wait): the hand-over it takes, the only names unzipped, the zip's cap (digest checked; the blob store never gets the token) |
| `POLL`, `FAST`, `POLL_LATE`, `LATE`, `JOB_FIRST`, `JOB_EVERY`, `WAIT`, `LOW` | 0.25 s, 30 s, 3 s, 55 s, 10 s, 15 s, 715 s, 100 | `--take`'s pace: conditional listings (a 304 isn't counted) every POLL s for FAST s, then 1 s, POLL_LATE from LATE s or under LOW calls left; the preview job looked at from JOB_FIRST s, every JOB_EVERY; WAIT at most |

The workflow needs **no secret and no variable**: `GITHUB_TOKEN` reads the card's blobs by sha in the preview job
(`permissions: contents: read`, the workflow's) and pushes `previews` in the publish job (`contents: write`, that job
only); its pip install is the other card workflows' (card-sync.yml's, card-edits.yml's until 2026-10-24), fork pin and all. Nothing in config.py.

### commands/card_preview_lane.py (2026-11-16, owner D22; card-preview.yml's warm lane)

| Constant | Value | Meaning |
|---|---|---|
| `LANE_IDLE` | 240 s | the lane ends this long after its last press (owner: about 4 minutes) |
| `MIN_LEFT` | 60 s | job time a lane needs to take a press |
| `POLL`; `POLL_SLOW`, `LOW` | 0.3 s; 3 s, 100 | between listings (conditional: a 304 isn't counted); the slow pace while the rate limit left is under LOW |
| `HAND_WAIT` | 10 s | the first press's hand-over |
| `MAX_RSS` | 2 GiB | peak memory past which it takes no more presses |
| `CONTEXT` | `preview lane` | the doorbell: the commit status the website posts for a press (2026-11-18, no refs); `NEXT` statuses name a card its editor started editing (`MAX_NEXT` 20) |

### commands/card_plates.py (2026-11-11; card-checks.yml's Plates steps; the website's mock-up)

| Constant | Value | Meaning |
|---|---|---|
| `BRANCH` | `plates` | TTSCardMaker branch of `<PSD blob>.json` plates (the card drawn without its text layers, plus each layer's layout); one commit per Card checks run that made plates, a PSD gone from main dropped |
| `VIEW_W`, `QUALITY` | 720, AVIF q60 | the crops: the card view's width |
| `TRIES` | 5 | publish pushes, each from the branch head |
| `BAR_TOP`, `BAR_MOVED` | 20, 2 | stat pictures (`with_bars`, 2026-11-11): each value 0-20 the bake takes, its view pixels moved past 2 levels |
| `with_stars`' top | `card_checks.MAX_STARS` (7) | stars pictures (the plate's `icons`, 2026-11-12; a tagged PSD's picture n past 1 its own `icons@<n>`, 2026-11-22, none when their stars differ): each count 1-7 but the card's, as the bake draws it |
| `COVER_MIN`, `COVER_RIM` | 0.5, 2 | the plate's `covers` (2026-11-22): a picture over a text layer covers it where its alpha passes 0.5, with 2 px of fainter alpha round that; a faint overlay none |
| `TYPE_PROBE` | (("fire", "electric"), ("water", "ice")) | type probe (the plate's `typeProbe`, 2026-11-20): one types edit adding a warm and a cool type (a pair's second on a card printing its first; one edit each when the pair is refused or stepped down), the bake's made icons in the view; their Types/ PNGs are in `blobs_of`'s shared list (one git fetch, `Context.types()` once a run, no REST read a card) |
| `BAR_BYTES`, `BAR_AVIF` | 192000, 50 | a lossless WebP bar sheet past this goes AVIF at the site's 720 px image quality |
| `BAR_SIDE` | 16383 | the bar sheet's cuts stack in columns of at most this height (WebP's largest side) |
| `BAR_THREADS` | 2 | Card checks' bar and stars sheets encode in this many threads while the card's other checks go on (`settled` waits before the record; 2026-11-20) |
| `SURE` | 1.2 | `mock_misses`' margin on the mock-up's own row finder (mockup.js; the live thumbs needed 1.15) |
| `TEXTURES`, `BAND` | pixel, smart-object, shape and fill kinds; 4 | letter looks (the plate's `letters`, 2026-11-17): a title or Ability with one of these clipped onto it or a group above it (adjustments alone: none, Clot Gold) gets the card drawn with its letters an opaque band of their colour, the card's width by its box and a quarter of its height past it; the mock-up fills typed letters of that colour with it (Earth Totem's stone, Yin Yarn's knit; 13 cards) |

The `plates` branch is data like `previews`: never merged, never deleted (a deleted one comes back, but only with the PSDs
read since; a Card checks dispatch with `all` makes every plate again). No plate: the mock-up erases the old text itself.
A plate's `bars` (`card_plates.pictured`: custom and item bars, own layer-comp bars, a stat past 10, a bar printing its
value (Baba), and template bars the mock-up may not find): the bake's own picture of every stat value (classify, set_stat, gate_dirty, the merge, at the
site's 720 px view), pasted by the mock-up instead of
shifting cells; a value with none (the bake refuses it) shows nothing, silently (owner 11-11). Knockout cards get none
until the fork draws knockout (`psd_links.fork_draws_knockout()`); then a Card checks dispatch (`cards` or `all`) makes
them (`to_check` re-reads only a PSD with no result or a changed PNG). Card checks' To check fetches the branch (depth 1)
to `LOCAL_REF` `refs/card-plates/head`: a bars/icons sheet whose pixels equal the card's published one keeps that WebP
(`_same`; no encode, since 2026-11-16).

### psd_edit parity and card_bake limits (the bake and the guards)

| Constant | Value | Meaning |
|---|---|---|
| `PARITY_THRESH` | `24` | a pixel is bad past this difference |
| `PARITY_BAD_MAX` | `0.5` % | bad pixels a box may show against the official PNG; past it the miss is told (report, commit note), not refused |
| `PARITY_FLOOR` | `25.0` % | the only pixel refusal: a box past this is a broken render (owner, 2026-10-23) |
| `PARITY_MEAN_MAX` | `2.0` | mean difference over a box (owner, 2026-10-22); a reported measure since 2026-10-23 |
| env `PSD_DIRTY_VERIFY` | unset | `"1"`: the dirty-box gate also renders whole and raises on any difference (K-1; on in tests/conftest.py) |
| `psd_edit.TITLE_MIN`, `TOUCH_PAD`, `REACH_PX` | 0.7, 10, 0 | `fit_title` (2026-11-22): a title over the stars or type icons set smaller, down to 70%; an icon within 10 px of the old title's box is printed so (left out); ink inside an icon's core past 0 px is over it |
| `psd_edit.REVEAL_BAND`, `REVEAL_MIN`, `REVEAL_SPREAD`, `REVEAL_PX`, `REVEAL_SIGMA` | 12, 3, 4, 200, 12.0 | uncovered pixels keep the PNG's offset (2026-11-22, `reveal_offset`: Beholster, Pandora, P.A.N.D.A. Mk F): read 12 px round the changed pixels, a median offset of 3+ levels with every channel within 4, at least 200 pixels, smoothed over 12 px |
| `psd_edit.OK_FONTS` | `("exact",)` | how a font may resolve; loose or substituted faces refuse (`("exact", "system")` until ce635f35, 2026-11-22) |
| `psd_edit.MGP_FONT` | `"MyriadPro-Regular"` | `glyph_fonts`' last pick for a typed character no font of the card draws (Photoshop 2023's Missing Glyph Protection; failure-archaeology 10.42) |
| `psd_edit.LINE_INK` | (15, 0.75) | `edit_styles`: in a line of several colours, text typed between runs, beside a coloured word or at its end takes the commonest colour when it holds 15+ and 75% of the line's letters, else the body fill (inside a plain run beside a coloured word: that word's); letters typed onto a word (`TYPED_ON`) take its colour (2026-11-22, 12-28; failure-archaeology 10.34) |
| `card_bake.MAX_BAKES` | `40` | PSD edits per run; the rest wait for the next |
| `card_bake.RECENT` | removed 2026-11-04 (0 since 2026-11-03; 30 min before) | a PSD or PNG pushed more recently was its author's: the bake and the guards didn't race them |
| `card_bake.BUDGET` | 40 min | no card starts later, so the commit lands within the job's 60 minutes |

