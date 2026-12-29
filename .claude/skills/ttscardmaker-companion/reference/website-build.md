# ttscardmaker-companion: website-build

Part of `ttscardmaker-companion`; index and scope: `../SKILL.md`.

## 2. The card-browser website

**Live since 2026-10-20 at https://michaeljsr.github.io/TTSCardMaker/** (Pages source: "GitHub Actions").
- The `github-pages` environment allows deployments only from `main` (custom branch policy). The temporary
  `card-browser-demo` review branch was removed from the policy and deleted after the merge (memory `commit-to-main`).

### 2.1 Data flow (site/build/build_site.py)

| Input | Source | Code |
|---|---|---|
| Card text, stats, authors, timestamps, problems; text history | The card sync's data: `CARD_DATA_DIR` (site.yml checks out branch `data` into carddata/ and sets `carddata/db`; a local build needs one: `git worktree add /tmp/carddata origin/data`): `stats.json`, `old_stats.json`, read into stand-ins of the bot's classes. The only source since 2026-10-25 (AutoCroissant's pickles `stats.pkl`, `old_stats.pkl`, `aliases.pkl` and site.yml's `CARD_DATA` switch are gone); no CARD_DATA_DIR or no readable stats.json stops the build | `load_card_data`, `card_of` |
| Aliases | `site/Card Edits.json` entries' `aliases` (`aliases.pkl` moved in on 2026-10-22) | `main`, `edit_aliases` |
| **PSD details** (2026-10-21) | `db/psd_details.json` in the same folder (`{"version": 15, "cards": {blob sha: record}}` since 2026-11-22, the VERSIONs: AutoCroissant config-and-flags; written by the card sync's build). Joined to a card by its PSD's blob at HEAD, else the blob the bot parsed, else the newest record for the path; `details: true` on the card and one `data/details/<id>.json` per card (the record plus the card's id and name). A missing or odd file logs "no PSD details" and the build goes on without the dropdown. A record's `header` (2026-10-24: the header's star and type icon boxes and where the bake would put them) feeds the mock-up's stars and types; records gathered before have none | `load_card_data`, `psd_records`, `join_details` |
| **Authors** | `site/Card Authors.txt`. `[people]` git name = shown name; `[cards]` Card Name = person. Card names match case-insensitively, `_` = space, whitespace collapsed; `[people]` lookups are case-insensitive. Listed card: `people.get(cards[name], cards[name])`; else `people.get(bot_author, bot_author)`. Same rule as AutoCroissant. Git names reach it through `.mailmap` (`%aN`). A missing file or malformed line only warns | `parse_authors`, `card_key`, `person` |
| File list + blob hashes | `git ls-tree -r -z HEAD` (works in a sparse, blobless checkout) | `repo_tree` |
| **Card images** | Each card PNG becomes 3 AVIF files named `<blob16>-<w>-<tag>.avif` (w 240/360/720 at quality 58/52/50, 4:4:4, speed 4/4/6 (`AVIF_SPEED`); `thumb_tag(w)` hashes a width's settings, so changing them re-encodes that width under new names; the tags are cards.json `thumbs`; AVIF only since 2026-10-24, no WebP fallback). 240 and 360 are the grid at 1x/2x, 720 is the card view; 48, 64, 96, 192 and 480 are made from the cached 720 (`SMALL_SIZES`: table rows, lists and strips; 48/64 only where drawn that small: a square card in a 30x42 cover row keeps 96 first, grid.js `imgAttrs` coverH; 480 is the card view at 1x, picked by `srcset`/`CARD_VIEW_SIZES`). Older image versions get 360 px copies (`thumbs/v/<card id>-<sha[:10]>-<thumbs.v>.avif`, `version_images`, cached in `site/.vcache`; a version without one shows its PNG). site.yml's build makes none (`VERSION_BUDGET` 0, 40 s locally): it links the cached ones and, some missing, lists every older version's blob newest first (`VERSION_LIST`); its `versions` job (after the build, outside pages-build, one at a time) makes ~900 s of them (`--versions`, `version_copies`) into its own cache `card-versions-`, which the next build restores (since 2026-11-14). Cached in `site/.cache/img` by git blob hash, unused files pruned; settings in `IMAGE_SIZES` and `AVIF`; `IMAGE_BUDGET` (site.yml 1800 s) splits a full re-encode over runs (partial cache saved when its files changed, the build fails until done). No service worker (owner 2026-10-24: a trial one cost ~8 ms desktop, ~24 ms 4x phone of first paint on each return visit for bytes only; site/NOTES.md §28); the HTTP cache reuses an unchanged thumb, a changed card gets a new name. PNG bytes come from the local file, else `raw.githubusercontent.com/MichaelJSr/TTSCardMaker/<commit>/` in Actions (`main/` elsewhere or when that fails), checked against the blob sha (`image_bytes`: raw main is a CDN copy up to 5 minutes old) | `make_images` |
| Icons | `Types/`, `Types/Stars/` → 96 px WebP (q90, lossless alpha) plus 68 and 34 px copies (`<name>.<stamp>.68.webp`, `.34.webp`; `ICON_SMALL` = (68, 34); the 34 px one since 2026-11-21, TC 12cf8fcc). grid.js `iconSet` gives an icon drawn at ≤ 34 px `34w, 68w, 96w`; one drawn under 26 px picks as the 26 px type toggles (1x and 1.25x: the 34; 1.5x-2.4x: the 68), so a page takes one file. Names and aliases from the stoogedings manifest. Branch work/token-picker (2026-10-23): each manifest icon's `:tint`, `:sticker`, `:glow`, `:darkglow` pictures too (`icons/<name>.<stamp>.<variant>.webp`, by the font build's `icon_art`; needs its packages, else a warning and none), `v` per icon and `iconVariants` in cards.json (§2.8) | `build_icons`, `variant_art`, `font_builder` |
| **Web fonts** (2026-10-23) | The fonts the PSD details' text layers name, mapped to their `MDW/Fonts` file as font_check decides them (exactly that PostScript name; no aliases or loose matches since 89039eb, on branch work/site-round-2 too) → `data/fonts.json` `{"fonts": {name: {file}}}`, .ttf/.otf up to 8 MB only. Name tables read without fontTools (`font_faces`, equal to `font_check.face_names` on every file), cached by blob in `site/.cache/fonts.json`; a file not checked out is downloaded once from raw (8 at a time). For the edit mock-up only; never fails the build | `web_fonts`, `font_faces`, `record_fonts` |
| **Image versions** | One `git log --raw --no-renames` pass over all history, commit metadata only, no blobs, dated by committer time (`%ct`, as the bot dates versions; since 2026-10-23) (0.05 s for 520 commits). For each card PNG it lists the commits that changed its content (not a bot commit's lossless recompressions, named in its `Recompressed: <path>` trailers: the push guards, the PNG batch; 2026-10-23). Exact renames (same blob deleted and added in one commit, i.e. folder moves such as the `Auxillary/` typo fix) are followed; a rename that also edits the image starts a new history. Inexact rename detection (`-M`) is deliberately not used: in a blobless clone it would download blobs. A shallow clone stops the build (since 2026-11-12). **Relevance (owner 2026-11-09):** AutoCroissant `commands/png_changes.py` measures each PNG change: a pixel counts when a channel or its alpha moves more than 2 levels (`TOLERANCE`) and it lies in a 7x7 square (`PATCH`) of such pixels; share = those pixels / the card's pixels (alpha in either picture). Results in `db/png_changes.json` on the data branch: Card sync measures its run's new changes (history was measured once, 11-09). A version under `VISIBLE` 0.05 (build_site `PNG_VISIBLE`; one not measured shows) with no data change folds under a collapsed "minor changes" toggle; nothing is deleted. Do not re-propose the cut (the owner kept 5%) | `image_versions`, `load_png_changes`, `picture_shown` |
| Ban list | `site/Constructed Ban List.txt`, matched on letters and digits (`alnum`) incl. aliases | `parse_banlist` |
| **Duplicates** | A numbered PNG with no PSD of its own next to a card's PSD (`A_Snack.psd` → `A_Snack2.png`, `A_Snack3.png`). The team's rule: duplicates always share the original's PSD. Each becomes its own card with the original's data, `dup` = original id (the original gets `dups`). Its name is its Card Edits entry's alias (longest, capitalised: "breakfast" → Breakfast), else the original's name. Its author, text history and `since` are the original's. Duplicates don't count as mentioning cards and are left out of the Stats page. The other names are hidden title layers in the PSD (Breakfast, Supper; Grape Juice; Inconspicuous Watermelon), but which PNG gets which name is only recorded by the aliases. Since 2026-10-25 (owner, ~21:10: one category) a tagged PSD's variant picture 2+ (`variantOf`) is a duplicate of picture 1 too (counted once, "Duplicate of …"), keeping its own name, text, art, author and ratings (its text history: picture 1's from before its own versions, then its own; 2026-11-13); PNG-only duplicates are marked by hand (`dup_of`) | `main`, `dupsOf` (app.js), `follows` (edit.js) |
| Unused auxiliary cards | Buffs, debuffs, minions, auxiliary items and auxiliary creatures (grid.js `AUX_KINDS`; since 2026-10-31, statuses only before) that no chain of mentions reaches from a card played on its own (creatures, items, field cards, N.M.E. items; since 2026-10-31: named by no other card, or only by Unused ones) get `_unused` (`_unusedBy`: the Unused cards naming it, in the tip; filter; the Stats page lists the unused statuses) | app.js `init`, grid.js `unusedTip` |
| **Website admins** | `site/Website Admins.txt` (GitHub logins; the repo owner is always one). A personal repo gives collaborators only write, so admin is a site rule: ban list, hidden cards, people, this list | `parse_admins`; edit.js `isAdmin` |
| **Creatures** | stats.json `creatures` (bot split) or the `creatures` edit → `entry.creatures` [{hp, def, atk, spd}]; card stats = creature 1 | `main`, `apply_edits` |
| Unparsed cards | PSDs/PNGs under Creatures/, Items/, Field/, N.M.E/ and Auxiliary/ that aren't in stats.json: image only, classified by folder | `main`, `classify` |
| **Decks** (2026-10-21) | `site/decks/<owner>/<slug>.json`, hands published from the website's deck builder with the edit batch (format: `site/decks/README.md`). Public: resolved against visible cards (unknown ids dropped with a warning, counted) → `data/decks.json` + a `decks/<owner>/<slug>/` share page; private: PBKDF2 → AES-GCM made in the browser, shapes checked, passed through as they are, no page. Bad files skipped with a warning, never a failed build; `decks: {public, private}` and `files.decks` in cards.json | `read_decks`, `clean_deck`, `deck_text` |
| **Balance analytics** (2026-10-22) | `site/build/analytics.py` (no PSDs, no network), called by `main` after the image-version pass and before the history moves to history.json: `analytics.build(cards, stats, old_stats, psd_commits=psd_commits, lineage=lineage, into=into)`. `psd_commits` is `{(commit unix time, PSD file name in lower case)}` from the same `git_history()` pass (non-delete `.psd` entries): an old_stats version without a `blob_sha` counts as exactly dated (`exact`) when a commit touched a PSD of its file name at that second, else its change row is marked `approx`. Cohorts are creatures and minions by star level (under 5 cards fold into `<kind>\|all`), per-card z/flags, change rows (`page_chain`, re-reads folded by when since 7a87d91a) and the monthly series. Writes `data/analytics.json` and `balance: true` on each card with an entry; an exception is a `warn()` and an empty file, never a failed build; no tz database also warns (UTC instead of Pacific). build_site puts its own folder on `sys.path` before `import analytics`, so file-path loads (TTS/checks/tts_save_gate.py) still work | `analytics.build`, `analytics.summary`; `site/assets/balance.js` |

The records are read **without AutoCroissant code** (plain JSON into stand-ins). Renaming `CardInfo` is harmless;
renaming attributes (`card_type`, `ability`, `stats.hp`, `timestamp`) silently blanks those fields (a warning names
them). Until 2026-10-25 the build unpickled AutoCroissant's pickles through an allow-list (`_Unpickler`, gone).

**Output (`site/dist/`):**
- **Data files:**
  - `data/cards.json` (everything the first screen needs; ~115 KB gzipped). Its `cards` are columns
    (`{n, cols: {field: [value or null]}}`, build_site `columns`; rows when no field order fits): app.js `rowsOf`
    and AC `card_models.site_cards` read both shapes. History counts `hv`/`iv` instead of the
    data; `parsed` only when false; `ts` ("updated", Recently updated) = the card's last real change (`set_updated`,
    owner 2026-11-09: stats, stars, types, name, ability beyond formatting (`text_key`), or a visible picture change made
    by no pass, bake or guards commit; else the PSD's last commit), `since` = when the current text started (the bot's
    carried `version.from`, or earlier versions with the same text; only when it differs from `ts`). Text versions
    that differ only in formatting are merged into one (`date_text`).
  - `data/editing.json` (2026-11-12: {card id: the fields only edit mode reads, `EDITOR_FIELDS` = blob, webAliases,
    statCaps, creatureBars, ink}, out of cards.json; app.js `loadEditor` fetches it with editing.js and
    merges it onto the cards before any edit).
  - `data/details/<id>.json` (one per card with a PSD record, 0.9-16.7 KB; fetched when the card page's Details
    dropdown is first opened, rendered by `site/assets/details.js`; in the data stamp).
  - `data/analytics.json` (balance analytics, plus since round 3 `revisions` and `archived` rows for Stats' History;
    ~130 KB; loaded only when the Stats page opens or a card's Balance block nears the screen, rendered by `site/assets/balance.js` and
    `insights.js`; in `files`, so in the build version).
  - `data/contributions.json` (the People tab and person pages: per person cards, edits, commits, and since round 3
    `people[]` keys `power`, `bal`, `revisions`, `rework`, `editFields`, `archived` (P1-P21; the ratings keys `ratings`,
    `selfBias`, `rater`, `powerVsStats` deleted 2026-11-12); site/NOTES.md §8).
  - `data/changelog.json` (the Changes page's Changelog tab: the card sync's events), `data/archive.json` (the Archive
    tab: `archived` rows with their tag: Renamed, Retired, Deleted) and `data/edits.json` (Database edits: the edited
    and authors events, edit batches); each tab loads only its own (since 2026-11-11; before, all three were in
    changelog.json, 3.3 MB). Since 2026-11-13 a push's minor events are a stub in changelog.json (`minor_split`: seq,
    at, build, push, counts by kind) and load from `data/changelog-minor.json` when a "minor changes" fold first opens.
  - `data/rules.json`, `data/history.json`, `data/versions/<id>.json` (loaded only when the rulebook or a card needs
    them; the Recently updated tab's earlier texts come in `cards.json` `recent`, build_site `recent_texts`).
    `versions/<id>.json` holds that card's commits table plus `[[commit index, path then if different], …]`, newest
    first (build_site `version_files`; the all-cards `versions.json` and `recent.json` were dropped 2026-11-19).
- **Pages:** `index.html` (`<base href="./">`), `404.html` (`<base href="<SITE_URL or ''>/">`), and one share page
  per card at `c/<slug>/` with OG tags. Kind labels use the game's words; tokens are flattened, `:tint` / `:sticker`
  included.
- **Cache-busting:** every script/style/data URL carries `?v=`: an asset's from its content and its imports' stamps,
  the data's from its content without the build time (since 2026-10-24). `index.html`'s preload hints and modules'
  `from "./x.js"` imports are stamped too, so a deploy never mixes old scripts with new data, and one that changed
  nothing keeps every URL. `build.txt` digests the site's files (not build_site.py's text); a build equal to the live one is not deployed (owner 2026-10-24; the Changes page's "Site updated" is the last build that changed the site). Its 2nd line is the page's stamp (`<meta name="page">`): fresh.js polls build.txt (no-store) on load, on tab return, every 3 min (15 s for 5 min after a load or tab return, and for 15 min after a publish) and reloads to a new deploy, or shows a Refresh bar while a form is open; a publish is live once cards.json's `source` (the built commit's date) reaches the publish commit's date (NOTES.md §29). Icons are `icons/<name>.<stamp>.webp` (the stamp in the name, not a query: an old URL gets its own picture or a 404).
- **Size:** about 117 MB in total, mostly 2,463 card images.

**Build behaviour:**
- **Fails** (exit 1, nothing deployed) without `CARD_DATA_DIR` or a readable `stats.json`, when it has fewer than
  `MIN_CARDS` (100) entries, or when more than max(5, 2%) of card images fail.
- **Degrades** (logs and continues) for missing history, aliases, manifest, authors file or a few images.
- **Timing:** the CI cold run (2026-10-20) made 2,463 images in about 100 s. Warm runs take 2–3 s.

### 2.2 Workflow (.github/workflows/site.yml)

- **Triggers:** push to `main` touching site code or site-only files (since 2026-10-25 not the card inputs: PSDs, PNGs,
  `Types/`, the fonts and the card files in `site/` start Card sync, which dispatches this build after its data commit),
  a daily cron `0 12 * * *` (the fallback), and `workflow_dispatch`. A push that also changes a Card sync data input
  (not TTS/Global.*, the save) stops at its first step (Early build) once Card sync's early build for it is found in
  30 s: that one builds the push's site code with the new data (since 2026-11-12). The push's files come from git (the
  before and pushed commits' trees, depth 1, no blobs, in a throwaway repo; under 1 s), not GitHub's compare API
  (0.6-4 s; TC 40569795, 2026-11-21). Since 2026-11-17 a push's own run
  that is that early build also builds the guards' follow-up: after its deploy, when the push's guards land fixes and
  started a Card sync, its Follow-up build waits for a `Card data` commit on a main holding the landing (since
  2026-11-18 till 90 s after it saw the guards' check job past Landed, 6 minutes at most: a big landing takes ~1 s per
  10 MB), then builds and deploys again (versions 3 and 4); the follow-up's data job dispatches no build of its own
  while 10 s or more of that window is left (card-sync.yml's Site build reads Landed's time). Since 2026-12-28 a push
  that changed `Card Edits.json`, with no guards' fixes, gets the same second build for its own bake: "Card sync: N cards
  baked" is the landing and Bake and save past `Commit main` the Landed; it ends at once with no bake, or when a newer
  site run waits (that one shows the bake).
- **Checkout:** `actions/checkout@v7`, depth 1 + `filter: blob:none` (a run without `after`, a dispatch or the
  schedule: main's head when the job starts, not its dispatch's commit, since 2026-11-18), a non-cone sparse checkout
  of `/site/` (which holds the four hand-kept website files since 2026-10-20), the font manifest and
  `.github/actions/history/`. Main's
  every commit and tree (no contents, ~2.6 MB) come into a bare `history.git` beside it and join it in the background
  (History start, History join: `join.sh`); History wait (that action, Card data's too) races a fetch still out by
  then (0.4-33 s on the runner) with the newest cached copy `main-history-<UTC date>` (Card data saves one a day),
  which fetches only the commits since; whichever comes first is joined (since 2026-11-16).
- **Steps:**
  - `setup-python@v7` (3.12, pip cache; 3.14 since 2026-10-24, branch work/py314) → `pip install -r site/build/requirements.txt` (pillow) → `configure-pages@v6`
  - a cache-key step hashing the PNG and MDW/Fonts blobs, then `actions/cache/restore@v6` on `site/.cache` with key
    `card-images-v2-<hashFiles(build scripts)>-<png list hash>` and restore-key `card-images-v2-`. The job's last steps
    save it (key + `-<run id>-<attempt>`, the newest entry) whenever the build changed its file names or JSON indexes,
    after a failure too (since 2026-11-11; before, only on a key miss).
  - `build_site.py` with `SITE_URL` from configure-pages → `upload-pages-artifact@v5` → deploy job
    `deploy-pages@v5`. `error_count: 10` in its log is just that action's default input.
- **Settings:** `concurrency: pages` with `cancel-in-progress: false` (GitHub's recommendation: never cut a deployment
  off) and `timeout-minutes: 45`.
- **Verified locally 2026-10-20** with a fresh `git clone --filter=blob:none` plus the same sparse paths:
  - it builds identically, the history pass downloads no blobs, and removed cache entries are re-fetched from
    raw.githubusercontent;
  - the failure modes behave as above.

### 2.3 Local preview

```bash
cd ~/Desktop/TTSCardMaker
pip install -r site/build/requirements.txt         # pillow (+ the font build's numpy, opencv, fonttools on work/token-picker)
python site/build/build_site.py                    # writes site/dist; uses local PNGs; caches images in site/.cache/img
python -m http.server -d site/dist 8000            # open http://localhost:8000
```

- **The build needs full history.** A shallow clone stops it (since 2026-11-12); `git fetch --unshallow
  --filter=blob:none` gets it (about 25 MB).
- **`SITE_URL`:** empty locally, so share pages have no `og:url` and `404.html` uses `<base href="/">`. Set
  `SITE_URL=https://michaeljsr.github.io/TTSCardMaker` to test previews.
- **Forks:** `CARD_REPO` / `BOT_REPO` point the build at forks.
- **Browser tests:** the scratch harness is `/private/tmp/sitetest/`:
  - `func.mjs`: 31 functional checks at desktop and 375 px;
  - `versions.mjs`;
  - `lh.sh` (Lighthouse);
  - `serve.py`, a gzip server that behaves like Pages.

  It needs `npm i playwright lighthouse` and `npx playwright install chromium`, with `PLAYWRIGHT_BROWSERS_PATH` under
  /tmp. Results 2026-10-20 (mobile, throttled):
  - Performance: home 89–90, card page 90, stats 99–100, rulebook 99.
  - Accessibility, best practices and SEO: 100 everywhere.
  - Weight: card page 3.1 MB → ~0.7 MB.

### 2.5 What this means for AutoCroissant operations

**Every Card sync data commit updates the public website.** The site shows the `data` branch's `db/` (Card sync
dispatches site.yml after each data commit; its daily cron is the fallback). Until 2026-10-25 it showed AutoCroissant
main's pickles, so every `/push` reached it.
- **Consequence:** bad data that passes the build's gates becomes public at the next site build: the data gate
  (autocroissant-change-control) and a `restore` dispatch (AutoCroissant DATA_BUILD_ACTION.md §13) are the remedy.
- **Card edits:** pushed card content changes images immediately, text and stats once Card sync re-parses (its data
  lane, then the site build).
- **Authors:** both sides read `site/Card Authors.txt` with the same rule, so authors agree whatever the bot recorded.
- **Duplicates:** the card data build records `<Name>N.png` (no PSD of its own) as a copy of `<Name>`'s card with
  `duplicate_of`; name = its Card Edits aliases > the original's (hidden title layers name nothing since 2026-10-25). Search skips them.
  Since 2026-10-25 a variant picture 2+ gets `duplicate_of` too (its own parse kept; `card_data.variant_duplicates`).
- **Bot ↔ site:** `/query` replies have a Card page button (ids from the site's cards.json) and show website
  names, notes, series/subseries, "Same card as X" on a duplicate and the artwork sources (masked links named by host,
  2026-10-25); searches link to the site; `/website`. `SITE_URL` is in global_config.py.
- **Website edits:** `site/Card Edits.json` (card file name → fields). The site applies it on every build (a publish
  triggers one); the card data build too, keeping PSD values in `parsed_values`. Field list is in three places:
  `EDIT_FIELDS` (build_site.py), `FIELDS` (edit.js), `CardEdits.TYPES` (card_edits.py); so is each field's kind
  (printed on the card image / from the folder / database-only): `PSD_FIELDS`, `FROM`, `CardEdits.KIND` (2026-10-20,
  docs/EDIT_PIPELINE_DESIGN.md §3 and §9). cards.json carries `pending` (image fields still to be baked by the edit
  pipeline, `name` excepted), `refused` (the pipeline's `_psd` verdict while the edit and PSD are unchanged) and
  `reparsePending` (the PSD's tree blob differs from the bot's `blob_sha`); app.js shows them as "PSD pending: …",
  "Image update refused: …" and "Re-parse pending" on the card page, tiles, table rows and the Changes tab; the
  `pending` flag filters pending and refused cards; the editor marks pending rows. A malformed `_psd` is logged and skipped
  like any wrong-typed field; a refusal shows only while its `for` values and `psd` blob prefix still match (review fix 2026-10-20).
  A pixel miss is no refusal since 2026-10-23 (owner): the edit is baked and the bake commit's line says "name baked
  with a pixel difference: bad 1.97%, mean 1.60, max 217"; only a broken render (more than 25% of the box's pixels off,
  or none of the edit drawn) or a read-back that is not the edit is refused. Since 2026-10-24 (owner; AutoCroissant
  work/fx-rebuild) no content problem refuses either: text that won't fit, typed badges and tokens, styled words and
  font stand-ins bake, each told in the commit line and the baked `_psd` verdict's `reason` ("name 'A' -> 'B'; overflow:
  name: it runs onto 2 lines (it has 1)") and in the preview's `notes`. A flagged bake keeps its baked verdict, alone
  (`{"_psd": ...}`) once no field is left (card_bake.rewrite_entry `keep`); TTSCardMaker branch work/fx-rebuild (not on
  main yet) has build_site put a baked verdict's reason in cards.json's `baked` while `psd` matches the tree's blob, and
  the card page show it ("Image baked: ..."). A refused verdict carries `rules` (card_bake.RULES); one without is tried
  again by `--pending`. Pixel refusals written under the old bar
  (Masked Dedede, PoD11ZOMG, Zero Override) show as refused until the next run bakes them: `build_site.py` (about line
  855) knows nothing of the floor, so the window is the next Card sync run after the change lands (card-edits' 30-minute tick until the cutover,
  2026-10-24; a dispatch closes it at once).

The data gate is owned by **autocroissant-change-control**; /update_stats (the bot's sync) by
**autocroissant-run-and-operate**.

