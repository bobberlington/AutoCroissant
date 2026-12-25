# autocroissant-config-and-flags: module-constants

Part of `autocroissant-config-and-flags`; index and scope: `../SKILL.md`.

## Module-constant catalog

Every `commands/*.py` opens with a `# Configuration` (or `# Configurable Parameters`) block.
Catalog per module, verified 2026-07-11; re-verified 2026-10-20:

### card modules: commands/card_data.py, psd_parser.py, psd_analyzer.py (psd_analyzer split 2026-10-20; the build in card_data.py since 2026-10-22)

The first rows and `UPDATE_RATE`/`EXCLUDE_FOLDERS` live in commands/card_data.py (run by the Card sync
Action). repo_traverser.py (the legacy /update_stats, with `_tree_etags`/`_file_cache`, `LOOKUP_WORKERS` and
`COMMITS_PAGE`) was removed 2026-10-25.

| Constant | Value | Meaning |
|---|---|---|
| `DOWNLOAD_WORKERS` (2026-10-20) | `4` | PSDs the build fetches and parses at a time (parse in the workers since 2026-11-08) |
| `AHEAD` (2026-10-23) | `8` | PSDs read and not yet kept by the main thread, at most |
| `RANGE_REFUSALS` (2026-10-23) | `3` | PSDs whose range read gets a 4xx, a 5xx or no connection before the run downloads the rest whole (one odd PSD leaves range reads on); the build always tries range reads (the `RANGE_READS` off switch went 2026-11-12; card_check's range reads and `--all` too, it reads whole blobs from the guards' clone) |
| `TITLE_REGION_RATIO` (2026-10-20) | `0.12` | the title region: text layers above this share of the card height are title candidates (`title_layers`); hidden ones name nothing since 2026-10-25 (the `alt_names` field dropped on 2026-11-10) |
| `UPDATE_RATE` | `25` | progress cadence of the build: a line every 25 processed cards (`num_updated % UPDATE_RATE == 0`) |
| `TYPE_REGION_RATIO` | `0.5` | fraction of card height splitting "creature type icons" (above midline) from "inject-into-ability icons" (below). Semantics: impossibility-cards-reference |
| `EXCLUDE_FOLDERS` | `["Markers", "MDW"]` | top-level TTSCardMaker folders skipped during stats traversal |
| `EXPORTED_STATS_NAME` | `"stats"` | `/export_cards` writes `stats.csv` / `stats.txt` in the REPO ROOT (psd_analyzer.py:246, 253) — gitignored via `*.csv` / `*.txt` |
| `EXPORTED_RULES_NAME` | `"rules"` | `/export_rulebook` writes `rules.txt` in the repo root (psd_analyzer.py:307) |
| `COLUMN_ORDER` | field names, `'aliases'`…`'subtype'` (`'subseries'` after `'series'` since 2026-10-20) | display/export field ordering for card text output and the CSV columns (used psd_analyzer.py:115-116, 237) |
| `ICON_FONT_PREFIX` (2026-10-19) | `"stoogedings"` | a text-layer style run whose font PostScript name starts with this (case-insensitive) is read as icon tokens; the font's full name is `stoogedings-Regular`. Changing it without renaming the font in TTSCardMaker silently turns token parsing off |
| `ICON_MANIFEST_PATH` (2026-10-19) | `"MDW/Fonts/stoogedings-src/stoogedings.json"` | repo-relative path of the font manifest (aliases + codepoints), read by `_repo_text`: fetched by blob sha through the GitHub API and cached in `_file_cache` (a local clone's is read by `card_check.clone_vocabulary`: the card checks and the diagnostics scripts). Missing file = plain names only, no aliases or Glyphs-panel characters. A cross-repo contract with TTSCardMaker's build script (ttscardmaker-companion §1.3) |
| `ICON_VARIANTS` (2026-10-19; glow and darkglow 2026-10-23) | `("", "tint", "sticker", "no", "glow", "darkglow")` (psd_parser.py:32) | the `:variant` suffixes the parser accepts (all but `no` read as the plain icon); any other suffix is an `UNKNOWN ICON TOKEN` problem |
| `ICON_SCAN_PATTERN` (2026-10-19) | `\[[^\[\]\r\n\x03]{1,52}\]` or one character in U+E000–U+F8FF or ★ (U+2605) | what the parser treats as a candidate token: a bracketed run of 1-52 characters (the longest icon name with `:darkglow`) on one line, a Private Use Area character, or the star. Semantics: impossibility-cards-reference §4.1 |
| `EDITS_PATH` (2026-10-20) | `"site/Card Edits.json"` | website fixes (`site/` since 2026-10-20, `MDW/` before). Read on every `/update_stats` (`CardEdits`, `_apply_edits`; PSD values kept in `card.parsed_values`) and by `populate_files` for website names/aliases. Fields = the website's EDIT_FIELDS (`CardEdits.TYPES`; `subseries` since 2026-10-20, database-only like note/aliases/hidden: impossibility-cards-reference §6). Missing or bad JSON: warning, cards unchanged |
| `AUTHORS_PATH` (2026-10-20) | `"site/Card Authors.txt"` | card-repo path of the authors file. It is read on every `/update_stats` (`_repo_text`, cached by blob sha) and applied to every card (`CardAuthors`, `_apply_authors`). If missing or unreadable, a warning is printed and authors stay as they are. Semantics: impossibility-cards-reference (Author) |
| `STAR_CORE_ALPHA` (2026-10-20) | `129 / 255.0` (0.5 until 2026-10-26) | opacity at or above which a star layer's pixels count as its core (`_core_of`, `star_pieces`): over half, so a painted 128 shadow is not (Leshy) |
| `EFFECT_LAYER_TAG` (2026-10-20) | `" FX: "` | marks an effect layer (`Ability FX: Blazing`, made by TTSCardMaker `MDW/Scripts/Effect Layers.jsx`). Such layers are skipped by the walk and checked afterwards. Semantics: impossibility-cards-reference §4.2 |
| `EFFECT_COVERAGE_MIN` (2026-10-20) | `0.95` | minimum share of an effect layer's opaque pixels that must sit on its text layer's pixels; below it the card gets `EFFECT LAYER OUT OF DATE` (fresh layers score 1.0, a stale test scored 0.268) |
| `PARSER_VERSION` (2026-10-21) | `7` (psd_parser.py:27; 3 and 4 on 2026-10-25: a PSD's pictures, then the census fixes; 7 since 2026-11-09, 8a1787e3) | stamped on every parsed card (`CardInfo.parser_version`); the Card sync build re-parses a card whose stamp differs, once (card_data.py:203), and retries a PSD that failed under another version (:1361). Bump it when a parser change must reach the stored cards: the next run reads every PSD (769 on 2026-11-21) |

### the card data build: commands/card_data.py (2026-10-22; docs/Campaigns/DATA_BUILD_ACTION.md)

Build mode only (`python -m commands.card_data`); legacy /update_stats ignores them. CLI flags, not config.py.

| Constant | Value | Meaning |
|---|---|---|
| `BUDGET` | `400` | REST PSD downloads per run (`--budget`); the rest go to `pending.stale` and the next run reads them. Two runs an hour stay at 800 of the token's 1,000 requests |
| `RATE_FLOOR` | `150` | no more REST downloads once `X-RateLimit-Remaining` is below this |
| `MIN_CARDS`, `FLOOR_SHARE` | `100`, `0.95` | gate G1 |
| `ARCHIVE_MIN`, `ARCHIVE_SHARE` | `5`, `0.01` | gate G2: at most max(5, 1%) archived a run (`--allow-archive` lifts it) |
| `REPARSE_MAX` | `25` | gate G4: same-blob re-parses that changed a record, without approval (`--full`, kept in `pending.full` while a budgeted re-parse goes on); a details-only re-read is not counted |
| `QUALITY_SLACK`, `DETAILS_SHARE` | `3`, `0.05` | gate G5 |
| `SPARSE_FILES` | 18 paths | what card-sync.yml checks out of AutoCroissant: the build's, the bake's and the save's import closure (tests/test_card_data.py runs `--help` on all three CLIs with exactly this list) |
| `EXIT_OK`, `EXIT_ERROR`, `EXIT_GATE` | `0`, `1`, `2` | written or nothing to do; an error (a file not fetched included); a gate refused |
| changelog `MESSAGES_MAX` | `20` | Discord posts per run (one per push); the rest wait for the next run (commands/changelog.py) |

`EXCESSIVE_STAT_EXCLUSIONS` went on 2026-10-21: a stat above 20 (10 until 2026-11-06) is allowed per card by `allow_high_stats` in Card Edits.json.
The exclusion set is a per-card whitelist the owner wants to eventually eliminate ("perfect
extraction" goal). Their semantics and the validation rules live in
**impossibility-cards-reference**; the elimination campaign in
**autocroissant-psd-extraction-campaign**.

### commands/query_card.py (line 37)

| Constant | Value | Meaning |
|---|---|---|
| `DEFAULT_MATCH_RATIO` | `0.6` | difflib fuzzy-match cutoff; seeds `card_repo.match_ratio` |

It seeds a field of the `CardRepository` dataclass whose singleton is `card_repo`; its `repository` field is
global_config's `CARD_REPO` (query_card's `DEFAULT_REPOSITORY` alias went 2026-11-12 with `/set_repo`).
`card_repo.repository` is also the repo `/update_stats` traverses and, since 2026-10-19, the repo
`/sync_emojis` lists icons from.

### commands/card_grid.py (2026-10-25; /query_ability's grid images)

| Constant | Value | Meaning |
|---|---|---|
| `COLUMNS`, `ROWS` (`PER_GRID`) | `4`, `5` (20) | cards per grid image, so per message; a row is as tall as its tallest card (2:3 or 1:2) |
| `CARD_W` | `300` | px per card; with `GAP` 8 a grid is 1240 px wide (about 1240 x 2500-3100, 1.2-1.6 MB JPEG) |
| `LABEL_H`, `FONT_SIZE` | `34`, `20` | the "n. name" line under each card (cut with an ellipsis) |
| `QUALITY` | `88` | grid JPEG quality, 4:4:4 so card text stays sharp |
| `CACHE_DIR` | `"card_images"` | gitignored: `<PNG blob>.jpg` per card at `CARD_W`; a picture is downloaded once per blob (the website's thumb always cached; a raw PNG only from a commit-pinned link, a branch link can lag on the CDN), stale blobs pruned after each grid answer |
| `POOL` | `4` | parallel picture downloads |
| `THUMB_W` | `360` | since 2026-11-13 a card's picture is first the website's `thumbs/<blob[:16]>-360-<tag>.avif` (tag: cards.json `thumbs["360"]`, kept as `card_repo.thumb_tag`; ~25 KB vs the PNG's ~1.9 MB); any failure (404 before the site deploys a new PNG, decode error) falls back to the raw PNG |
| `AVIF` | `features.check("avif")` | Pillow can read AVIF (the 13.0.0 wheels bundle libavif); False: raw PNGs only |

### commands/utils.py (lines 18-19)

| Constant | Value | Meaning |
|---|---|---|
| `BREAK_LEN` | `1950` | max chunk length for `split_long_message` (Discord hard limit is 2000; 50 chars of headroom preserves ``` code fences). Queue/splitting mechanics: autocroissant-architecture-contract |
| `ADMINS` | getattr, default `[]` | see config.py table above |

### commands/music_player.py (lines 26-67)

| Constant | Value | Meaning |
|---|---|---|
| `MUSIC_BASE_DIR` | `"music/"` | download/playback directory (gitignored; the dir is kept by the tracked `music/.gitignore` stub — no `.gitkeep` exists despite .gitignore's `!music/.gitkeep` exception) |
| `SKIP_FILES` | `{".gitignore", ".DS_Store"}` | filenames ignored when traversing `music/` (defined music_player.py:30, used :171, :470) |
| `cookies_from_browser` | derived (line 37): `browser_cookies`, default False | see the browser_cookies section |
| `ydl_opts` | dict, music_player.py:50-58 | yt-dlp options: bestaudio, restricted filenames, `music/%(title)s-%(id)s.%(ext)s` template, `keepvideo` from KEEPVIDEO, Safari `cookiesfrombrowser` iff `cookies_from_browser`, quiet. `POSTPROCESS=True` appends mp3-320k extraction (61-67). Built ONCE at import — all its config fields are restart-required (the YoutubeDL objects themselves are made on first use since 2026-10-20) |

### commands/diffusion.py (lines 21-119)

> **AI left main on 2026-10-20:** this section applies to branch `archive/ai-generation` (main has no AI code).


| Constant | Value | Meaning |
|---|---|---|
| `MODELS_FOLDER` | `"./models/"` | where `.safetensors` checkpoints live (gitignored; the dirs are kept by the tracked `models/README` and `models/loras/README` stubs — no `.gitkeep` exists despite .gitignore's `!models/.gitkeep` exception) |
| `LORAS_FOLDER` | `"./models/loras/"` | where LoRA `.safetensors` live |
| `POSSIBLE_SCHEDULERS` | `["dpm++ sde", "dpm++ sde karras", "euler a"]` | whitelist enforced by `/set_scheduler` only (diffusion.py:427) |
| `SD15_RGB_FACTORS`, `SDXL_RGB_FACTORS(+_BIAS)`, `FLUX_RGB_FACTORS(+_BIAS)` | matrices, diffusion.py:36-119 | latent→RGB preview math cribbed from ComfyUI's latent_formats.py — not tunables, leave alone |

### commands/github_api.py (lines 12-18, added 2026-10-20)

| Constant | Value | Meaning |
|---|---|---|
| `GIT_TOKEN` | getattr, default `""` | the one place the token is read (it used to be read in 4 modules); `config` is optional here, so `python -m commands.tts_save` runs without config.py |
| `HEADERS` | `{"Authorization": "token ..."}` or `{}` | auth for every GitHub REST call the bot makes |
| `RAW_MEDIA` | `"application/vnd.github.raw"` | Accept header for a blob's bytes |
| `RETRY_WAITS` | `(1, 2)` | seconds between the 3 tries of `get_with_retry` (connection error, 429 or 5xx) |

Also new 2026-10-20: `NET_TIMEOUT = 120` (commands/update_bot.py, seconds per git fetch or pull) and
`MAX_CONTENT = 2000` (main.py:831, Discord's message limit; longer content is split before sending).

### commands/type_emojis.py (lines 18-29, added 2026-10-19)

| Constant | Value | Meaning |
|---|---|---|
| `EMOJI_SIZE` | `128` | emoji canvas in pixels (Discord shows emojis at 48 px or less; 128 stays sharp enlarged; the 256 KB upload limit is far away) |
| `MAX_NAME_LEN` | `32` | Discord's emoji-name limit; longer names are cut at a word boundary |
| `ICON_FOLDERS` | `("Types", "Types/Stars")` | the repo folders whose PNGs become emojis (direct children only) |
| `NO_SUFFIX` | `"_no"` | name suffix of the crossed-out copy made for every `Types/` icon (not stars): `[fire:no]` → `:fire_no:` |
| `NO_RED` | `(224, 27, 34, 255)` | the prohibition-sign red, the same as the font's `:no` (`#e01b22`) |
| `TOKEN_PATTERN` | `\[([^\[\]\n]{1,52})\]` | what `render_type_tokens` tries to replace; brackets that aren't a known emoji stay text |
| `type_emojis` | `{}` at import | module-level map emoji name → `<:name:id>`, filled by each sync. Empty until the startup sync finishes |

Name rules (lowercase; dots and apostrophes dropped; other non-alphanumeric runs → `_`; 32-char cut) are
in `emoji_name`. They must stay compatible with the parser's canonical token names — see
ttscardmaker-companion §1.6.

### commands/tts_save.py (Configuration block, added 2026-10-20)

| Constant | Value | Meaning |
|---|---|---|
| `RULES_PATH` | `"TTS/decks.json"` (global_config.py since 2026-10-20) | deck rules (which repo PNGs each complete deck holds): the checkout's, else raw main |
| `HTTP_TIMEOUT` | `30` s | the raw rules read (the website's cards.json fallback for names deleted 2026-11-12: `--names` only) |

The bot's own run (`update_repo_save`, /update_tts_save, committing through git_commit) was retired 2026-10-25; tts_save is
the card-sync.yml CLI only.

### commands/git_commit.py (Configuration block, added 2026-10-21; shared by card_bake and card_guards)

| Constant | Value | Meaning |
|---|---|---|
| `AUTHOR`, `GIT_IDENTITY` | AutoCroissant / autocroissant@gmail.com | the commit author and committer (API and SSH paths alike; as the PICKLE commits) |
| `COMMIT_TRIES` | `3` | how many times a caller redoes its step when the branch moved (409/422, or a rejected push) |
| `CONFLICT` | `(409, 422)` | ref update refused: not a fast forward |
| `NO_WRITE` | `(401, 403, 404)` | POST git/blobs refused: the token can't write (classic PATs get 404); `cant_write` remembers it until a restart |
| `GIT_TIMEOUT`, `API_TIMEOUT` | `300` s each | per git call in the history clone / per API call (a PSD blob is up to 85 MB, 113 MB as base64) |
| `cant_write` | in-memory, starts `False` | set on a NO_WRITE reply that is not a rate limit; every later commit goes over SSH |
| `token()` | `github_api.GIT_TOKEN`, else env `GITHUB_TOKEN` | the Actions have no config.py; `github_api.token_from_env()` patches the fetch headers the same way |
| `commit_files(...)` | | a rate-limited 403 raises `Transient` (the Action reports it; `ssh_on_limit` and `limited`, the bot's TTS save's, removed 2026-10-25) |

Removed 2026-10-20 with the post-/update_stats run (TTSCardMaker's Action owns the automatic path: tts-save.yml, card-sync.yml since 2026-10-24):
`IMAGES`, `_retry`, `_watched`, `save_affected`, `update_after_stats`.

### commands/font_check.py (Configuration block, added 2026-10-21)

| Constant | Value | Meaning |
|---|---|---|
| `FONTS_DIR` | `"MDW/Fonts"` | the card repo's fonts folder; top level only (`stoogedings-src/` is the icon font's source) |
| `EXCLUDE_FOLDERS` | `("MDW", "Markers")` | PSDs under these path parts are not cards (card_data's list) |
| (`ROLE_ID`, `FONT_NOTE`) | in `commands/standards_post.py` since 2026-11-11 | the card makers' role (`546427268751294475`, the only role ping of the standards post, pinged only when a font is missing) and the per-card note "the {font} font is not in MDW/Fonts ({layers}), bite this user" of the one standards post per push |
| `NOBODY` | `"Someone"` | the author when no login is known (`--psd` files, the bot) |
| `API_TIMEOUT` | `60` s | per GitHub API call |
| `FILES_PAGE` | `300` | the compare and commit APIs list at most this many files; a bigger push, or a commit listing that many, is noted in the report |
| `COMMITS_PAGE` | `250` | the compare API lists at most this many commits; a bigger push is noted (later files may carry the wrong author) |

The Actions' token: `GITHUB_TOKEN` from the environment when config.py supplied none (`github_api.token_from_env()`, called by font_check's and card_bake's entry points since 2026-10-21).

### commands/card_check.py (Configuration block, added 2026-10-21; CLI only)

| Constant | Value | Meaning |
|---|---|---|
| (`LINE`, `SHORT`) | in `commands/standards_post.py` since 2026-11-11 | the standards post's line per card and each note as the action (owner 2026-11-06); the card check's job summary and comment use `short()` too |
| `UNREADABLE` | `"could not be read"` | the error line's wording for a PSD psd-tools can't open or an edits file that isn't JSON |

Shared with font_check (imported): `NOBODY`, `API_TIMEOUT`; the token
through `github_api.token_from_env()`. Repo paths from global_config: `TYPES_DIR`, `STARS_DIR`, `ICON_MANIFEST_PATH`, `EDITS_PATH`.
It runs from card-guards.yml's check job since 2026-10-25 (card-check.yml before; its `SPARSE_FILES` went: the guards'
`card_guards.SPARSE_FILES` holds its closure).

### commands/psd_details.py (Configuration block, added 2026-10-21)

| Constant | Value | Meaning |
|---|---|---|
| `VERSION` | `15` | the details file's `"version"` (2 `parts`, 3 colour `runs`, 4 `stat_caps`, 5 `frame` and `px`, 6 `lf`, `badges`, `just`, 7 `stroke`, 8 text `fx`, 9 `lead`, 10 `heads`, 11 parts' `clip`, 12 text `effects`, `fb` (faux bold), `outline` (stacked Strokes), 13 `fr` (letters in another font), 14 `faces` (the fonts its characters are set in), 15 `rim`, `rims` (see-through, centred and gradient Strokes)); a bump makes the next Card sync read every record again (budgeted, chained runs; 11 -> 13 on 2026-11-21: data e111f436, all 769 current records v13; 13 -> 14 on 2026-11-22: data bf790043, all 769 v14) |
| `TEXT_CHARS` | `2000` | characters of text kept per type layer |
| `TREE_CHILDREN`, `TREE_DEPTH` | `80`, `8` | the compact layer tree's caps; past them one `MORE` entry (`["…", "more", true]`) |
| `DRAWN` | `("pixel", "smartobject", "shape")` | digit-named layers of these kinds are drawn bar cells (stat encoding `pixel`); exposure-style adjustments are `template` / `two-row` |
| `GRADIENT_SPREAD` | `60` | levels a gradient Stroke's stops may be off their mean (the plates' `far`; VERSION 15, 2026-11-22) |

No CLI since 2026-10-25 (the one-time backfill is done). In the build the `supplied` flags come from
`psd_details.font_index()` (`PSD_TOOLS_FONT_DIRS`, else the checkout's MDW/Fonts).

### commands/card_runner.py (removed 2026-10-25)

Its `bake_lock` and the startup sweep of temp PSDs (`TEMP_PSD`, `TEMP_AGE`) went with the legacy /update_stats: the bot
parses no PSD.

The bake (card-sync.yml) takes the Action's token: `card_bake.run` calls `github_api.token_from_env()`, and
`git_commit.token()` prefers `GIT_TOKEN`, else `GITHUB_TOKEN`. The work dir is card_bake's (`RUNNER_TEMP` else a fresh `mkdtemp`). The fonts dir
(`card_bake._fonts_dir`): `PSD_TOOLS_FONT_DIRS`' first entry, else the checkout's `MDW/Fonts` (the `fonts_cache/` fallback
for the jetson went on 2026-10-25: nothing there bakes).

### commands/analytics.py — reminders (lines 28-81, added 2026-10-19; adapter block 2026-10-24)

The "Bot adapter" block at the top holds what differs from OJWikibot's copy of the module: `STORE_PATH`
(`REMIND_JSON`), `STORE_SCHEMA`, `TIME_SEMANTICS`, `ZONE_LABEL` ("Pacific time"),
`RUN_AS_CREATOR = True`, `ALLOW_POSITIONAL = True`, `CHANNEL_RETRY` and `is_admin`. An unreadable store turns
reminders off (`ON_LOAD_ERROR`, whose "raise" nothing set, deleted 2026-11-12).

| Constant | Value | Meaning |
|---|---|---|
| `SCHEMA_VERSION`, `KEYS` (2026-10-24) | `2`; the 11 stored fields | reminder.json's format; a newer schema_version is refused |
| `NOT_SCHEDULABLE` | `{"reminders"}` | commands a reminder can't run (the panel needs a real user) |
| `PANEL_TIMEOUT`, `SELECT_SIZE` | `600` s; `25` | an idle panel closes; options per jump list (more: 23 per page plus earlier/later) |
| `REMINDER_VERSION` | `3` (2 until 2026-10-20) | stored as `v` on each reminder once migrated; reminders without `v` are read with the old command semantics, and any reminder below the current version is migrated on load (3 = retired options stripped) |
| `MAX_INTERVAL` | `timedelta(days=366)` | upper limit for `offset` and `frequency` (longer = typo, and huge values overflow datetime) |
| `CHANNEL_RETRY` | `timedelta(hours=1)` | how long a one-shot reminder whose channel is gone waits before trying again |
| `INTERVAL_UNITS` | s/m/h/d/w in seconds | the units `offset`/`frequency` accept; combinations like `1d12h` are allowed |
| `WEEKDAYS`, `TIME_FORMATS` | Monday-first names; `("%H:%M", "%I%p", "%I:%M%p")` | what `when` accepts (weekday prefixes need 3+ letters) |
| `TRUE_WORDS`, `FALSE_WORDS` | true/yes/y/on/1 and false/no/n/off/0 | how boolean command options are read (any case) |
| `DATE_PREFIX`, `WORD_PREFIX`, `INTERVAL_FULL`, `INTERVAL_PART`, `OPTION_NAME` | compiled regexes | the `when`, interval and `name:value` grammars |

None of these is a config.py field; changing them is a code change. Reminder behavior in practice:
autocroissant-run-and-operate §9.

### commands/forum_votes.py (2026-11-09; the proposal forum)

| Constant | Value | Meaning |
|---|---|---|
| `PASS_MINUTES` | `5` | main's `process_forum_votes` loop: due steps run at most this late |
| `PING_AFTER`, `CLOSE_AFTER` | 6 days, 7 days (from the post's creation) | the role is asked to vote and Closing Soon added; the close |
| `OPEN`, `SOON`, `CLOSED` | `"Open"`, `"Closing Soon"`, `"Closed"` | forum tags, matched by name in any case; a missing one is logged once, never made |
| `UP`, `DOWN`, `ABSTAIN` | 👍, 👎, `"abstain"` | the reactions; :abstain: is found by name in the server's emojis, else the bot's application emojis; it never counts |
| `MAX_TAGS` | `5` | Discord's tags per post: removals first, then the add or a logged skip |
| `HISTORY` | `50` | recent messages searched for a bot's ping or note in the post, and its winner message in the results channel (this one's or another identity's), before sending one |

### commands/card_sync.py (2026-10-22; the bot's card data)

| Constant | Value | Meaning |
|---|---|---|
| `ACTIONS_TOKEN` | getattr, default `""` (card_sync.py:38) | the config.py field above |
| `WORKFLOW` | `"card-sync.yml"` | the card repo's Card sync Action that `force_update` / `cards:` dispatch |
| `POLL_SECONDS` | `15` | between two looks at a dispatched run's Card data job (the state is edited into the reply) |
| `WAIT_MINUTES` | `30` | a dispatched run's Card data job is followed this long (not its Bake and save) |
| `DATA_JOB`, `MAIN_JOB` (2026-10-25) | `"Card data"`, `"Bake and save"` | card-sync.yml's lane job names: the followed job, and the lanes the notes judge |
| `LANE_RUNS` (2026-10-25) | `5` | notes: the runs whose jobs are read for each lane's last outcome (one request a run) |
| `EDIT_MINUTES` | `14` | progress edits stop here (Discord's interaction lasts 15 minutes) |
| `REFRESH_SECONDS` (2026-10-25) | `120` | on use: a card command or autocomplete looks at the data branch at most this often (any sync counts) |
| `READERS` (2026-10-25) | 7 slash command names | the commands that read card data, so look on use (autocomplete always does) |
| `ERRORS_SHOWN` (2026-11-11, from font_check) | `10` | error lines in the /fonts reply, from the manifest's fonts report (`fonts`: `checked`, `missing` {font: {path: [layers]}}, `errors`; written by the data build, font_check.fonts_report) |

No clock in the bot since 2026-10-24: card-sync.yml starts itself on a card push (its `push` trigger). Since 2026-10-25
(owner: only main's writes wait; branch work/split) its data lane (job `data`, the data branch, posts, site) runs at once
and its main lane (job `main`: the bake and the TTS save on main) goes at once too since 2026-11-03 (owner: no 30-minute
timer; before, the environment `card-sync-quiet`'s wait timer held it 30 minutes after the first card push of a burst). /update_stats only syncs, and since
2026-10-25 card commands sync on use (run-and-operate section 12), so no reminder is needed.

