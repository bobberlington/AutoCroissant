# autocroissant-config-and-flags: global-config

Part of `autocroissant-config-and-flags`; index and scope: `../SKILL.md`.

## global_config.py — committed shared constants

Whole file, 45 lines on 2026-10-23 (verify: `cat global_config.py`). Three constants read the environment first
(`environ.get(name, default)`): `AUTOCROISSANT_LOCAL_DIR` and `AUTOCROISSANT_HISTORY_CLONE` (2026-10-20, so TTSCardMaker's
Actions can run `python -m commands.tts_save` and the build on their checkout without a symlink); `AUTOCROISSANT_BOT_CLONE`
went with the pickle seed on 2026-10-25. Modules also read a few environment variables themselves:
`PSD_TOOLS_FONT_DIRS` (`FONT_DIRS_ENV`: card_bake, font_check), `RUNNER_TEMP` (card_bake's work dir in the Action),
`GITHUB_TOKEN` (the Actions' token when config.py gives none: github_api.token_from_env, git_commit.token),
`DISCORD_ARCHIVE` / `DISCORD_MATCH_REPO` (the Discord archive CLIs) and `SSH_AUTH_SOCK`
(tts_save words its SSH-push error with it). repo_history passes the environment to git with `batch_overrides`
(GIT_TERMINAL_PROMPT=0, ssh BatchMode) and card_history with `GIT_NO_LAZY_FETCH=1`. Verify:
`grep -rn environ --include="*.py" commands/ main.py global_config.py`:

| Constant | Value | Meaning |
|---|---|---|
| `LOCAL_DIR_LOC` | `"~/Desktop/TTSCardMaker"`, env `AUTOCROISSANT_LOCAL_DIR` | the card repo checkout. `/update_stats` no longer reads it (local mode was archived 2026-10-20); commands/tts_save.py reads `TTS/decks.json` and `site/Card Edits.json` under it in standalone runs (the Action sets it to `$GITHUB_WORKSPACE`); the diagnostics scripts (parse_one.py, gap_trace.py) and the archived traversal on branch `archive/local-update-stats` expand it with `expanduser`. This path convention is load-bearing across the toolchain |
| `SITE_URL` (2026-10-20) | `"https://michaeljsr.github.io/TTSCardMaker"` | the card browser: `/website`, `/query` Card page buttons, search links, the site's `data/cards.json` (main.py, query_card.py) |
| `REMIND_JSON` (2026-10-24) | `"reminder.json"` | the reminder store (GITIGNORED, per machine; schema_version 2) |
| `FORUM_JSON` (2026-11-09) | `"forum_votes.json"` | the proposal forum's settings (what /forum_votes set) and the parts done per post (GITIGNORED, per machine; not backed up). Unreadable: the votes are off that session and the file is left untouched |
| `FORUM_VOTES_ON`, `FORUM_ID`, `FORUM_ROLE_ID`, `FORUM_RESULTS_ID` (2026-11-09) | `True`, `1569539619471499324`, `546427268751294475`, `1087579710428565526` | the defaults of commands/forum_votes.py: on, the forum of proposals, the role asked to vote on day 6, the results channel a won post's winner message goes to; `/forum_votes` overrides each, saved in `FORUM_JSON`. On by default for every bot identity: a second one in the same server (the Mac's Waxwell) must be turned off in its own `FORUM_JSON` (run-and-operate §13) |
| `HISTORY_JSON` (2026-10-20) | `"repo_history.json"` | repo path -> (blob, commit that last changed it), written by commands/repo_history.py; gitignored, rebuilt from the clone |
| `FONT_DIRS_ENV` (2026-10-21) | `"PSD_TOOLS_FONT_DIRS"` | the name of the environment variable whose first entry overrides the fonts dir (card_bake, font_check) |
| `CREATED_PATH` (2026-10-22, 6fe7a90) | `"site/Card Creation Dates.json"` | when each card was made (kept by hand); read on every /update_stats (`CardDates`) |
| `RATINGS_PATH` (2026-10-24) | `"site/Card Ratings.json"` | dated card ratings, whole numbers 1-10, from the TTS sessions (`CardRatings`): data only since 2026-11-12 (the import `tts_ratings` deleted; a card rename moves its entries, `CardRatings.order`); the website shows none since 2026-11-11; never read by the bot, the card sync or the checks |
| `DATA_BRANCH`, `CARD_DATA_DIR` (2026-10-22) | `"data"`, `"card_data"` | the card repo's branch holding `db/` (written by Card sync only) and the bot's gitignored copy of it |
| `CARD_TREE_JSON` (2026-10-25) | `"card_tree.json"` | the card repo's last tree, its ETag and Card Edits.json's text (query_card `load_saved`/`_save_tree`): the card list at startup before any request; gitignored, per machine; a corrupt one is ignored and rewritten |
| `EMOJI_JSON` (2026-10-20) | `"type_emojis.json"` | bot application id -> {type emoji name -> blob sha of the icon it was made from} (emojis belong to the bot identity), written by commands/type_emojis.py; gitignored, per machine. Missing, unreadable or no entry for this bot = its existing emojis count as current (no re-upload) |
| `HISTORY_CLONE` (2026-10-20) | `"~/Documents/TTSCardMaker-history.git"`, env `AUTOCROISSANT_HISTORY_CLONE` | bare blobless clone of the card repo, fetched on startup and on every /update_stats; cloned on first use (the Action sets `~/TTSCardMaker-history.git` on its runner). No content diffs or renames run there (they would download blobs): repo_history runs rev-list/ls-tree/merge-base/fetch, and since 2026-10-22/23 `card_history.GitIndex.from_git` runs `git log --raw --no-abbrev --no-renames` with `GIT_NO_LAZY_FETCH=1` (the archive dates, the history recovery); `mailmap_args` fetches head's `.mailmap` blob, the one lazy fetch. It must be a full (non-shallow) clone, else the index raises ValueError and the dates wait for the next run |
| `CARD_REPO`, `CARD_BRANCH` (2026-10-20) | `"MichaelJSr/TTSCardMaker"`, `"main"` | the card repo and its branch, moved here from query_card (`DEFAULT_REPOSITORY`, an alias until 2026-11-12), repo_history (`REPOSITORY`, alias) and tts_save; seeds `card_repo.repository` |
| `API_BASE`, `RAW_BASE` (2026-10-20) | `"https://api.github.com/repos/"`, `"https://raw.githubusercontent.com/"` | URL prefixes used by commands/github_api.py (API) and repo_history/tts_save (raw links) |
| `TYPES_DIR`, `STARS_DIR`, `RULEBOOK_DIR` (2026-10-20) | `"Types"`, `"Types/Stars"`, `"Rulebook"` | card-repo folders: type icons, star icons, and the rule pages' folder; since 2026-11-12 `RULEBOOK_DIR` only keeps card_data's rule-page credits (the pages are under MDW, never cards) |
| `RULEBOOK_SRC`, `RULEBOOK_PAGES` (2026-10-29) | `"site/rulebook"`, `"TTS/Rulebook"` | the rulebook's chapters (card_data writes them into `db/rulebook.json`) and their TTS PDF (`commands.rulebook_pages` prints `Rulebook.pdf` + `pages.json`; tts_save puts the PDF in the Rulebooks bag) |
| `ICON_MANIFEST_PATH`, `AUTHORS_PATH`, `EDITS_PATH`, `RULES_PATH` (2026-10-20) | `"MDW/Fonts/stoogedings-src/stoogedings.json"`, `"site/Card Authors.txt"`, `"site/Card Edits.json"`, `"TTS/decks.json"` | the hand-kept files in the card repo (font manifest, card authors, website edits, TTS deck rules). The website files moved from `MDW/` to `site/` on 2026-10-20 (TTSCardMaker 13ac680); the one-path `*_PATHS` tuples were collapsed to these on 2026-10-25. Moved here from psd_analyzer and tts_save (psd_analyzer re-exports EDITS_PATH) |
| `MAILMAP_PATH` (2026-10-23) | `".mailmap"` | the card repo's git mailmap (one person's git names as one): `card_history.mailmap_args` passes head's blob to `git log` for `%aN` (the API path's `card_edits.Mailmap` until 2026-10-25) |
| `TTS_SAVE_PATH` (2026-10-20) | `"TTS/Impossibility Simulator.json"` | the Tabletop Simulator save in the card repo, updated by TTSCardMaker's card-sync.yml TTS save step since the cutover 2026-10-24 (tts-save.yml before; /update_tts_save until 2026-10-25); it passes the path on the command line; players download it from its raw link (commands/tts_save.py) |
| `TIMEZONE` | `ZoneInfo("America/Los_Angeles")` | reminder times are PST/PDT — `/set_reminder when:` is interpreted in this zone (ops details: autocroissant-run-and-operate) |

Removed 2026-10-25 (DATA_BUILD_ACTION.md step 10): `ALIAS_PKL`, `STATS_PKL`, `OLD_STATS_PKL`, `DETAILS_JSON` and the
cutover switch `CARD_SYNC` (True since 2026-10-24); the card data is the data branch's (`DATA_BRANCH`, `CARD_DATA_DIR`).
Card data schemas and the data gate are owned by **impossibility-cards-reference** and **autocroissant-change-control**.

