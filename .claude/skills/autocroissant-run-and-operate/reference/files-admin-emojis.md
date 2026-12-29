# autocroissant-run-and-operate: files-admin-emojis

Part of `autocroissant-run-and-operate`; index and scope: `../SKILL.md`.

## 8. Artifact conventions — where files land

All paths relative to the CWD the bot was started from (= repo root, always).

| Artifact | Produced by | Location | Committed? |
|---|---|---|---|
| `reminder.json` | /set_reminder, /reminders, every firing (schema_version 2, `ReminderStore` in analytics.py) | repo root | NO (gitignored) — per-machine; production's copy is committed to `backup/reminder.json` (§9). Edit by hand only with the bot stopped |
| `reminder.json.tmp` | every reminder save (written, fsynced, then renamed over reminder.json) | repo root, normally gone within milliseconds | NO (gitignored). If a hard kill leaves one behind, delete it |
| `forum_votes.json` (+ `.tmp`) | /forum_votes and every step of the proposal forum (commands/forum_votes.py) | repo root | NO (gitignored) — per-machine, not backed up; a lost one costs no repeat ping, note or forward (the bot looks for its own message in the post, or in the results channel, first) |
| `repo_history.json` | startup and every /update_stats (commands/repo_history.py; a failed refresh retries on the next one) | repo root; its bare clone at `~/Documents/TTSCardMaker-history.git` | NO (gitignored) — per-machine, rebuilt from the clone if deleted |
| `stats.csv` / `stats.txt` | /export_cards (`as_csv` picks which) | repo root | NO (gitignored via `*.csv`/`*.txt`) |
| `rules.txt` | /export_rulebook | repo root | NO (gitignored) |
| Music downloads | /play | `music/`, named `%(title)s-%(id)s.%(ext)s` (restrictfilenames on); playlists get a `music/<playlist title>/` subfolder (music_player.py:52-53, 250-251) | NO (`music/` gitignored) |
| Temp PSDs | the card bake and card check on the bot's machine (when a PSD downloads whole) | OS temp dir via `mkstemp`; deleted after each parse. (Until 2026-10-25 startup deleted the ones a cut-off run left: `sweep_temp_psds`, c0fc117; the bot parses no PSDs since.) | n/a |
| Card bake work dir | card-sync.yml's Bake step (card_bake.run) | OS temp dir via `mkdtemp(prefix="card-bake_")` per run (`$RUNNER_TEMP/card-bake` on the Action), kept: edited PSD, merged PNG, before/after/diff crops, `report.md`, the rewritten edits file; the report is also posted in Discord as `card_bake_report.md` | n/a (commits go to the card repo) |
| Type emojis | /sync_emojis, startup sync, /update_stats on a changed tree | Discord-side application emojis owned by the logged-in bot identity; `type_emojis.json` (repo root) records each one's icon blob, per bot identity | NO (gitignored) — per-machine; if deleted, startup adopts the existing emojis as current |
| `card_data/` | startup, every /update_stats and card commands on use (commands/card_sync.py, `card_db.sync`) | repo root: the card repo's `data` branch's `db/` (`card_db.BOT_DATA_FILES`: `stats.json`, `old_stats.json`, `rulebook.json`; `manifest.json`; never `psd_details.json`, the build's and card tools' alone, a leftover deleted at the next data move) plus `sync.json` (the data commit held and its ETag); each file replaced atomically, the manifest and `sync.json` last | NO (gitignored) — the Card sync Action's output; delete it and the next sync fetches it again (about 3 MB) |
| `card_tree.json` | startup (read), every card list fetch whose tree or Card Edits.json changed (commands/query_card.py) | repo root: the card repo's last tree (paths and blob shas), its ETag and Card Edits.json's text, with a sha256; written atomically | NO (gitignored) — delete it and the next start fetches the tree whole |
| `.ssh/` deploy key | operator-provisioned | repo root | NO (gitignored) — per-machine, SECRET |
| Offline test suite | developers (`python -m pytest -q -n auto tests`, before a push) | `tests/` (goldens in `tests/goldens/`, re-pinned only by `tests/make_goldens.py`) | YES — code; never writes the reminder store |
| 2026-10-20 optimization-pass audits and regression scripts | the optimization pass (read-only audits; sandboxes in /tmp) | reports on (`docs/Finished/optimization-pass-2026-10-20/`: profile.md, network-robustness.md, network-speed-results.md, code-health.md, docs.md, refs_table.md); scripts in `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/optimization/` | YES — scripts on main (same commit as this row), reports on the archive branch only |

## 10. Guild admin quick table

| Command | Gate | Notes |
|---|---|---|
| `/purge [user] [num] [bulk]` | admin (since 2026-10-22) | Deletes messages in the current channel; defaults to the BOT's own messages, num 100 (`-1` = up to 1,000,000); `bulk:True` is faster but needs the bot to have Manage Messages (main.py:715-730; the gate at :725). A reminder cannot run it (`user` has no default) |
| `/list_guilds` | admin | Name, ID, member count per guild |
| `/leave_guild guild_id` | admin | Numeric ID required |
| `/list_guild_channels guild_id` | admin | Works with default intents |
| `/get_channel_messages guild_id channel_id [limit]` | admin | Default 50, `-1` = all (1M cap); text channels only; oldest first; only you see it, every part, and it pings nobody; permission failure -> "I don't have permission to read messages in that channel." |
| `/react reactions [message_id]` | none | Space-separated emojis (`👍 👎` or `<:custom:1234567890>`); no id = most recent message; replies "Added X/Y reactions..." |
| `/sync_global` | admin | Section 4 |

## 11. Type emojis (/sync_emojis)

Added 2026-10-19 (`commands/type_emojis.py`). The bot turns `[fire]`-style tokens in its
replies into emoji icons. As of 2026-10-19 only `/query_rulebook` uses this; it now sends plain escaped
text instead of a code block, because code blocks don't render emojis.

- **What gets uploaded**: Discord *application* emojis (owned by the bot application, usable wherever the
  bot posts, not guild emojis) made from the PNGs in TTSCardMaker `Types/` (35) and `Types/Stars/` (56) on the
  card repo (`MichaelJSr/TTSCardMaker`, branch main), plus a crossed-out `<name>_no`
  copy of each `Types/` icon (35): **126 emojis** as of 2026-10-19. Names and images: see the rules below.
- **They belong to the logged-in bot identity.** On the dev Mac that is "Waxwell" (2026-10-19); the
  production AutoCroissant identity has its own set, uploaded on its own first startup. Same token on two
  machines = same emojis.
- **Startup**: `init_type_emojis` uploads only the MISSING ones (none deleted, none re-uploaded), records existing
  emojis that `type_emojis.json` lacks as current, and loads the token map. Terminal line: "Type emojis: 126 icons and crossed-out variants in <repo>, N uploaded, 126
  ready." Until it finishes, or if it fails ("Emoji sync failed: ..."), tokens stay as plain text.
- **/update_stats keeps them current** (2026-10-20): after a changed, complete tree of the card repo
  (never on "Nothing changed", never from a tree without `Types/` icons),
  `sync_changed_emojis` compares each icon's blob sha with `type_emojis.json` (bot application id -> {emoji
  name -> blob it was made from}, gitignored) and replaces only emojis whose icon is new or edited (with its
  `_no` copy), deletes the ones whose icon is gone, and says one line: "Type emojis: 2 updated, 1 removed"
  (silent when nothing changed; no Discord call then). Icons download from raw links (commit-pinned when
  repo_history knows the blob) and are checked against the blob sha; only a lagging raw main falls back to
  the git/blobs API, so syncs cost no API quota. An emoji with no recorded blob (first start after deploy,
  JSON deleted, a new bot identity) counts as current, so nothing is re-uploaded; an icon edited meanwhile
  needs `/sync_emojis refresh:True`. On any failure the tree ETag is dropped and the line ends "(next
  /update_stats retries)".
- **/sync_emojis `[refresh]` `[prune]`** (admin only): the manual full sync, reported in the channel. Uploads
  missing icons and icons edited since their emoji was made; `refresh:True` re-uploads every icon.
  `prune:True` deletes bot emojis whose icon is no longer in the repo; without it they are only listed ("No
  longer in Types/ (kept, use prune:True to delete)"). It retries failed uploads (not deletes) right away.
- **Rendering rules** (`render_type_tokens`): a known token becomes its emoji; `[fire:no]` becomes the
  `fire_no` emoji, or 🚫 followed by the fire emoji if `fire_no` doesn't exist; unknown brackets such as `[X]`
  or `[Status]` stay as text.
- **Naming and image rules** (needed when a Types/ file is renamed): lowercase; dots and apostrophes
  dropped; any other run of non-alphanumerics becomes `_`; at most 32 characters, cut at a word boundary
  (`thunderfury_blessed_blade_of_the`). Images are 128x128 transparent PNGs, the icon cropped to its visible
  pixels and centered; small pixel art is enlarged nearest-neighbor so it stays crisp; `_no` adds a red ring
  and slash in the same red as the font's `:no`. The font side of these names: ttscardmaker-companion.
- **Requires discord.py 2.5+** (application-emoji API; `requirements.txt` says `discord.py>=2.5`).
- Startup and /update_stats syncs run live on the jetson. `refresh:True` was checked offline on 2026-11-10 (the real
  code and icons, a fake client with Discord's emoji rules): 126 re-uploaded, none refused.

