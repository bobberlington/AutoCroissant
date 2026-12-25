# autocroissant-config-and-flags: config-py

Part of `autocroissant-config-and-flags`; index and scope: `../SKILL.md`.

## config.py — the secret per-machine file

Ground rules:

- SECRET. It holds tokens. Never print, `cat`, quote, or commit its VALUES. Field names are
  public (listed below). File mode is `-rwx------` (0700) — keep it that way (verified
  2026-07-11 and 2026-10-19: `ls -l config.py`).
- Gitignored (`.gitignore`, "Discord Bot Specific" section: `config.py`). Confirm with
  `git check-ignore -v config.py`.
- PER-MACHINE. Production is the jetson (systemd `autocroissant.service`); the owner develops on
  a Mac. Each has its own `config.py` with different values. A field you add on one machine does
  not exist on the other until someone hand-edits that machine's file. Every consumer therefore
  uses a `getattr` default — except TOKEN.
- The file must EXIST for the bot (and for any script importing `commands.*` through utils) to even import:
  the bot imports it at startup (utils and music_player do `import config`); github_api and card_sync take it
  optionally (try/except), and everything else reaches it through utils (autocroissant-architecture-contract
  invariant 6). Minimum viable `config.py` = a single `TOKEN = ...` line; every other field falls back to its default.
- Side effect worth knowing: main.py prints one token-PRESENCE line at import
  ("Git token found, API limited to 5000 requests/hour." or the 60/hour variant,
  `print_token_status` in commands/github_api.py). Presence only — values are never printed.

### The 8 fields main reads (as of 2026-10-23)

| Field | Required? | Default (getattr) | Read at | Status | Effect |
|---|---|---|---|---|---|
| `TOKEN` | YES — bot won't boot without it | none — the ONLY hard import: `from config import TOKEN` (main.py:13); used by `client.run(TOKEN)` (main.py:987) | main.py | prod | Discord bot token. It decides the bot IDENTITY, and since 2026-10-19 that matters beyond login: application emojis belong to the identity (autocroissant-run-and-operate §11). On the dev Mac (2026-10-19) the active line is the "Waxwell" identity and the AutoCroissant token line is commented out |
| `ADMINS` | no | `[]` (commands/utils.py:19) | utils.py | prod | list of Discord user IDs (ints) allowed past `lacks_admin` — see gate table below |
| `GIT_TOKEN` | no (strongly recommended) | `""` (commands/github_api.py — the one read since 2026-10-20; query_card, card_data (the traverser's code since 2026-10-22) and type_emojis import it from there; git_commit.token() reads it, else the Actions' GITHUB_TOKEN, for card_bake and card_guards) | github_api | prod | GitHub API auth: raises the rate limit 60 → 5000 req/hr. Used for the Authorization headers (the PyGithub client for commit timestamps until 2026-10-25) and the emoji sync's tree listing (1 call per startup or /sync_emojis). Since 2026-10-20 it also WRITES: `/update_tts_save` commits the TTS save to the card repo with it, so it needs write access there (when the token can't write — 401/403/404 on the blob upload, or no token — it commits through the history clone and pushes over SSH with the service's agent instead) |
| `ACTIONS_TOKEN` (2026-10-22) | no | `""` (commands/card_sync.py) | card_sync | prod | A fine-grained token for TTSCardMaker only, Actions read and write. `/update_stats force_update` or `cards:` dispatches card-sync.yml with it and follows the run. (Until 2026-10-25 `/push` also dispatched the website build with it after a push of the pickles (card_sync.dispatch_site). In the jetson's config.py since 2026-10-22 ~12:25 |
| `browser_cookies` (2026-10-20) | no | `False` (music_player.py:37) | music_player | prod | True = yt-dlp uses Safari cookies — see the browser_cookies section below |
| `KEEPVIDEO` | no | `True` (commands/music_player.py:54) | music_player | prod | yt-dlp `keepvideo`: keep the downloaded media file after any post-processing |
| `POSTPROCESS` | no | `False` (music_player.py:61) | music_player | prod | if True, appends a yt-dlp `FFmpegExtractAudio` postprocessor: mp3 at 320k (music_player.py:61-67) |

### AI fields (branch `archive/ai-generation` only)

Main never reads these; a config.py that still has them is harmless. On the branch they are read in
commands/diffusion.py:26-31:

| Field | Default | Effect |
|---|---|---|
| `HF_TOKEN` | `""` | HuggingFace token, used ONLY by `_init_flux_pipeline` to download the gated `black-forest-labs/FLUX.1-dev`. Irrelevant unless `model` contains "flux" |
| `model` | `""` | `""` DISABLES pipeline init (`if not MODEL: return`). Otherwise by substring: "flux" → Flux from HF; "xl" → SDXL from `./models/<model>`; else SD1.5. A missing file is caught by init's try/except — the bot keeps running |
| `lora` | `""` | LoRA filename in `./models/loras/`; loaded only if the file exists |
| `device_no` | `0` | CUDA GPU index (`gpu_id` of the CPU-offload calls); matters only for `vram_usage` low/medium |
| `scheduler_name` | `""` | `""` or unrecognized → the model's default scheduler. Recognized: "dpm++ sde" (+ Karras if it ends in "karras", not flux), "euler a". `POSSIBLE_SCHEDULERS` is enforced only by `/set_scheduler`, so a config.py typo silently falls back |
| `vram_usage` | `"low"` | memory strategy — mode table below |

Prod-vs-experimental doctrine (user-stated 2026-07-11): the AI/diffusion capability is an
EXPERIMENT. Since 2026-10-20 it lives only on branch `archive/ai-generation`; main has no AI code
and boots without any AI field or torch. Details: **autocroissant-ai-boundary** (branch `archive/ai-generation`).

### browser_cookies — the music downloader's Safari cookies

`commands/music_player.py:37` reads
`cookies_from_browser: bool = bool(getattr(config, "browser_cookies", False))`;
when true, yt-dlp gets `"cookiesfrombrowser": ("safari", None, None, None)` (music_player.py:55). Set
`browser_cookies = True` only on a machine with Safari (the Mac; the jetson has False). This replaced the
vram_usage-only hack on 2026-10-20 (docs/BUGS_AND_IMPROVEMENTS.md S1); the `vram_usage` fallback went 2026-10-26.

### ADMINS — which commands it gates

`lacks_admin(interaction)` (commands/utils.py; named `perms_check` until 2026-10-20) returns **True when the
user is NOT an admin** (`interaction.user.id not in ADMINS`). Every call site reads
`if lacks_admin(...): send "You do not have permission"; return`. The invariant is owned by
**autocroissant-architecture-contract**.

Commands gated by `lacks_admin` in main.py (15 call sites: verified 2026-10-25 after /push went, then /forum_votes
added 2026-11-09 and /set_repo deleted 2026-11-12; line numbers drift — re-derive with `grep -n "lacks_admin" main.py`):

| Slash command | main.py line |
|---|---|
| `/stop_bot` | 216 |
| `/pull` | 232 |
| `/update` | 258 |
| `/set_reminder` | 288 |
| `/update_stats`, only with `force_update` or `cards` given (2026-10-22: a Card sync run costs API budget; a reminder's run is checked as its creator) | 434 |
| `/delete_song` (added 2026-10-22) | 604 |
| `/delete_all_music` (added 2026-10-22) | 613 |
| `/purge` (added 2026-10-22) | 633 |
| `/list_guilds` | 643 |
| `/leave_guild` | 658 |
| `/sync_global` | 667 |
| `/sync_emojis` (added 2026-10-19) | 682 |
| `/list_guild_channels` | 698 |
| `/get_channel_messages` | 718 |
| `/forum_votes` (added 2026-11-09; its view mode too) | `grep -n "slash_forum_votes" -A3 main.py` |

The 2026-10-22 gates are whole, view modes included. `/update_metadata`, `/mass_replace`,
`/alias`, `/bake_cards` and `/update_tts_save` (all admin only) were retired 2026-10-25 (branch `archive/discord-edits`).
`/purge` cannot be scheduled by a reminder: its `user` option has no default. Tests: `tests/test_admin_gates.py`.

`/list_guild_members` was removed 2026-10-20 (C6: it needed the privileged members intent, which the bot
does not enable).

Two more ADMINS uses outside main.py since 2026-10-19 (commands/analytics.py):
- `/remove_reminder` and the `/reminders` panel's Reschedule, Turn off/on and Delete: admins, or the reminder's
  creator (`can_edit`; no creator: admins only). The panel's New is admin only, like `/set_reminder`.
- A firing reminder runs as its creator, so every gate above is re-checked against the creator at fire time.
  A reminder with no creator (saved before 2026-10-19) runs as an unknown non-admin user since 2026-10-26.
  Mechanism: autocroissant-architecture-contract invariant 9.

Quirk, stated plainly: `/restart_bot` (main.py:167-175) is NOT gated — anyone in the guild can
restart the bot, while `/stop_bot` is admin-only. Observed code fact as of 2026-10-20; whether
that is intentional is unknown (candidate cleanup — route through autocroissant-change-control).

### vram_usage — the five modes

> **AI left main on 2026-10-20:** this section applies to branch `archive/ai-generation` (main has no AI code).


Accepted values are never validated anywhere; they are plain string comparisons in
`_apply_memory_optimizations` (diffusion.py:377-392) and `init_pipeline` (diffusion.py:212-214).
A typo (e.g. "lo") silently lands in a fallthrough: float16, VAE slicing+tiling, no offload, no
device placement. One line per mode — **the canonical full mode table (dtype, offload, VAE opts,
quantization, per-mode caveats) lives in autocroissant-ai-boundary** (branch `archive/ai-generation`):

| Value | One-line behavior |
|---|---|
| `low` (default) | float16; VAE slicing+tiling; sequential CPU offload (`gpu_id=device_no`) — least VRAM, slowest |
| `medium` | float16; VAE slicing+tiling; model CPU offload (`gpu_id=device_no`) |
| `high` | float16; `_apply_memory_optimizations` applies NOTHING (no VAE opts, no offload). No code path explicitly moves the pipe to CUDA in this mode (the only pipe `.to(...)` is the mps one, line 380; line 699's `device` only seeds the `torch.Generator`) — UNVERIFIED on CUDA (detail: autocroissant-ai-boundary (branch `archive/ai-generation`)) |
| `mps` | **float32**; `pipe.to(device='mps')`, nothing else; Flux unquantized (bitsandbytes is CUDA-only). On main, `mps` only matters as the browser_cookies fallback (above) |
| `distributed` | float16; VAE slicing+tiling; no CPU offload; `device_map='balanced'` when >1 CUDA GPU — wired only into the Flux init path (diffusion.py:214, 218) |

