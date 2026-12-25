# autocroissant-config-and-flags: runtime-traps-adding

Part of `autocroissant-config-and-flags`; index and scope: `../SKILL.md`.

## Runtime-settable vs restart-required

`config.py` is the ONLY persistence, and only for the fields it has (tokens/ADMINS/music flags). `match_ratio` and
`repository` are NOT config.py fields at all: they are `DEFAULT_MATCH_RATIO` and `CARD_REPO`, changed only by editing
the code. Their runtime setters `/set_ratio` and `/set_repo` (in memory only, lost on every restart) were deleted on
2026-11-12 (owner).

Restart-required only (no runtime setter exists): `TOKEN`, `ADMINS`, `GIT_TOKEN`, `ACTIONS_TOKEN`,
`browser_cookies`, `KEEPVIDEO`, `POSTPROCESS` — edit config.py on that machine, then restart.

> Branch `archive/ai-generation` only: `/set_scheduler`, `/set_model`, `/set_lora` and `/set_device`
> set the diffusion globals `SCHEDULER_NAME`, `MODEL`, `LORA`, `DEVICE_NO` (reset to the config.py
> values on restart). Each calls `_clear_pipelines()`, so the next generation re-runs `init_pipeline()`.
> Details: autocroissant-ai-boundary.

`/forum_votes` (2026-11-09) is the exception that persists: its settings are saved in `forum_votes.json` (per machine)
and survive restarts; with no options it shows them.

## Defaults-mismatch traps

1. **`update_stats` force_update — resolved 2026-10-19.** The Python default used to be `True` while
   the slash wrapper passed `False`, so a bare programmatic call force-reparsed every non-excluded
   PSD (story: autocroissant-failure-archaeology Entry 10.4). Both are now `False`
   (card_sync.update, main.py). Code that wants a forced re-parse must pass
   `force_update=True` explicitly.
2. **`use_local_repo` / `use_local_timestamp` — removed 2026-10-20.** `use_local_repo` defaulted to
   True (local mode) until 2026-10-19 and to False for one day; `use_local_timestamp` defaulted to True,
   which made local mode compare file mtimes with stored GitHub commit dates and re-archive every card
   (docs/BUGS_AND_IMPROVEMENTS.md B6). On 2026-10-20 local mode was archived: both options are gone from the
   slash command and from `update_stats()`, the traversal lives on branch `archive/local-update-stats`
   (not in main), and stored reminders naming them fail binding (the dropping shim was removed 2026-10-25).
   (`force_update` now dispatches a full Card sync re-parse: an admin's decision, not a config probe.)
3. **`vram_usage` is branch-only:** main reads it nowhere since 2026-10-26 (the browser_cookies fallback went);
   on branch `archive/ai-generation` it is the diffusion memory mode (default `"low"`).
4. **Unvalidated config.py values (branch `archive/ai-generation`):** neither `vram_usage` nor
   `scheduler_name` is checked against a whitelist at init — typos silently degrade (fallthrough
   memory behavior; default scheduler). Only the `/set_*` paths validate.

## How to add a new config field (checklist)

Story behind the rules: every field except TOKEN is getattr-defaulted precisely because there
are two machines with two different hand-maintained config.py files — a field that hard-fails
when missing takes the bot down on the OTHER machine at its next startup.

1. Choose the consuming module and add one line to its `# Configuration` block:
   `MY_FIELD = getattr(config, "my_field", <safe default>)`. Never `config.my_field` bare, never
   `from config import my_field` — only TOKEN does that, deliberately fatal.
2. Pick the default so that a machine WITHOUT the field behaves exactly as before the change.
   Test mentally against both machines: the dev Mac (Safari) and the jetson (production).
3. Add the field by hand to `config.py` on the machine(s) that need a non-default value. Keep
   mode 0700. NEVER commit it — confirm with `git check-ignore -v config.py` and never weaken
   .gitignore.
4. If it changes user-visible behavior, document it in `commands/help.py`'s dicts and the
   `@tree.command(description=...)` / `@app_commands.describe` text (templates:
   **autocroissant-docs-and-style**).
5. If it's AI-related: the AI code lives only on branch `archive/ai-generation`. There, consume it
   ONLY in `commands/diffusion.py` behind getattr, keep torch imports lazy, and verify core startup
   is untouched (rules: **autocroissant-ai-boundary**).
6. If it needs live toggling, add a `/set_*` command — and accept that the runtime change won't
   persist; config.py stays the only persistence. Say so in the command's help text.
7. Update this skill: add the field to the "fields main reads" table (making it 9), and extend
   the provenance greps. Route the code change itself through **autocroissant-change-control**.

