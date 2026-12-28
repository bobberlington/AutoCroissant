# autocroissant-change-control: safe-looking-changes

Part of `autocroissant-change-control`; index and scope: `../SKILL.md`.

## Changes that look safe but aren't

- **Renaming a `CardInfo`/`CardStats` field (commands/card_models.py).** The card data's records are CardInfo's
  attribute names (`card_db.record`), read by the bot, the build and TTSCardMaker's site build (`CARD_FIELDS`): a rename
  needs a data migration and the site's field lists in lockstep (precedent: the "Big massive refactor", 366c8d9,
  2025-10-20, rebuilt the pickles in the same commit).
- **A sweep "cleaning up" `x[len(x)-1]` to `x[-1]`** (harmless since nothing is compiled, 2026-11-11, but churn:
  non-negotiable #1), or `.removeprefix()`-style "modernizations" without checking what the original expression did —
  that exact move created the local-path bug that lived from 2025-12-02 to 2026-10-19.
- **Deleting or merging a slash handler block in main.py, or changing its `name=`.** Each
  `@tree.command` registers its function at def time and `slash_registry` keys on `cmd.name`, so the
  Python def name is decorative: the two duplicate names (C5) were renamed on 2026-10-20 to
  `slash_set_repo` and `slash_delete_all_music` with no registration change (`tests/test_robustness.py`
  checks names are unique and map to the right commands). Deleting a block, or editing `name=`,
  does change what is registered and breaks stored reminders. Detail: **autocroissant-architecture-contract**.
- **Removing or moving the `func = to_thread(func)` rebind lines** because they look
  redundant next to the decorator. The rebind is what makes a blocking worker
  awaitable; break it and the command fails (or blocks the event loop) only when
  first *invoked*, not at startup — so it survives a smoke test and dies in
  production. Keep rebind-then-decorator, one block per command.
- **Adding a new `.txt`/`.csv`/`.log` file and assuming git tracks it.** The
  gitignore globs (lines 48-51 as of 2026-11-12) silently exclude it (see the trap note in `data-gate-and-never-commit.md`).
- **Adding torch/diffusers or other AI deps to `requirements.txt`.** That breaks
  non-negotiable #4 (AI lives only on `archive/ai-generation`).
- **Pushing a hand build to `data`** outside the Card sync fallback (DATA_BUILD_ACTION.md §13): Card sync is the one
  writer; gate G6 refuses a run whose data tip moved under it.
- **Letting a test or script write the live reminder store.** `tests/conftest.py`'s `live_files_untouched` fixture
  hashes reminder.json around the run and fails it on any change; tests run in a temp cwd.
- **Editing card text or stats in this repo.** Ability text and stats live in
  TTSCardMaker PSDs (class (d)) and the website's `site/Card Edits.json`; the card data is the build's output.
- **Renaming a Types/ icon PNG in TTSCardMaker "to fix a name".** Image-layer type names,
  font tokens, emoji names and website icons all key off the file stem; the font manifest
  keeps the old entry, so old tokens keep parsing while the card shows letters. Add an alias
  instead (ttscardmaker-companion §1.7).
- **Turning a pixel miss back into a refusal** in the bake (`psd_edit.baseline`, `gate_idempotence`) or the push guards'
  PNG export (`png_export`, G6; landed 2026-10-23, off until the TTSCardMaker repo variable CARD_GUARDS is set). Since 2026-10-23 (owner: "let's not refuse bakes for failing
  the pixel check anymore. rather, we should improve psd-tools and fix these as we come across them") a box past the
  parity bar is baked or written and its miss told (report, commit note or comment); only `psd_edit.PARITY_FLOOR` (more
  than 25% of the box's pixels past 24; a card the guards draw whole, new or beside its PNG, per text and stat box, not
  over the card), a missed box whose render shows no change (a blank render) or a read-back that is not the edit
  refuses. A miss is fixed in the psd-tools fork, not by refusing the card; a new pixel refusal needs the owner.
  Since 2026-11-13 (owner) the bar for the bot's drawings is: looks the same by eye. No sweep only for parity; a review
  never rejects a change for a sub-visible Photoshop difference.
- **"Simplifying" /update's diverged-checkout handling** (commands/update_bot.py `git_pull`: the merge-base check, the
  merge pull taking theirs on a conflict, the `--rebase` fallback). The owner kept it on purpose on 2026-10-26 (don't
  re-ask); OJWikibot's commands/update_bot.py keeps the same handling.
- **`git stash` in any repo or worktree.** The stash is shared by every worktree of a repo (2026-11-13: two fixers
  popped each other's). Commit to your own branch or save a patch file.
- **Changing `ICON_MANIFEST_PATH` (global_config.py) / `ICON_FONT_PREFIX` (psd_parser.py) or `emoji_name` rules
  in type_emojis.py** without the matching TTSCardMaker change. These are cross-repo contracts
  (values: autocroissant-config-and-flags).
