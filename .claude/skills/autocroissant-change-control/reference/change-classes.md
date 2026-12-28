# autocroissant-change-control: change-classes

Part of `autocroissant-change-control`; index and scope: `../SKILL.md`.

How changes get classified, gated, and shipped in this repo. AutoCroissant is a
personal Discord bot with **no CI** (a short `README.md` since 2026-10-20) and only an offline pytest suite (`tests/`) — the rules in this skill are the
real safety system, and every one of them exists because something broke.
Facts and line numbers verified 2026-07-11 (repo at commit 284d13c, 192 commits); re-verified 2026-10-20
(HEAD 9fb3093, 207 commits), after that day's optimization pass (working tree on 167f30a), and on 2026-10-23
(main 2ada357, 635 commits: counts, line numbers, the deploy rules and the history recovery).

**Jargon, defined once:**

- **The card data**: `db/` on TTSCardMaker's orphan branch `data` (`stats.json`, `old_stats.json`, `psd_details.json`,
  `manifest.json`, `changelog/`), written only by its Card sync Action (the builder is this repo's
  `commands/card_data.py`); the bot syncs a gitignored copy into `card_data/`. Its history is the data branch's commits.
- **The pickles** (history): `stats.pkl`, `old_stats.pkl`, `aliases.pkl` and `psd_details.json` were this repo's committed
  database until 2026-10-25 (DATA_BUILD_ACTION.md step 10 deleted them, with `/push` and the `CARD_SYNC` switch). Their
  **PICKLE commits** (message literally `PICKLE`, made by the bot's `/push`) stay in git history; nothing reads them since 2026-10-25 (the seed and the
  allow-list unpickler went at step 10).
- **Dev machine**: where a human edits code and runs `git push`.
- **Running host**: whichever machine currently runs the bot. Production is the Jetson
  (systemd `autocroissant.service`, Python 3.14 venv `~/venvs/autocroissant` since 2026-10-20); the owner's Mac at other times. It
  writes no card data.
- **TTSCardMaker**: the separate repo of ~904 card PSDs (`MichaelJSr/TTSCardMaker`,
  cloned at `~/Desktop/TTSCardMaker`). Card artwork/text lives THERE, not here. Since 2026-10-19 it also
  holds the stoogedings icon font, the card website, the Card sync Action and the card data's `data` branch
  (**ttscardmaker-companion**).

## The four change classes and their gates

| Class | Examples | Ships how | Gate before shipping |
|---|---|---|---|
| (a) Code | any `.py`, requirements files, skills | `git push` from a dev machine → on the Jetson: the `jetson-deploy` skill (pull, `requirements-bot.txt` wheels, leftover build files removed, restart (always), journal check). Nothing is compiled since 2026-11-11, so Discord `/pull` + `/restart_bot` or `/update` also bring the new code, but they install nothing: a `requirements-bot.txt` change needs the deploy. **Deploy rule:** push main and deploy the jetson in one sitting (2026-10-22/23: a pull next to stale `.so` files failed at import; the jetson's leftovers went 2026-11-11). A psd-tools fork tag change is one line in `requirements-cards.txt` (the one pin; the card Actions install that file from main): nothing on the jetson, which has no fork since 2026-11-11 | The offline suite passes before every push: `~/.venvs/ac-py314-fork/bin/python -m pytest -n auto -q tests` (1350 passed at AC 541feb9c with `AC_SITE_SRC` at TC 25077c28; at `-n 3` under nice 15 and the utility clamp 3 to 18 minutes on 2026-11-22/23 (3:08 to 18:05, most 4 to 10), by the box's load; the full command: autocroissant-validation-and-qa row 1c). Then the Fable push review (non-negotiable 9). A change to the parser or any card module also needs the 769-PSD old-vs-new parse gate (every live PSD on 2026-11-21) (validation-and-qa §4.1 method A: 0 differences, or every difference intended and written down first). A parser change that must reach the stored cards bumps `PARSER_VERSION` (psd_parser.py:27; 7 since 2026-11-09): the next Card sync re-parses every card once (769 PSDs over budgeted runs, approved through gate G4; validation-and-qa §4). A change to what `card_plates` writes (a new picture kind, cuts, crops) reaches the live plates only through one Card checks `all` dispatch once it is on AC main (a plate is made again only when its PSD is checked again), as a `psd_details` VERSION bump makes the build gather records again: whoever lands it dispatches it. **Deploy only when the push changed a file the bot loads** (the 21-module closure, autocroissant-architecture-contract; main.py, global_config.py, requirements-bot.txt); card-side modules ship through TTSCardMaker's Actions, which check them out from main. **Two repos, one change:** land first the side the other runs (AC first when TTSCardMaker's workflows call a new AC flag or CLI, e.g. card-preview.yml's `--take`, 2026-11-13; TC first when the bot or the AC tests read a new TC file); after a TC push the AC suite needs `AC_SITE_SRC` at that TC head. Never push a test or work branch to TTSCardMaker (owner 2026-11-11: every push there posts in #github-updates): Actions are tried by dry dispatches on main or locally. Checklist below if it adds a command; non-negotiables table always |
| (b) Data (the card data) | db/ on TTSCardMaker's `data` branch | Written ONLY by the Card sync Action (stage `build`, `python -m commands.card_data`; at most one data commit per run, never forced; gates G1-G6); people change it through its inputs: the PSDs, PNGs and `site/` files on TTSCardMaker main (class (d)). A data rollback is a `restore=<good data commit>` dispatch (DATA_BUILD_ACTION.md §13). Until 2026-10-25 the pickles here, written by `/update_stats` and committed by `/push` | **The data commit's review** (its per-card lines and the job summary; `diff_stats.py` between two data commits, below) |
| (c) Config | config.py values (TOKEN, ADMINS, GIT_TOKEN, browser_cookies, ...) | Edited by hand per machine. NEVER committed (gitignored, `.gitignore:13` as of 2026-11-12). Values are secret — never print or quote them | New config *fields* route through autocroissant-config-and-flags |
| (d) Card content | a card's art, ability text, stats, folder; Types/ icons, the stoogedings font and its manifest | Edit in TTSCardMaker (or on the website) and push THERE; Card sync re-parses and commits the data, the bot syncs it (and re-syncs emojis via `/sync_emojis`) | TTSCardMaker's own process; then the data gate applies to the re-parse. Renaming or deleting a Types/ PNG is a cross-repo change — ttscardmaker-companion §1.7. **Our scripted card commits** (sweeps, fixes): one rewrite per card per pass; the guards' dry run with `--repo` (nothing to tell); a Photoshop 2023 open test of every rewritten PSD on a copy; each card's blob on origin/main re-checked right before the push (never overwrite a card maker's newer Photoshop work); the trailer `Card-sweep: <kind>` when nothing in the card really changes, else Card sync posts it as New art. A wording fix is a real change: its own commit, no trailer. Invisible fixes (fonts, leading, stray styles) ship when two independent judges both answer YES (certain) (Fable on credits, `.claude/credits-roles/judge.md`); wording waits for the owner (2026-11-19) |

If your change mixes classes, split it. The card data is never committed by hand: a hand build is published only as the
Card sync fallback (DATA_BUILD_ACTION.md §13, "By hand on the Mac").

## The self-update machinery (what /pull and /update actually do)

All in `commands/update_bot.py` (registered in `main.py`). **The canonical
step-by-step anatomy — every message each command prints, the failure table, the
rebase fallback, and the restart mechanics — lives in autocroissant-run-and-operate
§5.** What change control needs you to know:

- **/pull** → `git_pull()`: fetch + merge, never a reset. On merge **CONFLICT** every file takes the remote side
  (`checkout --theirs`), committed as `AUTO-RESOLVE: Merge conflict resolved (accepted remote)`. The bot's clone commits
  nothing else (the reminder backup pushes from a separate clone), so a /pull is normally a fast-forward.
- **/update** → `update_bot()`: `/pull` + restart (the loops run on, so a failed pull leaves the bot answering, 2026-12-25). With `force_reset:True` it instead
  runs `git reset --hard origin/main` (`git_reset_hard`) and restarts: it discards local code changes only (the card
  data is gitignored in `card_data/` and on GitHub).
- **/push** was removed on 2026-10-25 (step 10). Until then it committed the pickles as `PICKLE`, rebased onto new code
  and pushed, and /pull kept the pickles "ours" on a conflict and rescued cards a file-by-file merge dropped
  (`_rescue_merged_cards`): autocroissant-failure-archaeology.
