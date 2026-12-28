# autocroissant-change-control: standing-rules

Part of `autocroissant-change-control`; index and scope: `../SKILL.md`. Moved from docs/NEXT_SESSION_PLAN.md on 2026-12-28, word for
word: the owner's working rules, one bullet a subject. Read the bullet for what you are about to do.

## Standing rules

- **Unattended**: ask nothing unless the owner says "ask me questions". When unsure: two independent judges, both
  certain and agreeing = do it; else the most conservative choice that publishes nothing, listed in the session report.
  Asked for questions: only the uncertain ones, pictures in the page. Agents on Opus or lower; one Agent per build.
  Owner picks are never dropped: a review may only flag them. A land agent needs the owner's words quoted, or land
  inline.
- **API credits (owner 12-10)**: a Fable push review on credits before every code push in both repos
  (change-control non-negotiable 9). Judges, skeptics' verdicts and the wrap-up completeness check run as Fable on
  credits (judge and skeptic roles in `.claude/credits-roles/`; research-methodology "Seats on API credits"). Spend freely; nothing is asked first.
- **Commits**: to main in both repos; `work/*` only in flight, deleted after (SHAs recorded, unlanded tips bundled).
  Very short messages, author MichaelJSr, no Claude attribution (`git log --format=%B <range> | grep -ic co-authored`
  prints 0 before any push; plumbing bypasses the hook). Never `git stash`, never force-push a main. Persistent paths
  only (`~/Documents/Tools/wt/`, `~/std-work-1107/`, both on `/Volumes/Work`). Never run a script with a Desktop checkout as its working folder;
  outputs to absolute paths under the session's scratch (11-22: a script wrote into the Desktop AC tree).
- **Load** (owner 11-22: "Always keep it low"): heavy work (tests, bakes, renders, builds, Chrome) under `nice -n 15`;
  while `pgrep -x RotMGExalt.real` finds the game, `taskpolicy -c utility nice -n 15`, never `taskpolicy -b` (it pins
  work to the E-cores the other sessions keep busy: a full suite took 2:05 h with false timeout reds; 29 tests 711 s
  vs 22 s under utility). pytest `-n 3`, pools at most 2, at most 8 git processes, at most 2 workflows, one full AC
  suite on the machine at a time (`~/Documents/Tools/wt/scratch/suite-wait.sh` first). Never a partial clone of the
  local card repo; no gc or repack of big clones while agents run; the git watchdog
  (`~/Documents/Tools/wt/scratch/git-watchdog.sh`) under Monitor in long unattended work. Disk: at least 100 GB
  available counting purgeable and 50 GB truly free (`scratch/s1110/tools/diskfree.sh`); delete bulky outputs.
- **Processes and secrets**: kill exact PIDs only (never `pkill -f`/`killall` by a shell path or a broad name); stop
  what you start. Never print config.py values, tokens, keys, webhook URLs, or other processes' command lines or
  environments; a token goes only to its own service; repo hooks: name, active flag and host only.
- **Tests**: from your AC worktree, `nice -n 15 env AUTOCROISSANT_LOCAL_DIR=~/Desktop/TTSCardMaker AC_SITE_SRC=<tc tree>
  ESBUILD=~/Documents/Tools/wt/scratch/esbuild/node_modules/.bin/esbuild ~/.venvs/ac-py314-fork/bin/python -m pytest
  -n 3 -q -p no:cacheprovider tests`, never with GIT_NO_LAZY_FETCH exported. `AC_SITE_SRC`: a sparse TC tree at or
  after TC main (`.github site TTS/Global.lua TTS/checks Global.xml decks.json`; without `TTS/checks` the run stops,
  conftest `SITE_NEEDS`). 1170 passed on 12-25 (TC 792aaf85). Since the
  12-09 re-clone, a failing test names only its first missing blob, so list a test's blobs up front (`git cat-file --batch-check`) and
  fetch them in one batch; hold a multi-GB fetch while the owner games. If the corpus pin's PSDs are gone, re-pin it to a
  rev the clone has (`make_goldens.py --corpus <rev>`, parser unchanged since a green run) instead of fetching. Flaky under heavy
  load, re-run alone before calling a red real:
  `test_card_guards::test_the_checks_reports_come_once_that_job_ends` (reads checks.result as soon as the file exists)
  and `::test_the_bot_clone_and_records_run_here` (waits 15 s for a clone); the two timing tests of 11-21 hold since AC
  5700e58e. Targeted files unless a full run is needed; at most a few new tests per change. TTS: a Lua change with
  `~/.venvs/tts-checks/bin/python TTS/checks/lua_mock.py "TTS/Impossibility Simulator.json" TTS/Global.lua`; the
  whole suite `TTS_HISTORY=~/Documents/Tools/wt/scratch/tts/history.git ~/.venvs/tts-checks/bin/python
  TTS/checks/run_all.py` (13 checks).
- **Research**: a new idea must be something a person would notice: a wrong card, picture, preview or bot answer
  fixed (name them), a real failure fixed (name the runs), or at least 5 s or 10% off a wait (owner 11-16). Measure
  first. Finders return an empty list when nothing clears the bar (never a NO BUILD / NO CHANGE record; filter them in
  code). A finder returns within about 60 minutes, measures on a sample of cards, runs or pages, and never runs a full
  AC suite (the tests lens reads the ships' suite logs or times single files); what it could not finish goes in its
  notes. A skeptic per build; a ship every 4 rounds.
- **Workflows: ship from git.** Key items by the branch name the script gave the builder, never an agent's free-text
  field; decide what ships with `git cherry origin/main work/<lane>` in both repos inside the ship step and log a skip
  loudly; never trust a script's own accepted list; before the wrap-up diff every integration branch against main by
  patch-id (11-22: research5 skipped ships s2 and s3 as "nothing to ship" with 15+ verified commits on each lane).
  Never resume a multi-lane workflow with edited caps; never SendMessage a workflow agent; pass long lists through a
  file and compare counts.
- **TC work clone**: each session makes its own blobless GitHub clone, full history, no checkout
  (`git clone -q --filter=blob:none --no-checkout git@github.com:MichaelJSr/TTSCardMaker.git
  ~/Documents/Tools/wt/tc-<mmdd>`); TC worktrees from it are sparse (`worktree add --no-checkout <wt> -b work/<name>
  origin/main`, `sparse-checkout set --no-cone <paths>`, `checkout`; a full checkout is 16+ GB). Missing blobs come from
  GitHub in batches. The Desktop TC clone is read-only for agents (tests' `AUTOCROISSANT_LOCAL_DIR`, the guards'
  `--clone`, reading blobs): every git call with `GIT_NO_LAZY_FETCH=1`, never a fetch, commit, checkout or worktree
  there (except the tests' blob fetch, conftest `FETCH`); a blob it lacks is read from the work clone. Only a land step moves it: `fetch origin main` and `merge
  --ff-only` with lazy fetch off, when clean, the new blobs copied in from the work clone (`git hash-object -w`).
  `git write-tree` needs `--missing-ok`; refresh `origin/data` with `git fetch origin +data:refs/remotes/origin/data`;
  a fetch on top of local commits makes promisor duplicates (dedup at a quiet time, memory `ttscardmaker-clone`).
  Delete the session's work clone at the wrap-up.
- **Shipping**: locks `mkdir ~/Documents/Tools/wt/scratch/s1107/ac-push.lock` / `tc-push.lock` (`|| exit 1`; trap the
  rmdir once held; never wait more than 90 minutes: report). TC first when the AC tests read the changed site or
  workflows; a TC push holds its lock until every run it started has finished (`scratch/s1108/watch_runs.sh`, exit 1
  on a failed run: fix forward or revert under the lock). AC: fast-forward onto a fresh origin/main with the full suite
  green at the final head, then the `jetson-deploy` skill when a file the bot loads changed (a static walk from
  main.py); deploys always restart; the deploy lock is shared with OJWikibot (let it wait, never kill or force it).
  After an AC push that changes what Card sync writes, dispatch one Card sync (11-22: the TTS rulebook headings waited
  31 min for the schedule). Then fast-forward the Desktop checkouts if clean, and append one LANDED line to the BRIEF.
- **Fork releases**: fork main fast-forward, tag `cards-<yyyymmdd>[b]` on the fork's origin (never upstream, no PRs),
  AC `requirements-cards.txt` re-pinned (no jetson deploy: the jetson has no fork); right after that AC push one Card
  checks dispatch on TC main that must end green (re-pin step 5: it builds the runners' venv once); then the shared
  venv `~/.venvs/ac-py314-fork` re-pinned. A release that changes what Card sync writes gets a release-level Photoshop
  2023 open test of the PSDs it reaches before any push (11-22: 133 copies on 75 cards). After a re-pin, AC code from
  before it can fail on removed psd_tools parameters (TypeErrors in card_standards / psd_edit): builders and merge
  agents rebase onto AC origin/main first; such a TypeError in a verify means a stale base, not a defect. Fork CI: 2
  jobs, Linux + macOS on Python 3.14 (owner 11-23; was 19 jobs); no per-round changelog entries (owner fork-r6-1).
- **No test branches on TTSCardMaker's GitHub** (every push posts in #github-updates): Actions by dry dispatches on
  main or locally; a prepare step may prove a change on a `scratch/<lane>-<n>` branch of the fork's origin, deleted
  after. `gh run list -c` needs the FULL sha. Multi-step shell as a `set -euo pipefail` bash script (zsh arrays start
  at 1 and zsh doesn't split words).
- **Card pushes**: the guards dry first (`python -m commands.card_guards check --clone ~/Desktop/TTSCardMaker --repo
  MichaelJSr/TTSCardMaker --before origin/main --after <head> --mode dry --out <dir>`; discord.json must be `{}`).
  Every scripted TC commit that changes card PSDs or PNGs without a real card change carries `Card-sweep: <kind>`.
  Printed wording waits for the owner; an owner-approved wording fix goes in its own commit without the trailer.
  Research card fixes (owner 11-19): only when two independent judges agree the fix is invisible (looks the same by
  eye) and safe; one rewrite per card per pass, a Photoshop open test of every rewritten PSD
  (`scratch/s1110/ps/open_all.sh`), one commit per card, and the card's blob on origin/main re-checked right before the
  push (never overwrite a maker's newer work). Font rollouts: `ttscardmaker-companion` §1.10-1.11.
- **Photoshop 2023**: only on copies under `~/std-work-1107/`, under `mkdir ~/Documents/Tools/wt/scratch/s1107/ps.lock`,
  `open -g`, the alert watcher the whole time, dialogs off, every document closed unsaved; quit the Photoshop you
  started. It may run while the owner games. The JSX and its log live under `~/std-work-1107/`. Never answer a
  permission prompt: stop what raised it and report. Its fonts in `~/Library/Fonts`: keep stoogedings.ttf identical to
  main's. PNG exports: JSX `saveAs(PNGSaveOptions)` writes the document's raw values untagged; a card whose PSD has the
  'Display' profile has a repo PNG converted to sRGB, so convert before comparing
  (`scratch/s1122/tasks/jsx-png/card_png.jsxinc` `cardPng(d, path, convert)`, or `py/psconv.py` there); converted
  exports are pixel truth (11-22: nothing changed on 11-16).
- **The bar for the bot's drawings** (guards re-exports, bakes, previews, fork renders): looks the same by eye at
  normal size (owner 11-13); level-by-level drift is fine; no card sweeps only for parity.
- **P-2** (one main lane per guarded push) amended twice: the kept push lane (11-19) and the early save (11-21), each
  one more save commit and #github-updates post.
- **No guides or checklists** for the owner; problem cards are the website's hand and bars flags (owner 11-07).
- **TTS**: the save's script is `TTS/Global.lua`; never edit the save by hand except as a deliberate edit (then move
  drift.py's BASELINE); no Lua patterns (MoonSharp). "Rebuild the save now" (per request only): cancel Card sync's
  waiting run, then `gh workflow run card-sync.yml --ref main -f bake=pending`, after any rulebook site deploy ends.
- **Headless browser**: only `~/std-work-1107/chrome/chrome-headless-shell`, cwd `~/std-work-1107`, its own
  `--user-data-dir ~/std-work-1107/chrome-<you>`, `--use-mock-keychain --password-store=basic
  --disable-background-networking --disable-component-update --no-pings`, pages over http://localhost only; kill it
  and its children by PID in a finally block.
- **Jetson**: restart only with `ssh jetson sudo sync`, then `~/.local/bin/jetson-powercycle cycle` (never `sudo
  reboot`). OJWikibot is the owner's OJWikibot session's ground; `deploy.sh` stays ours.
- **CardBrowser**: never a visible window on this Mac (`--self-test` or the hidden test mode), built apps only from
  `~/std-work-1107/cardapp-bin/`; no secrets, personal paths, Discord text or card files in the public repo; read-only;
  `tests/test_site_app_hook.py` stays green; its docs as short as possible (owner 11-22).
- **Discord archive and timelines**: never copy message text into a repo; `firstrepo.git` is kept (never deleted).
- **Dead code** is deleted (owner 10-23, 11-12), except the owner's KEEP picks (`owner-decisions-2026-11-12`).

