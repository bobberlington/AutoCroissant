# autocroissant-debugging-playbook: startup-update-jetson

Part of `autocroissant-debugging-playbook`; index and scope: `../SKILL.md`.

## 5. "Bot won't start"

Healthy startup output, line by line, is owned by **autocroissant-run-and-operate**. Triage of
unhealthy starts:

| Symptom | First check | Likely cause | Discriminating experiment | Fix / pointer |
|---|---|---|---|---|
| `ModuleNotFoundError: No module named 'config'` | `ls config.py` | config.py missing (it is secret and never committed) | - | Recreate it; field names (values are secret): **autocroissant-config-and-flags** |
| `Fatal error: ...` then exit 1 | The wrapped exception text (main.py:985-992 catches everything around `client.run`) | `Improper token has been passed.` = TOKEN wrong/rotated | - | Fix TOKEN in config.py |
| The process dies with no Python traceback (SIGSEGV/SIGBUS; systemd shows a signal) | `journalctl -u autocroissant` on the jetson: a traceback, or `status=11/SEGV` / `7/BUS`? | Nothing of the bot is compiled since 2026-11-11 (until 2026-10-23 compiled modules ran with `boundscheck=False`: the 2026-10-20 psd_analyzer SIGSEGV/SIGBUS was that class), so a signal points at a C extension (numpy, pandas; on the Mac or in an Action also the fork's modules) or at a script that replaces `datetime` before pandas is imported (the 2026-10-22 crash reports: pandas' NaT GC traverse recursion, all from rehearsal scripts, never the bot) | Traceback = a Python bug, read it; signal = check which process and what it imported first | A leftover `.so` (`find . -name "*.so" -not -path "./.git/*"`) goes (the jetson's deploy removes every untracked one); in scripts import pandas before patching datetime. History: **autocroissant-failure-archaeology** Entry 6 |
| `PrivilegedIntentsRequired` | Discord developer portal | `intents.message_content = True` (main.py:93) requires the Message Content intent enabled for the app | - | Enable the intent in the portal |
| Your code edits "don't take effect", or behavior is bizarrely old | `ls commands/*.so` | Leftover compiled Cython artifacts (nothing is compiled since 2026-11-11) shadow the edited .py at import time | Remove artifacts and rerun: behavior changes -> it was shadowing | Delete the untracked `.so` files, the generated `.c` beside their `.py` and `build/` (the jetson's deploy.sh does). Detail: **autocroissant-build-and-env** §5 |
| Startup line "card_data: a sync was cut off (...)" or "Card data sync failed (...)" | `ls card_data/`; `cat card_data/sync.json` | A sync cut off mid-write, or GitHub unreachable at start | The next sync reloads a cut-off copy whole | Nothing: `/update_stats` once GitHub answers (the bot never unpickles since 2026-10-25) |
| `ImportError`/`ModuleNotFoundError` for psd_tools, discord, git, ... | `which python3`; is the right env active? | Wrong interpreter or missing requirements | - | **autocroissant-build-and-env** (requirements.txt; the AI requirements2.txt is only on branch `archive/ai-generation`) |

---

## 8. "Self-update broke" (/pull, /update)

The canonical anatomy of the flow, normal operation, and the full failure-message table (what
each message means) live in **autocroissant-run-and-operate** §5. `force_reset` danger and
commit discipline: **autocroissant-change-control**. This section is the triage layer only
(first check / discriminating experiment per symptom); message strings verbatim from
commands/update_bot.py:

| Symptom | First check | Likely cause | Discriminating experiment | Fix / pointer |
|---|---|---|---|---|
| "Git pull failed: ..." then "Update failed: ..." and "Bot was NOT restarted due to errors." | The git error text | The pull failed (auth, a timeout, a conflict it could not resolve) | The bot keeps running on the code it has (since 2026-12-25) | Fix the git issue on the box, then `/update` again |
| "Merge conflict detected. Resolving automatically..." | Following messages list per-file decisions | Divergent histories (someone committed on the bot's machine) | Expected: "Accepting remote version of <file>" for every file, committed as "AUTO-RESOLVE: Merge conflict resolved (accepted remote)" | Local commits' changes in conflicting files are gone; look at `git log` on the box |
| "Git pull failed: ... divergent branches" then "Attempting to reconcile divergent branches..." | Next message | Fallback `git pull --rebase` (update_bot.py:176-190) | "Rebase successful!" = recovered; "Manual intervention may be required." = it is | SSH to the machine and resolve by hand |
| Update said "Restarting bot!" but the bot never came back | `systemctl status autocroissant` on the jetson | `restart_bot` re-execs main.py with the same interpreter (`execl(executable, executable, *argv)`, update_bot.py:26-27; the startup.sh branch was removed 2026-10-25, 2a79ed6e). If the pull brought NEW dependencies (a `requirements-bot.txt` change), the boot dies on ImportError | The service journal shows the traceback | Deploy with the jetson-deploy skill (it installs `requirements-bot.txt`: `~/venvs/autocroissant/bin/python -m pip install --only-binary :all: -r requirements-bot.txt`; **autocroissant-build-and-env**), then `sudo systemctl restart autocroissant` |
| "Warning: All local changes have been discarded!" | Did someone pass `force_reset:True`? | `git_reset_hard` ran - local code changes are GONE, replaced by origin/main (the card data is untouched: `card_data/` is gitignored) | `git reflog` on the box | Damage control via **autocroissant-change-control** |
| "/pull did a hard reset?!" | It did not | `git_pull` contains no reset - fetch + merge/rebase only (the description said "hard reset" until 2026-10-20, C1) | Read update_bot.py `git_pull` | Only `/update force_reset:True` resets |
| deploy.sh says nothing for minutes | It waits on `~/opt/ojw-sync/state/deploy.lock` (OJWikibot's game sync deploys too, 2026-11-12) | Another deploy holds the lock | — | Let it wait (`flock -w 900`: after 15 minutes it fails by itself); never kill it or remove the lock |

---

## 12. The jetson (the machine) and the test suite

| Symptom | First check | Likely cause | Fix / pointer |
|---|---|---|---|
| The jetson does not answer (ssh hangs, the bot is down, the LAN's DNS fails) | ping it; nothing else | A hung board (2026-11-10: a `sudo reboot` hung it and its AdGuard took the LAN's DNS down for an hour) | Ask the owner first. Then `ssh jetson sudo sync` if it answers and `~/.local/bin/jetson-powercycle cycle` on the Mac (Shelly plug). Never `sudo reboot` or `poweroff` there |
| Python or bash processes left after a suite run | `ps -o pid,ppid,etime -p <pid>` on your own runs only (never print other processes' command lines: they hold tokens) | Pool workers whose run was killed (fixed 2026-11-12: `card_bake.exit_with_parent` in every card pool's initializer); a test's background loop (tests/test_card_guards.py: 2026-11-16, three loops 2 h 15 min old; 2026-11-20, one about 26 hours) | Kill those exact PIDs; a test stops its background jobs in try/finally (autocroissant-validation-and-qa) |
| Two guards tests fail under heavy load, pass alone | Re-run them alone | `test_card_guards::test_the_checks_reports_come_once_that_job_ends` (reads checks.result as soon as the file exists, before anything is written) and `::test_the_bot_clone_and_records_run_here` (the Bot step waits 15 s for the clone) flaked on 2026-11-22 (the first in 2 of the fork land's 3 full suites, the second in the `taskpolicy -b` suite); the 2026-11-21 timing pair waits on events since AC 5700e58e | Not a regression; the fix (wait for a non-empty file) is in the plan |
| A suite takes hours, git-heavy tests time out, while the owner games | Was it run under `taskpolicy -b`? | `-b` keeps the run on the E-cores the other sessions keep busy: each local git write waits seconds (2026-11-22: a full suite 2:05 h with 3 timing reds; 29 tests 711 s, 22 s under utility) | Run heavy work under `taskpolicy -c utility nice -n 15` instead |

---

## Verify the diff, not the commit message

This history contains joke and non-descriptive messages. Verified examples: 4e03190 "am forehead"
(2026-01-15) looks like noise but actually renamed the returned counter from `num_updated` to
`num_new`, changing the save-gate semantics of update_stats - a load-bearing change; "PICKLE." /
"PICKLE" (8753489, 284d13c, cca0aaf...) are data snapshots whose content you can only judge from
`git show --stat` byte deltas; and `/pull`'s own description string misdescribes its code (section 8).
When history matters, always run `git show <hash>` and read the diff. Curated incident narratives:
**autocroissant-failure-archaeology**.

---
