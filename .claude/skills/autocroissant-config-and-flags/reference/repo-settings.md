# autocroissant-config-and-flags: repo-settings

Part of `autocroissant-config-and-flags`; index and scope: `../SKILL.md`.

## TTSCardMaker repo settings (names only; never write a value)

| Setting | Kind | Meaning |
|---|---|---|
| `CARD_GUARDS` | repository variable | the push guards' mode on a push: `on`; unset, `off` or any other value = off (2026-10-23; `dry` and `report` are off since 2026-11-12, owner); a dispatch is dry or on by its `dry_run` input |
| `DISCORD_CHANGELOG_WEBHOOK` | secret | the changelog channel (the changelog posts only; never pings). Card sync's failure alerts moved to the standards channel on 2026-11-11 (owner) |
| `DISCORD_STANDARDS_WEBHOOK` | secret | the standards channel: ONE post per push (the push guards, card check and font check together, new notes only; pings the card makers' role only when a font is missing) and the failure alerts of Card guards and Card sync (one per broken push, marker `<!-- discord-failure-told -->` in the head commit's comments), 2026-11-11 |
| `WORKSHOP_ITEM_ID` | repository variable | the Steam Workshop item the Workshop workflow uploads the TTS save to (`2202286126`, 2026-11-26); unset = the automatic runs are off |
| `STEAM_REFRESH_TOKEN` | secret, environment `workshop` (main only) | the owner's Steam login for the Workshop workflow (a SteamClient refresh token, ~200 days; made by `.github/workshop/mint.mjs`); renewed by the workflow within 30 days of its expiry |
| `WORKSHOP_SECRETS_TOKEN` | secret, environment `workshop` | a fine-grained GitHub token (TTSCardMaker only, Environments read and write) that writes the renewed `STEAM_REFRESH_TOKEN` back; its write access is probed before each renewal |
| `card-guards-quiet` | environment, UNUSED since 2026-11-03 (no job names it: owner, no 30-minute wait; deletable in Settings > Environments) (planned 2026-10-24, branch work/py314; the owner creates it after both branches land) | its 30-minute wait timer is the push guards' quiet window: card-guards.yml's post job waits in it on a push's first attempt (no runner held); without the timer, Land sleeps the window out. Command: docs/Campaigns/PUSH_GUARDS.md section 20 |
| `card-sync-quiet` | environment, UNUSED since 2026-11-03 (no job names it; deletable) (2026-10-24, branch work/clock; created by the session at landing: `wait_timer=30`, no branch policy) | its 30-minute wait timer is Card sync's push timer for the main lane (bake and save; since 2026-10-25 the data lane does not wait): card-sync.yml's `Quiet window` job waits in it on a push's first attempt (no runner held); a push while one waits skips its own main lane (its data lane runs). Without the timer, Quiet sleeps the window out |
| schedules | workflow crons | Card sync `17 * * * *` (the hourly safety net; GitHub starts it every 4-10 h), Card checks `41 6 * * *` (owner D18, 2026-11-15), Card browser (site.yml) `0 12 * * *` (daily fallback build). Schedules sit on :00/:30 (owner 2026-10-24); :17 and 06:41 are the owner's two exceptions |

`DISCORD_FONT_WEBHOOK` was deleted on 2026-10-23 (owner).

`card-preview.yml` (2026-10-23, website previews) reads none of these: no secret beyond `GITHUB_TOKEN`, no variable, no
Discord. Its branch `previews` is data, not a setting: it is rewritten by the workflow and never merged.

### The psd-tools fork pin: `requirements-cards.txt` (2026-10-23; every Action on 3.14 since 2026-10-24, branch work/py314)

The fork's tag is in one place: AutoCroissant `requirements-cards.txt`, the card code's packages
(`psd-tools[composite,text] @ git+https://github.com/MichaelJSr/psd-tools@<tag>`: read the tag there, no doc copies it;
fonttools, requests; pyoxipng left it on 2026-10-25: the Actions run the oxipng CLI, 10.2.1 by sha256, from the shared setup). `requirements.txt` (the Mac)
is `-r requirements-cards.txt` and `-r requirements-bot.txt`, `requirements-dev.txt` starts with `-r requirements.txt`. The
jetson installs `requirements-bot.txt` alone since 2026-11-11: no fork there. The five card workflows on
Python 3.14 (six until card-edits.yml was deleted at the cutover, 2026-10-24), card-guards.yml (its check and checks jobs), card-sync.yml (one venv for every stage),
card-preview.yml (without the oxipng CLI: its PNG is never published), and until 2026-10-25 card-check.yml and font-check.yml
(now card-guards.yml's check job), check the file out of AutoCroissant and keep it installed in one cached venv (key
`card-venv-<requirement lines' sha256>-<OS>-<arch>-py<3.14.x>-ox<oxipng>`, the oxipng CLI in it since 2026-11-08; one
entry for all of them). A runner image's new 3.14 patch restores the last patch's entry and re-points its interpreter
links (`venv --upgrade` after deleting them: it keeps a dangling link), about 5 s instead of a rebuild (2026-11-19; until
then a wheel cache `card-wheels-...-py<3.14>` sat beside it, `cards-...-py<3.14.x>` before 2026-11-04, which two runner
images in turn kept rebuilding; until 2026-10-24 card-edits, card-guards and card-preview on 3.12 and card-sync's own
`-py<3.14.x>-py<3.12.x>`). The first run after a change to the file builds the wheels (`pip wheel -r`: the fork's C
extensions) and installs them with uv, 51-63 s on a runner (a cold miss on the Mac: 16.4 s for the wheels, 10.7 s to
install, PUSH_GUARDS.md section 20); later runs restore the venv. The install goes by name (a copy of the file without
the URL, `sed 's/ @ [^;]*//'`): pip builds a URL line from git again, offline or not. The venv freezes numpy, scipy,
Pillow and the rest at that first build; any edit of the file refreshes them (for a bad dependency release, delete the
entry: step 1's `gh cache delete`).

Re-pin:
1. Push the new fork tag (never move an existing one, never pin a branch: the cache keeps a file's first build;
   delete the entry with `gh cache delete <key> -R MichaelJSr/TTSCardMaker` if one ever moved).
2. Change the tag in `requirements-cards.txt` (one line) and commit it to AutoCroissant main. The workflows read it
   from main, and the new file is a new key (GitHub drops an entry unused for 7 days): step 5 builds it. TTSCardMaker's
   cards-python action builds the wheels with `--uploaded-prior-to <date>` (PyPI as of then): move that date only when
   the fork needs a package or build tool released after it.
3. Run the tests: `tests/test_card_data.py -k requirements` (one pin, a `cards-YYYYMMDD[letter]` tag, the layers).
4. The dev Mac's venv (the jetson has no fork since 2026-11-11: nothing to do there): `pip install --force-reinstall --no-deps "$(grep '^psd-tools' requirements-cards.txt)"`
   (a plain `pip install -r` keeps the old commit while the fork's version is unchanged: 1.25.0 up to `cards-20261023d`,
   1.26.0+cards since `cards-20261024`, also at `cards-20261024b`, `cards-20261025`, `cards-20261025b`, `cards-20261026`, `cards-20261104`, `cards-20261107`, `cards-20261110`, `cards-20261111`, `cards-20261112`, `cards-20261112b`, `cards-20261112c`, `cards-20261112d`, `cards-20261113`, `cards-20261113b`, `cards-20261114`, `cards-20261121`, `cards-20261121b`, `cards-20261122`, `cards-20261123`, `cards-20261202` and `cards-20261229`; autocroissant-run-and-operate, "When the psd-tools fork tag moves"; autocroissant-build-and-env).
5. Right after the AutoCroissant push, build the runners' venv once: `gh workflow run card-checks.yml --ref main -R
   MichaelJSr/TTSCardMaker -f cards='<the cards the release changes>'` (none: `cards='Mini Doomer'`; no Discord, it
   commits only flags that are due), then `gh run watch <id> -R MichaelJSr/TTSCardMaker --exit-status` (the id ends
   the URL the dispatch prints): it must end green. It builds and saves the new `card-venv-<sha>` entry, so the next
   push, website edit or Preview press restores it. Skipped, the next push's five card jobs each rebuild it (53-60 s):
   on 2026-11-22 (`cards-20261121b`) push 92e0e248's website deployed at +95 s instead of +38 s.

A card-sync run whose builder (`builder_ref`, `CARD_DATA_BUILDER_REF`) is an AutoCroissant commit from before
2026-10-23's requirements-cards.txt fails at its "Python environment" step: that commit has no such file.

### requirements-bot.txt (2026-11-11) — the jetson's packages

The bot's packages with their dependencies, `==` pins from the jetson's `pip freeze` of 2026-11-11 without the card
toolchain (29 lines; 28 since opencv-python went with /frankenstein, 2026-11-12). The jetson-deploy skill's deploy.sh
installs it (`--only-binary :all:`) on every deploy; nothing else is installed there.
`davey==0.1.7` stays until discord.py supports 0.2's transition API (voice breaks).
To move a pin (yt-dlp first when downloads break): edit the line, run `tests/test_bot_env.py` (every package the
bot's import closure reaches has a pin, none of the toolchain, davey at 0.1.7), push, deploy. setup.py and its
`INCLUDE_FILES`/`COMPILER_DIRECTIVES` went that day: nothing is compiled (autocroissant-build-and-env §5).

