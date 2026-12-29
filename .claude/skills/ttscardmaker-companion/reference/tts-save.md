# ttscardmaker-companion: tts-save

Part of `ttscardmaker-companion`; index and scope: `../SKILL.md`.

### 2.6 TTS save workflow (.github/workflows/tts-save.yml, 2026-10-20; daily gate 2026-10-21, bot data 2026-10-22; deleted 2026-10-24)

**Retired at the cutover (2026-10-24):** tts-save.yml is deleted. Card sync (`.github/workflows/card-sync.yml`, its "TTS save"
step) runs the same updater on every run with work, with the same two env overrides and `--names` from the new data, and
commits the save in its one main commit M ("Card sync: … TTS save updated"); card-guards' refresh dispatches card-sync.yml.
What follows is how tts-save.yml ran until then: the team fields, deck rules, the save's Lua and the checks still hold.

Keeps `TTS/Impossibility Simulator.json` current with AutoCroissant's updater `commands/tts_save.py` (what it
changes: autocroissant-run-and-operate §7 "TTS save"; the bot's manual `/update_tts_save` was retired 2026-10-25). Until 2026-10-20 the
bot ran the updater itself after `/update_stats`; this Action replaced that.

- **Team fields:** a card's Description, GMNotes, Memo, Tags and scripts (LuaScript, LuaScriptState, XmlUI) are
  left to the team (custom fields, descriptions: 2026-10-22): the updater never changes them on an existing card
  (links in them are not re-pinned) and new cards start with them empty. The one-time role-tag clearing is retired.
- **Deck rules** (`TTS/decks.json`, 2026-10-22): the 7 "Specific Item Decks" were complete rules (count 1, back
  `MDW/Assets/cardback_item.png`, 94 cards; the bag, its decks and the Deck of Rejects removed 2026-11-06, TC befdf769:
  Card details deck buttons build them instead); Piko Piko Hammer is in the 3★ item decks too; the four "Creatures Developer
  Version" decks have `add_new_since: 318001ea` (the save's first commit): each gains every creature of its
  stars the save then lacked (renames followed by blob; a card moved to other stars moves deck with it, nothing else
  moves; no record is
  kept, so a card taken out by hand comes back unless the rule excludes it). `TTS/audit.py` (removed 2026-10-25, last at `843a4a99`) kept `add_new_since` and
  every complete counted rule when it rewrites the file.
- **Triggers:** cron `41 11 * * *` and `workflow_dispatch` (input `force`, default true). No push trigger since 2911a8c.
- **Daily gate** (the owner's, 075e6c43, 2026-10-22; `actions: read`): step "Card browser names" downloads the live
  `cards.json` (also the updater's `site/dist` fallback) and hashes its png -> name map; `actions/cache/restore`
  (`lookup-only`) looks for `tts-save-names-<hash>`, saved after each run that ran with new names. Step "Changes since
  the last run" runs when forced, when that cache entry is missing (a data commit renamed cards; the bot's PICKLE 3888392
  did, once site.yml rebuilt the site), when there is no earlier successful run on this branch (`gh run list --branch`;
  a failed lookup also runs), or when a commit not made by the Action itself (`AutoCroissant|TTS save:`) touched
  `*.png`, `TTS/decks.json`, `site/Card Edits.json` or the save (`git log last..HEAD`; full history, `filter:
  blob:none`). A bot commit that changes no name (docs) changes no hash and runs nothing. Our time-window version
  (bot pickle commits within 7 h of the last run, 75ce18cc) was dropped in the rebase: the hash covers it. Not watched:
  the updater's own code and build_site's name logic (dispatch by hand after changing them; owner's call).
- **Checkout:** this repo, non-cone sparse `/TTS/` + `/site/Card Edits.json`; the bot (`bobberlington/AutoCroissant`
  main) into `bot/`, sparse `commands/tts_save.py`, `git_commit.py` (the shared commit path, 2026-10-21), `repo_history.py`,
  `card_models.py`, `card_edits.py`, `github_api.py` and `global_config.py` (everything the updater imports; `commands/` is a namespace package, no
  `__init__.py`; no config.py: github_api reads it in a try/except).
- **Run:** `setup-python@v7` (3.12; 3.14 since 2026-10-24, branch work/py314), `pip install requests`, then in `bot/`
  `python -m commands.tts_save "$GITHUB_WORKSPACE/TTS/Impossibility Simulator.json"` (the report is the job log) with
  `AUTOCROISSANT_LOCAL_DIR=${{ github.workspace }}` (the updater reads `TTS/decks.json` and `site/Card Edits.json`
  there) and `AUTOCROISSANT_HISTORY_CLONE=~/TTSCardMaker-history.git` (its bare blobless clone, made on each run;
  `expanduser` resolves the `~`). Both are read by AutoCroissant's global_config.py (`environ.get`). The first
  version symlinked the workspace to `~/Desktop/TTSCardMaker` instead; the overrides removed that step.
- **Commit:** only when the save changed: identity `AutoCroissant <autocroissant@gmail.com>` (the bot's PICKLE
  identity), message = the first line of `TTS/Impossibility Simulator.message.txt`, the updater's own
  `_commit_message` (as the bot's commits: "TTS save: 29 links pinned"; fallback "TTS save: updated"; until 2026-10-22
  the first four report headings, informational ones included; Nicknames counted by name, not card, and "resizeTargets
  updated" added, since 2026-10-22: before, 131 names read "398 Nicknames fixed"), `git push`. `permissions: contents: write`,
  `concurrency: tts-save` (no cancel), `timeout-minutes: 20`. The `.bak.json`, `.report.md` and `.message.txt` the
  updater writes beside the save stay on the runner (and are git-ignored).
- **The save's Lua** (since 2026-10-30 the source is `TTS/Global.lua` (`Global.xml` deleted 2026-11-12); tts_save writes
  it into the save byte for byte (2026-12-28: Tabletop Simulator 2.0 asks each host again about a script that changed, so
  nothing per save goes into it: no `resizeTargets` rows, no pinned pages.json link; a commit of Global.lua still asks
  each host once: land such changes together); never edit the save's script by hand): `TEAMS` puts Red, Orange and Green on Hearts and Blue,
  Purple and Pink on Clubs; a card whose picture is under `Creatures/` or `Auxiliary/Creatures/` goes to scale 3,1,3 after
  it leaves a container at another size (the 8 creatures in the Minions decks; every other creature is at 3 already). `shareHands()` hands a side's
  zones to its seated players (`zone.setValue`: own seat if taken, else the first seated teammate; homes kept in
  `onSave` state); TTS teams share only visibility, which is why c9873ddf's (10-22) dropped zone claiming lost hands.
  Right-click menus: a card > Card details (up to 3 panels per player, Rules buttons for the chapters its text names (build_site
  `RULE_WORDS`; since 2026-11-22 also Minions or a minion card it names, Death, Attacking and The Field; none for a
  chapter its own types reach), "+ Name" spawns; deck buttons
  for the cards in Global.lua `DECKS` (2026-11-06; a card with a listed card's ability, case and punctuation aside, is
  listed with its row: The Beholster with The Puppet's, 2026-11-22; lua_mock checks it): a shuffled deck built from tts.json's paths, face down beside the
  card, or at the pointer when the card is in a hand; the ability line by line, each status word, timing tag and
  type's word with its rule on hover, no rule sections below it (2026-11-11; the Rules, spawn and deck buttons stay);
  words in the website's palette, a colour under 3:1 on the panel in a lighter shade of its hue; a spawn button whose
  name is cut short shows it whole on hover; no ban line or '· Banned' mark, owner D23, 2026-11-16), the table >
  Find a card (the typed name first, then names that start with it, then names that start with its first word, then
  cards where every typed word starts one of theirs: 'buff' lists the buffs before the cards with 'debuff', TC
  9ed180bf, 2026-11-21; a word no name, kind, type, tag or series holds: the cards whose ability holds it, never across
  a line break, TC f8db7df7, 2026-11-22; since 2026-12-28 also after the cards that hold it only inside a longer word, 'pf',
  by a term's full name (tts.json `w`), 'life steal', and by two or more words side by side, 'max hp'), the rulebook or its bag > Contents and search (Book.setPage, 0-based assumed; a status
  duration typed as cards print it, '2T1', '3T', finds the [X]T[Y] row when no page has it whole, and a duration's
  pages come first, 2026-11-21; a section title typed, 'item shop', lists the page with that heading right after the
  chapters the words name, pages.json `h`, 2026-11-22; a terms-index name or spelling, 'lifesteal', shows its words first,
  on its section's page, tts.json `spellings`, `sections`, 2026-12-28). Data from the website's
  `data/tts.json` and `TTS/Rulebook/pages.json` (its address from the rulebook PDF's own link in the running game, the PDF
  on the table before the Rulebooks bag's, so it is that PDF's page list; main without one), decoded and panels built once
  they are in. A download refused or failed (12-28): the host is told once what won't open and where to allow it
  (Settings > Mod Permissions), and a click that needs it says why nothing opens; how 2.0 answers a refused
  `WebRequest` is undocumented: an error or a throw tells the host, no answer at all only the click. Turn markers cycle
  from one `onObjectRotate`. No Lua patterns over long text (MoonSharp "pattern too complex"). Nothing has run in TTS
  itself yet; `TTS/checks/lua_mock.py` tests it (since 10-30).
- **Checks:** `TTS/checks/` (its README: what each checks, interpreters, variables). `run_all.py` runs all 14 on the
  save, 4 at a time, in about 30-35 s (card_sync_steps.py in four parts, the slow checks started first; TC b9111bf5,
  2026-11-22): structure, drift against 954a31fc (`drift.py` BASELINE, moved by each deliberate hand edit; it reads Global.lua at
  `TTS_REF`, default the save's own commit (an older checkout or a work branch's merge-base; with the contents checks, the website's
  cards renamed back), else origin/main, so a local script change fails it until pushed: `TTS_REF=HEAD`), deck contents,
  backs, rules, the Lua (lupa mock of the TTS API on the save's objects: teams, shared hand zones, card details, rulebook and finder panels, markers, no Lua patterns; `lua_mock.py <save> <file.lua>` tries another script), link pins and HTTP, the updater run as the Action runs it, and the daily gate against real history (names hashed from the bot's stats.pkl at
  3888392 and 39da9ed). Drift fails on any change to an existing card's Description, GMNotes, Memo, Tags or scripts and
  on a global script that isn't Global.lua byte for byte. Any Python with `requests` and `Pillow`; the
  Lua checks need `lupa`. The names check (`updater_idempotent`) follows the live website, so between a data commit and the next run it
  fails (24 of 24 at c6b1e144, 2026-11-01; `contents_names`, `scripts_global_refs`, `scripts_state_xml` and
  `lua_resize_roundtrip` deleted 2026-11-12, lean tests).
  `AUTOCROISSANT` (an AutoCroissant checkout) unset: AutoCroissant main, the updater Card sync runs (a depth-1 clone
  beside `TTS_HISTORY`, fetched each run; since 2026-11-18, not the Desktop clone's working tree).
- **Table layout** (hand edits of the save, each moving drift's BASELINE; bytes of the values only): a rectangle
  Custom_Tile is 2 x 2 units at scale 1, its width times the picture's aspect only with `CustomTile.Stretch` true; a
  picture's top faces -z at rotY 0, +x at 270. Redraw the rulebook's map after one (`TTS/table_map.py`). 2026-12-28: both
  graveyards at x 83.64, rotY 270, 2.8 clear of the Auxiliary Items mats.
- **Tabletop Simulator 2.0** (December 2026; v14.2.2 stays on Steam's `legacy` branch): never commit a save written by 2.0,
  legacy may not open it. The table's two asset bundles are Unity 5.6.2f1 with Unity's built-in Standard shader, none of
  their own.
