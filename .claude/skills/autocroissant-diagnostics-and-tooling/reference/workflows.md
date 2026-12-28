# autocroissant-diagnostics-and-tooling: workflows

Part of `autocroissant-diagnostics-and-tooling`; index and scope: `../SKILL.md`.

## Standard workflows

### Workflow 1 — reviewing a Card sync data commit (the data gate)

```bash
GIT_NO_LAZY_FETCH=1 git -C ~/Desktop/TTSCardMaker fetch -q origin +data:refs/remotes/origin/data   # no --depth: full history since 2026-11-10
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/diff_stats.py origin/data~1 origin/data \
    --git ~/Desktop/TTSCardMaker
echo $?
```

1. exit 0 → no card data change in that commit.
2. exit 1 → review each bucket against the data commit's per-card lines and the run's job summary:
   - `added`: only cards you know are new in TTSCardMaker.
   - `removed`: pair each with a possible `added` rename (an archive tag with `renamed_to`); a true unexpected removal =
     a build problem: pin the builder ref, dispatch `restore=<good data commit>` (DATA_BUILD_ACTION.md §13).
   - `modified`: read `field change counts` first. Mass `path` or mass `type` = red flag. Legit updates look like a
     handful of `ability`/`timestamp`/`types` changes on cards you know changed. Use `--verbose` on anything surprising.
   - `-- history --`: versions added should match the run's changed/edited events; mass `versions added` = a
     duplicate-archiving regression.
3. exit 2 → the gate did not run; fix the load error (an unfetched commit) first.
4. Gate refusals (G1-G6) never reach the branch: the run is red and its artifact holds the would-be db/ (diff it with
   `diff_stats.py origin/data <artifact>/db`).

Until 2026-10-25 this workflow was the pre-pickle-push gate (HEAD's pickles vs the working copy, before every /push).

### Workflow 2 — single-card investigation pipeline ("why did THIS card parse wrong?")

Run in this order; each step tells you whether to continue:

```bash
P=~/.venvs/ac-py314-fork/bin/python; C="$HOME/Desktop/TTSCardMaker/Field/3 Stars/Nebulous_Precipice.psd"
# 0. What is stored now, and its history? (optional but cheap)
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py "Nebulous Precipice"

# 1. What is physically in the file? (layer names, visibility, bbox vs midline, raw text)
$P .claude/skills/autocroissant-diagnostics-and-tooling/scripts/dump_psd_layers.py "$C" --text

# 2. How did injection decide? (gaps vs icons vs prune vs counts)
$P .claude/skills/autocroissant-diagnostics-and-tooling/scripts/gap_trace.py "$C"

# 3. Full parse + validator verdict (add --with-db to compare against stored fields)
$P .claude/skills/autocroissant-diagnostics-and-tooling/scripts/parse_one.py "$C" --with-db
```

Decision points: if step 1 shows the layer is missing/hidden/misnamed/on the wrong side of the
midline, the card FILE is the problem (fix in TTSCardMaker, not the bot). If step 1 looks right
but step 2 shows a gap/type mismatch or a bad prune, the heuristics are the problem — take it to
autocroissant-psd-extraction-campaign. If steps 1-2 look right but step 3 disagrees with the
stored entry, the stored entry is stale or was written by a buggy traversal — check history in
step 0 and the update mode used.

### Workflow 3 — DB health check cadence

Run `inspect_card_data.py` (summary) then `inspect_card_data.py --problems` (the bot's `card_data/`, or `--db origin/data
--git ~/Desktop/TTSCardMaker`):
- after a Card sync run that changed many cards (a full re-parse),
- alongside Workflow 1 when a data commit looks odd,
- whenever a query result looks wrong.

Compare against the 2026-10-23 baseline (a7c310e): 818 cards, 354 names / 446 versions in old_stats, 2 archived
cards, 0 problem cards, 0 orphans, 0 suspicious paths, newest = Clot White @ 2026-10-22 20:56:26 (2026-07-11: 813
cards, 218/223, 1 problem card, newest Anubisath Guardian @ 2026-06-18). Card counts legitimately grow as cards are
added, and old_stats grows once with the history recovery (above); problems/orphans/suspicious-paths should not.

### Workflow 4 — (history) the shadow's daily check (data branch vs the jetson's pickles, 2026-10-23)

Done: the shadow ended at the cutover (2026-10-24) and the pickles left main at step 10 (2026-10-25); to repeat it, take
`stats.pkl` from the last PICKLE commit (diff_stats.py's docstring shows how). Kept for its expected-numbers reading.
During the shadow (DATA_BUILD_ACTION.md §14 step 7), once a day after the jetson's /push:

```bash
# from this repo's root, at AutoCroissant main with the jetson's last PICKLE
GIT_NO_LAZY_FETCH=1 git -C ~/Desktop/TTSCardMaker fetch -q origin +data:refs/remotes/origin/data   # a single-branch clone: name the ref
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/diff_stats.py stats.pkl origin/data \
    --git ~/Desktop/TTSCardMaker
echo $?
```

Expect exit 1 with only the predicted refinements. Measured 2026-10-23 with AutoCroissant's PICKLE 077337a9 against
a Mac rebuild seeded from it at TTSCardMaker 7b48db05 (work/shadow-prep with work/history-fixes 93e3458; the shadow's
first data commit should look the same):

```
old: 818 cards   new: 818 cards
added: 0   removed: 0   modified: 796
  field change counts: {'created': 770, 'timestamp': 305, 'ability': 8, 'display_name': 6, 'problem': 3, 'stars': 2, 'types': 1}
-- history --
old: 364 names 475 versions   new: 355 names 453 versions
versions added: 14 (14 names)   dropped: 36 (33 names)
starts moved: 71   archive tags changed: 2   kept versions with other data: 52   cards with another blob or parser: 281
```

- `created` 770: the data build dates every card from `site/Card Creation Dates.json`; the jetson does too once it
  runs the created-dates code, so this count falls to the cards it hasn't dated.
- `timestamp` 305: 281 PSDs the seed's PICKLE had not read yet plus 24 cards re-dated to their blob's intro (28 re-dated
  by the seed pass, some among the 281). Against a current jetson only the re-dated ones stay (about 30).
- `ability`, `display_name`, `problem`, `stars`, `types`: PSD changes the jetson had not read when it pickled (plus
  Shadow Duelist and 00 Table of Contents until both writers re-read them with the current parser).
- History: dropped 36 = the seed pass's duplicate versions (the build log's `Duplicate versions dropped: 36`);
  added 14 = this build's new versions (the summary's 9 changed and 5 edited); starts moved = re-dated versions
  (5 of them legacy versions the seed pass also gave a blob, such as Shell Shield 1739181026 -> 1699228331) and
  carried starts; other data = versions normalized (series filled or moved under a parent, retired type names);
  archive tags = ZOEY!!!!! and White Palace dated from git.
- Not shown, and also expected: `version` records (the data build gives every card one; `starts moved` shows
  where it moved a start), `parsed_values` on about 600 cards (the series carried into Card Edits.json), the
  duplicates' copies of their original's `version`.

Anything else (a removed card, a mass `path` or `type` change, a field the jetson and the build read differently)
stops the shadow until it is explained. `inspect_card_data.py --db origin/data --git ~/Desktop/TTSCardMaker "Name"` shows
one card's record and versions on the data side.

---
