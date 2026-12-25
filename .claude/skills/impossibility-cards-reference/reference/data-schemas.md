# impossibility-cards-reference: data-schemas

Part of `impossibility-cards-reference`; index and scope: `../SKILL.md`.

## 6. Data schemas: CardInfo and the card data

`CardInfo` and `CardStats` are `@dataclass`es in `commands/card_models.py`. The card data stores them as JSON records
(`card_db.record`: CardInfo's attribute names plus `version` and `created`; `stats.json` one card per line,
`old_stats.json` one name's versions per line; `db/manifest.json` holds each file's sha256), read back with
`card_db.read_db` / `read_cards` (no config.py needed). The historical pickles (until 2026-10-25, in git history) held
the objects pickled as `commands.psd_analyzer.*`; `card_db.load_pickle` read them through an allow-list until it went with
the rest of the pickle-era code on 2026-10-25. Pickles from
before the 2025-10-20 "Big massive refactor" (366c8d9) were plain dicts.

CardInfo fields → pickle/dataframe keys (`to_dict`, commands/card_models.py; the lossy `from_dict` was deleted 2026-10-20):

| Field | Dict key | Notes |
|---|---|---|
| `name` | (dict key of stats.pkl, not stored inside) | |
| `card_type` | `type` | always present |
| `path` | `path` | repo-relative, always present |
| `timestamp` | `timestamp` | float epoch, always present |
| `ability` | `ability` | omitted when None (MDW, ability-less cards) |
| `stars` | `stars` | omitted when None |
| `subtype` / `series` | same | omitted when falsy |
| `subseries` | `subseries` | a group of cards (Goombella: series Mario, subseries Paper Mario: The Thousand-Year Door); since 2026-10-25 one name across series (the same name under Kirby and Mario is one subseries; a card may have one without a series); database-only — from Card Edits.json or `/update_metadata`, never the PSD or folder, kept on re-parse like `author`; omitted when falsy (2026-10-20) |
| `types` | `types` | list[str] of upper-half icons; omitted when empty |
| `stats.hp/defense/attack/speed` | `hp` / `def` / `atk` / `spd` | SHORT keys; each omitted unless >= 0 |
| `problems` | `problem` | list[str], singular key, omitted when empty |
| `author` | `author` | omitted when falsy |
| `display_name` | same | the printed title when it differs from the file name (since 2026-10-21, PARSER_VERSION 2: the visible `Text/Name` text layer, several in the title region joined in reading order; else the visible `Name` text layers in the top `TITLE_REGION_RATIO` of the card; else a visible layer under `Text` named after the card, else one named after it elsewhere in the title region (2026-10-23: the status effects' top-level titles; letters and digits alike, so Mr Jawsum and Ms Mowz show 'Mr. Jawsum' and 'Ms. Mowz'); else the one visible text layer in the title region named after its own text, as Photoshop names a new layer (2026-10-23: Papyrus 'The Great Papyrus', Sans 'snas.'; never on a rule page, whose headings are named so; `psd_parser.named_after_text`); else, last, rule P (2026-10-26, PARSER_VERSION 5, `_titles_by_place`): the visible text layers under `Text` in the title region, not Ability or FX, and the lines stacked under them in the same face and size, names and words aside (Alex YIIK, Lorian, Lothric, Thunder Thighs 'Thunder thighs', Dark Matter Swordsman, Chris & Jordi, Knight Lost A Lot's four stacked words); byte-order mark, control characters and whitespace runs collapsed, `psd_parser.title_text`; a `Name` layer holding part of the file name beside layers holding the rest, Royal Eradicator Main Cannon's "Main Cannon", or WX-78's "wx-" beside an image layer named "78", reads as the file name; hidden or rasterized titles read as nothing; 157 of 813 cards, 94 of them differing only in letter case or spacing, shown as printed (the user's call, 2026-10-21); `/query` finds a card by its printed title). A Card Edits.json `name` overrides it (the title is kept in `parsed_values`); duplicates get theirs from `_duplicate_name`; omitted when None |
| `note` / `hidden` | same | from Card Edits.json; omitted when falsy |
| `duplicate_of` | same | the original card, for another PNG of the same PSD; since 2026-10-25 also every variant picture 2+ (picture 1, or the card its Card Edits.json `dup_of` names; owner: one category, counted once, `card_data.variant_duplicates`), which keeps its own parse, name, art, author and ratings; since 2026-11-13 (owner) also a card with its own PSD whose `dup_of` names another card (`card_data.marked_duplicates`: counted once, `/query` 'Same card as X', its own parse, history and checks; `card_models.picture_only` tells the copies of an original's PSD apart); omitted when falsy |
| `art` | same | artwork sources (a list; one string in an older record, Soul of Eden's), database-only, from Card Edits.json (each entry its own, duplicates too; 2026-10-25); `/query` shows them as masked links; omitted when falsy; `ability_art` folded in 2026-10-31, the field deleted 2026-11-12 |
| `creatures` | `creatures` | list of short-key stat dicts, one per creature (multi-creature cards); omitted when falsy |

`problems_ok`, `allow_high_stats`, `parsed_values`, `blob_sha`, `variant` / `variant_of` / `variants` (a tagged
PSD's pictures, 2026-10-25), `parser_version` (the `PARSER_VERSION`
that parsed the card, 2026-10-21, 4 since 2026-10-25; None in older pickles, which makes `/update_stats` re-parse them once) and `archived`
(2026-10-22, set only on an archived card's record in old_stats.pkl, below) live only in the pickle (stats.pkl stores
CardInfo objects); they are not `to_dict` keys.

**Two kinds of Card Edits.json edits, PSD-backed or not** (`CardEdits.KIND`, card_edits.py, 2026-10-20, splits the second into folder and database; the same table is `PSD_FIELDS`
in build_site.py and `FROM` in edit.js). "psd": `name`, `stars`, `types`, `hp`/`def`/`atk`/`spd`, `ability` are printed
on the card image, so the edit pipeline (docs/EDIT_PIPELINE_DESIGN.md §3) bakes them into the PSD and PNG and the
website shows "PSD pending" until then (`name` only when it differs from the printed title the parser reads into
`display_name`; since 2026-10-21 a baked or already-printed name is dropped from the file like any other field). "folder": `type`, `subtype`, `series` come from the card's path. "database": `subseries`, `note`, `aliases`,
`dup_of`, `hidden`, `problems_ok`, `allow_high_stats`, `creatures`, `art`, `flags` live in the file alone (`creatures` overrides the
parser's per-creature rows but is baked nowhere). Whatever the kind, `apply()` saves the pre-edit value in
`parsed_values` so dropping the edit restores it — the PSD's value, the folder's, or `False`/`None` for the
database-only ones (unless Discord's retired `/update_metadata` had set them). The pipeline's verdict rides beside `_by`/`_at` as `_psd`
(`{"state": "baked" | "refused", "for": {field: value}, "psd": "<blob8>", "reason": ...}`; "pending" is never written, the
website computes it from the values; `CardEdits.meta`); `parse()`
keeps every `_`-key out of `cards`. `aliases` is read by `CardEdits.names()` for name lookups, never by `apply()`;
`dup_of` makes a card PNG with no PSD (Stubborn_Queen.png, Gust_of_Trees.png) a duplicate of the named card in the bot
too (`card_data.duplicate_pngs`, 2026-10-23, build_site's rule; since the 5 multi-picture PSDs were tagged, 10-25, a numbered PNG is a variant picture, which is a duplicate of picture 1 since 2026-10-25 ~21:10 (owner), above); on a card with its own PSD that is no variant picture the bot honours it since 2026-11-13 (owner, as the website does: `card_data.marked_duplicates`, above). Since 2026-11-09 (owner) such a PNG can be a tagged picture of its original's PSD under its own name (`psd_parser.picture_numbers`: first a layer tagged that picture alone named after the card, 'Gust of Trees #2', 'Stubborn Queen #2' (owner 11-13: tags before titles, so a retitled picture keeps its PNG), else the tag no NameN.png has whose printed title is the PNG's card name): the bake, the guards, the sweep, card_check and Card sync draw it as that picture and it is never flagged drawn apart. Since 2026-11-13 (owner: a full picture 2) its record is that picture, as A Snack2's: `variant` N, `variant_of` the PSD's card, its own parse and printed title (`display_name`), named after its PNG (`card_data._parse_psd`; a PSD stored with it apart is read again once: `_psd_changed`); like every variant picture its history (website, /query as_of) goes back through picture 1's versions from before its own (the same card then); so the website gives it the title box, picture switcher, Revert and PSD pending, and routes its stats, stars, types and part edits to the PSD's entry. A name edit on a tagged PSD retitles only the pictures printing picture 1's title (`card_bake._views`); beside a field that shows in a picture with its own title it waits and bakes alone next run (`OWN_TITLE`, never final), or in the same run when the rest is refused (that refusal final on its own). The duplicate's own entry with a name alone (no `_rename`) bakes it into that picture only, found by its PSD's layer tagged '<name> #N' (`card_bake.dup_view`, owner 11-13: Gust of Trees #2 -> Name #2 and Gust_of_Trees.png; the website preview takes it the same way, with any fields), and leaves the entry like any baked field (the data names the picture by its printed title); its derived name or ability beside its PSD entry's part edits is never baked on its own (`derived_picture`, as A Snack2's); beside a bake of its PSD's own entry it waits a run (one card per file); an entry with any other field is refused ("a picture of `<PSD>`: its name alone bakes from here"). A layer tagged for a picture that an untagged hidden group hides there (`psd_parser.hidden_tags`, 11-11: Croissant's 'Gust of wind #1' in a hidden 'Gust of Wind') is told under the guards' R12 and that picture's PNG is never drawn (guard 1, the link step and R10's re-makes refuse; R10 draws a tagged PSD as picture 1, not as saved). A person's pushed drawn duplicate is kept as pushed, as a pushed NameN.png is (recompressed at most, never drawn over). Comp-bar stat edits give the bar a placed ID made from the old one (`psd_edit._comp_placed`), so every picture's run makes the same layers. The website's edit sets the same field by hand;
a PSD re-parse keeps it with author and series (psd_parser.py:455-461) and a Card Edits.json value wins again at the
next `/update_stats`.

Omitted keys become NaN in the query dataframes — which is why numeric queries naturally skip
cards lacking that stat. `COLUMN_ORDER` (psd_analyzer.py:28-32) fixes export/display order:
aliases, type, ability, hp, def, atk, spd, types, path, timestamp, created, author, stars, problem, series,
subseries, subtype.

**Timestamp semantics**: the date of the commit that introduced the PSD's current blob, from git (the card data build's `GitBuild._get_remote_timestamp`, card_data.py:958, through `card_history.GitIndex.intro_of`: a move or the same bytes again is no new date; after a revert, the revert). The timestamp does not decide re-parsing; the blob sha does (`_psd_changed` card_data.py:142, called at :453). A card re-parses if it is new, its path changed, it was parsed by an older `PARSER_VERSION`, or its stored `blob_sha` differs from the tree's sha (none stored: always). `force_update` or naming the card in `cards:` skips the check (both dispatch a Card sync run since the 2026-10-24 cutover). Until 2026-10-25 the bot's legacy /update_stats dated a card by its last commit through the GitHub API and recorded a sha without re-parsing for a no-sha card not committed since the newest stored timestamp; step 10 removed that path. Local mode, which used file mtimes instead (`use_local_timestamp`) and so re-parsed and archived every card, was archived out of the bot on 2026-10-20 (kept on branch `archive/local-update-stats`). **Author** comes from TTSCardMaker's `site/Card Authors.txt` (`AUTHORS_PATH`, `CardAuthors`, since 2026-10-20; in `MDW/` before), the
team's record of who made each card.
- **Format:** two sections of `left = right` lines.
  - `[people]`: git/GitHub name = display name. One person's several git names are merged before it by the card
    repo's root `.mailmap` (git's format, `Proper Name <email>`; since 2026-10-23 it maps the "Michael" commits to
    MichaelJSr, which a `[people]` line did before): local git reads `%aN` with `-c mailmap.blob=<head's .mailmap>`
    (`card_history.mailmap_args`; works in bare, blobless and sparse clones). (The bot's GitHub-API path mapped
    emails through `card_edits.Mailmap` until 2026-10-25, when step 10 removed both.)
  - `[cards]`: Card Name = person. Matched in any case, with `_` and spaces alike.
- **When:** every remote `/update_stats` applies it to every card, not just re-parsed ones (`_apply_authors`).
- **Rule:** a listed card gets its listed person; any other card keeps its author. Either way the name goes through `[people]`.
- **Seed:** the file was seeded from stats.pkl on 2026-10-20 (765 cards + 48 rulebook pages, 8 people, all identity
  mappings), so applying it changed nothing.
- **The website** applies the same rules at build time.

Without a file entry, a new card's author is the *author* (not the committer, changed 2026-10-20), as `.mailmap`
names it, of the first commit touching its path (the last entry of the per_page=100 commit page, or `.reversed[0]` for a file with 100+ commits). It is fetched only when the card has no author yet. Many
first commits are MichaelJSr's bulk "init" or folder-rename commits, which is why the file exists. Author and series
survive reparses (`parse` copies them from the existing entry). The website's edit writes the card's `[cards]` line in that file
(Discord's `/update_metadata author:` and `/mass_replace author` did until 2026-10-25, branch `archive/discord-edits`). `/list_orphans` lists author-less cards.

The card data (db/ on TTSCardMaker's `data` branch; the bot's copy in `card_data/`; written by Card sync only — the
data gate lives in autocroissant-change-control). The pickle-era files it replaced are in this repo's history:

| File | Shape | Measured |
|---|---|---|
| `stats.json` (was `stats.pkl`) | `{"schema": 1, "cards": {name: record}}` → `dict[str name -> CardInfo]` | 813 entries on 2026-07-11 (pickle) |
| `old_stats.json` (was `old_stats.pkl`) | `{"schema": 1, "cards": {name: [record]}}` → `defaultdict[str name -> list[CardInfo]]` | 218 names, 223 archived versions on 2026-07-11 (pickle) |
| aliases (was `aliases.pkl`, 60 entries) | each card's `aliases` in TTSCardMaker `site/Card Edits.json` (moved 2026-10-22) | |
| `reminder.json` (was `reminder.pkl`) | reminders, gitignored, in this repo — not this skill's domain | |

`old_stats.pkl` receives a snapshot when a re-parsed card's PSD blob changed or the card moved and its data changed
(`_history` and `_record_history`, card_data.py; since 2026-10-20 a `cards:`/`force_update` re-parse of an unchanged PSD
archives nothing, since 2026-10-22 neither does a new blob with the same data: `card_history.same_data` compares the
data fields, not the blob, path, dates or parse bookkeeping; the card keeps its start in a `version` record that
/query as_of reads), and when its PSD leaves the repo. The next /update_stats after 2026-10-22 removes the duplicates
stored before once (`card_history.dedupe`: the first of a run stays, a run equal to the card goes into it). Since
2026-10-23 (`card_data.clean_history`) "the same data" is one form per field (a title equal to the name is none, an empty
ability none, the retired type `offense` is `negation`), a field a reading could not know is no difference (a title
before parser 2; stars, types or ability its parse reported a problem with) nor is the series split's move under a parent;
stored versions' series are filled from the next version (items) or moved under that parent, and an earlier reading of
the same commit (one start, no other blob) goes first, never the card before an edit's version (cause `edit` or
`authors`, which starts no earlier than the version it ends). The rule runs one way (`card_history.knows`): the reading
that knew more absorbs the one that knew less, never the reverse, so a commit with a broken ability, star or type layer
keeps the card before as a version. An applied database edit that changes a card's data (Card Edits.json at
/update_stats, a Discord edit's in-memory refresh) keeps the card before as a version too (`record_edits`, cause `edit`,
since 2026-10-23). The same cleanup (2026-10-23, `card_history.recover`, with the history clone and the bot's own full
clone `BOT_CLONE`; it ran once, in the data build's seed, and was removed with it on 2026-10-25) put back what the bot's PICKLE commits held and old_stats lost: a reading whose printed ability words
(any case, icon tokens and punctuation aside), types, stars, stats or card type no neighbouring version prints becomes a
legacy version (`version.restored_from` its PICKLE), one that prints the same only moves the next version's start
earlier (the version knowing all it knew); readings are keyed by name, path and blob (the same bytes in another folder
print another card type: Air Totem a minion, then an item), dated where the PICKLE read them (never a time the file sat
at another path), each restored version's blob that of its start's commit; a name the 2025 PICKLEs held at two paths
keeps its own path's (Auto Croissant, not Mini Auto Croissant's minion); the cards gone before archiving are archived
from their last reading (`backfill`, dated from git, `renamed_to` along exact rename chains, `moved_to` into MDW), and a
renamed card's history starts at the rename (`GitIndex.intro_of`: the old name's archive holds the time before;
the website and, since 2026-11-13, `/query as_of` put the versions of the names renamed into a card before its own:
build_site and `query_card.renamed_into`, `history_of`).
Consecutive versions whose PSD changed, PNG did not (from the older reading to the newer one's start) and types alone
differ are one misread (`misreads`). A history value out of range (stars outside 0..7, a stat above 20 (10 until
2026-11-06) without an allowance (`allows_high`: the card's allow_high_stats, raid boss stars, or no current card), any
stat of three digits) is kept, and the data build lists the names of parser-2 readings holding one (`kept_values`);
the versions read before parser 2 (`unchecked`) had theirs set unknown once, with an `OUT OF RANGE: ...` problem keeping
the old value (`unknown_values`, removed 2026-11-12 with none left). Stored readings their own PSD's picture
contradicts get the printed values on every build (`READ_BY_EYE`, 2026-11-22: Retro Kirby, Living Bread, Shell
Shield; checked by eye on the PSD's merged image and PNG; a card with a timeline git_first row stays out); the website's
history shows no stars change from a NO STARS FOUND reading. **Archived cards** (2026-10-22): `prune_clean_cards(at)`
(card_models.py) moves a card whose PSD left the tree from stats.pkl to the end of its old_stats list, tagged
`archived = {"at": when, "path": last PSD path, "blob": last blob sha or None, "commit": the deleting commit or None}`
(`at`: the run's epoch, replaced by the deleting commit's committer date when `_archive_sources` finds it, and by the
history clone's `clean_history`, 2026-10-23: for a tag linked along an exact rename chain, the step that reached its
end; a recovered archive's `blob` is the bytes git deleted)
plus `"renamed_to"` when the PSD was renamed (same blob, or the commit's rename), `"moved_to"` when it moved into MDW
(retired; set from the history clone, 2026-10-23), and `"backfill": True` on names that left
stats.pkl before archiving existed (tagged by the first full run; one on 2026-10-22, ZOEY!!!!!; history only, the
build's backfill passes were removed 2026-11-12). The one-time history backfill (`commands/history_backfill.py`, branch work/backfill) adds `"author"` to every tag then in old_stats (the card it became, its Card Authors.txt line, else its first git author; also on the card of a record it adds; a card archived later has the card's own `author` only, so a reader takes the tag's, else the record's), `"backfill_id"` on what it wrote, and archives three renamed cards that shared a live card's name under qualified keys with the plain name as `display_name` (`Pizza (item)`, `Dogma (item)`, `Auto Croissant (minion)`); a renamed record's title is dropped when the card it became (or another card) has it; a corrected version keeps its old stats in `version["backfill_was"]`. It runs only behind
`can_prune` (a tree, no failed new-name download, some cards). An archived card is a name not in
stats.pkl whose last old_stats version is tagged; read them only through `StatsDatabase.archived()`. stats.pkl still
means current cards, so no query, export, alias or website reader sees them. A PSD back under the name at the tag's
path or with its blob is restored (`restore()` copies the record into stats, tag cleared, no download when the blob is
the same); another PSD under the name is a new card (its own author), the record staying as history. A listed card's
PSD under a new name (its blob; the data build also its PNG's exact rename) is parsed with the old card
(`renamed_from`), so it keeps that card's author, series and subseries, not the renamer's credit or the folder's series;
the data build credits a new card's first author at the oldest path of its exact renames (`GitIndex.origin`). Side-file
lines (Card Authors.txt, Card Edits.json, Card Creation Dates.json) under no listed name are printed each run, and an
archived card's are named in the archive report (move them to the new name or drop them). An alt-art duplicate whose
PNG or original left is archived too (2026-10-23; its tag at its own PNG, `duplicate_of` kept, dated like its original
when the PNG stayed; listed apart, never counted by G2) and back when it is found again. `save()` writes old_stats.pkl, then stats.pkl, then handles each listed name whose last old_stats version is
still tagged and writes old_stats.pkl again: a copy of the listed card (same path and blob)
is dropped (a same-blob restore, a kill's leftover), anything else is untagged and stays as history (a restore that was
re-parsed, a /pull mix). So a kill at any point leaves the card listed, archived or both, never unlisted and untagged;
the next run cleans up. `add_history` (removed 2026-10-25) kept a tagged copy as is (the save untags it) and replaces a last version equal
but for the path (a kill after an edit or a same-blob move) instead of appending. `/pull` puts back into old_stats.pkl a
card its file-by-file merge dropped from both pickles (`rescue_dropped`, committed as PICKLE; a rescued listed card
comes back tagged, so the next run restores it).
Each history version keeps the path it was parsed at (`_update_old_stats_paths`, which rewrote them all to the card's
current path after each /update_stats, was removed 2026-10-23), so git can date it there.

Exports: `/export_cards` writes `stats.csv`/`stats.txt`, `/export_rulebook` writes `rules.txt`,
both to the repo root (gitignored). The card exports' rulebook-entry filter was removed 2026-11-04 (the data holds none).

