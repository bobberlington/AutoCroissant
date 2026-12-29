# impossibility-cards-reference: querying

Part of `impossibility-cards-reference`; index and scope: `../SKILL.md`.

## 7. Querying: name lookup, aliases, and the ability DSL

### 7.1 Name lookup and ambiguous names (`/query`)

`CardRepository` (`commands/query_card.py:319`, singleton `card_repo` at :2433) maintains
`git_files`: lowercase png filename → repo path, built from one GitHub trees API call
(`populate_files` :363). It indexes EVERY `.png` in TTSCardMaker — including `Types/` icons,
`MDW/Assets/Markers`, and MDW card backs — except PNGs under `site/` and `TTS/` (the website's and the TTS save's own
pictures, e.g. `site/favicon/`; `card_edits.NO_CARD_FOLDERS`, AC f4c08596, 2026-11-21); `EXCLUDE_FOLDERS` applies only
to stats traversal, not here. So `/query panda` can legitimately return a type icon (an exact name only: guesses pick
among `card_keys`, the keys of PNGs outside MDW/ and Types/, since 2026-11-09).

Lookup (`lookup` :1254, 2026-10-24) normalizes to `name.replace(' ', '_').lower() + '.png'`, then: an exact key
(file names, printed titles, Card Edits.json names and aliases); else a renamed card's old name (`_renamed`, built by
`_populate_renames` from the archive's `renamed_to`, followed along chains to a card of today, else to the PNG beside
the PSD its archive `moved_to` MDW/ (Pandiety -> MDW/Unfinished/6 Stars/Pandeity.png, not autocompleted); the reply says
"(renamed from X)"); else a typed path's file name when its first folder is one of the tree's (`tops`) or it ends ".png" ("Creatures/Pizza.png",
"items/pizz": the same steps; another folder's file is a guess, never an MDW/ or Types/ one; "fire/water" is no path, 2026-11-20);
else a guess (`closest` :1287), which the reply labels "Closest match: X" and the console logs
(`Search guess:`; a miss logs `Search miss:`). When the typed text is also in card abilities (`ability_hits`,
/query_ability's count: lowercased, spaces as one, synonyms), a guess (or a miss, after "No card found!") adds "· N cards have \"text\" in their
ability: /query_ability text" and a 'Cards with "text"' website search button (2026-11-19). `closest` compares
names WITHOUT ".png" (it lifted every score:
"luigi" used to find Light) and without their folder (creatures/panda, there for Types/Panda.png, answered 150 common
ability words like "creatures and stats" with Panda until 2026-11-20): first a name starting with the text, or with a word that does (3+ letters; one
holding it as a whole word first, so "rogue" is Warcraftian Rogue, not Rogueport (2026-11-22); then one starting so; the shortest;
a plain key before its folder-prefixed twins), then difflib `get_close_matches` above `match_ratio` (default 0.6,
`DEFAULT_MATCH_RATIO` in query_card.py; `/set_ratio`, which set it until the next restart, was deleted 2026-11-12 — see
autocroissant-config-and-flags). `/query as_of` guesses the same way over card and archived names, and says so; a
renamed card's old name finds its card of today, as /query (2026-11-19; it answered the old name's archive after
the rename). A day before a live card's oldest stored version posts its picture of that day from the card repo with
its Card page ("no stored card data is that old"), else the sentence with its Created date and Card page (2026-11-19).
An older version posts its fields as the text export writes them (its printed title as `title`, no timestamp) and, in an
embed, its picture of that day (a variant picture's own PNG), under the name the PNG had then (2026-12-28).
A text with no exact or renamed hit that is a rulebook chapter's title (case and spaces ignored) gets that chapter's
link instead of a guess ("**15. Minions** is a rulebook chapter: SITE_URL/#/rules/minions"; logs `Search chapter:`).
A chapter's or section's reply to a text that is also a term of the terms index (below: `piercing`, `global turn`) has the
term's words on the next line (`_term_after`, 2026-12-28), its button unless that is the link.
Then the ban list's own name (`ban list`, `constructed ban list`, letters and digits only: `BAN_NAMES`) posts the ban
list: '**Constructed ban list** is in the rulebook: SITE_URL/#/rules/banlist', then each group's cards, those of one
reason together ('Marx, Fawful (antifun)'), in one message (`_post_ban_list`, 2026-11-22; logs `Search ban list:`);
/query alone lists it as 'Constructed ban list (rulebook)' (`BAN_CHOICE`).
After the chapter, a series' or subseries' name as a search term takes it (`series_names`: no leading The or closing
number, one part of "A: B" / "A/B") gets its card count and an 'Its cards on the website' search button instead of a
guess or a Types/Stars icon (`_series`, 2026-11-19: "**Hollow Knight** is a series: 68 cards"; logs `Search series:`).
After the series, a section's title and a lost Morgue card (below), a text no card's choice holds that starts a word
of a chapter's title (3+ letters; hyphens and underscores as spaces; the shortest title) gets that chapter too, with
the ability pointer a guess had (`_offered_chapter`, 2026-11-20: 'shop' 5. Shops, 'type' 14. Item Types, 'item' over
MDW/Assets/Holders/Item.png).
Not inside a word or with spaces removed: 'emty' stays Empty's guess, 'ions' a miss; 'minion' and 'bar'
are terms and give their meaning, no longer Minion Dematerializer or Barry The Barrel.
Last before a guess or "No card found!", a term of the website's terms index or one of its spellings (cards.json `terms`,
read with the ban list: `term_words`; case aside, spaces and hyphens alike, an s after it) gets its words, its rulebook
section's button (a term with its own text: its place on `#/terms`) and the ability pointer a guess had (`_term`,
2026-12-28: "**Counter damage** (terms index): Dealt as retaliation ..."; logs `Search term:`); no `terms`, or a
term whose section is gone: as before.
A Morgue card (a PNG cards.json `morgue` lists: its "Card page" too) or one under MDW/Unfinished/ gets a line above
the picture (`_out_of_play`, 2026-11-12): "**White Palace** is retired: in MDW/The Morgue since 2026-10-22, out of
play." / "**Bill Cipher** is unfinished (MDW/Unfinished/6 Stars): not in play.", plus the archive's `archived_text`.
After the series and sections, a Morgue card lost before the repo (cards.json `morgue` with `lost`, no PNG, no
`live`; NAME_NORM aside, unless a live name, alias or old name reads so: `lost_card`) answers before a guess with its
picture, page and app.js's words (`_post_lost`, 2026-11-20: "**Computer Virus 2.0** is in The Morgue: Joke card ·
first posted 2020-07-21 in #port; out of play."; logs `Search Morgue:`). The autocomplete never offers one, as
retired cards.
Card-name options autocomplete from `name_choices`: `choices` (cards, titles, aliases, old names; their squeezed
text and letter pairs precomputed): today's substring ranking (a whole-word hit first, 3+ letters, as the guess, so the
first suggestion is the card the guess answers), then names holding the text without spaces and
`_ - . ' ’ ! ? , : ™ ® ©` ("Moms Knife", "WX 78"), and when nothing matches (3+ letters) up to 5 near spellings
(suggest()'s Dice > 0.35, one per card). /query alone also lists the rulebook chapters ("15. Minions (rulebook
chapter)", after the cards unless the text is the title); a chapter's title or label answers before an MDW/ or
Types/ file of that name (Negation). It lists the series and subseries the same way, each one /query answers by its
own name and that no card's choice holds (2026-11-20: "Hollow Knight (series, 68 cards)", "Paper Mario (subseries of
Mario, 57 cards)"; not OMORI, Portal: cards; not Undertale, Deltarune: /query answers Undertale/Deltarune), counted as
`_series` counts (`series_found`).
main.py's `on_interaction` logs one console line per slash command (option values only for searches).

**Duplicate filenames**: when two repo paths share a basename, both also get prefixed keys
`<top_folder>/<name>.png` (lowercased), and `ambiguous_names` records the options
(`_add_file_to_registry` :516). The bare name STILL resolves — to the first-seen path — and `/query` appends a "try
these instead" list of the CARDS (`other_cards`: MDW/ and Types/ files left out) when another card shares the name.
Duplicated basenames in the repo today: active.png, cardback.png, equip.png, field.png, fragile equip.png, nme.png,
panda.png (MDW-vs-Types files, and Panda vs its Types icon: none gets the note).

**Aliases** (`aliases.pkl`, 60 today): At `populate_files` time each alias key is inserted into `git_files` as
`<alias>.png` pointing at the target's path, so aliases work everywhere names do. Everything is lowercased on load.
Examples: `abyss_watchers -> the_abyss_watchers.png`, `red_bloon -> pod01red_bloon.png`. The migration
(2026-10-22) wrote the 60 into Card Edits.json's `aliases`, with the Discord-only series values the parity re-parse found
(596) and the top-level `aliases_moved` key (dropped 2026-11-10: nothing read it); since then aliases.pkl counts nowhere (query_card `_populate_aliases`,
card_data's duplicate names) and aliases are edited on the website (`/alias` and the migration CLI were retired
2026-10-25, branch `archive/discord-edits`).

### 7.2 The ability-search DSL (`/query_ability` → `ability_search_engine`, query_card.py:811)

Search runs over `cards_dff`, a pandas DataFrame built from stats.pkl (`prep_dataframes`
:1209): index = card names, columns = the dict keys of section 6, **ability column lowercased**,
the rulebook's chapters in a separate `rulebook_dff` (gotcha 9), and rows with no ability text (MDW-style)
excluded entirely. Refreshed at startup and queued after every `/update_stats`. Since 2026-11-15 (as the website's
search) a text term also finds a card by a name renamed into it (`renamed_into`, the website's `was`: `magalor`,
listed first), and a second picture (`duplicate_of`, kept out of `cards_dff` in `pictures_dff`) by its own names
only (`breakfast` lists A Snack2 itself; never by ability or a condition: counted once).

| Syntax | Meaning | Example |
|---|---|---|
| bare text | substring of name, printed title, website names/aliases, old names, ability (as the website), synonyms, fuzzy fallback | `frostmourne` |
| `"quoted text"` or `'quoted text'` | word-boundary-ish regex match on the same text (single quotes too since 2026-11-21: AC c275f8fa, the website alike, TC f64102b9) | `"draw 2"`, `'heal 2'` |
| `!expr` | NOT — any term, conditions too | `!die`, `!type==creature` |
| `a & b` | AND (index intersection) | `type==creature & hp>7` |
| `a \| b` | OR (index union, deduplicated) | `hp>9 \| spd>9` |
| `col<n` `<=` `==` `>=` `>` | numeric column compare (int only) | `stars<=3`, `def==10`, `total>=25` |
| `col==value` | string equality, case-insensitive | `series==kirby` |
| `col~value` | string contains, case-insensitive | `type~creature`, `subseries~door` |
| `created<op>date` | creation date at the precision given (YYYY, YYYY-MM or YYYY-MM-DD); undated cards never match | `created>=2025`, `created==2023-10` |

Spaces around an operator are fine (`hp > 5`, `type == creature`, `created >= 2025`; 2026-10-23, as the website's
search). `created` is the card's `site/Card Creation Dates.json` date, or its first upload when the file misses it or
is later (`CardDates.created`, the website's rule); it is in `/export_cards` and the metadata view too. Its days are
Pacific days, the site's and the bot's clock (owner 2026-11-17; the card timelines' Created commits set and moved
them, TC bb87cb30, 86d446ea). Pep Drink and Wham Bam Bone are "before 2020" (`"before": 2020` beside their date, from
a photo of the physical card, owner 2026-11-14): only `created<` / `<=` a later date finds them (`_before`), and
/query, /query as_of and the exports say "before 2020" (psd_analyzer `_shown`; `CardInfo.to_dict` keeps the date, the
bake gates compare it).

On a card with several creatures, hp, def, atk, spd and total match when any creature meets them (owner 2026-11-18,
AC cb6442f6; the website's search, Cards range filter and Stats bars alike, TC fd9646ef, 8ec61019); previews and the
table keep creature 1.

A plain term no card's text holds that is a run of whole words of a series' or subseries' name lists those cards
with a note (`_by_series`, `series_note`, 2026-11-21, AC 835f78af; the website alike, TC 04633c51): `spongebob`, `five
nights` -> "No card's text has “spongebob”: the series SpongeBob SquarePants". Words compare case and accents aside,
stopwords and words under 3 letters left out, numbers kept (`series_words`); never inside a typed card name (93aba1b3);
in an OR or NOT each term falls back on its own (`!spongebob` drops that series' cards).
Else, a term that is a type's name as letters and digits only (`squash`; the stoogedings aliases squash the same) lists
that type's cards (`_by_type`, search.js `byType`, 2026-11-22): `defensive minion`, `N.M.E.`, `debuff stack` -> "No
card's text has “n.m.e.”: the type nme (types==nme)". A term some card's text has stays text (`offensive minion`: 2).
Else, a term of the terms index or a spelling (`_by_term`, search.js `byTerm`, 2026-12-28): the cards whose ability prints
that term, whole words, the longest term first: `life steal` -> "No card's text has “life steal”: the cards printing the
term Life steal" (the 9 that print lifesteal); /query's pointer says "9 cards print the term Life steal" (`term_hits`).
One a card has without its s finds only those: `unequips` the 12 printing unequip, not Equip's 78. `respell` reads such a
word as not held (`_holding`, search.js `holding`), so `shockwaves damage` still asks "Did you mean 'shockwave damage'".
Since 2026-11-22 a text term also finds an ability's icons as their words ([machine] machine, [offensive_minion]
offensive minion, [fire:no] fire; a joined type name both ways: [darkmatter] darkmatter and dark matter), on a line of
their own so no phrase spans printed text and icon words (`icon_words`, search.js `iconWords`); a term that is a type's
name (`_type_names`) searches the abilities as printed (`_haystack(printed=True)`), else lists that type's cards.
`site/Card Ratings.json`: card ratings from the TTS sessions, data only (the import `tts_ratings` deleted 2026-11-12); never read by the bot.

Fields (`NUMBER_FIELDS`, `TEXT_FIELDS`): numbers hp, def, atk, spd, stars, total (the four stats added; missing ones
count 0, no stats at all: no total). Text: type (`==` also takes the website's Kind labels, dots and a closing s aside:
`type==field cards` field, `type==status effects` buff and debuff, `type==N.M.E. items` nme, `type==auxiliary items` aux
item; `type==creature` still misses the 7 'creatures', gotcha 5; `kind_values`, search.js `kindValues`, 2026-11-22),
subtype (any one item type), series, subseries, author, types (any one type or the whole
list, `_` as a space, compared as letters and digits since 2026-11-22: `types==dark matter`, `types==n.m.e.`; as the website: `types==fire`, `types==defensive minion`, `types==wind offensive_minion`), name (printed title, else the name), alias
(alias/aliases: the website's aliases, i.e. Card Edits.json aliases then the file name, none the shown name; `==`/`~`
test each one, 2026-11-17), ability, path, created. `has:alias`: cards with an alias (search.js FLAGS).
`immune:poison` (2026-12-28, `immunities`, `_immune_to`; the website's immune.js): cards a debuff can't affect, by its name, else what it
starts with (`froz`), or `any`: creatures, minions and auxiliary creatures by type, from the debuff cards' own "can't affect [type]"; any
card by "immune to ..." up to the sentence's end (a named debuff, "3 star and below debuffs"), for itself or what it equips. A name no debuff
has finds nothing. `immune` without the colon stays text; `flag:` is the website's only. Any other cards_dff column still works (`display_name~clot`, `timestamp>5`).
Synonyms (`SYNONYMS`, the rulebook's Abbreviations; search.js has the same table): damage/DMG, defense/DEF, speed/SPD,
health/HP, star points/SP, primary field/PF, secondary field/SF, counter damage/CDMG find each other in text terms
(longest key first, so `counter damage` is not read as `counter` + `damage`; quoted terms stay literal); attack/ATK
too, only right after a digit or % and a space (`AFTER_NUMBER`, 2026-11-22: `+1 attack` finds `+1 ATK`; `attack` or
`atk` alone stays the word).
Since 2026-12-25 a timing's words find its tag too (`TIMINGS`: `on death` (OD), `end of turn` (ENDT)); a timing
tag, SP or SF typed alone (`SHORT`) is a whole word in an ability (`os`: never most, cost) but any part of a name (`sp`:
Battle Spear). Since 2026-11-14 a plain text term
also finds (as search.js): a card whose name, title or Card Edits names, as letters and digits only (`squash`: NFD,
accents and punctuation dropped), hold the term squashed (4+ letters anywhere, 3 or fewer only a whole name:
`moms knife`, `hrh`), and a series' cards when the squashed term is the series, without a leading The or a closing
number, or a part split at `:` or `/` (`series_names`: `hollow knight`, `dark souls`, `undertale`); so `!kirby` drops the
Kirby series too. A subseries counts as a series (both sides, 2026-11-14, as TTS Find a card): its name finds its cards
(`paper mario: the thousand-year door`, `paper mario`), `series==X`/`series~X` match the subseries too (the queries
from before the 10-20 split), and a known field's lone `=` reads as `==` (`series=paper mario`; an unknown one stays
text). `prep_dataframes`
adds the `subseries` column even when no card has one, so `subseries==x` is a real (empty) filter, not the
gotcha-4 unknown-field error; `series==mario & subseries~door` is the website's own example.
Since 2026-11-19 a word typed without `'` `’` or `.` also finds it printed with one between two letters, and at a
word's end before the next word a `'` or an abbreviation's `.` (`loose`, search.js `loose`; text terms, `ability_hits`,
`/query_rulebook` and the website's Cards and Rulebook search): `cant` finds can't, `nme shop` N.M.E. shop,
`creatures turn` creature's turn; never a sentence's end (`other creature` does not find "other. Creature", `WORD_END`);
digits never (`05` is not 0.5); a word typed with one, and `"quoted"` terms, stay exact. After the last letter only an
abbreviation's `.` (bold **N.M.E.**, never **turn.**). With `loose(hyphen=True)` (`/query_rulebook`, app.js `bookRe`;
card search too since 2026-12-25: `auto equip`, `autoequip` find auto-equip) it also takes a `-` between two letters, and between two typed words a lone `-` with a letter
on each side (`multihit` and `multi hit` find MULTI-HIT, `negation immune` negation-immune); never a spaced or run-on
`-` (`them out` does not find "them. - Out"), never beside a digit (`15`, `1 5` never 1-5).

**Evaluation order and gotchas** (verified in code 2026-07-11; 2, 4 and 9 rewritten 2026-10-24):

1. Precedence: `|` splits BEFORE `&`, so `a & b | c` = `(a AND b) OR c`. No parentheses exist.
2. `!` is read BEFORE the condition (since 2026-10-24): `!type==creature` is every card that isn't type==creature.
   Until then it was a negated text search for "type==creature" and returned all 764 cards. `type!=creature`
   answers with an error naming the `!` form.
3. `/query_ability` lowercases the whole query, and abilities are pre-lowercased in the dataframe:
   text search is case-insensitive; so are `==`/`~` values.
4. A condition on an unknown field (`atack>3`, `serie==kirby`) answers with an error naming the valid fields (and a
   did-you-mean); so does a value the field can't compare (`hp>=x`, `total~5`). To search such text, quote it.
   Until 2026-10-24 these fell through to a text search and found 0 cards.
5. `type==creature` misses the 7 plural-"creatures" cards (section 2); use `type~creature`.
6. Numeric compares drop NaN rows, i.e. only cards that HAVE the stat participate.
7. Bare-text search runs a fuzzy pass only when no card has the text (since 2026-11-09):
   `SequenceMatcher(None, query, whole_ability).ratio() > match_ratio` (`_fuzzy_labels`, query_card.py:915), for an
   ability pasted with a typo. It compares against the ENTIRE ability, but 129 abilities are 40 characters or less, so
   when it always ran it padded short queries too (`+1 atk` also found Enfeebled's `-1 atk`; 164 of 518 common
   phrases got cards without the text). Now the results are the website's on 515 of those 518.
   Since 2026-11-11 such a reply says so ("No card has the text 'X'; N cards have a similar ability, closest first:",
   howmany "No card has 'X'; N cards have a similar ability.") and lists the cards by ratio, best first (attrs['near'],
   one text term only; OR/AND results stay "Found", A-Z).
8. `"quoted"` matches whole words: `\b` at an end that is a letter, digit or `_`, none at punctuation, so `"(2u)"`
   finds `(2U)(OYT)` and `"[fire]"` finds `[fire]` (2026-11-04; the old `(?:^|\s|$|\b)` ends missed tags written together).
9. The rulebook is NEVER returned by `/query_ability`; use `/query_rulebook` (case-insensitive words with any
   spacing over `rulebook_dff`, no DSL). Since 2026-10-29 `rulebook_dff` is the website's chapters (`db/rulebook.json`,
   `commands/rulebook.py`: the contents and chapters 1-23, index "7. Stats"), not the Photoshop pages (history in
   `MDW/Old Rules/`, not cards since 2026-10-30). It posts the matching LINES under their chapter names (`rulebook_lines`; long lines cut to SNIPPET
   around the match, the match in bold outside emoji markup), first the chapters with the most lines where the text
   starts a word (`ring`, not `during`; since 2026-11-04), then the most lines. Since 2026-11-20 a numbered timing tag
   the book never prints whole (`(2PG)`, `3cd`, `4u`; `2pg` is not (2PGT)'s) quotes its X row ((XPG), (XCD), (Y/XCD)),
   the reply saying so (`x_row`; the website's app.js `bookTag` likewise, TTS Global.lua `xTag`); a printed one
   (`(1GCD)`, `2u`) finds itself OR its row, the row's sections and lines first in each chapter ("'(1GCD)' (its row
   (XGCD), with X = 1) is on ...", so its meaning shows; the website searches both too). Since 2026-11-22 a status
   duration typed as cards print it (`2T1`, `2T`) that the book never prints as a whole word (`5T1` it does; the 2T in
   E2T is no word) finds Status Effects' `[X]T[Y]` line first, any other words beside it (`duration_rule`: '2T1
   Stuffed' is ('[X]T[Y]', 'Stuffed'); "'2T1' is not printed in the rulebook; its rule [X]T[Y] (X = 2 turns, Y = 1
   stack) and 'Stuffed' are on ..."; app.js `bookDuration` and TTS listPages likewise). Since 2026-11-20 each line is
   under its section ("**20. Creature Types · WIND**"; rulebook.json's `sections`: [start, end, title, slug] in text
   lines for each '## ' heading and titled `::: panel`, as rulebook.js groups them); a section titled the text, or whose
   title alone in it holds it, shows its first lines (OPENING, 400 characters) then its later lines holding the text,
   "…" only where lines are left out; the chapter's "# Title" line is not a line; messages are filled whole sections at
   a time. `/query` on a section's title that is no exact or renamed card (or icon) links it
   (`#/rules/<chapter id>/<slug>`), after chapters and series, a term's words under it. The ban list: its name lists all of it (its notes, then
   every group), a group's heading that group (`ban_list_part`, 2026-11-22; the website's Rulebook search keeps it in
   the results too, app.js `banHit`). A text no line holds that is exactly a card's name, printed title, alias or old
   name adds '**Enfeebled** is a debuff card: /query Enfeebled' and a Card page link (`_card_pointer`, 2026-11-22;
   never an `MDW/` or `Types/` file). An older rulebook.json (no `sections`): as before. Since 2026-11-22 a joined icon's name typed in words finds the lines showing it (`_book_at`:
   `defensive minion` [defensive_minion], `buff stack` [buffstack]; one-word icons as printed; the website's app.js
   `bookHit` likewise, marking the icon). Since 2026-11-22 an abbreviation the Abbreviations chapter defines, typed
   alone in any case (`SP`, `os`, `DEF`; read from its `X = Y` lines), finds it only as a word or its meaning's word it
   starts (DEF: Defense), never inside others (os: most, cost), the reply saying its meaning (`book_abbreviation`,
   `Whole`; app.js `bookAbbr`, whose `bookWords` reads a section's heading and first line apart); none read: as before.
   Since 2026-12-28 a term of the terms index or a spelling (`lifesteal`, `CDMG`, `true DMG`) has its words and section's
   button first when the lines shown lack its section (`_term_first`; the website's Rulebook search always, above the
   chapters: app.js `bookTerm`, terms.js `termNamed`, the same spellings as `term_words`: `tests/test_site_terms.py`).
   Since 2026-12-29 a text of two or more words that finds nothing (no ban list line, term or card's name either) quotes
   the lines holding all its words in any order (`rulebook_words_apart`; app.js `bookApart`): SMALL_WORDS (a, the, how...)
   aside, each as typed where a word starts (negate: negated), an abbreviation as `book_abbreviation` (SP, never "spent"), any
   other word of 1 or 2 letters whole, a number whole (0 not in 10) and never the list's own (`2.`,
   `1)`, `2./3.`, `8. Health 9. Defense`: `_unnumbered`, app.js `unnumbered`; else `6 items` quotes `6. The DISCARD PILE`),
   section titles no lines, no synonyms (D20): "No rulebook line has 'cooldown negated' together; 1 line of 1 rulebook chapter has all its words:".
   Both lists of small words are the same. "Did you mean" (11) only when no line has them all.
10. One result (or `limit` 1) posts as /query does since 2026-11-15 (`_post_card`: one embed, the count line above it,
    'Card page' + the website button, no ambiguity line; its name when the PNG is not in the tree).
    Two or more come as grid images since 2026-10-25 (`post_grids`, commands/card_grid.py): 20 cards per JPEG (4 x 5,
    300 px wide, numbered and named under each), one message per grid listing `**n.** [name](<site /c/<slug>/>)`, the
    count first and "Displayed ..." with the website button last. From 2026-10-21 to 2026-10-23 they were listed as
    `<name> — <url>` lines, 10 per message, then one message per card;
    `howmany:True` returns just the count; `limit` caps output (main.py:316-332).
11. A miss (no card; `/query_rulebook`: no line, the ban list too) asks "Did you mean 'piercing' (78 cards)?" with a
    website button to that search (since 2026-11-22; `respelled`, `book_respelled`, `respell`): each 4+ letter word
    nothing holds swapped for the printed word 1 edit away (Damerau; 2 at 7+ letters; a field's name stays), ties to
    the word on the most cards / printed most; only when the new search finds something; nothing replaced by itself.
    The website's Cards and Rulebook search alike (search.js `respell`, app.js `respelled`, `bookRespell`).

