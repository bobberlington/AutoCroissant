# impossibility-simulator-rules: answering-and-gaps

Part of `impossibility-simulator-rules`; index and scope: `../SKILL.md`.

The game's rules live only in the website's chapters, `~/Desktop/TTSCardMaker/site/rulebook/NN-slug.md` (24 files:
Contents + 23). They are the authority: quote them. This skill was checked against them at TTSCardMaker `87797b2b` and later
(2026-11-01). A citation like (08) or (ch 08) is the chapter number. The Photoshop pages are history in `MDW/Old Rules/`
(`Rulebook/` the 48 pages, `Very Old Rulebook/` the first rules). Where the chapters are silent or disagree this skill says
so under "Known gaps and ambiguities"; never fill a gap by guessing. Use the rulebook's words only (creatures, minions,
items, item types, field cards, N.M.E. items, status effects, buffs, debuffs, stars, types, abilities, timing tags, global
turn, pair turns, slots, lanes, primary/secondary field, points, star points, BRICKS, shops, starting hand, facedown items).

**Card data.** Tag and status effect counts are over the cards.json shape of 2026-10-22: 773 rows, which is 767 distinct
cards plus 6 `dup` copy rows, and 771 distinct names (`tags.py` drops the dup rows and dedupes on psd/png path + name), from
a forced sweep of TTSCardMaker `73904dbd`. Counts by kind, stars and type are `stats.pkl` PSD counts, unchanged from
2026-10-20 (cards.json adds two PNG-only cards, Stubborn Queen and Gust of Trees). Today's numbers differ by a few cards:
rerun the scripts (Provenance). Card names here are file names; the bot's parser v2 stores printed titles, which differ from
the file name for 159 cards (165 rows with the copy rows): 130 changed with this parse, 29 (the Clots, the Ingredients and
others) were already renamed in `site/Card Edits.json`. Blockade prints "The Wall By Ech". The bot and the website carry the
same tags and titles: `/query_ability (1gcd)` finds 82 cards and `(1pt)` none (in the rulebook, old tags are only in ch 23's
conversion table).

## 13. Glossary

| Term | Meaning (chapter) |
|---|---|
| Action | one per creature per turn, only (OYT): attack, mine, defense mode (09) |
| Base stats | "the stats printed on its card, before any changes" (07) |
| BRICKS / points / star points | the three counters: BRICKS buy field cards; points pay abilities and the item shop; star points play items (04) |
| Charge | turns of progress a cooldown needs; gained in phases 1-3, or during the global turn for a global cooldown (11) |
| Cooldown (XCD) | needs X turn(s) of charge; implies (OYT) (02, 11, 23) |
| Global cooldown (XGCD) | needs X turn(s) of charge; implies (AAT); charges during the global turn (02, 11, 23) |
| Y/X cooldown (Y/XCD, Y/XGCD) | starts with Y turn(s) of charge; Y can be 0 or −1 (02, 11, 23) |
| Dies / defeated | dies at 0 HP; defeated if not revived on the spot: graveyard, points, the slot empties. Outside (OD) effects, a prime creature that "dies" is defeated (17) |
| Destroyed (creature) | takes true damage equal to its current HP (17) |
| Facedown items | 3 items behind the slots, playable any time (13) |
| Field card | a card from the Field shop; not an item apart from paying star points (18). "Field item" was the old word |
| Lane | a place on the table: three lanes, a team on each side (04). Not a turn unit since pair turns |
| Multi turn ⏳ | (XCD), (Y/XCD), (XGCD), (Y/XGCD) with X of 2 or more (02) |
| Pair turn | a slot from one team, then a slot from the opposing team (08) |
| Prime creature | a creature that fills a slot: every creature that isn't a minion; a card with several forms or made of multiple creatures is one (16) |
| Primary / secondary field | front and back of a slot (16) |
| Proc / instance | trigger / one application of damage or healing (never defined) |
| Reaction | a play that resolves before what it answers (12) |
| Swap out / in | creature back to hand, another in; 2 points as its turn is about to start; cannot change turn order (08) |
| Time based 🕐 | every 🕐 tag: (XCD), (Y/XCD), (XGCD), (Y/XGCD), (BOT), (ENDT), (BOGT), (ENDGT) (02) |
| Uses (XU) | X use(s) per full charge; no (XU) = 1 (02, 11, 23) |
| Recharge, usages | the cards' words for charge and remaining uses (Michael, Energy Ritual, The Bank) |

## 14. How to answer a rules question

1. **Find the chapter.** 00 Contents, 01 Getting Started, 02 Abbreviations, 03 Setting Up, 04 Table, 05 Shops, 06 Reading Cards, 07 Stats, 08 The
   Global Turn, 09 Taking Your Turn, 10 Attacking, 11 Abilities, 12 Reactions, 13 Items, 14 Item Types, 15 Minions, 16 The Field, 17 Death, 18
   Field Cards, 19 Status Effects, 20 Creature Types, 21 Damage Types, 22 Negation, 23 Timing Tags. Sleepy Kirby marks "more technical rules" (00).
2. **Quote and cite** as (NN) or (ch NN), in the rulebook's words. If chapters disagree or the book is silent, say so and point to Known gaps.
   Status effect and type effects are card text — say so.
3. **Where the text lives.** `site/rulebook/NN-slug.md` in the card repo, written on the website; the website's Rulebook tab shows them, Card sync
   writes the bot's `db/rulebook.json` and prints `TTS/Rulebook/Rulebook.pdf`. Beside this file: `glossary.md` (every defined term and tag
   by chapter) and `data-facts.md` (the card-data counts behind this file).
4. **The bot.** `/query_rulebook search_text [limit]`: the words typed (any case; a word without its `'` or `.`, a hyphen between two letters,
   either quotes, whole icons, a timing tag's row, a status duration's `[X]T[Y]` rule, an icon's name in words, an
   abbreviation typed alone as a word), quoted by chapter and section with the ban list too (its name: all of it; a
   card's exact name with no lines points to its card, 2026-11-22), icons as emojis (details:
   impossibility-cards-reference); `search_text` is required
   by the slash command (main.py); a whitespace-only search only gets "Give a word or phrase to search the rulebook for.". `/export_rulebook`: all chapters as a
   text file. `/query_ability` searches card text (`type==debuff & stars==3`, `(1gcd)`; DSL in impossibility-cards-reference §7) in the bot's card
   data.
5. **Text players never see.** Only ch 14's `[if you find this text dont delete it]{.secret}`, which is also in `db/rulebook.json` and so in
   `/query_rulebook`. The Photoshop pages' hidden drafts stayed behind in `MDW/Old Rules/Rulebook/`.
6. **Vocabulary.** "creatures" not units, "minions" not summons, "items"/"item types" not spells or subtypes (`subtype` is only the bot's field name),
   "field cards" not field items, "pair turns" not lane turns, and likewise status effects, buffs, debuffs, stars, types, abilities, timing tags,
   global turn, starting hand.

## Rule changes from Discord

Messages marked 📖 in pending-updates (channel 1087579710428565526) are implemented in `site/rulebook` as one commit, then forwarded to
finished-updates (1091208792575844444) and deleted from pending.

## Known gaps and ambiguities

**Resolved 2026-10-30 (owner rulings, in the chapters):** NORMAL damage is DMG − DEF (the ½DEF leftover fixed) and damage types combine (21); OVERKILL
defined (21); attacks from abilities can't trigger counter items (10); revived creatures reset HP, stats, abilities, charge and counters (17); a
creature replacing one defeated after acting can't act but may use an ability (17); SPD can't go below 1, ATK and DEF not below 0, MAX HP not below 1
bar (07); two sources negating each other at once are both negated (22); conflicting debuffs: the higher star level wins (19); a creature finishes its
turn if turn order changes mid-turn, and NO STALLING (08); field cards can't be sold or targeted by items (18); a reaction chain resolves before a new
one begins (12); typos fixed: Reactions "6 stacks", Setting Up "Two 1-star items ★ ★".

**Resolved 2026-11-01 (Discord pending updates, TTSCardMaker `c3eb51a6`; `2fecc66d` for the TTS save):** pair turns replace lane turns, a lane is still a
place (08, 04); swapping out cannot change turn order (08); dying vs being defeated (17); "destroyed" = true damage equal to current HP (17); prime
creature (16) and base stats (07) defined; the cooldown tags and charge, so how a cooldown counts, (XCD) implying (OYT), (XGCD) implying (AAT), when uses
refill, the -1 of (-1/1GCD), and which tags are time based and multi turn (02, 11, 23); multi-hit attacks are one attack (10); active items sit in a slot
on the primary field (14, 16); damage from abilities and item effects cannot trigger counter damage as retaliation (10, 21); damage dealt when something
dies IS counter damage (21; owner ruling, the poll's result was lost); sneak attacks are 25% of ATK, plus 1; minions' are 25% without the +1 (10); (XU) has its own USES group (02, 23); Max HP decrease rules (07); items not on creatures in hand or graveyard (13); secondary field untargetable by
opponents (16); 5★ minions not targetable by minion effects, bare "summon" (15); no inheriting equip abilities (14); targeted for negation or field card
destruction: no (AAT) reaction with that card's effects (12, 22); field cards are not items apart from paying star points (18); actions only (OYT) (09);
Toy Chica + Chef Saltbaker (11); "field item" is now "field card" in the chapters, the ban list and the TTS save.

**Owner rulings 2026-11-01, later (now in 14, 15, 22):** minions are tied to their parent creature (the creature they are on), not their summoner, and a summoner can occasionally summon onto another creature; a defeated parent's minions die unless persistent. A creature's innate abilities and its equip's are separate (Sword of Aeons grants lifesteal; the creature has none innately), and negating a creature does not negate its equipped items.

**Owner rulings 2026-12-28 (all 75 questions of `docs/Finished/session-2026-12-28/rules-questions.md` answered; in the chapters):** the card beats the book (06).
04 costs can't take you below 0, stealing can; opposing slot = same lane, other side. 05 a stolen shop item is restocked. 07 four numbers are bars, comparing stats
compares bars, paid or stolen HP isn't damage, a DEF marker is 0.5, a stat change with no end lasts until defeated or revived. 08 a "turn" on a card is its creature's
(field card: global); SP set to 7 before (BOGT); hand creatures keep everything; "can't swap out" can't be forced. 09 a summoned creature gets its action;
controlling a turn; reacting in phase 3. 10 0 ATK can attack; on-hit effect defined; "cannot be targeted" = can't be declared as a target, but what hits everything still hits it; intercept only what is aimed at
your team. 11 (OFS)/(BOGT) once; until (ENDT) = the affected creature's own turn; copied = stolen; a Life Shroom revives the current form. 12 only damage waits for
the end of a chain. 13 known item, multi-use items cost SP each use. 14 negative effect; an active item protects only if it says so. 15 resummon. 16 friendly, "on
the field", both sides unless "enemies". 17 kill = defeat; dead = in either graveyard; changing form keeps everything. 18, 22 field cards: global turns, negation
before (BOGT), a replaced one to its owner's hand. 19 cleanse = all stacks, new immunity cleanses, Frozen by upgrade 1 turn. 20 machines eat at half, girl = when
defeated. 21 true damage beats immunity, lifesteal without overkill. 22 negated items go back where they were before being played (a fragile equip in effect stays on the creature without its effects); "cannot be negated" still falls to
true negation; only the damage negated = the rest happens.

The same evening, on gaps: to win, the creatures in the hand must be defeated too, and both last creatures at once is a draw (01); 0 BRICKS at the start, no hand
limit (03); a speed tie looks at the slot's fastest creature: its health lost, its stars (08); combo damage is for all attack actions, sneak attacks too, not for
ability or item damage (10); a fragile equip negated while equipped stays on without its effects (22).

Tensions left in the text:
- Prime creature (16) and base stats (07) are our wording from Discord discussion, no official text.
- Ch 12's pictures show old card text (§3).

Undefined: "proc", "instance", "reactively", "innate type"; "N.M.E."; the "Don't be stupid" rule.

Silent: how a hand is built from the full or developer/baseline decks (new players draw from the simple-version decks, 04); summoning from hand
except to fill an empty slot; unspent star points (implied lost); "5+ star creatures" vs decks topping out at 5★; COUNTER as item type (14) vs damage type (21); the
`Auxiliary/Creatures/` cards; status effects are defined only on cards (the book names ~22 of 64).
