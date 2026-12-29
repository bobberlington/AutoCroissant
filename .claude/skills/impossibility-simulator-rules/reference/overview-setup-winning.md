# impossibility-simulator-rules: overview-setup-winning

Part of `impossibility-simulator-rules`; index and scope: `../SKILL.md`.

## 1. The game in one page

- **Goal.** "Defeat all of your opponent's creatures, while making sure they don't defeat all of yours!", using
  "CREATURES and ITEMS to attack and protect" (01). The "Don't be stupid" rule is named, never stated.
- **A team holds** a starting hand of 7 creatures and 10 items, 2 points and 7 star points (03, 13).
  Three counters per team (04): **star points** (set to 7 each global turn; items cost their stars), **points** (start 2;
  gained equal to a creature's stars when it is defeated; pay abilities and the item shop), **BRICKS** (mining and 1 per
  team per global turn; buy field cards).
- **The table.** 6 slots, 3 per team, in three lanes; beside each slot HP/DEF/ATK/SPD counters and status effect
  markers, behind it a holder with one facedown item (16, 04, 03). Around it: decks sorted by stars, three shops, graveyard,
  discard pile, field card slots, auxiliary decks, markers, 0.5 chip, and for RNG the Redirection cube and Order Determinator
  (04; 08 breaks a last tie with "flip a dice, or roll a coin").
- **Flow.** Slots take turns one at a time in *pair turns*, "a slot from one team, then a slot from the opposing team",
  fastest first; once every slot has gone a **global turn** has passed: star points reset, +1 BRICK each (08). A turn gives
  the creature one **action** (attack, mine, defense mode) plus (OYT) abilities and items (09). "When a play occurs, a
  player may choose to react to it with one of their items or abilities" (12): (AAT) abilities "at any time" (11), facedown
  items "can be played at any time" (13, 04), hand items "reactively only if it's currently your turn" (12). A creature at
  0 HP dies; unless revived on the spot it is **defeated**: it goes to the graveyard and a prime creature gives ITS OWNER
  points (17). "You must immediately summon a creature into an empty slot if possible" (16; the chapter does not say where
  the creature comes from).

## 2. Setup and the constructed starting hand

| Starting hand (03) | 5★ | 4★ | 3★ | 2★ | 1★ | Total |
|---|---|---|---|---|---|---|
| Creatures | 1 | 2 | 3 | 1 | — | 7 |
| Items | — | 2 | 3 | 3 | 2 | 10 |

Each team fills its 3 slots with creatures face down and puts 3 "Facedown items" one behind each slot; creatures flip up
when everyone is ready; items are revealed only when played; only your side sees your facedown items (03).

| Shop (05) | Stock | Price | Restock |
|---|---|---|---|
| Item shop | 2 items per star level, revealed | 4x stars in points (2★ = 8) | same star level; reshuffle once per global turn for 1 point |
| Field shop | 2 field cards per star level; 1 per level revealed, the rest at the end of global turn 1 | 2x stars in BRICKS | none |
| N.M.E shop | 4 random N.M.E. items, revealed | "written on its card" | random N.M.E. item |

**Where the hand comes from.** New players draw: the table holds a "simple version of the game", creature and item
decks with the "More complex creatures and items" removed and no field cards or N.M.E. items, and "New players will draw
their creatures and items from here" (04). Also on the table (04): the DEVELOPER DECK, "a reduced version of the full deck"
of "newer or recently changed cards that require more playtesting", mixed with "Baseline" creatures "considered balanced";
"For most players you can ignore this", it is for "a more wacky experience". How a hand is built from the full decks is not
stated (Known gaps). **Constructed** is defined only in `~/Desktop/TTSCardMaker/site/Constructed Ban List.txt`: "choose
whatever cards you want out of the entire deck for your hand", "You may also only have one of each item in your hand", and
each player may pick "one 3 star or lower field card to be active in the shop at the start of the game". It bans 53 cards
(creatures 8/9/8/4 for 5★–2★, items 8/8/4 for 4★–2★, 4 in its group "Field Cards") for "creature/ability copying",
"antifun", "reliance on RNG", "too easy to build combos", "too powerful of a counter". The website's deck builder
(`site/assets/deck.js`) enforces the same counts (`HAND`), one of each card, no banned card, and an optional field card with
`FIELD_MAX_STARS = 3`; only creatures and items fill slots. List-vs-data mismatches: the deck builder's one-copy rule covers
creatures too, where the list says only "one of each item"; The Bank is an N.M.E. item (listed under Field Cards), Cave of the Past and Error Room are 4★ field cards. Names: "The Wall (By
Ech)" is Blockade.psd, printed title "The Wall By Ech"; "Leeroy Jenkins" prints as "LEEROOOOOOOOY JENKINS"; "Berserk" is "Berserk!".

## 11. Death and winning

(17) **Dying.** A friendly creature at 0 HP dies: its "On Death" effects proc (only on the field), it "loses all status effects and all of
its items are unequipped". "If something revives it on the spot (such as a Life Shroom, or an (OD) ability that revives it or switches it to
its next form), it is not defeated." **Defeat.** A creature that dies and isn't revived on the spot is defeated and goes to your graveyard.
When a prime creature is defeated, "your team gains points equal to that creature's star level, all non-persistent minions in that slot die,
and the slot is empty so a new prime creature can be placed in it". "Outside of “On Death” effects, anything that says a prime creature “dies”
means it is defeated." **Revives.** Revived by an "On Death" effect: points only when defeated; revived by other means: points kept, the revived
version awards 0; a revive resets HP, stats, abilities, charge and counters to base unless otherwise specified. **Specifics.** Multi-target
creatures pay when all targets are defeated; "A creature being “destroyed” instantly by any effect takes true damage equal to its current HP";
a creature replacing one defeated mid-turn after using an action "can't use actions, but may use an ability". GIRL gives +1 point when defeated (20);
minions give none (15). Winning = all enemy creatures defeated (01), including a lone persistent minion (15). Creatures still in hand: not
stated.

## 12. A worked turn

Assembled from the rulebook's own examples; the joins are this skill's.

1. **Global turn begins**: star points → 7; BRICKS may be paid to negate a field card (before its (BOGT) effects) or destroy it
   (18); (BOGT) abilities fire, higher SPD first (08, 11).
2. **Order** (08's example): team A, C, E against team B, D, F. A (8/10 HP, SPD 5, 3★), B (8/9, SPD 5, 5★) in lane 1; C (8/8, SPD 6, 4★), D
   (6/6, SPD 4, 4★) in lane 2; E (7/7, SPD 3, 5★), F (8/8, SPD 3, 3★) in lane 3. C is fastest, then the opposing team's fastest, B; next A,
   the fastest remaining, then the opposing team's fastest remaining, D; last E and F tie on speed and health lost, so E (stars) → "C > B >
   A > D > E > F".
3. **C, phase 1**: (BOT) effects; C's cooldowns may gain charge from here to phase 3 (09, 11).
4. **Phase 2**: the attack, using 10's own C/D pair, which is a different pair from step 2's (08's C and D print no ATK/DEF, and 08's D has
   SPD 4, so 6 is not double it: no combo damage): C (ATK 7, SPD 6) attacks D (DEF 1, SPD 3, 10/10 HP): 7 − 1 = 6, "C's speed is DOUBLE that
   of Creature D's" → x1.5 = 9, D at 1 HP.
5. **Reaction**: D's owner may answer with a facedown item or an (AAT) ability, which includes a charged (nGCD) ability (11). DEF gains resolve
   before the attack, damage items after other plays, the attack last (12); C cannot take it back (12). Had the attack defeated D when it resolved (10's D survives at 1 HP), D's owner
   would gain points equal to D's stars (08's D is 4★), its non-persistent minions would die and the slot would refill (17, 16).
6. **Phase 3**: C's (ENDT) effects, e.g. "+5 DEF until (ENDGT)" (11).
7. **Phase 4**: C's status effects proc and tick (09, 19).
8. **B, A, D, E, F** likewise; then (ENDGT) effects, +1 BRICK each, the counter ticks (08, 04); if none of a team's creatures attacked, those creatures take
   1 TRUE DAMAGE (08).
