# impossibility-simulator-rules: timing-tags

Part of `impossibility-simulator-rules`; index and scope: `../SKILL.md`.

## 3. Turn structure and every timing tag

**Global turn.** "When every slot has taken its turn once, that is called a GLOBAL TURN. When the global turn resets,
each team is set to 7 Star points. At the end of each GLOBAL TURN, each team gains 1 BRICK" (08). The counter starts at 1 and
"ticks up by 1 once every filled slot on the field has taken a turn" (04). A dead slot is skipped "but count time as if that
slot had gone" (16).

**Turn order** (08): "Turns are taken in *pair turns*: a slot from one team, then a slot from the opposing team." The fastest
creature goes first, then the opposing team's fastest; then the next fastest, then the opposing team's next fastest; then the
fastest remaining, then the opposing team's fastest remaining. "Only the PRIMARY FIELD counts. A slot's speed is its fastest
creature's." Ties: the slot with the least HEALTH LOST (MAX − CURRENT); then the highest STAR LEVEL; then RNG. "MOST SPEED >
LEAST HEALTH LOST > HIGHEST STAR LEVEL > RNG" (worked in §12). A lane is still a place on the table (04), not a turn. (AAT)
speed changes and facedown items may change which slot goes next. As a slot's turn is about to start its creature may swap
out for 2 points, 1 less if WIND (20): "This cannot change turn order." A creature in the middle of its turn when the order
changes finishes it. **No stalling:** "During a full global turn, if none of a team's creatures attack, those creatures take 1
TRUE DAMAGE at the end of the global turn" (08).

| Phase (09) | What happens |
|---|---|
| 1 | The slot's turn begins; (BOT) effects |
| 2 (main) | (OYT) abilities; items from hand; swap facedowns to/from hand; shops and item-shop shuffle; actions; swap primary/secondary fields if no action used yet |
| 3 | (ENDT) effects; nothing from phase 2 any more |
| 4 | Turn over; status effects deal damage/heal, durations tick down 1 (also 19) |

**The action**: one per creature per turn, "Actions can only be used (OYT)": ATTACK any creature on the field (§4), MINE
(BRICKS = stars; prime creatures only, "Minions cannot mine", 15, 18) or DEFENSE MODE (DEF doubled until its next turn begins;
card turned 90°) (09). Every minion and parent creature in the primary field "may use their actions", in whatever order the
player chooses (15).

**Timing tags** (02, 11, 23). "X" "can represent any number"; cards print the number. 🕐 = "time based", ⏳ = "multi turn" (below).
Counts = distinct cards before the 2026-10-21 tag update (stats.pkl PICKLE 56b43b9; every tag: 606 uses in 352 of 767 cards, 625 uses in 352 after it) for the unchanged tags; the families' counts
are in the table after this one.

| Tag | Rule | Cards |
|---|---|---|
| (OYT) | On your turn: wait "until the creature with this ability's turn" (11) | 42 |
| (AAT) | At any time; usable reactively (11) | 13 |
| (XCD) 🕐 | Cooldown: needs X turn(s) of charge; implies (OYT); "the most common ability type" (02, 11) | below |
| (Y/XCD) 🕐 | The same, starting with Y turn(s) of charge; Y "can also be 0 or −1" (02, 11, 23) | below |
| (XGCD) 🕐 | Global cooldown: needs X turn(s) of charge; implies (AAT); gains charge "at any point during the global turn" (02, 11) | below |
| (Y/XGCD) 🕐 | The same, starting with Y turn(s) of charge (02, 23) | below |
| (XU) | "X use(s) per full charge" (02, 23) | below |
| (XPG) | X time(s) per game, "ever"; always also (AAT) or (OYT) (02, 11) | (1PG) 30, (2PG) 4, (3PG) 3, (XPG) 2 |
| (BOT) 🕐 forced | Beginning of turn, "before it does anything else" (11); phase 1 | 24 |
| (ENDT) 🕐 forced | End of turn, "after everything else it can do" (11); phase 3 | 26 |
| (BOGT) 🕐 forced | Beginning of global turn, "before anything else in the global turn" (11) | 39 |
| (ENDGT) 🕐 forced | End of global turn (02; 11 shows it inside an example) | 37 |
| (OFS) forced | On first summon from the hand; cannot be negated or true negated; counts as (1PG) (11) | 34 |
| (OS) forced | On summon, every time (11) | 8 |
| (OD) forced | On death, forced (11); "does not apply to creatures not on the field" (17) | 23 |
| (WOF) forced | While on field: passives, most "in constant effect (WOF)"; "“(WOF)” is often only included when the ability affects other creatures as to signify that it goes away when the creature exits the field" (11). A (WOF) line can carry a cooldown: Michael "(WOF) Discarded items may be bought for 3/4 shop price (1CD)." | 20 |
| (Action) | "Costs the creature's action" (23); a grey badge | §7 |

**Charge** (11). "***X*** is how many turns of charge the ability needs to be used (it can't go over ***X***). Abilities start
with no charge. 1 turn of charge is gained at any point during phases 1-3 of the creature's turn, if the ability hasn't gained
charge yet that turn and hasn't been fully charged at any point during that turn." So (1CD) may be used once on each turn the
creature takes. (XGCD) "gains charge at any point during the global turn, under the same conditions". (2CD): "on its second
turn, and every 2 turns after that. (Turns 4, 6, etc.)". (1/2CD): "starts with 1 of 2 turns of charge, so it may be summoned on
the first turn, then every 2 turns after. (Turns 3, 5, etc.)". **Uses:** "(XU) is how many uses the ability has when charged. If
even one use is spent the ability can gain charge again; charged again without spending every use, it only goes back up to
***X*** uses. No (XU): 1 use per full charge." **Saved and paused:** "If you forget to use your time based ability, it's saved so
you can use it on the next turn, but its cooldown doesn't reset until it's used"; abilities "do not count time passing while in
the hand" (11); "Cooldown abilities such as (2CD) still gain charge even while they are negated" (22); a lost and regained
stolen or swapped ability "gains 1 turn of charge" (11); a revive resets charge (17).

**Time based, multi turn** (02). "Abilities marked with 🕐 are considered "time based". Time based abilities with a cooldown
become usable again once they are fully charged." "⏳ (XCD), (Y/XCD), (XGCD) and (Y/XGCD) abilities with ***X*** of 2 or more are
considered "multi turn" abilities." Forced tags are "non-optional and assumed to happen automatically" (11). "You may react to
time based [such as (BOGT)] effects with any (AAT) effects or facedown items" (12); nothing is stated for (OFS)/(OS)/(OD), and
(OFS) abilities have true negation immunity (22).

**The ring** (23, "Reading the ring", 2026-11-04). A cooldown badge's left end is a ring, on the cards, the website
and in the book: a segment per turn of charge the ability needs, zero at the top; green clockwise the charge it starts
with, red counter-clockwise a start below zero (past a whole ring, thin red rings inside, up to two), hollow the charge
to come, dashed for X. The number in the middle is the turns until its first full charge: green when fully charged on
the ability's first turn, red below zero, else light grey. It adds no rule; how it is drawn: ttscardmaker-companion.

**Old tags.** Ch 23's OLD SYSTEM table is their only place in the rulebook, and on no card since 2026-10-21. The team
replaced them on every card: TTSCardMaker `df02b3b6` "cooldowns (2)" (50 PSDs), `09131c67` "(3)" (49), `1b4f36a0` "(4)" (50) and
`7cb4c867` "(5)" (29), all by Zomoroko on 2026-10-21, 178 PSDs with their PNGs (no "(1)" exists): 141 creatures, 17 items, 14
field cards, 4 N.M.E. items and 2 aux items (no status effect card); 172 changed tags only, 6 also wording (data-facts §4).
Counts below = uses / cards in the parsed ability text (fresh sweep of `73904dbd`, 2026-10-22; `tags.py`).

| Family | Meaning (23) | On the cards (uses / cards) | Replaced, per PSD |
|---|---|---|---|
| (nCD) | needs n turn(s) of charge | (1CD) 101/88, (2CD) 55/55, (3CD) 2/2, (XCD) 1/1 | (1PT) → (1CD); (EnT) → (nCD): (E2T) → (2CD), (E3T) → (3CD), (EXT) → (XCD) |
| (a/bCD) | starts with a of b turns of charge | (1/2CD) 15/15 | (FTE2T) → (1/2CD) |
| (nGCD) | global; needs n turn(s) of charge | (1GCD) 94/82, (2GCD) 11/11, (XGCD) 1/1 | (1PGT) → (1GCD); (E2GT) → (2GCD), (EXGT) → (XGCD) |
| (a/bGCD) | global; starts with a of b turns of charge | (-1/1GCD) 1/1 (The Temple of Ahn'Qiraj, as (-1/1GCD)(OYT)); (1/2GCD) on no card | (-1/1CD) ("1PT except first turn" in 23); FGTE2GT → (1/2GCD) in 23 |
| (nU) | n use(s) per full charge | (2U) 18/17, (3U) 2/2, (4U) 2/2, (XU) 2/1 | the n of an (nPT)/(nPGT) with n ≥ 2: (2PT) → (1CD)(2U); (2PGT), (3PGT), (4PGT) → (1GCD) with (2U), (3U), (4U); (XPT)/(XPGT) → (1CD)/(1GCD) with (XU) (Michael's Blessing) |

Unchanged by the update: (AAT), (BOT), (ENDT), (BOGT), (ENDGT), (OFS), (OS), (OD), (WOF) and (nPG) (cards only: (1PG) 32/30, (2PG)
4/4, (3PG) 3/3, (XPG) 2/2); (OYT) went from 38 to 42 cards because the 4 cards that moved to a global cooldown gained it. 218
cards carry a new tag: 173 had only old tags, 45 already had one of the former undefined tags. The tag sets of 214 follow the
last column exactly; 4 also moved from turns to global turns and gained (OYT): Water Totem (1CD) → (1GCD)(OYT), The Gates of
Ahn'Qiraj (2CD) → (2GCD)(OYT), Crock Pot (1PT) → (1GCD)(OYT), The Temple of Ahn'Qiraj (-1/1CD) → (-1/1GCD)(OYT). The Bank (N.M.E.,
`7cb4c867`) lost its only cooldown-family tag: its line "Will store individual uses of a multi-use (XPT) abilities." was deleted,
and its cooldown line now reads "Cooldowns of stored actions/abilities recharge as if they were used." It keeps (ENDGT), so it is
not among the 218. Website tooltips are ch 23's meanings (`build_site.py` `tag_meanings`, `site/assets/text.js`):
(1/2CD) "Cooldown: starts with 1 of 2 turns of charge", (2CD) "Cooldown: needs 2 turns of charge", (2U) "2 uses per full charge".

**Old card text in the pictures.** Ch 12's pictures still show Toy Bonnie as "(OPGT) Inflict up to 6 stacks of Softened for 1 turn
..." (an O, not a 1; the card has read (1GCD) since before the update) and Whispy Woods as "(OPT) You can spend 2 points ..." (today
"(1CD)(2 points) ..."). (OPGT) and (OPT) belong to neither system; "(OPT)" otherwise survives only in a hidden `old` layer of
Bobberlington and Michael.

**What the cards show (card evidence; the chapters now state the rules).** Measured on the fresh parse (`lines.py`). Verbatim
texts and the per-line mapping: `data-facts.md` §4.
- **Turn vs global, (OYT) and (AAT).** (nCD) and (a/bCD) never share a line with (OYT) or (AAT). Global cooldowns share a line
  with (OYT) on 10 lines (8 start with both, e.g. "(1GCD)(OYT)", "(1GCD)(4U)(OYT)", "(-1/1GCD)(OYT)"; plus Jetpack's mid-sentence
  "(OYT)" and a Michael's Blessing row), never with (AAT). Exactly the 4 turn tags that became global cooldowns gained (OYT).
- **Uses.** (nU) comes right after (1CD) or (1GCD) on all 22 cards that carry it, never after (2CD) or longer. Line order is
  cooldown, uses, then cost or (OYT): "(1CD)(2U)(1.5 points)", "(1GCD)(4U)(OYT)", "(1CD)(3U)(2 points)". Supreme Jeh'Oul: "this
  ability becomes and stays (1CD)(2U)". Items still write uses in words ("3 uses:", "Uses: ∞"): those are multi-use items (13,
  14), not the (nU) tag.
- **(a/bCD).** (1/2CD) is on 15 creatures, 14 from (FTE2T) (Chris & Jordi had it already). 8 pair it with a (2CD) ability (Chris
  & Jordi, Daroach, Dark Daroach, Doctor Zomboss, Koops, The Abyss Watchers, Vivian, Yoshi Kid): ch 11's pair, "This ability
  happens on turns where the above doesn't".
- **Michael's Blessing** (N.M.E., 5★): "(OYT) -> (1GCD) / (BOT)/(ENDT) -> (1GCD) / (BOGT)/(ENDGT) -> (1GCD) / (XCD) -> (XGCD) /
  (1CD)(XU) -> (1GCD)(XU)". Its old last rows, "(XPT) -> (XPGT)" and "(EXT) -> (EXGT)", were in the other order, so (XPT) became
  (1CD)(XU) and (EXT) became (XCD).
- **Time Riddle** (4★ equip, banned in constructed): "Doubles all time-based and (XPG) ability usage, for example: (2CD) -> (1CD)
  / (1CD) -> (1CD)(2U) / (1PG) -> (2PG) / (1GCD) -> (1GCD)(2U)".
- **Recharge words.** Energy Ritual "fully recharges and restores all usages of all time-based and (XPG) abilities"; Michael
  "(2GCD) Recharge 1 turn of charge to another creature's ability" (was "(E2GT) Refresh another creature's ability usage as though
  another turn has passed"). Older text with the same idea: Cave Of The Past "All 🕐time-based effects and abilities do not
  refresh."; Hot Spring "refresh its own ability as if another turn has passed".
- **Tags mid-line.** 12 lines outside the two conversion tables carry a cooldown tag after other text: after a form or condition
  label (Warcraftian Druid "Bear: +1 DEF, (1GCD) Intercept ...", Pix, Yin Yarn, OMORI, Niko, Waddle Dee) or at a sentence's end
  (Corruption "Can only activate (1GCD).", Spice, Michael, Supreme Jeh'Oul). A tag at a sentence's end limits that clause (reading).

**Simultaneous effects** (11): higher-SPD creature first, then the higher-cumulative-SPD team's active items, then field cards;
ties use turn-order tie-breakers; the owner orders same-side conflicts; both teams setting one value "remains random";
simultaneous HP-setting revives add up (to Max); directly conflicting effects: the player chooses.
