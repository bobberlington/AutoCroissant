# impossibility-simulator-rules: stats-creatures-items-types

Part of `impossibility-simulator-rules`; index and scope: `../SKILL.md`.

## 4. Stats: HP, DEF, ATK, SPD

Bars show MAX values, counters beside the slot show CURRENT values (06). One marker is one unit of the real stat ("1 DEF marker is
0.5 DEF, 1 HP marker is 1 HP"); "Flip them over for stat downs" (04); "For increments of 0.5, use a marker turned to its side" (07).
The 0.5 chip is for a counter that "uses half integers" (04). "A creature's base stats are the stats printed on its card, before
any changes. Stat changes affect its current stats, not its base stats, unless an effect says it changes a base stat" (07).

| Stat | One bar | Meaning |
|---|---|---|
| HEALTH | 2 HP ("8 bars … 16 HP") | "A creature perishes when its health reaches zero" (06); at 0 "it dies and, unless it is revived on the spot, goes to the graveyard" (07) |
| DEFENSE | 0.5 DEF ("4 Bars = 2 DEF", 07) | "Subtracted from any attack damage this creature takes" (06); "they take damage = ATK-DEF" (07) |
| ATTACK | 1 ATK | damage dealt "minus DEF when attacking" (07) |
| SPEED | 1 SPD | "determines turn order and combo damage" (07) |

**MAX HP** (07): regular healing stops at MAX; raising MAX raises current HP equally and "counts as healing" (Mushroom +3.5: 16 →
19.5); lowering MAX "does not decrease their current HP, unless if their current HP would become greater than their Max HP (in
which case it is set to Max HP). If its current HP was already greater than its Max HP, the decrease lowers its current HP by the
same amount." (16 → 14, but 10 stays 10) and "does not count as damage"; two heals from one item/ability are "one instance".

**Rounding** (07): "to the nearest half in the positive direction, *after* reductions or gains" (Chilled −25% on 5 SPD: 3.75 → 4;
Enraged +25% on 5 ATK: 6.25 → 6.5). Additives first, then multiplicatives; multiplicatives add together (−25% + −50% = −75%). The
table's 120 computed cells (6 change columns x 20 base values) are exactly "nearest 0.5, halves up". "SPD can't go below 1. ATK and
DEF can't go below 0. MAX HP can't be reduced below 1 bar (2 HP)." Damage rounds up: 3.25 → 3.5 (10).

**Attacks** (10): a creature's attack action, an attack item, or an ability dealing DMG separate from ATK. "Attacks deal ATK - DEF in
damage", primary field only by default. Creatures with 0 ATK can attack. "Damage from abilities and
item effects cannot trigger counter damage as retaliation. Attacks from abilities cannot trigger counter items." COMBO DAMAGE:
attacker has "TWICE THE SPEED VALUE" of the target → x1.5; "TRIPLE" → doubled (reading these as "at least 2x / 3x" is an inference,
not chapter text). Examples: A (ATK 7, SPD 4) hits B (DEF 1, SPD 4): 7 − 1 = 6, B at 4/10. C (ATK 7, SPD 6) hits D (DEF 1, SPD 3): 6
x 1.5 = 9, D at 1/10. SNEAK ATTACK replaces a normal attack: piercing "25% of their attack stat, plus 1", same on-hit effects; "Minion
sneak attacks are only 25% of their attack stat, without the +1." Multi-hit attacks "do not count as separate attacks. Each instance
of damage cannot be reacted to on its own, only the entire attack can"; "To make 3 separate attacks, a creature must attack 3
separate times." When an ability or item attacks "multiple enemy creatures at once" the attacks go left-to-right from the attacker's
perspective and on death effects wait until "all instances of the attack are resolved"; redirections retarget to a creature of
choice, interceptions to the interceptor (leaving defense mode); inflictions on offense or defense apply before the hit and, if from
the attack itself, cannot be separately negated/reflected/redirected/intercepted; only attack actions proc "on attack" effects (10).

## 5. Creatures, minions and the Auxiliary/Creatures cards

A creature card shows type icon (top left), stars (top right), four stat bars and the ability, "only active while on the field"
(06, 11). Decks hold 2★–5★ creatures (04; stats.pkl: 297 cards, 45/103/93/56). **Prime creatures** "are the creatures that fill
the slots: every creature that isn't a minion. A card with several forms or made of multiple creatures (like Mantis Lords) is one
prime creature. Prime creatures yield points when defeated." (16)

**Minions** (15) are "small creatures that when summoned are attached onto a parent prime creature"; "For most purposes, Minions are
considered creatures":

| | Prime creature | Minion |
|---|---|---|
| Source | hand / creature decks | auxiliary minions deck, via abilities (04) |
| Own action | yes | yes |
| Can mine | yes (18) | no |
| When defeated | its stars in points, to its owner; graveyard (17) | no points; still goes to the graveyard |
| Attachment | — | always to the parent, even when moved or swapped to hand |
| Parent defeated | — | "all minions in the slot die (excluding persistent minions)" |

Offensive minions share the parent's field; protective minions (icon file `Defensive_Minion`) take the other field, pushing the parent
and its offensive minions to the secondary field; a protective one summoned after the parent acted gets no action that turn;
**persistent** minions attach to the next prime creature in the slot and, alone, "must be killed for the game to be won by the
opponent". "5 star minions cannot be targeted by minion effects." "If something just says “summon”, it means onto the creature that
the ability is from." (15)

**The `Auxiliary/Creatures/` cards** (Azamoth the Possessed Vessel, Igor Roballtowski, Mettaton EX, Mettaton NEO, Militron (No Armor),
Morpho Knight, Shadow Queen; bot type `creatures`, plural) have no rule in the book; Azamoth is only a revive example (11). The
rulebook has no name for them; their PNGs are the regular creature size.

## 6. Items, item types, N.M.E. items and shops

Items "are your main resource besides creatures"; one costs star points equal to its stars and is discarded after resolving unless
multi-use ("goes back facedown or to the hand"); the 3 facedown slots play at any time; hand↔facedown swaps only on your turn; sell on
your turn for points = stars (facedown ones at any time; never a used item, equips included); random draws use a copy of the full deck;
"You cannot use items on creatures in the hand or graveyard. You can still unequip items from creatures in the hand." (13)
Ability-summoned items come from the auxiliary items deck (04). Star points are spent on play; an invalidated item returns and refunds
(12). Item types are the top-left symbol and "cannot be manipulated" (14); repo folder in brackets, counts from card data.

| Item type | Rule | Cards |
|---|---|---|
| HEALING ("food") [Heal] | heal creatures; a machine gets half the healing (2026-12-28) | 35 |
| ATTACK [Attack] | "do damage, and count as an attack" | 16 |
| NEGATION [Negation] | "These items “Negate” something" | 5 |
| SUPPORT [Support] | "general use items with various effects" | 30 |
| COUNTER [Counter] | conditional, "can only be used reactively"; often multi-use | 9 |
| INFLICTION [Infliction] | inflict a status effect; count as an infliction | 10 |
| EQUIP [Equip] | passive effect on your creature, "Creatures do not inherit the abilities of equip items, they are only affected by them" (separate from innate abilities, and a negated creature's items are not negated: 14, 22); unequip on your turn (a negative-effect equip locks until the next global turn); returns to hand if the creature dies; stays on a creature swapped to hand; a harmless one may go on an enemy, who then owns it; effects may "Forcibly" unequip (14) | 65 |
| FRAGILE EQUIP (icon, no folder) | cannot be unequipped; discarded when the creature dies (14) | 11 by icon: 10 inside Equip's 65, 1 (Life Shroom) in Heal |
| ACTIVE [Active] | "placed in a slot" with a constant effect until destroyed, "considered on the primary field"; has HP and DEF but is not a creature: no equips, healing items or status effects; discarded at 0 HP (14). "something that hits everything on the PF hits them too. Something that hits all enemy creatures on the PF does not." (16) | 9 |
| DEPLOY [Deploy] | constant effect on a chosen slot (not "used on" that creature); cannot be attacked (14) | 3 |

The first six "by default are discarded after being played" (14; COUNTER items "tend to have multiple uses and are only discarded when
all uses have been used"); the last four "do not get discarded immediately" (14). A healing item used to deal DMG counts as an attack
item, and vice versa; effects that increase healing increase that damage (Chef Saltbaker, Toy Chica; 11). **N.M.E. items** (26) are
"not in the standard deck" and cost what the card says (05); "N.M.E." is never expanded. Items run 1★–4★ (stats.pkl: 182 PSDs).

## 10. Creature types and damage types

"Every type has a unique function, typically an immunity to a debuff" (20). Creatures = distinct stats.pkl creatures with the type (75 of 297
have none; Pandora, Kyle and Z!!!!! list their type twice in stats.pkl, so icon occurrences would give panda 26, unknown 11, girl 2); type
tokens mark "if a creature type changes" (04).

| Type | Effect | Creatures |
|---|---|---|
| MACHINE | eats food for half the healing, other effects unchanged (2026-12-28); immune to Sickness, Plague, Poison | 50 |
| WIND | swap out/in for 1 less point | 25 |
| ROCK | +1 Brick when mining | 22 |
| PANDA | immune to Stuffed, Engorged | 25 |
| FIRE | immune to Smoldering, Burning, Blazing | 27 |
| ICE | immune to Chilled, Frostbite, Frozen | 9 |
| WATER | immune to Suffocation | 18 |
| ELECTRIC | immune to Paralyzed | 15 |
| UNDEAD | immune to Sickness, Plague | 23 |
| DARK | immune to Afraid | 25 |
| LIGHT | immune to Blindness | 40 |
| DARK MATTER | immune to Corruption | 10 |
| UNKNOWN | once per game on your turn, permanently change into another type | 10 |
| GIRL | +1 point when defeated; "may only be an innate type in special cases, but may still be added to creatures through effects" | 1 |

"Multiple damage types can be applied to an instance of damage, combining their effects." (21)

| Damage type (21) | Rule |
|---|---|
| NORMAL | "DMG - DEF" |
| PIERCING | "Ignores DEF" (status DMG and sneak attacks are piercing) |
| COUNTER (CDMG) | "Dealt as retaliation to an attack, by something that deals damage when it dies, or when a card says CDMG. Immunity to CDMG stops all of it."; not an attack; bypasses abilities and protective minions; "Damage from abilities and item effects cannot trigger counter damage as retaliation" |
| LIFE STEAL | DMG after DEF is healed before the attack resolves; 100% = 1:1, 50% = 1:2, 200% = 2:1 |
| SHOCKWAVE | all other enemy targets on the primary field plus the secondary slot behind the target; not an attack |
| TRUE DAMAGE | ignores DEF; cannot be negated, redirected or reduced |
| OVERKILL | only when a card says so: carries to the next target the card names, reduced by its DEF; not an attack; other effects of the attack do not proc |
