# impossibility-simulator-rules: abilities-field-status

Part of `impossibility-simulator-rules`; index and scope: `../SKILL.md`.

## 7. Abilities, reactions, negation, and how ability text reads

An ability is "the main chunk of text at the bottom half of a creature"; when it can be used is "defined by abbreviations" (11), the
tags of §3. Chapter examples: "(1CD) Summon a Mini Bee.", "(1GCD)(2U) Heal a creature by 2 HP.", "(AAT)(3PG) Spend 7 points to deal 10
piercing damage.", "(ENDT) +5 DEF until (ENDGT)", "(OFS) Summon a Koopa.", "(WOF) Friendly creatures gain +1 DEF." (11). Points pay
ability costs (04). Stolen/swapped abilities "start as brand new per creature"; damage-counting abilities ignore overkill (11).

Reading card text: a type icon in the text IS the type (stored as `[fire]`, rendered as an icon or emoji); "X" is "a variable that can
represent any number" (02); "5T1 Poison" = 5 turns of 1 stack (19); "(Action)" marks an ability costing the action (36 uses in 28
cards, 37 in 29 counting one "(action)"; 23, a grey badge since 2026-10-22); PF = primary field, CDMG = counter damage (02).

**Reactions** (12): "When a play occurs, a player may choose to react to it with one of their items or abilities … the reaction
happens before whatever you reacted to." Nothing resolves until plays stop; then reverse order (4>3>2>1), except "anything that deals
damage resolves *last*" (Pebble 5 DMG → 6 Hardened "giving it 3 defense" → Bomb 7 DMG → Metal Shield resolves 4>2>3>1) and the original
play "will always be resolved at the very end" (5>4>2>3>1). Example: Mighty Pebble (5 DMG); Toy Bonnie reacts with 6 Hardened (+3 DEF)
and takes 2. A reaction that kills the target first refunds the attacker's item/action/ability; NO TAKE BACKS once reacted to; hand items
only on your turn, equips may be reactively moved on your turn, no shopping; a chain resolves before a new one begins. "If something is
targeted for negation (or destruction, in the case of field cards), its owner cannot reactively activate any (AAT) effects on that card."
(12, 22)

**Negation** (22): a negated attack "does not happen", action not refunded. A negated creature "is unable to use any of its own abilities
(unless otherwise stated), but may still use the abilities of any equipped items or minions, and can still use actions"; cooldowns keep
gaining charge; things already summoned remain; two sources negating each other at once are both negated. "5+ star creatures are immune
to negation"; True Negation beats that; True Negation Immunity beats even that — (OFS) abilities and "upon being negated" effects have
it. A negated item returns where it was, star points not regained, unsellable while negated; negated equip/active/deploy items too
(the facedown slot if played from there, otherwise the hand).

## 8. The field and field cards

Each slot splits into a PRIMARY FIELD, "the only field opponents can target by default, and the only field creatures can act in"
("everything on the PF" and "all creatures on the PF" = both sides; "enemies" = the other side only), and a SECONDARY FIELD that exists only when a protective minion or protective active
item pushes a creature back: "By default this field cannot be targeted by opponents", abilities but no actions; it comes forward when no
protective minions or protective active items are left in the primary field; the parent may swap fields with its protective minions once
per turn if no action was used in the slot (16). All protectors share one field; minions summoned by minions attach to the slot's prime
creature (16). Each slot with creatures "takes one turn during each global turn" (16).

**Field cards** (18) "have a constant effect". Bought with BRICKS (2x stars), playable at once for free, may return to hand and be replayed
for star points = stars; 1 in play per team; "cannot be sold, and items cannot be used on them". "Outside of using star points to play them
from the hand, field cards do not behave like items in any way. Anything meant for items cannot be used for field cards (such as Stopwatch
or facedown slots)." Counter-play at the start of the global turn or on your turn: 1x stars in BRICKS negates it until the end of the global
turn (not the global turn it was played, not 2 global turns in a row; at the start it comes before its (BOGT) effects); 3x destroys it (also on 22). Data: 50 field cards, 1★–4★.

## 9. Status effects

"A status effect, is either a buff or debuff" (19). DMG/heal effects proc "in phase 4, after (ENDT) effects", others immediately; durations
count down in phase 4 (19, 09); status DMG is piercing, not an attack, one instance per unique stack ("5 stacks of Poison is one instance of
5 damage"); the owner orders them in phase 4; conflicting debuffs: "the highest star level takes precedence"; a creature that "started the
global turn with a status effect" whose global turn "ends without the creature having ended its turn" has the effect tick at the end of the
global turn, "even if the creature is in hand" (19). A creature that dies "loses all status effects" (17). **Standard** (icons
`buff`/`debuff`): one instance per creature; **stacking** (`buffstack`/`debuffstack`): any number; stack/upgrade/reapply → longest duration;
**upgradable** (`debuffupgrade`): Smoldering+Smoldering → Burning, +Burning → Blazing; Chilled+Chilled → Frostbite, +Frostbite → 1 turn of
Frozen; Sickness+Sickness → Plague; Frozen/Blazing/Plague block the prior debuffs except to refresh the duration, and only an upgrade
refreshes it ("need to upgrade to refresh duration", 19). Debuffs carry 1★–4★ (the undefined "tier"); buffs have no stars. Effects below are
the 64 status effect cards' own text (card data, not rulebook); (k) stacking, (u) upgradable, unmarked standard; "not X" = "can't affect [X]".

- **Buffs (12):** Diligent Watch inflictor gains +3 ATK when this creature dies; Empowered (k) +1 ATK; Enraged (k)
  +25% ATK; Hardened (k) +0.5 DEF; Hyper (k) +25% SPD; Inspired (k) +1 Action; Marked For Life (k) −25% DMG taken; Peppy (k)
  +1 SPD; Regen (k) heal 1 HP; Reinforced (k) +50% DEF; Thickened (k) +1 MAX HP; Vigor (k) +25% MAX HP.
- **1★ debuffs (12):** Blindness attacks hit a random enemy, not light; Burdened (k) −1 SPD; Burning (u) 3 DMG, not
  fire; Disgusted cannot consume healing items; Enfeebled (k) −1 ATK; Poison (k) 1 DMG, not machine; Sickness (u)
  −0.5 DEF −1 ATK −1 SPD, not undead/machine; Smeckeldorfed (k) 1 DMG; Smoldering (u) 2 DMG, not fire; Softened (k)
  −0.5 DEF; Stuffed (k) −1 SPD, not panda; Thinned (k) −1 MAX HP.
- **2★ (16):** Afraid −2 ATK −2 SPD, not dark; Blazing 4 DMG, not fire; Chained (k) −25% SPD; Chilled (u) −25% SPD,
  not ice; Confusion attacks hit random creatures, actions must attack; Edible (k) attackers gain +25% lifesteal, max
  4; Empty (k) −25% MAX HP; Engorged (k) −25% SPD, not panda; Exposed (k) −25% DEF; Frostbite (u) 2 DMG −25% SPD, not ice;
  Glued can't swap out; Loony (k) −25% ATK; Paralyzed −50% SPD, not electric; Plague −1 DEF −1 ATK −2 SPD, not
  machine/undead; Restrained (k) (BOT) −1 Action; Spirit Flame 2 DMG −1 DEF.
- **3★ (14):** Become Back Money (k) attackers gain 1 point; Cheap gives 1 point on death; Corrupted Blood moves
  to attacker/attacked, (BOT) 4 DMG; Corruption not darkmatter, 4 DMG when its ability resolves differently than if
  negated, (1GCD); Cursed Inferno 3 DMG, indefinite; Disarmed equips have no effect; Frozen no actions, can't
  switch out, not ice; Hexed at 3 Hexed creatures it cleanses and they take 2X DMG until their next turn ends, 2 DMG
  if in hand; Imprisoned no actions, can't switch out; Insane can't switch out, all actions hit a random friendly
  creature; Pessimism (k) −1 HP from healing; Resentful Glare take 3 DMG when damaging an enemy; Shell Shock −1 DEF
  +1 ATK, 50% to hit one slot clockwise; Suffocation (k) 1 DMG, not water.
- **4★ (10):** Condemned destroyed when it expires; Contracted "No effect. Lasts until the creature exits the field.";
  Curse (k) (BOGT) lose 1 SP; Despair −3 ATK −0.5 DEF −3 SPD; Frozen In Time no actions, swaps, items, equips,
  ability or healing; Hemorrhaging (k) 0.5 true DMG; Infected +2 ATK, negated; Marked For Death (k) +25% DMG taken;
  Recursion (BOT) double all stackable buffs/debuffs; Withering (BOT) 2 DMG −0.5 DEF −1 ATK −1 SPD.

Spelling drift: chapter "Regeneration" vs cards "Regen" ("Smouldering" became "Smoldering" on 2026-11-22, owner; the
picture status-panda.webp still shows the old card, owner: leave it).
