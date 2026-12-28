# autocroissant-diagnostics-and-tooling: gap-trace

Part of `autocroissant-diagnostics-and-tooling`; index and scope: `../SKILL.md`.

## 3. gap_trace.py — why a [type] landed where it did

**Purpose**: trace the type-injection pipeline (the project's hardest recurring problem) step by
step: raw text layers, their join, gaps, below-midline icon bboxes, the prune and span decisions, the
gap-vs-type count, and the final injected text. It re-drives the REAL `PSDParser` methods
(`title_layers`, `_process_layer`, `_rows`, `_labels`, `_join_parts`, `_sort_by_position`, `_prune_type_bboxes`,
`_in_span`, `_process_abilities`) — only the orchestration mirrors `PSDParser._extract_from_layers` and
`_process_abilities`. A last `DRIFT:` line says when `[6]` differs from `parser.parse()`'s ability (the mirror is stale).

**Invocation** (no card injects from an icon layer on 2026-11-12: every inline type is a font token, Nebulous
Precipice's `[darkmatter]` too; Twin Emperors shows the join of several Ability layers):

```bash
$P .claude/skills/autocroissant-diagnostics-and-tooling/scripts/gap_trace.py \
  "$HOME/Desktop/TTSCardMaker/Creatures/World Of Warcraft/4 Stars/Twin_Emperors.psd"
```

**Annotated output** (Twin Emperors, measured 2026-11-12 at TTSCardMaker 47815232 with `~/.venvs/ac-py314-fork`):

```
PSD 1200x2400; TYPE_REGION_RATIO=0.5 -> card_mid_y=1200   <- the real imported constant
relative path: Creatures/World Of Warcraft/4 Stars/Twin_Emperors.psd

[1] creature-types collected ABOVE midline: []
        ^- these go to card.types; they are NOT injection candidates

[2] ability text layers found: 5
    at (x=117, y=1758..1890): 'This is 2 entities that share HP.\nIf both attack the same creature, heal 2 HP.\n'
    at (x=18, y=1951..1997): "Vek'nilash:\n"
    at (x=231, y=1958..2110): '            Immune to 3 star and below debuffs.\n(2CD) Attacks inflict 3T3 Softened.\n'
    at (x=159, y=2157..2206): "Vek'lor:\n"
    at (x=364, y=2165..2203): 'Attacks inflict 2T1 Enfeebled.\n'
        ^- raw text + span (top..bottom) of each Ability layer, pre-cleanup

[3] joined ability text with gaps marked (3+ spaces = injection slots):
This is 2 entities that share HP.
If both attack the same creature, heal 2 HP.
Vek'nilash: Immune to 3 star and below debuffs.
(2CD) Attacks inflict 3T3 Softened.
Vek'lor: Attacks inflict 2T1 Enfeebled.
        ^- joined as the parser joins them: a one-line layer with another after it in its row is that one's
           label (_labels); a layer starting in lowercase continues the line before (_join_parts: Bulborb Larva).
           Every run of 3+ spaces becomes <GAP:n> (n literal spaces). No <GAP> where you expect one => the
           text layer lacks 3+ spaces there.

[4] type icons BELOW midline (candidate inline types): 0
    kept after prune: []   dropped: []
    in an Ability layer's span (+-80 px): []   dropped: []
        ^- with icons: a "prune threshold = max(last_y//3=..., card_mid_y=...)" line; icons with y above it
           are dropped as "too high to be inline". Then the span step (below).

[5] gap count = 0 vs kept types = 0   (match)
        ^- MISMATCH here is the classic wrong-injection signature: more types than
           gaps => leftovers get APPENDED to the last line; more gaps than types
           => some gaps stay as raw runs of spaces.

[6] FINAL ability text after injection + punctuation cleanup:
========================================
This is 2 entities that share HP.
If both attack the same creature, heal 2 HP.
Vek'nilash: Immune to 3 star and below debuffs.
(2CD) Attacks inflict 3T3 Softened.
Vek'lor: Attacks inflict 2T1 Enfeebled.
========================================
```

Before 2026-11-12 the trace joined the layers by position alone: Twin Emperors' `[3]` showed `Vek'nilash:` and
`Vek'lor:` on lines of their own and `<GAP:12>` before "Immune" (`[5]` a false MISMATCH, 1 vs 0), Bulborb Larva's
continued line split in two, and Tomato's `[1]` read `['food', 'food']` (its card-sized 'Food' frame; the parser
reads `['food']`). Layout gaps with no icon (Michael's Blessing's arrows, Warcraftian Hunter's pet list, Pile Of
Swords' "Uses: ∞") show `[5]` MISMATCH with 0 types: the gaps stay as spaces, as stored. The Lich King is the token
case: `[2]` one layer reading "... Minions inherit [undead].", `[3]` no GAP, `[4]` 0 icons, `[5]` 0 vs 0 (match).

Since 2026-11-09 `[2]` prints each layer's span (`y=top..bottom`) and `[4]` adds the span step (`_in_span`): an icon
more than `ICON_SPAN_PAD` (80 px) above or below every Ability layer is dropped before injection. Tainted Lazarus
(TTSCardMaker ea2fee7b; the only card with a below-midline icon image then) shows `[2]` y=912..1199 and
y=1255..1382, `[4]` undead at (x=1006, y=2242), kept after prune ['undead'], in span [] dropped ['undead'] (its
creature 2's header icon), `[5]` 0 vs 0 (match); before, `[5]` was a MISMATCH and `[6]` ended "Afraid. [undead]".

**Interpretation guide, section by section**:

| Section | What to check |
|---|---|
| header | `card_mid_y` — is the icon you care about really below it? (compare bboxes from dump_psd_layers) |
| [1] | Types that ended up as creature types instead of inline candidates. An icon "missing" from injection is often sitting above the midline. |
| [2] | Multiple text layers? `_rows` orders them top-to-bottom, then left-to-right with 40px row grouping — a mis-ordered join scrambles which line each gap is on. |
| [3] | The `<GAP:n>` markers are the injection slots, per line. Whitespace is load-bearing: never "clean up" multiple spaces in card text (incident 3bbaa2b). |
| [4] | The prune step. An icon dropped here (listed under `dropped:`) was judged too high; an icon kept that shouldn't be usually means the PSD has a stray icon layer below midline. Then the span step: an icon outside every Ability layer's span (80 px margin) is dropped too. |
| [5] | The count comparison. `(match)` is what you want. On MISMATCH the script prints an explicit warning that leftovers append to the last line. |
| [6] | Byte-exact final text — compare against the stored entry (`inspect_card_data.py "Name"`). A `DRIFT:` line after it: the script no longer mirrors the parser; trust parse_one.py and update gap_trace.py. |

**MAINTENANCE NOTE** (from the script's docstring — keep it true): the extraction loop mirrors
`PSDParser._extract_from_layers` (grep below): effect layers
(`EFFECT_LAYER_TAG`, " FX: ") set aside (hidden Ability layers read last until 2026-11-12, when the parser stopped
reading them), the parser's `title_layers`, a header list and the PSD passed to `_process_layer` (2026-11-12), with
`stars_from_psd()` (the mirror gained the effect-layer skip, `RULEBOOK_DIR` and that on 2026-10-23, the rule-page skip and `RULEBOOK_DIR` removed 2026-11-04; before,
it fed "Ability FX: ..." pixel layers to `_process_layer` and hardcoded the folders). If that method changes shape,
update gap_trace to match; the one-line check is to compare against that method's body.

**Failure modes**: needs the clone at `~/Desktop/TTSCardMaker`; same
relative-path caveat as parse_one (no explicit warning branch here — a PSD outside the clone
just classifies from a `../...`-style path, i.e. garbage; keep inputs inside the clone).

**Questions it answers**: Which gap got which type and why? Why was an icon pruned? Why did a
type append to the last line? Is the failure in the text (gaps), the icons (position), or the
counts (mismatch)?

---
