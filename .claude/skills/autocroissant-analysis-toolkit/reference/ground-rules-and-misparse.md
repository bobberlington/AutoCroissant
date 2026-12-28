# autocroissant-analysis-toolkit: ground-rules-and-misparse

Part of `autocroissant-analysis-toolkit`; index and scope: `../SKILL.md`.

Date-stamped 2026-07-11; Recipe 1's worked example, Recipe 4's table and the line numbers re-measured 2026-10-23 (main
2ada357). All commands assume cwd = repo root `/Users/michaelsrouji/Desktop/AutoCroissant`. The PSD-reading scripts need
psd-tools and pandas: run them with `~/.venvs/ac-py314-fork/bin/python` (the Mac's plain `python3` lacks both).

This skill is the project's method book: how to turn "this looks wrong" into a mechanism you can
defend. The house evidence bar (owned by autocroissant-research-methodology): **one mechanism must
explain ALL observations, including the negative ones, and your hypothesis should predict numbers
BEFORE you run the measurement.** Every recipe below follows that bar and ends with a worked example
that was actually executed against this repo on 2026-07-11 — the outputs shown are real, not
illustrative.

Why this matters here specifically: this repo has NO CI and only an offline pytest suite (`tests/`), the card data is a
build output on TTSCardMaker's `data` branch (this repo's committed pickles until 2026-10-25, still in its history),
and history contains commits whose messages are jokes ("am forehead") and commits whose messages
look routine but ballooned the database ("PICKLE"). Pattern-matching on names, messages, or vibes
has burned this project repeatedly; the recipes below are the antidote.

## Ground rules for every recipe

- The repo is treated READ-ONLY for analysis: read-only git only (`log`/`show`/`diff` — never
  add/commit/checkout/reset), never run the bot (`python3 main.py`), never dispatch Card sync or publish card data.
  Snapshots you extract go to a scratch dir (`~/Documents/Tools/wt/scratch/`).
- `config.py` (repo root) is SECRET (tokens). Import chains read it; never print its values.
- Since 2026-10-20 only main.py prints the token-presence line; importing the card modules prints
  nothing, so the `2>&1 | grep -v "Git token"` filters below are harmless leftovers.
- The diagnostics scripts live in
  `.claude/skills/autocroissant-diagnostics-and-tooling/scripts/` and are read-only and safe.
  **Pass card PSDs by full path** (e.g. `~/Desktop/TTSCardMaker/...`): the scripts resolve relative
  arguments against the REPO root, not the card clone — a bare `Creatures/...` path fails with
  FileNotFoundError (verified 2026-07-11).

Jargon used below, once: a **PSD** is a layered Photoshop file, one per card, in the separate
`MichaelJSr/TTSCardMaker` repo cloned at `~/Desktop/TTSCardMaker`. A **gap** is a run of 3+ spaces
in a card's ability text where a type icon visually sits. The **midline** is `height *
TYPE_REGION_RATIO` (0.5); icons above it are the card's own types, icons below it are candidates
for inline injection into the ability text. A **sweep** was one `/update_stats` traversal of all
cards through the GitHub API (**remote mode**; since 2026-10-25 the card data build, `commands/card_data.py`, run by the
Card sync Action, reads a git clone instead). **Local mode** (walking the clone) was the other path
until it was archived on 2026-10-20 (now on branch `archive/local-update-stats`, not in main); the recipes below still mention it
because it explains old data and history.

## Recipe 1 — Root-cause a mis-parsed card

The domain's core method. Use it whenever a card's stored ability text, types, stats, or stars are
wrong, or `[type]` markers land in the wrong place (the owner's stated hardest live problem).

**When to reach for it:** a specific card is wrong in `stats.pkl` or in `/query` output, and you
need to know WHICH stage of the parse diverged — not just that it did.

**Steps**

1. **Dump the layers** the way the parser sees them:
   `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/dump_psd_layers.py ~/Desktop/TTSCardMaker/"<path>.psd"`
   (add `--text` to see raw text-layer contents). Identify the candidate layers: text layers
   (kind `type` in psd-tools means TEXT), type-icon layers (name ∈ known types), stat digit layers,
   star layers. Full layer semantics: **impossibility-cards-reference**.
2. **Trace the injection pipeline** with
   `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/gap_trace.py ~/Desktop/TTSCardMaker/"<path>.psd"`.
   It prints six numbered stages — [1] types collected above the midline, [2] raw ability text
   layers with bboxes, [3] joined text with `<GAP:n>` markers (gap regex `\s{3,}`,
   psd_parser.py:348), [4] below-midline icons, sort order, and the prune decision
   (`max(last_y//3, card_mid_y)`), [5] gap count vs kept types, [6] final injected text.
3. **Localize the divergent stage**: compare each stage against what the card art shows. The first
   stage whose numbers disagree with the card is where the mechanism lives.
4. **Form a mechanism hypothesis that explains EVERY symptom** — including why other cards are
   fine. "The icon is 30px above the midline" explains a missing injection AND the icon showing up
   as a creature type; "the parser is flaky" explains nothing.
5. **Confirm with the real parser**:
   `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/parse_one.py ~/Desktop/TTSCardMaker/"<path>.psd"`
   — it runs the actual `PSDParser` + `CardValidator` end to end, no Discord, nothing saved. The
   output should match your predicted values field for field.

**Worked example — Nebulous Precipice as a healthy trace** (all outputs real, 2026-10-23, TTSCardMaker a7d1fe56,
`~/.venvs/ac-py314-fork`):

`dump_psd_layers.py` on `~/Desktop/TTSCardMaker/"Field/3 Stars/Nebulous_Precipice.psd"` shows size `1200 x 1800`
(midline 900), the field's own type icon above the midline, one `Ability` text layer at (26, 1229) and a `darkmatter`
icon layer at (269, 1207) — below the midline, sitting in the gap after "Friendly".

`gap_trace.py` then prints exactly:

```
PSD 1200x1800; TYPE_REGION_RATIO=0.5 -> card_mid_y=900
[1] creature-types collected ABOVE midline: ['field']
[2] ability text layers found: 1
    at (x=26, y=1229): 'Friendly     gain +0.5 DEF and +1 SPD.\n(1GCD) Put a darkness counter ...'
[3] Friendly<GAP:5>gain +0.5 DEF and +1 SPD. ...
[4] type icons BELOW midline (candidate inline types): 1
    darkmatter      at (x=269, y=1207)
    prune threshold = max(last_y//3=402, card_mid_y=900)
    kept after prune: ['darkmatter']   dropped: []
[5] gap count = 1 vs kept types = 1   (match)
[6] FINAL ability text ... Friendly [darkmatter] gain +0.5 DEF and +1 SPD.
```

`parse_one.py` confirms the injected text and `validator problems: NONE` — every number predicted by the trace.
(Canonical current expected values live in autocroissant-validation-and-qa §3; if the trace stops matching, check
there before assuming a regression.) Nebulous Precipice is due to get a `[darkmatter:glow]` font token once the glow
font lands (owner, 2026-10-23); then pick another card whose `psd_details.json` `icons` field says `images` or `mixed`.

**The token case — The Lich King** (the 2026-07-11 golden trace, re-run 2026-10-23). On 2026-07-11 its `Ability` layer at
(23, 1773, 1176, 2285) read "Minions inherit       ." and a visible `Undead` smartobject at (734, 2239) filled that
`<GAP:7>` (prune `max(746, 1200)`, 1 vs 1). Since the standardization batch (TTSCardMaker 1c24dd48, 2026-10-22) the layer
sits at (23, 1767, 1176, 2293) and reads "Minions inherit [undead]." as a stoogedings token, and the smartobject is
hidden: `[1]` ['ice', 'undead'], `[2]` one layer at y=1767, `[3]` no GAP, `[4]` 0 icons (kept [] dropped []),
`[5]` 0 vs 0 (match), `[6]` the same final text. It shows a token-typed card, not gap injection. (No certified golden
fills a gap from an icon layer any more; Tainted Lazarus, 16_The_Field and 20_Creature_Types exercise the leftover
append, Twin Emperors and 00_Table_of_Contents have unfilled gaps.)

**Failure signatures** — how each classic failure looks in the same trace:

| Signature | What you see | Mechanism it points to |
|---|---|---|
| No text layer | `[2] ability text layers found: 0` (no parser note since 2026-11-04: cards need no ability) | Text layer missing, or not named `ability` on a non-rulebook card — check the dump for a `type`-kind layer with an unexpected name |
| Icon above midline | The icon appears in `[1]`, not `[4]`; the gap in `[3]` stays unfilled | Icon y < 1200 → it's classified as a creature type, never an injection candidate. TYPE_REGION_RATIO=0.5 is deliberate — do NOT "fix" by injecting top-half icons (fenced off in autocroissant-psd-extraction-campaign) |
| Gap/type mismatch, extra types | `[5] gap count = N vs kept types = M   <-- MISMATCH, leftover types get appended to last line!` | `_inject_type_names` appends leftovers as ` [x] [y]` onto the LAST line (psd_parser.py:1045, "Append remaining types") — the classic "types stuck at the end of the ability" symptom |
| Gap/type mismatch, extra gaps | `[5]` MISMATCH the other way; final text keeps raw multi-space runs — and a gap directly before punctuation silently VANISHES (cleanup `\s+([:;,\.\?!])` → `\1`, psd_parser.py:947) | Fewer icons survived than gaps exist — check `[4]`'s `dropped:` list (prune threshold ate them) before blaming the text |

**Conclusive result:** you can name the stage ([1]–[6]), state the mechanism in one sentence, it
predicts the exact stored (wrong) text AND the healthy cards' correctness, and parse_one reproduces
both. WHITESPACE IS LOAD-BEARING: never "fix" a card by collapsing spaces — that path was tried and
reverted (3bbaa2b; story in autocroissant-failure-archaeology).

---
