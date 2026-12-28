# autocroissant-psd-extraction-campaign: solutions-and-wrong-paths

Part of `autocroissant-psd-extraction-campaign`; index and scope: `../SKILL.md`.

## Phase 3 — The solution menu, ranked

Discipline (owned by **autocroissant-research-methodology**): every option states its theory
obligations and its predicted, measurable effect BEFORE you run anything. A change whose numbers
you cannot predict is not ready to be coded. Unproven ideas below are labeled CANDIDATE.

### Option 1 — The relative-path fix (DONE 2026-10-19) + a local-mode regression harness (open)

**Status:** the fix landed on 2026-10-19 (Phase 0, committed in 53db8ee). Local mode left the bot on
2026-10-20; the sweep below now runs through `update_stats_local()`, copied into the sandbox from branch
`archive/local-update-stats` (`mkdir -p archive && git show archive/local-update-stats:archive/local_update_stats.py > archive/local_update_stats.py`).
What remains open is the HARNESS: scripting the two checks from autocroissant-validation-and-qa §4.1 (old-vs-new parser over
every PSD; sandboxed local sweep diffed field-by-field) so every future parser change can run them
in minutes. The predictions below are kept because they are the harness's expected outputs.

**Theory obligation (met):** nothing else in local mode is path-sensitive. The clone vocabulary
(`card_check.clone_vocabulary`) walks `Types/` directly; the `EXCLUDE_FOLDERS` skip splits the absolute folder into parts; file access
uses the absolute path and only classification/storage uses the relative one. **Why it was ranked
first:** it unblocks fast local iteration for everything below — remote sweeps then cost 1+ API call per
card and minutes of wall time (since 2026-10-20 only changed PSDs cost requests); local-timestamp sweeps make no API calls.

**Predicted numbers, stated before running** (all in a SANDBOX; procedure owned by
autocroissant-validation-and-qa):

- Tier A (fast, local timestamps): sandbox force sweep with the fix
  (`update_stats_local(force_update=True)` from the archive branch, copied in as above, headless; on 2026-10-19
  this was `update_stats(None, True, True, True, True)`) then
  `diff_stats.py <pre.pkl> <post.pkl>` shows `added: 0 removed: 0`, and `field change counts`
  contains ONLY `{'timestamp': 813}` — local mtimes replace remote commit dates; every other field
  byte-identical. old_stats grows by one archived copy per card whose mtime is newer than the
  stored timestamp (≤813; on a fresh clone, all). Summary line reads `813 had newer timestamps or
  were new ... 0 cards changed location.`
- Tier B (full equivalence, `update_stats_local(use_local_timestamp=False, force_update=True)` — costs ~813+ GitHub API calls, needs
  GIT_TOKEN's 5000/hr): `diff_stats.py` reports `0/0/0`, exit 0, and old_stats is unchanged —
  local traversal becomes bit-identical to remote traversal on an unchanged clone. Precondition:
  clone at the same commit as upstream main.
- Both tiers: the sweep's problem report lists exactly today's re-validation cards (1 on 2026-10-23: Computer Virus; 5 on 2026-07-11).
- Measured 2026-10-19 (Tier A, forced): `path`/`type`/`types`/`stats` unchanged on all 813, 0 location
  changes; plus 59 ability and 2 star rows from upstream PSD edits (Phase 0). Until D5's refresh lands,
  expect those 61 rows on top of the timestamp-only prediction. Tier B has not been run.
- With the pre-2026-10-19 code, Tier A showed mass `path` changes and `type` → unknown; to see that
  failure shape, run HEAD~ code in a sandbox, never against live pickles.

**If Tier A shows any non-timestamp field changes** → the parser is nondeterministic or
environment-sensitive for those cards; gap_trace each before shipping the fix. **If Tier B is not
0/0/0** → path or timestamp semantics still differ between modes; the fix is incomplete; do not
promote.

### Option 2 — Restore gap/type mismatch detection as a HIGH-PRECISION validator problem (CANDIDATE)

**History (verify the diffs, not the messages):** fed8a83 (2026-01-24, "output a problem if num
types does not match num gaps in ability") added
`TYPE / WHITESPACE MISMATCH (N types, M gaps)` whenever whole-text gap count != total icon count
(both > 0). 081b1fd (2026-01-30) rewrote injection per-line with leftover-append and REMOVED the
check. It thrashed because the equality is false for legitimate layouts:

- Pure-formatting gaps with zero icons — Warcraftian Hunter (4 gaps, 0 icons) is in the corpus
  today and correct.
- Icons that sit at the start/end of lines without a 3+ space gap in the extracted text — the
  leftover-append path exists precisely for them, and it makes types > gaps normal.

**Derived precision conditions (obligations before coding):**

- C1 (types side): fire only when leftover-append fires for ≥2 icons AFTER per-line filling —
  a single trailing icon is a common legitimate layout; multiple homeless icons usually mean gaps
  were missed or icons misrouted. The threshold must be tuned by a corpus census, not intuition.
- C2 (gaps side): fire only when kept_types > 0 AND at least one gap on an icon-bearing card
  remains unfilled after injection — and measure this BEFORE the punctuation cleanup at
  psd_parser.py:947 (2026-10-23), which eats a gap that sits directly before punctuation (the 2026-07-11 Lich King's
  gap would have vanished from the final text).
- C3 (guard): kept_types == 0 → never fire (exempts Warcraftian Hunter and the 4 rulebook tables).

**Predicted numbers, stated before running:** an instrumented sandbox census over all 904 PSDs
(per card: gaps, kept icons, leftover count, unfilled-gap count pre-cleanup) shows C1(≥2)+C2+C3
firing on 0 cards, or only on cards independently confirmed defective by gap_trace. True-positive
proof: seed a synthetic fault (in the sandbox parser, drop one icon from The Freezer's
`type_bboxes`) → C2 fires on The Freezer. If the census shows the conditions firing on >~5
legitimate cards, the validator is not precise; refine or retire it in
autocroissant-failure-archaeology like its predecessor.

### Option 3 — Bbox-anchored injection (CANDIDATE; hardest, highest ceiling)

**Theory:** stop assigning icons to gaps by global ordinal order; assign each icon to a text LINE
using its (x, y), then fill that line's gaps left-to-right. Localizes any mistake to one line.

**Derivation obligations — stated honestly:** psd-tools exposes the LAYER bbox only
(`layer.bbox` = x1,y1,x2,y2 for the whole Ability text layer), NOT per-line text bboxes. Line
y-positions must be estimated: `line_height = (y2 - y1) / num_lines`,
`line_index = clamp(floor((icon_center_y - y1) / line_height), 0, num_lines - 1)`.

Worked numbers (Nebulous Precipice, measured 2026-10-23 via dump_psd_layers): Ability layer bbox
(26, 1229, 1188, 1734) → height 505 px over 3 lines → 168.3 px/line. darkmatter icon bbox
(269, 1207, 360, 1300) → center_y=1253.5 → (1253.5-1229)/168.3 = 0.15 → line index 0 = `Friendly     gain ...`
— correct. (The 2026-07-11 Lich King: Ability (23, 1773, 1176, 2285), 102.4 px/line, Undead icon center 2269 → line 4,
`Minions inherit .` — correct then; that icon is hidden since 2026-10-22.)

**Labeled hard sub-problems (do not hand-wave these):** (a) `num_lines` from `'\n'` in extracted
text vs RENDERED lines differs when text soft-wraps — the estimate breaks on wrapped paragraphs;
(b) mixed font sizes/leading break constant line_height; (c) mapping icon x to a character column
inside a line needs font metrics psd-tools does not provide — per-line ordinal filling (line's
icons sorted by x fill the line's gaps in order) is the tractable compromise; (d) last-line icons
can center outside the layer bbox (clamp needed — the 2026-07-11 Lich King's icon bottom, 2299, exceeded layer
y2=2285; Nebulous Precipice's icon top, 1207, sits above layer y1=1229).

**Predicted numbers, stated before running:** a sandbox sweep with bbox-anchored injection
produces stored abilities byte-identical to today for every card EXCEPT ones independently
diagnosed as mis-injected (today that set is: none confirmed; the 6 residual-gap suspects are
unfilled-gap cases, not mis-placement cases). Goldens stay 3/3. Any golden change = defect in the
new logic, by definition. If the byte-identical set is smaller than ~807/813, the line-estimation
model is too crude — stop and revisit.

### Option 4 — Exclusion-list burn-down (start anytime; pairs with any option)

**The repeatable per-card recipe:**

```bash
# 1. find the PSD
find ~/Desktop/TTSCardMaker -iname "*<card_name>*" -name "*.psd"
# 2. what does the parser extract?
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/parse_one.py "<psd>" 2>&1 | grep -v "Git token"
# 3. what is physically in the file?
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/dump_psd_layers.py "<psd>" --text | head -60
# 4. classify: genuinely-blank card vs parser miss  ->  5. fix (Phase 3/4) or re-certify (record here)
```

**Worked example — Crystal Bits (run 2026-07-11):**
`find` → `~/Desktop/TTSCardMaker/Auxiliary/Items/Crystal_Bits.psd`. `parse_one` → type=aux item,
stars=1, types=['active'], hp=3, def=0, ability is an EMPTY string, `validator problems: NONE`
(suppressed only by its ABILITY_EXCLUSIONS entry). `dump_psd_layers --text` → the `Ability` text
layer exists with bbox (0, 0, 0, 0) and raw text `"'\r'"` — a blank placeholder. **Classification:
genuinely no ability text on the card.** The exclusion is truthful but structural: the parser
cannot currently say "blank on purpose" without a hardcoded name.

**Live target table (verified 2026-07-11):**

| Target | Finding | Action |
|---|---|---|
| Shadow Duelist | In ABILITY_EXCLUSIONS with text from its hidden Ability layer (`Heals the creature this is summoned on by 2 HP...`); the PNG prints no ability | Done 2026-10-22: only printed text counts (hidden Ability layers only when relaid, `_relaid`), so it parses to "" and the entry stays (live). Method A: 812 PSDs, 1 difference (this card). 2026-11-09: its hidden layer deleted and the list gone |
| Crystal Bits, Panda + 15 more empty-ability exclusions | Blank `Ability` layer (`'\r'`, bbox (0,0,0,0)); Panda additionally has full stats 6/2/7/3 | Genuinely blank. Done 2026-11-09: blank is no problem (since 2026-10-25) and the list is gone |
| Anubisath Guardian, Qiraji Soldier, Silithid | Same blank pattern (verified on Silithid); NOT in the list until 2026-10-21, so they fired `ABILITY TEXT NOT FOUND` in every force-sweep report | Added to ABILITY_EXCLUSIONS in e4e0a58 (2026-10-21): the exclusion treadmill live, 3 names of registered debt (18 → 21). The structural candidate below removes them with the rest |
| Computer Virus | Creature with ability but hp/def/atk/spd all -1 → fired 4 NOT FOUND problems per force sweep; since 2026-10-26 one parse-time `NO STATS FOUND` (all four stats or a `creatures` edit answer it) | The owner adds its stat bars (ruling 2026-10-26) |
| The 5 EXCESSIVE_STAT_EXCLUSIONS (DONE 2026-10-21) | Cards whose summed stat digits exceed 10 | The list is gone: a stat above 20 (10 until 2026-11-06) is STATS TOO HIGH unless the card's Card Edits.json entry sets `allow_high_stats` (Sonic spd 20, Royal Eradicator Main Cannon atk 12: data, not code); the canonical encoding above 10 is a top row 10 plus a bottom row N-10 |

**Structural CANDIDATE (the single highest-leverage exclusion killer):** the validator conflates
`ability == ""` with `ability is None` (`not card.ability`, in `CardValidator.validate`, psd_parser.py:1101-1104 as of 2026-10-23). The parser
already distinguishes them: a present-but-blank `Ability` layer yields `""`, a MISSING layer yields
`None` + parse-time `NO ABILITY LAYER` (rule pages only from 2026-10-25; removed 2026-11-04). Candidate rule: blank-but-present = legitimate no-ability
card; only `None` (or absence of the layer) is a problem. **Predicted effect (2026-10-23):**
ABILITY_EXCLUSIONS 21 → 0 (20 blank + Shadow Duelist, blank after its re-parse), re-validation problems stay 1
(`Computer Virus`), empty-string abilities stays 20 (21 after Shadow Duelist's re-parse) and becomes the watched
metric. (On 2026-07-11 the prediction was 18 → 0 and re-validation 5 → 2.) **Stated risk:** a card whose ability text is accidentally deleted (layer kept,
text emptied) goes silent. Mitigation is measurement, not a name list: the scoreboard tracks the
empty-ability count, and diff_stats flags any card whose ability transitions non-empty → empty at
sweep time — a reviewer gate in Phase 4. Route through change-control like everything else.
**Done:** the validator took the rule on 2026-10-25 (cards need no ability); the list went on 2026-11-09 (21 → 0).

---

## Phase 4 — Validation and promotion

The full acceptance procedure (sandbox construction, golden nomination, pickle-push gate) is OWNED
by **autocroissant-validation-and-qa**; the change classes and commit discipline by
**autocroissant-change-control**. This section pins only the campaign-specific expected numbers for
those gates, as of 2026-07-11:

1. **Golden gate:** Gate 1d script → 3/3 all-True. Any change to a golden's bytes fails the change,
   full stop. Nominate newly certified cards (e.g., a burned-down exclusion card) as new goldens so
   N grows.
2. **Sandbox sweep gate (remote mode, force_update=True, unchanged upstream):** diff_stats pre vs
   post → `0/0/0`; old_stats unchanged (since 2026-10-20 history is appended only when a PSD's blob
   changed or the card moved); problem REPORT = exactly the current re-validation set (1 on 2026-10-23; fewer only if your
   change predicted the specific disappearances).
3. **Sandbox sweep gate (local traversal from branch `archive/local-update-stats`, copied into the sandbox; the option 1 fix is in since 2026-10-19):** Tier A/B numbers as
   predicted in option 1, after subtracting rows that the unchanged (HEAD) parser also produces
   (upstream PSD edits; 61 on 2026-10-19). Any other surprise field in `field change counts` = not
   ready.
4. **Problem-count non-increase:** re-validation census (Gate 1e) after the sandbox sweep must not
   contain any NEW name. New names = regression, regardless of how good the diff looks.
5. Then and only then: change-control for the code; the data follows through Card sync (a `PARSER_VERSION` bump or a
   `cards`/`full` dispatch) and its data commit gets the data gate. Never publish a sandbox build.

---

## Known wrong paths — fenced off, with their incidents

These were all tried. Re-proposing one without new evidence wastes a campaign cycle.

| Wrong path | Incident | Why it is wrong |
|---|---|---|
| Collapse multiple spaces in ability text (`\s{2,}` → `' '`) | The 2026-02-08 whitespace saga: 8 commits in one day (7 parser commits + a mid-saga PICKLE), `1c26747` → … → `3bbaa2b` "Fix the issue of collapsing spaces"/`4bcee6b` — collapsing finally REMOVED (chronology: autocroissant-failure-archaeology Entry 2) | Gaps ARE the injection signal, and wide spacing is real layout — Warcraftian Hunter's pet-name columns (Phase 2) would be mashed into one line. Whitespace in ability text is load-bearing |
| Treat above-midline icons as inline types (or lower/remove the midline) | `d0bb28c` (2026-01-30) replaced a top-400px rule with `TYPE_REGION_RATIO=0.5` because creature-type tags live in the top region | The Lich King carries `undead` twice: a tag at y=21 and an inline icon at y=2239. Erase the midline and every tag becomes a bogus injection candidate |
| "Clean up" `x[len(x)-1]` into `x[-1]` in commands/psd_analyzer.py | `dd800bc` (2026-01-30) changed `bboxes[-1]` → `bboxes[len(bboxes)-1]`; the negative-indexing ban dates from cythonization `f7c915c` | The file compiled with Cython `wraparound=False` until 2026-11-11 (nothing is compiled since); the sweep is churn and mechanical sweeps change semantics (autocroissant-change-control non-negotiable 1) |
| Trust commit messages over diffs | `dd800bc` is titled just "Update psd_analyzer.py" yet carries the wraparound fix; `081b1fd` is titled "fix bug..." yet also silently deleted the mismatch validator | Always `git show <hash> -- commands/psd_analyzer.py` and read the hunks. History messages in this repo are sometimes jokes or vague |
| Hand-edit stats.pkl to "fix" one card | The cca0aaf → eb9aa84 bad-pickle commit/revert (2025-11-10) is what mistrusted pickle surgery earns | Edit the card on the website (Card Edits.json). And know its semantics, below |
| Read a header type from a smart object linked to `Types/<x>`, whatever its layer is named (or strip " copy" from layer names) | Round 8 census (2026-11-09, TC f8f8417a): on 768 live PSDs it matches 22 visible layers on 8 cards, all art or part of one icon: Paintbrush's 14 paint splashes (Creature Types, Item Types), the `debuff copy` arrow inside the debuffupgrade icon (Burning, Chilled, Frostbite, Sickness, Smoldering), Elemental World's field icon (`rock copy`, `light copy`), Bomb's 748x947 Attack-icon art. Stripping " copy" matches the same layers less Bomb's (21 on 7) | It adds wrong types to 7 cards (Bomb has attack already) and fixes none. A link says which picture a layer shows, not that it is a type icon |
| Rename or delete a Types/ icon PNG to "fix" a type name | Not an incident yet; the 2026-10-19 icon-font work made it a cross-repo hazard | Image-layer type names, font tokens, the font manifest (which keeps old entries), emoji names and the website all key off the file stem. Add an alias instead (ttscardmaker-companion §1.7) |

**Manual entries vs the next sweep:** a card edit on the website is one commit to `site/Card Edits.json` (author: a
`[cards]` line in `site/Card Authors.txt`; ability, stars, types and hp/def/atk/spd are "psd" kind, pending until Card sync's
bake prints them). Every build and re-parse re-applies both files, so the edit survives a changed blob, `cards:` and
`force_update:True`. Durable fixes still belong in the parser or the source PSD when the PSD is wrong. (Discord's
`/update_metadata` did the same until its retirement 2026-10-25, branch `archive/discord-edits`.)

---
