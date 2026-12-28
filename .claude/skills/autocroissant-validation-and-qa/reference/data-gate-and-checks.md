# autocroissant-validation-and-qa: data-gate-and-checks

Part of `autocroissant-validation-and-qa`; index and scope: `../SKILL.md`.

## 5. The data gate (this skill owns the POLICY; diagnostics owns the tool)

Every Card sync data commit that changes many cards (a full re-parse, a parser change landing) gets a
`diff_stats.py` review against the commit before it (autocroissant-diagnostics-and-tooling Workflow 1) and every line
accounted for; **unexplained removed or modified rows stop the line**: pin the builder ref (or disable card-sync.yml),
then dispatch `restore=<good data commit>` (DATA_BUILD_ACTION.md §13). The build's gates (G1-G6) refuse the known bad
shapes before any commit. The pickle-era precedent: a bad snapshot was pushed and reverted (eb9aa84, old_stats ballooned
3196→12041 bytes; autocroissant-failure-archaeology). Until 2026-10-25 this section was the pre-push gate on the
pickles (HEAD vs working, before every /push).

## 6. How to add a CardValidator check

**Where.** Computed checks go in `CardValidator.validate` (psd_parser.py:975) or, for
creature/minion stat rules, `CardValidator._validate_stats` (psd_parser.py:1014). This is
the DEFAULT home for new checks: return-value-only, visible in sweeps and `parse_one.py`,
zero database footprint, trivially removable. Parse-time checks
(`card.problems.append(...)` inside `PSDParser`, like NO STARS FOUND) PERSIST into stats.pkl — every firing is written into the committed
database and needs a sweep to add AND to scrub. Only make a check parse-time if it needs
information that exists solely during layer traversal, and expect a higher precision bar.

**Problem-string convention.** SCREAMING short phrases, stable and grep-able, optional
lowercase detail after a colon — existing vocabulary: `UNKNOWN TYPE`,
`HP NOT FOUND`, `STATS TOO HIGH`, `UNKNOWN ICON TOKEN: [x]`. Match it.

**Exclusion-set etiquette.** No per-card list is left (`ABILITY_EXCLUSIONS`, 21 names, went on 2026-11-09). Such a list
only ever silenced TRUE positives — cards that legitimately have no ability text (`EXCESSIVE_STAT_EXCLUSIONS` went on 2026-10-21: a stat above 20 (10 until 2026-11-06) is allowed per card
by `allow_high_stats` in Card Edits.json, data rather than code). Adding a name requires a stated
reason (commit message at minimum: which card, why it's legitimate) and is **registered
debt** against the owner's perfect-extraction goal (zero per-card exclusion lists).
Never add an exclusion to shut up a FALSE positive — that's a parser or check bug; fix it.
Every new check that wants its own exclusion list should make you question the check.
Shrinking these lists is a headline win; growing them goes in the acceptance explanation.

**The lesson of the removed TYPE/WHITESPACE MISMATCH check.** fed8a83 (2026-01-24,
"output a problem if num types does not match num gaps in ability") appended
`TYPE / WHITESPACE MISMATCH (N types, M gaps)` to `card.problems` whenever the counts
differed. Six days later 081b1fd removed it while reworking injection: with line-start/
line-end type placement (0490195) and leftover-types-appended-to-last-line, a count
mismatch became NORMAL on correctly-parsed cards — the check fired on legitimate cards.
Three lessons: (a) **checks must be high-precision** — a check that fires on legitimate
cards trains the operator to skim past ALL problem output, which is worse than no check;
(b) it was a parse-time check, so its noise was being written into the pickles, not just
the console; (c) a re-scoped, precise version remains a live candidate — that belongs to
autocroissant-psd-extraction-campaign, and the incident detail to
autocroissant-failure-archaeology.

**Adding a check IS a parser change**: run the full acceptance procedure (section 4). The
check's firing list after a sandbox sweep is its precision measurement — every card it
flags should be a card a human agrees is wrong.

## 7. What "regression" means here, concretely

Any ONE of the following, with no accepted explanation, means the change is rejected:

- any golden-card byte-diff (`parse_one`/`gap_trace` before-vs-after; timestamp/author
  excluded per section 3);
- any NEW problem card on either surface (pickled Channel A count > 0, or full-validation
  count > 1, vs the 2026-10-23 baselines);
- any unexplained `diff_stats` row after a sweep (added, removed, or modified), or
  unexplained `old_stats` version growth beyond 354 names / 446 versions (a7c310e). The one explained exception: the
  first run after the 2026-10-23 deploy recovers history from the bot's PICKLE commits (its `History: N versions
  recovered ...` line; about 1,155 versions / 670 names expected; autocroissant-change-control, pickle gate), and the one-time `Backfill: ...` line after it (about +95 versions, +32 names; docs/NEXT_SESSION_PLAN.md step 1b);
- any per-card exclusion list coming back (none since 2026-11-09; no stat list since 2026-10-21).

The corresponding improvements (goldens fixed toward intended values, problem counts
down, exclusion lists shorter) are how progress is measured — update the baselines in
this skill whenever one legitimately moves, with date and commit.
