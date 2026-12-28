# autocroissant-analysis-toolkit: pickle-history

Part of `autocroissant-analysis-toolkit`; index and scope: `../SKILL.md`.

## Recipe 6 — Pickle forensics without the bot (the pickles in git history; the card data's JSON alike)

**When to reach for it:** any question about what's IN a pickle, how it changed across history, or
whether a snapshot is damaged — answered with standalone reads, never by running the bot.

**Mechanics.** The pickles left the working tree on 2026-10-25: take them from history (`git show <PICKLE
commit>:stats.pkl`; the last one is the deletion commit's parent). `stats.pkl` values are `CardInfo` dataclass instances
pickled as `commands.psd_analyzer.CardInfo` (the `__module__` pin was dropped with the pickle writers; card_db's
allow-list mapped both paths until 2026-10-25). The card data's JSON reads the same way through `commands.card_db.read_cards` (a `db/`
folder or a data commit). From 2026-10-22 to 2026-10-25 the forensics pattern was `commands.card_db.load_pickle` (its
`SeedUnpickler` allow-list); it went with the rest of the pickle-era code on 2026-10-25 (owner), and since 2026-11-12
`commands.psd_analyzer` no longer re-exports `CardInfo`/`CardStats`, so a historical pickle loads through a mapping
unpickler, from the repo root (no config.py, discord or pandas needed; 820 and 704 records for 8f433f4e^'s stats.pkl and
old_stats.pkl):

```python
import pickle, commands.card_models as cm
class U(pickle.Unpickler):
    def find_class(self, m, n): return getattr(cm, n) if m == "commands.psd_analyzer" else super().find_class(m, n)
db = U(open('stats.pkl', 'rb')).load()
```

The data's own history is the data branch's commits (read_cards).

Aggregate with one-liners (Counter over `c.path.split('/')[0]`, max over `c.timestamp`, filter on
`c.problems` — e.g. on 2026-10-23 no card has a *stored/pickled* problem (0; on 2026-07-11 it was `('20 Creature
Types', ['MISSPELT TYPE: tornado'])`), and full validation (`CardValidator.validate` over stats.pkl) computes 1:
Computer Virus, `HP/DEF/ATK/SPD NOT FOUND` (one parse-time `NO STATS FOUND` since 2026-10-26, stored at its next re-parse; 5 on 2026-07-11, before the three WoW minions joined ABILITY_EXCLUSIONS in
e4e0a58 and tornado became wind) — surface distinction in autocroissant-validation-and-qa §2). For the packaged summary use `inspect_card_data.py`; for two-snapshot diffs use
`diff_stats.py` (both documented with golden outputs in autocroissant-diagnostics-and-tooling).

**Compare snapshots across git history** — the pickles were committed (and the data branch's commits are the card
data's history now), so `git show <hash>:<file>` is a free time machine:

```bash
git show 284d13c:stats.pkl > /tmp/stats_head.pkl     # a PICKLE commit; the working pickle of 2026-07-11 below
python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/diff_stats.py /tmp/stats_head.pkl stats.pkl
# old: 813 cards   new: 813 cards
# added: 0   removed: 0   modified: 0     (exit 0 — verified 2026-07-11)
```

(2026-07-11 run; since 2026-10-25 `diff_stats.py` and `inspect_card_data.py` read only the JSON card data: `db/`
folders, `stats.json`, data commits. A pickle goes through the mapping unpickler above.)

**The motivating case — old_stats.pkl's size history** (bytes measured 2026-07-11 with
`git cat-file -s $(git rev-parse <hash>:old_stats.pkl)`; the four anchor commits only — the full
annotated trace, from the 66-byte first archive through 82,881 on 2026-07-11, is owned by
**autocroissant-failure-archaeology** Entry 3; at PICKLE a7c310e, 2026-10-23, old_stats.pkl is 193,937 B, 446 versions,
and about 1,155 versions are expected after the next run's history recovery):

| Commit | Date | Bytes | Note |
|---|---|---|---|
| e380cee | 2025-11-03 | 3,196 | pre-incident baseline |
| cca0aaf | 2025-11-10 | 12,041 | balloon #1 ("PICKLE") |
| eb9aa84 | 2025-11-10 | 3,196 | Revert "PICKLE" — restored exactly |
| 637698b | 2025-11-25 | 12,039 | balloon #2 ("PICKLE") — **never reverted** |

(Root-cause family — duplicate archiving of unchanged cards — and incident status:
autocroissant-failure-archaeology. The archival guard `should_update and not is_new` landed
e7befd5/fb47b5d; since 2026-10-20 a card is archived only when its PSD blob changed or it moved
(`_history`, card_data.py), so `cards:`/`force_update` re-parses of unchanged PSDs add nothing; since 2026-10-22 only
when its data changed too. Today the Card sync build's `card_history.record_versions` keeps a version only when a
card's data changed (an applied edit or authors change is an `edit` / `authors` version) and `date_archive` dates
the archive tags from git: the history rules are impossibility-cards-reference §6.
The save gate story is Recipe 3.)

**Worked example, actually run 2026-07-11 — quantify balloon #1.** Extract and load the ballooned
snapshot and its revert:

```bash
git show cca0aaf:old_stats.pkl > /tmp/old_cca0aaf.pkl
git show eb9aa84:old_stats.pkl > /tmp/old_eb9aa84.pkl   # 12041 and 3196 bytes on disk
python3 -c "
import pickle, commands.card_models as cm
class U(pickle.Unpickler):
    def find_class(self, m, n): return getattr(cm, n) if m == 'commands.psd_analyzer' else super().find_class(m, n)
load = lambda f: U(f).load()
a = load(open('/tmp/old_cca0aaf.pkl','rb')); b = load(open('/tmp/old_eb9aa84.pkl','rb'))
print(type(a).__name__, len(a), sum(len(v) for v in a.values()), max(len(v) for v in a.values()))
print(type(b).__name__, len(b), sum(len(v) for v in b.values()), max(len(v) for v in b.values()))
print('subset:', set(b) <= set(a)); print(sorted(set(a)-set(b))[:6])
" 2>&1 | grep -v "Git token"
```

What actually happened (report observations, not expectations):

- **Both snapshots LOADED CLEANLY on today's class definitions.** These are post-"Big massive
  refactor" (366c8d9, 2025-10-20) pickles, and dataclass field access (`name`, `path`,
  `card_type`, `timestamp`, `author`, `stars`, `types`) works on every entry tested. The schema
  coupling did NOT bite for Nov-2025 snapshots. It remains real for PRE-refactor pickles (plain
  dicts, different files — metadata.pkl-era) and for any future field rename; loading needs the
  repo on sys.path (and, since 2026-11-12, Recipe 6's mapping unpickler).
- The numbers overturned the naive mental model: cca0aaf = **39 names / 39 archived versions**,
  eb9aa84 = **13 / 13**, and **no name had >1 version in either**. The balloon was NOT many
  versions of the same card — it was **breadth**: 26 extra names archived in one sweep, eb9aa84's
  13 a strict subset of cca0aaf's 39. The extras (`10 Attacking2` — a rulebook page, `Asteroid
  Field`, `Bench`, `Cloud Soiree`, `Crystal Peak`, ...) are cards that had NOT been edited —
  i.e. unchanged cards were being archived as if updated, once per sweep. Growth compounds
  ACROSS sweeps, so within-snapshot duplicate counts stay at 1 while the file balloons.
- Lesson: "duplicate archiving" as a phrase suggests depth; the artifact proves breadth-per-sweep.
  Quantifying (names, versions, subset relation, WHICH names) is what turns a byte count into a
  mechanism — and it took four one-liners and zero bot runs.

**Conclusive result:** counts (entries, versions, per-name max), a subset/diff relation between
snapshots, and named example entries — enough that someone else could re-derive your mechanism
from the same two `git show` commands. "The file got bigger" is not a finding; "26 specific
unchanged cards were archived in one sweep" is.

---
