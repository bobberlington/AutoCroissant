# autocroissant-analysis-toolkit: attribution-and-bisect

Part of `autocroissant-analysis-toolkit`; index and scope: `../SKILL.md`.

## Recipe 2 — Prove which code path produced data (forensic attribution)

**When to reach for it:** stored data (usually a pickle) could have been produced by more than one
code path — local vs remote traversal, old vs new schema, bot vs manual script — and the answer
changes what you do next (e.g. "is the live bug already in our data?").

**Steps**

1. **Enumerate the candidate code paths.** Read the actual dispatch point (here:
   `update_stats`, repo_traverser.py:486 as of 2026-10-20 (:61, its traversal in card_data.py, since 2026-10-22); until that day it branched on `use_local_repo`,
   and since then the local code path lives on branch `archive/local-update-stats`, outside main).
2. **For each path, derive an observable fingerprint it MUST leave** in the artifact. Prefer
   fingerprints that differ per path and cannot be produced accidentally by the other path.
3. **Check the artifact** with standalone reads (Recipe 6 mechanics). Every fingerprint must agree;
   one disagreement kills the attribution.

**Worked example — which mode built today's stats.pkl?** This is the experiment that established
the removeprefix bug (introduced by f7c915c, fixed 2026-10-19; full incident owned by
autocroissant-failure-archaeology Entry 1) had NOT corrupted production data. The method still
applies after the fix: the TIMESTAMP fingerprint below is exactly how you would spot pickles from a
local-mode run (local mtimes instead of commit times; docs/BUGS_AND_IMPROVEMENTS.md B6; since 2026-10-20 only the
archived `update_stats_local()` can produce them), even though the path fingerprint no longer differs
between modes.

Candidate paths and their fingerprints:

| Path | Path-string fingerprint | Timestamp fingerprint |
|---|---|---|
| Local mode (`_process_local_files`; psd_analyzer.py:1002 on 2026-07-11) | Before 2026-10-19: `relative_path = full_path.removeprefix("TTSCardMaker").strip('/')` on an ABSOLUTE walk path was a no-op → stored paths start `Users/michaelsrouji/...`, classification sees top folder "Users" → mass UNKNOWN type. Since the `relpath` fix: repo-relative, same as remote | `getmtime` → local clone mtimes (whenever the clone was last checked out) — still distinct from remote |
| Remote mode (`_process_files_from_response`) | Tree-API paths → repo-relative, starting `Creatures/`, `Auxiliary/`, ... | `_get_remote_timestamp` → GitHub COMMIT times |

The exact one-liners, and their real output (2026-07-11):

```bash
python3 -c "
import pickle, commands.card_models as cm
class U(pickle.Unpickler):
    def find_class(self, m, n): return getattr(cm, n) if m == 'commands.psd_analyzer' else super().find_class(m, n)
load = lambda f: U(f).load()
from collections import Counter
db = load(open('stats.pkl','rb'))
print('entries:', len(db))
print('top-level path components:', Counter(c.path.split('/')[0] for c in db.values()).most_common(8))
print('paths starting with Users/:', sum(1 for c in db.values() if c.path.startswith('Users')))
" 2>&1 | grep -v "Git token"
# entries: 813
# top-level path components: [('Creatures', 297), ('Auxiliary', 258), ('Items', 182), ('Field', 50), ('N.M.E', 26)]
# paths starting with Users/: 0

python3 -c "
import pickle, commands.card_models as cm
class U(pickle.Unpickler):
    def find_class(self, m, n): return getattr(cm, n) if m == 'commands.psd_analyzer' else super().find_class(m, n)
load = lambda f: U(f).load()
from datetime import datetime, timezone
db = load(open('stats.pkl','rb'))
for c in sorted(db.values(), key=lambda c: c.timestamp)[-3:]:
    print(c.name, '|', c.path, '|', datetime.fromtimestamp(c.timestamp, tz=timezone.utc).isoformat())
" 2>&1 | grep -v "Git token"
# Z!!!!! | Creatures/Other/5 Stars/Z!!!!!.psd | 2026-06-18T06:02:49+00:00
# Anubisath Guardian | Auxiliary/Minions/Anubisath_Guardian.psd | 2026-06-18T09:47:02+00:00
# Qiraji Soldier | Auxiliary/Minions/Qiraji_Soldier.psd | 2026-06-18T09:47:02+00:00

git -C ~/Desktop/TTSCardMaker log -1 --format='%cI  %s' -- "Auxiliary/Minions/Anubisath_Guardian.psd"
# 2026-06-18T02:47:02-07:00  bot errands        <- EXACTLY the stored timestamp
stat -f '%Sm' -t '%Y-%m-%dT%H:%M:%S%z' ~/Desktop/TTSCardMaker/Auxiliary/Minions/Anubisath_Guardian.psd
# 2026-07-11T13:49:17-0700                      <- what LOCAL mode would have stored instead
```

Two independent fingerprints, both pointing the same way: all 813 paths repo-relative (zero
`Users/`-style), and the newest stored timestamps equal TTSCardMaker COMMIT times to the second
while the local mtime is a different day entirely. **Remote mode produced the current data; the
local-mode bug has not touched it.** (`inspect_card_data.py` packages the path check as its
`entries with suspicious (non repo-relative) paths: 0` line.)

A third corroborating measurement (2026-07-11): the 813 stored timestamps collapse to only
**103 distinct values** — 769 cards share theirs with at least one other card, and the largest
cluster is **64 cards at exactly 2026-02-08 04:11:26 UTC** (a TTSCardMaker bulk-commit time).
Second-exact clustering is what per-commit remote timestamps produce and per-file local mtimes
cannot.

```bash
python3 -c "
import pickle, commands.card_models as cm
from collections import Counter
class U(pickle.Unpickler):
    def find_class(self, m, n): return getattr(cm, n) if m == 'commands.psd_analyzer' else super().find_class(m, n)
s = U(open('stats.pkl','rb')).load()
c = Counter(x.timestamp for x in s.values())
print(len(s), len(c), c.most_common(1), sum(1 for x in s.values() if c[x.timestamp] > 1))
"
# 813 103 [(1770523886.0, 64)] 769     <- epoch 1770523886 = 2026-02-08T04:11:26Z
```

**Conclusive result:** every fingerprint you predicted for one path is present, every fingerprint
unique to the rival paths is absent, and you checked at least two INDEPENDENT observables. One
matching observable is a hint; two independent ones that can't co-occur accidentally is proof.

---

## Recipe 3 — Bisect behavior with git (when did X change, and what actually changed)

**When to reach for it:** you need the commit that introduced/removed a behavior, or you suspect a
commit message is lying to you (here they sometimes joke).

**Steps**

1. **String-track with `git log -S`** — finds commits where the COUNT of occurrences of a string
   changed (i.e., additions/removals, not context moves):

   ```bash
   git log -S removeprefix --oneline -- commands/psd_analyzer.py
   # 53db8ee Parser fixes, card authors file, type emojis, reminders   <- removed it (the 2026-10-19 fix)
   # f7c915c cythonized the code                <- introduced the local-path bug
   git log -S 'TYPE / WHITESPACE MISMATCH' --oneline
   # 081b1fd fix bug with types being improperly placed in abilities   <- removed it
   # fed8a83 output a problem if num types does not match num gaps in ability   <- added it
   ```

   Both real (verified 2026-07-11; the 53db8ee line 2026-10-20). The second one instantly answers "we used to WARN on gap/type
   mismatch — where did that go?": added fed8a83, removed 081b1fd (why it thrashed:
   autocroissant-psd-extraction-campaign).

2. **Time-travel read with `git show <hash>:<file>`** to see the exact before/after line, not the
   diff hunk's guess:

   ```bash
   git show f7c915c~1:commands/psd_analyzer.py | grep -n 'TTSCardMaker'
   # 960:  relative_path = full_path.split("TTSCardMaker")[-1].strip('/')   <- correct
   git show f7c915c:commands/psd_analyzer.py | grep -n 'removeprefix'
   # 961:  relative_path = full_path.removeprefix("TTSCardMaker").strip('/')  <- no-op on absolute paths
   ```

3. **Read the diff with discipline** — semantics from code, never from names or messages:
   - Commit messages lie or joke. Verify with `git show <hash>` before citing.
   - Variable names lie too. Derive a counter's meaning from where it increments, not what it's called.

**Worked example — the canonical "am forehead" lesson.** The "save pickles only when something
changed" gate looks, from messages, like it shipped in fb47b5d ("fix bug with unknown type, and
dont overwrite stats with empty stats", 2026-01-15 17:23). The diff says otherwise:

- `git show fb47b5d` — added `if (num_updated > 0): stats_db.prune_clean_cards(); stats_db.save()`.
  But in that version `num_updated += 1` sits at LOOP level, once per PSD processed regardless of
  change (verify: `git show fb47b5d:commands/psd_analyzer.py | sed -n '855,940p'`). Any non-empty
  sweep makes it > 0 → the gate never skipped a save → **ineffective as written**. (The message is
  half-true: its "fix bug with unknown type" part is real — it reverted f7c915c's other regression,
  `folders = dirname(relative_path)`, which made `top_folder = folders[0]` the first CHARACTER of a
  string → every card UNKNOWN. Same commit, one working fix and one non-working gate: diffs
  arbitrate claim by claim, not commit by commit.)
- `git show 4e03190` — message: **"am forehead"** (same day, 17:43, twenty minutes later). Looks
  like a junk commit. The diff is the actual fix: every `return ..., num_updated` becomes
  `num_new`, and the gate becomes `if (num_new > 0):` — `num_new` only increments for new or
  content-changed cards, so the gate finally does its job. (Since the 2026-10-20 code-health pass the counter is
  `num_changed`; `card_data.update` (the bot's legacy sweep, 2026-10-22 to 2026-10-25) gated the prune by
  `can_prune(build)` and the save by `num_changed > 0 or ...`; it went at step 10. Today `can_prune` (card_data.py:1223)
  is called by the Card sync build (`build`, :1727); `_process_files_from_response` prints `num_changed` and
  `num_moved` and returns nothing since 2026-11-12.)
- `git show 2ff52b2` ("Update psd_analyzer.py", 18:55) — despite the plausible message, it's ONLY
  type annotations and parenthesization. Attributing the gate to it would be wrong.
- Bonus name-lie inside the same loop (renamed 2026-10-20): until then `num_new` ALSO counted re-parsed existing
  cards (the `else: num_new += 1`, including `cards:`/`force_update` re-parses) — "new + re-parsed", not "new" — and
  `_process_files_from_response` returned `num_new + num_moved`. Only the increment sites told you that. The counter is
  now `num_changed` (commands/card_data.py since 2026-10-22).

**The card repo's history** (`~/Desktop/TTSCardMaker`: blobless, full history since 2026-11-10): set
`GIT_NO_LAZY_FETCH=1` on every git call there. `git log --raw` and `log --format` need no blobs; `-S`/`-G`, `show` or
`diff` of a file need them: list the ids first and fetch them in ONE batched call (`git -c
fetch.negotiationAlgorithm=noop fetch --no-tags --no-write-fetch-head --filter=blob:none --stdin origin < ids`), never
one `show` at a time (a lazy-fetch storm ran the Mac out of memory on 2026-10-25). Never partial-clone it locally.
Card history before the 2023-11-05 wipe: `~/Documents/Tools/firstrepo.git` (read-only; the old heads under
`refs/old/*`, self-contained since 2026-11-17; the owner may move it to an external disk).

**Conclusive result:** you can name the introducing (and, if applicable, removing) commit, quote
the exact changed line from `git show <hash>:<file>`, and your story survives reading the
neighboring commits from the same day. If two commits within minutes touch the same lines, the
LAST one is usually the real fix and the first one the attempt — check both.

---
