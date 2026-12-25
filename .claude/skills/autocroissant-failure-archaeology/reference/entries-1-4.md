# autocroissant-failure-archaeology: entries-1-4

Part of `autocroissant-failure-archaeology`; index and scope: `../SKILL.md`.

## Entry 1 — The removeprefix local-mode bug (FLAGSHIP, FIXED 2026-10-19)

**Status: FIXED on 2026-10-19**, committed in 53db8ee. Was docs/BUGS_AND_IMPROVEMENTS.md B1. For the 7+ months it was live, production data stayed healthy only because every update ran in remote mode. The story below is kept because the failure mode (a mechanical sweep changing semantics in an unexercised code path) will happen again.

### Symptom

Running `/update_stats` with `use_local_repo:True` — which was the **slash-command default** until 2026-10-20 (`main.py:365`; the default became False that day, Entry 10.10) — would have made every one of the 813 cards come back `UNKNOWN TYPE`, store wrong (absolute-style) paths, and mass-archive every card into `old_stats.pkl` as "path changed". One local-mode run corrupts `stats.pkl` at scale.

### Root cause (full causal chain)

Line numbers in this chain are the 2026-07-11 ones (pre-fix).

1. `update_stats` (psd_analyzer.py:1173) in local mode sets `local_path = expanduser(LOCAL_DIR_LOC)` (psd_analyzer.py:1207; `LOCAL_DIR_LOC = "~/Desktop/TTSCardMaker"` in global_config.py:4) — an **absolute** path.
2. `_process_local_files` walks it (`for folder, _, files in walk(local_path):`, psd_analyzer.py:991), so `full_path` is absolute.
3. psd_analyzer.py:1002 computes:
   ```python
   relative_path = full_path.removeprefix("TTSCardMaker").strip('/')
   ```
   `str.removeprefix` only strips a **leading** literal. An absolute path starts with `/Users/...`, not `TTSCardMaker`, so removeprefix is a **no-op** and `.strip('/')` leaves `Users/<you>/Desktop/TTSCardMaker/Creatures/...`.
4. `CardClassifier.classify` splits that on `/` and reads the top folder → `"Users"` → matches no classifier → **UNKNOWN type** for every card.
5. The stored path no longer equals the old repo-relative path → the path-change check archives the old CardInfo for **every** card → mass archiving + wrong paths saved.

Reproduce the string bug safely in pure Python (no repo state touched):

```bash
python3 -c "
from os.path import expanduser, relpath
p = expanduser('~/Desktop/TTSCardMaker/Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd')
print('current  :', repr(p.removeprefix('TTSCardMaker').strip('/')))
print('pre-2025 :', repr(p.split('TTSCardMaker')[-1].strip('/')))
print('candidate:', repr(relpath(p, expanduser('~/Desktop/TTSCardMaker')))) "
```

Verified output 2026-07-11: `current` keeps the absolute prefix; `pre-2025` and `candidate` both give `Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd`.

### How it got in: the discipline rule CAUSED the regression

Cythonization commit **f7c915c** (2025-12-02 20:18, "cythonized the code") compiled psd_analyzer with `wraparound=False` (negative indexing banned) and mechanically purged every `[-1]`: the diff converts `folders[-1]` → `folders[len(folders) - 1]`, `bboxes[-1]` → `bboxes[len(bboxes) - 1]`, etc. This one line got a different treatment:

```diff
-                relative_path = full_path.split("TTSCardMaker")[-1].strip('/')
+                relative_path = full_path.removeprefix("TTSCardMaker").strip('/')
```

`split(x)[-1]` (take text AFTER the substring, anywhere in the string) is **not** equivalent to `removeprefix(x)` (strip x only if the string STARTS with it). The correct code had existed since the Big Massive Refactor (`git show 366c8d9:commands/psd_analyzer.py | grep -n 'relative_path ='` → line 909, split-based).

Verify: `git show f7c915c -- commands/psd_analyzer.py | grep -B5 -A5 removeprefix`

### The sister bug that proves the failure mode (and why this one survived)

The **same commit** f7c915c introduced a second UNKNOWN-type bug: `CardClassifier.classify` got `folders = dirname(relative_path)` — a *string* — so `top_folder = folders[0]` was a single character (`"C"`), classifying every card UNKNOWN **in both local and remote modes**. That one broke production and was found and fixed in 43 days (**fb47b5d**, 2026-01-15: `folders = relative_path.split('/')` + `name = folders.pop()`).

The removeprefix bug produces the identical symptom but **only in local mode**, which production never exercises — so it survived 10+ months (2025-12-02 → 2026-10-19). Lesson: a regression in an unexercised code path is invisible; the fix gate for parser changes is a measured sweep, not "it ran fine" (see autocroissant-validation-and-qa).

### Evidence that production data stayed healthy (measured 2026-07-11)

- All 813 `stats.pkl` paths are repo-relative (no `Users/` prefix), and the newest timestamp (Anubisath Guardian @ 2026-06-18) equals TTSCardMaker's latest commit date — i.e. timestamps came from the GitHub API, so real updates have been running **remote mode** (`use_local_repo:False`).
- Re-check anytime: `python3 .claude/skills/autocroissant-diagnostics-and-tooling/scripts/inspect_card_data.py` (read-only) → expect `813 cards`, `creature 297 ... creatures 7`, `1 problem card`, newest 2026-06-18 (counts drift as TTSCardMaker grows).

### The fix (2026-10-19)

`_process_local_files` computes (psd_analyzer.py:1226 on 2026-10-19; since local mode was archived on 2026-10-20
the function lives in `archive/local_update_stats.py` on branch `archive/local-update-stats`, line 115; main no
longer carries it):

```python
relative_path = relpath(full_path, local_path).replace('\\', '/')
```

This is exactly the candidate from the campaign skill's Phase 0. The `.replace` keeps paths `/`-separated if a
Windows host ever runs local mode.

**How it was verified** (2026-10-19; the sandbox was not kept):
- A sandboxed, forced LOCAL sweep ran on a copy of the repo and pickles in /tmp. Result: 813 cards, 0 typed
  UNKNOWN, "0 cards changed location", and types, paths and stats identical to the stored remote-sweep data.
- The only differences were 59 abilities and 2 star counts. The git-HEAD parser and the new parser gave identical
  output on every PSD (0 differences across all 813), so these 61 cards are PSDs edited after the bot's last sweep,
  not parser changes. That staleness is tracked as docs/BUGS_AND_IMPROVEMENTS.md D5.

### Status and what replaced the operating rule

- **FIXED** (2026-10-19, 53db8ee). Signature to re-check: `git grep -n "relpath(full_path" archive/local-update-stats -- archive/local_update_stats.py`
  hits (:115) and `grep -rn removeprefix commands/` is empty.
- The old rule "always pass `use_local_repo:False`" was retired for the PATH reason only. A second local-mode hazard
  found the same day keeps remote mode the recommended default: with the default `use_local_timestamp:True`, local
  file mtimes are compared with stored GitHub commit times, and on 2026-10-19 all 813 local PSDs were newer. A
  default local run would therefore archive every card into old_stats.pkl (the Entry 3 balloon pattern). Tracked
  as docs/BUGS_AND_IMPROVEMENTS.md B6. On 2026-10-20 the default itself became remote (Entry 10.10), and later that
  day local mode was archived out of the bot (Entry 10.12): `/update_stats` is GitHub-only. The current
  operating rule lives in autocroissant-run-and-operate §7.
- Scheduled runs were separately hardened (Entry 10.1).

---

## Entry 2 — The Feb 8 2026 whitespace saga

**Settled lesson: whitespace in ability text is load-bearing. NEVER collapse runs of spaces.** Gaps of 3+ spaces (`\s{3,}`, `_gap_pattern`, psd_parser.py:420 on 2026-10-25) are where type icons visually sit — they are the *input signal* for type injection, and leftover gaps in stored text are *evidence* of undetected icons.

### Symptom

The Freezer and Mini Doomer parsed with junk spacing/quotes around injected `[type]` tokens. The first fix — collapsing whitespace — corrupted every multi-line and multi-space ability instead.

### The one-day chronology (8 commits, 2026-02-08, all verified by diff)

| Time | Commit | What the diff shows |
|---|---|---|
| 04:34 | **1c26747** "fix freezer and mini doomer cases" | Rewrote injection to before/after string surgery; stripped quotes; **added collapsing**: `ability_text = sub(r'\s{2,}', ' ', ability_text)` (and `_spacing_pattern` re-pointed from `\s+([:;,\.\?!])` to `\s{2,}`) |
| 05:33 | **d6d1278** | Collapsing narrowed to `sub(r'[ \t]{2,}', ' ', ...)` — because `\s` includes `\n`: the 04:34 version was **merging multi-line abilities onto one line**. Injection rewritten to segment-append (`new_line` list) |
| 06:08 | **c199084** | Quote-strip now also strips `\n`; prefix-space handling on injected tokens |
| 06:38 | **9bdbeb8** | `lstrip()` result lines; same `\n`-strip for the longest-text fallback |
| 06:38 | **d31b948** "PICKLE" | Data snapshot regenerated **with the collapsing code still live** |
| 16:23 | **c7b3191** "fix bug with cards that have no ability outputting an ability" | Removed the `longest_text` fallback entirely — no-ability cards had been assigned a random long text layer as their ability; now they get `NO ABILITY LAYER` |
| 16:33 | **3bbaa2b** "Fix the issue of collapsing spaces" | **Removed collapsing entirely**: deleted `self._spacing_pattern = re_compile(r'\s{2,}')` and deleted `ability_text = sub(r'[ \t]{2,}', ' ', ability_text)` |
| 19:12 | **4bcee6b** | Trailing-newline cleanup: final strip becomes `.strip(' \'"\n')`; leftover-types append no longer adds a trailing `\n` |

### Before / after (the load-bearing regex lines)

Pre-saga and post-saga, the **only** whitespace transformation applied to ability text is punctuation tightening, applied AFTER injection:

```python
ability_text = sub(r'\s+([:;,\.\?!])', r'\1', ability_text)   # psd_parser.py:1161 on 2026-10-25
```

The rejected transformations (do not reintroduce): `sub(r'\s{2,}', ' ', ...)` (1c26747, also ate newlines) and `sub(r'[ \t]{2,}', ' ', ...)` (d6d1278, still destroyed gap evidence and legitimate spacing).

### Status

Settled by **3bbaa2b + 4bcee6b**. Proof it works: The Freezer's stored ability is byte-identical to `parse_one.py "Field/1 Stars/The_Freezer.psd"` output, including the internal newlines (golden cards owned by autocroissant-validation-and-qa). Anyone proposing whitespace normalization in `_process_abilities` / `_inject_type_names` must read this entry first — it cost a full day and one mid-saga PICKLE.

---

## Entry 3 — The reverted PICKLE and the duplicate-archiving family

### Symptom

`old_stats.pkl` (the archive of superseded card versions) ballooned on routine updates — unchanged cards were being re-archived every run.

### Evidence: the old_stats.pkl byte trace (from `git cat-file -s <commit>:old_stats.pkl`)

| Commit | Date | Bytes | Event |
|---|---|---|---|
| 793abf1 | 2025-10-26 | 66 | first post-refactor archive |
| e380cee | 2025-11-03 | 3,196 | normal growth |
| **cca0aaf** | 2025-11-10 00:26 | **12,041** | balloon #1 — committed by the bot's own git identity ("Auto Croissant") via the self-update flow |
| **eb9aa84** | 2025-11-10 20:02 | 3,196 | owner **reverted** cca0aaf same day (`Revert "PICKLE"`; stats.pkl 305113→304623 too) |
| **637698b** | 2025-11-25 | **12,039** | balloon #2, near-identical size — **not** reverted |
| 76baa15 | 2026-01-15 | 26,054 | still growing |
| **e5f5393** | 2026-01-21 | **331,553** | balloon #3: mass re-parse after the bracket-format change (169a60a, 2026-01-19 "types in descriptions are now between brackets") re-archived essentially the whole DB — `force_update` had just been born (f94d95f, Jan 18) |
| 532b34f | 2026-02-07 | 77,075 | shrank — data rebuilt/cleaned after the guard fixes below; the exact cleanup procedure is not recorded in git (bot-identity PICKLE) |
| d31b948 | 2026-02-08 | 77,359 | mid-whitespace-saga PICKLE (Entry 2) — normal growth |
| 8753489 | 2026-03-18 | 77,780 | routine PICKLE — normal growth |
| 284d13c | 2026-06-20 | 82,881 | today: 218 names / 223 archived versions — stable for 4+ months |

### Root cause (mechanisms, from diffs)

Two compounding archive bugs:

1. **Double archive on path change** (present at the Nov 10 incident): `_check_for_path_change` archived the old CardInfo itself, *and* the main update block archived it again (`git show cca0aaf~1:commands/psd_analyzer.py` — archive at both ~line 721 and ~line 899). Every moved card → two archive copies per run.
2. **Archive-on-force** (created when `force_update` landed in f94d95f, Jan 18): forced runs sent EVERY card down the update branch (`if not force_update and not should_update: ... else:`), and the archive guard inside was only `if not is_new and name in self.db.stats:` — so every unchanged existing card got archived on every forced run.

### The fix

**e7befd5** (2026-01-31 00:58) tightened the guard in **both** the remote and local traversal paths:

```diff
-                if not is_new and name in self.db.stats:
+                if should_update and not is_new and name in self.db.stats:
```

Now archiving requires the card to have actually changed (timestamp newer or path changed), even under `force_update`. Trade-off accepted knowingly: a forced re-parse that changes *content* without a timestamp/path change is NOT archived.

Companion fixes the same month stopped the pickles being *saved* when nothing changed at all — see Entry 8.3/8.4 (fb47b5d + 4e03190).

### Status

Fixed in **e7befd5**; balloon #1 reverted in **eb9aa84**; old_stats stable since 2026-02 (77KB → 82.9KB over four months of routine PICKLEs). Since 9fb3093 (2026-10-20, Entry 10.15) the guard is `old.path != path or getattr(old, "blob_sha", None) != sha`: history is appended only when the PSD's blob changed or the card moved, so re-parses of unchanged PSDs via `cards:` or `force_update` archive nothing. If old_stats jumps >10% in one PICKLE again, suspect a new archive-path bug and diff with `diff_stats.py` before pushing (autocroissant-change-control gate).

---

## Entry 4 — TYPE/WHITESPACE MISMATCH check: added, then removed

### Symptom

Six days in January 2026, the validator emitted `TYPE / WHITESPACE MISMATCH (N types, M gaps)` — and it flagged healthy cards while a separate injection bug was placing types at wrong offsets.

### Chronology (times matter — the check landed 32 minutes after the change that broke its premise)

| When | Commit | What the diff shows |
|---|---|---|
| 2026-01-24 17:01 | **0490195** "fix issue of types at beginning/end of ability not being injected" | Injection extended: detect leading/trailing whitespace, inject a leading type, middle types (reverse order), trailing type. **Bug shipped inside it**: middle-match indices were computed on `core_text`, but the leading `[type] ` was prepended *first*, shifting every subsequent `match.start()` — types landed at wrong offsets |
| 2026-01-24 17:33 | **fed8a83** "output a problem if num types does not match num gaps in ability" | Added: `if num_matches != num_types: if num_matches > 0 and num_types > 0: card.problems.append("TYPE / WHITESPACE MISMATCH (...)")` |
| 2026-01-30 21:49 | **081b1fd** "fix bug with types being improperly placed in abilities" | Full rewrite: `_sort_by_position` becomes 40px row-grouping (top-to-bottom then left-to-right); `_inject_type_names` becomes **line-by-line**; the MISMATCH problem block **deleted** in the same diff |

### Why it thrashed (diff-supported reconstruction)

1. **Legitimate mismatches exist.** A type at the start or end of a line consumes a type icon without any mid-text `\s{3,}` gap — the *exact* case 0490195 had just added support for. Whole-text gap counting therefore under-counts on healthy cards, so count inequality is not a reliable error signal.
2. **The concurrent placement bug polluted the data.** With 0490195's index-shift bug live, gap/type accounting was wrong on the very cards used to judge the check.
3. **The rewrite chose a forgiving invariant instead**: inject per line while types remain, then **append leftover types to the last line** rather than raise a problem — visible-but-mispositioned beats false alarms. Current code, psd_parser.py:1259-1263 (2026-10-25):

```python
        # Append remaining types to the last line
        if type_index < len(types) and result_lines:
            remaining = ' '.join(f"[{t}]" for t in types[type_index:])
            last_line_index = len(result_lines) - 1
            result_lines[last_line_index] = result_lines[last_line_index].rstrip('\n') + f" {remaining}"
```

Related same-evening hardening (2026-01-30/31): **34be7e5** consolidated the gap regex to `_gap_pattern = re_compile(r'\s{3,}')`; **d0bb28c** replaced the "top 400px" rule with `TYPE_REGION_RATIO = 0.5` (icons in the top half are creature types, bottom half are injection candidates); **dd800bc** converted a surviving `bboxes[-1]` to `bboxes[len(bboxes) - 1]` (Entry 6); **70daf60/cdfecea** iterated injection details.

### Status

**Removed in 081b1fd.** Restoring a *smarter* mismatch detector (e.g. bbox-anchored: compare icon x/y against text-line bboxes instead of counting gaps) is a ranked candidate in autocroissant-psd-extraction-campaign's solution menu — go there, not back to fed8a83's count comparison, and account for the legitimate-mismatch cases above.

---

