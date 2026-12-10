# Session 2026-12-09: housekeeping after the move to /Volumes/Work

Owner-approved tasks relayed by the session that moved every project onto the APFS volume `/Volumes/Work` (after a
login kernel panic from fseventsd bloat). No code changed; the jetson is unchanged (5553f8da).

## Done

- **TTSCardMaker re-clone.** The old clone (46 GB, `.git` 31.6 GiB of old blob versions) had no uncommitted, unpushed
  or stashed work and no worktrees; its unreachable tips (drafts of landed work, the pre-rewrite history) are listed in
  `~/Documents/Tools/wt/scratch/s1209/tc-old-clone-unreachable-tips.tsv`. New clone at the same path: blobless,
  single-branch, full history, origin/data/plates/previews refs, main's 3,378 blobs (3,331 copied from the old clone, 47
  fetched), checkout with lazy fetch off, `git fsck` clean, at main e5259412. 24 GB, `.git` 9.1 GiB. Config kept:
  gc.auto 0, maintenance.auto false, the packedGit/pack limits.
- **Disk.** About 24.6 GB freed: the re-clone ~22 GB, finished scratch 1.8 GB (list:
  `scratch/s1209/deleted.txt`), `~/.venvs/match-vision` and `~/.venvs/tools`, the timelines store
  `~/Documents/Tools/history.git`, the fork checkout's build outputs. Kept: what the plan, skills and tests cite,
  `scratch/tc-history.git` and `scratch/tts/history.git` (old-blob stores for the tests and TTS checks), and the fork
  harness `scratch/s1107/fork` (3.3 GB, Photoshop oracle renders; the owner decides).
- **Lost by mistake:** `scratch/opt-round3/`, `opt-round4/`, `opt-1104/` (the October rounds' `dropped` idea lists) and
  `s1110/cardfix-1116-d15/`: a reference check matched only `scratch/<dir>` paths, not bare `<dir>/file` citations. No
  snapshot or backup existed. Citations in the plan and two skills now say so.
- **Memory.** Consolidated 62 notes to 55 (merged: the workflow lessons, the TC clone notes, the newer-Photoshop crash
  notes; stale status trimmed; owner rulings kept). TTSCardMaker's own memory was merged in; TC work opens only from
  AutoCroissant now.
- **Plan.** Memory names, the 12-09 state, the first automatic Workshop upload (proven 11-27, run 45931742919), the TTS
  Saves copy (re-copied at e5259412).

## Next

Unchanged: `docs/NEXT_SESSION_PLAN.md`'s Order (research ~8 rounds per lane). The first AC suite run prints one batched
fetch for old card blobs the new clone lacks; run it once.
